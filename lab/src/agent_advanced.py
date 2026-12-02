from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    ACK_RESPONSE,
    MULTI_VALUE_LIMITS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    apply_decay,
    confident_changes,
    format_recall_answer,
    invoke_live,
    is_query,
    mentioned_fields,
    new_live_stats,
    requested_fields,
    to_live_messages,
    touch_fact,
)
from model_provider import build_chat_model


ADVANCED_LIVE_SYSTEM = (
    "Bạn là trợ lý AI có bộ nhớ dài hạn. Trả lời ngắn gọn bằng tiếng Việt. "
    "Hồ sơ User.md bên dưới là nguồn sự thật về người dùng (tên, nơi ở, nghề nghiệp, sở thích, "
    "style trả lời...): luôn dùng giá trị trong hồ sơ, kể cả khi hội thoại từng nhắc giá trị cũ. "
    "Khi được hỏi lại thông tin cá nhân, nêu đúng giá trị như trong hồ sơ. Nếu hồ sơ và hội thoại "
    "không có thông tin được hỏi thì nói là chưa biết, không được bịa. Nếu người dùng chỉ kể chuyện "
    "(không hỏi) thì xác nhận thật ngắn."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. Within-session: recent messages của thread (trong `CompactMemoryManager`).
    2. Persistent: `User.md` riêng từng user (`UserProfileStore`) — đọc lại được sau khi
       tạo instance mới, vì nằm trên đĩa chứ không phải dict trên RAM.
    3. Compact: phần lịch sử cũ của thread dài được nén thành summary.

    Lịch sử compact được khóa theo (user, thread) để hai user trùng tên thread không lẫn nhau;
    các counter công khai vẫn theo `thread_id` như interface của benchmark.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id công khai → các khóa nội bộ (user, thread) đã dùng thread_id đó.
        self.thread_keys: dict[str, set[str]] = {}
        # Bonus B2: số lượt (của user) một fact được phép không dùng tới trước khi bị quên.
        # None = tắt decay (mặc định, phần bắt buộc chạy như cũ). Nhật ký fact đã quên để đối chứng.
        self.decay_after_turns: int | None = None
        self.forgotten: list[tuple[str, str, str]] = []

        # Bonus B3: live mode chỉ bật khi config cho phép (LLM_PROVIDER + credentials) và không ép offline.
        self.langchain_agent = None
        self.live_stats = new_live_stats()
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt: live nếu có model (bonus B3), ngược lại offline deterministic."""

        return self._turn(user_id, thread_id, message, live=self.langchain_agent is not None)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self.thread_keys.get(thread_id, ()))

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        # Tiền tố độ dài làm khóa không mơ hồ dù user_id chứa ký tự "|".
        return f"{len(user_id)}:{user_id}|{thread_id}"

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._turn(user_id, thread_id, message, live=False)

    def _turn(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        """Một lượt theo đúng thứ tự (giống nhau cho offline và live):

        trích fact → ghi `User.md` → append user → đo prompt → sinh response
        → append assistant → cộng counter.

        Live (B3): memory vẫn do code quản lý (extractor ghi `User.md`, compact nén lịch sử);
        model chỉ nhận system prompt chứa `User.md` + summary, cùng các recent messages.
        """

        # B1: chỉ ghi fact có độ tin cậy >= ngưỡng trong config (mặc định 0.7).
        updates, replace = confident_changes(message, self.config.confidence_threshold)
        meta = self._decay_before_write(user_id, message, updates) if self.decay_after_turns else None
        if updates:
            self.profile_store.upsert_facts(user_id, updates, replace=replace)

        key = self._memory_key(user_id, thread_id)
        self.thread_keys.setdefault(thread_id, set()).add(key)
        self.compact_memory.append(key, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        mode = "offline"
        if live:
            system_prompt = self._live_system_prompt(user_id, key)
            prompt_tokens += estimate_tokens(ADVANCED_LIVE_SYSTEM)  # phần hướng dẫn của system prompt
            live_text = invoke_live(
                self.langchain_agent,
                [("system", system_prompt), *to_live_messages(self.compact_memory.context(key)["messages"])],
                self.live_stats,
            )
            response, mode = (live_text, "live") if live_text else (response, "offline-fallback")
        if meta is not None:
            self._touch_answered_fields(user_id, message, meta)
            self.profile_store.write_meta(user_id, meta)

        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "mode": mode, "prompt_tokens": prompt_tokens}

    def _live_system_prompt(self, user_id: str, memory_key: str) -> str:
        """System prompt live = hướng dẫn + `User.md` + summary của thread (nếu có)."""

        parts = [ADVANCED_LIVE_SYSTEM, "## User.md", self.profile_store.read_text(user_id).strip() or "(trống)"]
        summary = self.compact_memory.context(memory_key)["summary"]
        if summary:
            parts += ["## Tóm tắt phần hội thoại cũ của thread này", summary]
        return "\n\n".join(parts)

    def _decay_before_write(self, user_id: str, message: str, updates: dict[str, str]) -> dict[str, object]:
        """Bonus B2: tăng đồng hồ logic, làm mới fact được nhắc lại, quên fact quá hạn.

        Thứ tự: fact được nhắc lại trong tin nhắn này được làm mới *trước* khi xét hết hạn,
        nên nói lại một fact sẽ cứu nó; fact mới/đính chính bắt đầu lại với hits = 1.
        """

        meta = self.profile_store.read_meta(user_id)
        turn = int(meta.get("turn", 0)) + 1
        meta["turn"] = turn
        facts_meta: dict[str, dict[str, int]] = meta.setdefault("facts", {})
        current = self.profile_store.facts(user_id)
        for key in current:
            facts_meta.setdefault(key, {"last_seen": turn, "hits": 1})  # fact chưa có meta: tính từ bây giờ
        for key in mentioned_fields(current, message):
            touch_fact(facts_meta, key, turn)
        for key in apply_decay(facts_meta, turn, self.decay_after_turns):
            if key in current and self.profile_store.remove_fact(user_id, key):
                self.forgotten.append((user_id, key, current[key]))
            facts_meta.pop(key, None)
        for key, value in updates.items():
            if key not in MULTI_VALUE_LIMITS and current.get(key) != value:
                facts_meta[key] = {"last_seen": turn, "hits": 1}
            elif facts_meta.get(key, {}).get("last_seen") != turn:
                touch_fact(facts_meta, key, turn)
        return meta

    def _touch_answered_fields(self, user_id: str, message: str, meta: dict[str, object]) -> None:
        """Bonus B2: fact vừa được dùng để trả lời được làm mới (truy xuất củng cố trí nhớ)."""

        if not is_query(message):
            return
        turn = int(meta["turn"])
        facts_meta = meta["facts"]
        known = self.profile_store.facts(user_id)
        for key in requested_fields(message):
            if key in known and facts_meta.get(key, {}).get("last_seen") != turn:
                touch_fact(facts_meta, key, turn)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = `User.md` + summary + recent messages.

        Message hiện tại đã nằm trong recent (vừa append) nên chỉ được tính một lần.
        """

        context = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(item["content"]) for item in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Câu hỏi → trả lời từ `User.md` (fact mới nhất, đã qua correction); còn lại → xác nhận.

        Chỉ đọc hồ sơ của chính `user_id`; không đọc dataset hay đáp án benchmark.
        """

        if not is_query(message):
            return ACK_RESPONSE
        return format_recall_answer(self.profile_store.facts(user_id), requested_fields(message))

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config (import SDK lazy, chỉ khi live).

        Thiết kế đã chọn: không giao việc đọc/ghi `User.md` cho tool của model. Memory do code
        quản lý (deterministic, test được); model chỉ sinh câu trả lời từ context được tiêm vào.
        Ghi chú gốc của đề:

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        return build_chat_model(self.config.model)
