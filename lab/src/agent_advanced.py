from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    ACK_RESPONSE,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_changes,
    format_recall_answer,
    is_query,
    requested_fields,
)
from model_provider import build_chat_model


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

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt. Chỉ có đường offline (live mode là bonus, không triển khai)."""

        return self._reply_offline(user_id, thread_id, message)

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
        """Đường offline deterministic theo đúng thứ tự:

        trích fact → ghi `User.md` → append user → đo prompt → sinh response
        → append assistant → cộng counter.
        """

        updates, replace = extract_profile_changes(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates, replace=replace)

        key = self._memory_key(user_id, thread_id)
        self.thread_keys.setdefault(thread_id, set()).add(key)
        self.compact_memory.append(key, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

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
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
