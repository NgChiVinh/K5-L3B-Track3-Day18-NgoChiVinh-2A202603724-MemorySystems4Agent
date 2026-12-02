from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    ACK_RESPONSE,
    estimate_tokens,
    facts_from_messages,
    format_recall_answer,
    invoke_live,
    is_query,
    new_live_stats,
    requested_fields,
    to_live_messages,
)
from model_provider import build_chat_model


BASELINE_LIVE_SYSTEM = (
    "Bạn là trợ lý AI. Trả lời ngắn gọn bằng tiếng Việt. Chỉ dựa vào cuộc hội thoại hiện tại; "
    "nếu người dùng chưa kể thông tin được hỏi thì nói là chưa biết, không được bịa. "
    "Nếu người dùng chỉ kể chuyện (không hỏi) thì xác nhận thật ngắn."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (đối chứng): chỉ nhớ trong một thread.

    - Lịch sử lưu trên RAM theo `thread_id`; không có `User.md`, không compact.
    - Thread mới (kể cả cùng user) bắt đầu trắng nên quên mọi fact dài hạn.
    - Dùng cùng extractor/formatter với Advanced để benchmark chỉ so khác biệt về memory.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Bonus B3: live mode chỉ bật khi config cho phép (LLM_PROVIDER + credentials) và không ép offline.
        self.langchain_agent = None
        self.live_stats = new_live_stats()
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt: live nếu có model (bonus B3), ngược lại offline deterministic.

        `user_id` cố ý không được dùng để nhớ: Baseline chỉ nhớ trong `thread_id` hiện tại.
        """

        return self._turn(thread_id, message, live=self.langchain_agent is not None)

    def token_usage(self, thread_id: str) -> int:
        """Tổng token hội thoại (user + assistant) của thread, mỗi message tính một lần."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng token context đã xử lý: mỗi lượt cộng lại toàn bộ lịch sử thread."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        return self._turn(thread_id, message, live=False)

    def _turn(self, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        """Một lượt, chỉ dùng lịch sử của chính thread này.

        1. Thêm message user vào session của thread.
        2. Prompt = toàn bộ lịch sử thread (gồm message hiện tại đúng một lần).
        3. Câu hỏi → trả lời từ fact trích được trong các message user *trước đó* của thread;
           câu khẳng định → xác nhận ngắn. Thread mới không có lịch sử nên không nhớ gì.
        4. Thêm câu trả lời vào session, cộng token hội thoại.
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        history = list(session.messages)
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        if live:
            prompt_tokens += estimate_tokens(BASELINE_LIVE_SYSTEM)  # live có system prompt
        session.prompt_tokens_processed += prompt_tokens

        if is_query(message):
            facts = facts_from_messages(history, self.config.confidence_threshold)
            response = format_recall_answer(facts, requested_fields(message))
        else:
            response = ACK_RESPONSE
        mode = "offline"
        if live:
            # B3: model thật chỉ thấy lịch sử thread hiện tại. Lỗi gọi model → giữ câu offline.
            live_text = invoke_live(
                self.langchain_agent,
                [("system", BASELINE_LIVE_SYSTEM), *to_live_messages(session.messages)],
                self.live_stats,
            )
            response, mode = (live_text, "live") if live_text else (response, "offline-fallback")

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": mode, "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config (import SDK lazy, chỉ khi live).

        Không dùng `InMemorySaver`: lịch sử thread đã nằm trong `self.sessions`, nên gửi thẳng
        lịch sử đó cho model để đếm token prompt giống hệt đường offline.
        """

        return build_chat_model(self.config.model)
