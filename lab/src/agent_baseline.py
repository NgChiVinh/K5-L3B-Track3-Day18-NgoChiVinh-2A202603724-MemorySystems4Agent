from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    ACK_RESPONSE,
    estimate_tokens,
    facts_from_messages,
    format_recall_answer,
    is_query,
    requested_fields,
)
from model_provider import build_chat_model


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

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt. Chỉ có đường offline (live mode là bonus, không triển khai).

        `user_id` cố ý không được dùng để nhớ: Baseline chỉ nhớ trong `thread_id` hiện tại.
        """

        return self._reply_offline(thread_id, message)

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
        """Đường offline deterministic, chỉ dùng lịch sử của chính thread này.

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
        session.prompt_tokens_processed += prompt_tokens

        if is_query(message):
            facts = facts_from_messages(history, self.config.confidence_threshold)
            response = format_recall_answer(facts, requested_fields(message))
        else:
            response = ACK_RESPONSE

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
