from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import ACK_RESPONSE, UNKNOWN_RESPONSE, estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
SUITES = (
    ("Standard", "conversations.json"),
    ("Long-Context Stress", "advanced_long_context.json"),
)
# Câu trả lời <= ngưỡng này được coi là "gọn" trong heuristic quality.
CONCISE_ANSWER_TOKENS = 60


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) từ đĩa."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    return data


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _coverage(answer: str, expected: list[str]) -> float:
    """Tỷ lệ chuỗi kỳ vọng xuất hiện trong answer (sau NFC + casefold)."""

    if not expected:
        return 0.0
    folded = _fold(answer)
    return sum(1 for item in expected if _fold(item) in folded) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có hoặc expected rỗng."""

    coverage = _coverage(answer, expected)
    if coverage == 1.0:
        return 1.0
    return 0.5 if coverage > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng offline 0–5 (heuristic, không phải đánh giá ngữ nghĩa của LLM).

    quality = 3 × coverage + 1 (có nội dung trả lời thật, không phải câu xác nhận/"chưa có
    thông tin") + 1 (gọn: <= 60 token ước lượng). Answer rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * _coverage(answer, expected)
    if answer.strip() not in (ACK_RESPONSE, UNKNOWN_RESPONSE):
        score += 1
    if estimate_tokens(answer) <= CONCISE_ANSWER_TOKENS:
        score += 1
    return round(min(max(score, 0.0), 5.0), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua các conversation theo giao thức thống nhất.

    - Conversation i: nạp `turns` vào training thread riêng, rồi NGAY SAU ĐÓ hỏi từng câu recall,
      mỗi câu một thread mới chưa có message nào. Chỉ truyền `question` vào agent.
    - Token / prompt / compaction cộng trên mọi thread (training + recall).
    - Memory growth = tổng (sau − trước) kích thước hồ sơ của mọi user trong suite.
    """

    users = list(dict.fromkeys(conversation["user_id"] for conversation in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        prefix = f"{index:02d}-{conversation['id']}"
        train_thread = f"{prefix}-train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)
        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{prefix}-recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|",
    ]
    for row in rows:
        cells = (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Chạy hai suite (Standard, Long-Context Stress) cho Baseline và Advanced.

    Mỗi suite dùng một thư mục state tạm mới (tự xóa khi xong), nên chạy lại luôn bắt đầu sạch
    và không đụng tới `state/` thật của người dùng.
    """

    config = load_config(Path(__file__).resolve().parents[2])
    print(
        f"Offline benchmark | compact_threshold_tokens={config.compact_threshold_tokens} "
        f"compact_keep_messages={config.compact_keep_messages} | estimator: ceil(chars/4)"
    )
    for title, filename in SUITES:
        conversations = load_conversations(config.data_dir / filename)
        turns = sum(len(conversation["turns"]) for conversation in conversations)
        questions = sum(len(conversation.get("recall_questions", [])) for conversation in conversations)
        with tempfile.TemporaryDirectory(prefix="lab18-bench-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            rows = [
                run_agent_benchmark("Baseline", BaselineAgent(suite_config, force_offline=True), conversations, suite_config),
                run_agent_benchmark("Advanced", AdvancedAgent(suite_config, force_offline=True), conversations, suite_config),
            ]
        print()
        print(f"## {title}: {len(conversations)} conversations / {turns} turns / {questions} recall questions")
        print()
        print(format_rows(rows))


if __name__ == "__main__":
    main()
