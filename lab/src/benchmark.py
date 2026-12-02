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


# ---------------------------------------------------------------------------
# Bonus B1/B2: đối chứng trước/sau trên kịch bản ngoài dataset (`--bonus`)
# ---------------------------------------------------------------------------

B1_SCENARIO = [
    {
        "id": "b1-learn",
        "user_id": "bonus_b1",
        "turns": [
            "Chào bạn, mình tên là Hòa.",
            "Mình sống ở Huế và làm data engineer.",
            "Đồ uống yêu thích của mình là trà đào.",
            "Hình như tháng sau mình sống ở Vinh, mình cũng không chắc.",
            "Chắc là mình làm data analyst.",
            "Có lẽ đồ uống yêu thích là cà phê muối.",
        ],
        "recall_questions": [
            {"question": "Mình đang sống ở đâu và làm nghề gì?", "expected_contains": ["Huế", "data engineer"]},
            {"question": "Đồ uống yêu thích của mình là gì?", "expected_contains": ["trà đào"]},
        ],
    },
    {
        "id": "b1-correction",
        "user_id": "bonus_b1",
        "turns": ["Mình đính chính nhé: giờ mình chuyển ra Hải Phòng rồi."],
        "recall_questions": [{"question": "Mình đang sống ở đâu?", "expected_contains": ["Hải Phòng"]}],
    },
]

B2_FILLER = [f"Hôm nay mình ghi chép thêm về chủ đề kỹ thuật số {index}." for index in range(40)]
B2_SCENARIO = [
    {
        "id": "b2-long",
        "user_id": "bonus_b2",
        "turns": [
            "Mình tên là Hòa.",
            "Mình nuôi một con mèo tên Mướp.",
            "Đồ uống yêu thích của mình là trà đào.",
            *[
                text
                for index, filler in enumerate(B2_FILLER)
                for text in ([filler, "Chiều nay mình lại pha trà đào."] if index % 10 == 9 else [filler])
            ],
        ],
        "recall_questions": [
            {"question": "Mình tên gì?", "expected_contains": ["Hòa"]},
            {"question": "Đồ uống yêu thích của mình là gì?", "expected_contains": ["trà đào"]},
            {"question": "Mình nuôi con gì?", "expected_contains": ["mèo"]},
        ],
    },
]


def _advanced_row(label: str, conversations, config, threshold: float | None = None, decay: int | None = None):
    """Chạy Advanced trên state tạm mới với ngưỡng / decay cho trước; trả (row, hồ sơ cuối)."""

    with tempfile.TemporaryDirectory(prefix="lab18-bonus-") as tmp:
        suite_config = replace(config, state_dir=Path(tmp))
        if threshold is not None:
            suite_config = replace(suite_config, confidence_threshold=threshold)
        agent = AdvancedAgent(suite_config, force_offline=True)
        agent.decay_after_turns = decay
        row = run_agent_benchmark(label, agent, conversations, suite_config)
        users = dict.fromkeys(conversation["user_id"] for conversation in conversations)
        profiles = {user: agent.profile_store.facts(user) for user in users}
        return row, profiles, list(agent.forgotten)


def bonus_main() -> None:
    """In bảng đối chứng cho B1 (confidence threshold) và B2 (memory decay)."""

    config = load_config(Path(__file__).resolve().parents[2])

    print("## Bonus B1: confidence threshold (kịch bản ngoài dataset)")
    print()
    rows, notes = [], []
    for label, threshold in (("Advanced, threshold 0.0 (truoc)", 0.0), ("Advanced, threshold 0.7 (sau)", 0.7)):
        row, profiles, _ = _advanced_row(label, B1_SCENARIO, config, threshold=threshold)
        rows.append(row)
        notes.append(f"- {label}: profile = {profiles['bonus_b1']}")
    print(format_rows(rows))
    print()
    print("\n".join(notes))

    print()
    print("## Bonus B2: memory decay (kịch bản ngoài dataset, 47 lượt + 3 câu recall)")
    print()
    rows, notes = [], []
    for label, decay in (("Advanced, decay off (truoc)", None), ("Advanced, decay 15 turns (sau)", 15)):
        row, profiles, forgotten = _advanced_row(label, B2_SCENARIO, config, decay=decay)
        rows.append(row)
        notes.append(f"- {label}: forgotten = {forgotten}; profile = {profiles['bonus_b2']}")
    print(format_rows(rows))
    print()
    print("\n".join(notes))

    print()
    print("## Bonus B2 tren Standard dataset (rui ro quen fact con dung)")
    print()
    standard = load_conversations(config.data_dir / "conversations.json")
    rows = []
    for label, decay in (("Advanced, decay off", None), ("Advanced, decay 30 turns", 30), ("Advanced, decay 10 turns", 10)):
        row, _, forgotten = _advanced_row(label, standard, config, decay=decay)
        rows.append(row)
        print(f"- {label}: forgotten = {[(key, value) for _, key, value in forgotten]}")
    print()
    print(format_rows(rows))


# ---------------------------------------------------------------------------
# Bonus B3: so sánh offline và live trên cùng input (`--live`)
# ---------------------------------------------------------------------------

# 6 conversation đầu của Standard: đủ các loại fact và cả hai correction (nơi ở, nghề nghiệp).
LIVE_STANDARD_CONVERSATIONS = 6


class _RecallRecorder:
    """Bọc agent để ghi lại câu trả lời ở các thread recall (chỉ phục vụ in log)."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.recall_answers: list[tuple[str, str]] = []

    def reply(self, user_id, thread_id, message):
        result = self.agent.reply(user_id, thread_id, message)
        if "-recall-" in thread_id:
            self.recall_answers.append((message, result["response"]))
        return result

    def __getattr__(self, name):
        return getattr(self.agent, name)


def live_main() -> None:
    """Chạy Baseline/Advanced ở cả offline và live (provider thật) trên cùng input, in bảng + thống kê."""

    config = load_config(Path(__file__).resolve().parents[2])
    if not config.live_mode:
        print("Live mode chưa bật: đặt LLM_PROVIDER/LLM_MODEL (và API key nếu provider cần) rồi chạy lại.")
        raise SystemExit(2)
    print(
        f"Live benchmark | provider={config.model.provider} model={config.model.model_name} "
        f"temperature={config.model.temperature} | compact_threshold_tokens={config.compact_threshold_tokens}"
    )
    standard = load_conversations(config.data_dir / "conversations.json")[:LIVE_STANDARD_CONVERSATIONS]
    stress = load_conversations(config.data_dir / "advanced_long_context.json")
    suites = (
        (f"Standard (conversation 1-{LIVE_STANDARD_CONVERSATIONS}/10)", standard),
        ("Long-Context Stress", stress),
    )
    for title, conversations in suites:
        turns = sum(len(conversation["turns"]) for conversation in conversations)
        questions = sum(len(conversation["recall_questions"]) for conversation in conversations)
        rows, notes, samples = [], [], []
        for mode in ("offline", "live"):
            for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                with tempfile.TemporaryDirectory(prefix="lab18-live-") as tmp:
                    suite_config = replace(config, state_dir=Path(tmp))
                    agent = _RecallRecorder(agent_class(suite_config, force_offline=(mode == "offline")))
                    rows.append(run_agent_benchmark(f"{name} ({mode})", agent, conversations, suite_config))
                    if mode == "live":
                        stats = agent.live_stats
                        calls = int(stats["calls"]) or 1
                        notes.append(
                            f"- {name} (live): {int(stats['calls'])} lần gọi model, {int(stats['errors'])} lỗi/fallback, "
                            f"tổng {stats['seconds']:.1f}s, trung bình {stats['seconds'] / calls:.2f}s/lượt, "
                            f"input token provider báo về = {int(stats['provider_input_tokens'])}"
                        )
                        samples += [f"- {name} (live) | Q: {q}\n  A: {a}" for q, a in agent.recall_answers]
        print()
        print(f"## {title}: {len(conversations)} conversations / {turns} turns / {questions} recall questions")
        print()
        print(format_rows(rows))
        print()
        print("\n".join(notes))
        print()
        print("Câu trả lời recall (live):")
        print("\n".join(samples))


if __name__ == "__main__":
    import sys

    if "--live" in sys.argv[1:]:
        live_main()
    elif "--bonus" in sys.argv[1:]:
        bonus_main()
    else:
        main()
