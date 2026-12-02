"""Test bonus B1 (confidence threshold) và B2 (memory decay) — ca ngoài dataset."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import UNKNOWN_RESPONSE, apply_decay, extract_profile_scored


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: float = 0.7):
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        confidence_threshold=threshold,
    )


def ask(agent: AdvancedAgent, user: str, thread: str, message: str) -> str:
    return norm(agent.reply(user, thread, message)["response"])


# ---------------------------------------------------------------------------
# B1: confidence threshold
# ---------------------------------------------------------------------------


def test_b1_hedged_statements_score_below_plain_and_emphasised():
    _, _, hedged = extract_profile_scored("Hình như mình sống ở Vinh.")
    _, _, plain = extract_profile_scored("Mình sống ở Vinh.")
    _, _, emphasised = extract_profile_scored("Mình đính chính: thực ra mình sống ở Vinh.")
    assert hedged["location"] < 0.7 <= plain["location"] < emphasised["location"]
    facts, _, scores = extract_profile_scored("Chắc là mình làm data engineer. Mình tên là Hòa.")
    assert facts == {"profession": "data engineer", "name": "Hòa"}
    assert scores["profession"] < 0.7 <= scores["name"]


def test_b1_threshold_blocks_low_confidence_overwrite(tmp_path):
    conversation = ["Mình sống ở Huế.", "Hình như mình sống ở Vinh, mình cũng không chắc."]

    guarded = AdvancedAgent(make_config(tmp_path / "on", threshold=0.7), force_offline=True)
    for turn in conversation:
        guarded.reply("an", "learn", turn)
    answer = ask(guarded, "an", "fresh", "Mình đang ở đâu?")
    assert "huế" in answer and "vinh" not in answer

    # Trước khi có ngưỡng (0.0): câu rào đón ghi đè fact chắc chắn.
    unguarded = AdvancedAgent(make_config(tmp_path / "off", threshold=0.0), force_offline=True)
    for turn in conversation:
        unguarded.reply("an", "learn", turn)
    assert "vinh" in ask(unguarded, "an", "fresh", "Mình đang ở đâu?")


def test_b1_confident_correction_still_applies(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "learn", "Mình sống ở Huế.")
    agent.reply("an", "learn", "Mình đính chính nhé, giờ mình chuyển ra Hải Phòng rồi.")
    answer = ask(agent, "an", "fresh", "Mình đang ở đâu?")
    assert "hải phòng" in answer and "huế" not in answer


# ---------------------------------------------------------------------------
# B2: memory decay (đồng hồ logic = số lượt của user, xác định)
# ---------------------------------------------------------------------------


def test_b2_apply_decay_respects_hits_and_protected_name():
    meta = {
        "name": {"last_seen": 1, "hits": 1},
        "pet": {"last_seen": 1, "hits": 1},
        "favorite_drink": {"last_seen": 1, "hits": 2},
    }
    assert apply_decay(meta, turn=6, decay_after_turns=5) == []
    assert apply_decay(meta, turn=7, decay_after_turns=5) == ["pet"]
    assert apply_decay(meta, turn=12, decay_after_turns=5) == ["pet", "favorite_drink"]
    assert "name" not in apply_decay(meta, turn=1000, decay_after_turns=5)


FILLER = [f"Hôm nay mình đọc thêm tài liệu kỹ thuật số {i}." for i in range(8)]


def _run_decay_scenario(agent: AdvancedAgent) -> str:
    agent.reply("an", "learn", "Mình tên là Hòa. Mình nuôi một con mèo tên Mướp.")
    agent.reply("an", "learn", "Đồ uống yêu thích của mình là trà đào.")
    for index, text in enumerate(FILLER):
        agent.reply("an", "learn", text)
        if index == 3:
            agent.reply("an", "learn", "Chiều nay mình lại uống trà đào.")  # nhắc lại → làm mới
    return ask(agent, "an", "fresh", "Mình tên gì, nuôi con gì và thích uống gì?")


def test_b2_decay_forgets_unused_fact_but_keeps_refreshed_and_name(tmp_path):
    config = make_config(tmp_path / "on")
    agent = AdvancedAgent(config, force_offline=True)
    agent.decay_after_turns = 5
    answer = _run_decay_scenario(agent)
    assert "hòa" in answer and "trà đào" in answer
    assert "mướp" not in answer and "mèo" not in answer
    assert "Mướp" not in agent.profile_store.read_text("an")

    # Đối chứng: không bật decay thì vẫn nhớ thú cưng.
    baseline_config = make_config(tmp_path / "off")
    keep_all = AdvancedAgent(baseline_config, force_offline=True)
    assert "mèo tên mướp" in _run_decay_scenario(keep_all)


def test_b2_decay_state_survives_restart_and_recall_refreshes(tmp_path):
    config = make_config(tmp_path)
    first = AdvancedAgent(config, force_offline=True)
    first.decay_after_turns = 3
    first.reply("an", "learn", "Món ăn yêu thích là bún bò.")

    second = AdvancedAgent(config, force_offline=True)  # instance mới, đọc meta từ đĩa
    second.decay_after_turns = 3
    second.reply("an", "t", "Hôm nay trời mưa.")
    assert "bún bò" in ask(second, "an", "q1", "Món ăn yêu thích của mình là gì?")  # hỏi → làm mới
    for text in ("Mình đang đọc sách.", "Mình đi chạy bộ.", "Mình vừa ăn trưa."):
        second.reply("an", "t", text)
    # Sau 2 lần được hỏi lại: hits = 3 → hạn = 3 × 3 = 9 lượt không dùng tới.
    assert "bún bò" in ask(second, "an", "q2", "Món ăn yêu thích của mình là gì?")
    for text in FILLER:  # 8 lượt: chưa quá hạn
        second.reply("an", "t", text)
    assert "bún bò" in ask(second, "an", "q3", "Món ăn yêu thích của mình là gì?")
    for text in [*FILLER, "Tối nay mình xem phim."]:  # 9 lượt sau lần hỏi q3 → quá hạn
        second.reply("an", "t", text)
    assert ask(second, "an", "q4", "Món ăn yêu thích của mình là gì?") == norm(UNKNOWN_RESPONSE)


def test_b1_baseline_uses_same_threshold_within_thread(tmp_path):
    from agent_baseline import BaselineAgent

    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "t", "Mình sống ở Huế.")
    agent.reply("an", "t", "Hình như mình sống ở Vinh, mình cũng không chắc.")
    answer = norm(agent.reply("an", "t", "Mình đang ở đâu?")["response"])
    assert "huế" in answer and "vinh" not in answer
