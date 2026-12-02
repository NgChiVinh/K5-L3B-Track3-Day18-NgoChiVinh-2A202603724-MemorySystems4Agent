from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho test: state nằm trong tmp_path, ngưỡng compact nhỏ để nén sớm."""

    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """`User.md` tạo, đọc lại, sửa đúng một lần và không lẫn giữa hai user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("u1") == ""
    assert store.file_size("u1") == 0

    content = "- a\n- a\n"
    path = store.write_text("u1", content)
    assert Path(path) == store.path_for("u1")
    # Bắt lỗi Windows tự đổi "\n" thành "\r\n" khi ghi file.
    assert store.file_size("u1") == len(content.encode("utf-8"))

    assert store.edit_text("u1", "a", "z") is True
    assert store.read_text("u1") == "- z\n- a\n"
    assert store.edit_text("u1", "không có", "x") is False
    assert store.edit_text("u1", "", "x") is False
    assert store.edit_text("ghost", "a", "b") is False
    assert not store.path_for("ghost").exists()

    assert store.read_text("u2") == ""
    assert store.path_for("u1") != store.path_for("u2")
    # Đọc lại từ instance mới: dữ liệu nằm trên đĩa, không phải RAM.
    assert UserProfileStore(tmp_path / "profiles").read_text("u1") == "- z\n- a\n"

    # Fact có cấu trúc: correction thay giá trị cũ, file không còn giá trị cũ.
    assert store.upsert_facts("u3", {"location": "Đà Nẵng", "profession": "backend engineer"}) is True
    assert store.upsert_facts("u3", {"location": "Huế"}) is True
    reloaded = UserProfileStore(tmp_path / "profiles")
    assert reloaded.facts("u3") == {"location": "Huế", "profession": "backend engineer"}
    assert "Đà Nẵng" not in reloaded.read_text("u3")


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài bị nén: giữ đúng recent messages, summary giữ fact cũ và ngắn hơn phần bị thay."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    messages = ["Mình tên là Ngọc An."] + [
        "Nhật ký vận hành pipeline dài. " * 15 + str(index) for index in range(6)
    ]
    for text in messages:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2
    assert ctx["compactions"] == manager.compaction_count("t")
    assert ctx["messages"] == [{"role": "user", "content": text} for text in messages[-2:]]
    assert "ngọc an" in norm(ctx["summary"])
    compacted_tokens = sum(estimate_tokens(text) for text in messages[:-2])
    assert 0 < estimate_tokens(ctx["summary"]) < compacted_tokens

    # Thread khác không dùng chung lịch sử hay bộ đếm.
    assert manager.compaction_count("khac") == 0
    assert manager.context("khac") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới + thread mới, cập nhật correction; Baseline thì quên."""

    config = make_config(tmp_path)
    intro = "Tôi tên là Bảo Khánh. Tôi sống ở Cần Thơ và làm data engineer."

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("khanh", "t1", intro)
    assert "bảo khánh" in norm(baseline.reply("khanh", "t1", "Tôi tên gì?")["response"])
    fresh = norm(baseline.reply("khanh", "t2", "Tôi tên gì và sống ở đâu?")["response"])
    assert "bảo khánh" not in fresh and "cần thơ" not in fresh
    assert not list(config.state_dir.rglob("User.md"))

    AdvancedAgent(config, force_offline=True).reply("khanh", "t1", intro)
    restarted = AdvancedAgent(config, force_offline=True)  # instance mới: không còn gì trên RAM
    answer = norm(restarted.reply("khanh", "t2", "Tôi tên gì, sống ở đâu và làm nghề gì?")["response"])
    assert "bảo khánh" in answer and "cần thơ" in answer and "data engineer" in answer

    restarted.reply("khanh", "t3", "Tôi không còn sống ở Cần Thơ, giờ chuyển ra Hải Phòng.")
    answer = norm(restarted.reply("khanh", "t4", "Hiện tôi sống ở đâu?")["response"])
    assert "hải phòng" in answer and "cần thơ" not in answer

    # User khác dùng chung tên thread "t1": không lẫn hồ sơ, không lẫn lịch sử compact.
    restarted.reply("minh", "t1", "Mình tên là Minh Khoa.")
    assert "bảo khánh" not in norm(restarted.reply("minh", "t9", "Mình tên gì?")["response"])
    assert "minh khoa" not in norm(restarted.reply("khanh", "t9", "Tôi tên gì?")["response"])


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced nén nên prompt load nhỏ hơn hẳn Baseline, token hội thoại như nhau."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        text = "Ghi chép dài về kiến trúc hệ thống và vận hành dịch vụ. " * 10 + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < 0.5 * baseline.prompt_token_usage("long")
    # Cùng input, cùng câu xác nhận → token hội thoại bằng nhau; chỉ context mang theo khác nhau.
    assert advanced.token_usage("long") == baseline.token_usage("long")
