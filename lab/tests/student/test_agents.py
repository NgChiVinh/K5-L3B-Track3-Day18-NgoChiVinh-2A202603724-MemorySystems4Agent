from __future__ import annotations

import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # Hint:
    # - point `state_dir` into tmp_path
    # - reduce compact threshold so compaction happens quickly in tests
    raise NotImplementedError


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
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""

    raise NotImplementedError


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""

    raise NotImplementedError
