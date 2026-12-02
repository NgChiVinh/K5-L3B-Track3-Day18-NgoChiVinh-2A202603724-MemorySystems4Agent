"""Test cá nhân bổ sung cho các helper trong memory_store.py (ngoài dataset)."""
from __future__ import annotations

import pytest

from memory_store import UserProfileStore, estimate_tokens


@pytest.mark.parametrize("uid", ["Lan Anh", "UserA", "CON", "../x", "a/b", "C:/x", "ngọc_an", ""])
def test_path_for_is_contained(tmp_path, uid):
    store = UserProfileStore(tmp_path / "profiles")
    try:
        path = store.path_for(uid)
    except ValueError:
        # Chỉ chấp nhận từ chối với ID rỗng; ID khác phải được chuẩn hóa an toàn.
        assert uid == ""
        return
    assert path.resolve().is_relative_to(store.root_dir.resolve())
    assert path.name == "User.md"
    assert path.parent.parent.resolve() == store.root_dir.resolve()


def test_case_variants_get_distinct_files(tmp_path):
    # Windows không phân biệt hoa thường: "UserA" và "usera" phải ra hai thư mục khác nhau.
    store = UserProfileStore(tmp_path / "p")
    assert store.path_for("UserA").parent.name.casefold() != store.path_for("usera").parent.name.casefold()


def test_unsafe_ids_do_not_collide(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    paths = {store.path_for(uid) for uid in ("a/b", "a_b", "a b", "ab", "A/B")}
    assert len(paths) == 5


def test_estimator_is_shared_and_stable():
    assert estimate_tokens("") == 0 and estimate_tokens("  \n") == 0
    assert estimate_tokens("abcd") == 1 and estimate_tokens("abcde") == 2
    assert estimate_tokens("  abcd  ") == estimate_tokens("abcd")
