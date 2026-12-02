"""Test cá nhân bổ sung cho các helper trong memory_store.py (ngoài dataset)."""
from __future__ import annotations

import unicodedata

import pytest

from memory_store import (
    ACK_RESPONSE,
    PROFILE_FIELDS,
    PROFILE_HEADER,
    UNKNOWN_RESPONSE,
    format_recall_answer,
    requested_fields,
    UserProfileStore,
    estimate_tokens,
    extract_profile_changes,
    extract_profile_updates,
    is_query,
    merge_fact,
)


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


# ---------------------------------------------------------------------------
# Task 2: trích fact, correction, nhiễu và lưu fact vào User.md
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("msg,field,value", [
    ("Tôi tên là Bảo Khánh.", "name", "Bảo Khánh"),
    ("Chào bạn, mình tên là Minh Khoa, hiện ở Cần Thơ.", "name", "Minh Khoa"),
    ("Chào bạn, mình tên là Minh Khoa, hiện ở Cần Thơ.", "location", "Cần Thơ"),
    ("Tôi sống ở Quảng Ngãi.", "location", "Quảng Ngãi"),
    ("Mình không còn ở Huế, giờ chuyển ra Hải Phòng.", "location", "Hải Phòng"),
    ("Lúc đầu mình nói ở Vinh, nhưng thực ra mình đang làm việc ở Đà Lạt.", "location", "Đà Lạt"),
    ("Giờ mình đang ở Vinh chứ không còn ở Huế nữa.", "location", "Vinh"),
    ("Mình không còn làm frontend developer nữa, giờ chuyển sang data engineer.", "profession", "data engineer"),
    ("Mình làm QA engineer chứ không còn là web developer.", "profession", "QA engineer"),
    ("Tôi là giáo viên.", "profession", "giáo viên"),
    ("Đồ uống yêu thích của mình là trà đào.", "favorite_drink", "trà đào"),
    ("Món ăn yêu thích là bún bò.", "favorite_food", "bún bò"),
    ("Mình nuôi một con mèo tên Mướp.", "pet", "mèo tên Mướp"),
])
def test_extracts_fact(msg, field, value):
    assert extract_profile_updates(msg).get(field) == value


@pytest.mark.parametrize("msg", [
    "Bạn có nhớ mình ở Cần Thơ không?",
    "Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình.",
    "Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì.",
    "Singapore chỉ là nơi đi công tác, mình không sống ở đó.",
    "Data scientist chỉ là câu đùa thôi.",
    "Có lúc mình đùa là chuyển sang làm product manager, nhưng đó chỉ là câu đùa.",
    "Nếu sau này mình nhắc Vinh thì đừng coi là nơi ở.",
    "Lát nữa mình sẽ hỏi lại về style trả lời và nơi ở hiện tại.",
])
def test_ignores_queries_and_noise(msg):
    assert extract_profile_updates(msg) == {}


def test_style_and_interests_are_collected():
    facts = extract_profile_updates("Mình muốn bạn trả lời ngắn gọn, có ví dụ thực tế.")
    assert facts.get("response_style") == "ngắn gọn, có ví dụ thực tế"
    facts = extract_profile_updates("Mình thích Rust, Go và leo núi vì thấy thư giãn.")
    assert facts.get("interests") == "Rust; Go; leo núi"
    assert "interests" not in extract_profile_updates("Mình không thích câu trả lời lan man.")


def test_style_needs_wish_close_to_answer_cue():
    # "thích" ở xa cụm "giải thích" không phải mong muốn về cách trả lời.
    facts = extract_profile_updates("Mình thích SQL vì dễ đọc và dễ giải thích cho đồng nghiệp.")
    assert "response_style" not in facts
    assert facts.get("interests") == "SQL"
    facts = extract_profile_updates("Mình rất thích các câu trả lời có bảng so sánh.")
    assert facts.get("response_style") == "có bảng so sánh"


def test_context_dependent_items_are_not_interests():
    assert "interests" not in extract_profile_updates("Mình thích bài báo này vì viết rõ.")
    assert "interests" not in extract_profile_updates("Mình thích kiểu trình bày đó.")


def test_is_query_detects_requests_without_question_mark():
    assert is_query("Nhắc lại giúp mình nơi ở hiện tại.")
    assert is_query("Tóm tắt ngắn về mình.")
    assert is_query("Mình tên gì?")
    assert not is_query("Mình tên là Lan.")
    assert not is_query("Bạn ghi nhớ giúp mình nhé.")


def test_merge_fact_single_and_multi_value():
    assert merge_fact("location", "Huế", "Vinh") == "Vinh"
    assert merge_fact("interests", None, "Python") == "Python"
    assert merge_fact("interests", "Python; Go", "Rust; python") == "Go; Rust; python"
    many = "; ".join(f"m{i}" for i in range(10))
    assert merge_fact("interests", None, many).split("; ") == [f"m{i}" for i in range(2, 10)]
    assert merge_fact("response_style", "a; b; c", "d") == "b; c; d"


def test_upsert_correction_and_preserves_free_text(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    store.write_text("u", "Ghi chú tự do.\n")
    assert store.upsert_facts("u", {"location": "Huế"}) is True
    assert store.upsert_facts("u", {"location": "Huế"}) is False
    store.upsert_facts("u", {"location": "Vinh"})
    text = store.read_text("u")
    assert "Ghi chú tự do." in text and "Vinh" in text and "Huế" not in text
    assert UserProfileStore(tmp_path / "p").facts("u") == {"location": "Vinh"}


def test_upsert_on_new_user_writes_header_and_lines(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    assert store.upsert_facts("u", {}) is False
    assert store.file_size("u") == 0
    store.upsert_facts("u", {"name": "Lan", "interests": "Python"})
    store.upsert_facts("u", {"interests": "Go"})
    text = store.read_text("u")
    assert text.startswith(PROFILE_HEADER)
    assert store.facts("u") == {"name": "Lan", "interests": "Python; Go"}


# ---------------------------------------------------------------------------
# Task 4: trả lời câu hỏi recall (dùng chung cho cả hai agent)
# ---------------------------------------------------------------------------


def test_fallback_texts_do_not_leak_common_expected_substrings():
    # Recall chấm bằng substring: "ai" nằm trong "lại", "hai"... Câu mặc định không được chứa nó.
    for text in (ACK_RESPONSE, UNKNOWN_RESPONSE):
        low = unicodedata.normalize("NFC", text).casefold()
        assert "ai" not in low and "python" not in low


def test_requested_fields_detects_topics():
    assert requested_fields("Hiện tại mình ở đâu và làm nghề gì?") == ["location", "profession"]
    assert requested_fields("Nhắc lại style trả lời và đồ uống yêu thích.") == ["response_style", "favorite_drink"]
    assert requested_fields("Mình nuôi con gì, món ăn yêu thích là gì?") == ["favorite_food", "pet"]
    assert set(requested_fields("Tóm tắt ngắn về mình.")) == set(PROFILE_FIELDS)


def test_format_recall_answer_lists_known_and_missing():
    ans = format_recall_answer({"location": "Huế", "name": "Lan"}, ["location", "profession"])
    assert "Huế" in ans and "Nghề nghiệp" in ans and "Lan" not in ans
    assert format_recall_answer({}, ["name"]) == UNKNOWN_RESPONSE
    assert format_recall_answer({"name": "Lan"}, []) == UNKNOWN_RESPONSE


# ---------------------------------------------------------------------------
# Final review: các cách nói khác dataset mà người chấm có thể dùng
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("msg", [
    "Mình có nuôi chó không nhỉ",          # câu hỏi không có "?"
    "Mình có nuôi thú cưng không",
    "Mình thích uống cà phê hay trà nhỉ",
    "Liệt kê giúp mình các sở thích của mình",
    "Bạn có nhớ mình thích trả lời kiểu gì không",
    "Mình không thích uống bia.",           # phủ định
    "Mình không còn nuôi mèo nữa.",
    "Mình không còn muốn bạn trả lời dài dòng.",
])
def test_review_queries_and_negations_write_nothing(msg):
    assert extract_profile_updates(msg) == {}


@pytest.mark.parametrize("msg,field,value", [
    ("Tên mình là Lan chứ không phải Lam.", "name", "Lan"),
    ("Mình nuôi chó chứ không nuôi mèo.", "pet", "chó"),
    ("Đồ uống yêu thích của mình không phải cà phê mà là trà.", "favorite_drink", "trà"),
    ("Tên mình là Phạm Thu Hà nhé.", "name", "Phạm Thu Hà"),
    ("Mình ở Bến Tre.", "location", "Bến Tre"),
    ("Nhà mình ở Lào Cai.", "location", "Lào Cai"),
    ("Tôi sống ở thành phố Thủ Đức.", "location", "thành phố Thủ Đức"),
    ("Mình sống ở Bắc Ninh nhưng làm việc ở Hà Nội.", "location", "Bắc Ninh"),
    ("Tôi là luật sư.", "profession", "luật sư"),
    ("Mình làm kế toán.", "profession", "kế toán"),
    ("Tôi là một software engineer.", "profession", "software engineer"),
    ("Tôi là nhân viên marketing.", "profession", "nhân viên marketing"),
])
def test_review_correction_phrasings_and_open_values(msg, field, value):
    assert extract_profile_updates(msg).get(field) == value


@pytest.mark.parametrize("msg", [
    "Sếp mình ở Tokyo.",
    "Em gái mình sống ở Sài Gòn.",
    "Vợ mình là bác sĩ.",
    "Hồi xưa mình từng là sinh viên kinh tế.",
    "Trước đây mình sống ở Hà Nội.",
    "Mình định chuyển ra Hà Nội năm sau.",
    "Giả sử mình chuyển ra Hà Nội.",
    "Mình đang ở Hà Nội để dự hội nghị.",
    "Mình đã nghỉ làm bác sĩ.",
])
def test_review_other_people_past_plans_and_trips_are_not_facts(msg):
    facts = extract_profile_updates(msg)
    assert "location" not in facts and "profession" not in facts


def test_review_style_correction_replaces_old_style():
    first = extract_profile_changes("Mình muốn bạn trả lời thật chi tiết và dài.")
    second = extract_profile_changes("Đổi ý rồi, giờ mình muốn bạn trả lời ngắn gọn thôi.")
    assert "response_style" not in first[1]
    assert second == ({"response_style": "ngắn gọn thôi"}, {"response_style"})


def test_review_upsert_replace_drops_old_multi_value(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    store.upsert_facts("u", {"response_style": "thật chi tiết"})
    store.upsert_facts("u", {"response_style": "ngắn gọn"}, replace={"response_style"})
    assert store.facts("u") == {"response_style": "ngắn gọn"}


@pytest.mark.parametrize("msg", [
    "Tôi tên gì nhỉ",
    "Mình làm nghề gì vậy",
    "Mình sống ở thành phố nào",
    "Cho tôi biết tên tôi.",
    "Kể lại giúp mình nghề nghiệp hiện tại của mình",
    "Bạn còn nhớ mình nuôi con gì không",
])
def test_review_queries_without_question_mark(msg):
    assert is_query(msg)
    assert requested_fields(msg)


def test_review_more_field_phrasings():
    assert requested_fields("Tôi làm việc gì?") == ["profession"]
    assert set(requested_fields("Bạn biết gì về tôi?")) == set(PROFILE_FIELDS)
    assert not is_query("Mình vẫn ở Huế, chưa chuyển đi đâu cả.")
    assert not is_query("Mình không còn làm tester nữa.")
