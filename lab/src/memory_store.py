from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


PROFILE_FILENAME = "User.md"
META_FILENAME = "User.meta.json"  # bonus B2: last_seen/hits của từng fact (không đưa vào prompt)
PROFILE_HEADER = "# User Profile\n\n"
# Field nhiều giá trị: gộp và giữ N mục mới nhất. Field còn lại: giá trị mới ghi đè (correction).
MULTI_VALUE_LIMITS = {"response_style": 3, "interests": 8}
MULTI_VALUE_SEPARATOR = "; "
# Một dòng fact trong User.md: `- <Nhãn> (<field>): <giá trị>`.
_FACT_LINE = re.compile(r"^- .*?\((?P<field>[a-z_]+)\): (?P<value>.*)$", re.MULTILINE)

# Thư mục user "an toàn" được dùng nguyên tên: chữ thường, số, `_`, `-`.
_SAFE_USER_DIR = re.compile(r"^[a-z0-9_-]{1,64}$")
# Tên thiết bị dành riêng của Windows: không được dùng làm tên thư mục.
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}


def estimate_tokens(text: str) -> int:
    """Ước lượng token ~ 4 ký tự / token (sau khi bỏ khoảng trắng hai đầu).

    Dùng chung cho cả hai agent và benchmark để mọi con số cùng một thước đo.
    Đây là xấp xỉ, không phải tokenizer thật của model.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return math.ceil(len(stripped) / 4)


@dataclass
class UserProfileStore:
    """Lưu hồ sơ bền vững: mỗi user một file `<root_dir>/<user_dir>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user id → đường dẫn `User.md`, không bao giờ thoát khỏi `root_dir`.

        - ID an toàn (chữ thường/số/`_`/`-`, không phải tên reserved của Windows) dùng nguyên.
        - ID khác (có hoa, dấu, khoảng trắng, `/`, `..`, `C:`...) → slug + 12 ký tự sha256
          của ID gốc, nên hai ID khác nhau không dùng chung file (kể cả `UserA` vs `usera`
          trên Windows vốn không phân biệt hoa thường).
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_USER_DIR.match(user_id) and user_id not in _WINDOWS_RESERVED:
            dir_name = user_id
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "-", user_id.casefold()).strip("-")[:40] or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
            dir_name = f"{slug}-{digest}"
        root = Path(self.root_dir).resolve()
        path = (root / dir_name / PROFILE_FILENAME).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        """Nội dung `User.md`, hoặc chuỗi rỗng nếu user chưa có hồ sơ."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Ghi đè `User.md` (UTF-8, giữ nguyên newline để `file_size` đúng trên Windows)."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay lần xuất hiện đầu tiên của `search_text`; trả False nếu không tìm thấy."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        """Kích thước `User.md` theo byte (0 nếu chưa có)."""

        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng fact có cấu trúc trong `User.md` thành dict field → giá trị."""

        return {
            match.group("field"): match.group("value").strip()
            for match in _FACT_LINE.finditer(self.read_text(user_id))
            if match.group("field") in PROFILE_FIELDS
        }

    def upsert_facts(self, user_id: str, updates: dict[str, str], replace: set[str] | frozenset[str] = frozenset()) -> bool:
        """Thêm/cập nhật fact trong `User.md`; giữ nguyên mọi dòng text khác.

        Field đơn trị bị ghi đè (đây là cách xử lý correction); field đa trị được gộp qua
        `merge_fact`, trừ field nằm trong `replace` (người dùng đổi ý) thì thay hẳn.
        Chỉ ghi file khi nội dung thật sự đổi. Trả True nếu đã ghi.
        """

        clean = {
            key: normalize_text(value)
            for key, value in updates.items()
            if key in PROFILE_FIELDS and normalize_text(value)
        }
        if not clean:
            return False
        original = self.read_text(user_id)
        text = original if original.strip() else PROFILE_HEADER
        for key, value in clean.items():
            line_pattern = re.compile(rf"^- .*?\({key}\): (?P<value>.*)$", re.MULTILINE)
            match = line_pattern.search(text)
            old = match.group("value").strip() if match and key not in replace else None
            merged = merge_fact(key, old, value)
            line = f"- {PROFILE_FIELDS[key]} ({key}): {merged}"
            if match:
                text = text[: match.start()] + line + text[match.end() :]
            else:
                if not text.endswith("\n"):
                    text += "\n"
                text += line + "\n"
        if text == original:
            return False
        self.write_text(user_id, text)
        return True

    def remove_fact(self, user_id: str, key: str) -> bool:
        """Xóa dòng fact của `key` khỏi `User.md` (dùng cho memory decay). True nếu đã xóa."""

        match = re.compile(rf"^- .*?\({re.escape(key)}\): .*$\n?", re.MULTILINE).search(self.read_text(user_id))
        return bool(match) and self.edit_text(user_id, match.group(0), "")

    # --- Bonus B2: metadata cho memory decay, file riêng cạnh User.md ------------------------

    def meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name(META_FILENAME)

    def read_meta(self, user_id: str) -> dict[str, object]:
        """`{"turn": int, "facts": {field: {"last_seen": int, "hits": int}}}`; mặc định rỗng."""

        path = self.meta_path_for(user_id)
        if not path.exists():
            return {"turn": 0, "facts": {}}
        return json.loads(path.read_bytes().decode("utf-8"))

    def write_meta(self, user_id: str, meta: dict[str, object]) -> None:
        path = self.meta_path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def merge_fact(field: str, old: str | None, new: str) -> str:
    """Gộp giá trị fact cũ và mới.

    - Field đơn trị: trả `new` (fact mới thay fact cũ).
    - Field đa trị (`MULTI_VALUE_LIMITS`): nối các mục, mục lặp lại (không phân biệt hoa
      thường) được chuyển xuống cuối, chỉ giữ N mục mới nhất để hồ sơ không phình mãi.
    """

    if field not in MULTI_VALUE_LIMITS:
        return new
    items: list[str] = []
    for raw in (old or "", new or ""):
        for item in raw.split(MULTI_VALUE_SEPARATOR.strip()):
            item = item.strip()
            if not item:
                continue
            items = [existing for existing in items if existing.casefold() != item.casefold()]
            items.append(item)
    return MULTI_VALUE_SEPARATOR.join(items[-MULTI_VALUE_LIMITS[field] :])


# ---------------------------------------------------------------------------
# Bonus B2: memory decay có kiểm soát
# ---------------------------------------------------------------------------

# Tên là danh tính, không tự quên. Các field khác hết hạn nếu lâu không được nhắc/hỏi tới.
DECAY_PROTECTED_FIELDS = frozenset({"name"})
# Hạn = decay_after_turns × min(hits, MAX_DECAY_HITS): fact được nói/hỏi nhiều sống lâu hơn.
MAX_DECAY_HITS = 3


def apply_decay(meta_facts: dict[str, dict[str, int]], turn: int, decay_after_turns: int) -> list[str]:
    """Danh sách field đã quá hạn tại lượt `turn` (đồng hồ logic = số lượt của user).

    Một field hết hạn khi `turn - last_seen > decay_after_turns × min(hits, MAX_DECAY_HITS)`.
    Hàm thuần (không đọc/ghi file) để test được với thời gian xác định.
    """

    expired = []
    for key, info in meta_facts.items():
        if key in DECAY_PROTECTED_FIELDS:
            continue
        ttl = decay_after_turns * min(max(int(info.get("hits", 1)), 1), MAX_DECAY_HITS)
        if turn - int(info.get("last_seen", turn)) > ttl:
            expired.append(key)
    return expired


def touch_fact(meta_facts: dict[str, dict[str, int]], key: str, turn: int) -> None:
    """Đánh dấu fact vừa được nói lại hoặc được dùng để trả lời: làm mới và tăng `hits`."""

    info = meta_facts.setdefault(key, {"last_seen": turn, "hits": 0})
    info["last_seen"] = turn
    info["hits"] = int(info.get("hits", 0)) + 1


def mentioned_fields(facts: dict[str, str], message: str) -> list[str]:
    """Field có giá trị (hoặc một mục của field đa trị) xuất hiện lại trong tin nhắn."""

    folded = _fold(message)
    found = []
    for key, value in facts.items():
        items = [item.strip() for item in value.split(MULTI_VALUE_SEPARATOR.strip()) if item.strip()]
        if any(_fold(item) in folded for item in items):
            found.append(key)
    return found


# ---------------------------------------------------------------------------
# Trích fact từ lời người dùng (heuristic, deterministic)
# ---------------------------------------------------------------------------

# Câu hỏi / yêu cầu nhắc lại: không phải lời khẳng định, không được ghi thành fact.
_QUERY_START = re.compile(
    r"^(?:hãy\s+|bạn\s+)?(?:nhắc lại|tóm tắt|kể lại|nói lại|liệt kê|cho\s+(?:mình|tôi|em)\s+biết)\b",
    re.IGNORECASE,
)
_QUERY_ANY = re.compile(r"nhắc lại giúp|nhớ lại xem|là gì|là ai|ở đâu|như thế nào", re.IGNORECASE)
# Câu hỏi tiếng Việt thường kết thúc bằng tiểu từ nghi vấn, kể cả khi người dùng không gõ "?".
_QUESTION_END = re.compile(
    r"\b(?:không|chưa|nhỉ|vậy|(?<!như )thế|chứ|à|hả|sao|gì|nào|đâu)\s*[.!…]*$", re.IGNORECASE
)
# Câu điều kiện / giả định và câu nói về việc sẽ hỏi: không chứa fact hiện tại.
_HYPOTHETICAL_START = re.compile(r"^(?:nếu|khi nào)\b", re.IGNORECASE)
_META_TALK = re.compile(r"hỏi lại|sẽ hỏi", re.IGNORECASE)
# "X không phải A mà là B" → "X là B" trước khi trích (đính chính trong cùng câu).
_NOT_BUT = re.compile(r"\bkhông phải\s+(?:là\s+)?.+?\s+mà\s+", re.IGNORECASE)

# Tách mệnh đề để phủ định / nhiễu chỉ ảnh hưởng tới phần câu chứa nó.
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s+nhưng\s+", re.IGNORECASE)
_NEGATION = re.compile(r"không còn|chứ không|không phải|không sống|không ở|đừng", re.IGNORECASE)
# Mệnh đề nói về người khác ("sếp mình", "vợ tôi"...) không phải fact của người dùng.
_OTHER_PERSON = re.compile(
    r"\b(?:sếp|vợ|chồng|bố|mẹ|ba|má|anh|chị|em gái|em trai|bạn|con|đồng nghiệp|người yêu|ông|bà|cô|chú|bác|cháu)"
    r"\s+(?:của\s+)?(?:mình|tôi)\b",
    re.IGNORECASE,
)
# Quá khứ, dự định, giả định: không phải trạng thái hiện tại.
_NOT_CURRENT = re.compile(
    r"\btừng\b|trước đây|hồi xưa|hồi trước|lúc đầu|giả sử|\bsẽ\b|(?:dự\s+)?định\s+(?:chuyển|sống|ở|làm|đi|về)"
    r"|muốn\s+chuyển|đã nghỉ|nghỉ làm|nghỉ việc",
    re.IGNORECASE,
)
# Phủ định đứng trước cue của đồ uống / món ăn / thú cưng ("không thích uống", "không còn nuôi").
_SIMPLE_NEGATION = re.compile(r"\b(?:không|chẳng|chưa|đừng|hết|bỏ)\b", re.IGNORECASE)

_LOCATION_NOISE = re.compile(
    r"họp|hội nghị|hội thảo|công tác|du lịch|đối tác|khách hàng|đi chơi|thăm|đùa|ví dụ", re.IGNORECASE
)
_LOCATION_CUE = re.compile(r"(?:\bở|\btại|\bsang|\bchuyển\s+(?:ra|vào|về|đến))\s+$", re.IGNORECASE)
# "làm việc ở / học ở" yếu hơn "sống ở": cùng tin nhắn thì ưu tiên nơi sống.
_WEAK_LOCATION_CUE = re.compile(r"(?:làm việc|làm|học)\s+(?:ở|tại)\s+$", re.IGNORECASE)
_LOCATION_FALLBACK_CUE = re.compile(
    r"(?:\b(?:mình|tôi|em)\s+(?:(?:hiện|đang|vẫn)\s+)*(?:sống\s+)?(?:ở|tại)"
    r"|\bsống\s+(?:ở|tại)|\bhiện\s+(?:đang\s+)?ở|\bđang\s+ở"
    r"|\bnhà\s+(?:của\s+)?(?:mình|tôi|em)\s+ở)\s+"
    r"(?P<prefix>(?:thành phố|tỉnh|quận|huyện|tp\.?)\s+)?",
    re.IGNORECASE,
)

_QUALIFIER = r"(?:\s+(?!(?:ở|tại|cho|của|với|và|nhưng|nữa|nhé|nha|ạ|rồi|thôi|ấy|đó|này)\b)\w+){0,2}"
_JOB_TITLE = (
    r"(?:[A-Za-z][A-Za-z0-9/+.-]*\s+){0,2}"
    r"(?:engineer|developer|manager|scientist|designer|analyst|architect|researcher|tester|intern"
    r"|founder|consultant|specialist|administrator|officer|lead|freelancer)\b"
    rf"|(?:kỹ sư|kiến trúc sư|nhân viên|chuyên viên|sinh viên|giáo viên|giảng viên){_QUALIFIER}"
    r"|luật sư|dược sĩ|bác sĩ|nha sĩ|y tá|điều dưỡng|kế toán|kiểm toán|nhà báo|phóng viên"
    r"|lập trình viên|nhà thiết kế|nhà nghiên cứu|học sinh"
)
_JOB = re.compile(
    rf"\b(?:làm(?:\s+nghề)?|là|sang)\s+(?:một\s+|nghề\s+)?(?P<value>{_JOB_TITLE})", re.IGNORECASE
)

_NAME = re.compile(r"\btên\s+(?:(?:của\s+)?(?:mình|tôi|em)\s+)?là\s+(?P<value>.+)$", re.IGNORECASE)
_DRINK = re.compile(
    r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+(?P<value>.+)$|\bthích uống\s+(?P<value2>.+)$",
    re.IGNORECASE,
)
_FOOD = re.compile(r"\bmón(?:\s+ăn)?\s+yêu thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+(?P<value>.+)$", re.IGNORECASE)
_PET = re.compile(r"\bnuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?(?P<value>.+)$", re.IGNORECASE)

# Style trả lời: cần động từ mong muốn khẳng định (không tính "không thích", "giải thích").
_STYLE_WISH = re.compile(r"(?<!không )(?<!giải )(?:muốn|thích)|\bhãy\b|\bstyle\b", re.IGNORECASE)
_STYLE_CUE = re.compile(r"trả lời|giải thích", re.IGNORECASE)
_STYLE_MAX_GAP_WORDS = 3
_STYLE_NEGATION = re.compile(r"\b(?:không|đừng|chẳng)\b", re.IGNORECASE)
# Câu đổi ý về style → thay toàn bộ style cũ thay vì gộp thêm.
_STYLE_REPLACE = re.compile(r"\b(?:giờ|bây giờ|đổi ý|thay vì|không còn|từ nay)\b", re.IGNORECASE)
# Cụm chỉ định ("bài này", "kiểu đó") phụ thuộc ngữ cảnh → không phải sở thích ổn định.
_DEMONSTRATIVE = re.compile(r"\b(?:này|đó|kia|ấy)\b", re.IGNORECASE)

# Bonus B1 — độ tin cậy của fact. Chỉ fact có điểm >= `LabConfig.confidence_threshold` được ghi.
BASE_CONFIDENCE = {
    "name": 0.9,
    "location": 0.85,
    "profession": 0.85,
    "response_style": 0.8,
    "interests": 0.75,
    "favorite_drink": 0.85,
    "favorite_food": 0.85,
    "pet": 0.85,
}
WEAK_LOCATION_CONFIDENCE = 0.75  # "làm việc ở X" chưa chắc là nơi ở
HEDGE_FACTOR = 0.5
EMPHASIS_CONFIDENCE = 0.95
_HEDGE = re.compile(
    r"hình như|chắc là|có lẽ|không chắc|chưa chắc|(?:mình|tôi) nghĩ là|đoán là|nghe nói", re.IGNORECASE
)
_EMPHASIS = re.compile(r"đính chính|thực ra|chính xác là|chắc chắn|nhớ là|nhớ giúp|nhớ kỹ", re.IGNORECASE)
_INTEREST = re.compile(
    r"\b(?:mình|tôi)\s+(?:(?!không\b)\w+\s+){0,2}?"
    r"(?:(?<!giải )thích(?!\s+uống)|quan tâm(?:\s+nhiều)?\s+(?:đến|tới|về))\s+(?P<value>.+)$",
    re.IGNORECASE,
)

# Từ dừng cắt đuôi giá trị ("trà chứ không phải cà phê" → "trà").
_VALUE_STOP = re.compile(r"\s+(?:và|nhưng|vì|để|khi|chứ|mà)\b.*$", re.IGNORECASE)
_NAME_STOP = re.compile(r"\s+(?:và|nhưng|hiện|đang|chứ|mà)\b.*$", re.IGNORECASE)
# Tiểu từ cuối câu không thuộc giá trị ("Phạm Thu Hà nhé" → "Phạm Thu Hà").
_TRAILING_PARTICLES = re.compile(r"(?:\s+(?:nhé|nha|ạ|nhỉ|rồi|nữa|đấy|luôn))+$", re.IGNORECASE)
_QUESTION_WORDS = {"gì", "đâu", "nào", "ai", "sao", "không", "chưa", "nhỉ", "vậy", "hả", "à"}


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _sentence_is_query(sentence: str) -> bool:
    stripped = sentence.strip()
    return (
        stripped.endswith("?")
        or bool(_QUERY_START.match(stripped))
        or bool(_QUERY_ANY.search(stripped))
        or bool(_QUESTION_END.search(stripped))
    )


def is_query(text: str) -> bool:
    """True nếu tin nhắn có câu hỏi hoặc yêu cầu nhắc lại (kể cả khi không có dấu `?`)."""

    return any(_sentence_is_query(sentence) for sentence in split_sentences(text))


def _assertive_sentences(message: str) -> list[str]:
    """Các câu khẳng định có thể chứa fact: bỏ câu hỏi, câu giả định và câu nói về việc sẽ hỏi."""

    result = []
    for sentence in split_sentences(message):
        if _sentence_is_query(sentence) or _HYPOTHETICAL_START.match(sentence) or _META_TALK.search(sentence):
            continue
        result.append(_NOT_BUT.sub("", sentence))
    return result


def _clauses(sentence: str) -> list[str]:
    return [clause.strip() for clause in _CLAUSE_SPLIT.split(sentence) if clause.strip()]


def _clean_value(value: str, stop: re.Pattern[str] = _VALUE_STOP, max_words: int = 8) -> str:
    value = stop.sub("", normalize_text(value))
    value = _TRAILING_PARTICLES.sub("", value.strip(" .,;:!?\"'()"))
    value = value.strip(" .,;:!?\"'()")
    if not value or len(value.split()) > max_words:
        return ""
    words = [_fold(word) for word in value.split()]
    if words[0] in _QUESTION_WORDS or words[-1] in _QUESTION_WORDS:
        return ""
    return value


def _extract_name(clause: str) -> str:
    match = _NAME.search(clause)
    return _clean_value(match.group("value"), _NAME_STOP, max_words=5) if match else ""


def _extract_location(clause: str) -> tuple[str, bool]:
    """(nơi ở hợp lệ cuối cùng trong mệnh đề, có phải cue mạnh "sống/ở" không)."""

    if _LOCATION_NOISE.search(clause):
        return "", False
    chosen, strong, previous_end = "", False, 0
    known = find_known_locations(clause)
    for name, start in known:
        segment = clause[previous_end:start]
        previous_end = start + len(name)
        if _NEGATION.search(segment) or not _LOCATION_CUE.search(clause[:start]):
            continue
        chosen, strong = name, not _WEAK_LOCATION_CUE.search(clause[:start])
    if known:
        return chosen, strong
    # Địa danh ngoài danh sách có sẵn: các từ viết hoa (hoặc số: "quận 7") liền sau cue nơi ở.
    for match in _LOCATION_FALLBACK_CUE.finditer(clause):
        if _NEGATION.search(clause[: match.start()]):
            continue
        words = []
        for word in clause[match.end() :].split():
            word = word.strip(".,;:!?")
            if not word or not (word[0].isupper() or word[0].isdigit()):
                break
            words.append(word)
        if words:
            prefix = (match.group("prefix") or "").strip()
            chosen, strong = " ".join([prefix, *words]).strip(), True
    return chosen, strong


def _extract_profession(clause: str) -> str:
    """Nghề hợp lệ cuối cùng trong mệnh đề (bỏ nghề bị phủ định hoặc nằm trong câu đùa)."""

    if "đùa" in _fold(clause):
        return ""
    chosen, previous_end = "", 0
    for match in _JOB.finditer(clause):
        segment = clause[previous_end : match.start()]
        previous_end = match.end()
        if _NEGATION.search(segment):
            continue
        chosen = _TRAILING_PARTICLES.sub("", normalize_text(match.group("value")))
    return chosen


def _extract_simple(pattern: re.Pattern[str], clause: str) -> str:
    match = pattern.search(clause)
    if not match or _SIMPLE_NEGATION.search(clause[: match.start()]):
        return ""
    raw = match.groupdict().get("value") or match.groupdict().get("value2") or ""
    return _clean_value(raw)


def _extract_style(sentence: str) -> str:
    cues = list(_STYLE_CUE.finditer(sentence))
    if not cues:
        return ""
    last = cues[-1]
    wishes = list(_STYLE_WISH.finditer(sentence[: last.start()]))
    # Động từ mong muốn phải đứng gần cụm "trả lời/giải thích" (tối đa 3 từ ở giữa),
    # nếu không "thích" có thể đang nói về chuyện khác trong cùng câu.
    if not wishes or len(sentence[wishes[-1].end() : last.start()].split()) > _STYLE_MAX_GAP_WORDS:
        return ""
    # Phủ định trong cùng mệnh đề trước động từ mong muốn: "không còn muốn ...".
    clause_start = max(sentence.rfind(",", 0, wishes[-1].start()), sentence.rfind(";", 0, wishes[-1].start())) + 1
    if _STYLE_NEGATION.search(sentence[clause_start : wishes[-1].start()]):
        return ""
    value = normalize_text(sentence[last.end() :]).strip(" .;:!?").replace(";", ",")
    if not value or _fold(value.split()[0]) in {"và", "mình", "bạn", "của", "như"}:
        return ""
    return value[:100].rstrip()


def _extract_interests(sentence: str) -> list[str]:
    match = _INTEREST.search(sentence)
    if not match or _OTHER_PERSON.search(sentence[: match.end()]):
        return []
    raw = re.sub(r"\s+(?:vì|để|khi)\b.*$", "", match.group("value"), flags=re.IGNORECASE)
    items = []
    for item in re.split(r",|\s+và\s+", raw):
        item = normalize_text(item).strip(" .;:!?")
        if not item or len(item.split()) > 6 or _STYLE_CUE.search(item) or _DEMONSTRATIVE.search(item):
            continue
        items.append(item)
    return items


def _sentence_confidence(sentence: str, base: float) -> float:
    """Độ tin cậy của fact theo cách nói: rào đón hạ điểm, nhấn mạnh/đính chính nâng điểm."""

    if _HEDGE.search(sentence):
        return round(base * HEDGE_FACTOR, 3)
    if _EMPHASIS.search(sentence):
        return max(base, EMPHASIS_CONFIDENCE)
    return base


def extract_profile_scored(message: str) -> tuple[dict[str, str], set[str], dict[str, float]]:
    """Trích fact + tập field cần *thay thế* + độ tin cậy (0–1) của từng fact (bonus B1).

    - Bỏ câu hỏi (kể cả không có "?" nhưng có tiểu từ nghi vấn), yêu cầu nhắc lại, câu giả định,
      câu nói về việc sẽ hỏi. "không phải A mà là B" được hiểu là B.
    - Mỗi mệnh đề xử lý riêng. Field đơn trị bỏ qua mệnh đề nói về người khác ("sếp mình"),
      về quá khứ/dự định ("trước đây", "định chuyển"), hoặc nhiễu (đi họp, công tác, đùa).
    - Địa danh/nghề sau "không còn", "chứ không" bị bỏ; nhiều giá trị → lấy giá trị hợp lệ cuối.
      Với nơi ở, cue "sống ở" được ưu tiên hơn "làm việc ở" trong cùng tin nhắn.
    - `response_style`, `interests` là field đa trị (nối bằng "; "); style kèm "giờ/đổi ý/
      không còn" được đánh dấu thay thế toàn bộ style cũ.
    - Độ tin cậy = `BASE_CONFIDENCE[field]` (cue yếu như "làm việc ở" thấp hơn "sống ở"),
      × `HEDGE_FACTOR` nếu câu rào đón ("hình như", "chắc là", "có lẽ", "không chắc"...),
      hoặc nâng lên `EMPHASIS_CONFIDENCE` nếu câu nhấn mạnh/đính chính.
    """

    facts: dict[str, str] = {}
    scores: dict[str, float] = {}
    replace: set[str] = set()
    strong_location, weak_location = "", ""
    strong_score, weak_score = 0.0, 0.0
    styles: list[str] = []
    interests: list[str] = []
    style_score = interest_score = 0.0
    for sentence in _assertive_sentences(message):
        for clause in _clauses(sentence):
            if _OTHER_PERSON.search(clause) or _NOT_CURRENT.search(clause):
                continue
            location, strong = _extract_location(clause)
            if location and strong:
                strong_location = location
                strong_score = _sentence_confidence(sentence, BASE_CONFIDENCE["location"])
            elif location:
                weak_location = location
                weak_score = _sentence_confidence(sentence, WEAK_LOCATION_CONFIDENCE)
            for key, value in (
                ("name", _extract_name(clause)),
                ("profession", _extract_profession(clause)),
                ("favorite_drink", _extract_simple(_DRINK, clause)),
                ("favorite_food", _extract_simple(_FOOD, clause)),
                ("pet", _extract_simple(_PET, clause)),
            ):
                if value:
                    facts[key] = value
                    scores[key] = _sentence_confidence(sentence, BASE_CONFIDENCE[key])
        style = _extract_style(sentence)
        if style:
            styles.append(style)
            style_score = _sentence_confidence(sentence, BASE_CONFIDENCE["response_style"])
            if _STYLE_REPLACE.search(sentence):
                replace.add("response_style")
        found = _extract_interests(sentence)
        if found:
            interests.extend(found)
            interest_score = _sentence_confidence(sentence, BASE_CONFIDENCE["interests"])
    if strong_location:
        facts["location"], scores["location"] = strong_location, strong_score
    elif weak_location:
        facts["location"], scores["location"] = weak_location, weak_score
    if styles:
        facts["response_style"] = merge_fact("response_style", None, MULTI_VALUE_SEPARATOR.join(styles))
        scores["response_style"] = style_score
    if interests:
        facts["interests"] = merge_fact("interests", None, MULTI_VALUE_SEPARATOR.join(interests))
        scores["interests"] = interest_score
    return facts, replace, scores


def extract_profile_changes(message: str) -> tuple[dict[str, str], set[str]]:
    """Trích fact + tập field cần thay thế (không lọc theo độ tin cậy)."""

    facts, replace, _ = extract_profile_scored(message)
    return facts, replace


def confident_changes(message: str, threshold: float) -> tuple[dict[str, str], set[str]]:
    """Chỉ giữ fact có độ tin cậy >= `threshold` (bonus B1)."""

    facts, replace, scores = extract_profile_scored(message)
    kept = {key: value for key, value in facts.items() if scores.get(key, 0.0) >= threshold}
    return kept, {key for key in replace if key in kept}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ lời khẳng định của người dùng → dict field → giá trị.

    Xem `extract_profile_scored` cho quy tắc; hàm này bỏ phần đánh dấu thay thế và độ tin cậy.
    """

    return extract_profile_changes(message)[0]


def apply_fact_changes(facts: dict[str, str], updates: dict[str, str], replace: set[str]) -> dict[str, str]:
    """Áp `updates` vào dict fact: field trong `replace` bị thay, field khác qua `merge_fact`."""

    result = dict(facts)
    for key, value in updates.items():
        result[key] = merge_fact(key, None if key in replace else result.get(key), value)
    return result


# ---------------------------------------------------------------------------
# Trả lời câu hỏi recall từ một dict fact (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

ACK_RESPONSE = "Đã ghi nhận."
# Không chứa các chuỗi hay gặp trong expected (vd. "ai" ⊂ "lại") để không phồng điểm recall.
UNKNOWN_RESPONSE = "Mình chưa có thông tin đó trong cuộc trò chuyện này."

_FIELD_QUESTIONS = {
    "name": r"\btên\b|là ai",
    "location": r"ở đâu|nơi ở|đang sống|sống ở|còn ở|đang ở|thành phố nào|tỉnh nào",
    "profession": r"nghề|làm gì|làm việc gì|công việc",
    "response_style": r"\bstyle\b|kiểu trả lời|cách trả lời|trả lời như|trả lời mình thích",
    "interests": r"quan tâm|sở thích",
    "favorite_drink": r"uống",
    "favorite_food": r"\bmón\b|ăn gì",
    "pet": r"\bnuôi\b|thú cưng",
}
_FIELD_QUESTION_PATTERNS = {key: re.compile(pattern) for key, pattern in _FIELD_QUESTIONS.items()}
_WHOLE_PROFILE_QUESTION = re.compile(r"tóm tắt|về (?:mình|tôi|em)|(?:mình|tôi|em) là ai|biết gì về")


def requested_fields(message: str) -> list[str]:
    """Các field mà câu hỏi nhắc tới, theo thứ tự `PROFILE_FIELDS`.

    Câu kiểu "Tóm tắt về mình" mà không nêu field cụ thể → hỏi toàn bộ hồ sơ.
    """

    folded = _fold(message)
    fields = [key for key in PROFILE_FIELDS if _FIELD_QUESTION_PATTERNS[key].search(folded)]
    if not fields and _WHOLE_PROFILE_QUESTION.search(folded):
        return list(PROFILE_FIELDS)
    return fields


def format_recall_answer(facts: dict[str, str], fields: list[str]) -> str:
    """Câu trả lời ngắn chỉ gồm các field được hỏi; không lặp lại nội dung câu hỏi."""

    known = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in fields if facts.get(key)]
    if not known:
        return UNKNOWN_RESPONSE
    answer = "; ".join(known) + "."
    missing = [PROFILE_FIELDS[key] for key in fields if not facts.get(key)]
    if missing:
        answer += " Chưa có thông tin: " + ", ".join(missing) + "."
    return answer


def facts_from_messages(messages: list[dict[str, str]], threshold: float = 0.0) -> dict[str, str]:
    """Gộp fact từ các message user theo thứ tự (fact sau ghi đè/gộp fact trước).

    `threshold` (bonus B1): bỏ fact có độ tin cậy thấp hơn ngưỡng, giống Advanced.
    """

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        facts = apply_fact_changes(facts, *confident_changes(message.get("content", ""), threshold))
    return facts


SUMMARY_NOTE_WORDS = 12


def _note_for(content: str) -> str:
    """Ghi chú ngắn cho một message cũ: 12 từ đầu (+ "…" nếu bị cắt)."""

    words = normalize_text(content).split()
    note = " ".join(words[:SUMMARY_NOTE_WORDS])
    return note + "…" if len(words) > SUMMARY_NOTE_WORDS else note


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        ordered = [f"{PROFILE_FIELDS[key]}={facts[key]}" for key in PROFILE_FIELDS if key in facts]
        parts.append("Fact đã nén: " + "; ".join(ordered))
    if notes:
        parts.append("Ý chính trước đó: " + " | ".join(notes))
    return "\n".join(parts)


def _fold_messages(
    messages: list[dict[str, str]], facts: dict[str, str], notes: list[str], max_items: int
) -> tuple[dict[str, str], list[str]]:
    """Gộp fact + ghi chú của các message user vào trạng thái summary đã có."""

    facts = dict(facts)
    notes = list(notes)
    for message in messages:
        if message.get("role") != "user":
            continue  # câu trả lời của agent không mang fact mới của người dùng
        facts = apply_fact_changes(facts, *extract_profile_changes(message.get("content", "")))
        note = _note_for(message.get("content", ""))
        if note:
            notes.append(note)
    return facts, notes[-max_items:] if max_items > 0 else []


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic các message cũ.

    Gồm hai phần: fact ổn định trích từ lời người dùng (dùng cùng extractor với `User.md`)
    và tối đa `max_items` ghi chú ngắn (12 từ đầu mỗi message). Không gọi LLM.
    """

    facts, notes = _fold_messages(messages, {}, [], max_items)
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread: giữ `keep_messages` message gần nhất, nén phần cũ vào summary.

    Kích hoạt khi token(summary) + token(messages) > `threshold_tokens` và còn message cũ để nén.
    Ngưỡng là điều kiện kích hoạt, không phải trần: recent messages dài vẫn được giữ nguyên.
    Summary kế thừa fact/ghi chú của summary trước nên fact cũ không mất qua nhiều lần nén.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        )

    def _context_tokens(self, thread: dict[str, object]) -> int:
        messages = thread["messages"]
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(self.keep_messages, 0)
        if self._context_tokens(thread) <= self.threshold_tokens or len(thread["messages"]) <= keep:
            return
        cut = len(thread["messages"]) - keep
        old, thread["messages"] = thread["messages"][:cut], thread["messages"][cut:]
        thread["facts"], thread["notes"] = _fold_messages(
            old, thread["facts"], thread["notes"], self.max_summary_notes
        )
        thread["summary"] = _render_summary(thread["facts"], thread["notes"])
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(message) for message in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0


# ---------------------------------------------------------------------------
# Bonus B3: tiện ích live mode (không import SDK; model được truyền vào từ agent)
# ---------------------------------------------------------------------------

_LIVE_ROLES = {"user": "human", "assistant": "ai"}


def new_live_stats() -> dict[str, float]:
    """Bộ đếm cho live mode: số lần gọi, lỗi, tổng thời gian, input token provider báo về."""

    return {"calls": 0, "errors": 0, "seconds": 0.0, "provider_input_tokens": 0}


def to_live_messages(messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Chuyển message nội bộ (`role`/`content`) sang tuple (role, text) mà chat model LangChain nhận."""

    return [(_LIVE_ROLES.get(item["role"], item["role"]), item["content"]) for item in messages]


def invoke_live(model, messages: list[tuple[str, str]], stats: dict[str, float]) -> str | None:
    """Gọi chat model; trả text, hoặc None nếu lỗi/rỗng (agent sẽ dùng câu offline thay thế)."""

    from model_provider import input_tokens_from_usage, message_text

    started = time.perf_counter()
    stats["calls"] += 1
    try:
        answer = model.invoke(messages)
    except Exception:  # mạng/ server model lỗi: không làm hỏng lượt hội thoại
        stats["errors"] += 1
        return None
    finally:
        stats["seconds"] += time.perf_counter() - started
    reported = input_tokens_from_usage([answer])
    if reported is not None:
        stats["provider_input_tokens"] += reported
    text = unicodedata.normalize("NFC", message_text(answer)).strip()  # giữ xuống dòng / bullet
    if not text:
        stats["errors"] += 1
        return None
    return text
