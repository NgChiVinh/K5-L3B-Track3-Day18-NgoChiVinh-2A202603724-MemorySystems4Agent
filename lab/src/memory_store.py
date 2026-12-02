from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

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


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    raise NotImplementedError


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    raise NotImplementedError


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed
        raise NotImplementedError

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.
        raise NotImplementedError

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        raise NotImplementedError
