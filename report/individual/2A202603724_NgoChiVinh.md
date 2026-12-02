# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Ngô Chí Vĩnh
- MSSV: 2A202603724
- Link repo và commit code đã chạy: https://github.com/NgChiVinh/K5-L3B-Track3-Day18-NgoChiVinh-2A202603724-MemorySystems4Agent — commit code `7676644` (log trong `lab/results/` được sinh từ commit này; live log cần Ollama, xem mục B3).
- Môi trường: Windows 11, Python 3.12.10, venv `.venv`, chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Không dùng API key, mạng hay GPU.

Lệnh tái hiện (Git Bash, từ root repo):

```bash
python -m venv .venv && source .venv/Scripts/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail && export PYTHONIOENCODING=utf-8
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
```

Log được lưu bằng `tee` của Git Bash thay vì `Tee-Object` vì PowerShell 5.1 ghi file UTF-16.

## Thiết kế CP1–CP3

**Ba lớp memory, tách rõ trách nhiệm** (toàn bộ helper dùng chung nằm ở `lab/src/memory_store.py`):

| Lớp | Nơi lưu | Vòng đời | Hàm chính |
|---|---|---|---|
| Short-term (recent messages) | RAM, theo thread | trong một instance | `CompactMemoryManager.append/context` |
| Persistent profile | `state/profiles/<user>/User.md` | qua instance mới, thread mới | `UserProfileStore.facts/upsert_facts` |
| Compact summary | RAM, theo thread | trong một instance | `CompactMemoryManager` + `summarize_messages` |

- **Estimator** `estimate_tokens`: `ceil(len(text.strip()) / 4)`, chuỗi rỗng = 0. Dùng chung cho cả hai agent và benchmark nên mọi cột token cùng một thước đo. Đây là xấp xỉ, không phải tokenizer thật.
- **Định dạng `User.md`**: header `# User Profile`, mỗi fact một dòng `- <Nhãn> (<field>): <giá trị>`, ví dụ `- Nơi ở hiện tại (location): Huế`. Đọc được bằng mắt, parse được bằng regex (`facts()`), và `upsert_facts` chỉ thay đúng dòng của field nên mọi text khác trong file được giữ nguyên.
- **Correction**: field đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) luôn bị ghi đè bởi giá trị mới → file không còn giá trị cũ, nên câu trả lời không thể nhắc lại fact hết hiệu lực. Field đa trị (`response_style` giữ 3, `interests` giữ 8 mục mới nhất) được gộp; nếu câu có “giờ / đổi ý / không còn / từ nay” thì style cũ bị thay hẳn.
- **Trích fact** `extract_profile_changes` (heuristic, deterministic): tách câu → bỏ câu hỏi (dấu `?`, tiểu từ nghi vấn cuối câu như “không/nhỉ/vậy”, yêu cầu “nhắc lại/tóm tắt/cho mình biết”), câu giả định (“Nếu…”), câu kể việc sẽ hỏi → viết lại “không phải A mà là B” thành “là B” → tách mệnh đề theo `, ; :` và “nhưng”. Trong mỗi mệnh đề:
  - bỏ nếu nói về người khác (“sếp mình”, “vợ tôi”), về quá khứ/dự định (“trước đây”, “từng”, “định chuyển”, “giả sử”);
  - nơi ở: địa danh đứng sau cue “ở/tại/sang/chuyển ra…”, bỏ địa danh đứng sau “không còn/chứ không/không phải”, bỏ mệnh đề có nhiễu (“họp”, “công tác”, “hội nghị”, “đùa”, “ví dụ”); “sống ở” được ưu tiên hơn “làm việc ở”; địa danh ngoài danh sách `vi_text` lấy theo từ viết hoa sau “sống ở / mình ở / nhà mình ở”;
  - nghề: chức danh sau “làm/là/sang”, cùng quy tắc phủ định; mệnh đề có “đùa” bị bỏ;
  - giá trị được cắt ở “và/nhưng/chứ/mà/vì…” và tiểu từ cuối (“nhé/ạ”); giá trị là từ hỏi bị loại.
- **Tách user/thread**: Baseline lưu lịch sử theo `thread_id`. Advanced khóa compact memory theo `(user_id, thread_id)` nên hai user dùng trùng tên thread không lẫn lịch sử; counter công khai vẫn theo `thread_id` như interface.
- **Bảo vệ đường dẫn** `UserProfileStore.path_for`: ID chỉ gồm `[a-z0-9_-]` dùng nguyên; ID khác (hoa/thường, dấu, `../`, `C:/`, tên reserved Windows như `CON`) thành `slug-<12 ký tự sha256>`, sau đó kiểm tra đường dẫn đã `resolve()` nằm trong `root_dir`. ID rỗng → `ValueError`. Ghi file bằng byte UTF-8 để Windows không đổi `\n` → `\r\n` (nếu không `file_size` sai).
- **Thứ tự một lượt của Advanced** (`AdvancedAgent._reply_offline`): trích fact → ghi `User.md` → append user → đo prompt → sinh response → append assistant → cộng counter. Prompt = token(`User.md`) + token(summary) + token(recent messages); message hiện tại đã nằm trong recent nên được tính đúng một lần.
- **Compact** (`CompactMemoryManager.append`): khi token(summary) + token(messages) > ngưỡng và còn message cũ hơn `keep_messages`, phần cũ được nén: fact của các message user cũ gộp vào `facts` của thread, thêm ghi chú 12 từ đầu mỗi message (giữ 6 ghi chú), summary được render lại từ fact + ghi chú **cũ và mới**, nên fact từ lần nén trước không mất. Ngưỡng là điều kiện kích hoạt, không phải trần.
- **Response offline**: hai agent dùng chung `format_recall_answer` và `requested_fields`, chỉ khác nguồn fact: Baseline lấy từ lịch sử thread hiện tại, Advanced đọc `User.md`. Câu khẳng định nhận “Đã ghi nhận.” Nhờ vậy chênh lệch trên benchmark chỉ đến từ lớp memory.

## Hai bảng benchmark CP4

Từ `lab/results/benchmark.txt` (offline, `compact_threshold_tokens=600`, `compact_keep_messages=4`, estimator `ceil(chars/4)`):

**Standard** — 10 conversations / 101 turns / 14 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2247 | 10214 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2367 | 23278 | 1.000 | 5.00 | 612 | 0 |

**Long-Context Stress** — 1 conversation / 16 turns / 3 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2635 | 21569 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2777 | 9623 | 1.000 | 4.33 | 572 | 12 |

**Cách tính** (`lab/src/benchmark.py`):

- **Recall** `recall_points`: chuẩn hóa NFC + `casefold()` cho cả answer và chuỗi kỳ vọng; đủ tất cả = 1, một phần = 0.5, không có hoặc expected rỗng = 0. Cột là trung bình theo câu.
- **Quality 0–5** `heuristic_quality`: `3 × coverage + 1 (câu trả lời có nội dung, không phải “Đã ghi nhận.”/“chưa có thông tin”) + 1 (gọn: ≤ 60 token)`; answer rỗng = 0. coverage = tỷ lệ chuỗi kỳ vọng xuất hiện. Đây là heuristic offline, **không** phải đánh giá ngữ nghĩa của một LLM: nó không phát hiện câu trả lời chứa thêm fact sai. Baseline được 1.00 vì câu “chưa có thông tin” ngắn (điểm gọn) nhưng không có nội dung. Stress Advanced 4.33 vì 2/3 câu liệt kê style dài hơn 60 token.
- **Agent tokens only**: tổng token user + assistant của mọi lượt (training + recall), mỗi message một lần.
- **Prompt tokens processed**: tổng context thực sự dùng ở từng lượt (Baseline: toàn bộ lịch sử thread; Advanced: profile + summary + recent).
- **Compactions / memory growth**: cộng trên mọi thread của suite (training và recall); growth = tổng (kích thước `User.md` sau − trước) của mọi user trong suite.
- **Giao thức**: mỗi conversation dùng một training thread; ngay sau đó mỗi câu recall dùng một thread mới riêng; agent chỉ nhận `question`, `expected_contains` chỉ đi vào hàm chấm. Mỗi suite tạo agent mới với `TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), nên chạy lại luôn bắt đầu sạch và không đụng `state/` thật.
- **Lặp lại**: chạy `python lab/src/benchmark.py` hai lần trên commit `7676644`, `diff` hai output → giống hệt nhau từng byte.

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced ghi fact vào `User.md` trên đĩa, nên một `AdvancedAgent` mới cùng `state_dir`, hỏi ở thread mới, vẫn đọc được hồ sơ (test `test_cross_session_recall`, autograder `test_advanced_recalls_after_instance_restart`). Baseline chỉ có lịch sử trên RAM theo thread nên recall chéo phiên = 0.
- **Advanced tốn hơn ở hội thoại ngắn**: ở Standard, prompt của Advanced là 23278 so với 10214 của Baseline (gấp ~2.3 lần). Mỗi conversation chỉ có ~10 lượt ngắn, lịch sử Baseline còn nhỏ, trong khi Advanced mang `User.md` (~600 byte ≈ 150 token) vào **mọi** lượt, kể cả 14 lượt recall. Chưa có compaction nào vì lịch sử mỗi thread chưa vượt 600 token. Đây là chi phí thật của persistent memory khi hội thoại ngắn.
- **Compact ở thread dài**: ở Stress, mỗi lượt ~150 token. Prompt Baseline tăng gần bậc hai theo số lượt (21569), còn Advanced nén 12 lần và chỉ mang summary + 4 message gần nhất (9623, **giảm ~55%**), dù vẫn cộng thêm profile. Token hội thoại gần như bằng nhau (2635 và 2777); phần chênh nhỏ đến từ câu trả lời recall có nội dung của Advanced.
- **Memory growth**: `User.md` tăng 612 byte (Standard) và 572 byte (Stress). Field đơn trị bị ghi đè nên không phình theo số lần đính chính; field đa trị bị giới hạn 3/8 mục. Tuy vậy file vẫn tăng theo số loại fact, và mọi byte đều bị cộng vào prompt mỗi lượt.
- **Fact sai, summary mất thông tin**: extractor là heuristic theo quy tắc. Nó vẫn có thể lưu nhầm (ví dụ “cà phê sữa đá” lọt vào “mối quan tâm kỹ thuật”, style lấy từ câu nói về tin tức trong Stress), hoặc bỏ sót cách nói không có trong quy tắc. Summary chỉ giữ fact trích được và 12 từ đầu của 6 message gần nhất, nên các chi tiết khác (ví dụ số liệu trong bốn tin tức của Stress) bị mất sau khi nén.
- **Giới hạn so khớp chuỗi**: recall chỉ kiểm tra substring. Một câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được điểm, và substring ngắn có thể khớp nhầm (“ai” nằm trong “lại”, “hai”). Câu mặc định của Baseline được viết để không chứa các chuỗi này (test `test_fallback_texts_do_not_leak_common_expected_substrings`). Test correction kiểm tra cả giá trị **không được** xuất hiện.

- **Giới hạn của mô phỏng offline**: mọi con số token là ước lượng `ceil(chars/4)`, không phải tokenizer thật hay hóa đơn API; với tiếng Việt có dấu, tokenizer thật thường cho số khác. Response offline là template deterministic, không phải câu trả lời của LLM, nên “quality” chỉ đo độ phủ chuỗi và độ gọn. Kết quả chứng minh cơ chế memory (nhớ qua phiên, correction, nén ngữ cảnh) hoạt động trên cùng một giao thức, không chứng minh chất lượng hay chi phí của một model thật.

**Test cá nhân** (`lab/results/pytest-student.txt`: 95 passed; `pytest-core.txt`: 27 passed; toàn bộ suite: 142 passed):

1. `test_user_markdown_read_write_edit`: tạo/đọc/sửa đúng một lần, edit chuỗi không có → `False`, `file_size` đúng byte, hai user không lẫn, correction qua `upsert_facts` xóa giá trị cũ khỏi file, đọc lại từ instance mới.
2. `test_compact_trigger`: ≥ 2 lần nén, giữ đúng 2 message cuối (role + content), summary vẫn chứa tên từ message đầu tiên, summary ngắn hơn phần bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall` (**ngoài dataset**: “Bảo Khánh”, Cần Thơ → Hải Phòng, data engineer): Baseline nhớ trong thread và quên ở thread mới; Advanced instance mới nhớ cả ba fact; sau correction không còn “Cần Thơ”; user thứ hai dùng trùng thread `t1` không lẫn hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: 30 message dài → Advanced có compaction, prompt < 50% Baseline, token hội thoại bằng nhau.

File bổ sung `lab/tests/student/test_memory_helpers.py` gồm các ca ngoài dataset: đường dẫn với ID lạ, câu hỏi không có dấu `?`, phủ định, câu đùa, đi công tác, người khác (“sếp mình ở Tokyo”), quá khứ/dự định, địa danh và nghề không có trong danh sách sẵn. File `test_bonus.py` chứa 7 test cho bonus B1/B2, `test_live.py` chứa 4 test cho B3 (dùng model giả).

**Một lỗi đã tìm được và cách sửa**: khi chạy thử extractor trên dataset, câu “Mình thích markdown vì dễ mở và dễ giải thích cho sinh viên.” bị lưu thành style trả lời “cho sinh viên”, vì regex thấy “thích” và “giải thích” trong cùng câu. Cách sửa: động từ mong muốn phải đứng cách cụm “trả lời/giải thích” tối đa 3 từ. Test `test_style_needs_wish_close_to_answer_cue` (câu khác dataset: “Mình thích SQL vì dễ đọc và dễ giải thích cho đồng nghiệp.”) fail trước khi sửa và pass sau khi sửa. Ngoài ra, một lượt review toàn bộ code phát hiện extractor bám câu chữ dataset: “Mình có nuôi chó không nhỉ” ghi đè thú cưng thành “chó không nhỉ”, “Sếp mình ở Tokyo” ghi đè nơi ở. Các lỗi này được sửa ở commit `1d04356`, mỗi lỗi có test tái hiện trong `test_memory_helpers.py` (nhóm `test_review_*`).

## Bonus và tự đánh giá

Thực hiện cả ba phần: **B1** (confidence threshold), **B2** (memory decay có kiểm soát) và **B3** (live mode với Ollama). B1 và B2 chạy offline, xác định, có test ở `lab/tests/student/test_bonus.py` (7 test). Đối chứng trước/sau được sinh bằng `python lab/src/benchmark.py --bonus` và lưu ở `lab/results/bonus.txt` (chạy hai lần, output giống hệt nhau). Log không chứa secret vì không dùng API key.

Benchmark bắt buộc **không đổi**: với ngưỡng mặc định 0.7, không fact nào của hai dataset bị loại, và decay mặc định tắt. `lab/results/benchmark.txt` giống từng số với lần chạy trước khi làm bonus.

### B1 — Confidence threshold

- **Cách làm** (`extract_profile_scored`, `confident_changes` trong `memory_store.py`): mỗi fact có độ tin cậy 0–1.
  - Điểm gốc theo field (`BASE_CONFIDENCE`: tên 0.9; nơi ở, nghề, đồ uống… 0.85; style 0.8; sở thích 0.75). “làm việc ở X” chỉ được 0.75 vì chưa chắc là nơi ở.
  - Câu rào đón (“hình như”, “chắc là”, “có lẽ”, “không chắc”, “mình nghĩ là”…) nhân `HEDGE_FACTOR = 0.5`.
  - Câu nhấn mạnh hoặc đính chính (“đính chính”, “thực ra”, “chắc chắn”, “nhớ là”) được nâng lên 0.95.
  - Chỉ fact có điểm ≥ `LabConfig.confidence_threshold` (mặc định 0.7, field có sẵn trong config) mới được ghi vào `User.md`. Baseline dùng cùng ngưỡng khi gom fact trong thread để so sánh công bằng.
- **Đối chứng** (kịch bản ngoài dataset: “Mình sống ở Huế…” rồi “Hình như tháng sau mình sống ở Vinh…”, “Chắc là mình làm data analyst.”, “Có lẽ đồ uống yêu thích là cà phê muối.”, sau đó đính chính chắc chắn sang Hải Phòng):

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Advanced, threshold 0.0 (trước) | 149 | 660 | 0.333 | 3.00 | 204 | 0 |
| Advanced, threshold 0.7 (sau) | 148 | 657 | 1.000 | 5.00 | 200 | 0 |

  Không có ngưỡng, các câu rào đón ghi đè fact chắc chắn (hồ sơ cuối: data analyst, cà phê muối). Có ngưỡng, hồ sơ giữ data engineer và trà đào, còn câu đính chính chắc chắn (Hải Phòng) vẫn được ghi ở cả hai trường hợp.
- **Rủi ro**: danh sách từ rào đón là heuristic. Người dùng nói chắc nhưng dùng “chắc là” theo thói quen sẽ bị bỏ fact. Ngưỡng quá cao thì correction thật cũng không được ghi.

### B2 — Memory decay có kiểm soát

- **Cách làm** (`apply_decay`, `touch_fact`, `mentioned_fields` trong `memory_store.py`; `AdvancedAgent._decay_before_write`):
  - Đồng hồ là **số lượt của user** (đồng hồ logic, xác định, không dùng giờ thật).
  - Metadata `last_seen`/`hits` của từng fact lưu ở `User.meta.json` cạnh `User.md`, không đưa vào prompt, nên vẫn còn sau khi tạo instance mới.
  - Fact được làm mới khi người dùng nhắc lại giá trị hoặc khi agent dùng nó để trả lời.
  - Fact hết hạn khi `turn − last_seen > decay_after_turns × min(hits, 3)` và bị xóa khỏi `User.md` bằng `edit_text`. Fact được nói hoặc hỏi nhiều sống lâu hơn. Tên không bao giờ bị quên.
  - Decay mặc định tắt (`agent.decay_after_turns = None`), bật bằng cách gán một số lượt.
- **Test thời gian xác định**:
  - `test_b2_apply_decay_respects_hits_and_protected_name` kiểm tra đúng lượt hết hạn.
  - `test_b2_decay_forgets_unused_fact_but_keeps_refreshed_and_name`: fact không dùng bị quên, fact được nhắc lại còn giữ, có đối chứng khi tắt decay.
  - `test_b2_decay_state_survives_restart_and_recall_refreshes`: trạng thái còn sau restart, hỏi lại giúp kéo dài hạn.
- **Đối chứng trên kịch bản ngoài dataset** (47 lượt; thú cưng chỉ nói một lần, trà đào được nhắc lại mỗi 10 lượt):

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Advanced, decay off (trước) | 748 | 14331 | 1.000 | 5.00 | 130 | 1 |
| Advanced, decay 15 turns (sau) | 755 | 14067 | 0.667 | 3.67 | 92 | 1 |

- **Tác động lên Standard dataset**, cho thấy nguy cơ quên fact còn đúng:

| Agent | Prompt tokens processed | Cross-session recall | Memory growth (bytes) | Fact bị quên |
|---|---:|---:|---:|---|
| decay off | 23278 | 1.000 | 612 | — |
| decay 30 turns | 22943 | 1.000 | 612 | backend engineer (đã cũ) |
| decay 10 turns | 20808 | 0.821 | 460 | nơi ở, nghề, đồ uống, món ăn, thú cưng |

- **Giải thích**: decay giảm kích thước hồ sơ và prompt (fact không còn được dùng thì không bị mang vào mọi lượt), và có thể tự dọn fact đã lỗi thời. Nhưng nó **không phân biệt được** fact cũ với fact vẫn đúng mà người dùng ít nhắc lại. Thú cưng hay món ăn yêu thích vẫn đúng nhưng bị quên nên recall giảm. Với ngưỡng 30 lượt, Standard giữ recall 1.0; với 10 lượt recall giảm còn 0.821. Vì vậy decay để mặc định tắt và chỉ nên bật với ngưỡng lớn, hoặc chỉ áp cho field dễ thay đổi.

### B3 — Live mode (Ollama, chạy local)

- **Cách làm**:
  - Hai agent bật live khi `LabConfig.live_mode` là True (do `config.py` quyết định từ `LLM_PROVIDER`/`LLM_MODEL` + credentials) và không bị `force_offline`. Chat model tạo bằng `build_chat_model(self.config.model)` (`_maybe_build_langchain_agent`), nên đổi provider chỉ cần đổi biến môi trường.
  - Memory vẫn do code quản lý: extractor (có ngưỡng B1) ghi `User.md`, `CompactMemoryManager` nén lịch sử. Model chỉ sinh câu trả lời:
    - Baseline gửi lịch sử của thread hiện tại.
    - Advanced gửi system prompt gồm hướng dẫn + `User.md` + summary, cùng các recent messages.
  - Lỗi gọi model (mất kết nối, trả rỗng) → dùng câu trả lời offline, đánh dấu `mode = "offline-fallback"`, đếm vào `live_stats["errors"]`.
  - Prompt token cộng thêm phần system prompt; input token do provider báo về được ghi riêng để đối chiếu.
  - Thư viện live cài trong môi trường riêng `d:\lab18-vinuni\.venv-live` (ngoài repo), `.venv` của phần bắt buộc không đổi. Phần bắt buộc và mọi test vẫn chạy offline, không cần key: test `test_live.py` (4 test) dùng chat model giả.
- **Tái hiện** (Git Bash, cần Ollama đã `pull` model; không có API key nào):

  ```bash
  python -m venv ../.venv-live && ../.venv-live/Scripts/python -m pip install -r lab/config/requirements-live.txt
  LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:7b-instruct ../.venv-live/Scripts/python lab/src/benchmark.py --live
  ```

- **Đối chứng offline và live** (`lab/results/live-ollama.txt`, model `qwen2.5:7b-instruct`, temperature 0, GPU RTX 4050 6 GB). Phạm vi live: toàn bộ Stress và 6/10 conversation đầu của Standard (gồm cả hai correction nơi ở và nghề) để giới hạn thời gian chạy:

| Suite | Agent | Prompt tokens (ước lượng) | Input token provider | Recall | Quality | Thời gian TB/lượt |
|---|---|---:|---:|---:|---:|---:|
| Standard 1–6 | Baseline offline | 5696 | — | 0.000 | 1.00 | — |
| Standard 1–6 | Advanced offline | 12775 | — | 1.000 | 5.00 | — |
| Standard 1–6 | Baseline live | 14617 | 19590 | 0.250 | 2.69 | 1.34 s |
| Standard 1–6 | Advanced live | 26000 | 33275 | 0.938 | 4.88 | 1.48 s |
| Stress | Baseline offline | 21569 | — | 0.000 | 1.00 | — |
| Stress | Advanced offline | 9623 | — | 1.000 | 4.33 | — |
| Stress | Baseline live | 27555 | 31618 | 0.000 | 2.00 | 2.61 s |
| Stress | Advanced live | 12371 | 14562 | 1.000 | 5.00 | 2.76 s |

- **Nhận xét**:
  - Advanced live giữ recall gần như offline nhờ cùng `User.md`. Một câu chỉ được 0.5: hỏi “tên và mối quan tâm chính”, model nhắc “AI ứng dụng” nhưng bỏ “Python”. Ở Stress, Advanced live vẫn chọn đúng Đà Nẵng / MLOps engineer dù được hỏi kèm Huế, Hà Nội, product manager.
  - **Baseline live bịa thông tin**: “đồ uống yêu thích là cà phê đen”, “bạn thích trả lời ngắn gọn” (lấy từ chính system prompt của nó). Recall so khớp chuỗi vẫn cho điểm vì có chữ “ngắn gọn”, nên Baseline live có 0.250 thay vì 0. Đây là bằng chứng thật cho giới hạn của cách chấm substring.
  - Câu trả lời live dài hơn template offline, nên token hội thoại gần gấp đôi, và ở Stress Advanced nén 19 lần thay vì 12. Compact vẫn giữ prompt Advanced thấp hơn Baseline khoảng 55% (12371 so với 27555).
  - Input token thật do provider báo về cao hơn ước lượng `ceil(chars/4)` khoảng 15–30%, do chat template, system prompt và cách tokenizer tách tiếng Việt. Số ước lượng chỉ để so sánh tương đối.
- **Chi phí / rủi ro**:
  - Chạy local nên không tốn tiền API. Chi phí là thời gian GPU: khoảng 1.3–2.8 s mỗi lượt, lần đầu mất ~60 s để nạp model. Với API trả phí, chi phí tỷ lệ với input token, và Advanced ở hội thoại ngắn tốn input hơn Baseline (33275 so với 19590) vì luôn mang `User.md`.
  - Model nhỏ có thể bịa, đổi ngôi (“nghề hiện tại của tôi”), hoặc liệt kê cả giá trị cũ khi phủ định (“Huế và Hà Nội không phải nơi tôi ở”).
  - Kết quả live không đảm bảo lặp lại từng chữ dù temperature 0. Log là một lần chạy thực tế.
  - Dữ liệu là hội thoại mẫu, không phải dữ liệu cá nhân thật. Log không chứa key (Ollama không cần key).

### Tự đánh giá

| Mã | Tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator | 5/5 | dùng chung, test cp1 pass |
| C2 | CRUD + đường dẫn | 10/10 | containment + ID lạ |
| C3 | Compact | 15/15 | giữ recent, kế thừa summary, giảm prompt ở Stress |
| C4 | Baseline | 10/10 | |
| C5 | Persistent recall | 15/15 | recall 1.0 cả hai suite |
| C6 | Correction, nhiễu, tách user | 9/10 | heuristic có thể sót cách nói lạ |
| C7 | Định nghĩa chỉ số | 10/10 | |
| C8 | Giao thức benchmark | 10/10 | hai lần chạy giống nhau |
| C9 | Test cá nhân | 5/5 | |
| C10 | Báo cáo + bằng chứng | 9/10 | |
| | **Bắt buộc** | **98/100** | |
| B1 | Confidence threshold | 3/3 | có đối chứng trước/sau, test ca tin cậy thấp/cao |
| B2 | Memory decay | 3/3 | test thời gian xác định, đối chứng, nêu rủi ro |
| B3 | Live mode | 4/4 | Ollama local, so offline/live, nêu chi phí/rủi ro, log không có secret |
| | **Bonus** | **10/10** | |

Phần còn thiếu / giới hạn: extractor theo quy tắc nên chưa bao phủ mọi cách nói tiếng Việt; chưa có đánh giá ngữ nghĩa bằng LLM; summary heuristic mất các chi tiết không phải fact; danh sách từ rào đón của B1 và ngưỡng decay của B2 là heuristic chọn tay.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Claude Opus 5.5). AI hỗ trợ: đọc đề và lập kế hoạch theo checkpoint; viết code `memory_store.py`, hai agent, `benchmark.py` theo quy trình test trước (viết test → thấy fail → code → pass); viết test cá nhân; review toàn bộ code bằng một phiên review độc lập; soạn báo cáo này từ log thật, kể cả mục “Khó khăn và quyết định” bên dưới. Tôi đã đọc lại, đối chiếu với code và chịu trách nhiệm giải thích từng quyết định.
- **Cách tự kiểm chứng**: chạy lại toàn bộ test và benchmark trên máy, đọc `User.md` sinh ra trong state tạm, in fact trích được từ từng lượt của hai dataset để soát giá trị rác, so sánh hai lần chạy benchmark bằng `diff`, chạy `check_frozen.py` (39/39 OK).
- **Tài liệu tham khảo**: tài liệu trong repo đề (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`), helper `lab/src/vi_text.py`.
- **Khó khăn và quyết định tự giải thích được**:
  1. *Fact có cấu trúc thay vì lưu câu nguyên văn.* Nếu lưu nguyên câu, khi người dùng đính chính (“không còn ở Đà Nẵng, giờ ở Huế”) hồ sơ sẽ chứa cả hai địa danh, và câu trả lời rất dễ nhắc lại fact cũ. Lưu theo field giúp “nơi ở” chỉ có một giá trị: correction là ghi đè, file không còn giá trị cũ. Đổi lại, phải viết quy tắc trích cho từng field.
  2. *Field đơn trị ghi đè, style/sở thích thì gộp có giới hạn.* Nơi ở, nghề, tên tại một thời điểm chỉ có một giá trị đúng. Còn style trả lời và sở thích người dùng thường nói thêm dần (“ngắn gọn”, rồi “có bullet”), nên gộp lại nhưng chỉ giữ 3/8 mục mới nhất để file không phình mãi. Khi người dùng nói rõ là đổi ý (“giờ mình muốn…”), style cũ bị thay hẳn.
  3. *Khó nhất là phân biệt fact thật với nhiễu.* Câu hỏi (“Mình có sống ở Đà Nẵng không?”), nơi đi họp, câu đùa về product manager, chuyện của người khác (“sếp mình ở Tokyo”), quá khứ/dự định đều chứa địa danh hoặc nghề nhưng không phải fact hiện tại. Cách xử lý là tách câu thành mệnh đề rồi lọc theo dấu hiệu (tiểu từ nghi vấn, “không còn”, “chứ không”, “họp”, “trước đây”, “sếp mình”…). Bản đầu bám câu chữ dataset quá nhiều; review với câu ngoài dataset mới lộ ra lỗi, nên tôi bổ sung test cho từng cách nói đó.
  4. *Advanced tốn prompt hơn ở Standard nhưng rẻ hơn ở Stress.* Hội thoại ngắn thì lịch sử Baseline còn nhỏ, trong khi Advanced luôn mang `User.md` vào mọi lượt nên tốn hơn (23278 so với 10214). Hội thoại dài thì lịch sử Baseline bị cộng lại ở mỗi lượt, còn Advanced nén phần cũ thành summary nên chỉ còn khoảng 45% (9623 so với 21569). Persistent memory có chi phí cố định, compact memory mới là thứ giảm chi phí khi hội thoại dài.
  5. *Heuristic so với dùng LLM để trích fact.* Heuristic chạy offline, nhanh, kết quả lặp lại và kiểm thử được, đúng yêu cầu core của lab. Nhưng nó chỉ hiểu các cách nói đã có quy tắc. LLM sẽ linh hoạt hơn nhưng tốn chi phí, không xác định và cần thêm ngưỡng confidence để tránh ghi nhầm (tôi đã làm một phiên bản heuristic ở bonus B1).
  6. *Khó khăn kỹ thuật trên Windows.* Ghi file bằng chế độ text làm `\n` thành `\r\n` khiến `file_size` sai, nên hồ sơ được ghi bằng byte UTF-8. `Tee-Object` của PowerShell 5.1 ghi log dạng UTF-16, nên log được lưu bằng `tee` trong Git Bash.
