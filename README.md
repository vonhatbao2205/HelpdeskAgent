# NexusGear Helpdesk Agent

Agent chăm sóc khách hàng cho **NexusGear**, một cửa hàng trực tuyến **hư cấu** bán linh kiện máy tính,
laptop và gaming gear. Project của môn Agentic Engineering, Khoa CNTT, ĐH KHTN, ĐHQG-HCM.

Mọi khách hàng, đơn hàng, số điện thoại và giá trong repo đều là dữ liệu giả.

## Doanh nghiệp

| | |
|---|---|
| Ngành hàng | Linh kiện PC, laptop, màn hình, bàn phím, chuột, tai nghe |
| Kênh bán | Website, giao hàng toàn quốc |
| Mã đơn hàng | `NG` + 4 chữ số, ví dụ `NG1001` |
| Ai nhắn cho helpdesk | Người đã đặt hàng (hỏi đơn, đổi trả, khiếu nại) và người sắp mua (hỏi hàng, hỏi chính sách) |

## 5 loại yêu cầu khách hay gửi

| # | Intent | Khách muốn gì | Câu hỏi mẫu | Agent ở Lab 1 làm gì |
|---|---|---|---|---|
| 1 | `track_order` | Biết đơn đang ở đâu, bao giờ nhận | "Đơn NG1001 của mình tới đâu rồi?" | Tra đơn bằng Tool rồi trả lời |
| 2 | `check_inventory` | Biết còn hàng không, giá bao nhiêu | "RTX 5070 còn hàng không shop?" | Tra tồn kho bằng Tool rồi trả lời |
| 3 | `return_refund` | Đổi, trả hàng hoặc hoàn tiền | "Bàn phím đơn NG1004 bị liệt phím, mình muốn hoàn tiền" | Tra đơn, ghi nhận, chuyển nhân viên |
| 4 | `policy_inquiry` | Hỏi bảo hành, phí ship, quy định đổi trả | "Laptop bảo hành mấy tháng?" | Nói rõ chưa tra được chính sách, không tự bịa |
| 5 | `complaint` | Phàn nàn về hàng lỗi, giao trễ, thái độ phục vụ | "Đơn NG1006 giao thất bại mà không ai gọi mình!" | Tra đơn, xin lỗi, chuyển nhân viên |

Tin nhắn không thuộc 5 loại trên được gán nhãn `other`.

## Lab Buổi 1: yêu cầu nằm ở đâu

| # | Yêu cầu | Code | Kiểm bằng |
|---|---|---|---|
| 1 | Doanh nghiệp và 5 loại yêu cầu | README này | |
| 2 | Schema Pydantic `intent`, `order_id`, `phone` | [`shop/schemas.py`](src/helpdesk/shop/schemas.py), [`shop/classifier.py`](src/helpdesk/shop/classifier.py) | `tests/test_classifier.py` |
| 3 | 2 Tool đọc trên JSON | [`shop/tools.py`](src/helpdesk/shop/tools.py), [`data/`](data) | `tests/test_tools.py` |
| 4 | Vòng lặp, ngân sách bước, phát hiện lặp | [`harness/loop.py`](src/helpdesk/harness/loop.py), [`harness/guards.py`](src/helpdesk/harness/guards.py) | `tests/test_loop.py`, `helpdesk demo-stop` |
| 5 | 3 câu hỏi mẫu | [`runs/buoi1.txt`](runs/buoi1.txt), chạy với DeepSeek-V4.1-Flash | `helpdesk samples` |

## Cách chạy

Cần Python 3.10 trở lên.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # rồi điền API_KEY
```

| Lệnh | Việc |
|---|---|
| `helpdesk chat` | Trò chuyện nhiều lượt. Gõ `/help` để xem các lệnh |
| `helpdesk chat --resume ID` | Mở lại hội thoại cũ |
| `helpdesk ask "RTX 5070 còn hàng không?"` | Hỏi một câu; thêm `--quiet` để chỉ in câu trả lời |
| `helpdesk samples --out runs/buoi1.txt` | Chạy lại 3 câu hỏi mẫu |
| `helpdesk sessions`, `helpdesk trace ID` | Liệt kê hội thoại, xem lại từng bước của một hội thoại |
| `helpdesk cases`, `helpdesk resolve MÃ "kết quả"` | Dành cho nhân viên: xem và đóng các ca Agent chuyển sang |
| `helpdesk demo-stop` | So sánh các điều kiện dừng, **không cần API key** |
| `pytest` | Toàn bộ test, **không cần API key** |

Trong lúc chat: nhắn thêm khi Agent đang trả lời thì Agent đọc luôn ở bước kế tiếp; Ctrl-C chỉ dừng câu đang trả lời;
`/undo`, `/retry`, `/fork`, `/compact` để sửa, hỏi lại, tách nhánh và nén hội thoại.

Có sẵn hai nhà cung cấp LLM: `deploy` (DeepSeek-V4.1-Flash) và `fitai` (Qwen-27B của lớp). Có key nào thì dùng nhà
cung cấp đó; chọn rõ, khai dự phòng hoặc dùng endpoint khác bằng `HELPDESK_PROVIDER`, xem [`.env.example`](.env.example).

## Kiến trúc

```
src/helpdesk/
├── harness/     runtime, không biết gì về nghiệp vụ
│   ├── loop.py        vòng lặp, tin nhắn thêm giữa chừng, ngắt
│   ├── plugin.py      các điểm móc và năm kiểu dừng
│   ├── guards.py      ngân sách, phát hiện lặp
│   ├── context.py     đo, cắt bớt và nén lịch sử
│   ├── tools.py       registry và pipeline chạy Tool
│   ├── approval.py    xin người duyệt trước khi ghi
│   ├── session.py     event log, resume, undo, fork
│   └── abort.py, text.py, types.py
├── models/      gọi LLM: streaming, phân loại lỗi, retry, model dự phòng
├── shop/        nghiệp vụ NexusGear: schema, phân loại, Tool, kiểm câu trả lời, hàng đợi nhân viên
├── agent.py     ráp harness với nghiệp vụ
└── cli.py, chat.py, trace.py, demo_stop.py
```

```mermaid
flowchart TD
    K[Khách nhắn] --> T["Triage: phân loại bằng Pydantic"]
    T --> S{"Xét điều kiện dừng<br/>LoopGuard · LookupLimit · Budget"}
    S -- chạy tiếp --> X["ContextManager: lịch sử dài thì nén"]
    X --> M["Model đề xuất"]
    M -- tool_calls --> P["Harness soát tham số, lặp, quyền<br/>rồi chạy Tool"]
    P -- ghi kết quả --> S
    M -- câu trả lời --> C{"AnswerCheck<br/>có căn cứ không?"}
    C -- chưa đạt --> S
    C -- đạt --> H{"Cần nhân viên?"}
    H -- không --> R[Trả lời khách]
    H -- có --> Q["Ghi ca vào hàng đợi<br/>kèm mã tiếp nhận"] --> R
    S -- phải dừng --> Q
    K2[Khách nhắn thêm] -.-> T
```

Chỉ ô "Model đề xuất" và phần hiểu câu chữ trong Triage là của model. Các ô còn lại là code.

### Năm kiểu dừng

| Kiểu | `StopReason` | Khi nào | Xử lý |
|---|---|---|---|
| Đạt mục tiêu | `completed` | Model trả lời và qua được `AnswerCheck` | Gửi khách |
| Hết ngân sách | `budget_exhausted` | Một lượt chạm 8 bước, 120.000 token, 120 giây hoặc $0,05; cả hội thoại chạm $0,5 | Hết bước thì cho model một lời gọi cuối không có Tool để tổng kết; vẫn chuyển người |
| Phát hiện lặp | `loop_detected` | Gọi y hệt lần thứ 3; tham số khác mà kết quả giống hệt 3 lần; 3 bước liền không có dữ kiện mới; nhồi quá nhiều lời gọi | Trả phần đã tra được, chuyển người |
| Bế tắc | `stuck` | Model không gọi được, hoặc Tool lỗi 3 bước liền | Như trên |
| Cần con người | `needs_human` | Đổi trả, khiếu nại đã tra ra đơn; câu trả lời hai lần không qua kiểm chứng; dò mã đơn quá 5 lần | Ghi ca, báo mã tiếp nhận |

Ngoài ra có `interrupted` khi chính người dùng bấm Ctrl-C.

Kết quả `helpdesk demo-stop`, dùng model giả lập không bao giờ chịu dừng:

| Cấu hình | Lời gọi Tool | Kiểu dừng |
|---|---|---|
| Chỉ có ngân sách 8 bước | 8 | `budget_exhausted` |
| Thêm bộ phát hiện lặp | 3 | `loop_detected` |
| Lặp xen kẽ hai Tool | 5 | `loop_detected` |
| Đổi tham số, kết quả vẫn y hệt | 3 | `loop_detected` |
| Đoán mò mã đơn | 3 | `stuck` |
| Ngân sách 300 token | 3 | `budget_exhausted` |

### Tool và quyền

| Tool | Mức tác dụng phụ | Trả về | Không trả về |
|---|---|---|---|
| `shop_get_order` | 0, chỉ đọc | Trạng thái, ngày giao, sản phẩm, tổng tiền | Tên và số điện thoại người đặt |
| `shop_check_inventory` | 0, chỉ đọc | Giá, số lượng tồn, ngày có hàng lại | |

Lỗi luôn có dạng `{"ok": false, "error": ..., "hint": ...}` để model biết bước tiếp theo. Chưa có Tool ghi nào. Tool
ghi thêm sau này phải được duyệt ngay trên terminal; không có người duyệt thì không chạy.

### Dữ liệu sinh ra khi chạy

Thư mục `var/` không được commit vì có thể chứa số điện thoại khách:

- `var/sessions/<id>.jsonl`: event log của từng hội thoại, chỉ ghi thêm. Lịch sử gửi cho model được dựng lại từ đây,
  nên tắt máy vẫn mở lại được và `helpdesk trace` xem lại được mọi bước.
- `var/handoffs.jsonl`: các ca chờ nhân viên.
- `var/helpdesk.log`: lỗi kỹ thuật kèm stack trace.

## Lấy gì từ các harness có sẵn

Không chép nguyên file nào; thiết kế và thuật toán được viết lại bằng Python. Commit đã đọc và giấy phép ghi trong
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Nguồn | Phần đã port | Nằm ở |
|---|---|---|
| **Pi** | Vòng lặp, streaming, tín hiệu ngắt xuyên mọi tầng, tin nhắn chen ngang (steering), lời gọi nào cũng có kết quả, ước lượng token, nhận diện lỗi tràn context | `harness/loop.py`, `harness/abort.py`, `harness/text.py`, `models/` |
| **Hermes** | Ngân sách bước, nhắc sắp hết, lời gọi ân hạn, phát hiện lặp, thay kết quả trùng bằng tham chiếu, sửa tên Tool và tham số hỏng, phân loại lỗi, backoff, model dự phòng, phát hiện model sinh lặp | `harness/guards.py`, `harness/tools.py`, `models/` |
| **DSH** | Mọi thứ là plugin, pipeline Tool nhiều giai đoạn, kết quả có kiểu, chạy song song có trần, duyệt Tool ghi, event log chỉ ghi thêm, fork, đóng lượt bị ngắt, cắt và nén lịch sử | `harness/plugin.py`, `harness/tools.py`, `harness/approval.py`, `harness/session.py`, `harness/context.py` |
| **Codex** | Thread → turn → item dạng JSONL, cắt giữa kết quả dài, lời nhắc viết bản bàn giao, trần chi phí cả hội thoại | `harness/session.py`, `harness/text.py`, `harness/context.py`, `harness/guards.py` |
| **OpenAI Agents SDK** | Sinh schema từ type hint, guardrail đầu ra, hàm xử lý khi dừng bất thường | `harness/tools.py`, `shop/checks.py`, `harness/loop.py` |

Chỗ cố ý làm khác:

- Hermes chỉ nhắc khi model lặp rồi để ngân sách lo tiếp; ở đây lần thứ 3 là dừng hẳn, theo đề bài.
- Hermes có bộ dò chu kỳ nhiều Tool; ở đây tín hiệu "không tiến triển" đã bắt được các chu kỳ đó.
- Pi in chữ ra màn hình ngay khi model sinh; ở đây chỉ hiện trạng thái, vì câu trả lời phải qua kiểm chứng rồi mới
  được tới khách.

Không port: Cordis và hot reload, shell, filesystem, sandbox, LSP, git worktree (dành cho coding agent); memory, skill,
RAG, MCP, subagent (thuộc các buổi sau).

## Giới hạn đã biết

- Ai có mã đơn đều xem được trạng thái đơn đó. Tool không trả thông tin cá nhân và có chặn dò mã, nhưng chưa xác minh
  được người hỏi có phải chủ đơn không.
- `AnswerCheck` đối chiếu số, ngày, trạng thái đơn và việc đã tra hay chưa. Câu sai theo cách khác, ví dụ ghép đúng giá
  với nhầm sản phẩm, vẫn có thể lọt.
- Số token khi server không báo `usage` là ước lượng. Lời gọi bị ngắt giữa chừng không được tính vào chi phí.
- Ngân sách token và tiền được xét giữa các bước nên có thể vượt trần trong phạm vi một bước.
- Tool quá giờ bị bỏ lại chứ không bị giết, vì Python không dừng được thread từ bên ngoài.
