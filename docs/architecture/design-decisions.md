# Quyết định thiết kế

Mỗi mục ghi quyết định, lý do và cái giá phải trả. Sơ đồ tổng thể nằm ở [README](../../README.md#kiến-trúc).

## 1. Runtime tách khỏi nghiệp vụ

`harness/` không biết đơn hàng là gì; `shop/` không biết vòng lặp chạy ra sao; `agent.py` ráp hai phần.

- **Lý do:** các buổi sau thêm memory, RAG, duyệt hoàn tiền mà không phải sửa vòng lặp.
- **Đánh đổi:** nhiều file hơn mức tối thiểu của Lab 1.

## 2. Luật dừng là plugin, không nằm trong vòng lặp

Vòng lặp chỉ gọi các điểm móc (`check_stop`, `before_tool`, `after_tool`, `on_final`...). Ngân sách, phát hiện lặp, nén lịch
sử, phân loại ý định và kiểm câu trả lời đều là plugin.

- **Lý do:** bật, tắt và kiểm thử từng luật độc lập. `helpdesk demo-stop` so sánh các cấu hình chính bằng cách này.
- **Đánh đổi:** thứ tự plugin có ý nghĩa, phải ghi chú rõ ở nơi ráp (`agent.py`).

## 3. Gọi y hệt lần thứ 3 là dừng hẳn

Lần 2 thì nhắc model, lần 3 thì chặn trước khi Tool chạy rồi chuyển người.

- **Lý do:** model đã bỏ qua lời nhắc thì nhắc thêm chỉ tốn tiền. Điều kiện dừng phải do code quyết định.
- **Đếm theo bước, không theo lời gọi:** khách hỏi bốn món đều không bán thì bốn kết quả giống nhau trong một bước là bình
  thường. Số lời gọi trong một bước có trần riêng để model không quét dữ liệu.
- **Không có bộ dò chu kỳ riêng** (A, B, A, B...): tín hiệu "3 bước liền không có dữ kiện mới" đã bắt được các chu kỳ đó.

## 4. Bốn loại ngân sách, và nén lịch sử theo mức tuyệt đối

Một lượt tối đa 8 bước, 120.000 token, 120 giây, $0,05. Lịch sử quá 14.000 token thì nén.

- **Lý do:** mỗi bước gửi lại toàn bộ lịch sử. Nếu nén theo phần trăm context window thì với model có window 1 triệu token
  sẽ không bao giờ nén, và ngân sách một lượt hết chỉ sau vài bước.
- **Hết bước** thì cho thêm đúng một lời gọi không được dùng Tool để model tổng kết phần đã tra. Hết token, thời gian hay
  tiền thì không cho.
- **Đánh đổi:** hội thoại dài mất chi tiết nguyên văn của các lượt cũ. Bản gốc vẫn nằm trong log.

## 5. Câu trả lời phải qua kiểm chứng rồi mới tới khách

`AnswerCheck` đối chiếu giá, mã đơn, ngày với kết quả Tool và lời khách. Sai lần đầu thì bắt viết lại, sai lần hai thì không
gửi mà chuyển người.

- **Lý do:** dạng ảo giác nguy hiểm nhất là kể lại kết quả của một Tool chưa từng được gọi, vì nó không để lại lỗi nào.
- **Hệ quả:** không in chữ dần ra màn hình khi model đang viết, vì chữ khách đã đọc thì không rút lại được.
- **Đánh đổi:** khách chờ lâu hơn cảm giác "đang gõ"; màn hình chỉ báo trạng thái.

## 6. Model nhận định, code chọn đường

Model phân loại ý định; code quyết định đổi trả và khiếu nại phải qua nhân viên, và tự ghi ca kèm mã tiếp nhận.

- **Lý do:** model nói "đã chuyển nhân viên" không có nghĩa là có ai nhận được. Mã tiếp nhận chỉ xuất hiện sau khi ca đã ghi
  xuống file.

## 7. Kết quả Tool có kiểu

Tool trả về một model Pydantic; field không khai báo thì không thể ra khỏi Tool.

- **Lý do:** tên và số điện thoại người đặt không lọt vào context do quên lọc.
- **Lỗi cũng là dữ liệu:** `{"ok": false, "error", "hint"}`, để model tự sửa lời gọi thay vì làm chết vòng lặp.

## 8. Tool ghi bị từ chối theo mặc định

Không có người duyệt, kênh duyệt hỏng, hay câu trả lời không rõ ràng đều tính là không. Lab 1 chưa có Tool ghi; luật này có
sẵn để Tool ghi thêm sau không thể chạy lọt.

## 9. Log chỉ ghi thêm là nguồn sự thật duy nhất

Lịch sử gửi cho model được dựng lại từ `var/sessions/<id>.jsonl`. Nén và undo là sự kiện mới, không sửa sự kiện cũ.

- **Lý do:** trace, mở lại hội thoại và kiểm chứng câu trả lời cùng đọc một nguồn, không bao giờ lệch nhau.
- **Đánh đổi:** file chỉ lớn lên, và hai cửa sổ không ghi chung một hội thoại được (cửa sổ ghi sau sẽ báo lỗi).

## 10. DeepSeek-V4.1-Flash chạy với `reasoning_effort=low`

- **Lý do:** đo ngày 13/12/2026, tắt hẳn suy luận thì 6/48 câu tiếng Việt bị vỡ chữ, ví dụ "hỗ tr<|endoftext|>"; với `low` và
  `high` là 0/48. Vòng lặp vẫn kiểm và bắt viết lại nếu token rác lọt vào câu trả lời.

## Phạm vi

- **Thuộc các buổi sau:** memory xuyên hội thoại, skill, bộ eval, RAG, MCP, workflow hoàn tiền có duyệt, subagent.
- **Ngoài mục tiêu của project:** shell, filesystem, sandbox, LSP, git worktree và hot reload. Đó là nhu cầu của coding agent.
