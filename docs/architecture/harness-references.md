# Nguồn thiết kế

Runtime trong `src/helpdesk/harness/` và `src/helpdesk/models/` được viết bằng Python sau khi đọc mã nguồn của năm dự án dưới
đây. Không file nào được chép nguyên, nhưng nhiều thiết kế và thuật toán lấy trực tiếp từ đó, nên được ghi lại cụ thể ở đây và
trong docstring đầu mỗi module. Commit đã đọc và giấy phép nằm ở [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## Thiết kế đã áp dụng

| Nguồn | Áp dụng vào project | Nằm ở |
|---|---|---|
| **Pi** | Vòng lặp, streaming, tín hiệu ngắt xuyên mọi tầng, tin nhắn chen ngang (steering), lời gọi nào cũng có kết quả, ước lượng token | `harness/loop.py`, `harness/abort.py`, `harness/text.py`, `models/` |
| **Hermes Agent** | Ngân sách bước, nhắc sắp hết, lời gọi ân hạn, phát hiện lặp, thay kết quả trùng bằng tham chiếu, sửa tên Tool và tham số hỏng, phân loại lỗi, backoff, model dự phòng, phát hiện model sinh lặp | `harness/guards.py`, `harness/tools.py`, `models/` |
| **DeepSeek Harness** | Mọi thứ là plugin, pipeline Tool nhiều giai đoạn, kết quả có kiểu, chạy song song có trần, duyệt Tool ghi, log chỉ ghi thêm, fork, đóng lượt bị ngắt, cắt và nén lịch sử | `harness/plugin.py`, `harness/tools.py`, `harness/approval.py`, `harness/session.py`, `harness/context.py` |
| **Codex** | Thread → turn → item dạng JSONL, cắt giữa kết quả dài, trần chi phí cả hội thoại | `harness/session.py`, `harness/text.py`, `harness/guards.py` |
| **OpenAI Agents SDK** | Sinh schema từ type hint, guardrail đầu ra, hàm xử lý khi dừng bất thường | `harness/tools.py`, `shop/checks.py`, `harness/loop.py` |

Những chỗ bám sát bản gốc nhất:

- `models/errors.py`: các mẫu nhận diện lỗi tràn context và hết hạn mức chọn lọc từ `overflow.ts` và `retry.ts` của Pi; các nhóm
  lỗi và công thức backoff theo `error_classifier.py` và `retry_utils.py` của Hermes.
- `models/repetition.py`: ngưỡng phát hiện (400 ký tự, 5 lần lặp, chiếm nửa văn bản) lấy từ `repetition_guard.py` của Hermes.
- `harness/context.py`: cấu trúc lời nhắc viết bản bàn giao theo `compact/prompt.md` của Codex, viết lại cho chăm sóc khách
  hàng; ngưỡng mặc định 80% và 16% theo `compaction-basic` của DeepSeek Harness.

## Khác với bản gốc

| Chỗ khác | Bản gốc | Ở đây | Lý do |
|---|---|---|---|
| Model lặp lại một lời gọi | Hermes nhắc, rồi để ngân sách lo tiếp | Lần thứ 3 dừng hẳn và chuyển người | [Quyết định 3](design-decisions.md#3-gọi-y-hệt-lần-thứ-3-là-dừng-hẳn) |
| Chu kỳ nhiều Tool | Hermes có bộ dò riêng | Dùng tín hiệu "không có dữ kiện mới" | [Quyết định 3](design-decisions.md#3-gọi-y-hệt-lần-thứ-3-là-dừng-hẳn) |
| Chữ đang sinh | Pi in ngay ra màn hình | Chỉ hiện trạng thái tới khi kiểm chứng xong | [Quyết định 5](design-decisions.md#5-câu-trả-lời-phải-qua-kiểm-chứng-rồi-mới-tới-khách) |
| Guardrail đầu ra | Agents SDK ném exception khi vi phạm | Cho model viết lại một lần rồi mới chuyển người | [Quyết định 5](design-decisions.md#5-câu-trả-lời-phải-qua-kiểm-chứng-rồi-mới-tới-khách) |
| Hệ plugin | DeepSeek Harness dựa trên framework Cordis | Một class Python với các hàm ghi đè được | Đủ cho quy mô này, không cần nạp nóng hay dependency injection |
| Ngưỡng nén | DeepSeek Harness tính theo context window | Thêm trần tuyệt đối 14.000 token | [Quyết định 4](design-decisions.md#4-bốn-loại-ngân-sách-và-nén-lịch-sử-theo-mức-tuyệt-đối) |
