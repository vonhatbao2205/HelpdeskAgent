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
