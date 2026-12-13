"""Phân loại ý định bằng structured output: model → JSON → Pydantic kiểm → sai thì trả lỗi cho model sửa.

Schema chỉ bảo đảm đúng CẤU TRÚC. Vì vậy còn một bước kiểm NỘI DUNG: mã đơn và số điện thoại model trích ra
phải thật sự xuất hiện trong lời khách, nếu không thì bỏ (chặn ảo giác).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from ..harness.abort import AbortSignal
from ..harness.session import SUMMARY_PREAMBLE
from ..harness.types import Message, Usage
from ..models import ModelClient, ModelError
from .schemas import ORDER_ID, PHONE, CustomerRequest

SYSTEM = """\
Bạn phân loại tin nhắn khách gửi cho NexusGear, cửa hàng linh kiện máy tính và gaming gear.
Chỉ trả về một object JSON đúng schema, không thêm chữ nào khác.

intent (chọn theo việc chính khách muốn ở tin nhắn MỚI NHẤT):
- track_order: hỏi tình trạng, vị trí, ngày giao của đơn đã đặt
- check_inventory: hỏi còn hàng không, giá, cấu hình sản phẩm đang bán
- return_refund: muốn đổi, trả hàng hoặc hoàn tiền
- policy_inquiry: hỏi quy định chung về bảo hành, phí ship, đổi trả mà không yêu cầu xử lý đơn cụ thể
- complaint: phàn nàn hàng lỗi, giao trễ, thái độ phục vụ mà không đòi đổi trả hay hoàn tiền
- other: chào hỏi hoặc việc không liên quan tới cửa hàng

order_id, phone: chép từ lời khách. Nếu tin mới nhất nói "đơn đó", "đơn này" thì lấy mã đơn đã nhắc trước đó.
Khách không cung cấp thì để null, tuyệt đối không tự đoán.

Ví dụ:
"đơn ng1001 tới đâu rồi" → {"intent": "track_order", "order_id": "NG1001", "phone": null}
"RTX 5070 còn ko shop" → {"intent": "check_inventory", "order_id": null, "phone": null}
"chuột đơn NG1003 bị double click, trả lại tiền cho mình, sđt 0900000103" → \
{"intent": "return_refund", "order_id": "NG1003", "phone": "0900000103"}
"laptop bảo hành bao lâu" → {"intent": "policy_inquiry", "order_id": null, "phone": null}"""

HISTORY_MESSAGES = 6


def response_schema() -> dict:
    return {"name": "customer_request", "strict": True, "schema": CustomerRequest.model_json_schema()}


@dataclass
class Classification:
    request: CustomerRequest
    source: str  # "model", hoặc "rules" khi model không trả được JSON hợp lệ
    attempts: int
    usage: Usage = field(default_factory=Usage)
    problems: list[str] = field(default_factory=list)
    error: ModelError | None = None  # gọi model không được, khác với model trả JSON sai


def describe_errors(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'JSON'}: {e['msg']}" for e in error.errors())


def _strip_fence(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _ground(request: CustomerRequest, said: str, problems: list[str]) -> CustomerRequest:
    """Bỏ order_id, phone không có trong lời khách. So theo dãy chữ số nên không phụ thuộc cách viết."""
    updates = {}
    said_digits = _digits(said)
    for name in ("order_id", "phone"):
        value = getattr(request, name)
        # '+84 900...' và '0900...' chỉ khác tiền tố, nên so phần sau số 0 đầu.
        needle = _digits(value).removeprefix("0") if value else ""
        if value and (not needle or needle not in said_digits):
            problems.append(f"{name}={value} không có trong lời khách, đã bỏ")
            updates[name] = None
    return request.model_copy(update=updates)


def _rules(text: str) -> CustomerRequest:
    """Phương án cuối khi model không dùng được: chỉ trích phần chắc chắn, không đoán intent."""
    order = ORDER_ID.search(text.upper())
    phone = PHONE.search(text)
    return CustomerRequest(intent="other", order_id=order and order.group(), phone=phone and phone.group())


def classify(
    model: ModelClient,
    text: str,
    history: Sequence[Message] = (),
    *,
    max_attempts: int = 3,
    deadline: float | None = None,
    signal: AbortSignal | None = None,
) -> Classification:
    # Câu nhắc của harness không phải lời khách; riêng bản tóm tắt thì giữ vì có mã đơn của các lượt đã nén.
    dialog = [
        m
        for m in history
        if m.content and (m.from_customer or m.role == "assistant" or m.content.startswith(SUMMARY_PREAMBLE))
    ][-HISTORY_MESSAGES:]
    lines = [f"{'Khách' if m.role == 'user' else 'Shop'}: {m.content}" for m in dialog]
    prompt = "\n".join([*(["Hội thoại trước đó:", *lines, ""] if lines else []), "Tin nhắn mới nhất:", text])
    said = "\n".join([*(m.content for m in dialog if m.role == "user"), text])

    messages = [Message("user", prompt)]
    usage, problems = Usage(), []
    for attempt in range(1, max_attempts + 1):
        try:
            reply = model.complete(
                SYSTEM, messages, response_schema=response_schema(), deadline=deadline, signal=signal
            )
        except ModelError as error:
            problems.append(f"{error.kind}: {error}")
            return Classification(_rules(text), "rules", attempt, usage, problems, error)
        usage += reply.usage
        try:
            request = CustomerRequest.model_validate_json(_strip_fence(reply.text))
        except ValidationError as error:
            detail = describe_errors(error)
            problems.append(f"lần {attempt}: {detail}")
            schema = json.dumps(CustomerRequest.model_json_schema(), ensure_ascii=False)
            messages += [
                Message("assistant", reply.text or "(trống)"),
                Message(
                    "user", f"JSON chưa hợp lệ: {detail}\nTrả lại đúng một object JSON theo schema: {schema}"
                ),
            ]
            continue
        return Classification(_ground(request, said, problems), "model", attempt, usage, problems)
    return Classification(_rules(text), "rules", max_attempts, usage, problems)
