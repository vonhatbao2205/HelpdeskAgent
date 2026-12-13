"""Tính năng 1: schema phân loại ý định và trích thông tin từ tin nhắn của khách."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Intent = Literal["track_order", "check_inventory", "return_refund", "policy_inquiry", "complaint", "other"]

ORDER_ID = re.compile(r"NG\d{4}")
PHONE = re.compile(r"0\d{9}")
_BLANK = frozenset({"", "null", "none", "n/a", "không có"})  # model hay viết null thành chữ


def normalize_order_id(value: str | None) -> str | None:
    """'ng 1001', '#NG-1001', '1001' → 'NG1001'. Không nhận ra thì giữ nguyên để Tool báo lỗi kèm gợi ý."""
    if value is None or value.strip().lower() in _BLANK:
        return None
    compact = re.sub(r"[\s#._-]", "", value).upper()
    return f"NG{compact}" if re.fullmatch(r"\d{4}", compact) else compact


def normalize_phone(value: str | None) -> str | None:
    """'+84 900 000 101', '0900.000.101' → '0900000101'."""
    if value is None or value.strip().lower() in _BLANK:
        return None
    digits = re.sub(r"\D", "", value)
    if len(digits) == 11 and digits.startswith("84"):
        return f"0{digits[2:]}"
    return digits or value.strip()


OrderId = Annotated[str, AfterValidator(normalize_order_id)]
Phone = Annotated[str, AfterValidator(normalize_phone)]


class CustomerRequest(BaseModel):
    """Kết quả phân loại một tin nhắn. Cả ba field đều bắt buộc có mặt; không có thông tin thì là null."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent = Field(description="Loại yêu cầu chính của khách trong tin nhắn mới nhất")
    order_id: OrderId | None = Field(description="Mã đơn khách nhắc tới: NG + 4 chữ số; không có thì null")
    phone: Phone | None = Field(description="Số điện thoại khách cung cấp, 10 chữ số; không có thì null")
