"""Câu trả lời do code soạn khi Agent dừng mà chưa có câu trả lời của model: trả phần đã tra được."""

from __future__ import annotations

from datetime import date
from typing import Any

from ..harness.plugin import RunState, Stop, StopReason
from .tools import CHECK_INVENTORY, GET_ORDER

APOLOGY = {
    StopReason.BUDGET: "Yêu cầu này cần nhiều bước hơn mức mình được phép tự xử lý.",
    StopReason.LOOP: "Mình tra đi tra lại mà chưa ra thêm thông tin nên dừng ở đây.",
    StopReason.STUCK: "Hiện mình chưa tra cứu được đầy đủ cho bạn.",
    StopReason.NEEDS_HUMAN: "Mình chưa chắc chắn về câu trả lời nên không muốn báo sai cho bạn.",
    StopReason.INTERRUPTED: "Đã dừng theo yêu cầu.",
}


def vnd(amount: int) -> str:
    return f"{amount:,}đ".replace(",", ".")


def day(iso: str) -> str:
    return f"{date.fromisoformat(iso):%d/%m/%Y}"


def _order_line(order: dict[str, Any]) -> str:
    line = f"Đơn {order['order_id']}: {order['status_text'].lower()}, tổng {vnd(order['total_vnd'])}"
    if order.get("delivered_on"):
        return f"{line}, đã giao ngày {day(order['delivered_on'])}"
    if order.get("expected_delivery"):
        return f"{line}, dự kiến giao {day(order['expected_delivery'])}"
    return line


def _product_line(product: dict[str, Any]) -> str:
    state = f"còn {product['stock']}" if product["in_stock"] else "hết hàng"
    if product.get("restock_date"):
        state += f", có lại khoảng {day(product['restock_date'])}"
    return f"{product['name']}: {state}, giá {vnd(product['price_vnd'])}"


def known_facts(run: RunState) -> list[str]:
    lines: dict[str, None] = {}  # dict giữ thứ tự và bỏ trùng
    for record in run.calls:
        payload = record.result.payload
        if record.result.is_error:
            continue
        if record.name == GET_ORDER:
            orders = payload.get("orders") or [payload["order"]]
            lines.update(dict.fromkeys(map(_order_line, orders)))
        elif record.name == CHECK_INVENTORY:
            lines.update(dict.fromkeys(map(_product_line, payload["products"])))
    return list(lines)


def compose(run: RunState, stop: Stop, case_id: str | None) -> str:
    if stop.answer is not None:
        parts = [stop.answer]
    else:
        parts = [APOLOGY[stop.reason]]
        if facts := known_facts(run):
            parts.append("\n".join(["Những gì đã tra được:", *(f"- {fact}" for fact in facts)]))
    if case_id:
        parts.append(f"Yêu cầu đã được chuyển cho nhân viên, mã tiếp nhận {case_id}.")
    return "\n\n".join(parts)
