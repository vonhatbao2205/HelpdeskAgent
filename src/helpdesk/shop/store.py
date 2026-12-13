"""Kho dữ liệu giả của shop, đọc từ data/*.json và kiểm bằng Pydantic ngay khi nạp."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

OrderStatus = Literal[
    "pending_confirmation", "packing", "shipping", "delivered", "delivery_failed", "cancelled"
]
Payment = Literal["paid", "cash_on_delivery", "refunded"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Customer(_Record):
    name: str
    phone: str


class OrderItem(_Record):
    sku: str
    name: str
    quantity: int
    unit_price_vnd: int


class Order(_Record):
    order_id: str
    customer: Customer
    status: OrderStatus
    placed_on: date
    items: list[OrderItem]
    total_vnd: int
    payment: Payment
    carrier: str | None
    tracking_code: str | None
    expected_delivery: date | None
    delivered_on: date | None
    note: str | None


class Product(_Record):
    sku: str
    name: str
    category: str
    price_vnd: int
    stock: int
    restock_date: date | None
    tags: list[str]


def tokens(text: str) -> list[str]:
    """'Chuột RTX5070' → ['chuot', 'rtx', '5070']: bỏ dấu, tách chữ khỏi số để 'rtx5070' khớp 'RTX 5070'."""
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"[a-z]+|\d+", plain)


class ShopStore:
    def __init__(self, data_dir: Path) -> None:
        orders = TypeAdapter(list[Order]).validate_json((data_dir / "orders.json").read_bytes())
        self.products = TypeAdapter(list[Product]).validate_json((data_dir / "inventory.json").read_bytes())
        self.orders = {order.order_id: order for order in orders}
        self._index = [
            (product, set(tokens(" ".join([product.sku, product.name, product.category, *product.tags]))))
            for product in self.products
        ]

    def orders_by_phone(self, phone: str) -> list[Order]:
        """Các đơn của một số điện thoại, mới nhất trước."""
        found = [order for order in self.orders.values() if order.customer.phone == phone]
        return sorted(found, key=lambda order: order.placed_on, reverse=True)

    def search_products(self, query: str) -> tuple[list[Product], bool]:
        """(sản phẩm, có khớp hết từ khoá không). Không có món khớp hết thì trả món khớp từ nửa số từ khoá."""
        wanted = set(tokens(query))
        if not wanted:
            return [], False
        scored = [(len(wanted & words) / len(wanted), product) for product, words in self._index]
        exact = [product for score, product in scored if score == 1]
        if exact:
            return exact, True
        best = max(score for score, _ in scored)
        return [product for score, product in scored if score == best and score >= 0.5], False
