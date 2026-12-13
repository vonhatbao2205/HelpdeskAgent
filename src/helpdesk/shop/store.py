"""Kho dữ liệu giả của shop, đọc từ data/*.json và kiểm bằng Pydantic mỗi khi nạp.

File đổi thì tự nạp lại, nên sửa giá hay trạng thái đơn trong lúc Agent đang chạy là thấy ngay. Đọc trúng lúc file
đang được ghi dở thì báo lỗi tạm thời để harness thử lại.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, model_validator

from ..harness.tools import TransientToolError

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

    @model_validator(mode="after")
    def _consistent(self) -> Order:
        if self.total_vnd != sum(item.quantity * item.unit_price_vnd for item in self.items):
            raise ValueError(f"{self.order_id}: total_vnd không bằng tổng các món")
        if (self.status == "delivered") != (self.delivered_on is not None):
            raise ValueError(f"{self.order_id}: delivered_on phải có khi và chỉ khi đơn đã giao")
        return self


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


@dataclass(frozen=True)
class _Snapshot:
    version: tuple
    orders: dict[str, Order]
    products: list[Product]
    index: list[set[str]]


class ShopStore:
    def __init__(self, data_dir: Path) -> None:
        self._orders_file = data_dir / "orders.json"
        self._products_file = data_dir / "inventory.json"
        self._snapshot = self._load()  # dữ liệu hỏng thì báo ngay lúc khởi động

    @property
    def orders(self) -> dict[str, Order]:
        return self._current().orders

    @property
    def products(self) -> list[Product]:
        return self._current().products

    def orders_by_phone(self, phone: str) -> list[Order]:
        """Các đơn của một số điện thoại, mới nhất trước."""
        found = [order for order in self.orders.values() if order.customer.phone == phone]
        return sorted(found, key=lambda order: order.placed_on, reverse=True)

    def search_products(self, query: str) -> tuple[list[Product], bool]:
        """(sản phẩm, có khớp hết từ khoá không). Không có món khớp hết thì trả món khớp từ nửa số từ khoá."""
        snapshot = self._current()
        wanted = set(tokens(query))
        if not wanted or not snapshot.products:
            return [], False
        scores = [len(wanted & words) / len(wanted) for words in snapshot.index]
        best = max(scores)
        if best < 0.5:
            return [], False
        return [p for p, score in zip(snapshot.products, scores, strict=True) if score == best], best == 1

    def _current(self) -> _Snapshot:
        try:
            if self._version() != self._snapshot.version:
                self._snapshot = self._load()
        except (OSError, ValidationError) as error:
            raise TransientToolError(f"Không đọc được dữ liệu shop: {error}") from error
        return self._snapshot

    def _version(self) -> tuple:
        stats = [path.stat() for path in (self._orders_file, self._products_file)]
        return tuple((stat.st_mtime_ns, stat.st_size) for stat in stats)

    def _load(self) -> _Snapshot:
        version = self._version()
        orders = TypeAdapter(list[Order]).validate_json(self._orders_file.read_bytes())
        products = TypeAdapter(list[Product]).validate_json(self._products_file.read_bytes())
        index = [set(tokens(" ".join([p.sku, p.name, p.category, *p.tags]))) for p in products]
        return _Snapshot(version, {order.order_id: order for order in orders}, products, index)
