"""Tính năng 2: hai Tool chỉ đọc, tra đơn hàng và tra tồn kho.

Mô tả Tool là thứ duy nhất model nhìn thấy, nên mỗi docstring nói đủ: làm gì, khi nào không dùng, đầu ra.
Kết quả khai bằng Pydantic: chỉ những field có trong model mới ra khỏi Tool, nên thông tin cá nhân không thể lọt
ra do quên lọc.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from ..harness.tools import ToolError, ToolRegistry
from .schemas import ORDER_ID, PHONE, OrderId, Phone
from .store import Order, OrderItem, OrderStatus, Product, ShopStore

GET_ORDER = "shop_get_order"
CHECK_INVENTORY = "shop_check_inventory"

STATUS_TEXT: dict[OrderStatus, str] = {
    "pending_confirmation": "Chờ xác nhận",
    "packing": "Đang đóng gói",
    "shipping": "Đang giao",
    "delivered": "Đã giao",
    "delivery_failed": "Giao không thành công",
    "cancelled": "Đã huỷ",
}
PAYMENT_TEXT = {"paid": "Đã thanh toán", "cash_on_delivery": "Trả tiền khi nhận", "refunded": "Đã hoàn tiền"}
MAX_ORDERS = 3


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: OrderId | None = Field(default=None, description="Mã đơn: NG + 4 chữ số", examples=["NG1001"])
    phone: Phone | None = Field(
        default=None, description="Số điện thoại đặt hàng, 10 chữ số", examples=["0900000101"]
    )


class OrderView(BaseModel):
    """Phần của đơn hàng mà Agent được thấy. Không có tên, số điện thoại người đặt."""

    order_id: str
    status: OrderStatus
    status_text: str
    placed_on: date
    items: list[OrderItem]
    total_vnd: int
    payment: str
    carrier: str | None
    tracking_code: str | None
    expected_delivery: date | None
    delivered_on: date | None
    note: str | None


class GetOrderResult(BaseModel):
    order: OrderView | None = None
    orders: list[OrderView] | None = None
    total_found: int | None = None


class CheckInventoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=2,
        max_length=100,
        description="Tên, dòng hoặc loại sản phẩm, càng ngắn càng tốt; hoặc mã SKU lấy từ đơn hàng",
        examples=["RTX 5070", "bàn phím cơ", "MOU-M5W"],
    )
    limit: int = Field(default=5, ge=1, le=10, description="Số sản phẩm tối đa trả về")


class ProductView(BaseModel):
    sku: str
    name: str
    price_vnd: int
    in_stock: bool
    stock: int
    restock_date: date | None


class CheckInventoryResult(BaseModel):
    products: list[ProductView]
    total_found: int
    exact_match: bool


def _order_view(order: Order) -> OrderView:
    fields = order.model_dump(include=OrderView.model_fields.keys() - {"payment"})
    return OrderView(**fields, status_text=STATUS_TEXT[order.status], payment=PAYMENT_TEXT[order.payment])


def _product_view(product: Product) -> ProductView:
    return ProductView(
        sku=product.sku,
        name=product.name,
        price_vnd=product.price_vnd,
        in_stock=product.stock > 0,
        stock=product.stock,
        restock_date=None if product.stock else product.restock_date,
    )


def build_registry(store: ShopStore) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(GET_ORDER, max_calls_per_turn=6)
    def get_order(args: GetOrderArgs) -> GetOrderResult:
        """Tra trạng thái, ngày giao, sản phẩm và tổng tiền của đơn đã đặt, theo mã đơn hoặc theo số điện
        thoại đặt hàng. Khách cho cả hai thì truyền cả hai để đối chiếu. KHÔNG dùng để hỏi sản phẩm còn hàng
        hay giá đang bán: dùng shop_check_inventory. Trả `order` khi có order_id, hoặc `orders` (tối đa 3 đơn
        mới nhất) khi chỉ có phone. Chỉ đọc, không thay đổi đơn."""
        if args.order_id is None and args.phone is None:
            raise ToolError(
                "missing_identifier", "Hỏi khách mã đơn (NG + 4 chữ số) hoặc số điện thoại đặt hàng"
            )
        if args.phone and not PHONE.fullmatch(args.phone):
            raise ToolError(
                "invalid_phone", "Số điện thoại phải có 10 chữ số, ví dụ 0900000101; hỏi lại khách"
            )
        if args.order_id is None:
            found = store.orders_by_phone(args.phone)
            if not found:
                raise ToolError(
                    "order_not_found", "Không có đơn nào với số này; hỏi khách số khác hoặc mã đơn"
                )
            return GetOrderResult(orders=[_order_view(o) for o in found[:MAX_ORDERS]], total_found=len(found))
        if not ORDER_ID.fullmatch(args.order_id):
            raise ToolError("invalid_order_id", "Mã đơn là NG + 4 chữ số, ví dụ NG1001; hỏi lại khách")
        order = store.orders.get(args.order_id)
        if order is None:
            raise ToolError(
                "order_not_found", "Không có đơn này; nhờ khách kiểm tra lại mã, đừng thử mã khác"
            )
        if args.phone and args.phone != order.customer.phone:
            raise ToolError(
                "phone_mismatch", "Số điện thoại không khớp đơn; nhờ khách kiểm tra lại, không nói gì về đơn"
            )
        return GetOrderResult(order=_order_view(order))

    @registry.tool(CHECK_INVENTORY)
    def check_inventory(args: CheckInventoryArgs) -> CheckInventoryResult:
        """Tra tồn kho và giá đang bán của sản phẩm theo tên, loại hàng hoặc SKU. Dùng khi khách hỏi còn hàng
        không, giá bao nhiêu, có bán món nào đó không. KHÔNG dùng để tra đơn đã đặt: dùng shop_get_order.
        Trả `products` (tên, giá VND, số lượng tồn, ngày có hàng lại nếu đang hết). `exact_match` bằng false
        nghĩa là chỉ tìm được món gần giống, phải nói rõ với khách. Chỉ đọc, không giữ hàng."""
        found, exact = store.search_products(args.query)
        if not found:
            categories = ", ".join(sorted({product.category for product in store.products}))
            raise ToolError(
                "product_not_found",
                f"Không có món nào khớp. Các loại hàng đang bán: {categories}. Không thuộc các loại này "
                "thì báo khách là shop không bán",
            )
        shown = [_product_view(product) for product in found[: args.limit]]
        return CheckInventoryResult(products=shown, total_found=len(found), exact_match=exact)

    return registry
