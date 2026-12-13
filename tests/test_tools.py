import json
import time

import pytest
from pydantic import BaseModel

from helpdesk.harness.tools import PreparedCall, SideEffect, ToolRegistry, ToolResult
from helpdesk.harness.types import ToolCall


def run(registry, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    prepared = registry.prepare(ToolCall("c1", name, raw))
    return (prepared if isinstance(prepared, ToolResult) else registry.dispatch([prepared])[0]).payload


# --- dữ liệu ---------------------------------------------------------------------------------------------


def test_sample_data_is_consistent(store):
    skus = {product.sku for product in store.products}
    assert len(skus) == len(store.products)
    for order in store.orders.values():
        assert order.total_vnd == sum(i.quantity * i.unit_price_vnd for i in order.items)
        assert {item.sku for item in order.items} <= skus


# --- tra đơn hàng ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("order_id", ["NG1001", "ng 1001", "1001"])
def test_order_found_without_customer_identity(registry, order_id):
    payload = run(registry, "shop_get_order", {"order_id": order_id})
    assert payload["ok"] and payload["order"]["status_text"] == "Đang giao"
    assert payload["order"]["expected_delivery"] == "2026-12-15"
    assert "0900000101" not in json.dumps(payload) and "customer" not in payload["order"]


def test_orders_by_phone_newest_first(registry):
    payload = run(registry, "shop_get_order", {"phone": "+84900000101"})
    assert [order["order_id"] for order in payload["orders"]] == ["NG1001", "NG1007"]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({}, "missing_identifier"),
        ({"order_id": "NG12"}, "invalid_order_id"),
        ({"order_id": "NG9999"}, "order_not_found"),
        ({"phone": "123"}, "invalid_phone"),
        ({"phone": "0900000999"}, "order_not_found"),
        ({"order_id": "NG1001", "phone": "0900000102"}, "phone_mismatch"),
    ],
)
def test_order_errors_are_structured_with_a_hint(registry, args, error):
    payload = run(registry, "shop_get_order", args)
    assert payload["ok"] is False and payload["error"] == error and payload["hint"]


# --- tra tồn kho -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "skus"),
    [
        ("rtx5070 ti", ["GPU-5070TI-16G"]),
        ("RTX 5070", ["GPU-5070-12G", "GPU-5070TI-16G"]),
        ("chuot khong day", ["MOU-M5W"]),
        ("MOU-M5W", ["MOU-M5W"]),
        ("bàn phím cơ", ["KB-K87-RED", "KB-K98W-BRN"]),
    ],
)
def test_inventory_search(registry, query, skus):
    payload = run(registry, "shop_check_inventory", {"query": query})
    assert [product["sku"] for product in payload["products"]] == skus and payload["exact_match"]


def test_out_of_stock_shows_restock_date(registry):
    (product,) = run(registry, "shop_check_inventory", {"query": "tai nghe H7"})["products"]
    assert product["in_stock"] is False and product["restock_date"] == "2026-12-18"


def test_near_match_is_flagged(registry):
    payload = run(registry, "shop_check_inventory", {"query": "chuột không dây màu hồng"})
    assert payload["exact_match"] is False and payload["products"][0]["sku"] == "MOU-M5W"


def test_unknown_product_lists_categories(registry):
    payload = run(registry, "shop_check_inventory", {"query": "tủ lạnh"})
    assert payload["error"] == "product_not_found" and "laptop" in payload["hint"]


# --- pipeline của harness --------------------------------------------------------------------------------


def test_unknown_tool_suggests_the_real_one(registry):
    payload = run(registry, "shop_get_orders", {})
    assert payload["error"] == "unknown_tool" and "shop_get_order?" in payload["hint"]


@pytest.mark.parametrize("raw", ["{not json", '{"query": 5}', '{"query": "ram", "color": "red"}', "{}"])
def test_bad_arguments_come_back_as_data(registry, raw):
    payload = run(registry, "shop_check_inventory", raw)
    assert payload["error"] == "invalid_arguments" and payload["problems"]


class NoArgs(BaseModel):
    pass


def make_tool(body, **options):
    registry = ToolRegistry(approver=options.pop("approver", None))

    @registry.tool("probe", **options)
    def probe(args: NoArgs) -> dict:
        """Tool thử."""
        return body()

    return registry


def test_crash_is_hidden_from_the_model(caplog):
    payload = run(make_tool(lambda: 1 / 0), "probe", {})
    assert payload["error"] == "internal_error" and "ZeroDivision" not in json.dumps(payload)
    assert "ZeroDivisionError" in caplog.text


def test_slow_tool_times_out():
    started = time.monotonic()
    payload = run(make_tool(lambda: time.sleep(5), timeout_s=0.05), "probe", {})
    assert payload["error"] == "timeout" and time.monotonic() - started < 1


def test_read_calls_of_one_step_run_in_parallel():
    registry = make_tool(lambda: time.sleep(0.1) or {})
    batch = [registry.prepare(ToolCall(str(i), "probe", "{}")) for i in range(5)]
    assert all(isinstance(prepared, PreparedCall) for prepared in batch)
    started = time.monotonic()
    registry.dispatch(batch)
    assert time.monotonic() - started < 0.4


def test_write_tool_is_denied_without_an_approver():
    ran = []
    options = {"side_effect": SideEffect.WRITE_REVERSIBLE}
    assert run(make_tool(lambda: ran.append(1) or {}, **options), "probe", {})["error"] == "approval_denied"
    assert ran == []
    approved = make_tool(lambda: ran.append(1) or {}, approver=lambda tool, args: True, **options)
    assert run(approved, "probe", {})["ok"] and ran == [1]


def test_long_result_is_cut_in_the_middle():
    text = ToolResult({"ok": True, "log": "a" * 500 + "END"}, notes=("chú ý",)).render(120)
    assert "đã cắt" in text and 'END"}' in text and text.endswith("[harness] chú ý") and len(text) < 200
