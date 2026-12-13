import json
import shutil
import threading
import time

import pytest
from pydantic import BaseModel

from helpdesk.config import DATA_DIR
from helpdesk.harness.abort import AbortSignal
from helpdesk.harness.tools import (
    PreparedCall,
    SideEffect,
    ToolContext,
    ToolRegistry,
    ToolResult,
    TransientToolError,
    parse_arguments,
)
from helpdesk.harness.types import ToolCall
from helpdesk.shop.store import ShopStore
from helpdesk.shop.tools import build_registry


def run(registry, name, args, signal=None):
    raw = args if isinstance(args, str) else json.dumps(args)
    prepared = registry.prepare(ToolCall("c1", name, raw))
    return (
        prepared if isinstance(prepared, ToolResult) else registry.dispatch([prepared], signal)[0]
    ).payload


# --- dữ liệu ---------------------------------------------------------------------------------------------


def test_every_ordered_item_exists_in_the_catalogue(store):
    skus = {product.sku for product in store.products}
    assert len(skus) == len(store.products)
    assert {item.sku for order in store.orders.values() for item in order.items} <= skus


@pytest.fixture
def editable(tmp_path):
    for name in ("orders.json", "inventory.json"):
        shutil.copy(DATA_DIR / name, tmp_path)
    return tmp_path


def edit(path, change):
    records = json.loads(path.read_text(encoding="utf-8"))
    change(records)
    path.write_text(json.dumps(records), encoding="utf-8")


def test_edited_data_is_picked_up_without_a_restart(editable):
    registry = build_registry(ShopStore(editable))
    edit(editable / "inventory.json", lambda products: products[0].update(stock=12345))
    payload = run(registry, "shop_check_inventory", {"query": "GPU-5070-12G"})
    assert payload["products"][0]["stock"] == 12345


def test_half_written_file_is_a_temporary_failure_then_recovers(editable):
    registry, path = build_registry(ShopStore(editable)), editable / "orders.json"
    good = path.read_text(encoding="utf-8")
    path.write_text(good[:100], encoding="utf-8")
    threading.Timer(0.15, lambda: path.write_text(good + " ", encoding="utf-8")).start()
    assert run(registry, "shop_get_order", {"order_id": "NG1001"})["ok"], "harness phải tự thử lại"


def test_broken_data_is_reported_as_unavailable(editable):
    registry = build_registry(ShopStore(editable))
    (editable / "orders.json").unlink()
    assert run(registry, "shop_get_order", {"order_id": "NG1001"})["error"] == "unavailable"


def test_inconsistent_order_is_rejected_at_startup(editable):
    edit(editable / "orders.json", lambda orders: orders[0].update(total_vnd=1))
    with pytest.raises(ValueError, match="NG1001"):
        ShopStore(editable)


# --- tra đơn hàng ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("order_id", ["NG1001", "ng 1001", "1001"])
def test_order_found_without_customer_identity(registry, order_id):
    payload = run(registry, "shop_get_order", {"order_id": order_id, "phone": "null"})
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


# --- sửa và soát lời gọi ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": null, "b": true}',
        '```json\n{"a": null, "b": true}\n```',
        '"{\\"a\\": null, \\"b\\": true}"',
        "{'a': None, 'b': True}",
        '{"a": null, "b": true,}'.replace("null", "None").replace("true", "True"),
    ],
)
def test_malformed_arguments_are_repaired(raw):
    assert parse_arguments(raw) == {"a": None, "b": True}


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '"chữ"', "__import__('os')"])
def test_hopeless_arguments_are_refused(raw):
    with pytest.raises(ValueError):
        parse_arguments(raw)


def test_tool_name_spelling_is_forgiven(registry):
    assert run(registry, "Shop-Get-Order", {"order_id": "NG1001"})["ok"]


@pytest.mark.parametrize("name", ["shop_get_orders", "get_shop_order"])
def test_unknown_tool_suggests_the_real_one(registry, name):
    payload = run(registry, name, {})
    assert payload["error"] == "unknown_tool" and "shop_get_order?" in payload["hint"]


@pytest.mark.parametrize("raw", ["{not json", '{"query": 5}', '{"query": "ram", "color": "red"}', "{}"])
def test_bad_arguments_come_back_as_data(registry, raw):
    payload = run(registry, "shop_check_inventory", raw)
    assert payload["error"] == "invalid_arguments" and payload["problems"]


# --- thực thi --------------------------------------------------------------------------------------------


class NoArgs(BaseModel):
    pass


class Out(BaseModel):
    value: int = 0


def make_tool(body, **options):
    registry = ToolRegistry()

    @registry.tool("probe", **options)
    def probe(args: NoArgs, context: ToolContext) -> Out:
        """Tool thử."""
        return body(context)

    return registry


def batch(registry, size):
    prepared = [registry.prepare(ToolCall(str(i), "probe", "{}")) for i in range(size)]
    assert all(isinstance(p, PreparedCall) for p in prepared)
    return prepared


def test_crash_is_hidden_from_the_model(caplog):
    payload = run(make_tool(lambda c: 1 / 0), "probe", {})
    assert payload["error"] == "internal_error" and "ZeroDivision" not in json.dumps(payload)
    assert "ZeroDivisionError" in caplog.text


def test_result_must_match_the_declared_type(caplog):
    assert run(make_tool(lambda c: {"value": 1}), "probe", {})["error"] == "internal_error"
    assert "đã khai Out" in caplog.text


@pytest.mark.parametrize(
    ("side_effect", "tries"), [(SideEffect.READ_LOCAL, 3), (SideEffect.WRITE_REVERSIBLE, 1)]
)
def test_only_reads_are_retried(side_effect, tries):
    seen = []

    def flaky(context):
        seen.append(1)
        raise TransientToolError("chập chờn")

    payload = run(make_tool(flaky, side_effect=side_effect), "probe", {})
    assert payload["error"] == "unavailable" and len(seen) == tries


def test_slow_tool_times_out():
    started = time.monotonic()
    payload = run(make_tool(lambda c: time.sleep(5), timeout_s=0.05), "probe", {})
    assert payload["error"] == "timeout" and time.monotonic() - started < 1


def test_abort_releases_a_running_tool_and_skips_the_rest():
    ran, signal = [], AbortSignal()

    def slow(context):
        ran.append(1)
        context.signal.sleep(5)

    registry = make_tool(slow, exclusive=True)
    threading.Timer(0.1, signal.abort).start()
    started = time.monotonic()
    results = registry.dispatch(batch(registry, 3), signal)
    assert [r.payload["error"] for r in results] == ["aborted"] * 3
    assert len(ran) == 1 and time.monotonic() - started < 1


def test_tool_that_stops_itself_on_abort_is_not_a_crash(caplog):
    def body(context):
        context.signal.abort()
        context.signal.check()

    assert run(make_tool(body), "probe", {})["error"] == "aborted" and not caplog.records


def peak_concurrency(size, **options):
    lock, running, peaks = threading.Lock(), [0], []

    def body(context):
        with lock:
            running[0] += 1
            peaks.append(running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return Out()

    registry = make_tool(body, **options)
    registry.dispatch(batch(registry, size))
    return max(peaks)


def test_parallelism_is_capped_and_exclusive_tools_run_alone():
    assert 1 < peak_concurrency(20) <= 8
    assert peak_concurrency(4, exclusive=True) == 1
    assert peak_concurrency(4, side_effect=SideEffect.WRITE_REVERSIBLE) == 1


def test_results_keep_the_requested_order():
    def body(context):
        time.sleep(0.05 if context.call_id == "0" else 0)
        return Out(value=int(context.call_id))

    registry = make_tool(body)
    assert [r.payload["value"] for r in registry.dispatch(batch(registry, 5))] == [0, 1, 2, 3, 4]


def test_long_result_is_cut_in_the_middle():
    text = ToolResult({"ok": True, "log": "a" * 500 + "END"}).render(120)
    assert "đã cắt" in text and text.endswith('END"}') and len(text) < 160


def test_badly_declared_tools_fail_at_registration():
    registry = ToolRegistry()
    with pytest.raises(TypeError):

        @registry.tool("bad")
        def bad(args: dict) -> Out:
            """Thiếu kiểu."""
