"""Demo offline cho điều kiện dừng, theo Demo 1.4 (s1_04): cùng một model "cứng đầu", khác cấu hình harness.

    python -m helpdesk.demo_stop

Dùng model giả lập vì model thật hiếm khi lặp đúng lúc cần demo. Harness, Tool và dữ liệu đều là bản thật.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import cycle

from .config import DATA_DIR
from .harness.guards import Budget, LoopGuard
from .harness.loop import AgentLoop, RunResult
from .harness.plugin import Plugin
from .harness.session import Session
from .models import ScriptedModel
from .models.scripted import call
from .shop.store import ShopStore
from .shop.tools import CHECK_INVENTORY, GET_ORDER, build_registry


def stubborn(*calls: tuple[str, dict]) -> ScriptedModel:
    """Model không bao giờ chịu trả lời, cứ gọi xoay vòng các lời gọi này."""
    turns = cycle(calls)
    return ScriptedModel([lambda _: call(next(turns))], repeat_last=True)


SAME = (GET_ORDER, {"order_id": "NG1001"})
SCENARIOS: list[tuple[str, tuple, Sequence[Plugin]]] = [
    ("Chỉ có ngân sách 8 bước", (SAME,), [Budget(max_steps=8)]),
    ("Thêm bộ phát hiện lặp", (SAME,), [LoopGuard(), Budget(max_steps=8)]),
    (
        "Lặp xen kẽ hai Tool",
        (SAME, (CHECK_INVENTORY, {"query": "RAM"})),
        [LoopGuard(), Budget(max_steps=8)],
    ),
    (
        "Đổi tham số, kết quả vẫn y hệt",
        tuple((CHECK_INVENTORY, {"query": q}) for q in ("rtx 5070 ti", "card 5070 ti", "vga 5070 ti")),
        [LoopGuard(), Budget(max_steps=8)],
    ),
    (
        "Đoán mò mã đơn",
        tuple((GET_ORDER, {"order_id": f"NG200{i}"}) for i in range(1, 9)),
        [LoopGuard(), Budget(max_steps=8)],
    ),
    ("Ngân sách 300 token", (SAME,), [Budget(max_steps=8, max_tokens=300)]),
]


def run_scenario(calls: tuple, plugins: Sequence[Plugin]) -> RunResult:
    session = Session("demo")
    session.start_turn("Đơn của tôi đâu?")
    loop = AgentLoop(stubborn(*calls), build_registry(ShopStore(DATA_DIR)), "demo", plugins=plugins)
    return loop.run(session, "Đơn của tôi đâu?")


def main() -> None:
    print(f"{'CẤU HÌNH':<32}{'LỜI GỌI TOOL':<14}{'KIỂU DỪNG':<18}CHI TIẾT")
    for title, calls, plugins in SCENARIOS:
        result = run_scenario(calls, plugins)
        print(f"{title:<32}{len(result.calls):<14}{result.stop.reason.value:<18}{result.stop.detail}")


if __name__ == "__main__":
    main()
