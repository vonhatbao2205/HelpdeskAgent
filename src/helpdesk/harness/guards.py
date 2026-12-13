"""Hai điều kiện dừng do CODE kiểm, không hỏi model "xong chưa": ngân sách và phát hiện lặp.

- Budget: bộ đếm của Hermes (`agent/iteration_budget.py`), mở rộng đủ bốn loại trong slide Buổi 1 là bước,
  token, thời gian, tiền.
- LoopGuard: cách lấy chữ ký (tool, tham số chuẩn hoá) và dấu vân tay kết quả của Hermes
  (`agent/tool_guardrails.py`), nhắc trước khi chặn theo DSH (`guard/repeat-tool-reminder`).
  Khác Hermes: Hermes chỉ nhắc rồi để ngân sách lo phần còn lại, ở đây lặp lần thứ 3 là DỪNG HẲN.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .plugin import CallRecord, Plugin, RunState, Stop, StopReason
from .tools import ToolResult, failure


@dataclass
class Budget(Plugin):
    """None nghĩa là không giới hạn. Giá tính theo USD cho 1 triệu token."""

    max_steps: int | None = 8
    max_tokens: int | None = 60_000
    max_seconds: float | None = 120
    max_cost_usd: float | None = None
    input_price: float = 0.0
    output_price: float = 0.0

    def on_run_start(self, run: RunState) -> None:
        # Adapter nhận deadline này để một lời gọi model bị treo không vượt ngân sách thời gian.
        run.deadline = None if self.max_seconds is None else run.started + self.max_seconds

    def check_stop(self, run: RunState) -> Stop | None:
        cost = (
            run.usage.input_tokens * self.input_price + run.usage.output_tokens * self.output_price
        ) / 1_000_000
        meters = (
            ("steps", run.step, self.max_steps, "bước"),
            ("tokens", run.usage.total_tokens, self.max_tokens, "token"),
            ("seconds", round(time.monotonic() - run.started, 1), self.max_seconds, "giây"),
            ("cost", round(cost, 6), self.max_cost_usd, "USD"),
        )
        for code, used, limit, unit in meters:
            if limit is not None and used >= limit:
                return Stop(StopReason.BUDGET, code, f"đã dùng {used}/{limit} {unit}")
        return None


@dataclass
class LoopGuard(Plugin):
    """Ba tín hiệu phát hiện lặp (slide Buổi 1), đều đếm theo BƯỚC:

    1. Trùng action: cùng (tool, tham số) xuất hiện lại trong `window` bước gần nhất.
    2. Trùng observation: tham số khác nhau nhưng kết quả giống hệt.
    3. Không tiến triển: `stall_at` bước liền không thu được dữ kiện mới nào.

    Đếm theo bước chứ không theo lời gọi, vì nhiều lời gọi trong một bước là MỘT quyết định của model: khách
    hỏi bốn món đều không bán thì bốn kết quả giống nhau là bình thường.
    """

    stop_at: int = 3
    window: int = 8
    stall_at: int = 3

    def on_run_start(self, run: RunState) -> None:
        self._stop: Stop | None = None

    def before_tool(self, run: RunState, name: str, signature: str) -> ToolResult | None:
        times = len(self._steps(run, lambda r: r.name == name and r.signature == signature)) + 1
        if times < self.stop_at:
            return None
        self._repeated_action(name, signature, times)
        return failure("loop_detected", f"Lần thứ {times} gọi y hệt nhau nên harness không chạy nữa")

    def after_tool(self, run: RunState, record: CallRecord) -> str | None:
        if self._stop:
            return None
        same_action = self._steps(run, lambda r: r.name == record.name and r.signature == record.signature)
        # Lời gọi sai tham số không đi qua before_tool nên vẫn phải đếm ở đây.
        if len(same_action) >= self.stop_at:
            self._repeated_action(record.name, record.signature, len(same_action))
            return None
        if len(same_action) > 1:
            return (
                f"Đây là lần thứ {len(same_action)} gọi {record.name} với tham số y hệt. Dùng kết quả đã có, "
                f"đổi cách làm hoặc trả lời khách; lần thứ {self.stop_at} sẽ bị dừng."
            )
        seen = fingerprint(record.result)
        same_result = self._steps(run, lambda r: r.name == record.name and fingerprint(r.result) == seen)
        if len(same_result) >= self.stop_at:
            failed = record.result.is_error
            self._stop = Stop(
                StopReason.STUCK if failed else StopReason.LOOP,
                "repeated_failure" if failed else "repeated_observation",
                f"{record.name} trả kết quả giống hệt ở {len(same_result)} bước dù tham số khác nhau",
            )
        elif len(same_result) > 1:
            return "Tham số khác nhưng kết quả giống hệt lần trước. Đừng thử thêm biến thể của cùng câu hỏi."
        return None

    def check_stop(self, run: RunState) -> Stop | None:
        return self._stop or self._stalled(run)

    def _repeated_action(self, name: str, signature: str, times: int) -> None:
        self._stop = Stop(StopReason.LOOP, "repeated_action", f"{name}({signature}) lặp lại lần thứ {times}")

    def _steps(self, run: RunState, match) -> set[int]:
        return {r.step for r in run.calls if r.step > run.step - self.window and match(r)}

    def _stalled(self, run: RunState) -> Stop | None:
        facts: set[tuple[str, str]] = set()
        last_progress = 0
        for record in run.calls:
            fact = (record.name, fingerprint(record.result))
            if not record.result.is_error and fact not in facts:
                facts.add(fact)
                last_progress = record.step
        tool_steps = {r.step: r.result.is_error for r in run.calls if r.step > last_progress}
        if len(tool_steps) < self.stall_at:
            return None
        reason = StopReason.STUCK if all(tool_steps.values()) else StopReason.LOOP
        return Stop(reason, "no_progress", f"{len(tool_steps)} bước liền không có dữ kiện mới")


def fingerprint(result: ToolResult) -> str:
    return json.dumps(result.payload, ensure_ascii=False, sort_keys=True)
