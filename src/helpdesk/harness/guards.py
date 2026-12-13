"""Hai điều kiện dừng do CODE kiểm, không hỏi model "xong chưa": ngân sách và phát hiện lặp.

Port từ Hermes (`agent/iteration_budget.py`, `agent/tool_guardrails.py`), Codex (`core/src/rollout_budget.rs`,
trần chi phí cho cả hội thoại) và DSH (`guard/repeat-tool-reminder`, nhắc trước khi chặn).

Khác Hermes: Hermes chỉ nhắc khi model lặp rồi để ngân sách lo phần còn lại, ở đây lần thứ 3 là DỪNG HẲN. Bộ dò
chu kỳ nhiều Tool (A,B,A,B...) của Hermes không được port, vì tín hiệu "không tiến triển" bên dưới luôn bắt được
các chu kỳ đó sớm hơn hoặc cùng lúc.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .plugin import Amend, CallRecord, Plugin, RunState, Stop, StopReason
from .tools import Tool, ToolResult, failure

STUB_MIN_CHARS = 400


@dataclass
class Budget(Plugin):
    """Trần cho MỘT lượt hỏi đáp, và tuỳ chọn cho cả hội thoại. None nghĩa là không giới hạn.

    - Dùng tới `warn_ratio` số bước thì nhắc model một lần để nó thu xếp.
    - `grace_call`: hết bước thì cho thêm đúng MỘT lời gọi không được dùng Tool, để model tổng kết phần đã tra.
      Kiểu dừng vẫn là hết ngân sách. Không áp dụng khi hết token, thời gian hay tiền.
    """

    max_steps: int | None = 8
    max_tokens: int | None = 60_000
    max_seconds: float | None = 120
    max_cost_usd: float | None = None
    max_session_cost_usd: float | None = None
    warn_ratio: float = 0.75
    grace_call: bool = False

    def on_run_start(self, run: RunState) -> None:
        self._warned = False
        self._grace: Stop | None = None
        # Adapter và Tool nhận deadline này, nên một lời gọi bị treo cũng không vượt ngân sách thời gian.
        run.deadline = None if self.max_seconds is None else run.started + self.max_seconds

    def check_stop(self, run: RunState) -> Stop | None:
        if self._grace:
            return self._grace  # đã dùng lời gọi ân hạn mà vẫn chưa có câu trả lời đạt
        spent = run.usage
        for code, used, limit, unit in (
            ("tokens", spent.total_tokens, self.max_tokens, "token"),
            ("seconds", round(time.monotonic() - run.started, 1), self.max_seconds, "giây"),
            ("cost", round(spent.cost_usd, 6), self.max_cost_usd, "USD"),
            (
                "session_cost",
                round(run.session.usage.cost_usd, 6),
                self.max_session_cost_usd,
                "USD cả hội thoại",
            ),
            ("steps", run.step, self.max_steps, "bước"),
        ):
            if limit is None or used < limit:
                continue
            stop = Stop(StopReason.BUDGET, code, f"đã dùng {used}/{limit} {unit}")
            if code != "steps" or not self.grace_call:
                return stop
            self._grace = stop
            run.allow_tools = False
            run.session.append(
                "harness.message",
                content="Đã hết số bước cho phép. Không gọi Tool nữa; trả lời khách bằng dữ liệu đã có và nói rõ "
                "phần nào chưa làm được.",
            )
        return None

    def after_tool(self, run: RunState, record: CallRecord) -> Amend | None:
        if self._warned or self.max_steps is None or self.max_steps < 4:
            return None
        if run.step < math.ceil(self.max_steps * self.warn_ratio):
            return None
        self._warned = True
        return Amend(f"Đã dùng {run.step}/{self.max_steps} bước. Ưu tiên trả lời bằng dữ liệu đã có.")

    def on_final(self, run: RunState, text: str) -> Stop | None:
        if self._grace is None:
            return None
        return Stop(self._grace.reason, self._grace.code, self._grace.detail, answer=text)


@dataclass
class LoopGuard(Plugin):
    """Ba tín hiệu phát hiện lặp (slide Buổi 1), đều đếm theo BƯỚC:

    1. Trùng action: cùng (tool, tham số) xuất hiện lại trong `window` bước gần nhất.
    2. Trùng observation: tham số khác nhau nhưng kết quả giống hệt.
    3. Không tiến triển: `stall_at` bước liền không thu được dữ kiện mới nào.

    Đếm theo bước chứ không theo lời gọi, vì nhiều lời gọi trong một bước là MỘT quyết định của model: khách
    hỏi bốn món đều không bán thì bốn kết quả giống nhau là bình thường. Riêng số lời gọi mỗi Tool có trần theo
    `Tool.max_calls_per_turn`, để model không quét dữ liệu bằng cách nhồi hàng chục lời gọi vào một bước.

    Tool ghi chạy thành công thì mọi bộ đếm bắt đầu lại: dữ liệu đã đổi nên đọc lại là hợp lý.
    """

    stop_at: int = 3
    window: int = 8
    stall_at: int = 3

    def __post_init__(self) -> None:
        if self.stop_at < 2 or self.stall_at < 2 or self.window < self.stop_at:
            raise ValueError("LoopGuard: stop_at, stall_at phải từ 2 trở lên và window không nhỏ hơn stop_at")

    def on_run_start(self, run: RunState) -> None:
        self._stop: Stop | None = None
        self._counts: Counter[str] = Counter()
        self._since = 0  # chỉ xét các bước sau mốc này

    def before_tool(self, run: RunState, tool: Tool, signature: str) -> ToolResult | None:
        self._counts[tool.name] += 1
        if self._counts[tool.name] > tool.max_calls_per_turn:
            self._stop = self._stop or Stop(
                StopReason.LOOP, "too_many_calls", f"{tool.name} bị gọi quá {tool.max_calls_per_turn} lần"
            )
            return failure(
                "too_many_calls", f"Mỗi lượt chỉ được gọi {tool.name} {tool.max_calls_per_turn} lần"
            )
        times = len(self._steps(run, lambda r: r.name == tool.name and r.signature == signature)) + 1
        if times < self.stop_at:
            return None
        self._repeated_action(tool.name, signature, times)
        return failure("loop_detected", f"Lần thứ {times} gọi y hệt nhau nên harness không chạy nữa")

    def after_tool(self, run: RunState, record: CallRecord) -> Amend | None:
        if record.writes and not record.result.is_error:
            self._since = run.step
            return None
        if self._stop:
            return None
        same_action = self._steps(run, lambda r: r.name == record.name and r.signature == record.signature)
        # Lời gọi sai tham số không đi qua before_tool nên vẫn phải đếm ở đây.
        if len(same_action) >= self.stop_at:
            self._repeated_action(record.name, record.signature, len(same_action))
            return None
        seen = fingerprint(record.result)
        same_result = self._steps(run, lambda r: r.name == record.name and fingerprint(r.result) == seen)
        if len(same_action) > 1:
            note = (
                f"Đây là lần thứ {len(same_action)} gọi {record.name} với tham số y hệt. Dùng kết quả đã có, "
                f"đổi cách làm hoặc trả lời khách; lần thứ {self.stop_at} sẽ bị dừng."
            )
            # Kết quả dài mà giống hệt lần trước thì không gửi lại, đỡ tốn context.
            repeated = len(same_result) > 1 and len(seen) >= STUB_MIN_CHARS
            first = min(same_result) if repeated else 0
            return Amend(
                note, f"Kết quả giống hệt kết quả ở bước {first}, xem lại ở trên." if repeated else None
            )
        if len(same_result) >= self.stop_at:
            failed = record.result.is_error
            self._stop = Stop(
                StopReason.STUCK if failed else StopReason.LOOP,
                "repeated_failure" if failed else "repeated_observation",
                f"{record.name} trả kết quả giống hệt ở {len(same_result)} bước dù tham số khác nhau",
            )
        elif len(same_result) > 1:
            return Amend(
                "Tham số khác nhưng kết quả giống hệt lần trước. Đừng thử thêm biến thể của cùng câu hỏi."
            )
        return None

    def check_stop(self, run: RunState) -> Stop | None:
        return self._stop or self._stalled(run)

    def _repeated_action(self, name: str, signature: str, times: int) -> None:
        self._stop = Stop(StopReason.LOOP, "repeated_action", f"{name}({signature}) lặp lại lần thứ {times}")

    def _steps(self, run: RunState, match: Callable[[CallRecord], bool]) -> set[int]:
        oldest = max(run.step - self.window, self._since)
        return {r.step for r in run.calls if r.step > oldest and match(r)}

    def _stalled(self, run: RunState) -> Stop | None:
        facts: set[tuple[str, str]] = set()
        last_progress = self._since
        for record in run.calls:
            fact = (record.name, fingerprint(record.result))
            if record.step > self._since and not record.result.is_error and fact not in facts:
                facts.add(fact)
                last_progress = record.step
        idle = [record for record in run.calls if record.step > last_progress]
        steps = {record.step for record in idle}
        if len(steps) < self.stall_at:
            return None
        reason = StopReason.STUCK if all(r.result.is_error for r in idle) else StopReason.LOOP
        return Stop(reason, "no_progress", f"{len(steps)} bước liền không có dữ kiện mới")


def fingerprint(result: ToolResult) -> str:
    return json.dumps(result.payload, ensure_ascii=False, sort_keys=True)
