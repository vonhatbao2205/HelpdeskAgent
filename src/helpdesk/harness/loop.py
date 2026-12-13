"""Vòng lặp Agent: port `packages/agent/src/agent-loop.ts` của Pi sang Python.

Mỗi vòng có năm chặng (slide Buổi 1); chỉ chặng 2 là của model:

    1. dựng ngữ cảnh → 2. model đề xuất → 3. harness gọi Tool → 4. ghi kết quả → 5. xét điều kiện dừng

Lõi này không biết gì về đơn hàng hay ngân sách: nghiệp vụ nằm trong Tool, luật dừng nằm trong plugin.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, TypeVar

from ..models import ModelClient, ModelError
from .plugin import CallRecord, Plugin, Retry, RunState, Stop, StopReason
from .session import Session
from .tools import PreparedCall, ToolRegistry, ToolResult, failure
from .types import ModelReply, ToolCall, Usage

T = TypeVar("T")

# Nhận trạng thái và lý do dừng, trả câu gửi cho khách (theo run_error_handlers của OpenAI Agents SDK).
Finalizer = Callable[[RunState, Stop], str]


def default_finalizer(run: RunState, stop: Stop) -> str:
    return stop.answer or f"Chưa có câu trả lời: {stop.detail or stop.code}."


@dataclass(frozen=True)
class RunResult:
    answer: str
    stop: Stop
    steps: int
    usage: Usage
    elapsed: float
    calls: list[CallRecord]


class AgentLoop:
    def __init__(
        self,
        model: ModelClient,
        tools: ToolRegistry,
        system: str,
        *,
        plugins: Sequence[Plugin] = (),
        finalizer: Finalizer = default_finalizer,
    ) -> None:
        self._model = model
        self._tools = tools
        self._system = system
        self._plugins = plugins
        self._finalizer = finalizer

    def run(
        self,
        session: Session,
        text: str,
        *,
        context: dict[str, Any] | None = None,
        usage: Usage | None = None,
    ) -> RunResult:
        """Chạy một lượt hỏi đáp trên turn hiện tại của `session`. `usage` là phần đã tiêu trước vòng lặp."""
        run = RunState(session, text, context or {}, usage or Usage())
        session.append("user.message", content=text, context=run.context)
        for plugin in self._plugins:
            plugin.on_run_start(run)
        try:
            stop = self._loop(run)
        except ModelError as error:
            stop = Stop(StopReason.STUCK, f"model_{error.kind}", str(error))
        return self._finish(run, stop)

    def _loop(self, run: RunState) -> Stop:
        while True:
            # Chặng 5 của vòng trước (và chốt đầu tiên trước khi tốn tiền gọi model).
            stop = _first(plugin.check_stop(run) for plugin in self._plugins)
            if stop:
                return stop
            run.step += 1
            run.session.step = run.step
            run.session.append("step.started")

            reply = self._ask_model(run)
            if reply.tool_calls:
                self._run_tools(run, reply)
                continue
            verdict = self._judge(run, reply)
            if isinstance(verdict, Stop):
                return verdict
            run.session.append("harness.message", content=verdict.feedback)

    def _ask_model(self, run: RunState) -> ModelReply:
        started = time.monotonic()
        reply = self._model.complete(
            self._system, run.session.messages, tools=self._tools.schemas(), deadline=run.deadline
        )
        run.usage += reply.usage
        run.session.append(
            "assistant.message",
            content=reply.text,
            tool_calls=[asdict(call) for call in reply.tool_calls],
            finish_reason=reply.finish_reason,
            usage=asdict(reply.usage),
            model=reply.model,
            duration_ms=round((time.monotonic() - started) * 1000),
        )
        return reply

    def _run_tools(self, run: RunState, reply: ModelReply) -> None:
        """Soát lần lượt, chạy cả lô, rồi ghi kết quả theo đúng thứ tự model yêu cầu."""
        planned: list[tuple[ToolCall, str, PreparedCall | ToolResult]] = []
        for call in reply.tool_calls:
            run.session.append("tool.started", call_id=call.id, name=call.name, arguments=call.arguments)
            if reply.finish_reason == "length":
                # JSON bị cắt vẫn có thể parse được nhưng thiếu tham số, nên không chạy lời gọi nào.
                outcome = failure(
                    "truncated_call", "Câu trả lời chạm trần output token; gọi lại ngắn gọn hơn"
                )
            else:
                outcome = self._tools.prepare(call)
            signature = _signature(call, outcome)
            if isinstance(outcome, PreparedCall):
                blocked = _first(p.before_tool(run, call.name, signature) for p in self._plugins)
                outcome = blocked or outcome
            planned.append((call, signature, outcome))

        results = iter(self._tools.dispatch([o for _, _, o in planned if isinstance(o, PreparedCall)]))
        for call, signature, outcome in planned:
            result = next(results) if isinstance(outcome, PreparedCall) else outcome
            record = CallRecord(run.step, call.name, signature, result)
            run.calls.append(record)
            notes = [note for p in self._plugins if (note := p.after_tool(run, record))]
            shown = replace(result, notes=tuple(notes)).render(self._tools.max_result_chars(call.name))
            run.session.append(
                "tool.result",
                call_id=call.id,
                name=call.name,
                signature=signature,
                content=shown,  # phần model đọc, có thể đã cắt
                payload=result.payload,  # bản đầy đủ để dựng lại lượt chạy
                duration_ms=result.duration_ms,
            )

    def _judge(self, run: RunState, reply: ModelReply) -> Stop | Retry:
        if reply.finish_reason == "length":
            return Retry("Câu trả lời bị cắt vì quá dài. Viết lại ngắn gọn hơn.")
        if not reply.text:
            return Retry("Bạn chưa trả lời gì. Gọi Tool hoặc trả lời khách.")
        verdict = _first(plugin.on_final(run, reply.text) for plugin in self._plugins)
        return verdict or Stop(StopReason.COMPLETED, "answered", answer=reply.text)

    def _finish(self, run: RunState, stop: Stop) -> RunResult:
        answer = self._finalizer(run, stop)
        if stop.answer is None:
            # Lịch sử đang kết thúc ở kết quả Tool; ghi câu harness nói thay để lượt sau đọc tiếp được.
            run.session.append(
                "assistant.message",
                content=answer,
                tool_calls=[],
                finish_reason="harness",
                usage=asdict(Usage()),
            )
        run.session.append(
            "turn.completed",
            reason=stop.reason.value,
            code=stop.code,
            detail=stop.detail,
            answer=answer,
            steps=run.step,
            tool_calls=len(run.calls),
            usage=asdict(run.usage),
            elapsed_ms=round(run.elapsed * 1000),
        )
        return RunResult(answer, stop, run.step, run.usage, run.elapsed, run.calls)


def _first(values: Iterable[T | None]) -> T | None:
    return next((value for value in values if value is not None), None)


def _signature(call: ToolCall, outcome: PreparedCall | ToolResult) -> str:
    """'ng 1001' và 'NG1001' cho cùng chữ ký, vì lấy từ tham số SAU khi Pydantic chuẩn hoá."""
    if isinstance(outcome, PreparedCall):
        arguments = outcome.args.model_dump(mode="json", exclude_defaults=True)
    else:
        try:
            arguments = json.loads(call.arguments)
        except ValueError:
            return call.arguments
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)
