"""Vòng lặp Agent: port `packages/agent/src/agent-loop.ts` và `agent.ts` của Pi sang Python.

Mỗi vòng có năm chặng (slide Buổi 1); chỉ chặng 2 là của model:

    1. dựng ngữ cảnh → 2. model đề xuất → 3. harness gọi Tool → 4. ghi kết quả → 5. xét điều kiện dừng

Lõi này không biết gì về đơn hàng hay ngân sách: nghiệp vụ nằm trong Tool, luật dừng nằm trong plugin.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import TypeVar

from ..models import ModelClient, ModelError, ModelEvent
from .abort import Aborted, AbortSignal
from .approval import DENIAL_HINTS, ApprovalOutcome, ApprovalRequest, Approver, decide
from .plugin import Amend, CallRecord, Plugin, Retry, RunState, Stop, StopReason
from .session import Session, SessionError
from .text import truncate_middle
from .tools import PreparedCall, Tool, ToolRegistry, ToolResult, failure
from .types import ModelReply, ToolCall, Usage

log = logging.getLogger(__name__)

T = TypeVar("T")

# Token đặc biệt hoặc byte hỏng lọt vào văn bản: lỗi sinh chữ của model, không bao giờ là nội dung thật.
GARBLED = re.compile(r"<\|[^|<>]{1,40}\|>|<unk>|</?s>|\ufffd")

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
        approver: Approver | None = None,
        finalizer: Finalizer = default_finalizer,
    ) -> None:
        self._model = model
        self._tools = tools
        self._system = system
        self._plugins = plugins
        self._approver = approver
        self._finalizer = finalizer
        self._inbox: queue.SimpleQueue[str] = queue.SimpleQueue()

    # --- dùng từ bên ngoài, gọi được từ thread khác ----------------------------------------------------------

    def steer(self, text: str) -> None:
        """Khách nhắn thêm khi Agent đang chạy: model đọc tin này ở bước kế tiếp, không phải đợi hết lượt."""
        self._inbox.put(text)

    def take_unread(self) -> list[str]:
        """Các tin nhắn thêm mà lượt vừa rồi chưa kịp đọc (đến đúng lúc dừng)."""
        texts = []
        while True:
            try:
                texts.append(self._inbox.get_nowait())
            except queue.Empty:
                return texts

    def new_run(self, session: Session, signal: AbortSignal | None = None) -> RunState:
        return RunState(session, self._model, self._system, self._tools.schemas(), signal or AbortSignal())

    def run(self, session: Session, text: str, *, signal: AbortSignal | None = None) -> RunResult:
        """Chạy trọn một lượt hỏi đáp. Luôn trả kết quả, trừ khi chính file hội thoại không ghi được."""
        session.start_turn(text)
        run = self.new_run(session, signal)
        try:
            stop = self._loop(run, text)
        except (Aborted, KeyboardInterrupt):
            stop = Stop(StopReason.INTERRUPTED, "user_abort")
        except ModelError as error:
            if error.kind == "timeout" and run.deadline is not None and time.monotonic() >= run.deadline:
                stop = Stop(StopReason.BUDGET, "seconds", f"hết giờ sau {run.elapsed:.0f} giây")
            else:
                stop = Stop(StopReason.STUCK, f"model_{error.kind}", str(error))
        except SessionError:
            raise
        except Exception as error:
            log.exception("Harness hỏng")
            stop = Stop(StopReason.STUCK, "harness_error", type(error).__name__)
        return self._finish(run, stop)

    # --- vòng lặp --------------------------------------------------------------------------------------------

    def _loop(self, run: RunState, text: str) -> Stop:
        for plugin in self._plugins:
            plugin.on_run_start(run)
        self._receive(run, text)
        while True:
            run.signal.check()
            for extra in self.take_unread():
                self._receive(run, extra)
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
                if verdict.reason is not StopReason.COMPLETED or self._inbox.empty():
                    return verdict
                verdict = Retry(
                    "Câu trả lời vừa rồi CHƯA được gửi vì khách mới nhắn thêm. Đọc tin nhắn mới bên dưới rồi viết "
                    "một câu trả lời đầy đủ cho tất cả."
                )
            run.session.append("harness.message", content=verdict.feedback)

    def _receive(self, run: RunState, text: str) -> None:
        run.questions.append(text)
        try:
            for plugin in self._plugins:
                plugin.on_message(run, text)
        finally:
            run.session.append("user.message", content=text, context=dict(run.context))

    def _ask_model(self, run: RunState) -> ModelReply:
        while True:
            for plugin in self._plugins:
                plugin.before_model(run)
            started = time.monotonic()
            try:
                reply = self._model.complete(
                    run.system,
                    run.session.messages,
                    tools=run.tool_schemas,
                    allow_tools=run.allow_tools,
                    deadline=run.deadline,
                    signal=run.signal,
                    listener=lambda event: _relay(run.session, event),
                )
                break
            except ModelError as error:
                if not any([plugin.on_model_error(run, error) for plugin in self._plugins]):
                    raise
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
        planned = [(call, *self._plan(run, reply, call)) for call in reply.tool_calls]
        ready = [outcome for _, _, outcome in planned if isinstance(outcome, PreparedCall)]
        results = iter(self._tools.dispatch(ready, run.signal))
        for call, signature, outcome in planned:
            ran = isinstance(outcome, PreparedCall)
            result = next(results) if ran else outcome
            tool = self._tools.get(call.name)
            record = CallRecord(
                run.step, tool.name if tool else call.name, signature, result, ran and outcome.tool.writes
            )
            run.calls.append(record)
            amends = [amend for plugin in self._plugins if (amend := plugin.after_tool(run, record))]
            run.session.append(
                "tool.result",
                call_id=call.id,
                name=record.name,
                signature=signature,
                content=_present(result, tool, amends),  # phần model đọc, có thể đã cắt
                payload=result.payload,  # bản đầy đủ để dựng lại lượt chạy
                duration_ms=result.duration_ms,
            )

    def _plan(
        self, run: RunState, reply: ModelReply, call: ToolCall
    ) -> tuple[str, PreparedCall | ToolResult]:
        """Quyết định một lời gọi có được chạy không, theo thứ tự: hợp lệ → plugin cho phép → người duyệt."""
        run.session.append("tool.started", call_id=call.id, name=call.name, arguments=call.arguments)
        if reply.finish_reason == "length":
            # JSON bị cắt vẫn có thể parse được nhưng thiếu tham số, nên không chạy lời gọi nào.
            outcome = failure("truncated_call", "Câu trả lời chạm trần output token; gọi lại ngắn gọn hơn")
        elif not run.allow_tools:
            outcome = failure("tools_disabled", "Không được gọi Tool nữa; trả lời bằng dữ liệu đã có")
        else:
            outcome = self._tools.prepare(call)
        if not isinstance(outcome, PreparedCall):
            return _signature(call, None), outcome
        signature = _signature(call, outcome)
        blocked = _first(plugin.before_tool(run, outcome.tool, signature) for plugin in self._plugins)
        if blocked is None and outcome.tool.writes:
            blocked = self._ask_approval(run, outcome)
        return signature, blocked or outcome

    def _ask_approval(self, run: RunState, prepared: PreparedCall) -> ToolResult | None:
        tool, call_id = prepared.tool, prepared.call.id
        request = ApprovalRequest(tool.name, int(tool.side_effect), prepared.args.model_dump(mode="json"))
        run.session.append("approval.asked", call_id=call_id, **asdict(request))
        outcome = decide(self._approver, request)
        run.session.append("approval.decided", call_id=call_id, outcome=outcome.value)
        if outcome is ApprovalOutcome.ALLOWED:
            return None
        return failure(f"approval_{outcome.value}", DENIAL_HINTS[outcome])

    def _judge(self, run: RunState, reply: ModelReply) -> Stop | Retry:
        if reply.finish_reason == "length":
            return Retry("Câu trả lời bị cắt vì quá dài. Viết lại ngắn gọn hơn.")
        if reply.finish_reason == "tool_calls":
            return Retry("Bạn báo sẽ gọi Tool nhưng không kèm lời gọi nào. Gọi lại, hoặc trả lời khách.")
        if GARBLED.search(reply.text):
            return Retry("Câu trả lời vừa rồi bị lỗi ký tự. Viết lại toàn bộ câu trả lời.")
        if not reply.text:
            return Retry("Bạn chưa trả lời gì. Gọi Tool hoặc trả lời khách dựa trên kết quả ở trên.")
        verdict = _first(plugin.on_final(run, reply.text) for plugin in self._plugins)
        return verdict or Stop(StopReason.COMPLETED, "answered", answer=reply.text)

    def _finish(self, run: RunState, stop: Stop) -> RunResult:
        run.session.close_open_calls()
        try:
            answer = self._finalizer(run, stop)
        except Exception:
            log.exception("Không soạn được câu trả lời cuối")
            answer = default_finalizer(run, stop)
        if stop.answer is None:
            # Lịch sử đang kết thúc ở kết quả Tool; ghi câu harness nói thay để lượt sau đọc tiếp được.
            run.session.append("assistant.message", content=answer, tool_calls=[], finish_reason="harness")
        usage = run.usage
        run.session.append(
            "turn.completed",
            reason=stop.reason.value,
            code=stop.code,
            detail=stop.detail,
            answer=answer,
            steps=run.step,
            tool_calls=len(run.calls),
            spent=asdict(usage),  # tổng của lượt; không đặt tên "usage" để khỏi bị cộng thêm lần nữa
            elapsed_ms=round(run.elapsed * 1000),
        )
        return RunResult(answer, stop, run.step, usage, run.elapsed, run.calls)


def _relay(session: Session, event: ModelEvent) -> None:
    """Chữ đang chạy chỉ để xem nên không lưu; retry và đổi model thì lưu vì giải thích được vì sao chậm."""
    if event.kind == "text":
        session.emit("assistant.delta", **event.data)
    else:
        session.append(f"model.{event.kind}", **event.data)


def _present(result: ToolResult, tool: Tool | None, amends: list[Amend]) -> str:
    limit = tool.max_result_chars if tool else Tool.max_result_chars
    replaced = _first(amend.content for amend in amends)
    content = truncate_middle(replaced, limit) if replaced else result.render(limit)
    return "\n".join([content, *(f"[harness] {amend.note}" for amend in amends if amend.note)])


def _first(values: Iterable[T | None]) -> T | None:
    return next((value for value in values if value is not None), None)


def _signature(call: ToolCall, prepared: PreparedCall | None) -> str:
    """'ng 1001' và 'NG1001' cho cùng chữ ký, vì lấy từ tham số SAU khi Pydantic chuẩn hoá."""
    if prepared is None:
        return call.arguments
    arguments = prepared.args.model_dump(mode="json", exclude_defaults=True)
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)
