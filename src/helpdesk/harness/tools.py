"""Tool registry và pipeline thực thi: tìm Tool → sửa và soát tham số → chạy → soát kết quả.

Port từ:
- DSH `packages/core/tools`: chia giai đoạn, lỗi Tool là dữ liệu chứ không làm chết vòng lặp, kết quả phải đúng
  khuôn đã khai, chạy song song có trần và Tool độc quyền thì chạy một mình.
- Pi `agent-loop.ts`: lời gọi nào cũng phải có kết quả, kể cả khi bị chặn, bị ngắt hay sai tham số.
- Hermes `conversation_loop.py`: sửa tên Tool và tham số hỏng nhẹ, gợi ý tên đúng.
- OpenAI Agents SDK `function_schema.py`: sinh JSON Schema từ type hint.

Mọi kết quả đều theo một khuôn: {"ok": true, ...} hoặc {"ok": false, "error": ..., "hint": ...}.
"""

from __future__ import annotations

import ast
import difflib
import inspect
import json
import logging
import queue
import re
import threading
import time
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, ValidationError

from .abort import POLL_SECONDS, Aborted, AbortSignal
from .text import truncate_middle
from .types import ToolCall

log = logging.getLogger(__name__)

MAX_PARALLEL = 8
TRANSIENT_ATTEMPTS = 3


class SideEffect(IntEnum):
    """Bốn mức tác dụng phụ của Tool (slide Buổi 2)."""

    READ_LOCAL = 0
    READ_NETWORK = 1
    WRITE_REVERSIBLE = 2
    WRITE_IRREVERSIBLE = 3


class ToolError(Exception):
    """Lỗi nghiệp vụ mà model nên đọc để tự sửa; `hint` nói bước tiếp theo."""

    def __init__(self, error: str, hint: str) -> None:
        super().__init__(error)
        self.error = error
        self.hint = hint


class TransientToolError(Exception):
    """Lỗi tạm thời (file đang được ghi, mạng chập chờn). Tool đọc sẽ được harness tự thử lại, Tool ghi thì không."""


@dataclass(frozen=True)
class ToolContext:
    """Thông tin về lần gọi hiện tại, dành cho Tool chạy lâu: Tool khai tham số thứ hai kiểu này để nhận."""

    call_id: str
    signal: AbortSignal
    deadline: float


@dataclass(frozen=True)
class ToolResult:
    payload: dict[str, Any]
    duration_ms: int = 0

    @property
    def is_error(self) -> bool:
        return not self.payload["ok"]

    def render(self, max_chars: int) -> str:
        return truncate_middle(json.dumps(self.payload, ensure_ascii=False), max_chars)


def failure(error: str, hint: str, **extra: Any) -> ToolResult:
    return ToolResult({"ok": False, "error": error, "hint": hint, **extra})


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    result_model: type[BaseModel]
    run: Callable[..., BaseModel]
    wants_context: bool = False
    side_effect: SideEffect = SideEffect.READ_LOCAL
    timeout_s: float = 10.0
    max_result_chars: int = 4000
    max_calls_per_turn: int = 10
    exclusive: bool = False  # không chạy cùng lúc với Tool khác

    @property
    def writes(self) -> bool:
        return self.side_effect >= SideEffect.WRITE_REVERSIBLE

    def schema(self) -> dict[str, Any]:
        parameters = self.args_model.model_json_schema()
        for noise in ("title", "description"):
            parameters.pop(noise, None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": parameters},
        }


@dataclass(frozen=True)
class PreparedCall:
    """Lời gọi đã qua kiểm tra: Tool có thật, tham số hợp lệ."""

    call: ToolCall
    tool: Tool
    args: BaseModel


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, name: str, **options: Any) -> Callable[[Callable], Callable]:
        """Decorator. Docstring là mô tả cho model; type hint của tham số đầu và của giá trị trả về là schema."""

        def register(fn: Callable) -> Callable:
            hints = typing.get_type_hints(fn)
            result_model = hints.pop("return", None)
            parameters = [hints.get(p) for p in inspect.signature(fn).parameters]
            typed = [
                p for p in (*parameters[:1], result_model) if inspect.isclass(p) and issubclass(p, BaseModel)
            ]
            if len(typed) != 2 or not fn.__doc__ or parameters[1:] not in ([], [ToolContext]):
                raise TypeError(
                    f"Tool {name} cần docstring, tham số đầu và kết quả là BaseModel, tham số thứ hai (nếu có) "
                    "là ToolContext"
                )
            description = " ".join(fn.__doc__.split())
            self.add(Tool(name, description, typed[0], typed[1], fn, len(parameters) == 2, **options))
            return fn

        return register

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name} đã được đăng ký")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name) or self._tools.get(_fold(name))

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def prepare(self, call: ToolCall) -> PreparedCall | ToolResult:
        """Soát tên và tham số. Không đạt thì trả luôn ToolResult lỗi cho model đọc."""
        tool = self.get(call.name)
        if tool is None:
            return self._unknown(call.name)
        try:
            args = tool.args_model.model_validate(parse_arguments(call.arguments))
        except ValidationError as error:
            problems = [f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()]
        except ValueError as error:
            problems = [f"arguments: {error}"]
        else:
            return PreparedCall(call, tool, args)
        return failure("invalid_arguments", "Sửa tham số theo problems rồi gọi lại", problems=problems)

    def _unknown(self, name: str) -> ToolResult:
        available = ", ".join(self._tools)
        if not name.strip():
            return failure("unknown_tool", f"Tên Tool bị trống. Các Tool gọi được: {available}")
        words = sorted(_fold(name).split("_"))
        reordered = [known for known in self._tools if sorted(known.split("_")) == words]
        close = reordered or difflib.get_close_matches(_fold(name), self._tools, n=1, cutoff=0.7)
        hint = f"Có phải ý bạn là {close[0]}? " if close else ""
        return failure("unknown_tool", f"{hint}Các Tool gọi được: {available}")

    def dispatch(self, batch: Sequence[PreparedCall], signal: AbortSignal | None = None) -> list[ToolResult]:
        """Chạy các lời gọi của một bước, kết quả giữ đúng thứ tự.

        Các Tool đọc liền nhau chạy song song; Tool ghi và Tool độc quyền chạy một mình, đúng vị trí của nó.
        """
        signal = signal or AbortSignal()
        results: list[ToolResult] = []
        group: list[PreparedCall] = []
        for prepared in batch:
            alone = prepared.tool.writes or prepared.tool.exclusive
            if group and (alone or len(group) == MAX_PARALLEL):
                results += _run_group(group, signal)
                group = []
            group.append(prepared)
            if alone:
                results += _run_group(group, signal)
                group = []
        return results + _run_group(group, signal)


def parse_arguments(raw: str) -> dict[str, Any]:
    """Đọc tham số model sinh ra, chấp nhận vài lỗi hình thức hay gặp. Không đoán nội dung.

    Sửa được: bọc code fence, JSON bị mã hoá hai lần, nháy đơn và None/True kiểu Python, dấu phẩy thừa ở cuối.
    """
    text = (raw or "").strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
        text = fenced.group(1)
    value: Any = text or "{}"
    for _ in range(2):  # lần hai dành cho JSON bị mã hoá hai lần
        if isinstance(value, str):
            value = _parse_literal(value)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("phải là một object JSON")
    return value


def _parse_literal(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as error:
        try:
            return ast.literal_eval(text)  # chỉ đọc hằng số, không chạy code
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            raise ValueError(f"JSON không hợp lệ: {error}") from None


def _fold(name: str) -> str:
    """'Shop-Get-Order' → 'shop_get_order'."""
    return re.sub(r"[\s.-]+", "_", name.strip()).lower()


def _run_group(group: Sequence[PreparedCall], signal: AbortSignal) -> list[ToolResult]:
    return [running.wait() for running in [_Running(prepared, signal) for prepared in group]]


class _Running:
    """Một Tool đang chạy trên thread riêng, để timeout và lệnh ngắt không phụ thuộc vào thiện chí của Tool."""

    def __init__(self, prepared: PreparedCall, signal: AbortSignal) -> None:
        self._tool = prepared.tool
        self._args = prepared.args
        self._signal = signal
        self._started = time.monotonic()
        self._deadline = self._started + prepared.tool.timeout_s
        self._context = ToolContext(prepared.call.id, signal, self._deadline)
        self._outcome: queue.SimpleQueue[ToolResult] = queue.SimpleQueue()
        self._skipped = signal.aborted
        if not self._skipped:
            threading.Thread(target=lambda: self._outcome.put(self._run()), daemon=True).start()

    def wait(self) -> ToolResult:
        if self._skipped:
            return self._timed(failure("aborted", "Người dùng đã dừng trước khi Tool chạy").payload)
        while True:
            try:
                return self._outcome.get(timeout=POLL_SECONDS)
            except queue.Empty:
                pass
            if self._signal.aborted:
                return self._abandoned("aborted", "Người dùng đã dừng")
            if time.monotonic() >= self._deadline:
                return self._abandoned(
                    "timeout", "Quá thời gian chờ. Không gọi lại y hệt; báo khách là hiện chưa tra được"
                )

    def _run(self) -> ToolResult:
        attempts = 1 if self._tool.writes else TRANSIENT_ATTEMPTS
        for attempt in range(1, attempts + 1):
            try:
                extra = (self._context,) if self._tool.wants_context else ()
                value = self._tool.run(self._args, *extra)
                if not isinstance(value, self._tool.result_model):
                    raise TypeError(f"trả {type(value).__name__}, đã khai {self._tool.result_model.__name__}")
                return self._timed({"ok": True, **value.model_dump(mode="json", exclude_none=True)})
            except ToolError as error:
                return self._timed(failure(error.error, error.hint).payload)
            except Aborted:
                return self._abandoned("aborted", "Người dùng đã dừng")  # Tool tự dừng theo tín hiệu ngắt
            except TransientToolError as error:
                log.warning("Tool %s lỗi tạm thời (lần %d/%d): %s", self._tool.name, attempt, attempts, error)
                if attempt < attempts:
                    time.sleep(min(0.1 * 2**attempt, max(0.0, self._deadline - time.monotonic())))
            except Exception:
                # Chi tiết kỹ thuật nằm ở log vận hành; model không cần và không nên thấy stack trace.
                log.exception("Tool %s hỏng", self._tool.name)
                return self._timed(failure("internal_error", _DOWN).payload)
        return self._timed(failure("unavailable", _DOWN).payload)

    def _abandoned(self, error: str, reason: str) -> ToolResult:
        hint = (
            f"{reason}. Chưa rõ đã ghi hay chưa, phải kiểm tra trước khi gọi lại"
            if self._tool.writes
            else reason
        )
        return self._timed(failure(error, hint).payload)

    def _timed(self, payload: dict[str, Any]) -> ToolResult:
        return ToolResult(payload, round((time.monotonic() - self._started) * 1000))


_DOWN = "Hệ thống tra cứu đang lỗi. Không gọi lại y hệt; báo khách là hiện chưa tra được"
