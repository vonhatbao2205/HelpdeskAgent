"""Tool registry và pipeline thực thi.

Port từ ba nguồn:
- DSH `packages/core/tools`: chia giai đoạn prepare → dispatch, lỗi Tool là dữ liệu chứ không làm chết vòng
  lặp, thiếu kênh duyệt thì TỪ CHỐI Tool ghi.
- Pi `agent-loop.ts`: lời gọi nào cũng phải có kết quả, kể cả khi bị chặn hay sai tham số.
- OpenAI Agents SDK `function_schema.py`: sinh JSON Schema từ type hint.

Mọi kết quả đều theo một khuôn: {"ok": true, ...} hoặc {"ok": false, "error": ..., "hint": ...}.
"""

from __future__ import annotations

import difflib
import json
import logging
import threading
import time
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, ValidationError

from .types import ToolCall

log = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class ToolResult:
    payload: dict[str, Any]
    duration_ms: int = 0
    notes: tuple[str, ...] = ()  # nhắc nhở do harness gắn thêm, không phải dữ liệu của Tool

    @property
    def is_error(self) -> bool:
        return not self.payload["ok"]

    def render(self, max_chars: int) -> str:
        """Văn bản model đọc. Quá dài thì cắt ở giữa, giữ đầu và đuôi (theo Codex)."""
        text = json.dumps(self.payload, ensure_ascii=False)
        if len(text) > max_chars:
            head, tail = max_chars * 2 // 3, max_chars // 3
            text = f"{text[:head]} …[đã cắt {len(text) - head - tail} ký tự]… {text[-tail:]}"
        return "\n".join([text, *(f"[harness] {note}" for note in self.notes)])


def failure(error: str, hint: str, **extra: Any) -> ToolResult:
    return ToolResult({"ok": False, "error": error, "hint": hint, **extra})


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Any], dict[str, Any]]
    side_effect: SideEffect = SideEffect.READ_LOCAL
    timeout_s: float = 10.0
    max_result_chars: int = 4000

    @property
    def writes(self) -> bool:
        return self.side_effect >= SideEffect.WRITE_REVERSIBLE

    def schema(self) -> dict[str, Any]:
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        parameters.pop("description", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": parameters},
        }


@dataclass(frozen=True)
class PreparedCall:
    """Lời gọi đã qua kiểm tra: Tool có thật, tham số hợp lệ, được phép chạy."""

    call: ToolCall
    tool: Tool
    args: BaseModel


Approver = Callable[[Tool, BaseModel], bool]


class ToolRegistry:
    def __init__(self, *, approver: Approver | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self._approver = approver

    def tool(self, name: str, **options: Any) -> Callable[[Callable], Callable]:
        """Decorator: docstring là mô tả cho model, type hint của tham số duy nhất là schema."""

        def register(fn: Callable) -> Callable:
            hints = typing.get_type_hints(fn)
            hints.pop("return", None)
            if len(hints) != 1 or not fn.__doc__:
                raise TypeError(f"Tool {name} cần docstring và đúng một tham số kiểu BaseModel")
            (args_model,) = hints.values()
            self.add(Tool(name, " ".join(fn.__doc__.split()), args_model, fn, **options))
            return fn

        return register

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name} đã được đăng ký")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def max_result_chars(self, name: str) -> int:
        tool = self._tools.get(name)
        return tool.max_result_chars if tool else Tool.max_result_chars

    def prepare(self, call: ToolCall) -> PreparedCall | ToolResult:
        """Soát tên, tham số và quyền. Không đạt thì trả luôn ToolResult lỗi cho model đọc."""
        tool = self._tools.get(call.name)
        if tool is None:
            close = difflib.get_close_matches(call.name, self._tools, n=1)
            hint = f"Có phải ý bạn là {close[0]}? " if close else ""
            return failure("unknown_tool", f"{hint}Các Tool gọi được: {', '.join(self._tools)}")
        try:
            args = tool.args_model.model_validate_json(call.arguments or "{}")
        except ValidationError as error:
            problems = [f"{'.'.join(map(str, e['loc'])) or 'JSON'}: {e['msg']}" for e in error.errors()]
            return failure("invalid_arguments", "Sửa tham số theo problems rồi gọi lại", problems=problems)
        if tool.writes and not (self._approver and self._approver(tool, args)):
            return failure(
                "approval_denied",
                "Hành động ghi cần người duyệt và chưa được duyệt; đừng gọi lại, báo cho khách",
            )
        return PreparedCall(call, tool, args)

    def dispatch(self, batch: Sequence[PreparedCall]) -> list[ToolResult]:
        """Chạy các lời gọi của một bước, kết quả giữ đúng thứ tự. Có Tool ghi thì chạy tuần tự."""
        if any(prepared.tool.writes for prepared in batch):
            return [_Running(prepared).wait() for prepared in batch]
        return [running.wait() for running in [_Running(prepared) for prepared in batch]]


class _Running:
    """Một Tool đang chạy trên thread riêng để timeout không phụ thuộc vào thiện chí của Tool."""

    def __init__(self, prepared: PreparedCall) -> None:
        self._prepared = prepared
        self._started = time.monotonic()
        self._outcome: ToolResult | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            value = self._prepared.tool.run(self._prepared.args)
            json.dumps(value)  # kết quả phải ghi được ra log và gửi được cho model
            self._outcome = ToolResult({"ok": True, **value}, self._elapsed())
        except ToolError as error:
            self._outcome = ToolResult(failure(error.error, error.hint).payload, self._elapsed())
        except Exception:
            # Chi tiết kỹ thuật nằm ở log vận hành; model không cần và không nên thấy stack trace.
            log.exception("Tool %s hỏng", self._prepared.tool.name)
            hint = "Hệ thống tra cứu đang lỗi. Đừng gọi lại y hệt; báo khách là chưa tra được"
            self._outcome = ToolResult(failure("internal_error", hint).payload, self._elapsed())

    def _elapsed(self) -> int:
        return round((time.monotonic() - self._started) * 1000)

    def wait(self) -> ToolResult:
        tool = self._prepared.tool
        self._thread.join(max(0.0, self._started + tool.timeout_s - time.monotonic()))
        if self._outcome is not None:
            return self._outcome
        hint = (
            "Chưa rõ đã ghi hay chưa; kiểm tra trạng thái trước khi gọi lại"
            if tool.writes
            else "Có thể thử lại một lần; vẫn lỗi thì báo khách là chưa tra được"
        )
        return ToolResult(failure("timeout", hint).payload, self._elapsed())
