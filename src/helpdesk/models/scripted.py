"""Model giả lập chạy theo kịch bản: dùng cho test và demo offline, không cần mạng hay API key."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from ..harness.types import Message, ModelReply, ToolCall, Usage

Turn = ModelReply | Exception | Callable[[Sequence[Message]], ModelReply]


class ScriptedModel:
    """Trả lần lượt từng phần tử của `turns`. Hết kịch bản thì lặp lại phần tử cuối nếu `repeat_last`."""

    name = "scripted"

    def __init__(self, turns: Sequence[Turn], *, repeat_last: bool = False) -> None:
        self._turns = list(turns)
        self._repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []

    def complete(self, system, messages, *, tools=(), response_schema=None, deadline=None) -> ModelReply:
        index = len(self.calls)
        self.calls.append(
            {"system": system, "messages": list(messages), "tools": list(tools), "schema": response_schema}
        )
        if index >= len(self._turns):
            if not self._repeat_last:
                raise AssertionError(f"ScriptedModel hết kịch bản ở lời gọi thứ {index + 1}")
            index = len(self._turns) - 1
        turn = self._turns[index]
        if isinstance(turn, Exception):
            raise turn
        return turn(messages) if callable(turn) else turn


def say(text: str, *, finish_reason: str = "stop") -> ModelReply:
    return ModelReply(text=text, finish_reason=finish_reason, usage=Usage(1, 100, 0, 20), model="scripted")


_call_counter = 0


def call(*calls: tuple[str, dict[str, Any] | str], finish_reason: str = "tool_calls") -> ModelReply:
    """`call(("shop_get_order", {"order_id": "NG1001"}))`; nhiều tuple = nhiều lời gọi trong một bước."""
    global _call_counter
    made = []
    for name, args in calls:
        _call_counter += 1
        raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        made.append(ToolCall(id=f"call_{_call_counter}", name=name, arguments=raw))
    return ModelReply(
        tool_calls=tuple(made), finish_reason=finish_reason, usage=Usage(1, 100, 0, 20), model="scripted"
    )
