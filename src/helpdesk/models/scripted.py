"""Model giả lập chạy theo kịch bản: dùng cho test và demo offline, không cần mạng hay API key."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Sequence
from typing import Any

from ..harness.types import Message, ModelReply, ToolCall, Usage
from .base import ModelEvent, ModelInfo

Turn = ModelReply | Exception | Callable[[Sequence[Message]], ModelReply]


class ScriptedModel:
    """Trả lần lượt từng phần tử của `turns`. Hết kịch bản thì lặp lại phần tử cuối nếu `repeat_last`."""

    def __init__(
        self, turns: Sequence[Turn], *, repeat_last: bool = False, info: ModelInfo | None = None
    ) -> None:
        self.info = info or ModelInfo("scripted")
        self._turns = list(turns)
        self._repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []

    def complete(self, system, messages, *, signal=None, listener=None, **options) -> ModelReply:
        index = len(self.calls)
        self.calls.append({"system": system, "messages": list(messages), **options})
        if signal:
            signal.check()
        if index >= len(self._turns):
            if not self._repeat_last:
                raise AssertionError(f"ScriptedModel hết kịch bản ở lời gọi thứ {index + 1}")
            index = len(self._turns) - 1
        turn = self._turns[index]
        if isinstance(turn, Exception):
            raise turn
        reply = turn(messages) if callable(turn) else turn
        if listener and reply.text:
            listener(ModelEvent("text", {"text": reply.text}))
        return reply


def say(text: str, *, finish_reason: str = "stop", usage: Usage | None = None) -> ModelReply:
    return ModelReply(
        text=text, finish_reason=finish_reason, usage=usage or Usage(1, 100, 0, 20), model="scripted"
    )


_call_ids = itertools.count(1)


def call(*calls: tuple[str, dict[str, Any] | str], finish_reason: str = "tool_calls") -> ModelReply:
    """`call(("shop_get_order", {"order_id": "NG1001"}))`; nhiều tuple = nhiều lời gọi trong một bước."""
    made = tuple(
        ToolCall(f"call_{next(_call_ids)}", name, args if isinstance(args, str) else json.dumps(args))
        for name, args in calls
    )
    return ModelReply(
        tool_calls=made, finish_reason=finish_reason, usage=Usage(1, 100, 0, 20), model="scripted"
    )
