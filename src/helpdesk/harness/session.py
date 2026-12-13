"""Session là một event log chỉ ghi thêm; lịch sử gửi cho model được DỰNG LẠI từ log.

Port từ DSH `packages/core/session` (log là nguồn sự thật duy nhất) và Codex (thread → turn → item, mỗi dòng
JSONL một sự kiện, vá lời gọi Tool bị bỏ dở). Nhờ vậy trace, resume và giao diện đều đọc cùng một nguồn.
"""

from __future__ import annotations

import json
import logging
import secrets
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import Message, ToolCall

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    """Các `type` đang dùng:

    thread.started · turn.started · classification · user.message · step.started · assistant.message ·
    tool.started · tool.result · harness.message · turn.completed
    """

    seq: int
    ts: str
    turn: int
    step: int
    type: str
    data: dict[str, Any]


Observer = Callable[[Event], None]


class Session:
    def __init__(
        self, thread_id: str | None = None, *, path: Path | None = None, observers: Iterable[Observer] = ()
    ) -> None:
        self.thread_id = thread_id or f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        self.path = path
        self.observers = list(observers)
        self.events: list[Event] = []
        self.messages: list[Message] = []
        self.turn = 0
        self.step = 0

    @classmethod
    def resume(cls, path: Path, *, observers: Iterable[Observer] = ()) -> Session:
        """Nạp lại hội thoại từ file. Dòng cuối ghi dở do mất điện thì cắt bỏ; dòng giữa hỏng thì báo lỗi."""
        raw = path.read_bytes()
        complete = raw[: raw.rfind(b"\n") + 1]
        session = cls(path.stem, path=path, observers=observers)
        for line in complete.splitlines():
            event = Event(**json.loads(line))
            session.turn, session.step = event.turn, event.step
            session._apply(event)
        if len(complete) != len(raw):
            path.write_bytes(complete)
        return session

    def append(self, type: str, **data: Any) -> Event:
        if not self.events and type != "thread.started":
            self.append("thread.started", thread_id=self.thread_id)
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        event = Event(len(self.events), now, self.turn, self.step, type, data)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        self._apply(event)
        for observer in self.observers:
            try:
                observer(event)
            except Exception:
                log.exception("Observer hỏng ở sự kiện %s", type)  # người xem hỏng không được làm hỏng Agent
        return event

    def start_turn(self, text: str) -> None:
        self._close_dangling_calls()
        self.turn += 1
        self.step = 0
        self.append("turn.started", input=text)

    def _apply(self, event: Event) -> None:
        self.events.append(event)
        data = event.data
        if event.type == "user.message":
            self.messages.append(Message("user", data["content"], context=data["context"]))
        elif event.type == "harness.message":
            self.messages.append(Message("user", f"[harness] {data['content']}"))
        elif event.type == "assistant.message":
            calls = tuple(ToolCall(**call) for call in data["tool_calls"])
            self.messages.append(Message("assistant", data["content"], tool_calls=calls))
        elif event.type == "tool.result":
            self.messages.append(Message("tool", data["content"], tool_call_id=data["call_id"]))

    def _close_dangling_calls(self) -> None:
        """Lượt trước bị ngắt giữa chừng thì lời gọi Tool thiếu kết quả, và API sẽ từ chối cả lịch sử."""
        answered = {message.tool_call_id for message in self.messages}
        for message in list(self.messages):
            for call in message.tool_calls:
                if call.id not in answered:
                    payload = {"ok": False, "error": "aborted", "hint": "Lượt trước bị ngắt, cần thì gọi lại"}
                    self.append(
                        "tool.result",
                        call_id=call.id,
                        name=call.name,
                        signature=call.arguments,
                        content=json.dumps(payload, ensure_ascii=False),
                        payload=payload,
                        duration_ms=0,
                    )
