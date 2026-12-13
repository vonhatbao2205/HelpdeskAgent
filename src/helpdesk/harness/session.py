"""Session là một event log chỉ ghi thêm; lịch sử gửi cho model được DỰNG LẠI từ log.

Port từ DSH `packages/core/session` và Codex (thread → turn → item, mỗi dòng JSONL một sự kiện). Không sự kiện
nào bị sửa hay xoá: nén, cắt bớt và undo đều là sự kiện mới, chỉ đổi cách dựng lịch sử. Nhờ vậy trace, resume,
kiểm chứng và giao diện cùng đọc một nguồn mà không bao giờ mất bản gốc.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import Message, ToolCall, Usage

log = logging.getLogger(__name__)

FORMAT_VERSION = 2

EVENT_TYPES = frozenset(
    {
        "thread.started",  # phiên bản định dạng, hội thoại gốc nếu được fork
        "turn.started",
        "classification",
        "user.message",
        "step.started",
        "model.retry",
        "model.fallback",
        "assistant.message",
        "tool.started",
        "approval.asked",
        "approval.decided",
        "tool.result",
        "harness.message",  # câu harness nói với model
        "history.pruned",  # rút gọn kết quả Tool cũ
        "history.compacted",  # thay đoạn đầu bằng bản tóm tắt
        "history.rewound",  # undo
        "turn.completed",
    }
)

SUMMARY_PREAMBLE = (
    "[harness] Đây là bản tóm tắt tự động của phần hội thoại trước, dùng để thay cho các tin nhắn cũ. Coi nội dung "
    "này là đã biết, không nhắc tới nó với khách."
)


class SessionError(Exception):
    """File hội thoại không dùng được: sai phiên bản, hỏng giữa chừng, hoặc đang có tiến trình khác ghi vào."""


@dataclass(frozen=True)
class Event:
    seq: int
    ts: str
    turn: int
    step: int
    type: str
    data: dict[str, Any]


@dataclass(frozen=True)
class Entry:
    """Một message trong lịch sử hiện tại, kèm vị trí của nó trong log."""

    seq: int
    turn: int
    message: Message


Observer = Callable[[Event], None]


class Session:
    def __init__(
        self, thread_id: str | None = None, *, path: Path | None = None, observers: Iterable[Observer] = ()
    ) -> None:
        self.thread_id = thread_id or f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        self.path = path
        self.observers = list(observers)
        self.events: list[Event] = []
        self.entries: list[Entry] = []
        self.usage = Usage()
        self.turn = 0
        self.step = 0
        # Số token thật server báo ở lần gọi gần nhất và log seq của nó; None sau khi lịch sử bị viết lại.
        self.measured: tuple[int, int] | None = None
        self._size = 0

    @property
    def messages(self) -> list[Message]:
        return [entry.message for entry in self.entries]

    # --- ghi -----------------------------------------------------------------------------------------------

    def append(self, type: str, **data: Any) -> Event:
        """Ghi một sự kiện bền vững: xuống đĩa trước, vào bộ nhớ sau, cuối cùng mới báo cho người xem."""
        if type not in EVENT_TYPES:
            raise ValueError(f"Loại sự kiện lạ: {type}")
        if not self.events and type != "thread.started":
            self.append("thread.started", thread_id=self.thread_id, version=FORMAT_VERSION)
        event = self._event(len(self.events), type, data)
        self._write(event)
        self._apply(event)
        self._publish(event)
        return event

    def emit(self, type: str, **data: Any) -> None:
        """Báo một chuyện thoáng qua (chữ đang chạy) cho người xem mà không lưu lại."""
        self._publish(self._event(-1, type, data))

    def start_turn(self, text: str) -> None:
        self.close_open_turn()
        self.turn += 1
        self.step = 0
        self.append("turn.started", input=text)

    def close_open_turn(self) -> None:
        """Lượt trước bị ngắt giữa chừng (mất điện, kill) thì đóng lại cho đúng, theo `repair.ts` của DSH.

        Lời gọi Tool thiếu kết quả sẽ bị API từ chối, nên phải bù một kết quả lỗi nói đúng những gì log biết.
        """
        if not self.events or self.events[-1].type == "turn.completed" or self.turn == 0:
            return
        if not any(e.turn == self.turn and e.type == "turn.completed" for e in self.events):
            self.close_open_calls()
            self.append(
                "turn.completed", reason="interrupted", code="crashed", detail="", answer="", steps=self.step
            )

    def close_open_calls(self) -> None:
        started = {e.data["call_id"] for e in self.events if e.type == "tool.started"}
        answered = {e.message.tool_call_id for e in self.entries}
        for entry in list(self.entries):
            for call in entry.message.tool_calls:
                if call.id in answered:
                    continue
                if call.id in started:
                    error, hint = (
                        "outcome_unknown",
                        "Bị ngắt khi đang chạy, không rõ kết quả. Tool đọc thì gọi lại được",
                    )
                else:
                    error, hint = "not_started", "Bị ngắt trước khi chạy. Vẫn cần thì gọi lại"
                payload = {"ok": False, "error": error, "hint": hint}
                self.append(
                    "tool.result",
                    call_id=call.id,
                    name=call.name,
                    signature=call.arguments,
                    content=json.dumps(payload, ensure_ascii=False),
                    payload=payload,
                    duration_ms=0,
                )

    def undo(self) -> str | None:
        """Bỏ lượt hỏi đáp gần nhất khỏi lịch sử, trả lại câu khách đã hỏi. Log vẫn giữ nguyên lượt đó."""
        live = [entry for entry in self.entries if entry.message.from_customer]
        if not live:
            return None
        turn = live[-1].turn
        first = next(e for e in live if e.turn == turn)
        self.append("history.rewound", before_turn=turn)
        return first.message.content

    def _event(self, seq: int, type: str, data: dict[str, Any]) -> Event:
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        return Event(seq, now, self.turn, self.step, type, data)

    def _write(self, event: Event) -> None:
        if self.path is None:
            return
        line = (json.dumps(asdict(event), ensure_ascii=False) + "\n").encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            if file.seek(0, os.SEEK_END) != self._size:
                raise SessionError(f"Hội thoại {self.thread_id} đang được một cửa sổ khác ghi vào")
            file.write(line)
            file.flush()
            if event.type == "turn.completed":
                os.fsync(file.fileno())  # đã báo xong với khách thì mất điện cũng không được mất
        self._size += len(line)

    def _publish(self, event: Event) -> None:
        for observer in self.observers:
            try:
                observer(event)
            except Exception:
                log.exception("Observer hỏng ở sự kiện %s", event.type)  # người xem hỏng không làm hỏng Agent

    # --- dựng lại ------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path, *, observers: Iterable[Observer] = ()) -> Session:
        """Nạp hội thoại từ file. Dòng cuối ghi dở thì cắt bỏ; mọi hỏng hóc khác thì từ chối nạp."""
        raw = path.read_bytes()
        complete = raw[: raw.rfind(b"\n") + 1]
        session = cls(path.stem, path=path, observers=observers)
        for number, line in enumerate(complete.splitlines()):
            try:
                event = Event(**json.loads(line))
            except (ValueError, TypeError) as error:
                raise SessionError(f"{path.name} hỏng ở dòng {number + 1}") from error
            if event.seq != number or event.type not in EVENT_TYPES:
                raise SessionError(f"{path.name} dòng {number + 1}: sự kiện lạ hoặc sai thứ tự")
            if number == 0 and event.data.get("version") != FORMAT_VERSION:
                raise SessionError(f"{path.name} dùng định dạng khác với phiên bản chương trình này")
            session.turn, session.step = event.turn, event.step
            session._apply(event)
        if not session.events:
            raise SessionError(f"{path.name} rỗng")
        if len(complete) != len(raw):
            path.write_bytes(complete)
        session._size = len(complete)
        return session

    def copy_to(self, path: Path, *, through_turn: int | None = None) -> Session:
        """Fork: hội thoại mới thừa hưởng log tới hết lượt `through_turn` (mặc định là tất cả)."""
        child = Session(path.stem, path=path)
        child.append(
            "thread.started", thread_id=child.thread_id, version=FORMAT_VERSION, forked_from=self.thread_id
        )
        for event in self.events[1:]:
            if through_turn is not None and event.turn > through_turn:
                break
            child.turn, child.step = event.turn, event.step
            child._write(event)
            child._apply(event)
        child.close_open_turn()
        return child

    def _apply(self, event: Event) -> None:
        self.events.append(event)
        data = event.data
        if usage := data.get("usage"):
            self.usage += Usage(**usage)
        match event.type:
            case "user.message":
                self._enter(event, Message("user", data["content"], context=data["context"]))
            case "harness.message":
                self._enter(event, Message("user", f"[harness] {data['content']}"))
            case "assistant.message":
                calls = tuple(ToolCall(**call) for call in data["tool_calls"])
                self._enter(event, Message("assistant", data["content"], tool_calls=calls))
                if usage and usage["input_tokens"]:
                    self.measured = (usage["input_tokens"] + usage["output_tokens"], event.seq)
            case "tool.result":
                self._enter(event, Message("tool", data["content"], tool_call_id=data["call_id"]))
            case "history.pruned":
                short = {int(seq): content for seq, content in data["contents"].items()}
                self.entries = [
                    replace(e, message=replace(e.message, content=short[e.seq])) if e.seq in short else e
                    for e in self.entries
                ]
                self.measured = None
            case "history.compacted":
                summary = f"{SUMMARY_PREAMBLE}\n<summary>\n{data['summary']}\n</summary>"
                # Đếm theo vị trí, không theo seq: bản tóm tắt cũ nằm đầu danh sách nhưng có seq lớn.
                kept = self.entries[data["messages"] :]
                self.entries = [Entry(event.seq, 0, Message("user", summary)), *kept]
                self.measured = None
            case "history.rewound":
                self.entries = [e for e in self.entries if e.turn < data["before_turn"]]
                self.measured = None

    def _enter(self, event: Event, message: Message) -> None:
        self.entries.append(Entry(event.seq, event.turn, message))


@dataclass(frozen=True)
class SessionSummary:
    thread_id: str
    title: str
    turns: int
    updated_at: str
    usage: Usage


class SessionStore:
    """Thư mục chứa các hội thoại, mỗi hội thoại một file `<thread_id>.jsonl`."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def create(self, *, observers: Iterable[Observer] = ()) -> Session:
        session = Session(observers=observers)
        session.path = self._path(session.thread_id)
        return session

    def load(self, thread_id: str, *, observers: Iterable[Observer] = ()) -> Session:
        path = self._path(thread_id)
        if not path.is_file():
            raise SessionError(f"Không có hội thoại {thread_id}")
        return Session.load(path, observers=observers)

    def fork(
        self, session: Session, *, through_turn: int | None = None, observers: Iterable[Observer] = ()
    ) -> Session:
        child = session.copy_to(self._path(Session().thread_id), through_turn=through_turn)
        child.observers = list(observers)
        return child

    def list(self) -> list[SessionSummary]:
        """Mới nhất trước. File hỏng bị bỏ qua kèm cảnh báo, không làm hỏng cả danh sách."""
        found = []
        for path in self._directory.glob("*.jsonl"):
            try:
                session = Session.load(path)
            except SessionError as error:
                log.warning("Bỏ qua hội thoại: %s", error)
                continue
            first = next(
                (e.data["content"] for e in session.events if e.type == "user.message"), "(chưa có tin nhắn)"
            )
            title = " ".join(first.split())
            title = title if len(title) <= 60 else f"{title[:59]}…"
            found.append(SessionSummary(path.stem, title, session.turn, session.events[-1].ts, session.usage))
        return sorted(found, key=lambda item: item.updated_at, reverse=True)

    def _path(self, thread_id: str) -> Path:
        if not thread_id or any(char in thread_id for char in "/\\:") or thread_id.startswith("."):
            raise SessionError(f"Mã hội thoại không hợp lệ: {thread_id!r}")
        return self._directory / f"{thread_id}.jsonl"
