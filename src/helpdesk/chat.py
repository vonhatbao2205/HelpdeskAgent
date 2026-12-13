"""Trò chuyện trên terminal.

Thread chính luôn đợi người dùng gõ, Agent chạy ở thread riêng. Nhờ vậy khách nhắn thêm được khi Agent đang trả lời
(Agent đọc ngay ở bước kế tiếp) và Ctrl-C chỉ dừng câu đang trả lời. Khi đầu vào không phải terminal (pipe, file)
thì chạy tuần tự từng dòng.
"""

from __future__ import annotations

import queue
import sys
import threading
from collections.abc import Callable
from typing import TextIO

from .agent import HelpdeskAgent
from .harness.abort import AbortSignal
from .harness.approval import ApprovalOutcome, ApprovalRequest
from .harness.session import SessionError
from .trace import TracePrinter

PROMPT = "Bạn: "


class Chat:
    def __init__(
        self,
        agent: HelpdeskAgent,
        printer: TracePrinter,
        *,
        read: Callable[[str], str] = input,
        out: TextIO | None = None,
        interactive: bool | None = None,
    ) -> None:
        self._agent = agent
        self._printer = printer
        self._read = read
        self._out = out or sys.stdout
        self._interactive = sys.stdin.isatty() if interactive is None else interactive
        self._worker: threading.Thread | None = None
        self._signal = AbortSignal()
        self._approval: queue.SimpleQueue[str] | None = None
        self._commands: dict[str, tuple[Callable[[str], None], str]] = {
            "/help": (self._help, "xem các lệnh"),
            "/new": (self._new, "bắt đầu hội thoại mới"),
            "/sessions": (self._sessions, "liệt kê hội thoại đã lưu"),
            "/open": (self._open, "ID: mở hội thoại đã lưu"),
            "/fork": (self._fork, "tách ra hội thoại mới có cùng lịch sử"),
            "/undo": (self._undo, "bỏ lượt hỏi đáp vừa rồi"),
            "/retry": (self._retry, "bỏ câu trả lời vừa rồi và hỏi lại câu đó"),
            "/compact": (self._compact, "nén các lượt cũ thành bản tóm tắt"),
            "/cost": (self._cost, "số token và tiền hội thoại này đã dùng"),
            "/cases": (self._cases, "các yêu cầu đã chuyển cho nhân viên"),
            "/trace": (self._trace, "bật hoặc tắt phần in các bước"),
            "/exit": (lambda argument: None, "thoát (hoặc Ctrl-D)"),
        }

    def run(self) -> None:
        self._say(f"Hội thoại {self._agent.session.thread_id}. Gõ /help để xem các lệnh.\n")
        while True:
            try:
                # Đang chạy thì không in lời nhắc, vì phần trace đang chiếm màn hình.
                text = self._read("" if self._busy else PROMPT).strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                if not self._busy:
                    break
                self._signal.abort()
                continue
            if self._approval is not None:
                self._approval.put(text)
            elif text == "/exit":
                break
            elif text.startswith("/"):
                self._command(text)
            elif text and self._busy:
                self._agent.steer(text)
                self._say("(đã chuyển thêm cho Agent)")
            elif text:
                self._ask(text)
        self._finish()

    def approve(self, request: ApprovalRequest) -> ApprovalOutcome:
        """Kênh duyệt Tool ghi: hỏi ngay trên terminal. Không có ai ngồi trước terminal thì không duyệt được."""
        if not self._interactive:
            return ApprovalOutcome.UNAVAILABLE
        self._approval = queue.SimpleQueue()
        try:
            self._say(f"\nAgent xin phép chạy {request.tool}({request.arguments}). Đồng ý? [y/N]")
            while not self._signal.aborted:
                try:
                    answer = self._approval.get(timeout=0.1)
                except queue.Empty:
                    continue
                return ApprovalOutcome.ALLOWED if answer.lower() in ("y", "yes") else ApprovalOutcome.REJECTED
            return ApprovalOutcome.CANCELLED
        finally:
            self._approval = None

    # --- chạy Agent ------------------------------------------------------------------------------------------

    @property
    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _ask(self, text: str) -> None:
        self._signal = AbortSignal()
        self._worker = threading.Thread(target=self._answer, args=(text,), daemon=True)
        self._worker.start()
        if not self._interactive:
            self._worker.join()

    def _answer(self, text: str) -> None:
        pending = [text]
        while pending and not self._signal.aborted:
            try:
                self._agent.ask(pending.pop(0), signal=self._signal)
            except SessionError as error:
                self._say(f"! {error}")
                return
            pending += self._agent.take_unread()  # tin đến đúng lúc Agent dừng thì thành câu hỏi kế tiếp
        if self._interactive:
            self._out.write(PROMPT)
            self._out.flush()

    def _finish(self) -> None:
        if self._busy:
            self._say("(đợi Agent trả lời xong, Ctrl-C để dừng)")
            try:
                while self._busy:
                    self._worker.join(0.1)
            except KeyboardInterrupt:
                self._signal.abort()
                self._worker.join(5)
        if self._agent.session.events:
            self._say(f"\nMở lại hội thoại này: helpdesk chat --resume {self._agent.session.thread_id}")

    # --- lệnh ------------------------------------------------------------------------------------------------

    def _command(self, text: str) -> None:
        name, _, argument = text.partition(" ")
        if name not in self._commands:
            self._say(f"Không có lệnh {name}. Gõ /help để xem các lệnh.")
        elif self._busy and name != "/help":
            self._say("Agent đang trả lời; đợi xong hoặc bấm Ctrl-C rồi dùng lệnh.")
        else:
            try:
                self._commands[name][0](argument.strip())
            except SessionError as error:
                self._say(f"! {error}")

    def _help(self, argument: str) -> None:
        for name, (_, description) in self._commands.items():
            self._say(f"  {name:<10} {description}")
        self._say("  Nhắn thêm khi Agent đang trả lời thì Agent đọc luôn. Ctrl-C dừng câu đang trả lời.")

    def _new(self, argument: str) -> None:
        self._agent.new()
        self._say(f"Hội thoại mới {self._agent.session.thread_id}")

    def _sessions(self, argument: str) -> None:
        self._say(format_sessions(self._agent.store.list()))

    def _open(self, argument: str) -> None:
        self._agent.open(argument)
        self._say(f"Đã mở {argument}, {self._agent.session.turn} lượt")

    def _fork(self, argument: str) -> None:
        self._agent.fork()
        self._say(f"Đang ở bản tách {self._agent.session.thread_id}")

    def _undo(self, argument: str) -> None:
        question = self._agent.undo()
        self._say(f"Đã bỏ lượt: {question}" if question else "Chưa có lượt nào để bỏ")

    def _retry(self, argument: str) -> None:
        question = self._agent.undo()
        if question:
            self._say(f"Hỏi lại: {question}")
            self._ask(question)
        else:
            self._say("Chưa có câu nào để hỏi lại")

    def _compact(self, argument: str) -> None:
        if not self._agent.compact():
            self._say("Chưa có lượt cũ nào để nén")
        elif not self._printer.verbose:
            self._say("Đã nén các lượt cũ")

    def _cost(self, argument: str) -> None:
        usage = self._agent.session.usage
        self._say(
            f"{usage.requests} lời gọi model · {usage.input_tokens} token vào ({usage.cached_tokens} trúng cache)"
            f" · {usage.output_tokens} token ra · ${usage.cost_usd:.4f}"
        )

    def _cases(self, argument: str) -> None:
        self._say(format_cases(self._agent.handoffs.cases(thread_id=self._agent.session.thread_id)))

    def _trace(self, argument: str) -> None:
        self._printer.verbose = not self._printer.verbose
        self._say(f"In các bước: {'bật' if self._printer.verbose else 'tắt'}")

    def _say(self, text: str) -> None:
        print(text, file=self._out, flush=True)


def format_sessions(sessions) -> str:
    rows = [
        f"{s.thread_id}  {s.updated_at[:16].replace('T', ' ')}  {s.turns:>3} lượt  ${s.usage.cost_usd:.4f}  {s.title}"
        for s in sessions
    ]
    return "\n".join(rows) or "Chưa có hội thoại nào"


def format_cases(cases) -> str:
    rows = []
    for case in cases:
        subject = " ".join(filter(None, [case.intent, case.order_id]))
        rows.append(f"{case.id}  {case.status:<9} {case.created_at[:16].replace('T', ' ')}  {subject}")
        rows.append(f"           {case.reason} ({case.code}): {' '.join(case.question.split())}")
        if case.resolution:
            rows.append(f"           → {case.resolution}")
    return "\n".join(rows) or "Không có yêu cầu nào"
