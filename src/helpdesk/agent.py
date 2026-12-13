"""Ráp harness với nghiệp vụ thành Helpdesk Agent. Một `HelpdeskAgent` giữ một cuộc hội thoại."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .config import DATA_DIR, VAR_DIR, default_budget, default_context
from .harness.abort import AbortSignal
from .harness.approval import Approver
from .harness.guards import Budget, LoopGuard
from .harness.loop import AgentLoop, RunResult
from .harness.plugin import Plugin, RunState, Stop, StopReason
from .harness.session import Observer, SessionStore
from .harness.text import truncate_middle
from .models import ModelClient
from .shop.checks import AnswerCheck, HumanRequired, LookupLimit
from .shop.classifier import classify
from .shop.handoff import HandoffQueue
from .shop.prompts import SYSTEM
from .shop.replies import compose
from .shop.store import ShopStore
from .shop.tools import build_registry

MAX_MESSAGE_CHARS = 4_000
RESERVED = re.compile(r"\[\s*harness\s*\]|</?\s*(?:harness_context|summary)\s*>", re.IGNORECASE)
NO_HANDOFF = frozenset({StopReason.COMPLETED, StopReason.INTERRUPTED})


class Triage(Plugin):
    """Tính năng 1 gắn vào mỗi tin nhắn của khách: phân loại rồi đưa kết quả vào context gửi cho model."""

    def __init__(self, model: ModelClient, handoffs: HandoffQueue) -> None:
        self._model = model
        self._handoffs = handoffs

    def on_message(self, run: RunState, text: str) -> None:
        triage = classify(self._model, text, run.session.messages, deadline=run.deadline, signal=run.signal)
        run.session.append(
            "classification",
            **triage.request.model_dump(),
            source=triage.source,
            attempts=triage.attempts,
            problems=triage.problems,
            usage=asdict(triage.usage),
        )
        found = triage.request.model_dump(exclude_none=True)
        if len(run.questions) > 1 and found["intent"] == "other":
            del found["intent"]  # "nhanh giúp mình nhé" không đổi việc khách đang cần
        run.context.update(today=date.today().isoformat(), **found)
        if cases := self._handoffs.cases(thread_id=run.session.thread_id):
            shown = {"id", "intent", "order_id", "status", "resolution"}
            run.context["handoff_cases"] = [c.model_dump(include=shown, exclude_none=True) for c in cases]
        if triage.error:
            raise triage.error  # model đã hỏng sau khi retry; vào vòng lặp chỉ bắt khách chờ thêm


class HelpdeskAgent:
    def __init__(
        self,
        model: ModelClient,
        *,
        budget: Budget | None = None,
        resume: str | None = None,
        approver: Approver | None = None,
        observers: Iterable[Observer] = (),
        data_dir: Path = DATA_DIR,
        var_dir: Path = VAR_DIR,
    ) -> None:
        self.handoffs = HandoffQueue(var_dir / "handoffs.jsonl")
        self.store = SessionStore(var_dir / "sessions")
        self._observers = list(observers)
        if resume:
            self.session = self.store.load(resume, observers=self._observers)
        else:
            self.session = self.store.create(observers=self._observers)
        self._context = default_context()
        self._loop = AgentLoop(
            model,
            build_registry(ShopStore(data_dir)),
            SYSTEM,
            # Thứ tự có ý nghĩa:
            # - Budget đặt deadline trước khi Triage gọi model.
            # - LoopGuard, LookupLimit nêu nguyên nhân cụ thể hơn Budget nên được hỏi trước.
            # - Câu trả lời phải qua AnswerCheck rồi HumanRequired và Budget mới được chấp nhận.
            plugins=[
                LoopGuard(),
                LookupLimit(),
                AnswerCheck(),
                HumanRequired(),
                budget or default_budget(),
                self._context,
                Triage(model, self.handoffs),
            ],
            approver=approver,
            finalizer=self._finalize,
        )

    def ask(self, text: str, *, signal: AbortSignal | None = None) -> RunResult:
        return self._loop.run(self.session, _clean(text), signal=signal)

    def steer(self, text: str) -> None:
        """Khách nhắn thêm khi Agent đang trả lời; gọi được từ thread khác."""
        self._loop.steer(_clean(text))

    def take_unread(self) -> list[str]:
        return self._loop.take_unread()

    def compact(self) -> bool:
        """Nén các lượt cũ ngay, không đợi đầy. Trả False nếu chưa có gì để nén."""
        return self._context.compact(self._loop.new_run(self.session))

    def undo(self) -> str | None:
        """Bỏ lượt hỏi đáp cuối khỏi lịch sử và trả lại câu đã hỏi."""
        return self.session.undo()

    def new(self) -> None:
        self.session = self.store.create(observers=self._observers)

    def open(self, thread_id: str) -> None:
        self.session = self.store.load(thread_id, observers=self._observers)

    def fork(self) -> None:
        """Tách sang một hội thoại mới có cùng lịch sử; hội thoại cũ giữ nguyên."""
        self.session = self.store.fork(self.session, observers=self._observers)

    def _finalize(self, run: RunState, stop: Stop) -> str:
        """Mọi kiểu dừng bất thường đều ghi lại ca cho nhân viên rồi mới báo khách."""
        if stop.reason in NO_HANDOFF:
            return compose(run, stop, None)
        case = self.handoffs.submit(
            thread_id=run.session.thread_id,
            intent=run.context.get("intent", "other"),
            order_id=run.context.get("order_id"),
            phone=run.context.get("phone"),
            question="\n".join(run.questions),
            reason=stop.reason.value,
            code=stop.code,
            detail=stop.detail,
        )
        return compose(run, stop, case.id)


def _clean(text: str) -> str:
    """Bỏ các dấu hiệu dành riêng cho harness, nếu không thì khách tự gõ chúng là giả được lệnh hệ thống."""
    while RESERVED.search(text):  # lặp lại vì "[har[harness]ness]" bỏ một lần vẫn còn
        text = RESERVED.sub("", text)
    text = text.strip()
    if not text:
        raise ValueError("Tin nhắn trống")
    return truncate_middle(text, MAX_MESSAGE_CHARS)
