"""Ráp harness với nghiệp vụ thành Helpdesk Agent. Một `HelpdeskAgent` giữ một cuộc hội thoại."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .config import DATA_DIR, VAR_DIR, default_budget
from .harness.guards import Budget, LoopGuard
from .harness.loop import AgentLoop, RunResult
from .harness.plugin import Plugin, RunState, Stop, StopReason
from .harness.session import Observer, Session
from .models import ModelClient
from .shop.checks import AnswerCheck, HumanRequired
from .shop.classifier import classify
from .shop.handoff import HandoffQueue
from .shop.prompts import SYSTEM
from .shop.replies import compose
from .shop.store import ShopStore
from .shop.tools import build_registry


class Triage(Plugin):
    """Tính năng 1 gắn vào đầu mỗi lượt: phân loại lời khách rồi đưa kết quả vào context của lượt đó."""

    def __init__(self, model: ModelClient, handoffs: HandoffQueue) -> None:
        self._model = model
        self._handoffs = handoffs

    def on_run_start(self, run: RunState) -> None:
        triage = classify(self._model, run.question, run.session.messages, deadline=run.deadline)
        run.usage += triage.usage
        run.session.append(
            "classification",
            **triage.request.model_dump(),
            source=triage.source,
            attempts=triage.attempts,
            problems=triage.problems,
            usage=asdict(triage.usage),
        )
        run.context.update(today=date.today().isoformat(), **triage.request.model_dump(exclude_none=True))
        if cases := self._handoffs.open_cases(run.session.thread_id):
            run.context["handoff_cases"] = [{k: c[k] for k in ("id", "intent", "order_id")} for c in cases]
        if triage.error:
            raise triage.error  # model đã hỏng sau khi retry; vào vòng lặp chỉ bắt khách chờ thêm


class HelpdeskAgent:
    def __init__(
        self,
        model: ModelClient,
        *,
        budget: Budget | None = None,
        resume: str | None = None,
        observers: Iterable[Observer] = (),
        data_dir: Path = DATA_DIR,
        var_dir: Path = VAR_DIR,
    ) -> None:
        self._handoffs = HandoffQueue(var_dir / "handoffs.jsonl")
        sessions = var_dir / "sessions"
        if resume:
            self.session = Session.resume(sessions / f"{resume}.jsonl", observers=observers)
        else:
            self.session = Session(observers=observers)
            self.session.path = sessions / f"{self.session.thread_id}.jsonl"
        self._loop = AgentLoop(
            model,
            build_registry(ShopStore(data_dir)),
            SYSTEM,
            # Thứ tự có ý nghĩa: LoopGuard nêu nguyên nhân cụ thể hơn Budget; Budget đặt deadline trước khi
            # Triage gọi model; câu trả lời phải qua AnswerCheck rồi mới được HumanRequired chấp nhận.
            plugins=[
                LoopGuard(),
                budget or default_budget(),
                Triage(model, self._handoffs),
                AnswerCheck(),
                HumanRequired(),
            ],
            finalizer=self._finalize,
        )

    def ask(self, text: str) -> RunResult:
        return self._loop.run(self.session, text)

    def _finalize(self, run: RunState, stop: Stop) -> str:
        """Bốn kiểu dừng ngoài "đạt mục tiêu" đều ghi lại ca cho nhân viên rồi mới báo khách."""
        case_id = None
        if stop.reason is not StopReason.COMPLETED:
            case_id = self._handoffs.submit(
                thread_id=run.session.thread_id,
                intent=run.context["intent"],
                order_id=run.context.get("order_id"),
                phone=run.context.get("phone"),
                question=run.question,
                reason=stop.reason.value,
                code=stop.code,
                detail=stop.detail,
            )
        return compose(run, stop, case_id)
