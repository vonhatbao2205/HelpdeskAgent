"""Kiểm câu trả lời bằng code trước khi gửi khách: "đã xong" là do harness xác nhận, không phải do model nói."""

from __future__ import annotations

import re

from ..harness.plugin import Plugin, Retry, RunState, Stop, StopReason
from ..harness.session import Session
from .tools import GET_ORDER

NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+")
HUMAN_INTENTS = frozenset({"return_refund", "complaint"})


def long_numbers(text: str) -> set[str]:
    """Các số từ 4 chữ số trở lên (giá, mã đơn, mã vận đơn): '1.290.000đ' → '1290000'."""
    found = (re.sub(r"\D", "", match) for match in NUMBER.findall(text))
    return {number for number in found if len(number) >= 4}


def order_lookups(session: Session, key: str) -> list[bool]:
    """Các lần tra đơn theo mã đơn hoặc số điện thoại `key` trong cả hội thoại; True là tra thấy."""
    return [
        event.data["payload"]["ok"]
        for event in session.events
        if event.type == "tool.result" and event.data["name"] == GET_ORDER and key in event.data["signature"]
    ]


class AnswerCheck(Plugin):
    """Chặn dạng ảo giác nguy hiểm nhất trong slide Buổi 1: kể lại kết quả Tool mà nó chưa từng gọi.

    - Khách hỏi một đơn cụ thể thì phải có lần tra đơn đó trong log.
    - Mọi số dài trong câu trả lời phải có trong dữ liệu đã thấy (kết quả Tool, lời khách).

    Sai lần đầu thì bắt làm lại, vẫn sai thì không gửi câu đó mà chuyển cho người.
    """

    def on_run_start(self, run: RunState) -> None:
        self._rejected = False

    def on_final(self, run: RunState, text: str) -> Stop | Retry | None:
        problem = self._problem(run, text)
        if problem is None:
            return None
        if self._rejected:
            return Stop(StopReason.NEEDS_HUMAN, "unverified_answer", problem)
        self._rejected = True
        return Retry(f"Câu trả lời chưa gửi được: {problem}. Tra lại bằng Tool hoặc bỏ phần đó đi.")

    def _problem(self, run: RunState, text: str) -> str | None:
        key = run.context.get("order_id") or run.context.get("phone")
        if run.context.get("intent") == "track_order" and key and not order_lookups(run.session, key):
            return f"chưa tra {key} bằng {GET_ORDER}"
        # Không lấy từ session.messages: ở đó có cả câu nhắc của harness, vốn nhắc lại chính con số bịa.
        evidence = " ".join(
            f"{event.data['content']} {event.data.get('context', '')}"
            for event in run.session.events
            if event.type in ("user.message", "tool.result")
        )
        known = long_numbers(evidence)
        invented = {n for n in long_numbers(text) if not any(n in seen for seen in known)}
        return f"số liệu không có trong dữ liệu đã tra: {', '.join(sorted(invented))}" if invented else None


class HumanRequired(Plugin):
    """Đổi trả và khiếu nại luôn cần nhân viên. Model chỉ phân loại, code quyết định đường đi."""

    def on_final(self, run: RunState, text: str) -> Stop | None:
        key = run.context.get("order_id") or run.context.get("phone")
        if run.context.get("intent") not in HUMAN_INTENTS or not key:
            return None
        # Chưa tra thấy đơn thì để model hỏi lại khách, nhân viên chưa có gì để xử lý.
        if not any(order_lookups(run.session, key)):
            return None
        return Stop(StopReason.NEEDS_HUMAN, "human_decision", f"{run.context['intent']} cần nhân viên", text)
