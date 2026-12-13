"""Kiểm câu trả lời bằng code trước khi gửi khách: "đã xong" là do harness xác nhận, không phải do model nói.

Theo output guardrail của OpenAI Agents SDK, nhưng câu chưa đạt thì cho model một lần sửa rồi mới chuyển người.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..harness.plugin import Plugin, Retry, RunState, Stop, StopReason
from ..harness.session import Event, Session
from ..harness.tools import Tool, ToolResult, failure
from .store import tokens
from .tools import CHECK_INVENTORY, GET_ORDER, STATUS_TEXT

NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+")
# Tháng phải có hai chữ số hoặc có kèm năm, để "hỗ trợ 24/7" không bị hiểu là ngày 24 tháng 7.
DATE = re.compile(r"\b(?:(\d{4})-(\d{2})-(\d{2})|(\d{1,2})/(\d{2}|\d{1,2}(?=/\d{4})))\b")
# "còn hàng không", "còn hàng hay hết" là hỏi hoặc mời, không phải khẳng định.
STOCK_CLAIM = re.compile(r"\b(?:còn|hết|có sẵn) hàng\b(?! (?:không|hay|chưa))|\bcòn \d+", re.IGNORECASE)
NO_STOCK_INTENTS = frozenset({"other", "policy_inquiry"})
HUMAN_INTENTS = frozenset({"return_refund", "complaint"})
INTERNALS = ("harness_context", "[harness]", "shop_get_order", "shop_check_inventory")


def long_numbers(text: str) -> set[str]:
    """Các số từ 4 chữ số trở lên (giá, mã đơn, mã vận đơn): '1.290.000đ' → '1290000'."""
    found = (re.sub(r"\D", "", match) for match in NUMBER.findall(text))
    return {number for number in found if len(number) >= 4}


def dates(text: str) -> set[tuple[int, int]]:
    """(ngày, tháng) của mọi ngày viết dạng 2026-12-15, 15/12/2026 hoặc 15/12."""
    return {
        (int(match[3]), int(match[2])) if match[1] else (int(match[4]), int(match[5]))
        for match in DATE.finditer(text)
    }


def order_lookups(session: Session, key: str) -> list[Event]:
    """Các lần tra đơn theo mã đơn hoặc số điện thoại `key` trong cả hội thoại."""
    return [e for e in _results(session, GET_ORDER) if key in e.data["signature"]]


def found_order(session: Session, key: str) -> bool:
    return any(event.data["payload"]["ok"] for event in order_lookups(session, key))


def _results(session: Session, tool: str) -> list[Event]:
    return [e for e in session.events if e.type == "tool.result" and e.data["name"] == tool]


class AnswerCheck(Plugin):
    """Chặn dạng ảo giác nguy hiểm nhất trong slide Buổi 1: kể lại kết quả Tool mà nó chưa từng gọi.

    Lỗi chắc chắn (sai hai lần thì không gửi câu đó, chuyển cho người):
    - khách hỏi một đơn cụ thể mà chưa hề tra đơn đó;
    - giá, mã đơn, mã vận đơn, ngày tháng không có trong kết quả Tool hay lời khách;
    - để lộ tên Tool hoặc phần chỉ dẫn nội bộ.

    Lỗi nghi ngờ (chỉ bắt làm lại một lần, vì câu chữ có thể đúng trong ngữ cảnh khác):
    - nói một trạng thái đơn mà không đơn nào đã tra đang ở trạng thái đó;
    - nói còn hay hết hàng mà trong cả hội thoại chưa tra tồn kho lần nào.
    """

    def on_run_start(self, run: RunState) -> None:
        self._rejected = False

    def on_final(self, run: RunState, text: str) -> Stop | Retry | None:
        certain = self._certain_problem(run, text)
        problem = certain or (None if self._rejected else self._suspicion(run, text))
        if problem is None:
            return None
        if self._rejected:
            return Stop(StopReason.NEEDS_HUMAN, "unverified_answer", problem)
        self._rejected = True
        return Retry(f"Câu trả lời chưa gửi được: {problem}. Tra lại bằng Tool hoặc bỏ phần đó đi.")

    def _certain_problem(self, run: RunState, text: str) -> str | None:
        key = run.context.get("order_id") or run.context.get("phone")
        if run.context.get("intent") == "track_order" and key and not order_lookups(run.session, key):
            return f"chưa tra {key} bằng {GET_ORDER}"
        if leaked := [word for word in INTERNALS if word in text]:
            return f"có nội dung nội bộ: {', '.join(leaked)}"
        # Không lấy từ session.messages: ở đó có cả câu nhắc của harness, vốn nhắc lại chính con số bịa.
        evidence = " ".join(
            f"{event.data['content']} {event.data.get('payload', '')} {event.data.get('context', '')}"
            for event in run.session.events
            if event.type in ("user.message", "tool.result")
        )
        known = long_numbers(evidence)
        numbers = {n for n in long_numbers(text) if not any(n in seen for seen in known)}
        days = {f"{day}/{month}" for day, month in dates(text) - dates(evidence)}
        if invented := sorted(numbers | days):
            return f"số liệu không có trong dữ liệu đã tra: {', '.join(invented)}"
        return None

    @staticmethod
    def _suspicion(run: RunState, text: str) -> str | None:
        about_stock = run.context.get("intent") not in NO_STOCK_INTENTS and STOCK_CLAIM.search(text)
        if about_stock and not _results(run.session, CHECK_INVENTORY):
            return f"nói về tồn kho nhưng chưa tra {CHECK_INVENTORY}"
        payloads = [event.data["payload"] for event in _results(run.session, GET_ORDER)]
        orders = [o for p in payloads if p["ok"] for o in p.get("orders") or [p["order"]]]
        if not orders:
            return None
        seen = {order["status_text"] for order in orders}
        said = f" {' '.join(tokens(text))} "  # bỏ dấu, nên "đã hủy" và "đã huỷ" là một
        claimed = {status for status in STATUS_TEXT.values() if f" {' '.join(tokens(status))} " in said}
        if claimed and not claimed & seen:
            return f"nói đơn '{', '.join(sorted(claimed))}' nhưng kết quả tra là '{', '.join(sorted(seen))}'"
        return None


class HumanRequired(Plugin):
    """Đổi trả và khiếu nại luôn cần nhân viên. Model chỉ phân loại, code quyết định đường đi."""

    def on_final(self, run: RunState, text: str) -> Stop | None:
        key = run.context.get("order_id") or run.context.get("phone")
        if run.context.get("intent") not in HUMAN_INTENTS or not key:
            return None
        # Chưa tra thấy đơn thì để model hỏi lại khách, nhân viên chưa có gì để xử lý.
        if not found_order(run.session, key):
            return None
        return Stop(StopReason.NEEDS_HUMAN, "human_decision", f"{run.context['intent']} cần nhân viên", text)


@dataclass
class LookupLimit(Plugin):
    """Chặn dò mã đơn: quá `max_misses` mã hoặc số điện thoại sai trong CẢ hội thoại thì thôi không tra nữa.

    LoopGuard chỉ nhìn trong một lượt, còn người dò mã có thể thử mỗi lượt một mã.
    """

    max_misses: int = 5

    def on_run_start(self, run: RunState) -> None:
        self._stop: Stop | None = None

    def before_tool(self, run: RunState, tool: Tool, signature: str) -> ToolResult | None:
        misses = {
            event.data["signature"]
            for event in _results(run.session, GET_ORDER)
            if event.data["payload"].get("error") in ("order_not_found", "phone_mismatch")
        }
        if tool.name != GET_ORDER or len(misses) < self.max_misses:
            return None
        self._stop = Stop(StopReason.NEEDS_HUMAN, "too_many_misses", f"{len(misses)} lần tra không thấy đơn")
        return failure("lookup_locked", "Đã tra sai quá nhiều lần, hội thoại này không được tra đơn nữa")

    def check_stop(self, run: RunState) -> Stop | None:
        return self._stop
