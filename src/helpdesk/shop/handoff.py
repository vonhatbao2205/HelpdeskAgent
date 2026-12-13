"""Hàng đợi chuyển cho nhân viên. Ghi bởi CODE của harness, model không gọi được.

Cũng là event log chỉ ghi thêm như session: mỗi dòng là một lần tạo hoặc một lần đổi trạng thái, trạng thái hiện tại
có được bằng cách đọc từ đầu. Nhân viên xử lý qua `helpdesk cases`, và lần sau khách hỏi thì Agent thấy kết quả.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel


class HandoffError(Exception):
    pass


class Case(BaseModel):
    id: str
    thread_id: str
    intent: str
    order_id: str | None
    phone: str | None
    question: str
    reason: str
    code: str
    detail: str
    created_at: str
    status: str = "open"  # open → resolved
    resolution: str | None = None
    resolved_at: str | None = None


class HandoffQueue:
    def __init__(self, path: Path) -> None:
        self._path = path

    def cases(self, *, thread_id: str | None = None, status: str | None = None) -> list[Case]:
        """Các ca theo thứ tự tạo."""
        found: dict[str, Case] = {}
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.pop("event") == "created":
                    found[record["id"]] = Case(**record)
                else:
                    found[record["id"]] = found[record["id"]].model_copy(update=record)
        return [
            case
            for case in found.values()
            if (thread_id is None or case.thread_id == thread_id)
            and (status is None or case.status == status)
        ]

    def submit(
        self, *, thread_id: str, intent: str, order_id: str | None, phone: str | None, question: str, reason: str,
        code: str, detail: str,
    ) -> Case:  # fmt: skip
        """Tạo ca mới; cùng hội thoại, cùng loại yêu cầu, cùng đơn mà ca cũ còn mở thì dùng lại ca đó."""
        for case in self.cases(thread_id=thread_id, status="open"):
            if (case.intent, case.order_id) == (intent, order_id):
                return case
        case = Case(
            id=f"HO-{secrets.token_hex(3).upper()}",
            thread_id=thread_id,
            intent=intent,
            order_id=order_id,
            phone=phone,
            question=question,
            reason=reason,
            code=code,
            detail=detail,
            created_at=_now(),
        )
        self._append({"event": "created", **case.model_dump()})
        return case

    def resolve(self, case_id: str, resolution: str) -> Case:
        case = next((c for c in self.cases() if c.id == case_id.upper()), None)
        if case is None:
            raise HandoffError(f"Không có ca {case_id}")
        if case.status != "open":
            raise HandoffError(f"Ca {case.id} đã đóng lúc {case.resolved_at}")
        update = {"status": "resolved", "resolution": resolution, "resolved_at": _now()}
        self._append({"event": "resolved", "id": case.id, **update})
        return case.model_copy(update=update)

    def _append(self, record: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
