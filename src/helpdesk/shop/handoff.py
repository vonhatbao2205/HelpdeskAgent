"""Hàng đợi chuyển cho nhân viên: mỗi dòng JSONL là một ca. Ghi bởi CODE của harness, model không gọi được."""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HandoffQueue:
    def __init__(self, path: Path) -> None:
        self._path = path

    def open_cases(self, thread_id: str) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        lines = self._path.read_text(encoding="utf-8").splitlines()
        return [case for case in map(json.loads, lines) if case["thread_id"] == thread_id]

    def submit(self, *, thread_id: str, intent: str, order_id: str | None, **details: Any) -> str:
        """Trả mã tiếp nhận. Cùng hội thoại, cùng loại yêu cầu, cùng đơn thì dùng lại ca cũ."""
        for case in self.open_cases(thread_id):
            if (case["intent"], case["order_id"]) == (intent, order_id):
                return case["id"]
        case = {
            "id": f"HO-{secrets.token_hex(3).upper()}",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "thread_id": thread_id,
            "intent": intent,
            "order_id": order_id,
            **details,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")
        return case["id"]
