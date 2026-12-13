"""Điểm móc của vòng lặp. Ngân sách, phát hiện lặp, kiểm câu trả lời đều là plugin, không nằm trong lõi.

Port từ DSH ("everything is a plugin", waterfall `agent/pre-step`, `tools/pre-execute`, `tools/post-execute`)
và lifecycle hooks của Claude Code (PreToolUse, PostToolUse, Stop).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .session import Session
from .tools import ToolResult
from .types import Usage


class StopReason(str, Enum):
    """Năm kiểu dừng (slide Buổi 1). Chỉ COMPLETED là trả kết quả thẳng cho khách, còn lại đều báo người."""

    COMPLETED = "completed"  # 1. đạt mục tiêu
    BUDGET = "budget_exhausted"  # 2. hết ngân sách
    LOOP = "loop_detected"  # 3. phát hiện lặp
    STUCK = "stuck"  # 4. bế tắc: model hoặc Tool hỏng, thử nhiều cách đều lỗi
    NEEDS_HUMAN = "needs_human"  # 5. cần con người


@dataclass(frozen=True)
class Stop:
    """`answer` là câu trả lời dùng được của model; None nghĩa là dừng khi chưa có câu trả lời."""

    reason: StopReason
    code: str
    detail: str = ""
    answer: str | None = None


@dataclass(frozen=True)
class Retry:
    """Câu trả lời chưa đạt: gửi `feedback` cho model rồi chạy tiếp (vẫn tốn ngân sách bước)."""

    feedback: str


@dataclass(frozen=True)
class CallRecord:
    step: int
    name: str
    signature: str  # tham số đã chuẩn hoá: cùng ý nghĩa thì cùng chuỗi
    result: ToolResult


@dataclass
class RunState:
    """Trạng thái của một lượt chạy; plugin đọc từ đây, không tự đếm lại từ đầu."""

    session: Session
    question: str
    context: dict[str, Any] = field(default_factory=dict)  # gửi cho model kèm lời khách
    usage: Usage = field(default_factory=Usage)
    started: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    step: int = 0
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started


class Plugin:
    """Kế thừa và ghi đè hàm cần dùng. Trạng thái riêng của plugin phải được xoá trong `on_run_start`."""

    def on_run_start(self, run: RunState) -> None:
        """Đầu mỗi lượt, trước khi lời khách vào lịch sử: đặt lại trạng thái, bổ sung `run.context`."""

    def check_stop(self, run: RunState) -> Stop | None:
        """Trước mỗi lần gọi model, tức là sau mỗi vòng: có phải dừng không?"""

    def before_tool(self, run: RunState, name: str, signature: str) -> ToolResult | None:
        """Trả ToolResult để chặn lời gọi và đưa kết quả đó cho model thay vì chạy Tool."""

    def after_tool(self, run: RunState, record: CallRecord) -> str | None:
        """Chạy cho MỌI lời gọi, kể cả bị chặn hay sai tham số. Chuỗi trả về được gắn vào kết quả Tool."""

    def on_final(self, run: RunState, text: str) -> Stop | Retry | None:
        """Model đã trả lời: chấp nhận (None), bắt làm lại (Retry) hoặc dừng theo kiểu khác (Stop)."""
