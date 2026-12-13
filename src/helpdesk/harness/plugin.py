"""Điểm móc của vòng lặp. Ngân sách, phát hiện lặp, nén context, kiểm câu trả lời đều là plugin.

Port từ DSH ("everything is a plugin", các waterfall `agent/pre-step`, `tools/pre-execute`, `tools/post-execute`),
hook của Claude Code (UserPromptSubmit, PreToolUse, PostToolUse, Stop) và `prepareRequest` của Pi.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..models import ModelClient, ModelError
from .abort import AbortSignal
from .session import Session
from .tools import Tool, ToolResult
from .types import Usage


class StopReason(str, Enum):
    """Năm kiểu dừng trong slide Buổi 1, và INTERRUPTED khi chính người dùng bấm dừng."""

    COMPLETED = "completed"  # 1. đạt mục tiêu
    BUDGET = "budget_exhausted"  # 2. hết ngân sách
    LOOP = "loop_detected"  # 3. phát hiện lặp
    STUCK = "stuck"  # 4. bế tắc: model hoặc Tool hỏng, thử nhiều cách đều lỗi
    NEEDS_HUMAN = "needs_human"  # 5. cần con người
    INTERRUPTED = "interrupted"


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
class Amend:
    """Sửa kết quả Tool trước khi model đọc. Bản đầy đủ vẫn nằm trong log."""

    note: str | None = None  # nhắc nhở gắn thêm vào cuối
    content: str | None = None  # thay hẳn phần hiển thị


@dataclass(frozen=True)
class CallRecord:
    step: int
    name: str
    signature: str  # tham số đã chuẩn hoá: cùng ý nghĩa thì cùng chuỗi
    result: ToolResult
    writes: bool = False


@dataclass
class RunState:
    """Trạng thái của một lượt chạy; plugin đọc từ đây, không tự đếm lại từ đầu."""

    session: Session
    model: ModelClient
    system: str
    tool_schemas: list[dict[str, Any]]
    signal: AbortSignal = field(default_factory=AbortSignal)
    context: dict[str, Any] = field(default_factory=dict)  # gửi cho model kèm lời khách
    started: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    step: int = 0
    allow_tools: bool = True
    questions: list[str] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._usage_before = self.session.usage

    @property
    def usage(self) -> Usage:
        """Mọi thứ lượt này đã tiêu: phân loại, vòng lặp, nén context."""
        return self.session.usage - self._usage_before

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started


class Plugin:
    """Kế thừa và ghi đè hàm cần dùng. Trạng thái riêng của plugin phải được đặt lại trong `on_run_start`."""

    def on_run_start(self, run: RunState) -> None:
        """Đầu mỗi lượt."""

    def on_message(self, run: RunState, text: str) -> None:
        """Có tin nhắn của khách (mở đầu lượt hoặc nhắn thêm giữa chừng), trước khi nó vào lịch sử."""

    def check_stop(self, run: RunState) -> Stop | None:
        """Trước mỗi lần gọi model, tức là sau mỗi vòng: có phải dừng không?"""

    def before_model(self, run: RunState) -> None:
        """Ngay trước khi gửi request: chỗ để rút gọn lịch sử."""

    def on_model_error(self, run: RunState, error: ModelError) -> bool:
        """Model báo lỗi. Trả True nếu plugin đã khắc phục và đáng gọi lại."""
        return False

    def before_tool(self, run: RunState, tool: Tool, signature: str) -> ToolResult | None:
        """Trả ToolResult để chặn lời gọi và đưa kết quả đó cho model thay vì chạy Tool."""

    def after_tool(self, run: RunState, record: CallRecord) -> Amend | None:
        """Chạy cho MỌI lời gọi, kể cả bị chặn hay sai tham số."""

    def on_final(self, run: RunState, text: str) -> Stop | Retry | None:
        """Model đã trả lời: chấp nhận (None), bắt làm lại (Retry) hoặc dừng theo kiểu khác (Stop)."""
