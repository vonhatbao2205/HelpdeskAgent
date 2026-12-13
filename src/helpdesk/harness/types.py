"""Kiểu dữ liệu dùng chung giữa model adapter và vòng lặp. Không phụ thuộc nhà cung cấp LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolCall:
    """Model ĐỀ XUẤT một lời gọi. `arguments` giữ nguyên chuỗi JSON thô; harness mới là bên parse và soát."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Message:
    """Một message trong lịch sử.

    `context` là dữ liệu harness đính kèm cho model (kết quả phân loại, ngày hôm nay). Nó tách khỏi `content`
    để log vẫn phân biệt được lời khách nói với phần harness thêm vào.
    """

    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    context: dict[str, Any] | None = None


@dataclass(frozen=True)
class Usage:
    requests: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.requests + other.requests,
            self.input_tokens + other.input_tokens,
            self.cached_tokens + other.cached_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class ModelReply:
    """Một lượt trả lời của model: hoặc có `tool_calls`, hoặc `text` là câu trả lời cuối."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
