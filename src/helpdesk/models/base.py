"""Ranh giới giữa harness và LLM (theo lớp pi-ai của Pi): đổi nhà cung cấp thì chỉ viết thêm một adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..harness.abort import AbortSignal
from ..harness.types import Message, ModelReply


class ModelError(Exception):
    """Lỗi gọi model đã được phân loại; `kind` quyết định cách phục hồi (xem models/errors.py)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class ModelInfo:
    """Giới hạn và giá của một model. Giá tính theo USD cho 1 triệu token; `cached_price` None là không giảm giá."""

    name: str
    context_window: int = 64_000
    max_output_tokens: int = 4_000
    input_price: float = 0.0
    output_price: float = 0.0
    cached_price: float | None = None


@dataclass(frozen=True)
class ModelEvent:
    """Chuyện xảy ra TRONG một lời gọi model.

    - "text": `data["text"]` là đoạn chữ vừa sinh thêm.
    - "retry": gọi lại sau lỗi tạm thời; chữ đã nhận của lần trước phải bỏ đi.
    - "fallback": chuyển sang model khác.
    """

    kind: str
    data: dict[str, Any]


Listener = Callable[[ModelEvent], None]


class ModelClient(Protocol):
    info: ModelInfo

    def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] = (),
        allow_tools: bool = True,
        response_schema: dict[str, Any] | None = None,
        deadline: float | None = None,
        signal: AbortSignal | None = None,
        listener: Listener | None = None,
    ) -> ModelReply:
        """Gọi model một lần, tự retry lỗi tạm thời.

        `deadline` tính theo `time.monotonic()`. Ném `ModelError` khi không phục hồi được, `Aborted` khi bị
        ngắt. `allow_tools=False` giữ nguyên danh sách Tool trong request (để trúng prefix cache) nhưng cấm gọi.
        """
        ...
