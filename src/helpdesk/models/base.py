"""Ranh giới giữa harness và LLM (theo lớp pi-ai của Pi): đổi nhà cung cấp thì chỉ viết thêm một adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from ..harness.types import Message, ModelReply


class ModelError(Exception):
    """Lỗi gọi model đã được phân loại; `kind` cho biết nguyên nhân để báo đúng cho người vận hành."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class ModelClient(Protocol):
    name: str

    def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] = (),
        response_schema: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> ModelReply:
        """Gọi model một lần. `deadline` tính theo `time.monotonic()`; quá hạn thì phải ném `ModelError`."""
        ...
