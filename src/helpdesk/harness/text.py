"""Ước lượng token và cắt văn bản; port từ `pi-ai/utils/estimate.ts` và `codex-rs/utils/string/truncate.rs`."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from .types import Message

MESSAGE_OVERHEAD = 4  # thẻ role và dấu phân cách mà chat template chèn vào mỗi message


def estimate_tokens(text: str) -> int:
    """Pi tính 3,5 ký tự một token, đúng với tiếng Anh. Chữ có dấu tốn token hơn nên tính riêng, dư còn hơn
    thiếu: ước lượng thiếu thì tràn context, ước lượng dư chỉ làm nén sớm hơn một chút."""
    ascii_chars = sum(1 for char in text if char.isascii())
    return math.ceil(ascii_chars / 3.5 + (len(text) - ascii_chars) / 1.5)


def estimate_message(message: Message) -> int:
    text = message.content
    if message.context:
        text += json.dumps(message.context, ensure_ascii=False)
    for call in message.tool_calls:
        text += call.name + call.arguments
    return estimate_tokens(text) + MESSAGE_OVERHEAD


def estimate_request(system: str, tools: Sequence[dict[str, Any]], messages: Sequence[Message]) -> int:
    fixed = estimate_tokens(system) + (estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0)
    return fixed + sum(map(estimate_message, messages))


def truncate_middle(text: str, max_chars: int) -> str:
    """Giữ 2/3 ở đầu, 1/3 ở cuối: đầu thường là nội dung chính, cuối thường là kết luận hoặc lỗi."""
    if len(text) <= max_chars:
        return text
    tail = max_chars // 3
    head = max_chars - tail
    return f"{text[:head]} …[đã cắt {len(text) - max_chars} ký tự]… {text[-tail:]}"
