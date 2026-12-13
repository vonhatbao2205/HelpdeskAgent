"""Phân loại lỗi trước khi quyết định retry.

Port từ `agent/error_classifier.py` và `agent/retry_utils.py` của Hermes, cùng bảng mẫu nhận diện tràn context
và hết hạn mức của Pi (`utils/overflow.ts`, `utils/retry.ts`). Chỉ giữ mẫu của các gateway mà adapter này có thể
gặp: OpenAI, LiteLLM, vLLM, OpenRouter, Ollama, DashScope/Qwen.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import openai

RETRYABLE = frozenset({"rate_limit", "overloaded", "server_error", "timeout", "incomplete_stream"})

HELP = {
    "auth": "API key sai, đã hết hạn hoặc không có quyền dùng model này; kiểm tra API_KEY trong .env",
    "quota_exhausted": "đã hết hạn mức hoặc số dư của API key (key FIT-AI khôi phục lúc 07:00 sáng giờ Việt Nam)",
    "rate_limit": "gửi quá nhiều yêu cầu cùng lúc",
    "overloaded": "máy chủ LLM đang quá tải",
    "server_error": "máy chủ LLM đang lỗi",
    "timeout": "không kết nối được tới máy chủ LLM hoặc quá thời gian chờ",
    "incomplete_stream": "kết nối tới máy chủ LLM bị đứt giữa chừng",
    "certificate": "chứng chỉ TLS của máy chủ LLM không hợp lệ",
    "context_overflow": "hội thoại dài hơn context window của model",
    "model_not_found": "model không tồn tại hoặc key không được phép dùng",
    "content_filter": "nhà cung cấp LLM từ chối nội dung này",
    "repetition": "model rơi vào vòng lặp sinh chữ",
}

_OVERFLOW = re.compile(
    r"prompt (?:is )?too long|exceeds the context window|context window exceeded|context[_ ]length[_ ]exceeded"
    r"|exceeds (?:the )?(?:model'?s )?maximum context length|maximum context length is [\d,]+"
    r"|longer than the model'?s context length|exceeds the available context size"
    r"|range of input length should be|reduce the length of the messages",
    re.IGNORECASE,
)
_QUOTA = re.compile(
    r"budget has been exceeded|exceeded ?budget|out of budget|insufficient_quota|quota exceeded|usage limit reached"
    r"|billing|insufficient (?:credits|balance)|check your account balance",
    re.IGNORECASE,
)
_THROTTLED = re.compile(r"rate.?limit|too many requests|rate increased too quickly|slow_down", re.IGNORECASE)
_OVERLOADED = re.compile(r"overloaded|server_busy|currently busy|at capacity|high demand", re.IGNORECASE)
_NO_MODEL = re.compile(
    r"model.{0,60}(?:not found|does not exist|not exist)|invalid model|key not allowed to access model"
    r"|model_not_found",
    re.IGNORECASE,
)
_FILTERED = re.compile(r"content[_ ]?(?:filter|policy)|data_inspection_failed", re.IGNORECASE)


def classify_error(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, openai.APIConnectionError):  # gồm cả APITimeoutError
        cause = f"{error} {error.__cause__}"
        return "certificate" if "CERTIFICATE_VERIFY_FAILED" in cause else "timeout"
    if not isinstance(error, openai.APIError):
        return "unknown"
    # `body` giữ thông điệp gốc của server, `str(error)` có thêm mã HTTP.
    text = f"{error} {getattr(error, 'body', None) or ''}"
    status = getattr(error, "status_code", None)
    # Thứ tự quan trọng: hết hạn mức và gửi quá nhanh cùng là 429, còn "too many tokens" có thể là cả hai.
    # 402, 405 (Deploy) là tài khoản hết tiền.
    if status in (402, 405) or _QUOTA.search(text):
        return "quota_exhausted"
    if status == 429 or _THROTTLED.search(text):
        return "rate_limit"
    if status == 413 or _OVERFLOW.search(text):
        return "context_overflow"
    if _NO_MODEL.search(text):
        return "model_not_found"
    if status in (401, 403):
        return "auth"
    if _FILTERED.search(text):
        return "content_filter"
    if status in (503, 529) or _OVERLOADED.search(text):
        return "overloaded"
    if status is None or status in (408, 409) or status >= 500:
        return "server_error"  # status None là lỗi server gửi giữa stream
    return "bad_request"


def explain(kind: str, error: Exception) -> str:
    return HELP.get(kind) or re.sub(r"\s+", " ", str(error))[:300]


def jittered_backoff(attempt: int, *, base: float = 1.0, cap: float = 20.0) -> float:
    """base·2^(attempt-1), chặn trên ở `cap`, cộng tối đa 50% ngẫu nhiên để các client không gọi lại cùng lúc."""
    delay = min(base * 2 ** (attempt - 1), cap)
    return delay + random.uniform(0, 0.5 * delay)


_WAIT_TEXT = re.compile(
    r"(?:try again|retry|resets?)\s+(?:in|after)\s+(?:(\d+)\s*h[a-z]*\s*)?(?:(\d+)\s*m(?!s)[a-z]*\s*)?"
    r"(?:(\d+(?:\.\d+)?)\s*s[a-z]*)?(?:(\d+)\s*ms)?",
    re.IGNORECASE,
)


def retry_after(error: Exception) -> float | None:
    """Số giây server yêu cầu chờ: header `retry-after-ms`, `retry-after` (số hoặc ngày HTTP), hoặc câu chữ."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return max(0.0, float(headers[name]) * scale)
        except (KeyError, ValueError):
            pass
    if "retry-after" in headers:
        try:
            when = parsedate_to_datetime(headers["retry-after"])
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            pass
    match = _WAIT_TEXT.search(str(error))
    if match and any(match.groups()):
        hours, minutes, seconds, millis = (float(group or 0) for group in match.groups())
        return hours * 3600 + minutes * 60 + seconds + millis / 1000
    return None
