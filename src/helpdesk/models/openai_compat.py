"""Adapter cho mọi endpoint tương thích OpenAI (FIT-AI, OpenRouter, vLLM, Ollama...).

Phân loại lỗi trước khi retry và backoff có jitter: port từ `agent/error_classifier.py` và
`agent/retry_utils.py` của Hermes. Retry của SDK bị tắt để chỉ có đúng một nơi quyết định việc gọi lại.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

import openai

from ..harness.types import Message, ModelReply, ToolCall, Usage
from .base import ModelError

RETRYABLE = frozenset({"rate_limit", "server_error", "timeout"})


def classify_error(error: Exception) -> str:
    """Gom lỗi của SDK về vài loại, mỗi loại có một cách xử lý khác nhau."""
    # APITimeoutError là lớp con của APIConnectionError; cả hai đều đáng thử lại.
    if isinstance(error, openai.APIConnectionError):
        return "timeout"
    if not isinstance(error, openai.APIStatusError):
        return "unknown"
    text = str(error).lower()
    status = error.status_code
    if status in (401, 403):
        return "auth"
    # 429 có hai nghĩa: gửi quá nhanh (chờ là được) và hết hạn mức ngày (chờ vài giây vô ích).
    if "budget" in text or "quota" in text or status == 402:
        return "quota_exhausted"
    if status == 429:
        return "rate_limit"
    if status == 413 or (status == 400 and "context" in text and ("length" in text or "window" in text)):
        return "context_overflow"
    if status in (408, 409) or status >= 500:
        return "server_error"
    return "bad_request"


ERROR_HELP = {
    "auth": "API key sai hoặc đã hết hạn, kiểm tra API_KEY trong .env",
    "quota_exhausted": "đã hết hạn mức trong ngày của API key (khôi phục lúc 07:00 giờ Việt Nam)",
    "rate_limit": "gửi quá nhiều yêu cầu cùng lúc",
    "server_error": "máy chủ LLM đang lỗi",
    "timeout": "không kết nối được tới máy chủ LLM hoặc quá thời gian chờ",
    "context_overflow": "hội thoại dài hơn context window của model",
}


def jittered_backoff(attempt: int, *, base: float = 1.0, cap: float = 20.0) -> float:
    """base·2^(attempt-1), chặn trên ở `cap`, cộng tối đa 50% ngẫu nhiên. `attempt` đếm từ 1."""
    delay = min(base * 2 ** (attempt - 1), cap)
    return delay + random.uniform(0, 0.5 * delay)


def _retry_after(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    try:
        return max(0.0, float(response.headers["retry-after"]))
    except (AttributeError, KeyError, ValueError):
        return None


def render_message(message: Message) -> dict[str, Any]:
    """Đổi Message nội bộ sang định dạng API; đây là chỗ duy nhất biết định dạng đó."""
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.role == "assistant":
        rendered: dict[str, Any] = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            rendered["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in message.tool_calls
            ]
        return rendered
    if message.context:
        # Phần động nằm ở cuối, cạnh tin nhắn mới: system prompt đứng yên nên vẫn trúng prompt cache.
        facts = json.dumps(message.context, ensure_ascii=False)
        return {"role": "user", "content": f"<harness_context>{facts}</harness_context>\n{message.content}"}
    return {"role": "user", "content": message.content}


class OpenAICompatModel:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        long_model: str | None = None,
        max_output_tokens: int = 4000,
        temperature: float = 0.0,
        request_timeout: float = 60.0,
        max_attempts: int = 4,
        extra_body: dict[str, Any] | None = None,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = model
        self._long_model = long_model
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._request_timeout = request_timeout
        self._max_attempts = max_attempts
        self._extra_body = extra_body
        self._client = client or openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self._sleep = sleep

    def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] = (),
        response_schema: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> ModelReply:
        request: dict[str, Any] = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, *map(render_message, messages)],
            "max_tokens": self._max_output_tokens,
            "temperature": self._temperature,
        }
        if tools:
            request["tools"] = list(tools)
        if response_schema:
            request["response_format"] = {"type": "json_schema", "json_schema": response_schema}
        if self._extra_body:
            request["extra_body"] = self._extra_body
        return self._parse(self._send(request, deadline))

    def _send(self, request: dict[str, Any], deadline: float | None) -> Any:
        attempt = 0
        while True:
            attempt += 1
            remaining = float("inf") if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                raise ModelError("timeout", "hết ngân sách thời gian trước khi gọi được model")
            try:
                return self._client.chat.completions.create(
                    **request, timeout=min(self._request_timeout, remaining)
                )
            except openai.APIError as error:
                kind = classify_error(error)
                if kind == "context_overflow" and self._long_model and request["model"] != self._long_model:
                    request = {**request, "model": self._long_model}
                    continue
                wait = _retry_after(error)
                wait = jittered_backoff(attempt) if wait is None else wait
                out_of_time = deadline is not None and time.monotonic() + wait >= deadline
                if kind not in RETRYABLE or attempt >= self._max_attempts or out_of_time:
                    detail = ERROR_HELP.get(kind, str(error)[:300])
                    raise ModelError(kind, f"{detail} (sau {attempt} lần gọi)") from error
                self._sleep(wait)

    @staticmethod
    def _parse(response: Any) -> ModelReply:
        if not response.choices:
            raise ModelError("bad_response", "model trả về response không có choices")
        choice = response.choices[0]
        calls = tuple(
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "{}")
            for c in choice.message.tool_calls or ()
            if c.type == "function"
        )
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return ModelReply(
            text=(choice.message.content or "").strip(),
            tool_calls=calls,
            finish_reason=choice.finish_reason or "stop",
            usage=Usage(
                requests=1,
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                cached_tokens=getattr(details, "cached_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            model=response.model or "",
        )
