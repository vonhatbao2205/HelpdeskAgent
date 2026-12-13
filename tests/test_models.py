import threading
import time

import httpx2
import openai
import pytest

from conftest import sse
from helpdesk.harness.abort import Aborted, AbortSignal
from helpdesk.harness.types import Message, ToolCall
from helpdesk.models import FallbackModel, ModelError, ModelInfo, OpenAICompatModel, ScriptedModel
from helpdesk.models.errors import classify_error, jittered_backoff, retry_after
from helpdesk.models.openai_compat import render_messages
from helpdesk.models.repetition import is_runaway
from helpdesk.models.scripted import say

HI = [Message("user", "hi")]


def api_error(status, message="lỗi", headers=None):
    response = httpx2.Response(status, headers=headers, request=httpx2.Request("POST", "http://x"))
    return openai.APIStatusError(message, response=response, body=None)


# --- streaming -------------------------------------------------------------------------------------------


def test_stream_is_assembled_and_priced(client, llm):
    heard = []
    reply = client(sse("Xin ", "chào")).complete("s", HI, listener=lambda e: heard.append(e.data["text"]))
    assert reply.text == "Xin chào" and heard == ["Xin ", "chào"] and reply.model == "Qwen-27B"
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (50, 10)
    assert reply.usage.cost_usd == pytest.approx((50 * 0.40 + 10 * 1.00) / 1e6)
    assert llm.requests[0]["stream"] is True and llm.requests[0]["max_tokens"] == 4_000


def test_cached_tokens_use_the_cached_price():
    info = ModelInfo("m", input_price=0.10, output_price=0.35, cached_price=0.003)
    model = OpenAICompatModel(info, api_key="k", base_url="http://x")
    assert model._priced(1_000_000, 0, cached_tokens=900_000).cost_usd == pytest.approx(0.01 + 0.0027)


def test_tool_call_fragments_are_joined(client):
    parts = [
        {"index": 0, "id": "a", "type": "function", "function": {"name": "t1", "arguments": '{"x"'}},
        {"index": 1, "id": "b", "type": "function", "function": {"name": "t2", "arguments": "{}"}},
        {"index": 0, "function": {"arguments": ": 1}"}},
    ]
    reply = client(sse(calls=parts, finish="tool_calls")).complete("s", HI)
    assert reply.tool_calls == (ToolCall("a", "t1", '{"x": 1}'), ToolCall("b", "t2", "{}"))


def test_missing_usage_is_estimated_so_budgets_keep_working(client):
    usage = client(sse("chào bạn", usage=None)).complete("system prompt", HI).usage
    assert usage.input_tokens > 5 and usage.output_tokens > 0 and usage.cost_usd > 0


def test_tools_can_be_forbidden_without_changing_the_prefix(client, llm):
    model = client(sse("a"), sse("b"))
    tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
    model.complete("s", HI, tools=tools)
    model.complete("s", HI, tools=tools, allow_tools=False)
    assert llm.requests[0]["tools"] == llm.requests[1]["tools"]
    assert [r["tool_choice"] for r in llm.requests] == ["auto", "none"]


# --- lỗi và retry ----------------------------------------------------------------------------------------


def test_transient_errors_are_retried_and_reported(client, llm):
    events = []
    model = client((502, "<html>502</html>"), (503, "busy"), sse("ok"))
    assert model.complete("s", HI, listener=events.append).text == "ok"
    assert [(e.kind, e.data["reason"]) for e in events[:2]] == [
        ("retry", "server_error"),
        ("retry", "overloaded"),
    ]


def test_cut_stream_is_retried(client, llm):
    assert client(sse("dở d", finish=None), sse("trọn vẹn")).complete("s", HI).text == "trọn vẹn"


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (401, "bad key", "auth"),
        (429, "Budget has been exceeded! Current cost: 2.0", "quota_exhausted"),
        (400, "strange", "bad_request"),
        (405, "Your Organization is currently paused. Please check your account balance", "quota_exhausted"),
        (400, "Input length (70000) exceeds model's maximum context length (65536).", "context_overflow"),
        (403, "key not allowed to access model Qwen-27B-Long", "model_not_found"),
    ],
)
def test_permanent_errors_fail_at_once(client, llm, status, body, kind):
    with pytest.raises(ModelError) as caught:
        client((status, {"error": {"message": body}})).complete("s", HI)
    assert caught.value.kind == kind and len(llm.requests) == 1


def test_gives_up_after_max_attempts(client):
    with pytest.raises(ModelError, match="sau 3 lần gọi"):
        client(*[(500, "x")] * 3, max_attempts=3).complete("s", HI)


def test_long_server_requested_wait_is_not_honoured(client, llm):
    with pytest.raises(ModelError) as caught:
        client((429, "Rate limit exceeded", {"Retry-After": "3600"})).complete("s", HI)
    assert caught.value.kind == "rate_limit" and len(llm.requests) == 1


def test_unsupported_parameters_are_dropped_and_remembered(client, llm):
    refusal = (400, {"error": {"message": "response_format json_schema is not supported"}})
    model = client(refusal, sse("{}"), sse("{}"))
    schema = {"name": "x", "schema": {"type": "object"}}
    model.complete("s", HI, response_schema=schema)
    model.complete("s", HI, response_schema=schema)
    assert ["response_format" in r for r in llm.requests] == [True, False, False]


def test_deadline_covers_the_whole_stream(client):
    drip = sse(*"abcdefgh")
    slow = [x for chunk in drip for x in (chunk, 0.2)]
    started = time.monotonic()
    with pytest.raises(ModelError) as caught:
        client(slow).complete("s", HI, deadline=time.monotonic() + 0.5)
    assert caught.value.kind == "timeout" and time.monotonic() - started < 1


def test_abort_interrupts_a_hanging_stream(client):
    signal = AbortSignal()
    threading.Timer(0.2, signal.abort).start()
    started = time.monotonic()
    with pytest.raises(Aborted):
        client([*sse("a")[:2], 5.0]).complete("s", HI, signal=signal)
    assert time.monotonic() - started < 1


def test_abort_interrupts_the_backoff(client, monkeypatch):
    monkeypatch.setattr("helpdesk.models.openai_compat.jittered_backoff", lambda attempt: 20.0)
    signal = AbortSignal()
    threading.Timer(0.2, signal.abort).start()
    started = time.monotonic()
    with pytest.raises(Aborted):
        client((502, "x")).complete("s", HI, signal=signal)
    assert time.monotonic() - started < 1


def test_runaway_repetition_is_cut_early(client):
    loop = ["xin lỗi bạn, mình sẽ kiểm tra lại. "] * 400
    with pytest.raises(ModelError) as caught:
        client(sse(*loop)).complete("s", HI)
    assert caught.value.kind == "repetition"


def test_repetition_detector_accepts_normal_text():
    table = "\n".join(f"| Sản phẩm số {i} | còn {i * 3} | {i}90.000đ |" for i in range(60))
    assert not is_runaway(table) and not is_runaway("ha " * 20)
    assert is_runaway("một đoạn lặp lại y hệt. " * 40)


@pytest.mark.parametrize(
    ("error", "seconds"),
    [
        (api_error(429, headers={"retry-after": "7"}), 7),
        (api_error(429, headers={"retry-after-ms": "250"}), 0.25),
        (api_error(429, "Please try again in 1m30s"), 90),
        (api_error(429, "retry after 20ms"), 0.02),
        (api_error(429, "chậm thôi"), None),
    ],
)
def test_retry_after(error, seconds):
    assert retry_after(error) == seconds


def test_retry_after_http_date():
    when = api_error(429, headers={"retry-after": "Wed, 21 Oct 2099 07:28:00 GMT"})
    assert retry_after(when) > 1e6


def test_certificate_failure_is_not_a_timeout():
    request = httpx2.Request("POST", "http://x")
    error = openai.APIConnectionError(message="[SSL: CERTIFICATE_VERIFY_FAILED]", request=request)
    assert classify_error(error) == "certificate"


def test_backoff_grows_and_is_capped():
    assert 1 <= jittered_backoff(1) <= 1.5 and 4 <= jittered_backoff(3) <= 6 and jittered_backoff(50) <= 30


# --- định dạng message -----------------------------------------------------------------------------------


def test_context_is_kept_apart_from_customer_text():
    (rendered,) = render_messages([Message("user", "đơn đâu", context={"intent": "track_order"})])
    assert rendered["content"].endswith("</harness_context>\nđơn đâu")


def test_adjacent_user_messages_are_merged():
    merged = render_messages([Message("user", "a"), Message("user", "b"), Message("assistant", "c")])
    assert [(m["role"], m["content"]) for m in merged] == [("user", "a\n\nb"), ("assistant", "c")]


# --- model dự phòng --------------------------------------------------------------------------------------


def scripted(*turns, window=64_000, name="m"):
    return ScriptedModel(turns, info=ModelInfo(name, window))


def test_fallback_takes_over_and_primary_rests():
    primary = scripted(ModelError("server_error", "502"), name="chính")
    backup = scripted(say("a"), say("b"), name="phụ")
    model, events = FallbackModel([primary, backup]), []
    assert model.complete("s", HI, listener=events.append).text == "a"
    assert events[0].kind == "fallback" and events[0].data == {"model": "phụ", "reason": "server_error"}
    assert model.complete("s", HI).text == "b" and len(primary.calls) == 1
    assert model.info.name == "phụ"


def test_primary_is_tried_again_after_the_cooldown():
    primary = scripted(ModelError("timeout", "x"), say("khoẻ lại"))
    model = FallbackModel([primary, scripted(say("phụ"))], cooldown=0)
    model.complete("s", HI)
    assert model.complete("s", HI).text == "khoẻ lại"


def test_overflow_only_moves_to_a_larger_window():
    overflow = ModelError("context_overflow", "x")
    small, large = scripted(say("sai"), window=32_000), scripted(say("đúng"), window=256_000)
    assert FallbackModel([scripted(overflow), small, large]).complete("s", HI).text == "đúng"
    with pytest.raises(ModelError):
        FallbackModel([scripted(overflow), scripted(say("sai"), window=32_000)]).complete("s", HI)


def test_request_errors_do_not_switch_models():
    backup = scripted(say("x"))
    with pytest.raises(ModelError):
        FallbackModel([scripted(ModelError("bad_request", "x")), backup]).complete("s", HI)
    assert backup.calls == []
