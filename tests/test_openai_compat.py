import time
from types import SimpleNamespace

import httpx2
import openai
import pytest

from helpdesk.harness.types import Message, ToolCall
from helpdesk.models import ModelError, OpenAICompatModel
from helpdesk.models.openai_compat import render_message


def api_error(status, message="lỗi", headers=None):
    response = httpx2.Response(status, headers=headers, request=httpx2.Request("POST", "http://x"))
    return openai.APIStatusError(message, response=response, body=None)


def ok(text="xin chào"):
    message = SimpleNamespace(content=text, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage, model="m")


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def build(*outcomes, **options):
    client, waits = FakeClient(*outcomes), []
    model = OpenAICompatModel(
        api_key="k", base_url="http://x", model="short", client=client, sleep=waits.append, **options
    )
    return model, client, waits


def test_transient_error_is_retried_with_growing_backoff():
    model, client, waits = build(api_error(502), api_error(504), ok())
    assert model.complete("s", [Message("user", "hi")]).text == "xin chào"
    assert len(client.requests) == 3 and 1 <= waits[0] <= 1.5 and 2 <= waits[1] <= 3


def test_retry_after_header_wins():
    model, _, waits = build(api_error(429, headers={"retry-after": "7"}), ok())
    model.complete("s", [])
    assert waits == [7.0]


@pytest.mark.parametrize(
    ("status", "message", "kind"),
    [
        (401, "bad key", "auth"),
        (429, "Budget has been exceeded", "quota_exhausted"),
        (400, "x", "bad_request"),
    ],
)
def test_permanent_errors_are_not_retried(status, message, kind):
    model, client, waits = build(api_error(status, message))
    with pytest.raises(ModelError) as caught:
        model.complete("s", [])
    assert caught.value.kind == kind and len(client.requests) == 1 and waits == []


def test_gives_up_after_max_attempts():
    model, client, _ = build(*[api_error(503)] * 3, max_attempts=3)
    with pytest.raises(ModelError, match="sau 3 lần gọi"):
        model.complete("s", [])


def test_context_overflow_switches_to_long_model():
    overflow = api_error(400, "maximum context length is 64000")
    model, client, _ = build(overflow, ok(), long_model="long")
    model.complete("s", [])
    assert [r["model"] for r in client.requests] == ["short", "long"]


def test_deadline_caps_timeout_and_stops_retrying():
    model, client, waits = build(api_error(503))
    with pytest.raises(ModelError):
        model.complete("s", [], deadline=time.monotonic() + 0.5)
    assert client.requests[0]["timeout"] <= 0.5 and waits == []


def test_rendering_keeps_context_out_of_customer_text():
    rendered = render_message(Message("user", "đơn đâu", context={"intent": "track_order"}))
    assert rendered["content"].endswith("</harness_context>\nđơn đâu")
    call = render_message(Message("assistant", "", tool_calls=(ToolCall("1", "t", "{}"),)))
    assert call["tool_calls"][0]["function"] == {"name": "t", "arguments": "{}"}
