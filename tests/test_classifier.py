import json

import pytest
from pydantic import ValidationError

from helpdesk.harness.types import Message
from helpdesk.models import ModelError, ScriptedModel
from helpdesk.models.scripted import say
from helpdesk.shop.classifier import classify
from helpdesk.shop.schemas import CustomerRequest


def reply(**fields):
    return say(json.dumps({"intent": "track_order", "order_id": None, "phone": None, **fields}))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("ng 1001", "NG1001"), ("#NG-1001", "NG1001"), ("1001", "NG1001"), ("", None), ("NG12", "NG12")],
)
def test_order_id_is_normalized(raw, expected):
    assert CustomerRequest(intent="track_order", order_id=raw, phone=None).order_id == expected


@pytest.mark.parametrize("raw", ["0900000101", "+84 900 000 101", "0900.000.101"])
def test_phone_is_normalized(raw):
    assert CustomerRequest(intent="track_order", order_id=None, phone=raw).phone == "0900000101"


@pytest.mark.parametrize(
    "bad",
    [
        {"intent": "Critical", "order_id": None, "phone": None},
        {"intent": "track_order", "order_id": None},
        {"intent": "track_order", "order_id": None, "phone": None, "extra": 1},
    ],
)
def test_schema_rejects_wrong_enum_missing_and_extra_fields(bad):
    with pytest.raises(ValidationError):
        CustomerRequest.model_validate(bad)


def test_valid_reply_needs_one_attempt_and_sends_schema():
    model = ScriptedModel([reply(order_id="ng1001")])
    result = classify(model, "đơn ng1001 tới đâu rồi")
    assert (result.request.order_id, result.source, result.attempts) == ("NG1001", "model", 1)
    assert model.calls[0]["response_schema"]["schema"]["required"] == ["intent", "order_id", "phone"]


def test_code_fence_is_tolerated():
    body = '{"intent": "other", "order_id": null, "phone": null}'
    assert classify(ScriptedModel([say(f"Đây ạ:\n```json\n{body}\n```")]), "hi").attempts == 1


def test_invalid_reply_is_retried_with_the_error():
    model = ScriptedModel([say('{"intent": "shipping", "order_id": null}'), reply()])
    result = classify(model, "đơn của mình đâu")
    assert result.source == "model" and result.attempts == 2
    feedback = model.calls[1]["messages"][-1].content
    assert "intent" in feedback and "phone" in feedback


def test_hallucinated_ids_are_dropped():
    result = classify(ScriptedModel([reply(order_id="NG1002", phone="0900000199")]), "đơn của mình đâu")
    assert result.request.order_id is None and result.request.phone is None
    assert len(result.problems) == 2


def test_order_id_from_earlier_turn_is_kept():
    history = [Message("user", "đơn NG1001 tới đâu", context={}), Message("assistant", "Đang giao ạ")]
    result = classify(ScriptedModel([reply(order_id="NG1001")]), "khi nào đơn đó tới", history)
    assert result.request.order_id == "NG1001"


@pytest.mark.parametrize("turns", [[say("không phải json")] * 3, [ModelError("server_error", "502")]])
def test_falls_back_to_rules_when_model_is_unusable(turns):
    result = classify(ScriptedModel(turns), "đơn ng1001, sđt 0900000101")
    assert result.source == "rules"
    assert result.request.model_dump() == {"intent": "other", "order_id": "NG1001", "phone": "0900000101"}
