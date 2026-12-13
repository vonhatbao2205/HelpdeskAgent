import io
import json

import pytest

from helpdesk.agent import HelpdeskAgent
from helpdesk.cli import SAMPLES, run_samples
from helpdesk.harness.guards import Budget
from helpdesk.harness.plugin import StopReason
from helpdesk.models import ModelError, ScriptedModel
from helpdesk.models.scripted import call, say
from helpdesk.shop.checks import long_numbers
from helpdesk.trace import TracePrinter


def triage(intent, order_id=None, phone=None):
    return say(json.dumps({"intent": intent, "order_id": order_id, "phone": phone}))


def order(order_id):
    return call(("shop_get_order", {"order_id": order_id}))


@pytest.fixture
def build(tmp_path):
    def make(*turns, **options):
        model = ScriptedModel(turns)
        return HelpdeskAgent(model, var_dir=tmp_path, **options), model

    return make


def cases(tmp_path):
    path = tmp_path / "handoffs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_track_order_end_to_end(build, tmp_path):
    answer = "Đơn NG1001 đang giao, dự kiến tới 15/12/2026, tổng 2.180.000đ ạ."
    agent, model = build(triage("track_order", "NG1001"), order("NG1001"), say(answer))
    result = agent.ask("đơn NG1001 tới đâu rồi")
    assert result.stop.reason is StopReason.COMPLETED and result.answer == answer
    assert model.calls[1]["messages"][-1].context["order_id"] == "NG1001"
    assert result.usage.requests == 3, "token của bước phân loại cũng tính vào ngân sách"
    assert cases(tmp_path) == []


def test_claiming_an_order_status_without_looking_is_rejected(build):
    agent, model = build(
        triage("track_order", "NG1001"), say("Đơn đang giao ạ"), order("NG1001"), say("Đơn đang giao ạ")
    )
    result = agent.ask("đơn NG1001 tới đâu rồi")
    assert result.stop.reason is StopReason.COMPLETED and len(result.calls) == 1
    assert "chưa tra NG1001" in model.calls[2]["messages"][-1].content


def test_invented_price_never_reaches_the_customer(build, tmp_path):
    lie = say("RTX 5070 giá 15.500.000đ ạ")
    agent, _ = build(
        triage("check_inventory"), call(("shop_check_inventory", {"query": "RTX 5070 12GB"})), lie, lie
    )
    result = agent.ask("RTX 5070 giá sao shop")
    assert (result.stop.reason, result.stop.code) == (StopReason.NEEDS_HUMAN, "unverified_answer")
    assert "15.500.000" not in result.answer and "18.990.000đ" in result.answer
    assert cases(tmp_path)[0]["code"] == "unverified_answer"


def test_refund_is_handed_to_staff_with_a_case_number(build, tmp_path):
    agent, _ = build(
        triage("return_refund", "NG1004"), order("NG1004"), say("Mình ghi nhận bàn phím bị liệt phím ạ.")
    )
    result = agent.ask("bàn phím đơn NG1004 liệt phím, hoàn tiền giúp mình")
    (case,) = cases(tmp_path)
    assert result.stop.reason is StopReason.NEEDS_HUMAN and result.answer.endswith(f"{case['id']}.")
    assert (case["intent"], case["order_id"]) == ("return_refund", "NG1004")


def test_refund_without_an_order_asks_first(build, tmp_path):
    agent, _ = build(triage("return_refund"), say("Bạn cho mình xin mã đơn nhé?"))
    assert agent.ask("mình muốn trả hàng").stop.reason is StopReason.COMPLETED
    assert cases(tmp_path) == []


def test_refund_for_an_unknown_order_is_not_handed_off(build, tmp_path):
    agent, _ = build(
        triage("return_refund", "NG9999"), order("NG9999"), say("Bạn kiểm tra lại mã giúp mình?")
    )
    assert agent.ask("hoàn tiền đơn NG9999").stop.reason is StopReason.COMPLETED
    assert cases(tmp_path) == []


def test_follow_up_turn_sees_history_and_reuses_the_case(build, tmp_path):
    agent, model = build(
        triage("return_refund", "NG1004"),
        order("NG1004"),
        say("Mình đã ghi nhận ạ."),
        triage("return_refund", "NG1004"),
        say("Nhân viên sẽ xem xét ạ."),
    )
    agent.ask("đơn NG1004 lỗi, hoàn tiền")
    agent.ask("vụ hoàn tiền đơn đó sao rồi")
    (case,) = cases(tmp_path)
    assert model.calls[-1]["messages"][-1].context["handoff_cases"][0]["id"] == case["id"]


def test_resume_continues_the_conversation(build):
    first, _ = build(triage("track_order", "NG1001"), order("NG1001"), say("Đang giao ạ"))
    first.ask("đơn NG1001 đâu")
    second, model = build(
        triage("track_order", "NG1001"), say("Dự kiến 15/12/2026 ạ"), resume=first.session.thread_id
    )
    assert second.ask("khi nào đơn đó tới").stop.reason is StopReason.COMPLETED
    assert "đơn NG1001 đâu" in model.calls[0]["messages"][0].content


def test_budget_stop_returns_partial_facts(build, tmp_path):
    agent, _ = build(triage("track_order", "NG1001"), order("NG1001"), budget=Budget(max_steps=1))
    result = agent.ask("đơn NG1001 đâu")
    assert result.stop.reason is StopReason.BUDGET
    assert "đang giao" in result.answer and "15/12/2026" in result.answer and "HO-" in result.answer


def test_dead_model_is_reported_honestly(build):
    agent, model = build(ModelError("server_error", "502"))
    result = agent.ask("đơn NG1001 đâu")
    assert len(model.calls) == 1, "model đã hỏng ở bước phân loại thì không gọi thêm"
    assert agent.session.messages[0].context["order_id"] == "NG1001"
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "model_server_error")
    assert "chưa tra cứu được" in result.answer


def test_number_extraction():
    assert long_numbers("2 x 1.290.000đ, NG1001, ngày 15/12/2026, RTX 5070") == {
        "1290000",
        "1001",
        "2026",
        "5070",
    }


def test_samples_report_contains_trace_and_answers(tmp_path):
    turns = []
    for _ in SAMPLES:
        turns += [triage("other"), say("Chào bạn")]
    out = io.StringIO()
    assert run_samples(ScriptedModel(turns), Budget(), out, tmp_path)
    text = out.getvalue()
    assert all(question in text for question in SAMPLES)
    assert text.count("[phân loại]") == text.count("Agent: Chào bạn") == 3


def test_trace_shows_tool_calls(build):
    out = io.StringIO()
    agent, _ = build(
        triage("track_order", "NG1001"), order("NG1001"), say("Đang giao"), observers=[TracePrinter(out)]
    )
    agent.ask("đơn NG1001 đâu")
    assert "model gọi shop_get_order" in out.getvalue() and "[dừng]" in out.getvalue()
