import json

import pytest

from helpdesk.harness.guards import Budget, LoopGuard
from helpdesk.harness.loop import AgentLoop
from helpdesk.harness.plugin import Plugin, Retry, Stop, StopReason
from helpdesk.harness.session import Session
from helpdesk.models import ModelError, ScriptedModel
from helpdesk.models.scripted import call, say

ORDER, STOCK = "shop_get_order", "shop_check_inventory"


def order(order_id):
    return (ORDER, {"order_id": order_id})


def stock(query):
    return (STOCK, {"query": query})


@pytest.fixture
def agent(registry):
    def run(turns, *, plugins=None, repeat_last=False, session=None):
        model = ScriptedModel(turns, repeat_last=repeat_last)
        session = session or Session("t")
        guards = [LoopGuard(), Budget()] if plugins is None else plugins
        session.start_turn("hỏi")
        return AgentLoop(model, registry, "hệ thống", plugins=guards).run(session, "hỏi"), model, session

    return run


# --- vòng lặp --------------------------------------------------------------------------------------------


def test_tool_result_is_fed_back_and_model_picks_the_next_step(agent):
    def read_sku_then_check_stock(messages):
        sku = json.loads(messages[-1].content)["order"]["items"][0]["sku"]
        return call(stock(sku))

    result, model, _ = agent([call(order("NG1001")), read_sku_then_check_stock, say("còn 18 cái")])
    assert result.stop.reason is StopReason.COMPLETED and result.answer == "còn 18 cái"
    assert [c.name for c in result.calls] == [ORDER, STOCK] and result.steps == 3
    assert result.usage.requests == 3 and len(model.calls[0]["tools"]) == 2


def test_every_call_gets_a_result_in_order(agent):
    batch = call(order("NG1001"), ("no_such_tool", {}), (STOCK, "{broken"), stock("ram"))
    _, model, _ = agent([batch, say("xong")])
    sent = model.calls[1]["messages"]
    assert [m.tool_call_id for m in sent[-4:]] == [c.id for c in batch.tool_calls]
    errors = [json.loads(m.content).get("error") for m in sent[-4:]]
    assert errors == [None, "unknown_tool", "invalid_arguments", None]


def test_truncated_calls_are_not_executed(agent):
    result, _, _ = agent([call(order("NG1001"), finish_reason="length"), say("xong")])
    assert result.calls[0].result.payload["error"] == "truncated_call"


def test_empty_or_cut_answers_are_retried(agent):
    result, _, _ = agent([say(""), say("dở dang", finish_reason="length"), say("đầy đủ")])
    assert result.answer == "đầy đủ" and result.steps == 3


def test_model_failure_is_a_stop_not_a_crash(agent):
    result, _, session = agent([call(order("NG1001")), ModelError("server_error", "502")])
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "model_server_error")
    assert session.messages[-1].role == "assistant"


def test_plugin_can_reject_a_final_answer(agent):
    class Polite(Plugin):
        def on_final(self, run, text):
            return None if "ạ" in text else Retry("thiếu lịch sự")

    result, model, _ = agent([say("Còn hàng"), say("Còn hàng ạ")], plugins=[Polite(), Budget()])
    assert result.answer == "Còn hàng ạ"
    assert model.calls[1]["messages"][-1].content == "[harness] thiếu lịch sự"


# --- ngân sách -------------------------------------------------------------------------------------------


def test_step_budget_stops_without_an_answer(agent):
    result, model, _ = agent([call(order("NG1001")), call(order("NG1002"))], plugins=[Budget(max_steps=2)])
    assert (result.stop.reason, result.stop.code) == (StopReason.BUDGET, "steps")
    assert result.stop.answer is None and len(model.calls) == 2 and "2/2 bước" in result.answer


def test_answer_on_the_last_allowed_step_still_counts(agent):
    result, _, _ = agent([call(order("NG1001")), say("xong")], plugins=[Budget(max_steps=2)])
    assert result.stop.reason is StopReason.COMPLETED


@pytest.mark.parametrize(
    ("limits", "code"),
    [
        ({"max_tokens": 200}, "tokens"),
        ({"max_seconds": 0}, "seconds"),
        ({"max_cost_usd": 0.0001, "input_price": 1.0}, "cost"),
    ],
)
def test_other_budgets(agent, limits, code):
    result, _, _ = agent([call(order("NG1001")), call(order("NG1002"))], plugins=[Budget(**limits)])
    assert (result.stop.reason, result.stop.code) == (StopReason.BUDGET, code)


# --- phát hiện lặp ---------------------------------------------------------------------------------------


def test_without_loop_guard_the_budget_is_the_only_brake(agent):
    result, _, _ = agent([lambda _: call(order("NG1001"))], plugins=[Budget(max_steps=8)], repeat_last=True)
    assert len(result.calls) == 8 and result.stop.reason is StopReason.BUDGET


def test_third_identical_call_stops_the_run(agent):
    result, model, _ = agent([lambda _: call(order("NG1001"))], repeat_last=True)
    assert (result.stop.reason, result.stop.code) == (StopReason.LOOP, "repeated_action")
    assert len(model.calls) == 3
    executed = [c for c in result.calls if not c.result.is_error]
    assert len(executed) == 2, "lần thứ 3 phải bị chặn trước khi chạy"
    assert "lần thứ 2" in model.calls[2]["messages"][-1].content


def test_equivalent_arguments_are_the_same_action(agent):
    result, _, _ = agent([call(order(x)) for x in ("NG1001", "ng 1001", "1001")])
    assert result.stop.code == "repeated_action"


def test_alternating_calls_are_caught(agent):
    turns = [call(order("NG1001")), call(stock("ram"))] * 3
    result, _, _ = agent(turns)
    assert result.stop.code == "repeated_action" and result.steps == 5


def test_repeated_invalid_call_is_caught(agent):
    result, _, _ = agent([lambda _: call((STOCK, "{broken"))], repeat_last=True)
    assert result.stop.code == "repeated_action" and result.steps == 3


def test_same_result_from_different_arguments(agent):
    result, _, _ = agent([call(stock(q)) for q in ("rtx 5070 ti", "card 5070ti", "vga 5070 ti")])
    assert (result.stop.reason, result.stop.code) == (StopReason.LOOP, "repeated_observation")


def test_guessing_order_ids_is_a_dead_end(agent):
    result, _, _ = agent([call(order(x)) for x in ("NG2001", "NG2002", "NG2003")])
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "repeated_failure")


def test_no_new_facts_for_three_steps(agent):
    turns = [call(order("NG1001")), call(order("NG9999")), call(order("NG12")), call(stock("tủ lạnh"))]
    result, _, _ = agent(turns)
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "no_progress")


def test_parallel_misses_in_one_step_are_not_a_loop(agent):
    batch = call(*[stock(q) for q in ("tủ lạnh", "máy giặt", "nồi cơm", "quạt")])
    result, _, _ = agent([batch, say("shop không bán các món này")])
    assert result.stop.reason is StopReason.COMPLETED


def test_guard_state_does_not_leak_into_the_next_turn(registry):
    guard, session = LoopGuard(), Session("t")
    model = ScriptedModel([*[call(order("NG1001")) for _ in range(4)], say("ok")])
    loop = AgentLoop(model, registry, "s", plugins=[guard, Budget()])
    session.start_turn("1")
    assert loop.run(session, "1").stop.reason is StopReason.LOOP
    session.start_turn("2")
    assert loop.run(session, "2").stop.reason is StopReason.COMPLETED


# --- session ---------------------------------------------------------------------------------------------


def test_resume_rebuilds_the_same_history(agent, tmp_path):
    path = tmp_path / "abc.jsonl"
    _, _, session = agent([call(order("NG1001")), say("xong")], session=Session("abc", path=path))
    with path.open("ab") as file:
        file.write(b'{"seq": 99, "ts": "gi')  # mất điện khi đang ghi
    restored = Session.resume(path)
    assert restored.messages == session.messages and restored.events == session.events
    restored.start_turn("tiếp")
    assert Session.resume(path).turn == 2


def test_interrupted_tool_call_is_closed_before_the_next_turn(registry):
    class Interrupt(Plugin):
        def before_tool(self, run, name, signature):
            raise KeyboardInterrupt

    session = Session("t")
    session.start_turn("1")
    with pytest.raises(KeyboardInterrupt):
        loop = AgentLoop(ScriptedModel([call(order("NG1001"))]), registry, "s", plugins=[Interrupt()])
        loop.run(session, "1")
    session.start_turn("2")
    assert session.messages[-1].role == "tool" and "aborted" in session.messages[-1].content


def test_broken_observer_does_not_break_the_agent(agent):
    session = Session("t", observers=[lambda event: 1 / 0])
    result, _, _ = agent([say("xong")], session=session)
    assert result.stop == Stop(StopReason.COMPLETED, "answered", answer="xong")
