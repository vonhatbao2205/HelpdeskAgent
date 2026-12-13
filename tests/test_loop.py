import json
import threading

import pytest
from pydantic import BaseModel

from helpdesk.harness.abort import AbortSignal
from helpdesk.harness.approval import ApprovalOutcome
from helpdesk.harness.guards import Budget, LoopGuard
from helpdesk.harness.loop import AgentLoop
from helpdesk.harness.plugin import Plugin, Retry, StopReason
from helpdesk.harness.session import Session
from helpdesk.harness.tools import SideEffect, ToolRegistry
from helpdesk.harness.types import Usage
from helpdesk.models import ModelError, ScriptedModel
from helpdesk.models.scripted import call, say

ORDER, STOCK = "shop_get_order", "shop_check_inventory"


def order(order_id):
    return (ORDER, {"order_id": order_id})


def stock(query):
    return (STOCK, {"query": query})


@pytest.fixture
def agent(registry):
    def run(turns, *, plugins=None, repeat_last=False, session=None, tools=None, signal=None, **options):
        model = ScriptedModel(turns, repeat_last=repeat_last)
        session = session or Session("t")
        guards = [LoopGuard(), Budget()] if plugins is None else plugins
        loop = AgentLoop(model, tools or registry, "hệ thống", plugins=guards, **options)
        return loop.run(session, "hỏi", signal=signal), model, session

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


def test_unusable_answers_are_retried(agent):
    turns = [
        say(""),
        say("dở dang", finish_reason="length"),
        say("", finish_reason="tool_calls"),
        say("đầy đủ"),
    ]
    result, _, _ = agent(turns)
    assert result.answer == "đầy đủ" and result.steps == 4


@pytest.mark.parametrize("garbage", ["hỗ tr<|endoftext|>", "hỗ tr<unk> tư vấn", "hỗ tr\ufffd"])
def test_garbled_answers_are_rewritten(agent, garbage):
    result, _, _ = agent([say(garbage), say("sẵn sàng hỗ trợ")])
    assert result.answer == "sẵn sàng hỗ trợ"


def test_model_failure_is_a_stop_not_a_crash(agent):
    result, _, session = agent([call(order("NG1001")), ModelError("server_error", "502")])
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "model_server_error")
    assert session.messages[-1].role == "assistant"


def test_running_out_of_time_inside_a_model_call_is_a_budget_stop(client, registry):
    from conftest import sse

    model = client([*sse("a")[:2], 5.0])
    result = AgentLoop(model, registry, "s", plugins=[Budget(max_seconds=0.3)]).run(Session("t"), "hỏi")
    assert (result.stop.reason, result.stop.code) == (StopReason.BUDGET, "seconds") and result.elapsed < 1


def test_plugin_can_reject_a_final_answer(agent):
    class Polite(Plugin):
        def on_final(self, run, text):
            return None if "ạ" in text else Retry("thiếu lịch sự")

    result, model, _ = agent([say("Còn hàng"), say("Còn hàng ạ")], plugins=[Polite(), Budget()])
    assert result.answer == "Còn hàng ạ"
    assert model.calls[1]["messages"][-1].content == "[harness] thiếu lịch sự"


def test_broken_plugin_stops_the_run_and_closes_the_turn(agent, caplog):
    class Broken(Plugin):
        def after_tool(self, run, record):
            raise RuntimeError("hỏng")

    result, _, session = agent([call(order("NG1001"))], plugins=[Broken()])
    assert (result.stop.reason, result.stop.code) == (StopReason.STUCK, "harness_error")
    assert session.events[-1].type == "turn.completed" and "RuntimeError: hỏng" in caplog.text
    assert [m.role for m in session.messages] == ["user", "assistant", "tool", "assistant"]


def test_broken_finalizer_still_answers(agent, caplog):
    result, _, _ = agent([say("xong")], finalizer=lambda run, stop: 1 / 0)
    assert result.answer == "xong"


# --- ngắt và nhắn thêm -----------------------------------------------------------------------------------


def test_abort_between_steps_leaves_a_valid_history(agent):
    signal = AbortSignal()

    class AbortOnCall(Plugin):
        def after_tool(self, run, record):
            signal.abort()

    result, model, session = agent([call(order("NG1001"))], plugins=[AbortOnCall()], signal=signal)
    assert result.stop.reason is StopReason.INTERRUPTED and len(model.calls) == 1
    assert [m.role for m in session.messages] == ["user", "assistant", "tool", "assistant"]


def test_steering_message_reaches_the_next_step(registry):
    model = ScriptedModel([lambda _: (loop.steer("à nhầm, NG1002"), call(order("NG1001")))[1], say("xong")])
    loop = AgentLoop(model, registry, "s", plugins=[Budget()])
    loop.run(Session("t"), "đơn NG1001")
    assert [m.role for m in model.calls[1]["messages"]] == ["user", "assistant", "tool", "user"]
    assert model.calls[1]["messages"][-1].content == "à nhầm, NG1002"


def test_message_arriving_with_the_answer_is_not_lost(registry):
    model = ScriptedModel([lambda _: (loop.steer("còn RAM thì sao?"), say("đáp 1"))[1], say("đáp cả hai")])
    loop = AgentLoop(model, registry, "s", plugins=[Budget()])
    result = loop.run(Session("t"), "hỏi 1")
    assert result.answer == "đáp cả hai"
    feedback, question = model.calls[1]["messages"][-2:]
    assert "CHƯA được gửi" in feedback.content and question.content == "còn RAM thì sao?"


def test_message_left_after_an_abnormal_stop_is_handed_back(registry):
    model = ScriptedModel([lambda _: (loop.steer("alo?"), call(order("NG1001")))[1]])

    class StopNow(Budget):
        def check_stop(self, run):
            loop.steer("alo lần 2") if run.step else None
            return super().check_stop(run)

    loop = AgentLoop(model, registry, "s", plugins=[StopNow(max_steps=1)])
    assert loop.run(Session("t"), "hỏi").stop.reason is StopReason.BUDGET
    assert loop.take_unread() == ["alo lần 2"]


# --- duyệt Tool ghi --------------------------------------------------------------------------------------


class NoArgs(BaseModel):
    pass


@pytest.fixture
def refund():
    ran, tools = [], ToolRegistry()

    @tools.tool("shop_refund", side_effect=SideEffect.WRITE_IRREVERSIBLE)
    def shop_refund(args: NoArgs) -> NoArgs:
        """Hoàn tiền."""
        ran.append(1)
        return NoArgs()

    return tools, ran


@pytest.mark.parametrize(
    ("approver", "outcome"),
    [
        (None, "unavailable"),
        (lambda request: ApprovalOutcome.REJECTED, "rejected"),
        (lambda request: 1 / 0, "unavailable"),
        (lambda request: "ừ", "unavailable"),
    ],
)
def test_write_tool_never_runs_without_a_clear_yes(agent, refund, approver, outcome):
    tools, ran = refund
    result, _, session = agent([call(("shop_refund", {})), say("xong")], tools=tools, approver=approver)
    assert ran == [] and result.calls[0].result.payload["error"] == f"approval_{outcome}"
    assert [e.type for e in session.events if "approval" in e.type] == ["approval.asked", "approval.decided"]


def test_approved_write_runs_once(agent, refund):
    tools, ran = refund
    asked = []
    approver = lambda request: asked.append(request) or ApprovalOutcome.ALLOWED  # noqa: E731
    result, _, _ = agent([call(("shop_refund", {})), say("xong")], tools=tools, approver=approver)
    assert ran == [1] and result.calls[0].writes
    assert (asked[0].tool, asked[0].side_effect) == ("shop_refund", 3)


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
        ({"max_cost_usd": 0.015}, "cost"),
        ({"max_session_cost_usd": 0.015}, "session_cost"),
    ],
)
def test_other_budgets(agent, limits, code):
    def pricey(order_id):
        reply = call(order(order_id))
        return type(reply)(tool_calls=reply.tool_calls, usage=Usage(1, 100, 0, 20, cost_usd=0.01))

    result, _, _ = agent([pricey("NG1001"), pricey("NG1002")], plugins=[Budget(**limits)])
    assert (result.stop.reason, result.stop.code) == (StopReason.BUDGET, code)


def test_session_budget_counts_earlier_turns(registry):
    paid = say("ok", usage=Usage(1, 100, 0, 20, cost_usd=0.01))
    loop = AgentLoop(ScriptedModel([paid] * 2), registry, "s", plugins=[Budget(max_session_cost_usd=0.02)])
    session = Session("t")
    codes = [loop.run(session, "hỏi").stop.code for _ in range(3)]
    assert codes == ["answered", "answered", "session_cost"]


def test_grace_call_summarises_without_tools(agent):
    plugins = [Budget(max_steps=1, grace_call=True)]
    result, model, _ = agent([call(order("NG1001")), say("đơn đang giao")], plugins=plugins)
    assert (result.stop.reason, result.answer) == (StopReason.BUDGET, "đơn đang giao")
    assert [c["allow_tools"] for c in model.calls] == [True, False]


def test_grace_call_is_granted_only_once(agent):
    turns = [call(order("NG1001")), call(order("NG1002"))]
    result, model, _ = agent(turns, plugins=[Budget(max_steps=1, grace_call=True)])
    assert result.stop.answer is None and len(model.calls) == 2
    assert result.calls[1].result.payload["error"] == "tools_disabled"


def test_model_is_warned_before_steps_run_out(agent):
    turns = [call(order(f"NG100{i}")) for i in range(1, 5)]
    _, model, _ = agent(turns, plugins=[Budget(max_steps=4)])
    notes = [c["messages"][-1].content.count("Đã dùng") for c in model.calls]
    assert notes == [0, 0, 0, 1]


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
    reminder = model.calls[2]["messages"][-1].content
    assert (
        "lần thứ 2" in reminder and "giống hệt kết quả ở bước 1" in reminder and "Giao Nhanh" not in reminder
    )


def test_equivalent_arguments_are_the_same_action(agent):
    result, _, _ = agent([call(order(x)) for x in ("NG1001", "ng 1001", "1001")])
    assert result.stop.code == "repeated_action"


def test_alternating_calls_are_caught(agent):
    turns = [call(order("NG1001")), call(stock("ram"))] * 3
    result, _, _ = agent(turns)
    assert result.stop.code == "repeated_action" and result.steps == 5


@pytest.mark.parametrize("period", [3, 4])
def test_longer_cycles_are_caught(agent, period):
    """Các chu kỳ mà bộ dò riêng của Hermes lo; ở đây tín hiệu "không tiến triển" bắt được."""
    cycle = [call(order("NG1001")), call(order("NG1002")), call(stock("ram")), call(stock("ssd"))][:period]
    result, _, _ = agent(cycle * 3, plugins=[LoopGuard()])
    assert (result.stop.reason, result.stop.code) == (StopReason.LOOP, "no_progress")
    assert result.steps == period + 3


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


def test_flooding_one_step_with_calls_is_capped(agent):
    result, _, _ = agent([call(*[order(f"NG{n}") for n in range(1001, 1021)])])
    errors = [c.result.payload.get("error") for c in result.calls]
    assert errors.count("too_many_calls") == 14 and result.stop.code == "too_many_calls"


def test_successful_write_resets_the_detector(agent, registry, refund):
    tools, _ = refund
    tools.add(registry.get(ORDER))
    look, pay = call(order("NG1001")), call(("shop_refund", {}))
    result, _, _ = agent(
        [look, look, pay, look, look, say("xong")], tools=tools, approver=lambda r: ApprovalOutcome.ALLOWED
    )
    assert result.stop.reason is StopReason.COMPLETED, "dữ liệu đã đổi nên đọc lại là hợp lý"


def test_guard_state_does_not_leak_into_the_next_turn(registry):
    model = ScriptedModel([*[call(order("NG1001")) for _ in range(4)], say("ok")])
    loop, session = AgentLoop(model, registry, "s", plugins=[LoopGuard(), Budget()]), Session("t")
    assert loop.run(session, "1").stop.reason is StopReason.LOOP
    assert loop.run(session, "2").stop.reason is StopReason.COMPLETED


def test_impossible_thresholds_are_refused():
    with pytest.raises(ValueError):
        LoopGuard(stop_at=1)


def test_abort_from_another_thread(agent):
    signal = AbortSignal()

    def wait_for_abort(messages):
        threading.Timer(0.05, signal.abort).start()
        signal.sleep(5)

    result, _, _ = agent([wait_for_abort], signal=signal)
    assert result.stop.reason is StopReason.INTERRUPTED
