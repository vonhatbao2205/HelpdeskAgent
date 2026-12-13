import pytest

from helpdesk.harness.context import ContextManager
from helpdesk.harness.loop import AgentLoop
from helpdesk.harness.session import Session, SessionStore
from helpdesk.harness.text import estimate_tokens, truncate_middle
from helpdesk.harness.types import Usage
from helpdesk.models import ModelError, ModelInfo, ScriptedModel
from helpdesk.models.scripted import call, say

LONG = "Khách hỏi chi tiết về cấu hình máy và shop tư vấn. " * 20


class Summarizer:
    """Đóng vai model: câu nào nhờ viết bản bàn giao thì trả bản tóm tắt, còn lại trả lời bình thường."""

    def __init__(self, summary=None, window=4_000, answer="trả lời " + LONG):
        self.info = ModelInfo("nhỏ", window, max_output_tokens=500)
        self.summary = summary or say("Khách hỏi đơn NG1001.")
        self.answer, self.requests, self.summaries = answer, [], []

    def complete(self, system, messages, **options):
        if "bản bàn giao" in messages[-1].content:
            self.summaries.append((list(messages), options))
            if isinstance(self.summary, Exception):
                raise self.summary
            return self.summary
        self.requests.append(list(messages))
        return say(self.answer, usage=Usage(1, 0, 0, 20))


@pytest.fixture
def chat(registry):
    def build(model, session=None, **options):
        context = ContextManager(headroom=200, **options)
        loop = AgentLoop(model, registry, "hệ thống", plugins=[context])
        session = session or Session("t")
        return loop, session, context

    return build


def compactions(session):
    return [e.data for e in session.events if e.type == "history.compacted"]


def test_long_conversation_never_exceeds_the_window(chat):
    model = Summarizer()
    loop, session, context = chat(model)
    for number in range(25):
        loop.run(session, f"câu {number} " + LONG)
        assert context.measure(loop.new_run(session)) < model.info.context_window
    assert len(compactions(session)) > 2
    assert model.requests[-1][-1].content.startswith("câu 24"), "câu đang hỏi luôn còn nguyên"
    summaries = [m for m in model.requests[-1] if "<summary>" in m.content]
    assert len(summaries) == 1, "bản tóm tắt cũ phải được gộp, không chồng lên nhau"


def test_absolute_cap_applies_however_large_the_window_is(chat):
    model = Summarizer(window=1_000_000)
    loop, session, context = chat(model, max_history_tokens=3_000, retain_tokens=800)
    for number in range(12):
        loop.run(session, f"câu {number} " + LONG)
    assert compactions(session) and context.measure(loop.new_run(session)) < 4_000


def test_summary_request_reuses_the_prefix_and_forbids_tools(chat):
    model = Summarizer()
    loop, session, context = chat(model)
    for number in range(3):
        loop.run(session, f"câu {number}")
    before = session.messages
    assert context.compact(loop.new_run(session))
    messages, options = model.summaries[-1]
    assert messages[:-1] == before[:4] and options["allow_tools"] is False and options["tools"]
    assert session.messages[1:] == before[4:], "lượt gần nhất giữ nguyên văn"


@pytest.mark.parametrize(
    "summary", [ModelError("server_error", "x"), say(""), say("dở", finish_reason="length"), say(LONG * 50)]
)
def test_unusable_summary_falls_back_to_a_digest(chat, summary):
    loop, session, context = chat(Summarizer(summary))
    for number in range(3):
        loop.run(session, f"câu {number}")
    assert context.compact(loop.new_run(session))
    assert compactions(session)[0]["source"] == "rules"
    assert "Khách: câu 0" in session.messages[0].content


def test_overflow_reported_by_the_server_is_recovered_once(chat):
    overflow = ModelError("context_overflow", "quá dài")
    model = ScriptedModel([say("a"), say("b"), overflow, say("tóm tắt"), say("được rồi")])
    loop, session, _ = chat(model)
    for question in ("1 " + LONG, "2"):
        loop.run(session, question)
    assert loop.run(session, "3").answer == "được rồi" and len(compactions(session)) == 1

    stubborn = ScriptedModel([overflow, say("tóm tắt"), overflow])
    loop, session, _ = chat(stubborn, session)
    assert loop.run(session, "4").stop.code == "model_context_overflow"


def test_old_tool_results_are_shortened_first(chat):
    look = call(("shop_check_inventory", {"query": "RTX"}))
    model = ScriptedModel([look, say("xong")] * 5)
    loop, session, context = chat(model, prune_chars=300, keep_tool_results=2)
    for _ in range(5):
        loop.run(session, "có RTX không")
    assert context.prune(loop.new_run(session))
    shown = [m.content for m in session.messages if m.role == "tool"]
    assert ["đã cắt" in text for text in shown] == [True, True, True, False, False]
    full = [e.data["payload"] for e in session.events if e.type == "tool.result"]
    assert all(payload["products"] for payload in full), "bản đầy đủ vẫn nằm trong log"
    assert not context.prune(loop.new_run(session)), "đã cắt rồi thì không cắt nữa"


def test_compaction_survives_a_reload_and_undo_still_works(chat, tmp_path):
    store = SessionStore(tmp_path)
    loop, session, context = chat(Summarizer(), store.create())
    for number in range(4):
        loop.run(session, f"câu {number}")
    context.compact(loop.new_run(session))
    context.compact(loop.new_run(session))
    assert store.load(session.thread_id).messages == session.messages
    assert session.undo() == "câu 3"
    assert len(session.messages) == 1 and session.undo() is None
    assert not context.compact(loop.new_run(session)), "chỉ còn bản tóm tắt thì không nén nữa"


def test_server_count_is_trusted_over_the_estimate(chat):
    model = ScriptedModel([say("a", usage=Usage(1, 3_000, 0, 100))])
    loop, session, context = chat(model)
    loop.run(session, "hỏi")
    assert 3_100 <= context.measure(loop.new_run(session)) < 3_120


def test_vietnamese_is_estimated_higher_than_ascii():
    assert estimate_tokens("đơn hàng đã được giao") > estimate_tokens("don hang da duoc giao")


def test_truncate_middle_keeps_both_ends():
    text = truncate_middle("A" * 100 + "Z" * 100, 60)
    assert text.startswith("A" * 40) and text.endswith("Z" * 20) and "đã cắt 140" in text
