import json

import pytest

from helpdesk.harness.loop import AgentLoop
from helpdesk.harness.plugin import Plugin
from helpdesk.harness.session import Session, SessionError, SessionStore
from helpdesk.models import ScriptedModel
from helpdesk.models.scripted import call, say

ORDER = call(("shop_get_order", {"order_id": "NG1001"}))


@pytest.fixture
def sessions(tmp_path):
    return SessionStore(tmp_path)


@pytest.fixture
def talk(registry):
    def run(session, *turns, text="hỏi", plugins=()):
        return AgentLoop(ScriptedModel(turns), registry, "s", plugins=plugins).run(session, text)

    return run


def test_reload_rebuilds_the_same_history(sessions, talk):
    session = sessions.create()
    talk(session, ORDER, say("xong"))
    loaded = sessions.load(session.thread_id)
    assert (loaded.messages, loaded.events, loaded.usage) == (session.messages, session.events, session.usage)
    talk(loaded, say("tiếp"))
    assert sessions.load(session.thread_id).turn == 2


def test_torn_last_line_is_dropped(sessions, talk):
    session = sessions.create()
    talk(session, say("xong"))
    with session.path.open("ab") as file:
        file.write(b'{"seq": 99, "ts": "gi')  # mất điện khi đang ghi
    loaded = sessions.load(session.thread_id)
    talk(loaded, say("tiếp"))
    assert sessions.load(session.thread_id).messages == loaded.messages


@pytest.mark.parametrize(
    "damage",
    [
        lambda lines: lines[:1] + ["{hỏng"] + lines[2:],
        lambda lines: lines[:1] + lines[2:],
        lambda lines: [lines[0].replace('"version": 2', '"version": 1'), *lines[1:]],
        lambda lines: lines[:1] + [lines[1].replace("turn.started", "chuyện.lạ")] + lines[2:],
    ],
)
def test_damaged_files_are_refused_not_guessed(sessions, talk, damage):
    session = sessions.create()
    talk(session, say("xong"))
    lines = session.path.read_text(encoding="utf-8").splitlines()
    session.path.write_text("\n".join(damage(lines)) + "\n", encoding="utf-8")
    with pytest.raises(SessionError):
        sessions.load(session.thread_id)
    assert sessions.list() == [], "một file hỏng không được làm hỏng cả danh sách"


def test_two_windows_cannot_write_the_same_session(sessions, talk):
    first = sessions.create()
    talk(first, say("xong"))
    second = sessions.load(first.thread_id)
    talk(first, say("từ cửa sổ 1"))
    with pytest.raises(SessionError, match="cửa sổ khác"):
        talk(second, say("từ cửa sổ 2"))
    assert sessions.load(first.thread_id).messages == first.messages


def test_killed_turn_is_closed_on_the_next_one(sessions, registry):
    class Kill(Plugin):
        def before_tool(self, run, tool, signature):
            raise SystemExit

    session = sessions.create()
    with pytest.raises(SystemExit):
        AgentLoop(ScriptedModel([ORDER]), registry, "s", plugins=[Kill()]).run(session, "1")
    loaded = sessions.load(session.thread_id)
    loaded.start_turn("2")
    assert json.loads(loaded.messages[-1].content)["error"] == "outcome_unknown"
    assert [e.data["code"] for e in loaded.events if e.type == "turn.completed"] == ["crashed"]


def test_undo_removes_the_turn_from_history_but_not_from_the_log(sessions, talk):
    session = sessions.create()
    talk(session, say("đáp 1"), text="câu 1")
    talk(session, ORDER, say("đáp 2"), text="câu 2")
    logged = len(session.events)
    assert session.undo() == "câu 2"
    assert [m.content for m in session.messages] == ["câu 1", "đáp 1"] and len(session.events) == logged + 1
    assert sessions.load(session.thread_id).messages == session.messages
    assert session.undo() == "câu 1" and session.undo() is None


def test_fork_shares_the_past_but_not_the_future(sessions, talk):
    session = sessions.create()
    talk(session, say("đáp 1"), text="câu 1")
    talk(session, say("đáp 2"), text="câu 2")
    child = sessions.fork(session, through_turn=1)
    assert [m.content for m in child.messages] == ["câu 1", "đáp 1"]
    assert child.events[0].data["forked_from"] == session.thread_id
    talk(child, say("nhánh"), text="câu khác")
    assert sessions.load(child.thread_id).messages == child.messages
    assert [m.content for m in sessions.load(session.thread_id).messages][-1] == "đáp 2"


def test_list_shows_title_and_newest_first(sessions, talk):
    old, new = sessions.create(), sessions.create()
    talk(old, say("a"), text="câu hỏi   cũ")
    talk(new, say("b"), text="x" * 100)
    listed = sessions.list()
    assert [s.thread_id for s in listed] == [new.thread_id, old.thread_id]
    assert listed[1].title == "câu hỏi cũ" and len(listed[0].title) == 60


@pytest.mark.parametrize("thread_id", ["../secrets", "a/b", "", ".env", "C:x"])
def test_ids_cannot_escape_the_directory(sessions, thread_id):
    with pytest.raises(SessionError, match="không hợp lệ"):
        sessions.load(thread_id)


def test_broken_observer_does_not_break_the_agent(talk, caplog):
    assert talk(Session("t", observers=[lambda event: 1 / 0]), say("xong")).answer == "xong"
    assert "Observer hỏng" in caplog.text


def test_unknown_event_types_cannot_be_written():
    with pytest.raises(ValueError):
        Session("t").append("chuyện.lạ")
