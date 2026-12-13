import io
import json
import queue
import threading
import time

import pytest

from helpdesk import cli
from helpdesk.agent import HelpdeskAgent
from helpdesk.chat import Chat
from helpdesk.harness.approval import ApprovalOutcome, ApprovalRequest
from helpdesk.models import ScriptedModel
from helpdesk.models.scripted import call, say
from helpdesk.trace import TracePrinter

OTHER = say('{"intent": "other", "order_id": null, "phone": null}')


@pytest.fixture
def play(tmp_path):
    """Chạy chat với các dòng gõ sẵn, không tương tác; trả về toàn bộ màn hình."""

    def run(lines, *turns):
        out, pending = io.StringIO(), iter(lines)
        printer = TracePrinter(out, verbose=False)
        agent = HelpdeskAgent(ScriptedModel(turns), var_dir=tmp_path, observers=[printer])

        def read(prompt):
            try:
                return next(pending)
            except StopIteration:
                raise EOFError from None

        Chat(agent, printer, read=read, out=out, interactive=False).run()
        return out.getvalue(), agent

    return run


def test_conversation_and_resume_hint(play):
    screen, agent = play(["xin chào", "cảm ơn"], OTHER, say("Chào bạn"), OTHER, say("Không có gì"))
    assert "Agent: Chào bạn" in screen and "Agent: Không có gì" in screen
    assert f"helpdesk chat --resume {agent.session.thread_id}" in screen


def test_retry_replaces_the_last_answer(play):
    screen, agent = play(["hỏi", "/retry"], OTHER, say("dở"), OTHER, say("hay"))
    assert "Hỏi lại: hỏi" in screen
    assert [m.content for m in agent.session.messages] == ["hỏi", "hay"]


def test_undo_new_open_fork(play):
    screen, agent = play(
        ["a", "/undo", "/undo", "/fork", "/new", "/sessions", "/open khong-co"], OTHER, say("A")
    )
    assert "Đã bỏ lượt: a" in screen and "Chưa có lượt nào" in screen
    assert "Đang ở bản tách" in screen and "Hội thoại mới" in screen
    assert "Không có hội thoại khong-co" in screen and len(agent.store.list()) == 2


def test_cost_cases_compact_help_and_unknown_command(play):
    screen, _ = play(["a", "/cost", "/cases", "/compact", "/trace", "/help", "/abc"], OTHER, say("A"))
    assert "2 lời gọi model · 200 token vào" in screen and "Không có yêu cầu nào" in screen
    assert "Chưa có lượt cũ nào để nén" in screen and "In các bước: bật" in screen
    assert "/retry" in screen and "Không có lệnh /abc" in screen


class Terminal:
    """Giả lập người ngồi gõ: `type()` đưa một dòng vào, `KeyboardInterrupt` là bấm Ctrl-C."""

    def __init__(self):
        self.lines, self.out = queue.Queue(), io.StringIO()

    def read(self, prompt):
        line = self.lines.get(timeout=5)
        if isinstance(line, BaseException):
            raise line
        return line

    def type(self, line):
        self.lines.put(line)

    def wait_for(self, text):
        deadline = time.monotonic() + 5
        while text not in self.out.getvalue():
            assert time.monotonic() < deadline, f"không thấy {text!r} trong:\n{self.out.getvalue()}"
            time.sleep(0.01)


@pytest.fixture
def terminal(tmp_path):
    screens = []

    def start(*turns):
        screen = Terminal()
        printer = TracePrinter(screen.out)
        agent = HelpdeskAgent(ScriptedModel(turns), var_dir=tmp_path, observers=[printer])
        screen.chat = Chat(agent, printer, read=screen.read, out=screen.out, interactive=True)
        screen.agent = agent
        screen.thread = threading.Thread(target=screen.chat.run, daemon=True)
        screen.thread.start()
        screens.append(screen)
        return screen

    yield start
    for screen in screens:
        screen.type(EOFError())
        screen.thread.join(5)
        assert not screen.thread.is_alive()


def test_typing_while_the_agent_works_steers_it(terminal):
    gate = threading.Event()
    look = call(("shop_check_inventory", {"query": "ram"}))
    screen = terminal(OTHER, lambda _: gate.wait(5) and look, OTHER, say("Đáp cả hai ý"))
    screen.type("còn RAM không")
    screen.wait_for("[phân loại]")
    screen.type("à cả SSD nữa")
    screen.wait_for("đã chuyển thêm cho Agent")
    gate.set()
    screen.wait_for("Agent: Đáp cả hai ý")
    customer = [m.content for m in screen.agent.session.messages if m.context is not None]
    assert customer == ["còn RAM không", "à cả SSD nữa"]


def test_ctrl_c_stops_the_answer_but_not_the_chat(terminal):
    def hang(messages):
        screen.chat._signal.sleep(10)

    screen = terminal(OTHER, hang, OTHER, say("vẫn ở đây"))
    screen.type("câu 1")
    screen.wait_for("[phân loại]")
    screen.type(KeyboardInterrupt())
    screen.wait_for("Đã dừng theo yêu cầu")
    screen.wait_for("Bạn: ")
    screen.type("câu 2")
    screen.wait_for("Agent: vẫn ở đây")


@pytest.mark.parametrize(("typed", "outcome"), [("y", "allowed"), ("thôi", "rejected")])
def test_approval_is_asked_on_the_terminal(terminal, typed, outcome):
    screen, answers = terminal(), []
    request = ApprovalRequest("shop_refund", 3, {"order_id": "NG1004"})
    asker = threading.Thread(target=lambda: answers.append(screen.chat.approve(request)))
    asker.start()
    screen.wait_for("Agent xin phép chạy shop_refund")
    screen.type(typed)
    asker.join(5)
    assert answers == [ApprovalOutcome(outcome)]


def test_nobody_at_the_terminal_means_no_approval(tmp_path):
    agent = HelpdeskAgent(ScriptedModel([]), var_dir=tmp_path)
    chat = Chat(agent, TracePrinter(io.StringIO()), interactive=False)
    assert chat.approve(ApprovalRequest("x", 2, {})) is ApprovalOutcome.UNAVAILABLE


# --- lệnh helpdesk ---------------------------------------------------------------------------------------


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "VAR_DIR", tmp_path)

    def run(*argv, turns=()):
        monkeypatch.setattr(cli, "model_from_env", lambda: ScriptedModel(turns))
        code = cli.main(list(argv))
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return run


def test_ask_then_trace_then_sessions(command, tmp_path):
    code, screen = command("ask", "--quiet", "xin chào", turns=[OTHER, say("Chào bạn")])
    assert code == 0 and screen == "\nAgent: Chào bạn\n\n"
    (path,) = (tmp_path / "sessions").glob("*.jsonl")
    assert "Khách: xin chào" in command("trace", path.stem)[1]
    assert "xin chào" in command("sessions")[1]


def test_staff_can_list_and_resolve_cases(command, tmp_path):
    refund = say(json.dumps({"intent": "return_refund", "order_id": "NG1004", "phone": None}))
    look = call(("shop_get_order", {"order_id": "NG1004"}))
    command("ask", "hoàn tiền đơn NG1004", turns=[refund, look, say("Đã ghi nhận ạ")])
    _, listing = command("cases")
    case_id = listing.split()[0]
    assert "return_refund NG1004" in listing
    assert command("resolve", case_id, "Đã hoàn tiền")[0] == 0
    assert command("cases")[1].strip() == "Không có yêu cầu nào"
    assert "→ Đã hoàn tiền" in command("cases", "--all")[1]
    code, screen = command("resolve", case_id, "lần nữa")
    assert code == 2 and "đã đóng" in screen


def test_mistakes_get_a_message_not_a_stack_trace(command):
    assert command("trace", "khong-co") == (2, "Không có hội thoại khong-co\n")
    assert command("ask", "   ") == (2, "Tin nhắn trống\n")
    assert command("ask", "--max-steps", "0", "hi")[0] == 2
