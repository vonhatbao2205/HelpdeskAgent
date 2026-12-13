"""Dòng lệnh `helpdesk`. Chạy `helpdesk --help` để xem các lệnh con."""

from __future__ import annotations

import argparse
import io
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from .agent import HelpdeskAgent
from .chat import Chat, format_cases, format_sessions
from .config import VAR_DIR, ConfigError, default_budget, model_from_env
from .demo_stop import main as demo_stop
from .harness.guards import Budget
from .harness.plugin import StopReason
from .harness.session import SessionError, SessionStore
from .models import ModelClient
from .shop.handoff import HandoffError, HandoffQueue
from .trace import TracePrinter

SAMPLES = [
    "Đơn NG1001 của mình tới đâu rồi shop? Con chuột trong đơn đó còn hàng không, mình muốn mua thêm 1 con.",
    "Shop còn RTX 5070 Ti không, giá bao nhiêu? Nếu hết thì khi nào có lại?",
    "Bàn phím trong đơn NG1004 bị liệt phím space, mình muốn hoàn tiền. SĐT đặt hàng 0900000104.",
]


class Tee(io.TextIOBase):
    """Ghi cùng lúc ra màn hình và ra bộ đệm."""

    def __init__(self, *outputs: TextIO) -> None:
        self._outputs = outputs

    def write(self, text: str) -> int:
        for output in self._outputs:
            output.write(text)
        return len(text)

    def flush(self) -> None:
        for output in self._outputs:
            output.flush()


def run_samples(model: ModelClient, budget: Budget, out: TextIO, var_dir: Path) -> bool:
    """Mỗi câu là một hội thoại mới. Trả False nếu có câu không chạy được vì model hoặc harness hỏng."""
    print("Lab Buổi 1 · Helpdesk Agent NexusGear", file=out)
    print(f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M:%S} · model {model.info.name}", file=out)
    healthy = True
    for number, question in enumerate(SAMPLES, start=1):
        print(f"\n{'=' * 20} CÂU {number}/{len(SAMPLES)} {'=' * 20}\nKhách: {question}\n", file=out)
        agent = HelpdeskAgent(model, budget=budget, observers=[TracePrinter(out)], var_dir=var_dir)
        stop = agent.ask(question).stop
        healthy &= stop.reason not in (StopReason.STUCK, StopReason.INTERRUPTED)
    return healthy


def _parser() -> argparse.ArgumentParser:
    running = argparse.ArgumentParser(add_help=False)
    running.add_argument("--max-steps", type=int, default=8, help="ngân sách bước mỗi câu hỏi (mặc định 8)")
    running.add_argument("--quiet", action="store_true", help="chỉ in câu trả lời, không in các bước")
    parser = argparse.ArgumentParser(prog="helpdesk", description="Helpdesk Agent của NexusGear")
    commands = parser.add_subparsers(dest="command", required=True, metavar="LỆNH")

    chat = commands.add_parser("chat", parents=[running], help="trò chuyện nhiều lượt")
    chat.add_argument("--resume", metavar="ID", help="mở lại hội thoại cũ")
    ask = commands.add_parser("ask", parents=[running], help="hỏi một câu")
    ask.add_argument("question")
    samples = commands.add_parser("samples", parents=[running], help="chạy 3 câu hỏi mẫu của Lab 1")
    samples.add_argument("--out", type=Path, help="ghi kết quả ra file, ví dụ runs/buoi1.txt")

    commands.add_parser("sessions", help="liệt kê hội thoại đã lưu")
    trace = commands.add_parser("trace", help="xem lại từng bước của một hội thoại")
    trace.add_argument("thread_id", metavar="ID")
    cases = commands.add_parser("cases", help="(nhân viên) xem các ca đang chờ xử lý")
    cases.add_argument("--all", action="store_true", help="gồm cả ca đã đóng")
    resolve = commands.add_parser(
        "resolve", help="(nhân viên) đóng một ca kèm kết quả để Agent báo lại khách"
    )
    resolve.add_argument("case_id", metavar="MÃ_CA")
    resolve.add_argument("resolution", metavar="KẾT_QUẢ")
    commands.add_parser("demo-stop", help="so sánh các điều kiện dừng, không cần API key")
    return parser


def main(argv: list[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    VAR_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=VAR_DIR / "helpdesk.log",
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return _run(options)
    except (ConfigError, SessionError, HandoffError, ValueError) as error:
        message = (
            f"Dữ liệu trong data/ không hợp lệ: {error}" if isinstance(error, ValidationError) else error
        )
        print(message, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def _run(options: argparse.Namespace) -> int:
    sessions, handoffs = SessionStore(VAR_DIR / "sessions"), HandoffQueue(VAR_DIR / "handoffs.jsonl")
    match options.command:
        case "sessions":
            print(format_sessions(sessions.list()))
            return 0
        case "trace":
            TracePrinter().replay(sessions.load(options.thread_id).events)
            return 0
        case "cases":
            print(format_cases(handoffs.cases(status=None if options.all else "open")))
            return 0
        case "resolve":
            print(f"Đã đóng ca {handoffs.resolve(options.case_id, options.resolution).id}")
            return 0
        case "demo-stop":
            demo_stop()
            return 0

    if options.max_steps < 1:
        raise ConfigError("--max-steps phải từ 1 trở lên")
    model, budget = model_from_env(), default_budget(options.max_steps)
    if options.command == "samples":
        report = io.StringIO()
        if not run_samples(model, budget, Tee(sys.stdout, report), VAR_DIR):
            print("Có câu chưa chạy được nên không ghi file.", file=sys.stderr)
            return 1
        if options.out:
            options.out.parent.mkdir(parents=True, exist_ok=True)
            options.out.write_text(report.getvalue(), encoding="utf-8")
        return 0
    if options.command == "ask":
        printer = TracePrinter(verbose=not options.quiet, live=True)
        agent = HelpdeskAgent(model, budget=budget, observers=[printer], var_dir=VAR_DIR)
        result = agent.ask(options.question)
        return 1 if result.stop.reason is StopReason.STUCK else 0

    printer = TracePrinter(verbose=not options.quiet)
    agent = HelpdeskAgent(
        model,
        budget=budget,
        resume=options.resume,
        observers=[printer],
        approver=lambda request: chat.approve(request),
        var_dir=VAR_DIR,
    )
    chat = Chat(agent, printer)
    chat.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
