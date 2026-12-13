"""Dòng lệnh:

helpdesk chat [--resume ID]      trò chuyện nhiều lượt
helpdesk ask "câu hỏi"           hỏi một câu
helpdesk samples [--out FILE]    chạy 3 câu hỏi mẫu của Lab 1
"""

from __future__ import annotations

import argparse
import io
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO

from .agent import HelpdeskAgent
from .config import VAR_DIR, ConfigError, default_budget, model_from_env
from .harness.guards import Budget
from .harness.plugin import StopReason
from .models import ModelClient
from .trace import TracePrinter

SAMPLES = [
    "Đơn NG1001 của mình tới đâu rồi shop? Con chuột trong đơn đó còn hàng không, mình muốn mua thêm 1 con.",
    "Shop còn RTX 5070 Ti không, giá bao nhiêu? Nếu hết thì khi nào có lại?",
    "Bàn phím trong đơn NG1004 bị liệt phím space, mình muốn hoàn tiền. SĐT đặt hàng 0900000104.",
]


class Tee:
    """Ghi cùng lúc ra màn hình và ra file."""

    def __init__(self, *outputs: TextIO) -> None:
        self._outputs = outputs

    def write(self, text: str) -> None:
        for output in self._outputs:
            output.write(text)

    def flush(self) -> None:
        for output in self._outputs:
            output.flush()


def run_samples(model: ModelClient, budget: Budget, out: TextIO, var_dir: Path = VAR_DIR) -> bool:
    """Mỗi câu là một hội thoại mới. Trả False nếu có câu không chạy được vì model hỏng."""
    print("Lab Buổi 1 · Helpdesk Agent NexusGear", file=out)
    print(f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M:%S} · model {model.name}", file=out)
    healthy = True
    for number, question in enumerate(SAMPLES, start=1):
        print(f"\n{'=' * 20} CÂU {number}/{len(SAMPLES)} {'=' * 20}\nKhách: {question}\n", file=out)
        agent = HelpdeskAgent(model, budget=budget, observers=[TracePrinter(out)], var_dir=var_dir)
        healthy &= not agent.ask(question).stop.code.startswith("model_")
    return healthy


def chat(agent: HelpdeskAgent) -> None:
    print(f"Hội thoại {agent.session.thread_id}. Gõ /thoat để kết thúc.\n")
    while True:
        try:
            text = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/thoat":
            break
        if text:
            try:
                agent.ask(text)
            except KeyboardInterrupt:
                print("\n(đã ngắt câu này)\n")
    print(f"\nMở lại hội thoại này: helpdesk chat --resume {agent.session.thread_id}")


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-steps", type=int, default=8, help="ngân sách bước mỗi câu hỏi (mặc định 8)")
    common.add_argument("--quiet", action="store_true", help="chỉ in câu trả lời, không in trace")
    parser = argparse.ArgumentParser(prog="helpdesk", description="Helpdesk Agent của NexusGear")
    commands = parser.add_subparsers(dest="command", required=True)
    chat_parser = commands.add_parser("chat", parents=[common], help="trò chuyện nhiều lượt")
    chat_parser.add_argument("--resume", metavar="ID", help="mở lại hội thoại cũ")
    ask_parser = commands.add_parser("ask", parents=[common], help="hỏi một câu")
    ask_parser.add_argument("question")
    samples_parser = commands.add_parser("samples", parents=[common], help="chạy 3 câu hỏi mẫu của Lab 1")
    samples_parser.add_argument("--out", type=Path, help="ghi kết quả ra file, ví dụ runs/buoi1.txt")
    options = parser.parse_args(argv)

    try:
        model = model_from_env()
        budget = default_budget(options.max_steps)
        if options.command == "samples":
            report = io.StringIO()
            if not run_samples(model, budget, Tee(sys.stdout, report)):
                print("Có câu chưa chạy được vì model lỗi nên không ghi file.", file=sys.stderr)
                return 1
            if options.out:
                options.out.parent.mkdir(parents=True, exist_ok=True)
                options.out.write_text(report.getvalue(), encoding="utf-8")
            return 0
        agent = HelpdeskAgent(
            model,
            budget=budget,
            resume=getattr(options, "resume", None),
            observers=[TracePrinter(sys.stdout, verbose=not options.quiet)],
        )
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    except FileNotFoundError:
        print(f"Không có hội thoại {options.resume} trong {VAR_DIR / 'sessions'}", file=sys.stderr)
        return 2
    if options.command == "chat":
        chat(agent)
        return 0
    return 1 if agent.ask(options.question).stop.reason is StopReason.STUCK else 0


if __name__ == "__main__":
    sys.exit(main())
