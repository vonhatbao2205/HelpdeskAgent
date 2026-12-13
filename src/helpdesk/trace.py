"""In sự kiện của session ra chữ đọc được; dùng chung cho màn hình, `helpdesk trace` và runs/buoi1.txt."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from typing import TextIO

from .harness.session import Event

DIM, BOLD, YELLOW, RESET = "\x1b[2m", "\x1b[1m", "\x1b[33m", "\x1b[0m"
ABNORMAL = frozenset({"budget_exhausted", "loop_detected", "stuck", "interrupted"})


class TracePrinter:
    """Observer của Session.

    Chữ model đang sinh KHÔNG được in ra dần, chỉ hiện "đang soạn": câu trả lời phải qua kiểm chứng rồi mới được
    coi là câu trả lời, mà chữ đã hiện lên màn hình của khách thì không rút lại được.
    """

    def __init__(self, out: TextIO | None = None, *, verbose: bool = True, live: bool = False) -> None:
        self._out = out or sys.stdout
        tty = self._out.isatty()
        self._color = tty and "NO_COLOR" not in os.environ
        self._live = live and tty  # dòng trạng thái tự ghi đè, chỉ dùng khi không ai đang gõ
        self._status = ""
        self._drafted = 0
        self.verbose = verbose

    def __call__(self, event: Event) -> None:
        handler = getattr(self, "_on_" + event.type.replace(".", "_"), None)
        if handler:
            handler(event, event.data)

    def replay(self, events: Iterable[Event]) -> None:
        """In lại cả hội thoại từ log."""
        for event in events:
            if event.type == "turn.started":
                self._print(
                    f"{'─' * 20} Lượt {event.turn} · {event.ts[:19].replace('T', ' ')} UTC {'─' * 20}"
                )
            elif event.type == "user.message":
                self._print(f"Khách: {event.data['content']}\n")
            self(event)

    # --- từng loại sự kiện ---------------------------------------------------------------------------------

    def _on_turn_started(self, event: Event, data: dict) -> None:
        self._progress("đang đọc câu hỏi")

    def _on_classification(self, event: Event, data: dict) -> None:
        fields = {key: data[key] for key in ("intent", "order_id", "phone")}
        self._line("phân loại", f"{json.dumps(fields, ensure_ascii=False)}  ({data['source']})")
        for problem in data["problems"]:
            self._line("", f"! {problem}")

    def _on_step_started(self, event: Event, data: dict) -> None:
        self._drafted = 0
        self._progress("đang suy nghĩ")

    def _on_assistant_delta(self, event: Event, data: dict) -> None:
        self._drafted += len(data["text"])
        self._progress(f"đang soạn câu trả lời ({self._drafted} ký tự)")

    def _on_assistant_message(self, event: Event, data: dict) -> None:
        if data["finish_reason"] != "harness" and not data["tool_calls"]:
            self._line(f"bước {event.step}", "model trả lời, harness đang kiểm")

    def _on_model_retry(self, event: Event, data: dict) -> None:
        self._line("model", f"lỗi {data['reason']}, gọi lại sau {data['wait_s']}s (lần {data['attempt']})")
        self._progress("đang chờ máy chủ LLM")

    def _on_model_fallback(self, event: Event, data: dict) -> None:
        self._line("model", f"chuyển sang {data['model']} vì {data['reason']}")

    def _on_tool_started(self, event: Event, data: dict) -> None:
        self._line(f"bước {event.step}", f"model gọi {data['name']}({data['arguments']})")
        self._progress("đang tra cứu")

    def _on_tool_result(self, event: Event, data: dict) -> None:
        for line in data["content"].splitlines():
            self._line("", f"→ {line}")

    def _on_approval_decided(self, event: Event, data: dict) -> None:
        self._line("duyệt", data["outcome"])

    def _on_harness_message(self, event: Event, data: dict) -> None:
        self._line("harness", data["content"])

    def _on_history_pruned(self, event: Event, data: dict) -> None:
        self._line("context", f"rút gọn {len(data['contents'])} kết quả Tool cũ")

    def _on_history_compacted(self, event: Event, data: dict) -> None:
        self._line(
            "context",
            f"nén {data['messages']} tin nhắn cũ: {data['tokens_before']} → {data['tokens_after']} token"
            f" ({data['source']})",
        )

    def _on_turn_completed(self, event: Event, data: dict) -> None:
        if data["code"] == "crashed":
            self._line("dừng", "lượt này bị ngắt giữa chừng")
            return
        spent = data["spent"]
        self._line(
            "dừng",
            f"{data['reason']} ({data['code']}) · {data['steps']} bước · {data['tool_calls']} lời gọi Tool"
            f" · {spent['input_tokens']}+{spent['output_tokens']} token · ${spent['cost_usd']:.4f}"
            f" · {data['elapsed_ms'] / 1000:.1f}s",
        )
        if data["detail"] and (self.verbose or data["reason"] in ABNORMAL):
            self._print(
                self._paint(f"{'':<15}{data['detail']}", YELLOW if data["reason"] in ABNORMAL else DIM)
            )
        self._print(f"\n{self._paint('Agent:', BOLD)} {data['answer']}\n")

    # --- in ------------------------------------------------------------------------------------------------

    def _line(self, label: str, text: str) -> None:
        if self.verbose:
            tag = f"[{label}]" if label else ""
            self._print(self._paint(f"  {tag:<12} {text}", DIM))

    def _print(self, text: str) -> None:
        if self._status:
            self._out.write("\r\x1b[K")
            self._status = ""
        print(text, file=self._out, flush=True)

    def _progress(self, text: str) -> None:
        if self._live and text != self._status:
            self._status = text
            self._out.write(f"\r\x1b[K{self._paint(f'… {text}', DIM)}")
            self._out.flush()

    def _paint(self, text: str, style: str) -> str:
        return f"{style}{text}{RESET}" if self._color else text
