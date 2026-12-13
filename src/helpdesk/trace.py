"""In từng sự kiện của session ra chữ đọc được; dùng chung cho màn hình và runs/buoi1.txt."""

from __future__ import annotations

import json
from typing import TextIO

from .harness.session import Event


class TracePrinter:
    """Observer của Session. `verbose=False` chỉ in câu trả lời và lý do dừng bất thường."""

    def __init__(self, out: TextIO, *, verbose: bool = True) -> None:
        self._out = out
        self._verbose = verbose

    def __call__(self, event: Event) -> None:
        data = event.data
        if event.type == "turn.completed":
            self._finished(data)
        elif not self._verbose:
            return
        elif event.type == "classification":
            fields = {key: data[key] for key in ("intent", "order_id", "phone")}
            self._line("phân loại", f"{json.dumps(fields, ensure_ascii=False)}  ({data['source']})")
            for problem in data["problems"]:
                self._line("", f"! {problem}")
        elif event.type == "assistant.message" and data["finish_reason"] != "harness":
            if not data["tool_calls"]:
                self._line(f"bước {event.step}", "model trả lời")
        elif event.type == "tool.started":
            self._line(f"bước {event.step}", f"model gọi {data['name']}({data['arguments']})")
        elif event.type == "tool.result":
            for line in data["content"].splitlines():
                self._line("", f"→ {line}")
        elif event.type == "harness.message":
            self._line("harness", data["content"])

    def _finished(self, data: dict) -> None:
        if self._verbose:
            usage = data["usage"]
            self._line(
                "dừng",
                f"{data['reason']} ({data['code']}) · {data['steps']} bước · {data['tool_calls']} lời gọi Tool"
                f" · {usage['input_tokens']}+{usage['output_tokens']} token · {data['elapsed_ms'] / 1000:.1f}s",
            )
        if data["detail"] and (self._verbose or data["reason"] != "needs_human"):
            self._line("", data["detail"])
        print(f"\nAgent: {data['answer']}\n", file=self._out, flush=True)

    def _line(self, label: str, text: str) -> None:
        print(f"  {f'[{label}]' if label else '':<12} {text}", file=self._out, flush=True)
