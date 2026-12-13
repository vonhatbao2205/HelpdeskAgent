"""Tín hiệu ngắt dùng chung cho model, Tool và vòng lặp (theo AbortSignal mà Pi và DSH truyền qua mọi tầng)."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

POLL_SECONDS = 0.05


class Aborted(Exception):
    """Người dùng yêu cầu dừng. Không phải lỗi, nên không retry và không báo hỏng."""


class AbortSignal:
    def __init__(self) -> None:
        self._event = threading.Event()

    def abort(self) -> None:
        self._event.set()

    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.aborted:
            raise Aborted

    def sleep(self, seconds: float) -> None:
        """Ngủ nhưng tỉnh ngay khi bị ngắt."""
        if self._event.wait(seconds):
            raise Aborted


def iterate(
    source: Callable[[], Iterator[T]], *, signal: AbortSignal, deadline: float | None = None
) -> Iterator[T]:
    """Chạy `source()` trên thread riêng và nhả từng phần tử, dừng ngay khi bị ngắt hoặc quá `deadline`.

    Timeout của thư viện HTTP chỉ tính cho mỗi lần đọc, nên một stream nhỏ giọt có thể kéo dài mãi; ở đây
    deadline tính cho cả quá trình. Thread bị bỏ lại là daemon và tự kết thúc khi kết nối đóng.
    """
    items: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
    stopped = threading.Event()

    def pump() -> None:
        try:
            for item in source():
                if stopped.is_set():
                    return
                items.put(("item", item))
            items.put(("end", None))
        except BaseException as error:  # chuyển nguyên lỗi sang thread đang đợi
            items.put(("error", error))

    threading.Thread(target=pump, daemon=True).start()
    try:
        while True:
            signal.check()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("quá thời gian cho phép")
            try:
                kind, value = items.get(timeout=POLL_SECONDS)
            except queue.Empty:
                continue
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        stopped.set()
