"""Phát hiện model sinh đi sinh lại một đoạn, để cắt sớm thay vì trả tiền cho hết trần output.

Rút gọn từ `agent/repetition_guard.py` của Hermes, cùng ngưỡng: chỉ báo khi một đoạn lặp NGUYÊN VĂN, liền nhau,
ít nhất 5 lần và chiếm ít nhất nửa phần văn bản đang xét.
"""

from __future__ import annotations

MIN_LENGTH = 400
MIN_REPEATS = 5
WINDOW = 2000  # chỉ xét đuôi để chi phí không tăng theo độ dài câu trả lời


def is_runaway(text: str) -> bool:
    tail = text[-WINDOW:]
    if len(tail) < MIN_LENGTH:
        return False
    for period in range(1, len(tail) // MIN_REPEATS + 1):
        run = 0  # số ký tự cuối khớp với chính nó khi dịch đi `period`
        while run < len(tail) - period and tail[-1 - run] == tail[-1 - run - period]:
            run += 1
        covered = run + period
        if covered >= period * MIN_REPEATS and covered >= len(tail) / 2:
            return True
    return False
