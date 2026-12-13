"""Xin người duyệt trước khi chạy Tool ghi. Port từ `interaction/user-approval` của DSH.

Nguyên tắc: mọi trường hợp không có câu "đồng ý" rõ ràng đều là từ chối (không có kênh duyệt, kênh duyệt hỏng,
người duyệt bỏ ngang). Lab 1 chưa có Tool ghi nào; lớp này để Tool ghi thêm sau không thể chạy lọt.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

log = logging.getLogger(__name__)


class ApprovalOutcome(str, Enum):
    ALLOWED = "allowed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    UNAVAILABLE = "unavailable"


DENIAL_HINTS = {
    ApprovalOutcome.REJECTED: "Người duyệt đã từ chối. Không gọi lại; nói với khách là yêu cầu chưa được chấp nhận",
    ApprovalOutcome.CANCELLED: "Người duyệt bỏ ngang. Không gọi lại; nói với khách là yêu cầu còn chờ duyệt",
    ApprovalOutcome.UNAVAILABLE: "Hiện không có người duyệt. Không gọi lại; nói với khách là yêu cầu còn chờ duyệt",
}


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    side_effect: int
    arguments: dict[str, Any]


Approver = Callable[[ApprovalRequest], ApprovalOutcome]


def decide(approver: Approver | None, request: ApprovalRequest) -> ApprovalOutcome:
    if approver is None:
        return ApprovalOutcome.UNAVAILABLE
    try:
        return ApprovalOutcome(approver(request))
    except KeyboardInterrupt:
        return ApprovalOutcome.CANCELLED
    except Exception:
        log.exception("Kênh duyệt hỏng")
        return ApprovalOutcome.UNAVAILABLE
