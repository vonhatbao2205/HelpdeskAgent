"""Giữ lịch sử vừa với context window của model.

Port từ DSH (`compaction-basic`, `compaction-tool-result-pruner`) và lời nhắc tóm tắt của Codex. Khi gần đầy:

1. Cắt bớt kết quả Tool cũ, không tốn lời gọi model nào.
2. Vẫn đầy thì nhờ model tóm tắt các lượt cũ, giữ nguyên văn phần gần nhất.
3. Model tóm tắt hỏng thì dùng bản tóm tắt ghép bằng code: kém hơn nhưng hội thoại vẫn tiếp tục được.

Lượt đang chạy không bao giờ bị nén, và lời gọi Tool không bao giờ bị tách khỏi kết quả của nó.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

from ..models import ModelError
from .plugin import Plugin, RunState
from .session import Entry
from .text import estimate_message, estimate_request, truncate_middle
from .types import Message

log = logging.getLogger(__name__)

INSTRUCTION = """\
[harness] Hội thoại sắp đầy bộ nhớ. Hãy viết bản bàn giao để một trợ lý khác tiếp tục phục vụ khách này mà không \
phải hỏi lại. Không gọi Tool, không chào hỏi, chỉ viết bản bàn giao, gồm:
- Khách cần gì, việc nào đã xong, việc nào còn dở.
- Mã đơn, số điện thoại, mã sản phẩm, mã tiếp nhận đã nhắc tới: chép nguyên văn.
- Dữ kiện đã tra được: trạng thái đơn, ngày, giá, tồn kho.
- Điều đã nói hoặc đã hẹn với khách, và sở thích khách đã nêu.
Nếu phía trên có bản tóm tắt cũ thì gộp những ý còn đúng vào bản này."""


@dataclass
class ContextManager(Plugin):
    """Ngưỡng theo DSH: nén khi quá 80% window hoặc khi phần còn trống không đủ cho output cộng `headroom`."""

    threshold_ratio: float = 0.8
    retain_ratio: float = 0.16
    max_history_tokens: int | None = None  # trần tuyệt đối, khi không muốn dùng hết context window
    retain_tokens: int | None = None  # thay cho retain_ratio
    headroom: int = 4_000
    prune_chars: int = 600
    keep_tool_results: int = 4

    def on_run_start(self, run: RunState) -> None:
        self._condensed = False

    def before_model(self, run: RunState) -> None:
        if self._condensed or self.measure(run) < self._threshold(run):
            return
        self.prune(run)
        if self.measure(run) >= self._threshold(run):
            self._condensed = True  # mỗi lượt tự nén tối đa một lần, vì mỗi lần tốn một lời gọi model
            retain = self.retain_tokens or int(run.model.info.context_window * self.retain_ratio)
            self.compact(run, retain_tokens=retain)

    def on_model_error(self, run: RunState, error: ModelError) -> bool:
        """Ước lượng thiếu nên server vẫn báo tràn: nén hết các lượt cũ rồi gọi lại.

        Không lặp vô hạn được: nén xong thì lần sau không còn gì để nén và hàm trả False."""
        if error.kind != "context_overflow":
            return False
        pruned = self.prune(run)
        return self.compact(run) or pruned

    def measure(self, run: RunState) -> int:
        """Số token của request sắp gửi: lấy số server báo ở lần trước, chỉ ước lượng phần thêm vào sau đó."""
        session = run.session
        if session.measured is None:
            return estimate_request(run.system, run.tool_schemas, session.messages)
        tokens, seq = session.measured
        return tokens + sum(estimate_message(e.message) for e in session.entries if e.seq > seq)

    def prune(self, run: RunState) -> bool:
        """Rút gọn các kết quả Tool dài, trừ vài kết quả mới nhất."""
        results = [entry for entry in run.session.entries if entry.message.role == "tool"]
        contents = {
            str(entry.seq): truncate_middle(entry.message.content, self.prune_chars // 2)
            for entry in results[: -self.keep_tool_results]
            if len(entry.message.content) > self.prune_chars
        }
        if contents:
            run.session.append("history.pruned", contents=contents)
        return bool(contents)

    def compact(self, run: RunState, *, retain_tokens: int = 0) -> bool:
        """Thay các lượt cũ bằng bản tóm tắt, chừa lại ít nhất lượt cuối và `retain_tokens` token gần nhất.

        Trả False nếu không có gì để nén."""
        old = self._compactable(run.session.entries, retain_tokens)
        if not old:
            return False
        before = sum(estimate_message(entry.message) for entry in old)
        summary, source, usage = self._summarize(run, old, before)
        run.session.append(
            "history.compacted",
            summary=summary,
            source=source,
            messages=len(old),  # số message ở đầu lịch sử được thay
            tokens_before=before,
            tokens_after=estimate_message(Message("user", summary)),
            usage=usage,
        )
        return True

    def _threshold(self, run: RunState) -> int:
        info = run.model.info
        room = info.context_window - info.max_output_tokens - self.headroom
        return int(min(info.context_window * self.threshold_ratio, room, self.max_history_tokens or room))

    @staticmethod
    def _compactable(entries: list[Entry], retain_tokens: int) -> list[Entry]:
        """Đoạn đầu lịch sử, luôn cắt tại ranh giới lượt nên không tách lời gọi Tool khỏi kết quả."""
        cut = kept = 0
        for index in range(len(entries) - 1, 0, -1):
            kept += estimate_message(entries[index].message)
            if entries[index].turn != entries[index - 1].turn:
                cut = index
                if kept >= retain_tokens:
                    break
        # Chỉ còn mỗi bản tóm tắt cũ (turn 0) thì nén nữa cũng không được gì.
        return entries[:cut] if cut > 1 or (cut == 1 and entries[0].turn != 0) else []

    def _summarize(self, run: RunState, old: list[Entry], before: int) -> tuple[str, str, dict]:
        # Gửi lại đúng system prompt, Tool và đoạn đầu hội thoại nên server dùng lại được prefix cache.
        messages = [*(entry.message for entry in old), Message("user", INSTRUCTION)]
        usage: dict = {}
        try:
            reply = run.model.complete(
                run.system,
                messages,
                tools=run.tool_schemas,
                allow_tools=False,
                deadline=run.deadline,
                signal=run.signal,
            )
            usage = asdict(reply.usage)
            if (
                reply.text
                and reply.finish_reason == "stop"
                and estimate_message(Message("user", reply.text)) < before
            ):
                return reply.text, "model", usage
            log.warning("Bản tóm tắt của model không dùng được (finish_reason=%s)", reply.finish_reason)
        except ModelError as error:
            log.warning("Không tóm tắt được bằng model: %s", error)
        return _digest(old), "rules", usage


def _digest(entries: list[Entry]) -> str:
    """Ghép lời khách và câu trả lời của shop, mỗi câu cắt ngắn, tối đa 40 câu gần nhất."""
    lines = [
        f"{'Khách' if entry.message.role == 'user' else 'Shop'}: "
        f"{truncate_middle(' '.join(entry.message.content.split()), 240)}"
        for entry in entries
        if entry.message.role != "tool" and entry.message.content
    ]
    return "\n".join(lines[-40:])
