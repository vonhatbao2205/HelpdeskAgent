import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from helpdesk.config import DATA_DIR
from helpdesk.models import ModelInfo, OpenAICompatModel
from helpdesk.shop.store import ShopStore
from helpdesk.shop.tools import build_registry


@pytest.fixture(scope="session")
def store():
    return ShopStore(DATA_DIR)


@pytest.fixture
def registry(store):
    return build_registry(store)


def sse(*pieces, finish="stop", calls=(), usage=(50, 10)):
    """Một câu trả lời streaming: `pieces` là các đoạn chữ, `calls` là các mẩu tool_calls."""

    def chunk(delta, finish_reason=None):
        return {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "Qwen-27B",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    chunks = [chunk({"role": "assistant", "content": ""})]
    chunks += [chunk({"content": piece}) for piece in pieces]
    chunks += [chunk({"tool_calls": [part]}) for part in calls]
    if finish:
        chunks.append(chunk({}, finish))
    if usage:
        total = {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}
        chunks.append({**chunk({}), "choices": [], "usage": total})
    return chunks


class FakeLLMServer:
    """Server HTTP cục bộ nói chuẩn OpenAI. `replies` được trả lần lượt: list là SSE, tuple là (mã, body, header).

    Số thực trong list SSE là số giây dừng giữa chừng, để giả lập stream bị treo.
    """

    def __init__(self):
        self.replies, self.requests = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                reply = outer.replies.pop(0)
                try:
                    if isinstance(reply, tuple):
                        self._plain(*reply)
                    else:
                        self._stream(reply)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client bỏ đi giữa chừng là chuyện bình thường trong các test ngắt

            def _plain(self, status, body, headers=None):
                raw = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status)
                for name, value in {"Content-Length": str(len(raw)), **(headers or {})}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

            def _stream(self, chunks):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    if isinstance(chunk, float):
                        time.sleep(chunk)
                        continue
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args):
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        threading.Thread(target=self._http.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self._http.server_port}/v1"

    def close(self):
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def llm():
    server = FakeLLMServer()
    yield server
    server.close()


@pytest.fixture
def client(llm, monkeypatch):
    """Adapter thật trỏ vào server cục bộ; backoff bằng 0 để test chạy nhanh."""
    monkeypatch.setattr("helpdesk.models.openai_compat.jittered_backoff", lambda attempt: 0.0)

    def build(*replies, name="Qwen-27B", window=65_536, **options):
        llm.replies += replies
        info = ModelInfo(name, window, 4_000, input_price=0.40, output_price=1.00)
        return OpenAICompatModel(info, api_key="k", base_url=llm.url, **options)

    return build
