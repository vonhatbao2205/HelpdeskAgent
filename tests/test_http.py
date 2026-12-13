"""Chạy Agent qua SDK openai thật với một server HTTP cục bộ: bắt lỗi định dạng mà model giả lập không thấy."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from helpdesk.agent import HelpdeskAgent
from helpdesk.harness.plugin import StopReason
from helpdesk.models import OpenAICompatModel


def completion(message, finish_reason="stop"):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "Qwen-27B",
        "choices": [
            {"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", **message}}
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
    }


TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "shop_get_order", "arguments": '{"order_id": "NG1001"}'},
}


@pytest.fixture
def server():
    replies = [
        (200, completion({"content": '{"intent": "track_order", "order_id": "NG1001", "phone": null}'})),
        (502, "<html>502 Bad Gateway</html>"),
        (200, completion({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls")),
        (200, completion({"content": "Đơn NG1001 đang giao, dự kiến 15/12/2026 ạ."})),
    ]
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body = replies[len(requests) - 1]
            raw = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html" if isinstance(body, str) else "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", requests
    http.shutdown()
    http.server_close()


def test_full_turn_over_http_survives_a_502(server, tmp_path):
    base_url, requests = server
    model = OpenAICompatModel(api_key="k", base_url=base_url, model="Qwen-27B", sleep=lambda seconds: None)
    result = HelpdeskAgent(model, var_dir=tmp_path).ask("đơn NG1001 tới đâu rồi")

    assert result.stop.reason is StopReason.COMPLETED and result.usage.total_tokens == 180
    triage, _, first, second = requests
    assert triage["response_format"]["json_schema"]["strict"] is True and "tools" not in triage
    assert [tool["function"]["name"] for tool in first["tools"]] == ["shop_get_order", "shop_check_inventory"]
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][2]["tool_calls"] == [TOOL_CALL]
    assert second["messages"][3]["tool_call_id"] == "call_1"
    assert first["messages"][0] == second["messages"][0], "system prompt phải đứng yên để trúng prefix cache"
