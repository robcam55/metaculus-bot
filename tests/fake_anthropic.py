"""A stand-in for Anthropic's Messages API on this machine, for the second forecaster's tests:
the real library streams from it, so the tests cover the library, the event loop patch that
forecasting-tools applies, and what goes back over the wire. Nothing leaves the machine."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {
    "input_tokens": 100,
    "cache_creation_input_tokens": 2000,
    "cache_read_input_tokens": 10000,
    "output_tokens": 500,
    "server_tool_use": {"web_search_requests": 1, "web_fetch_requests": 1},
}


def text(words: str) -> dict:
    return {"type": "text", "text": words}


def thinking(signature: str = "SIG==") -> dict:
    return {"type": "thinking", "thinking": "", "signature": signature}


def _used(kind: str, name: str, number: int, given: dict) -> dict:
    prefix = "toolu" if kind == "tool_use" else "srvtoolu"
    return {"type": kind, "id": f"{prefix}_{name}_{number}", "name": name, "input": given, "caller": {"type": "direct"}}


def search(number: int, query: str = "latest figure", error: str = "") -> list[dict]:
    found = [
        {
            "type": "web_search_result",
            "url": f"https://source.example/{number}",
            "title": "A page",
            "encrypted_content": "SECRET-CONTENT",
            "page_age": None,
        }
    ]
    return [
        _used("server_tool_use", "web_search", number, {"query": query}),
        {
            "type": "web_search_tool_result",
            "tool_use_id": f"srvtoolu_web_search_{number}",
            "caller": {"type": "direct"},
            "content": {"type": "web_search_tool_result_error", "error_code": error} if error else found,
        },
    ]


def fetch(number: int, url: str = "https://source.example/table", error: str = "", by_code: bool = False) -> list[dict]:
    caller = {"type": "code_execution_20260120", "tool_id": "srvtoolu_code_1"} if by_code else {"type": "direct"}
    page = {
        "type": "web_fetch_result",
        "url": url,
        "retrieved_at": "2026-12-17T00:00:00Z",
        "content": {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "SECRET-PAGE-TEXT 41.2"},
            "title": "A table",
        },
    }
    return [
        {**_used("server_tool_use", "web_fetch", number, {"url": url}), "caller": caller},
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": f"srvtoolu_web_fetch_{number}",
            "caller": caller,
            "content": {"type": "web_fetch_tool_result_error", "error_code": error} if error else page,
        },
    ]


def code(number: int, exit_code: int = 0) -> list[dict]:
    return [
        _used("server_tool_use", "bash_code_execution", number, {"command": "python -c 'print(1)'"}),
        {
            "type": "bash_code_execution_tool_result",
            "tool_use_id": f"srvtoolu_bash_code_execution_{number}",
            "content": {
                "type": "bash_code_execution_result",
                "stdout": "SECRET-OUTPUT",
                "stderr": "",
                "return_code": exit_code,
                "content": [],
            },
        },
    ]


def link(number: int, url: str = "https://source.example/data?from=2020", name: str = "open_link") -> dict:
    return _used("tool_use", name, number, {"url": url})


def reply(*blocks, stop: str = "end_turn", usage: dict | None = None, container: str | None = None, **how) -> dict:
    """One scripted reply. `how`: `fail` (an error event after this many blocks, an overload unless
    `kind` says which), `stall` (seconds
    of silence after this many blocks), `close` (the connection ends after this many blocks),
    `status` (an HTTP error instead of a reply)."""
    flat: list[dict] = []
    for block in blocks:
        flat += block if isinstance(block, list) else [block]
    return {"blocks": flat, "stop": stop, "usage": {**USAGE, **(usage or {})}, "container": container, **how}


def error(status: int, kind: str, message: str) -> dict:
    return {"status": status, "error": {"type": kind, "message": message}}


class FakeAnthropic:
    """Serves the scripted replies in order and keeps every request. `script` may instead be a
    function of the request's body, for runs whose order isn't fixed."""

    def __init__(self, *script) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.dropped = 0  # replies the caller hung up on
        fake = self
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                with lock:
                    fake.requests.append(body)
                    fake.headers.append({k.lower(): v for k, v in self.headers.items()})
                    if callable(fake.script[0]):
                        answer = fake.script[0](body)
                    else:
                        answer = fake.script.pop(0)
                try:
                    self.answer(answer)
                except OSError:
                    fake.dropped += 1
                self.close_connection = True

            def answer(self, answer: dict) -> None:
                if "status" in answer:
                    data = json.dumps({"type": "error", "error": answer["error"]}).encode()
                    self.send_response(answer["status"])
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("connection", "close")
                self.end_headers()
                for event in events(answer):
                    if event is None:
                        # Look every now and then whether the caller is still there
                        until = time.monotonic() + answer["stall"][1]
                        while time.monotonic() < until:
                            time.sleep(0.05)
                            self.send("ping", {})
                        continue
                    self.send(*event)

            def send(self, kind: str, data: dict) -> None:
                self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def client(self):
        import anthropic

        return anthropic.AsyncAnthropic(
            api_key="test-key", base_url=f"http://127.0.0.1:{self.server.server_port}", max_retries=0
        )

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def events(answer: dict):
    """The reply as the API streams it. None stands for a silence."""
    usage = answer["usage"]
    first = {**{k: v for k, v in usage.items() if k != "server_tool_use"}, "output_tokens": 1}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "container": None,
        "usage": first,
    }
    failure = "error", {"error": {"type": answer.get("kind", "overloaded_error"), "message": "x"}}
    if answer.get("fail") == -1:
        yield failure
        return
    if answer.get("close") == -1:
        return
    yield "message_start", {"message": message}
    for index, block in enumerate(answer["blocks"]):
        if answer.get("close") == index:
            return
        if answer.get("fail") == index:
            yield failure
            return
        if "stall" in answer and answer["stall"][0] == index:
            yield None
        start, delta = dict(block), None
        if block["type"] == "text":
            start["text"] = ""
            delta = {"type": "text_delta", "text": block["text"]}
        elif block["type"] == "thinking":
            start["signature"] = ""
            delta = {"type": "signature_delta", "signature": block["signature"]}
        elif block["type"] in ("server_tool_use", "tool_use"):
            start["input"] = {}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        yield "content_block_start", {"index": index, "content_block": start}
        if delta:
            yield "content_block_delta", {"index": index, "delta": delta}
        yield "content_block_stop", {"index": index}
    container = answer["container"]
    yield "message_delta", {
        "delta": {
            "stop_reason": answer["stop"],
            "stop_sequence": None,
            "container": {"id": container, "expires_at": "2026-12-18T00:00:00Z"} if container else None,
        },
        "usage": usage,
    }
    yield "message_stop", {}
