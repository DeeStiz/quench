"""What quench-server says to response_format and tool_choice, through the real
HTTP path with no model and no GPU.

    make reply-form-http-test
    python3.15 tests/reply_form_http_test.py build/quench-server-stub
"""
import sys
import tempfile
import time
from pathlib import Path

import server_queue_http_test as helper
from server_queue_http_test import Server, chat, check, write_model

TOOL = {"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}
NAMED = {"type": "function", "function": {"name": "get"}}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}
TAKEN = [
    {},
    {"response_format": None, "tool_choice": None},
    {"response_format": {"type": "text"}},
    {"tools": [], "tool_choice": "auto"},
    {"tools": [TOOL], "tool_choice": "auto"},
    {"tools": [TOOL], "tool_choice": "none"},
    {"tools": [TOOL]},
]
REFUSED = [
    ("response_format", {"response_format": {"type": "json_object"}}),
    ("response_format", {"response_format": SCHEMA}),
    ("response_format", {"response_format": SCHEMA, "stream": True}),
    ("tool_choice", {"tools": [TOOL], "tool_choice": "required"}),
    ("tool_choice", {"tools": [TOOL], "tool_choice": NAMED}),
    ("tool_choice", {"tools": [TOOL], "tool_choice": "any"}),
]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: reply_form_http_test.py build/quench-server-stub")
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp, "stub")
        model.mkdir()
        write_model(model)
        with Server(sys.argv[1], model, token_ms=1) as server:
            for extra in TAKEN:
                status, _, reply, _ = server.post("/v1/chat/completions", chat("hi", 4, **extra))
                check(f"taken: {extra}", status == 200 and reply["choices"], f"{status} {reply}")
            served = server.queue()["served"]
            for field, extra in REFUSED:
                body = {**chat("hi", 4), **extra}
                status, _, reply, _ = server.post("/v1/chat/completions", body)
                error = reply.get("error", {})
                check(f"refused: {extra}",
                      status == 400 and error.get("type") == "invalid_request_error"
                      and error.get("param") == field and field in error.get("message", ""),
                      f"{status} {reply}")

            message = {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
                       "tools": [{"name": "get", "input_schema": {"type": "object"}}]}
            for choice in ({"type": "any"}, {"type": "tool", "name": "get"}):
                status, _, reply, _ = server.post("/v1/messages", {**message, "tool_choice": choice})
                check(f"/v1/messages refused: {choice}",
                      status == 400 and reply.get("type") == "error"
                      and "tool_choice" in reply["error"]["message"], f"{status} {reply}")
            check("a refused request never enters the queue", server.queue()["served"] == served)
            for choice in ({"type": "auto"}, {"type": "none"}):
                status, _, reply, _ = server.post("/v1/messages", {**message, "tool_choice": choice})
                check(f"/v1/messages taken: {choice}", status == 200, f"{status} {reply}")

            server.post("/v1/chat/completions", chat("hi", 4, top_p=0))
            deadline = time.monotonic() + 5  # the line comes after the reply
            while "; t 0 p" not in server.log() and time.monotonic() < deadline:
                time.sleep(0.01)
            check("top_p 0 is greedy", "; t 0 p" in server.log(), server.log()[-400:])
    print(f"{helper.failures} failures")
    return helper.failures != 0


if __name__ == "__main__":
    sys.exit(main())
