"""HTTP end-to-end test for POST /v1/messages using build/quench-server-stub.

No model weights and no GPU required.
"""
import http.client
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_queue_http_test as helper

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name, "" if ok else detail, flush=True)


def post_json(port, path, body, headers=None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", path, body=json.dumps(body), headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, raw


def parse_sse(raw):
    events = []
    cur_event = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            cur_event = line[7:]
        elif line.startswith("data: "):
            events.append((cur_event, json.loads(line[6:])))
            cur_event = None
    return events


def main():
    if len(sys.argv) != 2:
        print("usage: anthropic_http_test.py build/quench-server-stub", file=sys.stderr)
        return 2
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "tiny-qwen35"
        model.mkdir()
        helper.write_model(model)
        with helper.Server(binary, model, "--api-key", "secret-key", token_ms=1) as srv:
            port = srv.port

            # Missing API key returns Anthropic error format (401).
            st, raw = post_json(port, "/v1/messages", {
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            })
            err = json.loads(raw)
            check("401 without x-api-key",
                  st == 401 and err.get("type") == "error" and err["error"]["type"] == "authentication_error",
                  f"{st} {raw}")

            # Non-streaming request via x-api-key.
            st, raw = post_json(port, "/v1/messages", {
                "model": "tiny-qwen35",
                "max_tokens": 6,
                "system": "Be brief.",
                "messages": [{"role": "user", "content": "hello"}],
            }, headers={"x-api-key": "secret-key"})
            body = json.loads(raw)
            check("non-stream 200 message",
                  st == 200 and body.get("type") == "message" and body.get("role") == "assistant"
                  and body.get("id", "").startswith("msg_")
                  and body.get("usage", {}).get("input_tokens", 0) > 0
                  and body.get("usage", {}).get("output_tokens", 0) == 6
                  and body.get("stop_reason") == "max_tokens" and body["stop_sequence"] is None,
                  f"{st} {raw}")

            # Validation error returns Anthropic error format (400).
            st, raw = post_json(port, "/v1/messages", {
                "messages": [{"role": "user", "content": "hi"}],
            }, headers={"x-api-key": "secret-key"})
            err = json.loads(raw)
            check("400 missing max_tokens",
                  st == 400 and err.get("type") == "error" and err["error"]["type"] == "invalid_request_error",
                  f"{st} {raw}")

            # The stub emits abcdef... one ID at a time. Two sequences end
            # on d. The longer match wins and the client only sees a.
            for stream in (False, True):
                st, raw = post_json(port, "/v1/messages", {
                    "model": "tiny-qwen35",
                    "max_tokens": 8,
                    "stream": stream,
                    "thinking": {"type": "disabled"},
                    "stop_sequences": ["cd", "bcde", "bcd"],
                    "messages": [{"role": "user", "content": "hello"}],
                }, headers={"x-api-key": "secret-key"})
                if stream:
                    events = parse_sse(raw)
                    end = next(d["delta"] for e, d in events if e == "message_delta")
                    text = "".join(d["delta"]["text"] for e, d in events
                                   if e == "content_block_delta" and d["delta"]["type"] == "text_delta")
                else:
                    end = json.loads(raw)
                    text = "".join(b["text"] for b in end["content"] if b["type"] == "text")
                check(f"stop sequence stream={stream}",
                      st == 200 and text == "a" and end["stop_reason"] == "stop_sequence"
                      and end["stop_sequence"] == "bcd", f"{st} {raw[:1400]}")

            # Streaming SSE lifecycle via x-api-key.
            st, raw = post_json(port, "/v1/messages", {
                "model": "tiny-qwen35",
                "max_tokens": 5,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            }, headers={"x-api-key": "secret-key"})
            events = parse_sse(raw)
            names = [e for e, _ in events]
            check("stream 200 sse events",
                  st == 200 and names and names[0] == "message_start"
                  and "content_block_start" in names
                  and "content_block_delta" in names
                  and "content_block_stop" in names
                  and "message_delta" in names
                  and names[-1] == "message_stop",
                  f"{st} {names} {raw[:300]}")
            md = [d for e, d in events if e == "message_delta"]
            check("stream message_delta usage",
                  len(md) == 1 and md[0]["delta"]["stop_reason"] == "max_tokens"
                  and md[0]["delta"]["stop_sequence"] is None
                  and md[0]["usage"]["output_tokens"] == 5,
                  str(md))

    print(f"anthropic_http_test: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
