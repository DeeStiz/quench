"""End-to-end checks of a running build/quench-server.

    build/quench-server MODEL --port 8090 &
    $PY tests/server_test.py http://127.0.0.1:8090/v1
"""

import http.client
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command"},
                    "timeout": {"type": "integer", "description": "Seconds"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write", "description": "Write a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]


def post(base, body, timeout=600):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def stream(base, body):
    """Returns (reasoning, content, tool_calls, finish, usage, seconds to first delta)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    reasoning, content, calls, finish, usage, first = "", "", [], None, None, None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice["delta"]
                if (delta.get("reasoning_content") or delta.get("content") or delta.get("tool_calls")) \
                        and first is None:
                    first = time.monotonic() - start
                reasoning += delta.get("reasoning_content") or ""
                content += delta.get("content") or ""
                calls += delta.get("tool_calls") or []
                finish = choice.get("finish_reason") or finish
    return reasoning, content, calls, finish, usage, first


failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name, detail)


def main() -> int:
    base = sys.argv[1].rstrip("/")
    with urllib.request.urlopen(base + "/models") as r:
        models = json.load(r)
    check("models", models["data"] and models["data"][0]["id"])

    status, text = post(base, {"messages": [{"role": "user", "content": "Reply with exactly the word: hello"}],
                               "reasoning_effort": "none", "max_tokens": 20})
    reply = json.loads(text)
    check("plain reply", status == 200 and "hello" in (reply["choices"][0]["message"]["content"] or "").lower(),
          repr(reply["choices"][0]["message"]))

    check("thinking disabled", reply["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0)
    # Both stops occur in the same decoded token. Their order in the
    # request must not change the response, including streamed deltas.
    plain = dict(messages=[dict(role="user", content="Reply with exactly the word: hello")],
                 reasoning_effort="none", temperature=0, max_tokens=15)
    for stops in (["o", "e"], ["e", "o"]):
        body = dict(plain, stop=stops)
        status, text = post(base, body)
        result = json.loads(text)
        choice = result["choices"][0]
        check(f"first stop {stops}", status == 200 and choice["message"]["content"] == "h"
              and choice["finish_reason"] == "stop" and result["usage"]["completion_tokens"] == 1)
        _, content, calls, finish, usage, _ = stream(base, body)
        check(f"streamed first stop {stops}", content == "h" and not calls and finish == "stop"
              and usage["completion_tokens"] == 1)
    # Send the same JSON across multiple receive-buffer growths.
    url = urlparse(base)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    wire = json.dumps(body).encode() + b" " * 131072
    chunks = (wire[i:i + 4091] for i in range(0, len(wire), 4091))
    conn.request("POST", url.path + "/chat/completions", chunks,
                 {"Content-Type": "application/json"}, encode_chunked=True)
    response = conn.getresponse()
    chunked = json.load(response)
    conn.close()
    check("chunked upload", response.status == 200 and chunked["choices"] == result["choices"]
          and chunked["usage"]["prompt_tokens"] == result["usage"]["prompt_tokens"])
    # A client can finish sending without giving up the response.
    multi = dict(plain, messages=[dict(role="user", content=(
        "Print just the numbers 1 through 30 separated by spaces."))], max_tokens=82)
    status, text = post(base, multi)
    reference = json.loads(text)["choices"][0]
    expected = reference["message"]["content"]
    check("multi-token reply", status == 200 and expected and len(expected) > 8)
    for streamed in (False, True):
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=60)
        try:
            payload = dict(multi, stream=streamed)
            conn.request("POST", url.path + "/chat/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            conn.sock.shutdown(socket.SHUT_WR)
            with conn.getresponse() as response:
                if streamed:
                    events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
                    check("half-closed stream completed", events and events[-1] == b"[DONE]")
                    choices = [c for e in events[:-1] for c in json.loads(e)["choices"]]
                    content = "".join(c["delta"].get("content") or "" for c in choices)
                    finish = choices[-1]["finish_reason"]
                else:
                    choice = json.load(response)["choices"][0]
                    content, finish = choice["message"]["content"], choice["finish_reason"]
                check(f"half-closed reply (stream={streamed})", response.status == 200
                      and content == expected and finish == reference["finish_reason"])
        finally:
            conn.close()
    for key, value in (("stop", ""), ("stop", ["a", ""]), ("stop", "a\0b"),
                       ("stop", ["a"] * 5), ("stop", 3), ("max_tokens", 0),
                       ("max_completion_tokens", .5), ("temperature", 1e50),
                       ("top_k", 2**32), ("presence_penalty", -1e50), ("stream", 1)):
        status, text = post(base, dict(plain, **{key: value}))
        check(f"reject {key}={value!r}", status == 400 and
              json.loads(text)["error"]["type"] == "invalid_request_error", text[:120])
    # Truncation inside a thought counts every payload ID, even before UTF-8 flush.
    body = dict(messages=[dict(role="user", content="Prove there are infinitely many primes.")],
                reasoning_effort="xhigh", max_tokens=4, temperature=0)
    status, text = post(base, body)
    truncated = json.loads(text)
    check("reasoning usage", status == 200 and truncated["choices"][0]["finish_reason"] == "length"
          and truncated["usage"]["completion_tokens_details"]["reasoning_tokens"] == 4)
    _, _, _, _, replay, _ = stream(base, body)
    check("streamed reasoning usage", replay["completion_tokens_details"]["reasoning_tokens"] == 4)

    messages = [{"role": "system", "content": "You are a coding agent. Use the tools."},
                {"role": "user", "content": "List the files in the current directory with the bash tool."}]
    reasoning, content, calls, finish, usage, first = stream(base, {"messages": messages, "tools": TOOLS})
    ok = finish == "tool_calls" and calls and calls[0]["function"]["name"] == "bash"
    args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    check("streamed tool call", ok and isinstance(args.get("command"), str),
          f"{calls[:1]} reasoning {len(reasoning)} chars, first delta {first:.2f} s")

    count = usage["completion_tokens_details"]["reasoning_tokens"]
    check("tool IDs excluded", 0 <= count < usage["completion_tokens"] and bool(count) == bool(reasoning))
    messages += [{"role": "assistant", "content": content, "reasoning_content": reasoning,
                  "tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]} for c in calls]}]
    messages += [{"role": "tool", "tool_call_id": c["id"], "content": "README.md\nsrc\ndocs\nMakefile"}
                 for c in calls]
    prompt = usage["prompt_tokens"]
    reasoning, content, calls, finish, usage, first = stream(base, {"messages": messages, "tools": TOOLS})
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    check("follow-up reuses the earlier turn", cached >= prompt,
          f"cached {cached} of {usage['prompt_tokens']} (previous prompt {prompt}), first delta {first:.2f} s,"
          f" finish {finish}, content {content[:80]!r}")

    status, text = post(base, {"messages": [{"role": "user", "content": "Count from 1 to 30, numbers separated by spaces."}],
                               "reasoning_effort": "off", "stop": [" 12"], "max_tokens": 200})
    message = json.loads(text)["choices"][0]
    check("stop string", status == 200 and " 12" not in (message["message"]["content"] or "")
          and message["finish_reason"] == "stop", repr(message["message"]["content"]))

    status, text = post(base, {"messages": [{"role": "user", "content": "word " * 70000}]})
    check("context overflow", status == 400 and "context_length_exceeded" in text, text[:160])
    status, text = post(base, {"messages": [{"role": "robot", "content": "x"}]})
    check("bad role", status == 400, text[:120])

    # Leave mid-stream; the server must stop and serve the next request.
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    conn.request("POST", url.path + "/chat/completions", json.dumps({"stream": True,
                 "messages": [{"role": "user", "content": "Write a very long essay about compilers."}]}),
                 {"Content-Type": "application/json"})
    response = conn.getresponse()
    for _ in range(5):
        response.readline()
    response.close()
    conn.close()
    start = time.monotonic()
    status, text = post(base, {"messages": [{"role": "user", "content": "Say ok."}], "reasoning_effort": "off",
                               "max_tokens": 10})
    check("after a client left", status == 200, f"{time.monotonic() - start:.2f} s")

    # A long tool-style request: a large system prompt, tools and a follow-up.
    repo = Path(__file__).resolve().parents[1]
    context = "\n\n".join(p.read_text() for p in sorted((repo / "docs").glob("*.md")))[:120000]
    messages = [{"role": "system", "content": "You are a coding agent for this repository.\n\n" + context},
                {"role": "user", "content": "Which file holds the decode loop? Answer in one line."}]
    reasoning, content, calls, finish, usage, first = stream(base, {"messages": messages, "tools": TOOLS,
                                                                    "max_tokens": 400})
    check("long tool-style prompt", usage and finish in ("stop", "tool_calls", "length"),
          f"{usage['prompt_tokens']} tokens, first delta {first:.2f} s, finish {finish}")
    messages += [{"role": "assistant", "content": content, "reasoning_content": reasoning,
                  "tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]} for c in calls]}]
    messages += [{"role": "tool", "tool_call_id": c["id"], "content": "src/decode_loop.c"} for c in calls]
    if not calls:
        messages.append({"role": "user", "content": "And the server?"})
    reasoning, content, calls, finish, usage, first = stream(base, {"messages": messages, "tools": TOOLS,
                                                                    "max_tokens": 200})
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    check("long follow-up reuse", cached > usage["prompt_tokens"] * 0.9,
          f"cached {cached} of {usage['prompt_tokens']}, first delta {first:.2f} s")
    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
