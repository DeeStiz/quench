"""quench-server's Mistral 5 (NemoChonk) chat path over HTTP, with no weights
and no GPU.

    make mistral5-server-test
    python3.15 -I tests/mistral5_server_test.py build/quench-server-stub MODEL

build/quench-server-stub is src/server_main.c over a scripted engine
(tests/server_stub_engine.c). MODEL is any NemoChonk folder; only its
params.json and tekken.json are copied into a temporary folder under build/,
so the server detects the family and loads the tekken tokenizer while the
stub engine opens nothing. The primary is the stub byte-level Qwen3.5 model of
tests/server_queue_http_test.py, and NemoChonk is an --alt-model, so switching
both ways is covered.

Checks, all against mistral-common 2.0.0rc1 (the oracle, tests only):
  - the prompt IDs the server hands the engine for system, multi-turn,
    reasoning-effort and tool requests equal encode_chat_completion's, with
    the server's effort mapping (minimal -> low, medium -> high, xhigh and
    max -> max) and tool_choice "none" dropping the tools;
  - effort "none" and enable_thinking false are refused with 400;
  - scripted output IDs come back as reasoning_content, content, tool calls,
    finish reasons and usage, streamed and not, with stop strings, the </s>
    stop ID and max_tokens;
  - /v1/models lists NemoChonk with chat, tools, sampling, prefix reuse and
    parking, and /v1/opencode/models lists its temperature parameter;
  - switching to the primary and back, and /health.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mistral_common  # noqa: E402
from mistral_common.protocol.instruct.request import ChatCompletionRequest  # noqa: E402
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # noqa: E402

import server_queue_http_test as Q  # noqa: E402

if mistral_common.__version__ != "2.0.0rc1":  # older ones render some requests differently
    sys.exit(f"needs mistral-common 2.0.0rc1, found {mistral_common.__version__}")

REPO = Path(__file__).resolve().parent.parent
NAME = "nemochonk"
failures = 0

ADD = {"type": "function", "function": {"name": "add", "description": "Add two integers",
       "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                      "b": {"type": "integer"}}, "required": ["a", "b"]}}}
COLOR = {"type": "function", "function": {"name": "lookup_color",
         "description": "Look up the display color for an item by its integer ID.",
         "parameters": {"type": "object", "properties": {"item_id": {"type": "integer"}},
                        "required": ["item_id"]}}}


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name, "" if ok else detail, flush=True)


class Script:
    """Output IDs for the stub, one line per request that reaches the engine."""

    def __init__(self, root, tok):
        self.path, self.prompts, self.tok = root / "script.txt", root / "prompts.txt", tok
        self.path.write_text("")
        self.prompts.write_text("")
        t = tok.instruct_tokenizer.tokenizer
        self.special = {s: t.get_special_token(s) for s in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>")}

    def ids(self, *parts):
        t = self.tok.instruct_tokenizer.tokenizer
        out = []
        for p in parts:
            out += [self.special[p]] if p in self.special else t.encode(p, bos=False, eos=False)
        return out

    def add(self, ids):
        with self.path.open("a") as f:
            f.write(",".join(map(str, ids)) + "\n")

    def last_prompt(self):
        lines = self.prompts.read_text().splitlines()
        return [int(x) for x in lines[-1].split(",")] if lines else None


def oracle(tok, messages, tools=None, effort=None):
    kwargs = {"reasoning_effort": effort} if effort is not None else {}
    req = ChatCompletionRequest.from_openai(messages, tools=tools, **kwargs)
    return tok.encode_chat_completion(req).tokens


def sse(server, body):
    """Posts a streamed request; returns (reasoning, content, calls, finish, usage)."""
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
    body = dict(body, stream=True, stream_options={"include_usage": True})
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    reasoning, content, calls, finish, usage = "", "", [], None, None
    for line in r.read().decode().splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            delta = choice["delta"]
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            for c in delta.get("tool_calls") or []:
                if c.get("id"):
                    calls.append({"name": c["function"].get("name", ""), "arguments": ""})
                calls[-1]["arguments"] += c["function"].get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    conn.close()
    return reasoning, content, calls, finish, usage


def main():
    binary, model = sys.argv[1], Path(os.path.expanduser(sys.argv[2]))
    tok = MistralTokenizer.from_file(str(model / "tekken.json"))
    build = REPO / "build"
    build.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="mistral5-server-", dir=build))
    try:
        primary, alt = root / "stub", root / NAME
        primary.mkdir()
        alt.mkdir()
        Q.write_model(primary)
        for f in ("params.json", "tekken.json"):
            shutil.copy(model / f, alt / f)
        s = Script(root, tok)
        os.environ["QUENCH_STUB_SCRIPT"] = str(s.path)
        os.environ["QUENCH_STUB_PROMPTS"] = str(s.prompts)
        with Q.Server(binary, primary, "--alt-model", f"{NAME}={alt}", token_ms=1) as server:
            run(server, s, tok)
            if failures:
                print(server.log()[-4000:])
        s = Script(root, tok)
        s.add(s.ids("[THINK]", "Count them.", "[/THINK]", "There are 25.", "</s>"))
        with Q.Server(binary, primary, "--alt-model", f"{NAME}={alt}", "--no-reuse",
                      token_ms=1) as server:
            status, _, result, _ = server.post("/v1/chat/completions", dict(
                model=NAME, messages=[dict(role="user", content="Hi")], max_tokens=64, temperature=0))
            check("--no-reuse disables NemoChonk reuse",
                  status == 200 and result["model"] == NAME and "stub: request reuse=0" in server.log(),
                  result)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("mistral5_server_test: " + ("all checks passed" if not failures else f"{failures} FAILED"))
    return 1 if failures else 0


def run(server, s, tok):
    status, models, _ = server.get("/v1/models")
    entry = next((m for m in models["data"] if m["id"] == NAME), None)
    caps = set(entry["quench"]["capabilities"]) if entry else set()
    check("/v1/models lists NemoChonk with chat, tools, sampling, prefix reuse and parking, no MTP",
          status == 200 and {"chat", "tools", "sampling", "prefix_reuse", "parking"} <= caps
          and "mtp" not in caps, entry)
    status, models, _ = server.get("/v1/opencode/models")
    entry = next((m for m in models["data"] if m["id"] == NAME), None)
    check("/v1/opencode/models lists NemoChonk's temperature parameter",
          status == 200 and entry and "temperature" in entry["supported_parameters"], entry)

    answer = s.ids("[THINK]", "Count them.", "[/THINK]", "There are 25.", "</s>")

    def render(name, messages, tools=None, effort=None, expect_effort=None, **extra):
        body = dict(model=NAME, messages=messages, max_tokens=64, temperature=0, **extra)
        if tools is not None:
            body["tools"] = tools
        if effort is not None:
            body["reasoning_effort"] = effort
        s.add(answer)
        status, _, reply, _ = server.post("/v1/chat/completions", body)
        want = oracle(tok, messages, None if extra.get("tool_choice") == "none" else tools,
                      expect_effort if expect_effort is not None else effort)
        got = s.last_prompt()
        check(f"render: {name}", status == 200 and got == want,
              f"status {status} {reply}\n got {got}\nwant {want}")

    U = lambda c: {"role": "user", "content": c}
    render("user", [U("How many primes are there below 100?")])
    render("system and user", [{"role": "system", "content": "Answer in one line."}, U("Hi")])
    for asked, means in (("low", "low"), ("minimal", "low"), ("medium", "high"), ("high", "high"),
                         ("xhigh", "max"), ("max", "max")):
        render(f"reasoning_effort {asked} -> {means}", [U("Hi")], effort=asked, expect_effort=means)
    two = [{"role": "system", "content": "Be brief."}, U("What is 2+2?"),
           {"role": "assistant", "content": "4", "reasoning_content": "Two plus two."},
           U("And times 3?")]
    render("two turns, reasoning kept", two)
    render("two turns, preserve_thinking false (the format always keeps reasoning)", two,
           chat_template_kwargs={"preserve_thinking": False})
    tools_turns = [U("Use lookup_color for item ID 17."),
                   {"role": "assistant", "content": None, "reasoning_content": "Call it.",
                    "tool_calls": [{"id": "call00017", "type": "function",
                                    "function": {"name": "lookup_color", "arguments": "{\"item_id\": 17}"}}]},
                   {"role": "tool", "tool_call_id": "call00017", "content": "teal"}]
    render("tools, a call and its result", tools_turns, tools=[COLOR, ADD])
    render("tool_choice none drops the tools", [U("Add 1 and 2")], tools=[ADD], tool_choice="none")
    render("reasoning_effort in chat_template_kwargs", [U("Hi")],
           chat_template_kwargs={"reasoning_effort": "low"}, expect_effort="low")

    for name, extra in (("reasoning_effort none", {"reasoning_effort": "none"}),
                        ("enable_thinking false", {"enable_thinking": False}),
                        ("chat_template_kwargs enable_thinking false",
                         {"chat_template_kwargs": {"enable_thinking": False}})):
        status, _, reply, _ = server.post("/v1/chat/completions",
                                          dict(model=NAME, messages=[U("Hi")], max_tokens=8, **extra))
        check(f"refused: {name}", status == 400 and "reasoning" in json.dumps(reply), reply)

    def reply(body):
        status, _, r, _ = server.post("/v1/chat/completions", dict(dict(model=NAME, temperature=0), **body))
        return status, r

    s.add(answer)
    status, r = reply(dict(messages=[U("Hi")], max_tokens=64))
    msg = r.get("choices", [{}])[0].get("message", {}) if status == 200 else {}
    check("reply: reasoning, content, stop, usage",
          status == 200 and msg.get("reasoning_content") == "Count them." and msg.get("content") == "There are 25."
          and r["choices"][0]["finish_reason"] == "stop" and r["usage"]["completion_tokens"] == len(answer), r)

    s.add(answer)
    got = sse(server, dict(model=NAME, temperature=0, messages=[U("Hi")], max_tokens=64))
    check("stream: the same deltas", got[:4] == ("Count them.", "There are 25.", [], "stop")
          and got[4] and got[4]["completion_tokens"] == len(answer), got)

    s.add(answer)
    status, r = reply(dict(messages=[U("Hi")], max_tokens=64, stop=["25"]))
    msg = r.get("choices", [{}])[0].get("message", {}) if status == 200 else {}
    check("stop string", status == 200 and msg.get("content") == "There are "
          and r["choices"][0]["finish_reason"] == "stop", r)

    s.add(answer + s.ids("never seen"))
    status, r = reply(dict(messages=[U("Hi")], max_tokens=64))
    check("</s> ends generation (IDs after it are not generated)",
          status == 200 and r["usage"]["completion_tokens"] == len(answer), r)

    s.add(answer)
    status, r = reply(dict(messages=[U("Hi")], max_tokens=4))
    check("max_tokens: finish length", status == 200 and r["choices"][0]["finish_reason"] == "length"
          and r["usage"]["completion_tokens"] == 4, r)

    call = s.ids("[THINK]", "Look it up.", "[/THINK]", "[TOOL_CALLS]", "lookup_color", "[ARGS]",
                 '{"item_id": 17}', "</s>")
    body = dict(messages=[U("Use lookup_color for item ID 17.")], tools=[COLOR], max_tokens=64)
    s.add(call)
    status, r = reply(body)
    c = r.get("choices", [{}])[0] if status == 200 else {}
    calls = c.get("message", {}).get("tool_calls") or []
    check("tool call", status == 200 and c.get("finish_reason") == "tool_calls" and len(calls) == 1
          and calls[0]["function"]["name"] == "lookup_color"
          and json.loads(calls[0]["function"]["arguments"]) == {"item_id": 17}
          and c["message"].get("reasoning_content") == "Look it up.", r)
    s.add(call)
    got = sse(server, dict(body, model=NAME, temperature=0))
    check("tool call, streamed", got[3] == "tool_calls" and len(got[2]) == 1 and got[2][0]["name"] == "lookup_color"
          and json.loads(got[2][0]["arguments"]) == {"item_id": 17}, got)
    two_calls = s.ids("[THINK]", "Both.", "[/THINK]", "[TOOL_CALLS]", "add", "[ARGS]", '{"a": 1, "b": 2}',
                      "[TOOL_CALLS]", "lookup_color", "[ARGS]", '{"item_id": 3}', "</s>")
    s.add(two_calls)
    status, r = reply(dict(messages=[U("Do both.")], tools=[ADD, COLOR], max_tokens=64))
    calls = r.get("choices", [{}])[0].get("message", {}).get("tool_calls") or [] if status == 200 else []
    check("two tool calls", [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls]
          == [("add", {"a": 1, "b": 2}), ("lookup_color", {"item_id": 3})], r)
    # Round trip: the call and its result go back in; the rendered prompt is the oracle's.
    s.add(s.ids("[THINK]", "Got it.", "[/THINK]", "teal", "</s>"))
    history = body["messages"] + [
        {"role": "assistant", "content": None, "reasoning_content": "Look it up.",
         "tool_calls": [{"id": calls[1]["id"] if len(calls) > 1 else "x", "type": "function",
                         "function": {"name": "lookup_color", "arguments": '{"item_id": 17}'}}]},
        {"role": "tool", "tool_call_id": calls[1]["id"] if len(calls) > 1 else "x", "content": "teal"}]
    status, r = reply(dict(messages=history, tools=[COLOR], max_tokens=64))
    check("tool round trip: rendered as the oracle, reply parsed",
          status == 200 and s.last_prompt() == oracle(tok, history, [COLOR])
          and r["choices"][0]["message"]["content"] == "teal", r)

    # A tool call ID in another server's format (OpenAI's call_...): Quench must
    # do what mistral-common does, render the same IDs or refuse.
    foreign = body["messages"] + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_Xk2pQ9rT7mWv", "type": "function",
                                                               "function": {"name": "lookup_color", "arguments": '{"item_id": 17}'}}]},
        {"role": "tool", "tool_call_id": "call_Xk2pQ9rT7mWv", "content": "teal"}]
    try:
        want = oracle(tok, foreign, [COLOR])
    except Exception as e:  # mistral-common raises many exception types
        want = None
        why = f"{type(e).__name__}: {e}"
    if want is not None:
        s.add(s.ids("teal", "</s>"))
    status, r = reply(dict(messages=foreign, tools=[COLOR], max_tokens=16))
    check("a foreign tool call ID: " + ("rendered as the oracle" if want is not None else "refused by both"),
          (status == 200 and s.last_prompt() == want) if want is not None else status == 400,
          (status, r, None if want is not None else why))
    print("     foreign tool call ID:", "rendered" if want is not None else f"refused ({r.get('error', {}).get('message')})")

    s.add([97, 98, 99])  # the stub engine reads a line for every request
    status, _, r, _ = server.post("/v1/chat/completions",
                                  dict(model="stub", messages=[U("hi")], max_tokens=3, temperature=0))
    check("switch to the primary", status == 200 and r["model"] == "stub", r)
    s.add(answer)
    status, r = reply(dict(messages=[U("Hi")], max_tokens=64))
    check("switch back to NemoChonk", status == 200 and r["model"] == NAME
          and r["choices"][0]["message"]["content"] == "There are 25.", r)
    status, health, _ = server.get("/health")
    check("/health", status == 200 and health.get("status") == "ok", health)
    log = server.log()
    import re
    # A stub observes the request flag. Only the real engine can report a hit.
    flags = re.findall(r"stub: request reuse=(\d+)", log)
    check("server requested resident reuse after switching back", flags and flags[-1] == "1", flags)


if __name__ == "__main__":
    sys.exit(main())
