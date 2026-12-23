"""response_format, tool_choice, parallel_tool_calls and strict functions
through the real HTTP path, with no model and no GPU.

    make reply-form-http-test
    python3.15 tests/reply_form_http_test.py build/quench-server-stub

The scripted engine (tests/server_stub_engine.c) says something else than the
request asked for; the reply must have the requested form all the same.
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import server_queue_http_test as helper
from chat_grammar_test import write_tokenizer
from json_grammar_test import valid
from server_queue_http_test import Server, chat, check, write_model

GET = {"type": "function", "function": {"name": "get", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "maxLength": 40}, "n": {"type": "integer"}},
    "required": ["city", "n"], "additionalProperties": False}}}
PUT = {"type": "function", "function": {"name": "put"}}
ANSWER = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 40}, "ok": {"type": "boolean"}},
          "required": ["city", "ok"], "additionalProperties": False}

LONG = {"type": "object", "properties": {"city": {"type": "string"}, "ok": {"type": "boolean"}},
        "required": ["city", "ok"]}


def named(name):
    return {"type": "function", "function": {"name": name}}


def schema(value, **more):
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": value, **more}}


ODD = {"type": "object", "properties": {"a": {"not": {}}}}
STRICT = {"type": "function", "function": {"name": "odd", "strict": True, "parameters": ODD}}
TAKEN = [
    {},
    {"response_format": None, "tool_choice": None, "parallel_tool_calls": None},
    {"response_format": {"type": "text"}},
    {"tools": [], "tool_choice": "auto"},
    {"tools": [GET], "tool_choice": "auto"},
    {"tools": [GET], "tool_choice": "none"},
    {"tools": [STRICT], "tool_choice": "none"},
]
REFUSED = [
    ("response_format", {"response_format": {"type": "grammar"}}),
    ("response_format", {"response_format": {"type": "json_schema"}}),
    ("response_format", {"response_format": schema(ODD)}),
    ("response_format", {"response_format": schema(ODD), "stream": True}),
    ("tool_choice", {"tools": [GET], "tool_choice": "any"}),
    ("tool_choice", {"tools": [GET], "tool_choice": named("put")}),
    ("tool_choice", {"tool_choice": "required"}),
    ("parallel_tool_calls", {"tools": [GET], "parallel_tool_calls": "no"}),
    ("tools", {"tools": [STRICT]}),
]
# Shaped like the tools of Codex, Claude Code and OpenCode.
AGENT = [
    ("exec_command", {"type": "object", "properties": {
        "cmd": {"type": "string", "description": "Shell command to execute."}, "tty": {"type": "boolean"},
        "max_output_tokens": {"type": "number"}, "prefix_rule": {"type": "array", "items": {"type": "string"}}},
        "required": ["cmd"], "additionalProperties": False}),
    ("list_agent_models", {"type": "object", "properties": {}, "additionalProperties": False}),
    ("read", {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {
        "path": {"type": "string"},
        "offset": {"type": "integer", "minimum": 0, "maximum": 9007199254740991}}, "required": ["path"]}),
]
PROSE = 'Sure! Here it is: {"city": "Paris", "ok": true, "n": 41} Anything else?'
ASKED = [  # what the request adds, and what its reply must be
    ({"response_format": schema(ANSWER)}, ANSWER),
    ({"response_format": {"type": "json_object"}}, {"type": "object"}),
    ({"tools": [GET, PUT], "tool_choice": "required"}, ["get", "put"]),
    ({"tools": [GET, PUT], "tool_choice": named("get")}, ["get"]),
    ({"tools": [GET, PUT], "tool_choice": named("put"), "parallel_tool_calls": False}, ["put"]),
]
FAMILIES = ["qwen4", "qwen3_5", "nemotron_h", "lfm3", "muse_glimmer", "inkling2", "mistral5", "qwen3",
            "qwen3, prompts open <think>", "llama"]
EFFORT = {"muse_glimmer": {"reasoning_effort": "low"}, "mistral5": {}}  # these always reason


def fits(value, want):
    return valid(want, value, want)


def write_script(path, texts, first_byte=0):
    path.write_text("".join(",".join(str(first_byte + b) for b in t.encode()) + "\n" for t in texts))


def wrong(message, finish, want):
    """What a message breaks of the request, or None."""
    calls = message.get("tool_calls") or []
    if isinstance(want, dict):
        if calls or finish != "stop":
            return "not a finished answer"
        try:
            value = json.loads(message["content"])
        except ValueError:
            return "not JSON"
        return None if fits(value, want) else "not what the schema says"
    if not calls or finish != "tool_calls" or (message.get("content") or "").strip():
        return "not just a call"
    for call in calls:
        arguments = json.loads(call["function"]["arguments"])
        if call["function"]["name"] not in want:
            return "another function"
        if call["function"]["name"] == "get" and not fits(arguments, GET["function"]["parameters"]):
            return "not what the parameters say"
    return None


def joined(raw):
    """The message that the events of a stream add up to, and its finish_reason."""
    message, finish = {"content": "", "tool_calls": []}, None
    for line in raw.decode().splitlines():
        if not line.startswith("data: {"):
            continue
        for choice in json.loads(line[6:]).get("choices", []):
            finish = choice["finish_reason"] or finish
            message["content"] += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls", []):
                while len(message["tool_calls"]) <= call["index"]:
                    message["tool_calls"].append({"function": {"name": "", "arguments": ""}})
                for key, text in call["function"].items():
                    message["tool_calls"][call["index"]]["function"][key] += text
    return message, finish


def fields(binary, root):
    model = root / "stub"
    model.mkdir()
    write_model(model)
    with Server(binary, model, token_ms=1) as server:
        for extra in TAKEN:
            status, _, reply, _ = server.post("/v1/chat/completions", chat("hi", 4, **extra))
            check(f"taken: {extra}", status == 200 and reply["choices"], f"{status} {reply}")
        served = server.queue()["served"]
        for field, extra in REFUSED:
            status, _, reply, _ = server.post("/v1/chat/completions", {**chat("hi", 4), **extra})
            error = reply.get("error", {})
            check(f"refused: {extra}",
                  status == 400 and error.get("type") == "invalid_request_error"
                  and error.get("param") == field, f"{status} {reply}")
        message = {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}
        tools = [{"name": "get", "input_schema": {"type": "object"}}]
        for name, extra in [
                ("tool_choice", {"tools": tools, "tool_choice": {"type": "tool", "name": "put"}}),
                ("tool_choice", {"tool_choice": {"type": "any"}}),
                ("output_config.format", {"output_config": {"format": {"type": "json_schema", "schema": ODD}}})]:
            status, _, reply, _ = server.post("/v1/messages", {**message, **extra})
            check(f"/v1/messages refused: {extra}",
                  status == 400 and reply.get("type") == "error"
                  and reply["error"]["message"].startswith(name), f"{status} {reply}")
        check("a refused request never enters the queue", server.queue()["served"] == served)

        server.post("/v1/chat/completions", chat("hi", 4, top_p=0))
        deadline = time.monotonic() + 5  # the line comes after the reply
        while "; t 0 p" not in server.log() and time.monotonic() < deadline:
            time.sleep(0.01)
        check("top_p 0 is greedy", "; t 0 p" in server.log(), server.log()[-400:])


def replies(binary, root, family):
    model, script = root / family, root / f"{family}.script"
    model.mkdir()
    write_tokenizer(model, family)
    write_script(script, [PROSE] * 40, 32 if family == "mistral5" else 0)
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    effort = EFFORT.get(family, {"reasoning_effort": "none"})
    with Server(binary, model, token_ms=0) as server:
        listed = server.get("/v1/models")[1]["data"][0].get("quench", {}).get("capabilities", [])
        check(f"{family}: the model list says so", "structured_outputs" in listed, listed)
        for strict in ({}, {"strict": False}, {"strict": True}):
            for one in ({}, {"parallel_tool_calls": False}, {"parallel_tool_calls": True}):
                tools = [{"type": "function", "function": {"name": n, "parameters": p, **strict}} for n, p in AGENT]
                status, _, reply, _ = server.post("/v1/chat/completions", chat(
                    "hi", 4, **effort, tools=tools, tool_choice="auto", **one))
                check(f"{family}: a coding agent's tools, {strict} {one}", status == 200, f"{status} {reply}")
        for extra, want in ASKED:
            body = chat("hi", 400, **effort, **extra)
            status, _, reply, _ = server.post("/v1/chat/completions", body)
            choice = (reply.get("choices") or [{}])[0]
            why = wrong(choice["message"], choice["finish_reason"], want) if status == 200 else status
            check(f"{family}: {list(extra)} {want if isinstance(want, list) else ''}", not why, f"{why}: {reply}")
            raw = helper.read_all(server.send({**body, "stream": True}))
            why = wrong(*joined(raw), want)
            check(f"{family}: the same as a stream", not why, f"{why}: {raw[-900:]}")
        status, _, reply, _ = server.post("/v1/chat/completions", chat(
            "hi", 12, **effort, response_format=schema(ANSWER)))
        check(f"{family}: a limit cuts the answer and says so",
              status == 200 and reply["choices"][0]["finish_reason"] == "length", f"{status} {reply}")


def messages(binary, root):
    """The same through /v1/messages."""
    model, script = root / "messages", root / "messages.script"
    model.mkdir()
    write_tokenizer(model, "qwen4")
    write_script(script, [PROSE] * 8)
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    body = {"max_tokens": 400, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}
    tools = [{"name": f["function"]["name"], "input_schema": f["function"].get("parameters", {"type": "object"})}
             for f in (GET, PUT)]
    with Server(binary, model, token_ms=0) as server:
        for choice, want in (({"type": "any"}, ["get", "put"]), ({"type": "tool", "name": "get"}, ["get"])):
            status, _, reply, _ = server.post("/v1/messages", {**body, "tools": tools, "tool_choice": choice})
            blocks = [b for b in reply.get("content") or [] if b["type"] != "text" or b["text"].strip()]
            check(f"/v1/messages: {choice}",
                  status == 200 and reply["stop_reason"] == "tool_use"
                  and [b["type"] for b in blocks] == ["tool_use"] * len(blocks)
                  and blocks and all(b["name"] in want for b in blocks), f"{status} {reply}")
        status, _, reply, _ = server.post("/v1/messages", {
            **body, "output_config": {"format": {"type": "json_schema", "schema": ANSWER}}})
        check("/v1/messages: output_config.format",
              status == 200 and fits(json.loads(reply["content"][0]["text"]), ANSWER), f"{status} {reply}")


def preempted(binary, root):
    """The form holds across a pause for another client."""
    script = root / "pause.script"
    write_script(script, ["Well, " + json.dumps({"city": "a" * 300, "ok": True}), "short", "short"])
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    with Server(binary, root / "messages", "--preempt", "--preempt-slice-s", "0.05", token_ms=2) as server:
        done = {}

        def ask():
            done["long"] = server.post("/v1/chat/completions", chat(
                "hi", 2000, reasoning_effort="none", response_format=schema(LONG)))

        thread = threading.Thread(target=ask)
        thread.start()
        server.until("the long answer to run", lambda q: q["running"])
        server.post("/v1/chat/completions", chat("hi", 5), agent="tool-b")
        thread.join()
        status, _, reply, _ = done["long"]
        check("an answer keeps its form across a pause",
              status == 200 and not wrong(reply["choices"][0]["message"], "stop", LONG)
              and server.queue()["preemptions"] >= 1, f"{status} {reply} {server.queue()}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: reply_form_http_test.py build/quench-server-stub")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fields(sys.argv[1], root)
        for family in FAMILIES:
            replies(sys.argv[1], root, family)
        messages(sys.argv[1], root)
        preempted(sys.argv[1], root)
    print(f"{helper.failures} failures")
    return helper.failures != 0


if __name__ == "__main__":
    sys.exit(main())
