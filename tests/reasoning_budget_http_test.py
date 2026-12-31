"""Reasoning budgets, stop tokens and streamed usage with a scripted server."""
import json
import os
from pathlib import Path
import sys
import tempfile

from server_queue_http_test import Server, chat, events, read_all, write_model


def qwen4(binary, root):
    model = root / "qwen4"
    model.mkdir()
    write_model(model, "qwen4_moe_text")
    # One byte per token, then the special IDs from write_model.
    eos, end, close = 256, 258, 260
    normal = [*b"abc", close, *b"17", end]
    shortened = [*b"abcd17", end]
    responses = [normal, normal, shortened, shortened, normal, [*b"abc", end], [*b"abc", eos]]
    script = root / "script.txt"
    script.write_text("".join(",".join(map(str, row)) + "\n" for row in responses))
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    record = root / "records"
    with Server(binary, model, "--record", str(record), "--step-reasoning", token_ms=0) as s:
        def post(**options):
            st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, **options))
            assert st == 200, (st, data)
            return data["choices"][0]["message"], data["usage"]

        for bad in (0, 1048577, -1, 3.5, "step", True, None):
            st, _, err, _ = s.post("/v1/chat/completions", chat("hello", 256, reasoning_budget=bad))
            assert st == 400 and "reasoning_budget" in err["error"]["message"], (bad, st, err)
        msg, usage = post()
        policy = usage["quench_reasoning"]
        assert policy["budget"] == 16 and policy["step"] == "routine" and not policy["closed"]
        msg, usage = post(reasoning_budget="unlimited")
        assert usage["quench_reasoning"] == {"budget": 0, "closed": False}
        msg, usage = post(reasoning_budget=3, reasoning_effort="xhigh")
        assert msg["reasoning_content"] == "abc" and msg["content"] == "17", msg
        assert usage["quench_reasoning"] == {"budget": 3, "closed": True}
        assert usage["completion_tokens_details"]["reasoning_tokens"] == 3
        with s.send(chat("hello", 256, stream=True, reasoning_budget=3, reasoning_effort="xhigh",
                         stream_options={"include_usage": True})) as sock:
            payloads, _ = events(read_all(sock))
        assert payloads[-1] == "[DONE]"
        chunks = [json.loads(p) for p in payloads[:-1]]
        assert chunks[-1]["usage"] == usage
        deltas = [c["delta"] for part in chunks for c in part["choices"]]
        for field in ("reasoning_content", "content"):
            assert "".join(d.get(field) or "" for d in deltas) == msg[field]
        for _ in range(3):  # Natural </think>, end of message and end of text.
            msg, usage = post(reasoning_budget=3)
            assert not usage["quench_reasoning"]["closed"]
            assert msg["reasoning_content"] == "abc"

    path, = record.glob("*.jsonl")
    turns = [r["turn"] for r in map(json.loads, path.read_text().splitlines()) if "turn" in r]
    assert len(turns) == len(responses)
    assert turns[2]["output"] == turns[3]["output"] == normal
    assert turns[2]["request"]["reasoning_budget"] == 3
    assert [r["output"] for r in turns[4:]] == responses[4:]


def glimmer(binary, root):
    model = root / "glimmer"
    model.mkdir()
    write_model(model, "muse_glimmer_text")
    start, message, end, close = 258, 259, 260, 261
    ids = [*b" to=self", message, *b"abc", close, start, *b"assistant to=user", message, *b"17", end]
    script = root / "glimmer.txt"
    script.write_text((",".join(map(str, ids)) + "\n") * 2)
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    record = root / "glimmer-records"
    with Server(binary, model, "--record", str(record), "--step-reasoning", token_ms=0) as s:
        st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, reasoning_budget=1))
        assert st == 400 and "reasoning_budget" in data["error"]["message"]
        st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, reasoning_effort="low"))
        assert st == 200 and "quench_reasoning" not in data["usage"]
        assert data["choices"][0]["message"]["content"] == "17"
        body = chat("hello", 256, thinking={"type": "enabled", "budget_tokens": 1})
        st, _, reply, _ = s.post("/v1/messages", body)
        assert st == 200 and reply["content"][-1]["text"] == "17", reply

    path, = record.glob("*.jsonl")
    turns = [r["turn"] for r in map(json.loads, path.read_text().splitlines()) if "turn" in r]
    assert len(turns) == 2 and turns[0]["request"]["reasoning_effort"] == "low"
    for r in turns:
        assert "reasoning_budget" not in r["request"] and r["output"] == ids


def launch(binary, root, family, option, replies):
    script = root / f"{family}-{option}.txt"
    script.write_text("".join(",".join(map(str, row)) + "\n" for row in replies))
    prompts = script.with_suffix(".prompts")
    return Server(binary, root / family, "--reasoning-budget", option, token_ms=0,
                  QUENCH_STUB_SCRIPT=str(script), QUENCH_STUB_PROMPTS=str(prompts)), prompts


def catalog(server, budget):
    status, models, _ = server.get("/v1/models")
    assert status == 200, models
    model, = [m for m in models["data"] if m["id"] == "stub"]
    for entry in (model, server.get("/v1/models/stub")[1]):
        assert entry["reasoning"]["default_effort"] == "low", entry
        quench = entry["quench"]
        assert quench["thinking"]["default"] == "low", quench
        if budget is None:
            assert "reasoning_budget" not in quench, quench
        else:
            assert quench["reasoning_budget"] == budget, quench


def check_prompts(path, pattern, levels):
    # Inspect the actual model instructions. Usage alone cannot tell if
    # overriding the cap also restored the checkpoint's normal effort.
    lines = path.read_text().splitlines()
    assert len(lines) == len(levels), (len(lines), levels)
    for line, level in zip(lines, levels):
        prompt = bytes(i if i < 256 else 0 for i in map(int, line.split(",")))
        assert (pattern % level).encode() in prompt, (level, prompt)


THOUGHT = "abcdefghijklmnopqrstuvwxyz0123456789"


def navigation(binary, root):
    # The scripted server captures actual prompt IDs. A guided request must
    # still record the original history and tool schema, so replay adds it once.
    from step_reasoning_test import history, tool
    read = tool("read", "path", "Read a file.")
    req = chat("Read the public header.", 256, tools=[read])
    req["messages"] += history("list", {}, "include/clock.h\nlib/clock.c")
    controls = [
        {"reasoning_budget": "auto"}, {"reasoning_budget": 64},
        {"reasoning_effort": "high"}, {"enable_thinking": True},
        {"tool_choice": "none"}, {"parallel_tool_calls": True}, {"response_format": {"type": "text"}},
        {"tools": [dict(read, function=dict(read["function"], strict=True))]},
        {"tools": [read, tool("edit", "patch", "Apply a patch.")]},
        {"tools": [tool("read", "id", "Read a document.")]},
        {"messages": req["messages"][:-1] + [dict(req["messages"][-1], is_error=True)]},
    ]
    cases = [{}, {"reasoning_budget": "steps"}, {"reasoning_budget": "unlimited"}, *controls]
    script = root / "navigation.txt"
    script.write_text("260,49,258\n" * len(cases))

    def render(name, *flags):
        path = root / (name + ".prompts")
        record = root / (name + "-records")
        with Server(binary, root / "qwen4", *flags, "--record", str(record), token_ms=0,
                    QUENCH_STUB_SCRIPT=str(script), QUENCH_STUB_PROMPTS=str(path)) as s:
            for fields in cases:
                st, _, data, _ = s.post("/v1/chat/completions", {**req, **fields})
                assert st == 200, (fields, data)
                if fields.get("reasoning_budget") == "unlimited":
                    assert data["usage"]["quench_reasoning"] == {"budget": 0, "closed": False}
        log, = record.glob("*.jsonl")
        saved = [r["turn"]["request"] for r in map(json.loads, log.read_text().splitlines())
                 if "turn" in r]
        assert len(saved) == len(cases)
        for turn in saved[:3]:
            assert turn["messages"] == req["messages"] and turn["tools"] == req["tools"]
        return [bytes(i if i < 256 else 0 for i in map(int, line.split(",")))
                for line in path.read_text().splitlines()]

    plain = render("plain")
    guided = render("steps", "--step-reasoning")
    assert len(plain) == len(guided) == len(cases)
    assert plain[0] == plain[2]
    assert guided[0] == guided[1] == guided[2] == plain[1] != plain[0]
    assert guided[3:] == plain[3:]
    cue = b"For file lookups,"
    assert guided[0].count(cue) == 1 and guided[0].index(cue) > guided[0].index(b"lib/clock.c")
    assert all(cue not in prompt for prompt in [plain[0], *guided[3:]])


def launch_qwen4(binary, root):
    end, close = 258, 260
    natural = [*THOUGHT.encode(), close, *b"17", end]
    plain = [*b"17", end]

    def forced(limit):
        # The first ID after the budget is replaced by </think>.
        return [*THOUGHT[:limit].encode(), ord("!"), *b"17", end]

    for option, limit in (("auto", 32), ("3", 3)):
        # Request fields take precedence over both parts of the launch default.
        cases = [
            ({}, "low", limit),
            ({"chat_template_kwargs": {"preserve_thinking": False}}, "low", limit),
            ({"reasoning_budget": 2}, "high", 2),
            ({"reasoning_budget": "unlimited"}, "high", 0),
            ({"reasoning_effort": "low"}, "low", 0),
            ({"enable_thinking": True}, "high", 0),
            ({"chat_template_kwargs": {"reasoning_effort": "xhigh"}}, "xhigh", 0),
            ({"chat_template_kwargs": {"enable_thinking": False}}, "off", 0),
        ]
        replies = [forced(n) if n else plain if effort == "off" else natural
                   for _, effort, n in cases]
        server, prompts = launch(binary, root, "qwen4", option, replies + [natural, natural])
        with server as s:
            catalog(s, limit)
            for fields, effort, n in cases:
                st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, **fields))
                assert st == 200, (fields, data)
                message = data["choices"][0]["message"]
                assert message["content"] == "17", (fields, message)
                expected = "" if effort == "off" else THOUGHT[:n or None]
                assert (message.get("reasoning_content") or "") == expected, (fields, message)
                usage = data["usage"]
                assert usage["completion_tokens_details"]["reasoning_tokens"] == len(expected), usage
                if n or "reasoning_budget" in fields:
                    assert usage["quench_reasoning"] == {"budget": n, "closed": bool(n)}, usage
                else:
                    assert "quench_reasoning" not in usage, usage

            body = chat("hello", 256, output_config={"effort": "high"})
            st, _, data, _ = s.post("/v1/messages", body)
            assert st == 200 and data["content"][0]["thinking"] == THOUGHT, data
            body = dict(model="stub", input="hello", max_output_tokens=256, reasoning={"effort": "xhigh"})
            st, _, data, _ = s.post("/v1/responses", body)
            assert st == 200 and data["usage"]["output_tokens_details"]["reasoning_tokens"] == len(THOUGHT), data
        check_prompts(prompts, "Reasoning effort is set to %s.",
                      [effort for _, effort, _ in cases] + ["high", "xhigh"])


def launch_glimmer(binary, root):
    start, message, end, close = 258, 259, 260, 261
    ids = [*b" to=self", message, *THOUGHT.encode(), close, start, *b"assistant to=user", message, *b"17", end]
    server, prompts = launch(binary, root, "glimmer", "auto", [ids] * 3)
    with server as s:
        catalog(s, None)
        st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, reasoning_budget=1))
        assert st == 400 and "reasoning_budget" in data["error"]["message"], data
        for fields in ({}, {"reasoning_effort": "medium"}, {"enable_thinking": True}):
            st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, **fields))
            assert st == 200 and "quench_reasoning" not in data["usage"], data
            msg = data["choices"][0]["message"]
            assert msg["reasoning_content"] == THOUGHT and msg["content"] == "17", msg
    check_prompts(prompts, "Reasoning strength: %s.", [8, 32, 512])


def launch_qwen35(binary, root):
    # One family, two templates. For coding, Qwen3.8 gets the low level only its
    # template has. Everything else stays off, including a template that thinks
    # unless told not to.
    end, close = 258, 260
    think, plain = [*THOUGHT.encode(), close, *b"17", end], [*b"17", end]
    thinks = "{% if enable_thinking is defined and enable_thinking is false %}"
    levels = "Reasoning effort is set to xhigh."
    for name, option, template, default in (
            ("qwen38", "coding", levels, "low"), ("qwen38", "auto", levels, "none"),
            ("qwen35", "coding", thinks, "none"), ("qwen35-plain", "coding", None, "none")):
        model = root / name
        model.mkdir(exist_ok=True)
        write_model(model)
        if template:
            (model / "chat_template.jinja").write_text(template)
        on = default == "low"
        server, prompts = launch(binary, root, name, option, [think if on else plain, think])
        with server as s:
            entry = s.get("/v1/models/stub")[1]
            assert entry["quench"]["thinking"]["default"] == default, (name, entry)
            assert "reasoning_budget" not in entry["quench"], entry
            for fields, thought in (({}, on), ({"enable_thinking": True}, True)):
                st, _, data, _ = s.post("/v1/chat/completions", chat("hello", 256, **fields))
                assert st == 200 and "quench_reasoning" not in data["usage"], data
                msg = data["choices"][0]["message"]
                assert msg["content"] == "17", (name, msg)
                assert (msg.get("reasoning_content") or "") == (THOUGHT if thought else ""), (name, msg)
        first = [int(i) for i in prompts.read_text().splitlines()[0].split(",")]
        assert (close in first) != on, (name, first)  # an empty thought turns thinking off
        if on:
            check_prompts(prompts, "Reasoning effort is set to %s.", ["low", "xhigh"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        qwen4(sys.argv[1], Path(directory))
        glimmer(sys.argv[1], Path(directory))
        navigation(sys.argv[1], Path(directory))
        launch_qwen4(sys.argv[1], Path(directory))
        launch_glimmer(sys.argv[1], Path(directory))
        launch_qwen35(sys.argv[1], Path(directory))
    print("Qwen4 reasoning limits, natural stops and Glimmer effort controls passed")
