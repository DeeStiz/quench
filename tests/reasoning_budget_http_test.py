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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        qwen4(sys.argv[1], Path(directory))
        glimmer(sys.argv[1], Path(directory))
    print("Qwen4 reasoning limits, natural stops and Glimmer effort controls passed")
