"""Compare exact prompt IDs and saved requests on the scripted HTTP server."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

from server_queue_http_test import Server, chat, write_model


TEXT = "line of code...\n" * 256
MARKER = "[Unchanged since the earlier full read of this file.]"
PATH = "src/main.c"


def tool(name, doc):
    args = dict(type="object", properties=dict(z=dict(type="integer"), path=dict(type="string")))
    return dict(type="function", function=dict(name=name, description=doc, parameters=args))


def read(key, content=TEXT, *, name="read_file", args=None, **fields):
    fn = dict(name=name, arguments=args if args is not None else json.dumps(dict(path=PATH)))
    call = dict(id=key, type="function", function=fn)
    return [dict(role="assistant", content=None, tool_calls=[call]),
            {**dict(role="tool", tool_call_id=key, content=content), **fields}]


def request(*transactions, **fields):
    body = chat("Review both reads.", 32, **fields)
    for pair in transactions:
        body["messages"].extend(pair)
    return body


def cases():
    # Compare the opt-in render against a hand-authored reference on a server
    # without the option. A special token, a changed argument or a moved result
    # is a failure even if the token counts still agree.
    edit, fetch = tool("edit", "Replace a line."), tool("read_file", "Read a file.")
    a, b, c = read("a"), read("b"), read("c")
    other = read("d", args=json.dumps(dict(path="src/other.c")))
    raw = {
        "canonical": request(tools=[edit, fetch]),
        "crlf": request(tools=[tool("read_file", "Help\r\n  example  \r\n")]),
        "permuted": request(tools=[fetch, edit]),
        "duplicate": request(tools=[fetch, edit, tool("edit", "Second definition.")]),
        "mixed": request(tools=[fetch, edit["function"]]),
        "none": request(tools=[fetch, edit], tool_choice="none"),
        "both": request(a, b, tools=[fetch, edit]),
        "triple": request(a, b, c),
        "distinct_paths": request(a, other, b),
        "object": request(*(read(i, args=dict(filePath=PATH), name="read") for i in "ab")),
        "success": request(a, read("b", is_error=False, status="completed", exit_code=0)),
        "opt_out": request(a, b, quench_compact_reads=False),
        "error_text": request(*(read(i, "Error: No such file\n" + TEXT) for i in "ab")),
        "tool_error": request(*(read(i, " \n[Tool error]\n" + TEXT) for i in "ab")),
        "independent": request(b),  # no previous copy in this request
        "changed_back": request(a, read("b", TEXT[:-1] + "!"), c),
        "edited": request(a, read("b", "Applied.", name="edit"), c),
        "failed": request(a, read("b", is_error=True), c),
        "short": request(*(read(i, TEXT[:-1]) for i in "ab")),
        "binary": request(*(read(i, TEXT + "\u0001") for i in "ab")),
        "parts": request(*(read(i, [dict(type="text", text=TEXT)]) for i in "ab")),
        "reused_id": request(a, b, a),
        "unmatched": request(a, read("b", tool_call_id="wrong")),
        "changed_name": request(a, read("b", name="read")),
        "changed_args": request(a, read("b", args=dict(path=PATH))),
    }
    for k, extra in dict(status="failed", exit_code=1, truncated=True,
                         error="cannot read", name="write").items():
        raw[k] = request(a, read("b"))
        raw[k]["messages"][-1][k] = extra
    for k, args in dict(partial=dict(path=PATH, offset=0), empty=dict(path=""),
                        duplicate_keys='{"path":"a","path":"b"}', unknown=dict(id=PATH)).items():
        raw[k] = request(*(read(i, args=args) for i in "ab"))
    # Cases reuse individual calls. Replacing one reference result must
    # leave the opt-out and the other full-read controls intact.
    expected = {key: deepcopy(body) for key, body in raw.items()}
    expected["crlf"]["tools"][0]["function"]["description"] = "Help\n  example  \n"
    for key in ("permuted", "both"):
        expected[key]["tools"] = [edit, fetch]
    for key in ("both", "triple", "distinct_paths", "object", "success"):
        expected[key]["messages"][-1]["content"] = MARKER
    expected["triple"]["messages"][-3]["content"] = MARKER
    return raw, expected


def run(binary, model, root, requests, *flags):
    root.mkdir()
    script, prompts, records = root / "script", root / "prompts", root / "records"
    script.write_text("260,49,258\n" * len(requests))
    with Server(binary, model, *flags, "--record", str(records), capacity=32768, token_ms=0,
                QUENCH_STUB_SCRIPT=str(script), QUENCH_STUB_PROMPTS=str(prompts)) as server:
        for key, body in requests.items():
            st, _, data, _ = server.post("/v1/chat/completions", body)
            assert st == 200, (key, st, data)
    path, = records.glob("*.jsonl")
    turns = [row["turn"] for row in map(json.loads, path.read_text().splitlines()) if "turn" in row]
    lines = prompts.read_text().splitlines()
    for (key, body), turn, line in zip(requests.items(), turns, lines, strict=True):
        for field in ("messages", "tools", "quench_compact_reads"):
            assert (field in turn["request"]) == (field in body), (key, field)
            assert turn["request"].get(field) == body.get(field), (key, field)
        assert turn["prompt_tokens"] == line.count(",") + 1, key
    return dict(zip(requests, lines, strict=True))


def converted_replay(binary, model, root):
    # Both adapters flatten structured output. The resulting Chat Completions
    # request is indistinguishable from a raw read unless the recorder opts out.
    first = dict(role="user", content="Review the source.")
    messages, items = [first], [first]
    for key in ("a", "b"):
        call = dict(type="tool_use", id=key, name="read_file", input=dict(path=PATH))
        result = dict(type="tool_result", tool_use_id=key, content=[dict(type="text", text=TEXT)])
        messages.extend([dict(role="assistant", content=[call]), dict(role="user", content=[result])])
        items.extend([dict(type="function_call", call_id=key, name="read_file",
                           arguments=json.dumps(dict(path=PATH))),
                      dict(type="function_call_output", call_id=key,
                           output=[dict(type="input_text", text=TEXT)])])
    requests = dict(messages=dict(model="stub", messages=messages, max_tokens=32),
                    responses=dict(model="stub", input=items, max_output_tokens=32))
    script, prompts, records = root / "script", root / "prompts", root / "records"
    script.write_text("260,49,258\n" * len(requests))
    with Server(binary, model, "--stable-tool-context", "--record", str(records),
                capacity=32768, token_ms=0, QUENCH_STUB_SCRIPT=str(script),
                QUENCH_STUB_PROMPTS=str(prompts)) as server:
        st, _, _, _ = server.post("/v1/chat/completions", request(quench_compact_reads="yes"))
        assert st == 400
        for api, body in requests.items():
            st, _, data, _ = server.post("/v1/" + api, body)
            assert st == 200, (api, st, data)
    path, = records.glob("*.jsonl")
    saved = [row["turn"]["request"] for row in map(json.loads, path.read_text().splitlines()) if "turn" in row]
    replay = {}
    for api, body in zip(requests, saved, strict=True):
        assert body["quench_compact_reads"] is False
        replay[api] = body
        replay[api + "_direct"] = {k: v for k, v in body.items() if k != "quench_compact_reads"}
    actual = run(binary, model, root / "replayed", replay, "--stable-tool-context")
    for api, original in zip(requests, prompts.read_text().splitlines(), strict=True):
        assert actual[api] == original, api
        assert actual[api + "_direct"].count(",") < original.count(","), api


def main(binary):
    assert len(TEXT.encode()) == 4096
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "qwen4"
        model.mkdir()
        write_model(model, "qwen4_moe_text")
        raw, expected = cases()
        expected["original_order"] = raw["permuted"]
        expected["original_text"] = raw["triple"]
        reference = run(binary, model, root / "native", expected, "--no-stable-tool-context")
        assert reference["original_order"] != reference["permuted"]
        assert reference["original_text"] != reference["triple"]
        actual = run(binary, model, root / "stable", raw, "--stable-tool-context")
        for key, line in actual.items():
            assert line == reference[key], key
        # The option is on unless the server is told otherwise.
        assert run(binary, model, root / "default", raw) == actual
        # Description filling edits nested objects. It must stay on the projection.
        combined = run(binary, model, root / "combined", {"both": raw["both"]},
                       "--stable-tool-context", "--omlx-tool-descriptions")
        assert combined["both"] != actual["both"]
        converted_replay(binary, model, root)
        print(f"Stable tool context: {len(raw)} prompt comparisons and original records passed")


if __name__ == "__main__":
    main(sys.argv[1])
