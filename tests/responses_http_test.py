"""POST /v1/responses through the real HTTP path, with no model and no GPU.

    make responses-http-test
    python3.15 tests/responses_http_test.py build/quench-server-stub

AGENT has the shape of the Codex CLI's request (0.179). All text is made up.
"""
import base64
import http.client
import json
import os
import sys
import tempfile
from pathlib import Path

import server_queue_http_test as helper
from chat_grammar_test import write_tokenizer
from json_grammar_test import valid

SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 40}, "ok": {"type": "boolean"}},
          "required": ["city", "ok"], "additionalProperties": False}


def function(name, **more):
    return {"type": "function", "name": name, "description": f"The tool {name}.", "strict": False,
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string", "maxLength": 20}},
                           "required": ["cmd"], "additionalProperties": False}, **more}


def message(role, *texts):
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "id": "msg_1", "role": role, "content": [{"type": kind, "text": t} for t in texts]}


AGENT = {
    "model": "stub", "stream": True,
    "input": [message("developer", "You edit code."), message("developer", "Rules.", "Skills."),
              message("user", "<environment>/work</environment>"), message("user", "Read notes.txt")],
    "tools": [function("run"),
              {"type": "namespace", "name": "goals", "description": "Tools for goals.", "tools": [function("get")]},
              {"type": "web_search", "external_web_access": False}],
    "tool_choice": "auto", "parallel_tool_calls": True, "reasoning": {"summary": "auto"}, "store": False,
    "include": ["reasoning.encrypted_content"], "prompt_cache_key": "k", "client_metadata": {"turn": "1"},
}


def post(port, body, path="/v1/responses"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode()
    conn.close()
    return resp.status, raw


def events(raw):
    out = []
    for block in raw.split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if lines:
            event = json.loads(lines[1].removeprefix("data: "))
            assert lines[0] == "event: " + event["type"], lines
            out.append(event)
    return out


def kinds(items):
    return [i["type"] for i in items]


def main(binary):
    failed = 0

    def check(name, ok, got=""):
        nonlocal failed
        failed += not ok
        print(("ok  " if ok else "FAIL"), name, "" if ok else str(got)[:1500])

    with tempfile.TemporaryDirectory() as tmp:
        model, script, prompts = Path(tmp) / "model", Path(tmp) / "script", Path(tmp) / "prompts"
        model.mkdir()
        helper.write_model(model, "qwen4_text")
        write_tokenizer(model, "qwen4")
        added = json.loads((model / "tokenizer_config.json").read_text())["added_tokens_decoder"]
        specials = {t["content"]: int(i) for i, t in added.items()}
        pieces = [base64.b64decode(line.split()[0]) for line in (model / "tiktoken.model").read_text().splitlines()]
        pieces = {**dict(enumerate(pieces)), **{i: text.encode() for text, i in specials.items()}}

        def ids(text):
            out = []
            while text:
                special = next((s for s in specials if text.startswith(s)), None)
                out += [specials[special]] if special else [text.encode()[0]]
                text = text[len(special):] if special else text[1:]
            return ",".join(map(str, out))

        def shown(line):
            return b"".join(pieces[int(i)] for i in line.split(",")).decode()

        def call(name, cmd):
            return f"<tool_call>\n<function={name}>\n<parameter=cmd>\n{cmd}\n</parameter>\n</function>\n</tool_call>"

        first = "I look.</think>One moment." + call("run", "cat notes.txt") + call("goals__get", "now") + "<|im_end|>"
        answer = "Easy.</think>Buy milk.<|im_end|>"
        os.environ.update(QUENCH_STUB_SCRIPT=str(script), QUENCH_STUB_PROMPTS=str(prompts))

        def run(*turns):
            """Starts a server that says turns, and yields the port."""
            script.write_text("".join(ids(t) + "\n" for t in turns))
            prompts.unlink(missing_ok=True)
            return helper.Server(binary, model, token_ms=1)

        with run(first, answer, answer) as srv:
            st, raw = post(srv.port, AGENT)
            check("stream 200", st == 200, raw)
            got = events(raw)
            whole = got[-1].get("response", {})
            check("first and last event", got[0]["type"] == "response.created" and got[-1]["type"] == "response.completed", kinds(got))
            check("numbered events", [e["sequence_number"] for e in got] == list(range(len(got))))
            items = [e["item"] for e in got if e["type"] == "response.output_item.done"]
            check("items", kinds(items) == ["reasoning", "message", "function_call", "function_call"], items)
            check("the last event repeats them", whole.get("output") == items, whole)
            check("text", items[1]["content"][0]["text"] == "One moment." == "".join(
                e["delta"] for e in got if e["type"] == "response.output_text.delta"), items[1])
            check("reasoning", items[0]["content"][0]["text"] == "I look." and items[0]["encrypted_content"], items[0])
            check("calls", [(i["name"], i.get("namespace"), json.loads(i["arguments"])) for i in items[2:]]
                  == [("run", None, {"cmd": "cat notes.txt"}), ("get", "goals", {"cmd": "now"})], items[2:])
            usage = whole["usage"]
            check("usage", usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
                  and usage["output_tokens_details"]["reasoning_tokens"] > 0, usage)

            # Codex sends back only the encrypted form of the reasoning.
            sent = [{k: v for k, v in i.items() if (i["type"], k) != ("reasoning", "content")} for i in items]
            results = [{"type": "function_call_output", "call_id": i["call_id"], "output": "milk"} for i in items[2:]]
            st, raw = post(srv.port, {**AGENT, "input": AGENT["input"] + sent + results})
            check("next turn", st == 200 and events(raw)[-1]["response"]["output"][1]["content"][0]["text"] == "Buy milk.", raw)
            st, raw = post(srv.port, {**AGENT, "stream": False, "input": AGENT["input"] + sent + results + [
                message("assistant", "Buy milk."), message("developer", "Be brief."), message("user", "Thanks")]})
            plain = json.loads(raw)
            check("without a stream", st == 200 and plain["status"] == "completed"
                  and kinds(plain["output"]) == ["reasoning", "message"], raw)
        one, two, three = map(shown, prompts.read_text().splitlines())
        check("instructions first", "You edit code.\n\nRules.\n\nSkills.<|im_end|>" in one, one)
        check("user messages", one.endswith("</environment><|im_end|>\n<|im_start|>user\nRead notes.txt<|im_end|>\n"
                                            "<|im_start|>assistant\n<think>"), one)
        check("tools", '"goals__get"' in one and "Tools for goals." in one and "web_search" not in one, one)
        check("the next prompt continues the first", two.startswith(one + first), two)
        check("a later instruction keeps its place", "Buy milk.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"
              "<|im_start|>user\nThanks<|im_end|>" in three, three)

        with run("x</think>Hi", *["no form at all"] * 3) as srv:
            st, raw = post(srv.port, {"model": "stub", "input": "Hi", "stream": True, "max_output_tokens": 6})
            last = events(raw)[-1]
            check("cut off", st == 200 and last["type"] == "response.incomplete"
                  and last["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
                  and last["response"]["output"][-1]["status"] == "incomplete"
                  and "encrypted_content" not in last["response"]["output"][0], raw)
            form = {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": SCHEMA}}
            st, raw = post(srv.port, {"model": "stub", "input": "Hi", "text": form, "max_output_tokens": 400})
            text = json.loads(raw)["output"][-1]["content"][0]["text"] if st == 200 else ""
            check("a schema", st == 200 and valid(SCHEMA, json.loads(text), SCHEMA), raw)
            st, err = post(srv.port, {"model": "stub", "input": "Hi", "quench_schema_prompt": True})
            check("asking to show an absent schema", st == 400 and
                  "quench_schema_prompt" in json.loads(err)["error"]["message"], err)
            st, raw = post(srv.port, {"model": "stub", "input": "Hi", "tools": AGENT["tools"], "max_output_tokens": 400,
                                      "tool_choice": {"type": "function", "namespace": "goals", "name": "get"}})
            output = json.loads(raw).get("output", [])
            check("a required call", st == 200 and [(i["namespace"], i["name"]) for i in output
                  if i["type"] == "function_call"] == [("goals", "get")], raw)
            odd = {"format": {"type": "json_schema", "name": "a", "schema": {"type": "object", "properties": {"a": {"not": {}}}}}}
            for name, body, part, code in [
                ("a field", {"previous_response_id": "resp_1"}, "previous_response_id", None),
                ("an item", {"input": [{"type": "computer_call"}]}, "input[0]", None),
                ("a tool", {"tools": [{"type": "custom", "name": "p"}]}, "tools[0]", None),
                ("a schema's keyword", {"text": odd}, "text.format", None),
                ("a long prompt", {"input": "x " * 9000}, "tokens", "context_length_exceeded"),
            ]:
                for stream in (False, True):
                    st, raw = post(srv.port, {"model": "stub", "input": "Hi", "stream": stream, **body})
                    error = json.loads(raw)["error"] if raw.startswith("{") else {}
                    check(f"refuses {name}, stream={stream}", st == 400 and part in error.get("message", "")
                          and error.get("code") == code, f"{st} {raw}")
            st, raw = post(srv.port, [])
            check("refuses an array", st == 400, raw)
        del os.environ["QUENCH_STUB_SCRIPT"], os.environ["QUENCH_STUB_PROMPTS"]
    print(f"responses_http_test: {failed} failure(s)")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
