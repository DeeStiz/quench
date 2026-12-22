"""LFM3 chat rendering and tokenization against the checkpoint's own Jinja
template and tokenizer.json, and the reply parser.

Usage: python tests/lfm3_chat_test.py MODEL build/chat_cli
"""
import json
import subprocess
import sys

import jinja2
from tokenizers import Tokenizer

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Weather for a city, e.g. \"Zürich\" <now>",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer", "default": 3}},
            "required": ["city"]}}},
    {"type": "function", "function": {"name": "ping", "description": "", "parameters": {}}},
    {"type": "function", "function": {"name": "later", "defer_loading": True, "parameters": {}}},
]


def call(name, arguments, ident="c1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def cases():
    user = {"role": "user", "content": "  Hello there!\n"}
    yield {"messages": [user]}
    yield {"messages": [user], "enable_thinking": False}
    yield {"messages": [{"role": "system", "content": " Be brief. \n"}, user]}
    yield {"messages": [{"role": "system", "content": ""}, user], "tools": TOOLS}
    yield {"messages": [{"role": "system", "content": "Use tools."}, user], "tools": TOOLS}
    yield {"messages": [user], "tools": TOOLS, "add_generation_prompt": False}
    chat = [
        user,
        {"role": "assistant", "reasoning_content": "They greet me.", "content": "Hi. "},
        {"role": "user", "content": [{"type": "text", "text": "What is in "},
                                     {"type": "image"}, {"type": "text", "text": "?"}]},
        {"role": "assistant", "content": "<think>a cat</think>\n\nA cat."},
        {"role": "system", "content": "Now in French."},
        {"role": "user", "content": "Et 12345678 + 3.14?\t日本語 🎉"},
    ]
    for keep in (True, False):
        yield {"messages": chat, "preserve_thinking": keep}
    tools = [
        user,
        {"role": "assistant", "reasoning_content": "Look it up.", "content": "Checking.",
         "tool_calls": [call("get_weather", {"city": "Zürich", "days": 2, "now": True,
                                             "none": None, "list": [1, "two", {"k": 1.5}]}),
                        call("ping", {}, "c2")]},
        {"role": "tool", "tool_call_id": "c1", "content": "part one"},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "part"},
                                                           {"type": "text", "text": "two"}]},
        {"role": "tool", "tool_call_id": "c2", "content": ""},
        {"role": "tool", "tool_call_id": "c3",
         "content": "<tool_response>\nraw\n</tool_response>"},
    ]
    for keep in (True, False):
        yield {"messages": tools, "tools": TOOLS, "preserve_thinking": keep}
        yield {"messages": tools + [{"role": "assistant", "content": "Done."}, user],
               "tools": TOOLS, "preserve_thinking": keep}


def expected(template, case):
    return template.render(
        messages=case["messages"], tools=case.get("tools"),
        add_generation_prompt=case.get("add_generation_prompt", True),
        enable_thinking=case.get("enable_thinking", True),
        preserve_thinking=case.get("preserve_thinking", True),
        bos_token="<|startoftext|>", eos_token="<|im_end|>")


def main():
    model, cli = sys.argv[1:3]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do"])

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    class Generation(jinja2.ext.Extension):
        """transformers' {% generation %} marks reply text and prints it as is."""
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    env.add_extension(Generation)
    env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(open(f"{model}/chat_template.jinja").read())
    tokenizer = Tokenizer.from_file(f"{model}/tokenizer.json")

    requests = list(cases())
    # Quench also takes the OpenAI form, arguments as JSON text.
    text_form = json.loads(json.dumps(requests))
    for r in text_form:
        for m in r["messages"]:
            for c in m.get("tool_calls", []):
                c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
    reply = ("Look it up.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\n"
             "Zürich\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
             "<|im_end|>")
    parse = {"parse": tokenizer.encode(reply, add_special_tokens=False).ids, "tools": TOOLS,
             "reasoning": True}
    bad = {"messages": [{"role": "robot", "content": "x"}]}
    lines = [json.dumps(r) for r in requests + text_form + [parse, bad]]
    run = subprocess.run([cli, model], input="\n".join(lines) + "\n", text=True,
                         capture_output=True, check=True)
    got = [json.loads(x) for x in run.stdout.splitlines()]
    assert len(got) == len(lines), run.stderr
    for i, case in enumerate(requests + text_form):
        want = expected(template, requests[i % len(requests)])
        assert got[i].get("text") == want, f"case {i}\n{got[i]}\n{want!r}"
        assert got[i]["ids"] == tokenizer.encode(want, add_special_tokens=False).ids, f"case {i}"
    parsed = got[-2]
    assert parsed["reasoning"] == "Look it up.", parsed
    assert parsed["content"] == "Checking.", parsed
    (one,) = parsed["tool_calls"]
    text = json.dumps(one, ensure_ascii=False)
    assert "get_weather" in text and "Zürich" in text, parsed
    assert "error" in got[-1], got[-1]
    print(f"lfm3 chat: {len(requests)} conversations match the template: ok")


main()
