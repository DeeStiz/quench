"""Compare Qwen3.5 / Qwen3.8 rendering and tool calls against Jinja and BPE."""
import json
from pathlib import Path
import subprocess
import sys

from jinja2 import Environment
from tokenizers import Tokenizer

model = Path(sys.argv[1])
tpl_text = (model / "chat_template.jinja").read_text()
is_qwen38 = "Reasoning effort is set to xhigh." in tpl_text
# Match Transformers' tojson filter, including key order and literal Unicode.
env = Environment()
env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
template = env.from_string(tpl_text)
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))

user = dict(role="user", content="  What's 2 + 2?  ")
history = [dict(role="system", content="  Be concise. "), user,
           dict(role="assistant", content="<think>one step</think>\n\n4")]
follow = dict(role="user", content=[dict(type="text", text="再来！")])
weather_tool = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Fetch weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
            },
            "required": ["city"],
        },
    },
}]
tool_history = [
    dict(role="system", content="Use tools when helpful."),
    dict(role="user", content="Weather in Paris and Lyon?"),
    dict(
        role="assistant",
        reasoning_content="Need two lookups.",
        content="",
        tool_calls=[
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2, "metric": True}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lyon", "days": 1, "metric": False}}},
        ],
    ),
    dict(role="tool", content='{"temp": 21}'),
    dict(role="tool", content='{"temp": 24}'),
]

cases = [dict(messages=messages, **kwargs)
         for messages in ([user], history, history + [follow],
                          [user, dict(role="assistant", reasoning_content=" math ", content="4")])
         for kwargs in ({}, {"enable_thinking": True}, {"enable_thinking": False},
                        {"add_generation_prompt": False})]
cases.extend([
    dict(messages=tool_history, tools=weather_tool, enable_thinking=True),
    dict(messages=tool_history, tools=weather_tool, enable_thinking=False),
    dict(messages=[user], tools=weather_tool, enable_thinking=False),
    dict(messages=tool_history + [dict(role="assistant", reasoning_content="done", content="Warm."), dict(role="user", content="Thanks!")],
         tools=weather_tool, enable_thinking=False, preserve_thinking=False),
])
if is_qwen38:
    cases.extend([
        dict(messages=[user], enable_thinking=True, reasoning_effort="low"),
        dict(messages=[user], enable_thinking=True, reasoning_effort="medium"),
        dict(messages=[user], enable_thinking=True, reasoning_effort="xhigh"),
        dict(messages=tool_history + [dict(role="assistant", reasoning_content="done", content="Warm."), dict(role="user", content="Thanks!")],
             tools=weather_tool, enable_thinking=True, reasoning_effort="low", preserve_thinking=True),
    ])

bad = [dict(messages=[dict(role="user", content="one\0two")]),
       dict(messages=[]), dict(messages=[user, history[0]]),
       dict(messages=[user], tools=[{"type": "function"}]),
       dict(messages=[user, dict(role="assistant", tool_calls=[{}])]),
       dict(messages=[user, dict(role="assistant", tool_calls=[{"function": {"name": "f", "arguments": "not-json"}}])]),
       dict(messages=[dict(role="user", content=[dict(type="image")])])]

payload = "".join(json.dumps(c) + "\n" for c in cases + bad)
rows = subprocess.check_output(["build/chat_cli", model], input=payload, text=True)
for i, (case, line) in enumerate(zip(cases + bad, rows.splitlines(), strict=True)):
    got = json.loads(line)
    if i >= len(cases):
        assert got.get("error"), f"expected error for case {i}: {case} got {got}"
        continue
    jinja_case = dict(case)
    if not is_qwen38:
        jinja_case.pop("preserve_thinking", None)
    text = template.render(**({"add_generation_prompt": True} | jinja_case))
    assert got.get("text") == text, f"case {i} mismatch:\nGOT: {got.get('text')!r}\nEXP: {text!r}"
    assert got["ids"] == tokenizer.encode(text, add_special_tokens=False).ids, (i, got)

# Streaming XML tool-call parsing round-trip check
sample_call = '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call><|im_end|>'
call_ids = tokenizer.encode(sample_call, add_special_tokens=False).ids
parse_req = json.dumps({"parse": call_ids, "tools": weather_tool, "reasoning": False}) + "\n"
parsed = json.loads(subprocess.check_output(["build/chat_cli", model], input=parse_req, text=True))
assert parsed["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "metric": True}}], parsed
print(f"Qwen3.5/3.8 chat ({'3.8' if is_qwen38 else '3.5'}): {len(cases)} templates and ID arrays, {len(bad)} errors, XML parse OK")
