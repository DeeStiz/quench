"""Compare text-only rendering against the installed Qwen3.5 Jinja and BPE."""
import json
from pathlib import Path
import subprocess
import sys

from jinja2 import Template
from tokenizers import Tokenizer

model = Path(sys.argv[1])
template = Template((model / "chat_template.jinja").read_text())
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
user = dict(role="user", content="  What's 2 + 2?  ")
history = [dict(role="system", content="  Be concise. "), user,
           dict(role="assistant", content="<think>one step</think>\n\n4")]
follow = dict(role="user", content=[dict(type="text", text="再来！")])
cases = [dict(messages=messages, **kwargs)
         for messages in ([user], history, history + [follow],
                          [user, dict(role="assistant", reasoning_content=" math ", content="4")])
         for kwargs in ({}, {"enable_thinking": True}, {"enable_thinking": False},
                        {"add_generation_prompt": False})]
bad = [dict(messages=[dict(role="user", content="one\0two")]),
       dict(messages=[]), dict(messages=[user, history[0]]),
       dict(messages=[user], tools=[{"type": "function"}]),
       dict(messages=[user, dict(role="assistant", tool_calls=[{}])]),
       dict(messages=[dict(role="user", content=[dict(type="image")])])]
payload = "".join(json.dumps(c) + "\n" for c in cases + bad)
rows = subprocess.check_output(["build/chat_cli", model], input=payload, text=True)
for i, (case, line) in enumerate(zip(cases + bad, rows.splitlines(), strict=True)):
    got = json.loads(line)
    if i >= len(cases):
        assert got.get("error"), got
        continue
    text = template.render(**({"add_generation_prompt": True} | case))
    assert got.get("text") == text, (got, text)
    assert got["ids"] == tokenizer.encode(text, add_special_tokens=False).ids, got
print(f"Qwen3.5 chat: {len(cases)} templates and ID arrays, {len(bad)} errors")
