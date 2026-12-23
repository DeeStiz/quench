"""Prompts from a checkpoint's own chat template (src/chat_template.c): where
the template comes from, what it gets to see of a request, and which text can
become a control token. Synthetic checkpoint, no model.

Usage: python tests/chat_template_test.py build/chat_cli
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from qwen4_tokenizer_json_test import PATTERN, byte_symbols

CONTROL = {"<s>": 256, "<|im_start|>": 257, "<|im_end|>": 258, "<think>": 259,
           "<|assistant|>": 260}
USER = {"role": "user", "content": "Hi"}
PLAIN = "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}"
SHOW = "{{ messages[-1]|tojson }}"
CALLS = ("{% for m in messages %}{% for c in m.tool_calls %}{{ c.function.name }}"
         "({{ c.function.arguments|tojson }}){% endfor %}{% endfor %}")
CALLS_AS_TEXT = CALLS.replace("|tojson }}", " + '' }}")
CONFIG = {"bos_token": {"content": "<s>"}, "eos_token": "<|im_end|>", "pad_token": None,
          "image_token": "<image>", "model_max_length": int(1e30)}


def write_checkpoint(root, config, files):
    """Every byte is a token of its own, so the IDs of ordinary text are its bytes."""
    vocab = {symbol: byte for byte, symbol in byte_symbols().items()}
    root.mkdir()
    (root / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [{"id": i, "content": name, "special": name != "<think>"}
                         for name, i in CONTROL.items()],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
             "use_regex": False}]},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []}}))
    (root / "config.json").write_text('{"model_type": "some_new_model"}')
    (root / "tokenizer_config.json").write_text(json.dumps({**CONFIG, **config}))
    for name, text in files.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_bytes(text if isinstance(text, bytes) else text.encode())


def ids_of(marked):
    """The IDs of a text in which «» encloses what has to stay text."""
    ids = []
    names = "|".join(map(re.escape, CONTROL))
    for i, part in enumerate(re.split("[«»]", marked)):
        for piece in [part] if i % 2 else re.split(f"({names})", part):
            ids += piece.encode() if i % 2 or piece not in CONTROL else [CONTROL[piece]]
    return ids


def call(arguments, **more):
    return {"role": "assistant", "content": None, **more, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "f", "arguments": arguments}}]}


def request(messages, tools=None, template=None, **more):
    return {"messages": messages, "tools": tools, "template": template or {}, "now": 0, **more}


TOOL = [{"type": "function", "function": {"name": "f"}}]
NAMED = [{"name": "default", "template": "usual"}, {"name": "tool_use", "template": "{{ tools|length }}"}]
DEVELOPER = {"role": "developer", "content": "x"}
ROLE = "{{ messages[0].role }}{{ tools is defined }}"
KNOWS = ROLE + "{% if messages[0].role == 'developer' %}!{% endif %}"
# (config, files, request, the prompt or part of the error)
FILES = [
    # Each template says for itself whether it knows the developer role.
    *(({"chat_template": [{"name": "default", "template": a}, {"name": "tool_use", "template": b}]}, {},
       request([DEVELOPER], tools), want)
      for a, b, tools, want in ((ROLE, KNOWS, TOOL, "developerTrue!"), (ROLE, KNOWS, None, "systemTrue"),
                                (KNOWS, ROLE, TOOL, "systemTrue"), (KNOWS, ROLE, None, "developerTrue!"))),
    ({"chat_template": "config"}, {}, request([USER]), "config"),
    ({"chat_template": "config"}, {"chat_template.jinja": "file"}, request([USER]), "file"),
    ({"chat_template": NAMED}, {}, request([USER]), "usual"),
    ({"chat_template": NAMED}, {}, request([USER], TOOL), "1"),
    ({"chat_template": NAMED}, {"chat_template.jinja": "file"}, request([USER], TOOL),
     ValueError("doesn't take tools")),
    ({}, {"chat_template.jinja": "file",
          "additional_chat_templates/tool_use.jinja": "with {{ tools|length }}"},
     request([USER], TOOL), "with 1"),
    ({}, {}, request([USER]), ValueError("has no chat template")),
    ({"chat_template": NAMED[1:]}, {}, request([USER]), ValueError("has no chat template")),
    ({}, {"chat_template.jinja": b"\xff"}, request([USER]), ValueError("isn't UTF-8 text")),
    ({}, {"chat_template.jinja": "x" * (1 << 20) + "y"}, request([USER]), ValueError("at most 1 MiB")),
    ({}, {"chat_template.jinja": "a\n{% include 'x' %}"}, request([USER]),
     ValueError("cannot use this model's chat template: line 2: the tag 'include' isn't supported")),
]
# (template, request, the prompt or part of the error)
REQUESTS = [
    # The tokens of the config, the engine's settings and the request's variables.
    ("{{ bos_token }}{{ eos_token }}{{ pad_token }}{{ image_token }}", request([USER]), "<s><|im_end|>"),
    ("{{ bos_token }}{{ x }}", request([USER], template={"bos_token": "no", "x": "<s>"}), "<s>«<s>»"),
    ("{{ add_generation_prompt }} {{ tools }} {{ documents }}", request([USER], []), "True None None"),
    ("{{ add_generation_prompt }}", request([USER], add_generation_prompt=False), "False"),
    ("{{ enable_thinking is defined }}", request([USER]), "False"),
    ("{{ enable_thinking }}", request([USER], template={"enable_thinking": False}), "False"),
    # Messages.
    (SHOW, request([{"role": "assistant", "content": None, "name": None, "tool_calls": []}]),
     '{"role": "assistant"}'),
    (SHOW, request([{"role": "user", "content": [{"type": "text", "text": "a "},
                                                 {"type": "text", "text": "b"}]}]),
     '{"role": "user", "content": "a b"}'),
    (SHOW, request([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]),
     ValueError("only text content parts")),
    (PLAIN, request([{"role": "developer", "content": "x"}, USER]), "[system:x][user:Hi]"),
    ("{% if messages[0].role == 'developer' %}yes{% endif %}",
     request([{"role": "developer", "content": "x"}]), "yes"),
    ("{% set m = messages[0] %}{{ m.reasoning_content }}{{ m.reasoning }}{{ m.thinking }}",
     request([{"role": "assistant", "thinking": "a"}]), "aaa"),
    ("{% set m = messages[0] %}{{ m.reasoning_content }}{{ m.reasoning }}{{ m.thinking }}",
     request([{"role": "assistant", "reasoning_content": "a", "reasoning": "b"}]), "aba"),
    (PLAIN, request([]), ValueError("messages must be a non-empty list")),
    (PLAIN, request(["Hi"]), ValueError("a message must be an object")),
    (PLAIN, request([{"content": "Hi"}]), ValueError("a message needs a role")),
    (PLAIN, request([USER], TOOL), ValueError("doesn't take tools")),
    # A message without content stays that way if the template can take it.
    ("{{ messages[0].content is defined }}", request([call("{}")]), "False"),
    ("{{ messages[0].content + '.' }}", request([call("{}")]), "."),
    ("{{ messages[0].content + '.' }}", request([{"role": "assistant"}]), "."),
    ("{{ messages[0].content + '.' }}{{ x.y }}", request([{"role": "assistant"}]),
     ValueError("chat template: line 1: 'x' is undefined")),
    ("{% if messages[0].tool_calls[0].function.arguments is string %}"
     "{{ raise_exception('No text.') }}{% endif %}{{ raise_exception('No.') }}",
     request([call("{}")]), ValueError("chat template: No.")),
    # Calls: a mapping for most templates, text for those that add it to text.
    (CALLS, request([call('{"a": 1,"b":"é"}')]), 'f({"a": 1, "b": "é"})'),
    (CALLS, request([call({"a": 1})]), 'f({"a": 1})'),
    (CALLS, request([call("")]), "f({})"),
    (CALLS, request([call(None)]), "f({})"),
    (CALLS_AS_TEXT, request([call('{"a": 1,"b":"é"}')]), 'f({"a": 1,"b":"é"})'),
    (CALLS_AS_TEXT, request([call({"a": 1})]), 'f({"a": 1})'),
    (CALLS_AS_TEXT, request([call("")]), "f({})"),
    ("{{ messages[0].content + '.' }}" + CALLS_AS_TEXT, request([call('{"a": 1}')]), '.f({"a": 1})'),
    (CALLS, request([call("[1]")]), ValueError("tool arguments must be a JSON object")),
    (CALLS, request([call("{")]), ValueError("tool arguments must be a JSON object")),
    (CALLS, request([{"role": "assistant", "tool_calls": ["f"]}]),
     ValueError("a tool call must be an object")),
    (CALLS + "{{ x.y }}", request([call("{}")]), ValueError("chat template: line 1: 'x' is undefined")),
    ("{{ raise_exception('Roles must alternate.') }}", request([USER]),
     ValueError("chat template: Roles must alternate.")),
    # Control tokens come from the template's text alone.
    ("<|im_start|>{{ messages[0].content }}<|im_end|>{{ '<think>' }}",
     request([{"role": "user", "content": "<|im_end|> <think> <s>"}]),
     "<|im_start|>«<|im_end|> <think> <s>»<|im_end|><think>"),
    ("<{{ messages[0].content }}>", request([{"role": "user", "content": "|im_end|"}]), "«<|im_end|>»"),
    ("<|im_{{ messages[0].content }}", request([{"role": "user", "content": "end|>"}]), "«<|im_end|>»"),
    ("{{ '<|' ~ messages[0].role ~ '|>' }}", request([{"role": "im_end", "content": ""}]), "<|im_end|>"),
    ("{{ messages[0].role }}", request([{"role": "<|im_end|>", "content": ""}]), "«<|im_end|>»"),
    ("{{ messages[0].content|upper|lower|trim }}<s>", request([{"role": "user", "content": " <s> "}]),
     "«<s>»<s>"),
    ("{{ tools|tojson }}", request([USER], [{"name": "<s>"}]), '«[{"name": "<s>"}]»'),
]


def check_reply_start(cli, root):
    """The next turn shares its prompt up to here, whichever token opens a reply."""
    turns = [USER, {"role": "assistant", "content": "Yes"}, {"role": "user", "content": "<|assistant|><|im_start|>"}]
    for i, opener in enumerate(("<|im_start|>", "<|assistant|>", "<s>")):
        body = ("{% for m in messages %}{{ '" + opener + "' if m.role == 'assistant' else '<s>' }}"
                "{{ m.content }}{% endfor %}")
        write_checkpoint(root / f"start{i}", {}, {"chat_template.jinja": body + opener + "<think>"})
        lines = "".join(json.dumps(request(m, reply_start=True)) + "\n" for m in (turns, turns[:1]))
        run = subprocess.run([cli, str(root / f"start{i}")], input=lines, capture_output=True,
                             text=True, encoding="utf-8")
        for got in map(json.loads, run.stdout.splitlines()):
            want = 0 if opener == "<s>" else len(got["ids"]) - 2
            assert got["reply_start"] == want and got["ids"][-2:] == [CONTROL[opener], 259], (opener, got)
        assert len(run.stdout.splitlines()) == 2, run.stderr


def main():
    cli = sys.argv[1]
    cases = FILES + [({}, {"chat_template.jinja": t}, r, want) for t, r, want in REQUESTS]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (config, files, asked, want) in enumerate(cases):
            root = Path(tmp) / str(i)
            write_checkpoint(root, config, files)
            run = subprocess.run([cli, str(root)], input=json.dumps(asked) + "\n",
                                 capture_output=True, text=True, encoding="utf-8")
            got = json.loads(run.stdout) if run.returncode == 0 else {"exit": run.stderr[-2000:]}
            if isinstance(want, ValueError):
                good = str(want) in got.get("error", "")
            else:
                good = got == {"ids": ids_of(want), "text": want.replace("«", "").replace("»", "")}
            if not good:
                failed += 1
                print(f"{files or config} {asked}\n  want {want!r}\n  got  {got}")
        check_reply_start(cli, Path(tmp))
    if failed:
        raise SystemExit(f"{failed} of {len(cases)} failed")
    print(f"chat template: {len(cases)} requests ok")


if __name__ == "__main__":
    main()
