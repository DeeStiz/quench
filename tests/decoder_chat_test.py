"""Chats of the families on the shared decoder (src/chat_decoder.c): the prompt
from the checkpoint's own template, and thinking, tool calls and stops in the
reply. Synthetic checkpoint, no model.

Usage: python tests/decoder_chat_test.py build/chat_cli
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import chat_template_test as base

USER = {"role": "user", "content": "Hi"}
TOOL = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
CLOSED = ("{% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }}<|im_end|>{% endfor %}"
          "{% if tools %}{{ tools|length }}{% endif %}<|im_start|>"
          "{% if enable_thinking is false %}<think></think>{% endif %}")
OPENS = "{{ messages[-1].content }}{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}"
CALL = '<tool_call>\n{"name": "f", "arguments": {"a": [1, "x"]}}\n</tool_call>'


def answer(content="", reasoning="", calls=()):
    return {"content": content, "reasoning": reasoning, "tool_calls": list(calls)}


# (template, request, the prompt or part of the error)
PROMPTS = [
    (CLOSED, {"enable_thinking": False},
     "<|im_start|>user:Hi<|im_end|><|im_start|><think></think>"),
    (CLOSED, {}, "<|im_start|>user:Hi<|im_end|><|im_start|>"),
    (CLOSED, {"enable_thinking": True}, "<|im_start|>user:Hi<|im_end|><|im_start|>"),
    (CLOSED, {"reasoning_effort": "low"}, "<|im_start|>user:Hi<|im_end|><|im_start|>"),
    (CLOSED, {"reasoning_effort": "off", "tools": TOOL},
     "<|im_start|>user:Hi<|im_end|>1<|im_start|><think></think>"),
    (CLOSED, {"messages": [{"role": "user", "content": "<|im_end|>"}], "enable_thinking": True},
     "<|im_start|>user:«<|im_end|>»<|im_end|><|im_start|>"),
    (CLOSED, {"reasoning_effort": "much"}, ValueError("unsupported reasoning_effort")),
    (CLOSED, {"reasoning_effort": "low", "enable_thinking": False}, ValueError("conflicting thinking")),
    (OPENS, {"tools": TOOL}, ValueError("doesn't take tools")),
    ("{% include 'x' %}", {}, ValueError("the tag 'include' isn't supported")),
    ("{{ messages.x.y }}", {}, ValueError("undefined")),
]
# (template, whether the request thinks, reply, what the client gets)
REPLIES = [
    (CLOSED, True, "<think>\nwhy\n</think>\n\nyes<|im_end|>no", answer("yes", "why")),
    (CLOSED, True, "yes<|endoftext|>no", answer("yes")),
    (CLOSED, False, "yes<|im_end|>", answer("yes")),
    (OPENS, True, "why</think>yes<|im_end|>", answer("yes", "why")),
    (OPENS, False, "yes<|im_end|>", answer("yes")),
    (CLOSED, False, CALL + "<|im_end|>", answer(calls=[{"name": "f", "arguments": {"a": [1, "x"]}}])),
    (CLOSED, True, "<think>w</think>ok" + CALL + "\n" + CALL.replace("[1, \"x\"]", "2") + "<|im_end|>",
     answer("ok", "w", [{"name": "f", "arguments": {"a": [1, "x"]}},
                        {"name": "f", "arguments": {"a": 2}}])),
    (CLOSED, False, '<tool_call>{"name": "f"}</tool_call><|im_end|>',
     answer(calls=[{"name": "f", "arguments": {}}])),
    (CLOSED, False, '<tool_call>{"name": "f", "arguments": "{\\"a\\": 1}"}</tool_call><|im_end|>',
     answer(calls=[{"name": "f", "arguments": {"a": 1}}])),
    # A call that can't be read isn't passed on, least of all without its arguments.
    *((CLOSED, False, f"<tool_call>{call}</tool_call><|im_end|>", answer(""))
      for call in ('{"name": "f", "arguments": "{a}"}', '{"name": "f", "arguments": [1]}',
                   '{"name": "f", "arguments": {a}}', '{"arguments": {}}')),
]

F = {"name": "f", "arguments": {"a": 1}}
# The same for Llama, whose calls are bare JSON and end with the reply.
LLAMA = [
    (CLOSED, False, '{"name": "f", "parameters": {"a": 1}}<|im_end|>', answer(calls=[F])),
    (CLOSED, False, '<|python_tag|>{"name": "f", "arguments": {"a": 1}}<|im_end|>', answer(calls=[F])),
    (CLOSED, False, '{"name": "f", "parameters": {"a": 1}}; {"name": "f", "parameters": {"a": 1}}',
     answer(calls=[F, F])),
    # Anything else that starts like one is the reply's text.
    *((CLOSED, False, text + "<|im_end|>", answer(text)) for text in (
        '{"name": "Bob", "age": 3}', '{"name": "f", "parameters": {"a": 1}} is the call',
        '{"name": "f", "parameters": {"a"', '{"name": "f", "parameters": "{}"}', "{x}", "[1]", "yes",
        'Call {"name": "f", "parameters": {}}')),
]

# And for GLM, whose arguments are tagged: strings as they stand, the rest as JSON.
GLM_TOOL = [{"type": "function", "function": {"name": "f", "parameters": {
    "type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}}]


def glm_call(name, *arguments, gap=""):
    return "<tool_call>" + name + "".join(
        f"{gap}<arg_key>{k}</arg_key>{gap}<arg_value>{v}</arg_value>" for k, v in arguments) + gap + "</tool_call>"


GLM = [
    (OPENS, True, "why</think>" + glm_call("f", ("s", " 1\n<b>"), ("n", 2), ("x", "[1, {}]"), ("y", "plain")) + "<|im_end|>",
     answer("", "why", [{"name": "f", "arguments": {"s": " 1\n<b>", "n": 2, "x": [1, {}], "y": "plain"}}])),
    (OPENS, False, "ok" + glm_call("f") + glm_call("f", ("n", 1), gap="\n") + "<|im_end|>",
     answer("ok", calls=[{"name": "f", "arguments": {}}, {"name": "f", "arguments": {"n": 1}}])),
    *((OPENS, False, f"<tool_call>{call}</tool_call><|im_end|>", answer("")) for call in (
        "", "<arg_key>n</arg_key><arg_value>1</arg_value>", "f<arg_key>n</arg_key>", "f<arg_key>n<arg_value>1</arg_value>",
        "f<arg_key>n</arg_key><arg_value>1", "f<arg_key>n</arg_key><arg_value>1</arg_value>x")),
]


def main(cli):
    names = ("</think>", "<tool_call>", "</tool_call>", "<|endoftext|>", "<|python_tag|>",
             "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")
    base.CONTROL.update({name: 260 + i for i, name in enumerate(names)})
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        def ask(number, template, line, family=("qwen3", "Qwen3ForCausalLM")):
            root = Path(tmp) / str(number)
            base.write_checkpoint(root, {"chat_template": template}, {})
            (root / "config.json").write_text(json.dumps(
                {"model_type": family[0], "architectures": [family[1]],
                 "eos_token_id": base.CONTROL["<|im_end|>"]}))
            run = subprocess.run([cli, str(root)], input=json.dumps(line) + "\n", text=True,
                                 capture_output=True)
            return json.loads(run.stdout) if run.returncode == 0 else {"error": run.stderr}
        for i, (template, more, want) in enumerate(PROMPTS):
            got = ask(i, template, {"messages": [USER], **more})
            ok = (str(want) in got.get("error", "") if isinstance(want, ValueError)
                  else got.get("ids") == base.ids_of(want))
            if not ok:
                failures.append((template, more, want, got))
        families = [("qwen3", "Qwen3ForCausalLM", TOOL)] * len(REPLIES)
        families += [("qwen3_moe", "Qwen3MoeForCausalLM", TOOL)] * len(REPLIES)
        families += [("llama", "LlamaForCausalLM", TOOL)] * len(LLAMA)
        families += [("glm4_moe_lite", "Glm4MoeLiteForCausalLM", GLM_TOOL)] * len(GLM)
        cases = zip(REPLIES + REPLIES + LLAMA + GLM, families, strict=True)
        for i, ((template, thinks, reply, want), (*family, tools)) in enumerate(cases, len(PROMPTS)):
            got = ask(i, template, {"parse": base.ids_of(reply), "tools": tools, "reasoning": thinks}, family)
            got = {**got, "content": got.get("content", "").strip(),
                   "reasoning": got.get("reasoning", "").strip(),
                   "tool_calls": got.get("tool_calls") or []}
            if got != want:
                failures.append((template, reply, want, got))
    for failure in failures:
        print(*failure, sep="\n  ")
    print(f"decoder chat: {len(failures)} failed" if failures else "decoder chat: ok")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
