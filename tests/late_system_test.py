"""Where each chat format puts a system message that isn't the first message
(src/chat_late_system.c, for /v1/messages and /v1/responses). Synthetic tokenizers, no model.
make gemma4-chat-test compares Gemma 4's with its own template.

    make late-system-test
    python3.15 tests/late_system_test.py build/chat_cli
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from chat_grammar_test import FAMILIES, write_tokenizer

TOP, LATER, MORE = ({"role": "system", "content": text} for text in ("Top.", "Later.", "More."))
ASK, NEXT = ({"role": "user", "content": text} for text in ("Ask", "Next"))
PARTS = {"role": "user", "content": [{"type": "text", "text": "One"}, {"type": "text", "text": "Ask"}]}
DONE = {"role": "assistant", "content": "Done"}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "abcdefghi", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}
RESULT = {"role": "tool", "tool_call_id": "abcdefghi", "name": "look", "content": "Found"}
TOOLS = [{"type": "function", "function": {"name": "look", "description": "d", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]

CHATML = "<|im_end|>\n<|im_start|>system\n{}<|im_end|>\n"
GEMMA = "<turn|>\n<|turn>system\n{}<turn|>\n"
# How a format writes it in its place. The others take one only at the start.
IN_PLACE = {
    "qwen4": CHATML, "qwen4_exp": CHATML, "nemotron_h": CHATML, "dory2": CHATML, "lfm3": CHATML,
    "qwen3": CHATML,
    "qwen3, prompts open <think>": CHATML,
    "llama": "<|eot_id|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>",
    "glm": "<|system|>{}",
    "muse_glimmer": "<|eot|><|start|>system<|message|>{}<|eot|>",
    "inkling2": "<|end_message|><|message_system|><|content_text|>{}<|end_message|>",
    "mistral5": "[/INST][SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]",
    "mistral4": "[/INST][SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]",
    "gemma4": GEMMA, "gemma4, E2B and E4B": GEMMA,
}
REMINDER = "<system-reminder>\n{}\n</system-reminder>"
LOOP = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
TEMPLATES = {  # a checkpoint's own template that can't, and how it fails
    "refuses it": "{% for m in messages %}{% if m.role == 'system' and not loop.first %}"
                  "{{ raise_exception('System message must be at the beginning.') }}{% endif %}{% endfor %}" + LOOP,
    "drops it": LOOP.replace("[{{", "{% if m.role != 'system' or loop.first %}[{{").replace(
        "content }}", "content }}{% endif %}"),
    "moves it up": "{% for m in messages if m.role == 'system' %}[system]{{ m.content }}{% endfor %}"
                   "{% for m in messages if m.role != 'system' %}[{{ m.role }}]{{ m.content }}{% endfor %}",
    "calls it a user's": LOOP.replace("{{ m.role }}", "{{ 'user' if m.role == 'system' and not loop.first else m.role }}"),
}


def main(cli):
    failed = 0

    def check(name, ok, got):
        nonlocal failed
        failed += not ok
        if not ok:
            print("FAIL", name, "\n    ", repr(got))

    def render(root, *messages, tools=None):
        line = json.dumps({"messages": messages, "tools": tools, "place_system": True,
                           "reasoning_effort": "high"})
        run = subprocess.run([cli, str(root)], input=line + "\n", text=True, capture_output=True)
        got = json.loads(run.stdout) if run.returncode == 0 else {"error": run.stderr}
        return got.get("text", "error: " + got.get("error", ""))

    with tempfile.TemporaryDirectory() as tmp:
        assert set(IN_PLACE) | {"qwen3_5", "gpt_oss"} == set(FAMILIES), "a new family needs its line in IN_PLACE"
        for i, family in enumerate(FAMILIES):
            root = Path(tmp) / str(i)
            root.mkdir()
            write_tokenizer(root, family)
            place = IN_PLACE.get(family)
            later, more = (place.format(t) if place else "\n\n" + REMINDER.format(t) for t in ("Later.", "More."))
            text = render(root, TOP, ASK, LATER)
            check(f"{family}: after a user turn", "Ask" + later in text and text.count("Later.") == 1, text)
            text = render(root, TOP, PARTS, LATER, DONE, NEXT)
            check(f"{family}: with an answer after it",
                  "Ask" + later in text and text.index("Later.") < text.index("Done") < text.index("Next"), text)
            text = render(root, ASK, LATER, MORE)
            check(f"{family}: two of them", 0 < text.find("Later.") < text.find("More.")
                  and (place is not None) == ("system-reminder" not in text), text)
            text = render(root, TOP, ASK, CALL, RESULT, LATER, tools=TOOLS)
            # Mistral takes a user turn after a tool result, but no system message.
            reminds = place is None or family in ("mistral5", "mistral4")
            if family == "gpt_oss":
                check(f"{family}: tools refused", text.startswith("error: GPT-OSS does not support tools"), text)
            else:
                check(f"{family}: after a tool result", 0 < text.find("Found") < text.find("Later.")
                      and (REMINDER.format("Later.") in text) == reminds, text)
            text = render(root, TOP, ASK, DONE, LATER, NEXT)
            check(f"{family}: after an answer", 0 < text.find("Done") < text.find("Later.") < text.find("Next")
                  and (REMINDER.format("Later.") in text) == reminds, text)
            text = render(root, TOP, ASK)
            check(f"{family}: none", "Top." in text and "system-reminder" not in text, text)
        for name, template in TEMPLATES.items():
            root = Path(tmp) / name
            root.mkdir()
            write_tokenizer(root, "qwen3")
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
            text = render(root, TOP, ASK, LATER, DONE, NEXT)
            check(f"a template that {name}",
                  text == "[system]Top.[user]Ask\n\n" + REMINDER.format("Later.") + "[assistant]Done[user]Next", text)
    print(f"late system messages: {failed} failed" if failed else "late system messages: ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
