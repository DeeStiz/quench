"""The tokenizer and the chat prompts of a GGUF model against the same model's
MLX folder, through Quench's own tokenizer_cli and chat_cli (CPU only).

    $PY tests/gguf_chat_test.py GGUF_FOLDER MLX_FOLDER
"""
import json
from pathlib import Path
import random
import subprocess
import sys

FOLDERS = sys.argv[1:3]


def both(tool, rows):
    """Runs the rows in both folders at the same time. The lines have to be equal."""
    text = "".join(json.dumps(row) + "\n" for row in rows).encode()
    runs = [subprocess.Popen(["build/" + tool, folder], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE) for folder in FOLDERS]
    lines = []
    for run in runs:
        out, error = run.communicate(text)
        assert run.returncode == 0, error.decode()
        lines.append(out.split(b"\n")[:-1])
    assert len(lines[0]) == len(lines[1]) == len(rows)
    for row, ours, reference in zip(rows, *lines, strict=True):
        assert ours == reference, (row, ours[:300], reference[:300])
    return lines[0]


rng = random.Random(42)
sources = [Path(name).read_text() for name in ("src/adapter.c", "README.md", "docs/google-models.md")]
texts = ["", "  \n\t café 👩🏻‍🔬", "€\u0301中▁文", "🫠\U0010ffff", "a" * 16385, "    ", "\x00hello",
         "<bos><|turn>user\n1 + 2   3 <turn|>\n<eos><pad><unk>", "I've, you'll, they'd; 123456 3.14 0xDEAD",
         "<|message_user|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>",
         "日本語 한국어 العربية Привет мир\r\n\r\n", *sources]
texts += ["".join(rng.choices("abcdef12345678 !'\r\n  北🍦العربية_\u0301é<|>", k=180)) for _ in range(256)]
texts += [source[at:at + 200] for source in sources for at in range(0, len(source), 997)]
rows = [dict(text=text, special=special) for text in texts for special in (True, False)]
ids = [json.loads(line) for line in both("tokenizer_cli", rows)]
both("tokenizer_cli", [dict(decode=row) for row in ids])
pieces = range(0, 262144 if "gemma" in FOLDERS[0].lower() else 200058, 7)
both("tokenizer_cli", [dict(decode=[i]) for i in pieces])

query = dict(role="user", content="  What is 2+2? Reply with only the number. ")
answer = dict(role="assistant", content="4!")
tools = [dict(type="function", function=dict(
    name="weather", description="Find weather", parameters=dict(
        type="object", required=["city"], properties=dict(
            city=dict(type="string", description="Town"), days=dict(type="integer"),
            units=dict(type="string", enum=["F", "C"])))))]
call = dict(role="assistant", content="", tool_calls=[dict(
    id="a", type="function", function=dict(name="weather", arguments=dict(city="Paris", days=2)))])
result = dict(role="tool", tool_call_id="a", content="Sunny")
late = dict(role="system", content="Reply in French.")
thought = dict(role="assistant", content="4", reasoning_content="Two and two.")
chats = [[query], [dict(role="system", content=" Brief. "), query], [query, answer, query],
         [query, thought, query], [query, late], [query, answer, late, query]]
cases = [dict(messages=chat, enable_thinking=thinking, add_generation_prompt=prompt)
         for chat in chats for thinking in (True, False) for prompt in (True, False)]
cases += [dict(messages=chat, tools=tools, enable_thinking=thinking, add_generation_prompt=True)
          for chat in ([query], [query, call, result], [query, call, result, answer, query],
                       [query, call, result, late]) for thinking in (True, False)]
answers = both("chat_cli", cases)
rendered = sum("ids" in json.loads(line) for line in answers)
assert rendered >= len(cases) / 2, answers
print(f"{len(rows)} texts, {len(pieces)} tokens and {rendered} of {len(cases)} prompts are the same")
