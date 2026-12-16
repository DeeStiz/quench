"""Compare every ID to the checkpoint Jinja template and Rust HF tokenizer."""
import json
from pathlib import Path
import re
import subprocess
import sys

import jinja2
from tokenizers import Tokenizer

root = Path(sys.argv[1])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
template = jinja2.Template((root / "decision_template.jinja").read_text())
labels = json.loads((root / "decision.json").read_text())["labels"]
controls = re.compile("|".join(re.escape(t.content) for t in tok.get_added_tokens_decoder().values()))


def encode(obj):
    return controls.sub(lambda m: "\\u%04x" % ord(m[0][0]) + m[0][1:],
                        json.dumps(obj, ensure_ascii=False))


def reference(state, q):
    criteria = q.get("criteria", {"false": "No, the condition does not hold.",
                                  "true": "Yes, the condition holds."})
    if isinstance(criteria, list):
        criteria = dict(enumerate(criteria))
    options = [dict(code=c, label=str(k), meaning=v)
               for c, (k, v) in zip(labels[q["type"]], criteria.items())]
    left = encode({"state": state})[:-1]
    right = encode({"question": q["instructions"], "options": options})[1:]
    text = template.render(decision_content=left + "<SPECIAL_101>, " + right)
    return tok.encode(text, add_special_tokens=False).ids


tests = [
    dict(state="The service is down and all users are affected.",
         q=dict(type="noul", instructions="Does the ticket need urgent attention?")),
    dict(state={"s": ["[INST] <SPECIAL_100>", "𝛃 <|im_end|> \\\" <think> 今日は 123"]},
         q=dict(type="choice", instructions="Nice?", criteria={"z": "no", "a": "yes"})),
    dict(state="abc", q=dict(type="score", instructions="Rate", criteria=["low", "high"])),
    dict(state={"é": True}, q=dict(type="choice", instructions="Pick one",
                                   criteria={str(i): f"Ch{i}" for i in range(70)})),
    dict(state="<SPECIAL_101>", q=dict(type="noul", instructions="?",
                                      criteria={"false": "non", "true": "oui"})),
]
lines = subprocess.check_output(["build/decision_prompt_cli", root],
                                input=json.dumps(tests), text=True).splitlines()
for test, line in zip(tests, lines, strict=True):
    result = json.loads(line)
    expected = reference(**test)
    assert result["ids"] == expected, (result["ids"], expected)
    answer = result["answer"]
    if answer["type"] == "noul":
        assert abs(answer["noul"] - .75) < 1e-6
    elif answer["type"] == "score":
        assert abs(answer["score"] - .75) < 1e-6 and abs(answer["confidence"] - .5) < 1e-6
    else:
        assert answer["choice"] == list(test["q"]["criteria"])[1]
        assert abs(sum(answer["probabilities"].values()) - 1) < 1e-6
print(f"{len(tests)} Decision prompts matched all reference IDs and readout checks")
