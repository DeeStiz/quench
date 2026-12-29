"""The thinking options that the model lists report (src/chat_thinking.c), held
to the prompts they stand for. Synthetic tokenizers, no model.

    make thinking-options-test
    python3.15 tests/thinking_options_test.py build/chat_cli [MODEL ...]

Every effort a model reports has to change its prompt, the reported default has
to be what a request without one gets, and every family needs a case here. The
table in docs/server-api.md has to say the same. MODELs are checked as well.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from chat_grammar_test import FAMILIES, TEMPLATE, write_tokenizer

DOC = Path(__file__).resolve().parent.parent / "docs/server-api.md"
HEAD = "| Model | Thinking | `supported_efforts` | `default_effort` |\n|---|---|---|---|\n"
NAMES = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "HIGH"]
ORDER = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
KINDS = {"levels": "Levels", "switch": "On or off", "always": "Always on", "never": "None"}

SPLITS = "{% if false %}{{ ''.split('</think>') }}{% endif %}"  # as a template that drops earlier thoughts
CLOSES = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
REFUSES = "{% if enable_thinking is false %}{{ raise_exception('no') }}{% endif %}<think>\n"
QWEN35_ON = "{% if enable_thinking is defined and enable_thinking is false %}"
QWEN35_OFF = "{% if enable_thinking is defined and enable_thinking is true %}"
QWEN38 = "Reasoning effort is set to xhigh."
CASCADE3 = "render_tool_as_user truncate_history_thinking if truncate_history_thinking is defined else False"
# (the row in the docs, the fixture, its template if not the fixture's own, the folder if its name counts)
CASES = [
    ("Qwen4", "qwen4", None, None),
    ("Qwen4-Exp", "qwen4_exp", None, None),
    ("Inkling-2", "inkling2", None, None),
    ("Qwen3.8, Sabi-Noema 1.5", "qwen3_5", QWEN38, None),
    ("Muse Glimmer 1.5", "muse_glimmer", None, None),
    ("Mistral 5 NemoChonk", "mistral5", None, None),
    ("Nemotron-H, Cascade 3", "nemotron_h", None, None),
    ("Nemotron-H, Cascade 3", "nemotron_h", CASCADE3, None),
    ("Dory2.0", "dory2", None, None),
    ("LFM3", "lfm3", None, None),
    ("Qwen3", "qwen3", TEMPLATE + CLOSES, None),
    ("Qwen3", "qwen3, prompts open <think>", None, None),
    ("GLM-4.7-Flash", "glm", None, None),
    ("GPT-OSS", "gpt_oss", None, None),
    ("Qwen3.5 4B, Ornith-1.5", "qwen3_5", QWEN35_ON, None),
    ("Qwen3.5 0.8B", "qwen3_5", QWEN35_OFF, None),
    ("Qwen3.5 0.8B", "qwen3_5", None, None),  # a checkpoint without a template
    ("Gemma 4", "gemma4", None, None),
    ("Gemma 4", "gemma4, E2B and E4B", None, None),
    ("Mistral Small 4", "mistral4", None, None),
    ("Always thinks", "mistral5", None, None),  # tekken.json without settings
    ("DeepSeek-R1-0528-Qwen3", "qwen3", TEMPLATE + SPLITS, None),
    ("DeepSeek-R1-0528-Qwen3", "qwen3", TEMPLATE + "<think>\n", None),
    ("DeepSeek-R1-0528-Qwen3", "qwen3", TEMPLATE + REFUSES, None),
    ("Llama 3, Dust", "llama", None, None),
    ("Llama 3, Dust", "qwen3", None, None),  # a Qwen3 release that doesn't think
    ("Llama 3, Dust", "qwen3_5", None, "dust-research-v1-9b"),
]


def ask(cli, root, *lines):
    text = "".join(json.dumps(line) + "\n" for line in lines)
    run = subprocess.run([cli, str(root)], input=text, text=True, capture_output=True)
    if run.returncode:
        return [{"error": run.stderr}] * len(lines)
    return [json.loads(line) for line in run.stdout.splitlines()]


def problems(cli, root):
    """What a checkpoint reports, and what is wrong with that."""
    user = [{"role": "user", "content": "Hi"}]
    asked = [{}, {"enable_thinking": True}, {"enable_thinking": False}] + [{"reasoning_effort": n} for n in NAMES]
    said, plain, on, off, *named = ask(cli, root, {"thinking": True}, *({"messages": user, **a} for a in asked))
    if "error" in said:
        return said, [said["error"]]
    wrong, prompt = [], {n: got.get("text") for n, got in zip(NAMES, named)}

    def expect(ok, what):
        if not ok:
            wrong.append(what)

    kind, reasoning = said["kind"], said["reasoning"]
    expect("error" not in plain, f"a request without settings fails: {plain}")
    plain, on, off = plain.get("text"), on.get("text"), off.get("text")
    expect((reasoning is None) == (kind == "never"), "only a model that never thinks reports nothing")
    if kind == "never":
        expect(all(p == plain for p in [on, off, *prompt.values()]), "it takes every setting and follows none")
        return said, wrong
    efforts, default = reasoning["supported_efforts"], reasoning.get("default_effort")
    expect(efforts == sorted(efforts, key=ORDER.index, reverse=True), "the highest effort comes first")
    expect(reasoning["mandatory"] == ("none" not in efforts), "mandatory means that none isn't an effort")
    expect(len(efforts) == {"always": 0, "switch": 2}.get(kind, max(3, len(efforts))), f"{efforts} isn't {kind}")
    for effort in efforts:
        expect(prompt[effort] is not None, f"{effort} is refused")
    prompts = [prompt[e] for e in efforts]
    expect(len(set(prompts)) == len(prompts), f"two of {efforts} give the same prompt")
    if efforts:
        expect(default in efforts and prompt[default] == plain, f"{default} isn't the default")
        expect(reasoning["default_enabled"] == (default != "none"), "default_enabled and default_effort differ")
        expect(all(prompt[n] in prompts for n in NAMES if n not in ("none", "off")), "another name has its own prompt")
    else:
        expect(default is None and reasoning["default_enabled"], "it can't have a default")
        expect(all(prompt[n] == plain for n in NAMES if n not in ("none", "off")), "an effort does something")
    expect(prompt["off"] == prompt["none"] == off, "none, off and enable_thinking=false differ")
    expect(reasoning["mandatory"] == (off is None), "mandatory has to mean that turning it off is refused")
    expect(on is not None and on != off and (on == plain or default == "none"), "enable_thinking=true isn't on")
    return said, wrong


def row(label, said):
    reasoning = said["reasoning"] or {}
    efforts = ", ".join(f"`{e}`" for e in reasoning.get("supported_efforts", []))
    default = reasoning.get("default_effort")
    return f"| {label} | {KINDS[said['kind']]} | {efforts} | {f'`{default}`' if default else ''} |\n".replace("|  |", "| |").replace("|  |", "| |")


def main(cli, *models):
    failed, table, families = [], {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for i, (label, fixture, template, folder) in enumerate(CASES):
            root = Path(tmp) / str(i) / (folder or "model")
            root.mkdir(parents=True)
            write_tokenizer(root, fixture)
            if label == "Mistral 5 NemoChonk":
                tekken = json.loads((root / "tekken.json").read_text())
                tekken["model_settings_builder"] = {"reasoning_effort": {
                    "type": "enum", "values": ["low", "high", "max"], "default": "high"}}
                (root / "tekken.json").write_text(json.dumps(tekken))
            if template and fixture.startswith("qwen3") and fixture != "qwen3_5":
                (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
            elif template:
                (root / "chat_template.jinja").write_text(template)
            said, wrong = problems(cli, root)
            failed += [f"{label} ({fixture}, case {i}): {w}" for w in wrong]
            if "error" in said:
                continue
            families.add(said["family"])
            if label == "Always thinks":
                failed += [] if said["kind"] == "always" else [f"{label}: {said}"]
                continue
            line = row(label, said)
            if table.setdefault(label, line) != line:
                failed.append(f"{label}: two cases of one row differ:\n{table[label]}{line}")
    known = subprocess.run([cli, "--families"], text=True, capture_output=True, check=True).stdout.split()
    failed += [f"{name} has no case in tests/thinking_options_test.py" for name in set(known) - families]
    failed += [f"the fixture {name} isn't used" for name in set(FAMILIES) - {c[1] for c in CASES}]
    table = HEAD + "".join(table.values())
    if table not in DOC.read_text():
        failed.append(f"docs/server-api.md needs this table:\n{table}")
    for model in models:
        said, wrong = problems(cli, model)
        print(f"{Path(model).name}: {said.get('kind')} {json.dumps(said.get('reasoning'))}")
        failed += [f"{model}: {w}" for w in wrong]
    print("\n".join(["FAIL " + f for f in failed]) or f"thinking options: {len(CASES) + len(models)} checkpoints ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
