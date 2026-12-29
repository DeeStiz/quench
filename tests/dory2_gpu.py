"""Dory2.0 on the GPU against the float32 CPU reference, and its state against itself.

    python3.15 tests/dory2_gpu.py prepare MODEL WORK     prompts, no GPU
    python3.15 tests/dory2_gpu.py run MODEL WORK         every reply, needs the GPU
    python3.15 tests/dory2_gpu.py compare MODEL WORK [CASE ...]   on the CPU, no GPU

`run` keeps the GPU for a minute or two: it writes the replies, the scores behind
each output ID and the residual stream of one prompt to WORK. `compare` then runs
tests/dory2_reference.py over each prompt with its reply. Replies that were drafted, split,
reused, parked or resumed should equal the plain one. Kernels differ with the number
of rows, so a reply may leave it only where the reference puts the two IDs within
MARGIN of each other. Needs the tokenizers package for `prepare`.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import dory2_reference as reference  # noqa: E402

BUILD = ROOT / "build"
EOS, VOCAB, MARGIN = 11, 131072, 0.5
TOKENS = {"short": 8, "math": 64, "code": 64, "long": 24, "edit": 160}


def prepare(model, work):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model}/tokenizer.json")
    source = (ROOT / "src/scratch_pool.c").read_text()
    guide = (ROOT / "docs/lfm3.md").read_text()

    def chat(text, think=False):
        return tok.encode(f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
                          f"<|im_start|>assistant\n<think>{chr(10) if think else '</think>'}",
                          add_special_tokens=False).ids
    cases = {
        "short": tok.encode("The capital of France is", add_special_tokens=False).ids,
        "math": chat("A train covers 287 km in 3 hours and 25 minutes. What is its average speed?", True),
        "code": chat("Write a Python class for an LRU cache with get and put."),
        "long": chat(f"{guide[:2400]}\n\nWhat is this text about? Answer in one sentence."),
        "edit": chat(f"Repeat this file, renaming scratch to temp:\n\n{source[:1500]}"),
    }
    follow = tok.encode("<|im_end|>\n<|im_start|>user\nSay in one sentence what it does.<|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
    work.mkdir(parents=True, exist_ok=True)
    (work / "cases.json").write_text(json.dumps({"cases": cases, "follow": follow}))
    for name, ids in cases.items():
        print(name, len(ids), "IDs")
    for path in ("stream_cli", "dory2_probe", "stages.metallib"):
        assert (BUILD / path).exists(), f"build/{path} is missing"


class Engine:
    def __init__(self, model, **options):
        self.p = subprocess.Popen([BUILD / "stream_cli"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        opened = self.send(open={"model": model, "metallib": str(BUILD / "stages.metallib"),
                                 "capacity": 8192, "chunk": 2048, "copy_gram": 0, **options})
        if not opened["opened"]:
            sys.exit("engine did not open")

    def send(self, **command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        reply = json.loads(line) if line else {"error": "the engine stopped"}
        if "error" in reply:
            sys.exit(f"{list(command)}: {reply['error']}")
        return reply

    def reply(self, ids, tokens, **more):
        return self.send(ids=ids, max_tokens=tokens, stops=[EOS], **more)

    def close(self):
        self.send(close=True)
        self.p.stdin.close()
        assert self.p.wait() == 0


def run(model, work):
    given = json.loads((work / "cases.json").read_text())
    cases, follow, began, replies = given["cases"], given["follow"], time.time(), []

    def note(label, case, prompt, reply, out=None):
        """A reply to hold to the plain one of the same prompt."""
        out = reply["out"] if out is None else out
        replies.append({"label": label, "case": case, "prompt": prompt, "out": out, "reused": reply["reused"]})
        rate = (reply["generated"] - 1) / reply["decode_s"] if reply["decode_s"] else 0
        print(f"{time.time() - began:5.1f} s {label} {case}: {len(prompt)} + {len(out)} IDs, "
              f"first after {reply['first_id_s'] * 1e3:.0f} ms, {rate:.0f} IDs/s, reused {reply['reused']}, "
              f"accepted {reply['accepted']}/{reply['proposed']}", flush=True)
        (work / "replies.json").write_text(json.dumps(replies))
        return out

    probe = subprocess.run([BUILD / "dory2_probe", model, BUILD / "stages.metallib", work / "residual.bin"],
                           input=" ".join(map(str, cases["code"])), text=True)
    print("probe exit", probe.returncode, flush=True)

    plain = Engine(model)
    for name, ids in cases.items():
        dump = {"dump": str(work / f"{name}.logits")}
        note("plain", name, ids, plain.reply(ids, TOKENS[name], **dump))
    speed = (cases["long"] * 8)[:4096]
    note("speed", "speed", speed, plain.reply(speed, 128))
    after = {name: cases[name] + [t for t in next(r["out"] for r in replies if r["case"] == name) if t != EOS] + follow
             for name in ("edit", "code")}
    for name, ids in after.items():
        dump = {"dump": str(work / f"{name}-next.logits")}
        note("plain", f"{name}-next", ids, plain.reply(ids, 24, **dump))
    plain.close()

    split = Engine(model, chunk=61)
    for name in ("long", "edit"):
        note("chunks of 61", name, cases[name], split.reply(cases[name], TOKENS[name]))
    split.close()

    # Copies: blocks that end in the middle, at a limit, and before another turn.
    copies = Engine(model, copy_gram=4, park=4, park_bytes=1 << 30)
    for name in ("edit", "code"):
        note("copies", name, cases[name], copies.reply(cases[name], TOKENS[name]))
    for tokens in range(40, 48):
        cut = copies.reply(cases["edit"], tokens, reuse=True)
        note(f"copies, {tokens} IDs", "edit", cases["edit"], cut)
        more = cases["edit"] + cut["out"]
        rest = copies.reply(more, 24, reuse=True)
        note(f"copies, {tokens} IDs and on", "edit", cases["edit"], rest, cut["out"] + rest["out"])
    first = copies.reply(cases["edit"], TOKENS["edit"], reuse=True)
    note("reuse, first turn", "edit", cases["edit"], first)
    note("reuse, live", "edit-next", after["edit"], copies.reply(after["edit"], 24, reuse=True))
    note("reuse, another", "code", cases["code"], copies.reply(cases["code"], TOKENS["code"], reuse=True))
    note("reuse, parked", "edit-next", after["edit"], copies.reply(after["edit"], 24, reuse=True))
    note("reuse, parked", "code-next", after["code"], copies.reply(after["code"], 24, reuse=True))
    paused = copies.reply(cases["edit"], TOKENS["edit"], preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    note("between", "math", cases["math"], copies.reply(cases["math"], TOKENS["math"]))
    rest = copies.send(ids=[], max_tokens=TOKENS["edit"], stops=[EOS], resume_turn=True, turn_max_bytes=1 << 32)
    whole = rest["out"] if len(rest["out"]) >= rest["generated"] else paused["out"] + rest["out"]
    note("paused and resumed", "edit", cases["edit"], rest, whole)
    copies.close()

    full = Engine(model, capacity=512, chunk=512, copy_gram=4)
    for tokens in (1, 2, 17):
        ids = cases["edit"][-(512 - tokens):] if len(cases["edit"]) > 512 - tokens else cases["edit"]
        reply = full.reply(ids, min(tokens, 512 - len(ids)))
        print(f"to the end of the context: {len(ids)} + {len(reply['out'])} IDs", flush=True)
    full.close()
    print(f"{time.time() - began:.1f} s")


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare_layers(net, work, ids):
    """The residual stream before each layer, but not where a loop starts."""
    got = np.fromfile(work / "residual.bin", np.float32).reshape(-1, net.c["hidden_size"])
    _, want = net.run(ids)
    first, middle = net.c["n_input_layers"], net.c["n_recurrent_layers"]
    starts = {first + t * middle for t in range(net.loops + 1)}
    assert len(got) == len(want) - 1, (len(got), len(want))
    error = [np.linalg.norm(got[i] - want[i]) / np.linalg.norm(want[i]) for i in range(len(got)) if i not in starts]
    print(f"residual stream of {len(ids)} IDs at {len(error)} layer visits: relative error "
          f"{np.median(error):.4f} median, {max(error):.4f} worst (visit {int(np.argmax(error))}), {error[-1]:.4f} last")


def compare(model, work, names):
    given, failed = json.loads((work / "cases.json").read_text()), 0
    replies, net = json.loads((work / "replies.json").read_text()), reference.Dory2(model)
    plain = {r["case"]: r for r in replies if r["label"] == "plain"}
    if not names or "layers" in names:
        compare_layers(net, work, given["cases"]["code"])
    for name, r in plain.items():
        if names and name not in names:
            continue
        others = [o for o in replies if o["case"] == name and o is not r]
        ids, out = r["prompt"], r["out"]
        # Row i scores ID i of the reply.
        want = net.run(ids + out[:-1], True)[0][len(ids) - 1:]
        raw = np.fromfile(work / f"{name}.logits", np.uint16).reshape(-1, VOCAB)[:len(out)]
        got = (raw.astype(np.uint32) << 16).view(np.float32)
        p, q = log_softmax(want), log_softmax(got)
        kl = (np.exp(p) * (p - q)).sum(-1)
        behind = want.max(-1) - want[np.arange(len(out)), out]
        ok = behind.max() <= MARGIN
        failed += not ok
        print(f"{'ok' if ok else 'FAILED':6} {name}: {len(ids)} + {len(out)} IDs, logits off by "
              f"{np.sqrt(np.mean((got - want) ** 2)):.4f} rms and {np.abs(got - want).max():.3f} at most, KL "
              f"{kl.mean():.1e} mean and {kl.max():.1e} worst, {int((behind == 0).sum())}/{len(out)} "
              f"are the reference's first choice, the others up to {behind.max():.3f} behind", flush=True)
        for o in others:
            at = next((i for i, (a, b) in enumerate(zip(o["out"], out)) if a != b), None)
            gap = 0 if at is None else abs(float(want[at, o["out"][at]] - want[at, out[at]]))
            ok = gap <= MARGIN
            failed += not ok
            print(f"{'ok' if ok else 'FAILED':6} {o['label']} {name}: " + (
                f"the same {min(len(o['out']), len(out))} IDs" if at is None else
                f"leaves at {at}/{len(out)}, {gap:.3f} apart in the reference") + f", reused {o['reused']}")
    return failed != 0


if __name__ == "__main__":
    command, folder, scratch, *rest = sys.argv[1:]
    status = {"prepare": prepare, "run": run}[command](folder, Path(scratch)) if command != "compare" else compare(
        folder, Path(scratch), rest)
    sys.exit(status)
