"""Shared decoder and Gemma 4 E2B and E4B: copied drafts and conversation state
against plain decoding, on the GPU.

  python tests/decoder_state_test.py run MODEL build/stream_cli build/stages.metallib OUT
  python tests/decoder_state_test.py judge MODEL OUT

Replies with copied drafts and after reuse, parking and a pause must equal the
plain reply. run needs the GPU. It saves every reply in the folder OUT as it
finishes, with the logits behind each ID where nothing is drafted. One engine is
open at a time, because each has its own copy of the weights.

Reuse splits the prompt at another place, and rows that are computed together
round differently, so a reply may leave the plain one. judge decides on the CPU
whether that was rounding, with mlx-lm in float32 on the same IDs. It was if
  - both choices are at most MARGIN (0.5) below the best float32 logit, or two
    steps of a BF16 number of that size where that is more,
  - the mean KL from float32 over the whole reply is at most PLAIN_KL for its
    model (oracle.F16_KL for a file with F16 scales) for the plain reply, and at
    most twice the plain reply's plus 0.0005 for the other one,
  - and no cached row at the end of the reused ones is wrong. A mean KL can't
    see a single wrong row. So the test takes the change that such a row makes
    to the float32 logits, and measures how much of it the reply's error holds:
    about 1 if the row is wrong, and 0 to 0.3 from rounding. WRONG_ROW is the limit.
The ID where two replies part isn't judged by its own KL, because it's where the
error happened to be largest.
A drafted reply has no logits, so only the first rule applies to it, and the last
one only to a reply that reused rows. For Gemma 4
tests/affine_oracle.py judges the plain replies, so PLAIN_KL is not applied.
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

import decoder_oracle as oracle
from lfm3_oracle import distance
from lfm3_state_test import MARGIN, ROOT, Engine

TOKENS = 256
PLAIN_KL = 0.004  # what tests/decoder_oracle.py allows Qwen3 0.6B, 4 * 0.0007 + 0.001
# mlx-lm in BF16 has 0.001 to 0.011 on this model, and 0.010 to 0.014 with 11
# other roundings of one conversation (docs/experiments.md, December 23).
MODEL_KL = {"glm4_moe_lite": 0.02}
WRONG_ROW = 0.5


def differ(got, want):
    """The first index where two replies differ, or None."""
    if got == want:
        return None
    return next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))


def scores(path, count, vocab):
    raw = np.fromfile(path, np.uint16, count * vocab).astype(np.uint32) << 16
    return raw.view(np.float32).reshape(count, vocab)


def centered(x):
    return (x - x.mean(-1, keepdims=True)).astype(np.float64)


def wrong_rows(model, ids, out, reused, f32, error):
    """How much of the change that a wrong row near the end of the reused ones makes is in error."""
    last = reused - 1
    prompts = [ids[:last] + ids[last + 1:]] + [ids[:i] + [ids[i // 2]] + ids[i + 1:]
                                               for i in (last - 1, last)]
    shares = []
    for logits in oracle.f32_logits(model, [p + out for p in prompts]):
        change = centered(np.array(logits[-len(out) - 1:-1]) - f32)
        shares.append(float((centered(error) * change).sum() / max((change * change).sum(), 1e-12)))
    return shares


def judge(model, folder):
    folder, failed = Path(folder), False
    saved = json.loads((folder / "replies.json").read_text())
    kind = json.loads(Path(model, "config.json").read_text())["model_type"]
    limit = oracle.F16_KL if oracle.f16(model) else MODEL_KL.get(kind, PLAIN_KL)
    if kind.startswith("gemma4"):
        limit = np.inf
    for label, got, want in saved["pairs"]:
        got, want = saved["replies"][got], saved["replies"][want]
        at = differ(got["out"], want["out"])
        if at is None:
            continue
        if at == min(len(got["out"]), len(want["out"])):
            failed = True
            print(f"FAILED {label}: one reply stops at {at}")
            continue
        truth = [np.array(x[-len(r["out"]) - 1:-1]) for r, x in
                 zip((got, want), oracle.f32_logits(model, [r["ids"] + r["out"] for r in (got, want)]))]
        best = float(truth[1][at].max())
        below = [best - float(truth[1][at][r["out"][at]]) for r in (got, want)]
        margin = max(MARGIN, 2 * 2.0 ** (np.floor(np.log2(max(abs(best), 1e-6))) - 7))
        ok = max(below) <= margin
        note = f"{below[0]:.3f} and {below[1]:.3f} below the best FP32 logit (at most {margin:.2f})"
        if got["scores"] and want["scores"]:
            ours = [scores(folder / r["scores"], *x.shape) for r, x in zip((got, want), truth)]
            kl, plain = (float(distance(x, y)[0].mean()) for x, y in zip(truth, ours))
            ok &= plain <= limit and kl <= 2 * plain + 5e-4
            note += f"; mean KL {kl:.2e} (plain {plain:.2e})"
            reuse = re.search(r"reuse of (\d+)/", label)
            if reuse and int(reuse[1]) > 1:
                shares = wrong_rows(model, got["ids"], got["out"], int(reuse[1]), truth[0],
                                    ours[0] - truth[0])
                ok &= max(shares) <= WRONG_ROW
                note += "; wrong rows " + ", ".join(f"{x:.2f}" for x in shares)
        failed |= not ok
        print(f"{'ok' if ok else 'FAILED':6} {label}: leaves at {at}, {note}", flush=True)
    sys.exit(failed)


def run_all(model, cli, metallib, folder):
    from transformers import AutoTokenizer
    folder, failed = Path(folder), False
    folder.mkdir(parents=True, exist_ok=True)
    saved = {"replies": {}, "pairs": []}
    tok, template = oracle.tokenizer(model), AutoTokenizer.from_pretrained(model)
    config = json.loads(Path(model, "config.json").read_text())
    eos = config["eos_token_id"]
    stops = eos if isinstance(eos, list) else [eos]

    def chat(*texts):
        roles = ("user", "assistant")
        text = template.apply_chat_template(
            [{"role": roles[i % 2], "content": t} for i, t in enumerate(texts)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.encode(text, add_special_tokens=False).ids

    source = (ROOT / "src/scratch_pool.c").read_text()
    cases = {"code": chat("Write a Python class for an LRU cache with get, put and a max size, "
                          "with type hints and unit tests."),
             "prose": chat("Write a short story about a lighthouse keeper who finds a letter."),
             "edit": chat(f"Repeat this file, renaming scratch to temp:\n\n{source[:6000]}")}
    base = {"model": model, "metallib": metallib}

    def save():
        (folder / "replies.json").write_text(json.dumps(saved))

    def keep(name, ids, out, dumped=False):
        saved["replies"][name] = {"ids": ids, "out": out, "scores": dumped and f"{name}.logits"}
        save()

    def run(engine, name, ids, dump=True, max_tokens=TOKENS, **extra):
        if dump:
            extra["dump"] = str(folder / f"{name}.logits")
        reply = engine.send(ids=ids, max_tokens=max_tokens, stops=stops, **extra)
        keep(name, ids, reply["out"], dump)
        return reply

    def check(label, got, want):
        nonlocal failed
        saved["pairs"].append([label, got, want])
        save()
        got, want = saved["replies"][got]["out"], saved["replies"][want]["out"]
        at = differ(got, want)
        failed |= at == min(len(got), len(want))
        print(f"ok     {label}: same {len(got)} IDs" if at is None else
              f"judge  {label}: leaves at {at}/{len(want)}", flush=True)

    # Every plain reply first, so that this engine can close before the others open.
    engine = Engine(cli, **base)
    fresh = {name: run(engine, name, ids) for name, ids in cases.items()}
    a, b = cases["edit"], cases["prose"]
    first = fresh["edit"]["out"]
    turn = chat("Now say in one paragraph what it does.")
    ends = [i for i, token in enumerate(turn) if token in stops]
    if first[-1] not in stops:
        first = first + [turn[ends[-1]]]
    # Llama's template starts every conversation with a system turn.
    start = ends[-2] + 1 if len(ends) > 1 else 0
    # Gemma's starts every one with <bos>.
    start = start or int(turn[0] == tok.token_to_id("<bos>"))
    follow = a + first + turn[start:]
    run(engine, "follow", follow)
    tails = {n: a[:513 - n] for n in (2, 3, 17, 40)}
    for n, ids in tails.items():
        run(engine, f"plain-end-{n}", ids, max_tokens=n)
    engine.close()

    engine = Engine(cli, **base, copy_gram=8)
    for name, ids in cases.items():
        got = run(engine, f"copies-{name}", ids, dump=False)
        rate = (got["generated"] - 1) / got["decode_s"]
        check(f"copies {name}, {rate:.0f} tok/s, accepted {got['accepted']}/{got['proposed']}",
              f"copies-{name}", name)
    engine.close()

    engine = Engine(cli, **base, park=4, park_bytes=1 << 30)
    run(engine, "first", a, reuse=True)
    check("first turn", "first", "edit")
    for step in ("live", "parked"):
        got = run(engine, step, follow, reuse=True)
        check(f"{step} reuse of {got['reused']}/{len(follow)}", step, "follow")
        failed |= got["reused"] < len(a) // 2
        run(engine, f"after-{step}", b, reuse=True)
        check("other conversation", f"after-{step}", "prose")
    paused = run(engine, "paused", a, dump=False, preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    run(engine, "between", b, dump=False)
    rest = engine.send(ids=[], max_tokens=TOKENS, stops=stops, resume_turn=True,
                       turn_max_bytes=1 << 32)
    whole = len(rest["out"]) >= len(fresh["edit"]["out"])
    keep("resumed", a, rest["out"] if whole else paused["out"] + rest["out"])
    check(f"pause at {len(paused['out'])} and resume", "resumed", "edit")
    engine.close()

    # Replies that end on the last position: no drafted row may go past it.
    engine = Engine(cli, **base, copy_gram=8, capacity=512, chunk=512)
    for n, ids in tails.items():
        run(engine, f"end-{n}", ids, dump=False, max_tokens=n)
        check(f"copies, {n} IDs to the end of the context", f"end-{n}", f"plain-end-{n}")
    engine.close()
    sys.exit(failed)


if __name__ == "__main__":
    {"run": run_all, "judge": judge}[sys.argv[1]](*sys.argv[2:])
