"""Shared decoder: copied drafts and conversation state against plain decoding, on the GPU.

  python tests/decoder_state_test.py MODEL build/stream_cli build/stages.metallib [TOKENS]

Replies with copied drafts and after reuse, parking and a pause must equal the
plain reply. Rows verified together go through other kernels than one row, so a
reply may leave the plain one, but only where float32 logits after the same
tokens (mlx-lm on the CPU) put the two choices within MARGIN of each other.
Prints decode speed and accepted drafts.
"""
import json
from pathlib import Path
import sys

import decoder_oracle as oracle
from lfm3_state_test import MARGIN, ROOT, Engine


def main(model, cli, metallib, tokens="256"):
    from transformers import AutoTokenizer
    tokens, failed, net = int(tokens), 0, None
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

    def run(engine, ids, **extra):
        return engine.send(ids=ids, max_tokens=tokens, stops=stops, **extra)

    def check(label, ids, got, want):
        nonlocal failed, net
        same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
        if same is None:
            ok, note = len(got) == len(want), f"same {len(got)} IDs"
        else:
            if not net:
                net = oracle.load(model)
                oracle.to_f32(net)
            last = oracle.logits(net, ids + want[:same])[-1]
            gap = abs((last[got[same]] - last[want[same]]).item())
            ok, note = gap <= MARGIN, f"leaves at {same}/{len(want)}, {gap:.3f} apart in FP32"
        failed += not ok
        print(f"{'ok' if ok else 'FAILED':6} {label}: {note}", flush=True)

    plain = Engine(cli, **base)
    fresh = {name: run(plain, ids) for name, ids in cases.items()}
    engine = Engine(cli, **base, copy_gram=8)
    for name, ids in cases.items():
        got = run(engine, ids)
        rate = [(r["generated"] - 1) / r["decode_s"] for r in (fresh[name], got)]
        check(f"copies {name} {rate[0]:.0f} -> {rate[1]:.0f} tok/s, accepted "
              f"{got['accepted']}/{got['proposed']}", ids, got["out"], fresh[name]["out"])
    engine.close()

    engine = Engine(cli, **base, park=4, park_bytes=1 << 30)
    a, b = cases["edit"], cases["prose"]
    first = run(engine, a, reuse=True)["out"]
    ended = first[-1] in stops
    follow = a + first + ([] if ended else [stops[0]]) + chat("Now say in one paragraph what it does.")
    want = run(plain, follow)["out"]
    for step in ("live", "parked"):
        got = run(engine, follow, reuse=True)
        check(f"{step} reuse of {got['reused']}/{len(follow)}", follow, got["out"], want)
        failed += got["reused"] < len(a) // 2
        check("other conversation", b, run(engine, b, reuse=True)["out"], fresh["prose"]["out"])
    paused = run(engine, a, preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    run(engine, b)
    rest = engine.send(ids=[], max_tokens=tokens, stops=stops, resume_turn=True, turn_max_bytes=1 << 32)
    want = fresh["edit"]["out"]
    out = rest["out"] if len(rest["out"]) >= len(want) else paused["out"] + rest["out"]
    check(f"pause at {len(paused['out'])} and resume", a, out, want)
    engine.close()

    # Replies that end on the last position: no drafted row may go past it.
    engine = Engine(cli, **base, copy_gram=8, capacity=512, chunk=512)
    for n in (2, 3, 17, 40):
        ids = cases["edit"][:513 - n]
        got, want = (e.send(ids=ids, max_tokens=n)["out"] for e in (engine, plain))
        check(f"copies, {n} IDs to the end of the context", ids, got, want)
    engine.close()
    plain.close()
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
