"""LFM3 drafting and conversation state against plain decoding, on the GPU.

  python tests/lfm3_state_test.py MODEL DRAFT build/stream_cli build/stages.metallib [TOKENS]

Drafted, copied, reused, parked and resumed greedy replies must equal the
plain reply. Rows verified together go through other kernels than one row, and
BF16 puts either up to about 0.5 off FP32 on a logit: a reply may leave the
plain one only where FP32 logits after the same tokens (mlx-vlm on the CPU)
put the two choices within MARGIN of each other. Prints decode speed and accepted drafts per proposal block.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

MARGIN = 0.5
ROOT = Path(__file__).resolve().parents[1]
EOS = 124900


def prompts(model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model}/tokenizer.json")
    source = (ROOT / "src/scratch_pool.c").read_text()

    def chat(text, think=False):
        return tok.encode(f"<|startoftext|><|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
                          + ("<think>" if think else "<think></think>")).ids
    return tok, {
        "code": chat("Write a Python class for an LRU cache with get, put and a max size, "
                     "with type hints and unit tests."),
        "math": chat("A train leaves at 9:40 and arrives at 13:05, stopping twice for 12 minutes. "
                     "It covers 287 km. What is its average speed while moving?", True),
        "prose": chat("Write a short story about a lighthouse keeper who finds a letter."),
        "edit": chat(f"Repeat this file, renaming scratch to temp:\n\n{source[:6000]}"),
    }


class Truth:
    """FP32 logits after a list of IDs."""
    net = None

    def __call__(self, model, ids):
        import mlx.core as mx
        from mlx_vlm.utils import load_model
        from lfm3_oracle import to_f32
        if not self.net:
            mx.set_default_device(mx.cpu)
            self.net = load_model(Path(model))
            to_f32(self.net)
        y = self.net.language_model(mx.array(ids)[None])
        return np.array(getattr(y, "logits", y)[0, -1].astype(mx.float32))


class Engine:
    def __init__(self, cli, **options):
        self.p = subprocess.Popen([cli], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if not self.send(open={"capacity": 16384, "chunk": 2048, **options})["opened"]:
            sys.exit("engine did not open")

    def send(self, **command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        reply = json.loads(self.p.stdout.readline())
        if "error" in reply:
            sys.exit(f"{command.keys()}: {reply['error']}")
        return reply

    def close(self):
        self.send(close=True)
        self.p.stdin.close()
        assert self.p.wait() == 0


def main(model, draft, cli, metallib, tokens="256"):
    tokens, failed = int(tokens), 0
    tok, cases = prompts(model)
    base = {"model": model, "metallib": metallib}
    plain = Engine(cli, **base)
    fresh, truth = {}, Truth()

    def run(engine, ids, **extra):
        return engine.send(ids=ids, max_tokens=tokens, stops=[EOS], **extra)

    def check(label, ids, got, want):
        nonlocal failed
        same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
        if same is None:
            ok, note = len(got) == len(want), f"same {len(got)} IDs"
        else:
            logits = truth(model, ids + want[:same])
            gap = abs(float(logits[got[same]] - logits[want[same]]))
            ok, note = gap <= MARGIN, f"leaves at {same}/{len(want)}, {gap:.3f} apart in FP32"
        failed += not ok
        print(f"{'ok' if ok else 'FAILED':6} {label}: {note}", flush=True)

    sampling = {"temperature": 0.7, "top_p": 1.0, "top_k": 50, "min_p": 0.0, "presence": 0.0, "seed": 7}
    for name, ids in cases.items():
        fresh[name] = run(plain, ids), run(plain, ids, sampling=sampling)
    for label, options in (("dflash2", {"dflash": draft, "copy_gram": 0}), ("copies", {"copy_gram": 8}),
                           ("dflash2 + copies", {"dflash": draft, "copy_gram": 8})):
        engine = Engine(cli, **base, **options)
        for name, ids in cases.items():
            for kind, want, extra in (("greedy", fresh[name][0], {}),
                                      ("sampled", fresh[name][1], {"sampling": sampling})):
                got = run(engine, ids, **extra)
                rate = [(r["generated"] - 1) / r["decode_s"] for r in (want, got)]
                note = (f"{label} {name} {kind} {rate[0]:.0f} -> {rate[1]:.0f} tok/s, "
                        f"accepted {got['accepted']}/{got['proposed']}")
                if kind == "greedy":
                    check(note, ids, got["out"], want["out"])
                else:  # another draw at a shifted boundary is not an error
                    n = sum(1 for _ in iter(lambda p=iter(zip(got["out"], want["out"])):
                                            len(set(next(p, (0, 1)))) == 1, False))
                    print(f"       {note}, first {n} IDs as plain", flush=True)
        engine.close()

    for label, options in (("plain", {}), ("dflash2", {"dflash": draft})):
        engine = Engine(cli, **base, **options, park=4, park_bytes=1 << 30)
        a, b = cases["edit"], cases["math"]
        first = run(engine, a, reuse=True)
        follow = a + first["out"] + ([] if first["out"][-1] == EOS else [EOS]) + tok.encode(
            "\n<|im_start|>user\nNow say in one paragraph what it does.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
        want = run(plain, follow)["out"]
        for step in ("live", "parked"):
            got = run(engine, follow, reuse=True)
            check(f"{label} {step} reuse of {got['reused']}/{len(follow)}", follow, got["out"], want)
            failed += got["reused"] < len(a) // 2
            other = run(engine, b, reuse=True)
            check(f"{label} other conversation", b, other["out"], fresh["math"][0]["out"])
        paused = run(engine, a, preempt_at=20, turn_max_bytes=1 << 32)
        assert paused.get("paused"), paused
        run(engine, b)
        rest = engine.send(ids=[], max_tokens=tokens, stops=[EOS], resume_turn=True,
                           turn_max_bytes=1 << 32)
        out = rest["out"] if len(rest["out"]) >= len(first["out"]) else paused["out"] + rest["out"]
        check(f"{label} pause at {len(paused['out'])} and resume", a, out, fresh["edit"][0]["out"])
        engine.close()

    # A repetition penalty covers the prompt and the reply, also after a pause.
    penalty = {"temperature": 0.7, "top_k": 50, "top_p": 1.0, "repetition": 1.3, "seed": 7}
    engine = Engine(cli, **base, park=4, park_bytes=1 << 30)
    ids = cases["edit"]
    want = run(plain, ids, sampling=penalty)["out"]
    paused = run(engine, ids, sampling=penalty, preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    run(engine, cases["math"], sampling=penalty)
    rest = engine.send(ids=[], max_tokens=tokens, stops=[EOS], resume_turn=True, turn_max_bytes=1 << 32)
    got = rest["out"] if len(rest["out"]) >= len(want) else paused["out"] + rest["out"]
    ok = got == want != fresh["edit"][1]["out"]
    failed += not ok
    print(f"{'ok' if ok else 'FAILED':6} repetition penalty across a pause: {len(want)} IDs", flush=True)
    engine.close()

    # Replies that end on the last position: no drafted row may go past it.
    engine = Engine(cli, **base, dflash=draft, capacity=512, chunk=512)
    for n in (2, 3, 17, 40):
        ids = cases["edit"][:513 - n]
        got, want = (e.send(ids=ids, max_tokens=n)["out"] for e in (engine, plain))
        check(f"dflash2 {n} IDs to the end of the context", ids, got, want)
    engine.close()
    plain.close()
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
