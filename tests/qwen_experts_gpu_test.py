"""Real Qwen MoE text checkpoints against mlx-lm, one model per process.

Run inside qwen35_gpu_guard.sh with the model folder as the only argument.
Use the same continuation after every forced step, even at near ties. This
is a BF16 comparison with an independent engine, not an FP32 oracle.
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

from decoder_oracle import load, logits
from latent_experts_gpu_test import talk
from lfm3_state_test import Engine

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
STEPS = 8


def state(options, data):
    # The first request ends after two full chunks. The continuation must
    # have the same chunk boundaries on a fresh engine and with a live prefix.
    engine = Engine(BUILD / "stream_cli", **options, copy_gram=8)
    try:
        def run(ids, **opts):
            return engine.send(ids=ids, max_tokens=48, **opts)
        first, follow = data[:512], data[:529]
        fresh = run(follow)
        initial = run(first, reuse=True)
        cached = run(follow, reuse=True)
        assert cached["reused"] >= 512 and cached["out"] == fresh["out"]
        paused = run(first, preempt_at=16, turn_max_bytes=1 << 32)
        assert paused.get("paused")
        run(data[600:674])
        rest = run([], resume_turn=True, turn_max_bytes=1 << 32)
        reply = rest["out"]
        if len(reply) < len(initial["out"]):
            reply = paused["out"] + reply
        assert reply == initial["out"] and len(reply) == 48
        print(f"reused {cached['reused']} IDs, pause and resume matched", flush=True)
    finally:
        engine.close()


def compare(model):
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    text = (ROOT / "src/tokenizer.c").read_text()
    data = tok.encode(text, add_special_tokens=False).ids
    cases = [data[:n + STEPS] for n in (1, 17, 529)]
    options = dict(model=str(model), metallib=str(BUILD / "stages.metallib"),
                   capacity=1024, chunk=256)
    state(options, data)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        dumps = [Path(tmp) / str(i) for i in range(len(cases))]
        commands = [dict(ids=x[:-STEPS], force=x[-STEPS:], max_tokens=STEPS, dump=str(path))
                    for x, path in zip(cases, dumps)]
        talk(BUILD / "qwen35_cli", {"open": options}, *commands, {"close": True})
        # Load the reference only after Quench has released its GPU allocation.
        net = load(model, gpu=True)
        for x, path in zip(cases, dumps):
            raw = np.fromfile(path.with_suffix(".logits"), np.uint16).astype(np.uint32) << 16
            got = raw.view(np.float32).reshape(STEPS, -1).astype(np.float64)
            want = np.array(logits(net, x[:-1])[-STEPS:]).astype(np.float64)
            assert got.shape == want.shape and np.isfinite(got).all()
            # Compare distributions. Subtract per-row offsets before exponentiating.
            def logp(v):
                v = v - v.max(axis=-1, keepdims=True)
                return v - np.log(np.exp(v).sum(axis=-1, keepdims=True))
            ref = logp(want)
            kl = (np.exp(ref) * (ref - logp(got))).sum(axis=-1)
            same = np.count_nonzero(got.argmax(axis=-1) == want.argmax(axis=-1))
            print(f"{model.name}, {len(x) - STEPS} prompt IDs, {same}/{STEPS} top-1, "
                  f"KL median {np.median(kl):.6g}, max {kl.max():.6g}", flush=True)
            # Smoke gate for broken routing or cache offsets. A near tie can
            # change a top choice with very little change in its probability.
            assert np.median(kl) < 0.02 and kl.max() < 0.1, kl


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve(strict=True))
