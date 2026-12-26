"""Real MoE text checkpoints against mlx-lm, one model per process.

Run inside qwen35_gpu_guard.sh with the model folder as the only argument.
Use the same continuation after every forced step, even at near ties. This
compares BF16 engines and resolves Qwen3 outliers against float32.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

from decoder_oracle import f32_logits, load, logits
from lfm3_oracle import distance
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
    # Cross both sides of GPT-OSS's local window and a 256-row prompt chunk.
    gpt = json.loads((model / "config.json").read_text()).get("model_type") == "gpt_oss"
    sizes = (1, 17, 124, 129, 255, 529) if gpt else (1, 17, 529)
    cases = [data[:n + STEPS] for n in sizes]
    options = dict(model=str(model), metallib=str(BUILD / "stages.metallib"),
                   capacity=1024, chunk=256)
    state(options, data)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        dumps = [Path(tmp) / str(i) for i in range(len(cases))]
        commands = [dict(ids=x[:-STEPS], force=x[-STEPS:], max_tokens=STEPS, dump=str(path))
                    for x, path in zip(cases, dumps)]
        talk(BUILD / "qwen35_cli", {"open": options}, *commands, {"close": True})
        # Load the reference only after Quench has released its GPU allocation.
        outliers = []
        net = load(model, gpu=True)
        for x, path in zip(cases, dumps):
            raw = np.fromfile(path.with_suffix(".logits"), np.uint16).astype(np.uint32) << 16
            got = raw.view(np.float32).reshape(STEPS, -1).astype(np.float64)
            want = np.array(logits(net, x[:-1])[-STEPS:]).astype(np.float64)
            assert got.shape == want.shape and np.isfinite(got).all()
            kl, _ = distance(want, got)
            same = np.count_nonzero(got.argmax(axis=-1) == want.argmax(axis=-1))
            print(f"{model.name}, {len(x) - STEPS} prompt IDs, {same}/{STEPS} top-1, "
                  f"KL median {np.median(kl):.6g}, max {kl.max():.6g}", flush=True)
            assert np.median(kl) < 0.02, kl
            if kl.max() >= 0.1:
                # Two BF16 engines can round near-tied router scores differently.
                # Resolve the disagreement against the shared decoder oracle.
                # Hybrid layers need a different reference, so fail closed there.
                assert hasattr(net, "model") and net.args.model_type == "qwen3_moe", kl
                outliers.append((x, got, want, kl))
        del net
        if outliers:
            import mlx.core as mx
            mx.clear_cache()
            truth = f32_logits(model, [x[:-1] for x, *_ in outliers], gpu=True)
            for (_, got, want, kl), y in zip(outliers, truth, strict=True):
                fp = np.array(y[-STEPS:])
                ours, _ = distance(fp, got)
                theirs, _ = distance(fp, want)
                top = np.sort(fp, axis=-1)[:, -2:]
                margin = top[:, 1] - top[:, 0]
                same = got.argmax(axis=-1) == fp.argmax(axis=-1)
                print(f"KL from float32, mean Quench {ours.mean():.6g}, "
                      f"mlx-lm {theirs.mean():.6g}, clear choices "
                      f"{same[margin > 0.5].sum()}/{(margin > 0.5).sum()}", flush=True)
                for i in np.flatnonzero(kl >= 0.1):
                    print(f"step {i}, KL from float32: Quench {ours[i]:.6g}, "
                          f"mlx-lm {theirs[i]:.6g}, margin {margin[i]:.4f}, "
                          f"top IDs {fp[i].argmax()}, {got[i].argmax()}, {want[i].argmax()}",
                          flush=True)
                # As in lfm3_oracle.compare, require every clear float32 choice
                # and bound the mean error by the reference's own rounding.
                assert same[margin > 0.5].all(), (same, margin)
                assert ours.mean() < 4 * theirs.mean() + 1e-3, (ours, theirs)
                assert (ours[kl >= 0.1] < 0.1).all(), (ours, theirs)


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve(strict=True))
