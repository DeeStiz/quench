"""Run a GGUF model through prompt chunks, steps and copied drafts (GPU, exclusive window).

    $PY tests/gguf_model_gpu_test.py MODEL [--reference FILE.npz] [--dry-run]

One-row steps give the logits of 32 positions of a text. The same positions are
then the last ones of prompt chunks with 1 to 32 rows and of larger ones, which take
other kernels. Copied drafts have to leave the IDs of plain decoding alone, up to a
choice between two logits that are nearly the same.

A reference has 32-bit logits of the same weights: arrays ids_NAME, prompt_NAME (the
number of IDs before the first step) and logits_NAME [steps, vocabulary].
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIRST, STEPS = 64, 32  # IDs before the first chunk that is compared, and its most rows
LARGE = (33, 48, 63, 64, 65, 200)
TIE = 0.5  # logits


def run(command, text):
    done = subprocess.run([str(c) for c in command], input=text, text=True, capture_output=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return [json.loads(line) for line in done.stdout.splitlines()]


def engine(args, requests, folder):
    """The logits [steps, vocabulary] of each request, in FP32."""
    options = dict(model=str(args.model), metallib=str(args.metallib), capacity=8192, chunk=2048, kv_cache="bf16")
    lines = [{"open": options}, *(r | {"dump": f"{folder}/{i}"} for i, r in enumerate(requests)), {"close": True}]
    for reply in run([args.cli], "".join(json.dumps(line) + "\n" for line in lines)):
        assert "error" not in reply, reply
    logits = []
    for i, r in enumerate(requests):
        raw = np.fromfile(f"{folder}/{i}.logits", np.uint16).reshape(r["max_tokens"], -1)
        logits.append((raw.astype(np.uint32) << 16).view(np.float32))
    return logits


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare(name, reference, got, limit):
    """KL divergence of each row, and first choices that differ where the reference is clear."""
    assert reference.shape == got.shape and np.isfinite(got).all()
    p, q = log_softmax(reference), log_softmax(got)
    kl = (np.exp(p) * (p - q)).sum(-1)
    top = reference.max(-1) - reference[np.arange(len(got)), got.argmax(-1)]
    print(f"{name}: KL {kl.mean():.5f} on average, at most {kl.max():.5f}; "
          f"{(top > 0).sum()} of {len(got)} first choices differ, by at most {top.max():.3f}", flush=True)
    return kl.mean() <= limit and top.max() <= TIE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cli", type=Path, default=ROOT / "build/qwen35_cli")
    parser.add_argument("--generate", type=Path, default=ROOT / "build/quench-generate")
    parser.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    parser.add_argument("--dry-run", action="store_true", help="only make the requests")
    args = parser.parse_args()

    def encode(text, special=False):
        return run([ROOT / "build/tokenizer_cli", args.model],
                   json.dumps(dict(text=text, special=special)) + "\n")[0]
    text = encode((ROOT / "docs/archive/engine-audit.md").read_text())
    assert len(text) > FIRST + max(LARGE)
    requests = [dict(ids=text[:FIRST], max_tokens=max(LARGE) + 1, force=text[FIRST:FIRST + max(LARGE)])]
    rows = [*range(1, STEPS + 1), *LARGE]
    requests += [dict(ids=text[:FIRST + r], splits=[FIRST], max_tokens=1) for r in rows]
    known = np.load(args.reference) if args.reference else {}
    names = [k[4:] for k in known if k.startswith("ids_")]
    for name in names:
        ids, prompt = known[f"ids_{name}"].tolist(), int(known[f"prompt_{name}"])
        requests.append(dict(ids=ids[:prompt], max_tokens=len(ids) - prompt, force=ids[prompt:]))
    # The first lines twice, so that the reply repeats what follows them.
    source = encode((ROOT / "src/scratch_pool.c").read_text())
    repeated = json.dumps(source[:500] + source[:120])
    if args.dry_run:
        print(f"{len(requests)} requests ready, reference texts: {names}")
        return

    good = True
    with tempfile.TemporaryDirectory() as folder:
        steps, *rest = engine(args, requests, folder)
    chunks = np.concatenate(rest[:len(rows)])
    good &= compare("prompt chunks against steps", steps[rows], chunks, 0.01)
    for name, got in zip(names, rest[len(rows):], strict=True):
        good &= compare(f"{name} against the reference", known[f"logits_{name}"], got, 0.02)

    options = [args.model, "--ids-stdin", "--tokens", 160, "--metallib", args.metallib]
    plain = run([args.generate, *options, "--mtp", 0], repeated)[0]
    copied = run([args.generate, *options, "--copy-drafts", 8, "--copy-limit", 7], repeated)[0]
    a, b = plain["generated_ids"], copied["generated_ids"]
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    print(f"copied drafts: {same} of {len(a)} IDs the same, {copied['mtp']}")
    if same < len(a):  # what one-row steps make of the two choices
        with tempfile.TemporaryDirectory() as folder:
            last = engine(args, [dict(ids=json.loads(repeated), max_tokens=same + 1, force=a[:same])], folder)[0][-1]
        gap = float(last.max() - last[b[same]])
        print(f"there {a[same]} has {last[a[same]]:.3f} and {b[same]} has {last[b[same]]:.3f}, "
              f"and the best is {last.max():.3f}")
        good &= gap <= TIE
    good &= copied["mtp"]["copy_accepted"] > 0
    assert good, "see the lines above"


if __name__ == "__main__":
    main()
