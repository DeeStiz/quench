"""Greedy-ID parity: build/quench-generate (Nemotron-H adapter) against mlx-lm.

GPU test: loads the 18 GB checkpoint twice (MLX, then Quench, in separate
processes). Ask before running while another engine holds the GPU.

Usage: $PY tests/nemotron_h_parity.py MODEL_DIR [--tokens N] [--chunk N]
$PY is the oMLX environment (mlx-lm with mlx_lm/models/nemotron_h.py).

For each fixed prompt it compares the first N greedy IDs, and runs Quench a
second time with a small prefill chunk so split prefill is checked against a
single chunk. Prefill uses the token-at-a-time recurrence, not MLX's chunked
ssm_attn, so a divergence at a near-tie (small top-2 margin in MLX's logits)
is reported, not treated as a failure.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PROMPTS = [
    [1, 1032, 3337, 1307, 1278, 6233, 1044, 1278],
    [1, 22177, 1044, 2036, 1584, 1261, 4558, 3218, 1307, 18454, 1046, 1531, 1584],
    list(range(1000, 1100)),
]


def mlx_greedy(model, ids, n):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    logits = model(mx.array(ids)[None], cache=cache)[0, -1].astype(mx.float32)
    out, margins = [], []
    for _ in range(n):
        top = mx.sort(logits)[-2:]
        margins.append(float(top[1] - top[0]))
        tok = int(mx.argmax(logits))
        out.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32)
    return out, margins


def quench(model_dir, ids, n, chunk):
    exe = Path(__file__).resolve().parents[1] / "build" / "quench-generate"
    cmd = [str(exe), model_dir, "--ids", *map(str, ids), "--tokens", str(n), "--mtp", "0"]
    if chunk:
        cmd += ["--chunk", str(chunk)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"quench-generate failed: {p.stderr.strip()}")
    return json.loads(p.stdout)["generated_ids"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--tokens", type=int, default=16)
    a.add_argument("--chunk", type=int, default=3)
    args = a.parse_args()

    from mlx_lm import load
    model, _ = load(args.model)
    expected = [mlx_greedy(model, ids, args.tokens) for ids in PROMPTS]
    del model

    failed = 0
    for ids, (ref, margins) in zip(PROMPTS, expected):
        whole = quench(args.model, ids, args.tokens, 0)
        split = quench(args.model, ids, args.tokens, args.chunk)
        first = next((i for i, (x, y) in enumerate(zip(ref, whole)) if x != y), None)
        near_tie = first is not None and margins[first] < 0.5
        ok = first is None or near_tie
        failed += not ok
        print(json.dumps({"prompt_ids": len(ids), "mlx": ref, "quench": whole,
                          "first_divergence": first,
                          "margin_there": None if first is None else margins[first],
                          "split_prefill_matches": split == whole,
                          "pass": ok}))
        failed += split != whole
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
