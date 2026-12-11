"""Teacher-forced check of Quench's last-row path against stored MLX logits.

Usage: python tests/nemotron_h_teacher.py MODEL_DIR REF.json [--steps N] [--stride S]

For step k the prompt is ids + mlx_greedy[:k] and Quench predicts one token
twice: with one prefill chunk (last row through the prefill attention path)
and with chunk = len - 1 (last row through the decode path). Each prediction
is scored against MLX's top 5 at that step, so drift from earlier sampled
tokens cannot accumulate. No MLX import.
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def one(model, ids, chunk):
    cmd = [str(ROOT / "build/quench-generate"), model, "--ids", *map(str, ids),
           "--tokens", "1", "--mtp", "0", "--metallib", str(ROOT / "build/stages.metallib")]
    if chunk:
        cmd += ["--chunk", str(chunk)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)["generated_ids"][0]


def score(tok, step):
    top, lg = step["top"], step["logits"]
    if tok == top[0]:
        return "top1", 0.0
    if tok in top:
        return "topk", round(lg[0] - lg[top.index(tok)], 3)
    return "miss", None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("ref")
    a.add_argument("--steps", type=int, default=16)
    a.add_argument("--stride", type=int, default=4)
    args = a.parse_args()
    case = json.load(open(args.ref))[0]
    tally = {"prefill": {}, "decode": {}}
    for k in range(0, min(args.steps * args.stride, len(case["greedy"])), args.stride):
        ids = case["ids"] + case["greedy"][:k]
        st = case["steps"][k]
        res = {}
        for name, chunk in (("prefill", 0), ("decode", len(ids) - 1)):
            v, gap = score(one(args.model, ids, chunk), st)
            tally[name][v] = tally[name].get(v, 0) + 1
            res[name] = v if v == "top1" else f"{v}({gap})"
        mlx_gap = round(st["logits"][0] - st["logits"][1], 3)
        print(json.dumps({"step": k, "mlx_top2_gap": mlx_gap, **res}))
    print(json.dumps(tally))


if __name__ == "__main__":
    main()
