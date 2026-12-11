"""Compare build/quench-generate against tests/nemotron_h_reference.py output.

Usage: python tests/nemotron_h_compare.py MODEL_DIR REF.json [--chunk N] [--kv-q4]
No MLX import: runs Quench per prompt and scores its IDs against the stored
MLX greedy IDs and top-5 logits. A divergence is a near-tie only when Quench's
token is in MLX's top 5 within 0.5 of the top logit; otherwise it fails.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

EXE = Path(__file__).resolve().parents[1] / "build" / "quench-generate"
LIB = Path(__file__).resolve().parents[1] / "build" / "stages.metallib"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("ref")
    a.add_argument("--chunk", type=int, default=0)
    a.add_argument("--kv-q4", action="store_true")
    args = a.parse_args()
    failed = 0
    for case in json.load(open(args.ref)):
        n = len(case["greedy"])
        cmd = [str(EXE), args.model, "--ids", *map(str, case["ids"]), "--tokens",
               str(n), "--mtp", "0", "--metallib", str(LIB)]
        if args.chunk:
            cmd += ["--chunk", str(args.chunk)]
        if args.kv_q4:
            cmd += ["--kv-cache", "nvfp4"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            print(json.dumps({"text": case["text"], "error": p.stderr.strip()}))
            failed += 1
            continue
        res = json.loads(p.stdout)
        got = res["generated_ids"]
        ref = case["greedy"]
        first = next((i for i in range(n) if i >= len(got) or got[i] != ref[i]), None)
        verdict = "match"
        detail = None
        if len(got) != n:
            verdict = "length"
        elif first is not None:
            st = case["steps"][first]
            top, lg = st["top"], st["logits"]
            if got[first] in top and lg[0] - lg[top.index(got[first])] < 0.5:
                verdict = "near_tie"
            else:
                verdict = "diverged"
            detail = {"step": first, "quench": got[first], "mlx_top": top,
                      "mlx_logits": [round(x, 3) for x in lg]}
        failed += verdict in ("diverged", "length")
        print(json.dumps({"text": case["text"][:40], "verdict": verdict,
                          "matched": n if first is None else first, "of": n,
                          "detail": detail, "quench": got[:12],
                          "decode_tok_s": res.get("decode_tokens_s"),
                          "first_id_s": res.get("first_id_s")}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
