"""Whole-model parity of the Qwen3.5 adapter on the tiny synthetic checkpoint.

Usage: python tests/qwen35_parity_test.py MODEL_DIR BUILD_DIR

MODEL_DIR comes from tests/qwen35_reference.py (plain/, loop/, reference.json).
Runs BUILD_DIR/qwen35_cli (GPU, one short process per configuration) and
BUILD_DIR/quench-generate and checks, for the plain model and loop depths 1-3:
  * greedy IDs against the MLX reference (mlx_lm qwen3_5 / upstream flash_loop);
  * every step's BF16 logits against the reference (largest difference, BF16 steps);
  * prefill as one chunk, token at a time and in split chunks give bit-identical
    logits and IDs;
  * the restricted head (block range, allow list) and hidden taps at depth 2;
  * quench-generate's IDs.
Prints one JSON line per check and fails on any ID mismatch or chunking difference.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def ordinal(u):
    u = np.asarray(u, dtype=np.int32)
    return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)


def as_float(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def logit_stats(got, expect, mask=None):
    g, e = np.asarray(got), np.asarray(expect)
    if mask is not None:
        g, e = g[..., mask], e[..., mask]
    diff = np.abs(as_float(g) - as_float(e))
    ulp = np.abs(ordinal(g) - ordinal(e))
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "max_ulp": int(ulp.max()), "equal": float((g == e).mean()),
            "max_ref": float(np.abs(as_float(e)).max())}


def margin(logits_u16):
    v = np.sort(as_float(logits_u16))
    return float(v[-1] - v[-2])


class Cli:
    def __init__(self, build, model, metallib, chunk, depth=None):
        self.p = subprocess.Popen([str(build / "qwen35_cli")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        opened = self.send({"open": {"model": str(model), "metallib": str(metallib),
                                     "capacity": 64, "chunk": chunk,
                                     **({"loop_depth": depth} if depth else {})}})
        assert opened.get("opened"), opened
        self.layers = opened["logical_layers"]

    def send(self, command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait(timeout=60)


def main():
    root, build = Path(sys.argv[1]), Path(sys.argv[2])
    metallib = build / "stages.metallib"
    ref = json.loads((root / "reference.json").read_text())
    prompts, tokens = ref["prompts"], ref["tokens"]
    failures, report = [], []

    def record(entry, ok):
        entry["pass"] = bool(ok)
        report.append(entry)
        print(json.dumps(entry), flush=True)
        if not ok:
            failures.append(entry["check"])

    configs = [("plain", root / "plain", None)] + [(f"loop{d}", root / "loop", d) for d in (1, 2, 3)]
    for name, model, depth in configs:
        expect = ref["runs"][name]
        results = {}
        for mode, chunk, splits in (("one_chunk", 64, []), ("token", 1, []), ("split", 4, [3])):
            cli = Cli(build, model, metallib, chunk, depth)
            want_layers = 6 if depth is None else 4 + 2 * depth
            assert cli.layers == want_layers, (cli.layers, want_layers)
            results[mode] = [cli.send({"ids": p, "max_tokens": tokens, "splits": splits,
                                       "logits": True}) for p in prompts]
            cli.close()
            for i, (got, exp) in enumerate(zip(results[mode], expect)):
                assert "error" not in got, got
                ids_ok = got["out"] == exp["ids"]
                agree = next((k for k, (a, b) in enumerate(zip(got["out"], exp["ids"]))
                              if a != b), tokens)
                # Logits are comparable while the IDs fed back agree (step agree too).
                steps = min(agree + 1, tokens)
                stats = logit_stats(got["logits"][:steps], exp["logits"][:steps])
                entry = {"check": f"{name}.{mode}.prompt{i}", "ids_equal": ids_ok,
                         "first_divergence": None if ids_ok else agree, **stats}
                if not ids_ok:
                    entry["ref_margin_at_divergence"] = margin(exp["logits"][agree])
                    entry["got"], entry["expect"] = got["out"], exp["ids"]
                record(entry, ids_ok)
        for mode in ("token", "split"):
            same = all(a["out"] == b["out"] and a["logits"] == b["logits"]
                       for a, b in zip(results["one_chunk"], results[mode]))
            record({"check": f"{name}.chunking.{mode}_vs_one_chunk", "bit_identical": same}, same)

    # Restricted heads and taps at depth 2.
    cli = Cli(build, root / "loop", metallib, 64, 2)
    blk = ref["block"]
    got = cli.send({"ids": prompts[1], "max_tokens": tokens, "logits": True,
                    "head": {"block": [blk["range"]]}})
    lo, hi = blk["range"]
    mask = np.ones(ref["vocab"], bool)
    mask[lo:hi + 1] = False
    ok = got["out"] == blk["ids"] and all(not (lo <= t <= hi) for t in got["out"])
    record({"check": "head.block", "ids_equal": got["out"] == blk["ids"], "got": got["out"],
            **logit_stats(got["logits"], blk["logits"], mask)}, ok)
    alw = ref["allow"]
    got = cli.send({"ids": prompts[1], "max_tokens": tokens, "logits": True,
                    "head": {"allow": alw["ranges"]}})
    mask = np.zeros(ref["vocab"], bool)
    for a, b in alw["ranges"]:
        mask[a:b + 1] = True
    ok = got["out"] == alw["ids"] and all(mask[t] for t in got["out"])
    record({"check": "head.allow", "ids_equal": got["out"] == alw["ids"], "got": got["out"],
            **logit_stats(got["logits"], alw["logits"], mask)}, ok)
    # The restriction persists until cleared; an empty one restores the full head.
    got = cli.send({"ids": prompts[1], "max_tokens": tokens, "head": {}})
    record({"check": "head.cleared", "ids_equal": got["out"] == ref["runs"]["loop2"][1]["ids"]},
           got["out"] == ref["runs"]["loop2"][1]["ids"])
    taps = ref["taps"]
    got = cli.send({"ids": taps["prompt"], "max_tokens": 1, "taps": taps["layers"]})
    for layer, rows in zip(taps["layers"], got["taps"]):
        stats = logit_stats(rows, taps["rows"][str(layer)])
        record({"check": f"taps.layer{layer}", **stats}, stats["max_ulp"] <= 64)
    cli.close()

    # quench-generate (plain decoding) on both checkpoints.
    for name, model, extra in (("plain", root / "plain", []), ("loop2", root / "loop", []),
                               ("loop3", root / "loop", ["--loop-depth", "3"])):
        for i, prompt in enumerate(prompts):
            run = subprocess.run([str(build / "quench-generate"), str(model), "--ids",
                                  *map(str, prompt), "--tokens", str(tokens), *extra],
                                 capture_output=True, text=True, timeout=120)
            if run.returncode:
                record({"check": f"quench-generate.{name}.prompt{i}", "error": run.stderr}, False)
                continue
            out = json.loads(run.stdout)["generated_ids"]
            ok = out == ref["runs"][name][i]["ids"]
            record({"check": f"quench-generate.{name}.prompt{i}", "ids_equal": ok, "got": out}, ok)

    print(json.dumps({"checks": len(report), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
