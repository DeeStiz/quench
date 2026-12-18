#!/usr/bin/env python3
"""Bisect an engine-vs-oracle divergence block by block (NemoChonk).

For each probe (prompt name, step) from tests/nemochonk_engine_test.py's run
directory, compares the last row after every block in three runs:

  decode   the engine decoding the prompt to that step (taps of the step's graph)
  prefill  the engine prefilling the prompt plus the engine's IDs up to the step
  oracle   Quench's CPU oracle teacher-forced on the same IDs (Converted policy)

It prints each block's largest stream difference (relative to the larger
side's largest value), and for MoE blocks the top-10 routing sets, their
10th/11th key margins (sigmoid score + router bias) and the swapped experts.

Phases (never at the same time; the oracle and the engine do not fit together):
  quench-build gpu --consumers-paused -- build/venv/bin/python -I tools/nemochonk_tap_bisect.py engine
  nice -n 10 build/venv/bin/python -I tools/nemochonk_tap_bisect.py oracle
  build/venv/bin/python -I tools/nemochonk_tap_bisect.py compare

The engine's taps (set_taps in src/nemochonk.c) are F32 rows of
nk_tap_width values a block: the S streams, then router logits [experts],
chosen IDs [topk] and weights [topk]. Test tooling only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "tests"))
import nemochonk_engine_test as T  # noqa: E402

PROBES = (("code", 50, []), ("long", 7, T.LONG_SPLITS))


def load(a):
    with open(os.path.join(a.dir, "prompts.json")) as f:
        p = {r["name"]: r for r in json.load(f)}
    with open(os.path.join(a.dir, "engine.json")) as f:
        eng = json.load(f)
    return p, eng


def cmd_engine(a):
    p, eng = load(a)
    cli = T.Cli(a.cli)
    cli({"open": {"model": a.converted, "metallib": a.metallib, "capacity": 4096, "chunk": 2048}})
    for name, k, splits in PROBES:
        out = eng["runs"][name]["out"]
        r = cli({"ids": p[name]["ids"], "max_tokens": k + 1, "splits": splits, "taps": [0],
                 "dump": os.path.join(a.dir, f"tap-{name}-dec{k}")})
        print(name, "decode repeats the gate run:", r["out"] == out[:k + 1])
        r = cli({"ids": p[name]["ids"] + out[:k], "max_tokens": 1, "taps": [0],
                 "dump": os.path.join(a.dir, f"tap-{name}-pre{k}")})
        print(name, "prefill chooses", r["out"])
    cli.close()
    return 0


def cmd_oracle(a):
    import torch
    import nemochonk_convert_eval as CE
    import nemochonk_reference as R
    p, eng = load(a)
    model = CE.Model(a.model, a.converted, a.threads)
    conv = CE.Converted()
    variants = [R.Variant(n, conv, tokens=torch.tensor([p[n]["ids"] + eng["runs"][n]["out"][:k]]))
                for n, k, _ in PROBES]
    blocks, S, E = len(model.cfg.blocks), None, model.cfg.n_experts
    keys, streams, pending = {}, {}, []
    orig = model._route

    def route(W, xs, allowed=None):
        pending.append((torch.sigmoid(xs[-1:] @ W["gate"].T) + W["router_bias"])[0].numpy())
        return orig(W, xs, allowed)

    def on_block(b, v, s):
        v.cache.pop(b.index, None)
        row = s[0, -1].reshape(-1).numpy()
        streams.setdefault(v.name, np.zeros((blocks, row.size), np.float32))[b.index] = row
        k = keys.setdefault(v.name, np.zeros((blocks, E), np.float32))
        if b.ffn == "moe":
            k[b.index] = pending.pop(0)

    model._route = route
    model.on_block = on_block
    t = time.time()
    hidden = model.forward(None, variants)
    model.head = model.out.matrix("output")
    for (n, k, _), h in zip(PROBES, hidden):
        lg = model.converted_logits(h[0, -1:])[0].numpy()
        np.savez(os.path.join(a.dir, f"oracle-taps-{n}.npz"), streams=streams[n], keys=keys[n], logits=lg)
        print(n, "oracle argmax", int(lg.argmax()))
    print(f"oracle: {time.time() - t:.0f} s")
    return 0


def cmd_compare(a):
    from safetensors.numpy import safe_open
    meta = json.load(open(os.path.join(a.converted, "quench_nemochonk.json")))
    index = json.load(open(os.path.join(a.converted, "model.safetensors.index.json")))["weight_map"]
    d = meta["dims"]
    S, E, K = d["residual"]["streams"] * d["dim"], d["moe"]["experts"], d["moe"]["topk"]

    def bias(layer):
        n = f"layers.{layer}.router_biases"
        with safe_open(os.path.join(a.converted, index[n]), "numpy") as f:
            return f.get_tensor(n).astype(np.float64)

    def rel(x, y):
        return float(np.abs(x - y).max() / max(np.abs(x).max(), np.abs(y).max()))

    def top(key):
        order = np.argsort(-key, kind="stable")
        return set(order[:K].tolist()), float(key[order[K - 1]] - key[order[K]])

    for name, k, _ in PROBES:
        taps = {t: np.fromfile(os.path.join(a.dir, f"tap-{name}-{t}{k}.taps"), np.uint16)
                .view(np.float32).reshape(len(meta["blocks"]), -1) for t in ("dec", "pre")}
        orc = np.load(os.path.join(a.dir, f"oracle-taps-{name}.npz"))
        print(f"== {name} step {k}")
        first = None
        for b, blk in enumerate(meta["blocks"]):
            dec, pre, ors = taps["dec"][b], taps["pre"][b], orc["streams"][b]
            line = dict(block=b, kind=blk["mixer"] + ("+" + blk["ffn"] if blk["ffn"] else ""),
                        dec_pre=round(rel(dec[:S], pre[:S]), 5), dec_orc=round(rel(dec[:S], ors), 5),
                        pre_orc=round(rel(pre[:S], ors), 5))
            if blk["ffn"] == "moe":
                bb = bias(blk["ffn_layer"])
                kd = 1 / (1 + np.exp(-dec[S:S + E].astype(np.float64))) + bb
                kp = 1 / (1 + np.exp(-pre[S:S + E].astype(np.float64))) + bb
                ko = orc["keys"][b].astype(np.float64)
                (sd, md), (sp, mp), (so, mo) = top(kd), top(kp), top(ko)
                line.update(margins=[round(md, 6), round(mp, 6), round(mo, 6)])
                if not (sd == sp == so):
                    swapped = sorted((sd | sp | so) - (sd & sp & so))
                    line.update(dec_eq_orc=sd == so, pre_eq_orc=sp == so,
                                keys={e: [round(float(x[e]), 6) for x in (kd, kp, ko)] for e in swapped})
                    if first is None:
                        first = b
            print(json.dumps(line))
        print(f"{name}: first routing difference at block {first}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=("engine", "oracle", "compare"))
    ap.add_argument("--dir", default=os.path.join(REPO, "build", "nemochonk-engine-gates"))
    ap.add_argument("--converted", default=T.CONVERTED)
    ap.add_argument("--model", default=T.ORIGINAL)
    ap.add_argument("--cli", default=os.path.join(REPO, "build", "qwen35_cli"))
    ap.add_argument("--metallib", default=os.path.join(REPO, "build", "stages.metallib"))
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    return {"engine": cmd_engine, "oracle": cmd_oracle, "compare": cmd_compare}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
