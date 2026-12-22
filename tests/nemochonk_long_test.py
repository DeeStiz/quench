#!/usr/bin/env python3
"""Logit gates for the NemoChonk engine past 2,048 positions (sparse attention).

Below 2,048 positions the DSA indexer selects every key, so
tests/nemochonk_engine_test.py never runs the sparse path. This test prefills
a 3,584-ID prompt (two chunks: 2,048 + 1,536) and decodes 128 IDs from position
3,584, so the prefill rows past 2,048 and every decode step attend to the
indexer's top 2,048 keys only. It compares the engine's final logits with
Quench's own CPU oracle (tools/nemochonk_reference.py through
tools/nemochonk_convert_eval.py's Converted policy, the converted weights read
back) with fp8_index_keys on, the engine's FP8 indexer-key cache format. These
numbers are agreement with that oracle, not with vLLM or Mistral's release.

The oracle also runs a dense variant of the same sequence (top-k past the
length, so every key is attended): how far dense is from sparse says how much
the gates can see of the selection. The selection gate applies only when dense
is at least DENSE_FLOOR from sparse; per-position and per-block comparisons are
reported, not gated.

Phases, never at the same time (the oracle and the engine do not fit in memory
together):
  prompts  (CPU, seconds)
  engine       (GPU; quench-build gpu --consumers-paused -- ...)
  engine-taps  (GPU, optional) decode-path taps at the last prompt row and
               quench-generate's speed at 2,048, 3,584 and 8,192 IDs
  oracle       (CPU, about 12 minutes for both variants, nice -n 10)
  compare      (CPU, seconds)

Usage (DIR defaults to build/nemochonk-long-gates):
  build/venv/bin/python -I tests/nemochonk_long_test.py prompts
  quench-build gpu --consumers-paused -- build/venv/bin/python -I tests/nemochonk_long_test.py engine
  quench-build gpu --consumers-paused -- build/venv/bin/python -I tests/nemochonk_long_test.py engine-taps
  nice -n 10 build/venv/bin/python -I tests/nemochonk_long_test.py oracle
  build/venv/bin/python -I tests/nemochonk_long_test.py compare

Test tooling only; not on the engine path.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "tests"))

import nemochonk_engine_test as G  # noqa: E402

PROMPT_IDS = 3584            # past the indexer's top-k (2,048) by 1,536 positions
STEPS = 128                  # decoded IDs, positions 3,584-3,711
# The prompt text is docs/nemochonk.md at this commit, read from Git so later
# edits to the file do not change the prompt.
PROMPT_REV = "25fcaf109c21ff8202b4e0bd64bdd6f0614d9bd4"
PROMPT_SHA = "62c0597abf2fd4dfe8146e8ea0a5bbcd54ca4873059e4842e6c4760172cef831"
SPLITS = [1024, 3000]        # engine-only check: a different chunking past 2,048

# ---- Gates, fixed before the first engine or oracle run -----------------------
# The same style and thresholds as tests/nemochonk_engine_test.py, whose
# below-2,048 run measured mean KL 0.00175 and top-1 98.0%.
GATE_MEAN_KL = 0.03          # mean KL(oracle || engine) over the 64 positions
GATE_TOP1 = 0.95             # oracle argmax == engine choice (at most 3 of 64 differ)
GATE_TIE_ORACLE = 1.5        # every disagreement a near tie on both sides
GATE_TIE_ENGINE = 0.25
GATE_SELF_KL = 0.01          # engine-only: other chunking, prefill vs decode; the
                             # argmax must match unless both sides' choices are within
                             # GATE_TIE_ENGINE of each other's top (an exact BF16 tie
                             # flipped prefill against decode at code step 50 below 2,048)
CONTROL_FACTOR = 10.0        # negative control: the oracle one position later
# Selection visibility. When the dense oracle is at least DENSE_FLOOR (mean KL,
# about five times the engine's noise below 2,048) from the sparse one, the
# engine must be closer to the sparse oracle than to the dense one. Below the
# floor the logits cannot see the selection and it stays "not verified" at
# logit level (the per-block streams at the last prompt row are saved for both
# variants and the engine's taps for a block-level look).
DENSE_FLOOR = 0.01


def cmd_prompts(a):
    import nemochonk_reference as R
    tok = R.load_tokenizer(a.converted)
    import hashlib
    import subprocess
    text = subprocess.run(["git", "-C", REPO, "show", f"{PROMPT_REV}:docs/nemochonk.md"], check=True,
                          capture_output=True, text=True).stdout[3200:]
    ids = R.text_tokens(tok, text)
    if len(ids) < PROMPT_IDS:
        raise SystemExit(f"prompt text gives {len(ids)} IDs, fewer than {PROMPT_IDS}")
    ids = ids[:PROMPT_IDS]
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if PROMPT_SHA and sha != PROMPT_SHA:
        raise SystemExit(f"prompt IDs changed: sha256 {sha}, expected {PROMPT_SHA}")
    short = R.text_tokens(tok, "The history of the printing press begins in")
    os.makedirs(a.dir, exist_ok=True)
    with open(os.path.join(a.dir, "prompts.json"), "w") as f:
        json.dump({"long": ids, "short": short, "sha256": sha}, f)
    print(f"long: {PROMPT_IDS} IDs (sha256 {sha}), short: {len(short)} IDs")
    return 0


def cmd_engine(a):
    with open(os.path.join(a.dir, "prompts.json")) as f:
        p = json.load(f)
    cli = G.Cli(a.cli)
    t = time.time()
    opened = cli({"open": {"model": a.converted, "metallib": a.metallib, "capacity": 65536, "chunk": 2048}})
    out = {"open_s": time.time() - t, "device_bytes": opened["device_bytes"], "runs": {}}
    d = a.dir

    def run(tag, ids, n, **kw):
        r = cli(dict({"ids": ids, "max_tokens": n, "dump": os.path.join(d, tag)}, **kw))
        out["runs"][tag] = {k: r[k] for k in ("out", "generated", "chunks", "first_id_s", "decode_s", "scratch")}
        return r

    assert p["sha256"] == PROMPT_SHA, "rerun the prompts phase"
    run("short", p["short"], 16)
    run("long", p["long"], STEPS)
    run("short-again", p["short"], 16)
    run("long-split", p["long"], 1, splits=SPLITS)
    run("long-prefill32", p["long"] + out["runs"]["long"]["out"][:32], 1)
    # Per-block taps of the last prompt row, for a block-level comparison.
    run("long-taps", p["long"], 1, taps=[0])
    cli.close()
    with open(os.path.join(d, "engine.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}))
    for tag, r in out["runs"].items():
        print(tag, r["generated"], r["chunks"], round(r["first_id_s"], 3), round(r["decode_s"], 3), r["scratch"])
    return 0


def cmd_engine_taps(a):
    """GPU, after the gates: the decode path's taps at the last prompt row, and
    quench-generate's speed on the same prompt (docs/nemochonk.md)."""
    with open(os.path.join(a.dir, "prompts.json")) as f:
        p = json.load(f)
    assert p["sha256"] == PROMPT_SHA, "rerun the prompts phase"
    cli = G.Cli(a.cli)
    cli({"open": {"model": a.converted, "metallib": a.metallib, "capacity": 65536, "chunk": 2048}})
    # Prefill all but the last prompt ID, then force it: the decode graph runs
    # position 3,583, the row the oracle saved.
    r = cli({"ids": p["long"][:-1], "max_tokens": 2, "force": [p["long"][-1]], "taps": [0],
             "dump": os.path.join(a.dir, "long-dectaps")})
    print("decode taps: out", r["out"])
    cli.close()
    gen = os.path.join(os.path.dirname(a.cli), "quench-generate")
    failed = 0
    # Prompts cut from or repeating the gate prompt; two fresh processes each.
    for n, tokens in ((PROMPT_IDS, STEPS), (2048, 64), (8192, 64)):
        ids = (p["long"] * 3)[:n]
        for run in range(2):
            g = subprocess.run([gen, a.converted, "--ids-stdin", "--tokens", str(tokens), "--chunk", "2048",
                                "--metallib", a.metallib], input=json.dumps(ids), capture_output=True, text=True)
            with open(os.path.join(a.dir, f"generate-{n}-{run}.log"), "w") as f:
                f.write(g.stdout + g.stderr)
            failed |= g.returncode != 0
            j = json.loads(g.stdout[g.stdout.index("{"):]) if g.returncode == 0 and "{" in g.stdout else {}
            print(f"quench-generate {n} IDs + {tokens}, run {run}: exit {g.returncode}",
                  {k: j.get(k) for k in ("first_id_s", "decode_tokens_s", "native_variants",
                                         "metal_allocated_bytes", "thermal")}, flush=True)
    return 1 if failed else 0


def cmd_oracle(a):
    import torch
    import nemochonk_convert_eval as CE
    import nemochonk_reference as R
    with open(os.path.join(a.dir, "prompts.json")) as f:
        p = json.load(f)
    with open(os.path.join(a.dir, "engine.json")) as f:
        eng = json.load(f)

    class Model(CE.Model):
        def _attn(self, b, W, x, v):
            if not v.name.endswith("-dense"):
                return super()._attn(b, W, x, v)
            k = self.cfg.dsa_topk
            self.cfg.dsa_topk = 1 << 30
            try:
                return super()._attn(b, W, x, v)
            finally:
                self.cfg.dsa_topk = k

    model = Model(a.model, a.converted, a.threads)
    model.opts.fp8_index_keys = True  # the engine's FP8 indexer-key cache
    assert model.cfg.dsa_topk == 2048, model.cfg.dsa_topk
    conv = CE.Converted()
    seq = p["long"] + eng["runs"]["long"]["out"][:STEPS - 1]
    names = ["long"] + ([] if a.no_dense else ["long-dense"])
    variants = [R.Variant(n, conv, tokens=torch.tensor([seq])) for n in names]
    P = len(p["long"])
    blocks, E = len(model.cfg.blocks), model.cfg.n_experts
    streams, keys, pending = {}, {}, []
    orig = model._route

    def route(W, xs, allowed=None):  # router keys of the last prompt row
        pending.append((torch.sigmoid(xs[P - 1:P] @ W["gate"].T) + W["router_bias"])[0].numpy())
        return orig(W, xs, allowed)

    def on_block(b, v, s):
        v.cache.pop(b.index, None)
        row = s[0, P - 1].reshape(-1).numpy()
        streams.setdefault(v.name, np.zeros((blocks, row.size), np.float32))[b.index] = row
        k = keys.setdefault(v.name, np.zeros((blocks, E), np.float32))
        if b.ffn == "moe":
            k[b.index] = pending.pop(0)

    model._route = route
    model.on_block = on_block
    t = time.time()
    hidden = model.forward(None, variants)
    t_blocks = time.time() - t
    model.head = model.out.matrix("output")
    out = {n: model.converted_logits(h[0, P - 1:P - 1 + STEPS]).numpy().astype(np.float32)
           for n, h in zip(names, hidden)}
    np.savez(os.path.join(a.dir, "oracle.npz"), **out)
    np.savez(os.path.join(a.dir, "oracle-taps.npz"), **{f"streams-{n}": streams[n] for n in names},
             **{f"keys-{n}": keys[n] for n in names})
    print(f"oracle: {len(seq)} positions x {len(names)} variants, {t_blocks:.0f} s over 40 blocks, "
          f"{time.time() - t:.0f} s total")
    return 0


def cmd_compare(a):
    with open(os.path.join(a.dir, "prompts.json")) as f:
        p = json.load(f)
    with open(os.path.join(a.dir, "engine.json")) as f:
        eng = json.load(f)
    orc = np.load(os.path.join(a.dir, "oracle.npz"))
    o = orc["long"]
    vocab = o.shape[1]
    failures = []

    def gate(name, ok, **kw):
        print(("PASS " if ok else "FAIL ") + name + "  " + json.dumps(kw))
        if not ok:
            failures.append(name)

    def logits(tag):
        return G.read_logits(os.path.join(a.dir, tag + ".logits"), vocab)

    e = logits("long")
    chosen = np.array(eng["runs"]["long"]["out"][:STEPS])
    assert e.shape == o.shape == (STEPS, vocab), (e.shape, o.shape)
    k = G.kl(o, e)
    agree = o.argmax(-1) == chosen
    prefix = int(np.argmin(agree)) if not agree.all() else STEPS
    gap = o.max(-1) - o[np.arange(STEPS), chosen]
    eng_margin = e[np.arange(STEPS), chosen] - e[np.arange(STEPS), o.argmax(-1)]
    worst_gap = float(gap[~agree].max()) if (~agree).any() else 0.0
    worst_eng = float(eng_margin[~agree].max()) if (~agree).any() else 0.0
    row = dict(ids=len(p["long"]), kl_mean=float(k.mean()), kl_max=float(k.max()),
               kl_p95=float(np.quantile(k, 0.95)), top1=float(agree.mean()), greedy_prefix=prefix,
               disagreements=int((~agree).sum()), worst_disagreement_gap=worst_gap,
               worst_engine_margin=worst_eng,
               disagreement_steps=[int(i) for i in np.nonzero(~agree)[0]])
    gate(f"long: mean KL <= {GATE_MEAN_KL}", row["kl_mean"] <= GATE_MEAN_KL, **row)
    gate(f"long: top-1 >= {GATE_TOP1}", row["top1"] >= GATE_TOP1, top1=round(row["top1"], 4))
    gate(f"long: every disagreement is a near tie (oracle gap < {GATE_TIE_ORACLE}, engine margin "
         f"<= {GATE_TIE_ENGINE})", worst_gap < GATE_TIE_ORACLE and worst_eng <= GATE_TIE_ENGINE,
         worst_gap=round(worst_gap, 4), worst_engine_margin=round(worst_eng, 4))

    same = (eng["runs"]["short-again"]["out"] == eng["runs"]["short"]["out"] and
            np.array_equal(logits("short-again"), logits("short")))
    gate("reset: the short prompt after the long request repeats its IDs and logits bit for bit", same)
    for name, x, y in ((f"long prompt split at {SPLITS} vs chunks of 2,048", logits("long-split")[0], e[0]),
                       ("prefill of prompt + 32 IDs vs decode step 32", logits("long-prefill32")[0], e[32])):
        kk = float(G.kl(x[None], y[None])[0])
        tie = x.max() - x[y.argmax()] <= GATE_TIE_ENGINE and y.max() - y[x.argmax()] <= GATE_TIE_ENGINE
        gate(f"{name}: KL <= {GATE_SELF_KL}, same argmax or a tie within {GATE_TIE_ENGINE}",
             kk <= GATE_SELF_KL and (x.argmax() == y.argmax() or tie),
             kl=kk, max_abs=float(np.abs(x - y).max()), same_argmax=bool(x.argmax() == y.argmax()))

    sk = float(G.kl(o[1:], e[:-1]).mean())
    st = float((o[1:].argmax(-1) == chosen[:-1]).mean())
    gate(f"negative control, the oracle one position later: fails mean KL by {CONTROL_FACTOR}x and top-1",
         sk > CONTROL_FACTOR * GATE_MEAN_KL and st < GATE_TOP1, kl=round(sk, 4), top1=round(st, 4))

    dense = {}
    if "long-dense" in orc.files:
        dz = orc["long-dense"]
        dense = dict(
            kl_sparse_dense=float(G.kl(o, dz).mean()),
            top1_sparse_dense=float((o.argmax(-1) == dz.argmax(-1)).mean()),
            kl_dense_engine=float(G.kl(dz, e).mean()),
            top1_dense_engine=float((dz.argmax(-1) == chosen).mean()))
        print("REPORT dense oracle (every key attended): " + json.dumps(dense))
        ks, kd, ksd = k, G.kl(dz, e), G.kl(o, dz)
        flips = np.nonzero(o.argmax(-1) != dz.argmax(-1))[0]
        far = np.argsort(-ksd)[:16]
        per_pos = dict(closer_to_sparse=int((ks < kd).sum()), positions=STEPS,
                       far16_kl_sparse=float(ks[far].mean()), far16_kl_dense=float(kd[far].mean()),
                       far16_closer_to_sparse=int((ks[far] < kd[far]).sum()),
                       argmax_flips=[int(i) for i in flips],
                       engine_took_sparse=int((chosen[flips] == o[flips].argmax(-1)).sum()),
                       engine_took_dense=int((chosen[flips] == dz[flips].argmax(-1)).sum()))
        dense["per_position"] = per_pos
        print("REPORT per position, not gated: " + json.dumps(per_pos))
        if dense["kl_sparse_dense"] >= DENSE_FLOOR:
            gate(f"selection: engine closer to the sparse oracle than the dense one (dense is "
                 f"{dense['kl_sparse_dense']:.4f} >= {DENSE_FLOOR} from sparse)",
                 row["kl_mean"] < dense["kl_dense_engine"], sparse=round(row["kl_mean"], 6),
                 dense=round(dense["kl_dense_engine"], 6))
        else:
            print(f"NOTE selection: dense is {dense['kl_sparse_dense']:.4f} < {DENSE_FLOOR} from sparse; "
                  "the logits cannot see the selection (not verified at logit level)")


    # Block-level look at the last prompt row (position 3,583): the engine's
    # taps (prefill, and with the engine-taps phase decode) against the sparse
    # and dense oracles. Reported, not gated.
    taps_path = os.path.join(a.dir, "long-taps.taps")
    otaps = os.path.join(a.dir, "oracle-taps.npz")
    blocks_report = []
    if os.path.exists(taps_path) and os.path.exists(otaps):
        meta = json.load(open(os.path.join(a.converted, "quench_nemochonk.json")))
        dims = meta["dims"]
        S = dims["residual"]["streams"] * dims["dim"]
        ot = np.load(otaps)
        taps = np.fromfile(taps_path, np.uint16).view(np.float32).reshape(len(meta["blocks"]), -1)

        def rel(x, y):  # RMS of the difference over the RMS of the oracle's row
            return float(np.linalg.norm(x - y) / np.linalg.norm(y))

        dec_path = os.path.join(a.dir, "long-dectaps.taps")
        dec = (np.fromfile(dec_path, np.uint16).view(np.float32).reshape(len(meta["blocks"]), -1)
               if os.path.exists(dec_path) else None)
        for b, blk in enumerate(meta["blocks"]):
            e_s, sp = taps[b][:S], ot["streams-long"][b]
            line = dict(block=b, kind=blk["mixer"] + ("+" + blk["ffn"] if blk["ffn"] else ""),
                        engine_sparse=round(rel(e_s, sp), 5))
            if "streams-long-dense" in ot.files:
                dn = ot["streams-long-dense"][b]
                line.update(engine_dense=round(rel(e_s, dn), 5), sparse_dense=round(rel(sp, dn), 5))
                if dec is not None:
                    line.update(decode_sparse=round(rel(dec[b][:S], sp), 5),
                                decode_dense=round(rel(dec[b][:S], dn), 5),
                                decode_prefill=round(rel(dec[b][:S], e_s), 5))
            blocks_report.append(line)
            if blk["mixer"] != "gdp" or b == len(meta["blocks"]) - 1:
                print("REPORT streams " + json.dumps(line))

    res = {"long": row, "dense": dense, "blocks": blocks_report, "failures": failures,
           "gates": dict(mean_kl=GATE_MEAN_KL, top1=GATE_TOP1, tie_oracle=GATE_TIE_ORACLE,
                         tie_engine=GATE_TIE_ENGINE, self_kl=GATE_SELF_KL, control_factor=CONTROL_FACTOR,
                         dense_floor=DENSE_FLOOR)}
    with open(os.path.join(a.dir, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("nemochonk long-context gates: " + ("ok" if not failures else f"{len(failures)} FAILED"))
    return 1 if failures else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=("prompts", "engine", "engine-taps", "oracle", "compare"))
    ap.add_argument("--dir", default=os.path.join(REPO, "build", "nemochonk-long-gates"))
    ap.add_argument("--converted", default=G.CONVERTED)
    ap.add_argument("--model", default=G.ORIGINAL, help="the original checkpoint (the oracle's configuration)")
    ap.add_argument("--cli", default=os.path.join(REPO, "build", "qwen35_cli"))
    ap.add_argument("--metallib", default=os.path.join(REPO, "build", "stages.metallib"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--no-dense", action="store_true", help="skip the dense diagnostic variant")
    a = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "engine": cmd_engine, "engine-taps": cmd_engine_taps, "oracle": cmd_oracle,
            "compare": cmd_compare}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
