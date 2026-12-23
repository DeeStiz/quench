"""Fixture for the Metal sparse attention test (tests/nemochonk_attn_test.py).

Usage: build/venv/bin/python -I tools/nemochonk_attn_fixture.py --model DIR --out build/nemochonk_attn

Runs Quench's Python oracle (tools/nemochonk_reference.py) over real text up
to the first attention block (blocks 0-2 are GDP with dense FFNs, so no
routed experts are read), captures that block's mixer input on N IDs (4,100
by default, so rows past 2,048 have keys for the indexer to drop) and stops
before its MoE. It then requantises the block's matrices to the formats the
Metal kernels read, from the checkpoint's BF16 tensors as the study's
requantising policies do (the FP8 qscales are not applied):

- wq, wk, wv, wo, indexer wq_b and wk: q4g64 (MLX affine, BF16 scale and bias);
- indexer weights_proj: q8g64;
- indexer q_input_norm and k_norm weights and biases: BF16.

It reruns the oracle's own Model._attn with those weights dequantised exactly
as the kernels do (bf16(code * scale + bias)), on the BF16-rounded input,
with FP8 indexer keys (Options.fp8_index_keys, the Metal cache format), and
saves:

- main: top-k 2,048 on all N rows: output, K, V and indexer-key caches, the
  oracle's selection and indexer scores for every row that sees more than
  2,048 keys;
- dense: the same with no top-k (how much the selection changes the output);
- f32keys: indexer keys left in float32 (selection overlap; not gated);
- small: top-k 64 on the first 320 rows, so most rows drop keys, with its
  selection, scores and a dense run;
- gap: the checkpoint's own weights (FP8-rounded where it has qscales) and
  float32 input, the quantisation gap;
- negative controls: the query heads read dim-major ([256, 16] instead of
  [16, 256]) and the indexer query heads read dim-major ([128, 4]);
- emu: not an oracle; the Metal path's own BF16 and FP8 rounding of the
  indexer keys and scores redone on the CPU, so the test can show where the
  indexer's gap to the oracle comes from.

Test tooling only: CPU, float32, under nice; nothing here is on the engine path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_reference as R  # noqa: E402

PIN = "fe91bd2752400ff462f29c404d831d27b98017be"  # text source commit
TEXT_FILES = ["docs/memory-planning.md", "docs/nemochonk.md", "docs/server.md", "docs/experiments.md"]

MATS4 = ["attention.wq", "attention.wk", "attention.wv", "attention.wo",
         "attention.indexer.wq_b", "attention.indexer.wk"]
MATS8 = ["attention.indexer.weights_proj"]
SMALL = ["q_input_norm.w", "q_input_norm.b", "k_norm.w", "k_norm.b"]
KEY = {"attention.wq": "wq", "attention.wk": "wk", "attention.wv": "wv", "attention.wo": "wo",
       "attention.indexer.wq_b": "iq", "attention.indexer.wk": "ik",
       "attention.indexer.weights_proj": "iw"}


class Stop(Exception):
    pass


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.float().bfloat16().float()


def bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.float().bfloat16().view(torch.int16).numpy().view(np.uint16)


def quantize(w: torch.Tensor, bits: int, group: int = 64):
    """MLX affine quantisation (the study's affine(): the larger-magnitude edge
    is exact, BF16 scale and bias). Returns packed uint32 codes [N, K*bits/32],
    BF16 scale and bias bits [N, K/group] and the weights dequantised as the
    kernel does: bf16(fma(code, scale, bias)). Copied from
    tools/nemochonk_gdp_fixture.py."""
    N, K = w.shape
    x = w.float().reshape(N, K // group, group)
    n = float((1 << bits) - 1)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    mask = lo.abs() > hi.abs()
    scale = ((hi - lo) / n).clamp_min(1e-7)
    scale = torch.where(mask, scale, -scale)
    edge = torch.where(mask, lo, hi)
    q0 = torch.round(edge / scale)
    scale = torch.where(q0 != 0, edge / q0, scale)
    bias = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    q = torch.clamp(torch.round((x - bias) / scale), 0, n).to(torch.int64)
    s16, b16 = bf16_round(scale), bf16_round(bias)
    deq = (q.double() * s16.double() + b16.double()).float()
    deq = bf16_round(deq).reshape(N, K)
    per = 32 // bits
    codes = q.reshape(N, K // per, per)
    packed = torch.zeros(N, K // per, dtype=torch.int64)
    for i in range(per):
        packed |= codes[:, :, i] << (bits * i)
    return (packed.numpy().astype(np.uint32), bf16_bits(s16.reshape(N, -1)),
            bf16_bits(b16.reshape(N, -1)), deq)


def dim_major(w: torch.Tensor, heads: int) -> torch.Tensor:
    """Rows of a [heads * d, K] projection read as [d, heads]: the negative
    control's layout."""
    d = w.shape[0] // heads
    perm = torch.arange(w.shape[0]).view(d, heads).T.reshape(-1)
    return w[perm]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=-1, help="attention block (default: the first)")
    ap.add_argument("--ids", type=int, default=4100, help="prompt IDs (BOS + text, truncated)")
    ap.add_argument("--small-rows", type=int, default=320)
    ap.add_argument("--small-topk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = R.Model(args.model, R.Options(fp8_index_keys=True), threads=args.threads)
    c = model.cfg
    bi = args.block if args.block >= 0 else next(b.index for b in c.blocks if b.mixer == "attn")
    blk = c.blocks[bi]
    assert blk.mixer == "attn" and blk.has_indexer, f"block {bi} is not attention with an indexer"
    for b in c.blocks[:bi + 1]:
        print(f"block {b.index}: {b.mixer} ffn={b.ffn}", file=sys.stderr)
    c.blocks = c.blocks[:bi + 1]
    topk = c.dsa_topk

    root = Path(__file__).resolve().parent.parent
    text = "\n\n".join(subprocess.run(["git", "-C", str(root), "show", f"{PIN}:{f}"], check=True,
                                       capture_output=True, text=True).stdout for f in TEXT_FILES)
    tok = R.load_tokenizer(args.model)
    ids = R.text_tokens(tok, text)[:args.ids]
    N = len(ids)
    assert N > topk + 64, f"only {N} IDs; need more than {topk + 64}"
    print(f"{N} IDs from {', '.join(TEXT_FILES)} at {PIN}", file=sys.stderr)

    captured = {}
    attn = model._attn

    def hook(b, W, x, v):
        if b.index == bi:
            captured["W"] = {k: W[k].clone() for k in MATS4 + MATS8 + SMALL}
            captured["x"] = x[0].clone()
            raise Stop
        return attn(b, W, x, v)

    model._attn = hook
    t0 = time.time()
    variant = R.Variant("reference", R.Policy())
    model.embed(torch.tensor([ids]), [variant])
    try:
        model.run_blocks([variant])
        raise SystemExit("the hook did not fire")
    except Stop:
        pass
    model._attn = attn
    print(f"oracle up to block {bi}'s attention: {time.time() - t0:.1f} s, "
          f"read {model.ck.bytes_read / 2**30:.2f} GiB", file=sys.stderr)

    W, x = captured["W"], captured["x"]
    arrays = {}
    Wq = dict(W)
    for name in MATS4 + MATS8:
        src = model.ck.read(f"layers.{blk.mix}.{name}.weight").float()
        codes, scales, biases, deq = quantize(src, 8 if name in MATS8 else 4)
        k = KEY[name]
        arrays[f"{k}.codes"], arrays[f"{k}.scales"], arrays[f"{k}.biases"] = codes, scales, biases
        Wq[name] = deq
    for k in SMALL:
        Wq[k] = bf16_round(W[k])
        arrays[k] = bf16_bits(W[k])
    xb = bf16_round(x)
    arrays["x"] = bf16_bits(xb)

    def run(xs, k, Wv=Wq, fp8=True):
        """The oracle's _attn on xs with top-k k; returns the output, the
        cache and the oracle's selection (None when dense)."""
        v = R.Variant("q", R.Policy())
        saved = c.dsa_topk, model.opts.fp8_index_keys
        c.dsa_topk, model.opts.fp8_index_keys = k, fp8
        sel = []
        orig = model._indexer_select

        def capture(*a):
            s = orig(*a)
            sel.append(s)
            return s

        model._indexer_select = capture
        try:
            u = model._attn(blk, Wv, xs[None], v)[0]
        finally:
            c.dsa_topk, model.opts.fp8_index_keys = saved
            del model._indexer_select
        return u, v.cache[blk.index], (sel[0][0] if sel else None)

    def scores(Wv, xs, KI):
        """The oracle's indexer score (as _indexer_select computes it), every
        row against every key, future keys -inf."""
        T = xs.shape[0]
        qi = R.layer_norm(xs, Wv["q_input_norm.w"], Wv["q_input_norm.b"], c.dsa_eps) @ \
            Wv["attention.indexer.wq_b"].T
        qi = qi.view(T, c.dsa_heads, c.dsa_dim)
        wts = (xs @ Wv["attention.indexer.weights_proj"].T) * (c.dsa_dim ** -0.5 * c.dsa_heads ** -0.5)
        s = torch.einsum("thd,ld->thl", qi, KI).relu()
        s = torch.einsum("thl,th->tl", s, wts)
        causal = torch.arange(T)[None, :] <= torch.arange(T)[:, None]
        return s.masked_fill(~causal, float("-inf"))

    def indices(sel, first):
        """[rows, k] ascending positions of a boolean selection's rows from first."""
        rows = sel[first:]
        k = int(rows[0].sum())
        idx = torch.nonzero(rows)[:, 1].view(rows.shape[0], k)
        return idx.numpy().astype(np.int32)

    t0 = time.time()
    u, st, sel = run(xb, topk)
    arrays["u.main"] = u.numpy()
    arrays["K"], arrays["V"], arrays["KI"] = st["K"][0].numpy(), st["V"][0].numpy(), st["KI"][0].numpy()
    arrays["sel.main"] = indices(sel, topk)
    sc = scores(Wq, xb, st["KI"][0])
    arrays["scores.main"] = sc[topk:].numpy()
    # The recomputed scores must give the oracle's selection.
    again = torch.sort(sc[topk:], dim=-1, descending=True, stable=True).indices[:, :topk]
    assert np.array_equal(np.sort(again.numpy(), -1), arrays["sel.main"]), "score recomputation drifted"
    arrays["u.dense"] = run(xb, 1 << 30)[0].numpy()
    u32, _, sel32 = run(xb, topk, fp8=False)
    arrays["u.f32keys"] = u32.numpy()
    arrays["sel.f32keys"] = indices(sel32, topk)
    arrays["u.gap"] = run(x, topk, Wv=W)[0].numpy()
    Wn = dict(Wq)
    Wn["attention.wq"] = dim_major(Wq["attention.wq"], c.n_heads)
    arrays["u.neg_q"] = run(xb, topk, Wv=Wn)[0].numpy()

    S, k = args.small_rows, args.small_topk
    us, sts, sels = run(xb[:S], k)
    arrays["u.small"] = us.numpy()
    arrays["sel.small"] = indices(sels, k)
    arrays["scores.small"] = scores(Wq, xb[:S], sts["KI"][0])[k:].numpy()
    arrays["u.small_dense"] = run(xb[:S], 1 << 30)[0].numpy()
    Wn = dict(Wq)
    Wn["attention.indexer.wq_b"] = dim_major(Wq["attention.indexer.wq_b"], c.dsa_heads)
    arrays["u.small_neg_index"] = run(xb[:S], k, Wv=Wn)[0].numpy()

    # The Metal path's own rounding on the CPU (not an oracle): BF16 after
    # the LayerNorm and after each indexer projection, the key LayerNorm on
    # the BF16 projection, then FP8. The GPU test compares the kernels with
    # this to show that the indexer's gap to the oracle is that rounding.
    xn = bf16_round(R.layer_norm(xb, Wq["q_input_norm.w"], Wq["q_input_norm.b"], c.dsa_eps))
    qe = bf16_round(xn @ Wq["attention.indexer.wq_b"].T).view(N, c.dsa_heads, c.dsa_dim)
    we = bf16_round(xb @ Wq["attention.indexer.weights_proj"].T) * (c.dsa_dim ** -0.5 * c.dsa_heads ** -0.5)
    kp = bf16_round(xb @ Wq["attention.indexer.wk"].T)
    ke = R.fp8_block(R.layer_norm(kp, Wq["k_norm.w"], Wq["k_norm.b"], c.dsa_eps), 128)
    arrays["emu.KI"] = ke.numpy()

    def emu_scores(first, T):
        s = torch.einsum("thd,ld->thl", qe[first:T], ke[:T]).relu()
        s = torch.einsum("thl,th->tl", s, we[first:T])
        causal = torch.arange(T)[None, :] <= torch.arange(first, T)[:, None]
        return s.masked_fill(~causal, float("-inf"))

    arrays["emu.scores.main"] = emu_scores(topk, N).numpy()
    arrays["emu.scores.small"] = emu_scores(k, S).numpy()
    print(f"oracle reruns: {time.time() - t0:.1f} s", file=sys.stderr)

    np.savez(out / "block.npz", **arrays)

    def rel(a, b, first=0):
        a, b = a[first:], b[first:]
        return float(np.abs(a - b).max() / np.abs(b).max())

    main_u = arrays["u.main"]
    fin = np.isfinite(arrays["scores.main"])
    overlap = float(np.mean([len(np.intersect1d(a, b)) / topk
                             for a, b in zip(arrays["sel.main"], arrays["sel.f32keys"])]))
    meta = {"ids": ids, "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "text": {"commit": PIN, "files": TEXT_FILES}, "block": bi, "sublayer": blk.mix,
            "dim": c.dim, "heads": c.n_heads, "head_dim": c.head_dim,
            "index_heads": c.dsa_heads, "index_dim": c.dsa_dim, "topk": topk, "eps": c.dsa_eps,
            "small_rows": S, "small_topk": k,
            "diagnostics": {
                "dense_vs_sparse_rows_past_topk": rel(arrays["u.dense"], main_u, topk),
                "f32keys_vs_fp8keys_rows_past_topk": rel(arrays["u.f32keys"], main_u, topk),
                "f32keys_selection_overlap": overlap,
                "small_dense_vs_sparse": rel(arrays["u.small_dense"], arrays["u.small"], k),
                "quant_gap": rel(main_u, arrays["u.gap"]),
                "emulated_index_keys_equal": float(np.mean(arrays["emu.KI"] == arrays["KI"])),
                "emulated_scores_vs_oracle": rel(arrays["emu.scores.main"][fin], arrays["scores.main"][fin]),
            }}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    for kk, vv in meta["diagnostics"].items():
        print(f"{kk}: {vv:.5f}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
