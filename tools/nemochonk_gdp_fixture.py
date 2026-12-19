"""Fixture for the Metal GDP mixer test (tests/nemochonk_gdp_test.py).

Usage: build/venv/bin/python -I tools/nemochonk_gdp_fixture.py --model DIR --out build/nemochonk_gdp

Runs Quench's Python oracle (tools/nemochonk_reference.py) over the first
blocks of NemoChonk only (up to the last chosen block), captures each chosen GDP
block's mixer input and output, then requantises that block's weights to the
formats the Metal kernels read:

- wq, wk, wv, wo_gate, wo: q4g64 (MLX affine, BF16 scale and bias);
- w_decay, w_beta: q8g64;
- conv weights and o_norm: BF16; A_log and dt_bias: F32.

It reruns the oracle's own GDP code (Model._gdp) with those weights
dequantised exactly as the kernels do (bf16(code * scale + bias)) on the
BF16-rounded input, for every prefix length the test uses, so the GPU test
compares against the same weights and inputs. Saved per block: the packed
weights, the input, the quantised-weight outputs and final states per prefix,
the oracle's output with the checkpoint's own weights (the quantisation gap)
and a negative control (the Householder-major k/v/beta layout).

Test tooling only: CPU, float32, under nice; nothing here is on the engine path.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_reference as R  # noqa: E402

TEXT = (
    "The textwrap module provides some convenience functions, as well as TextWrapper, "
    "the class that does all the work. If you're just wrapping or filling one or two text "
    "strings, the convenience functions should be good enough; otherwise, you should use an "
    "instance of TextWrapper for efficiency. Wraps the single paragraph in text (a string) "
    "so every line is at most width characters long. Returns a list of output lines, without "
    "final newlines. Optional keyword arguments correspond to the instance attributes of "
    "TextWrapper, documented below. See the TextWrapper.wrap() method for additional details "
    "on how wrap() behaves. Collapse and truncate the given text to fit in the given width. "
    "First the whitespace in text is collapsed (all whitespace is replaced by single spaces). "
    "If the result fits in the width, it is returned. Otherwise, enough words are dropped from "
    "the end so that the remaining words plus the placeholder fit within width."
)

MATS4 = ["attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.wo"]
MATS8 = ["attention.w_decay", "attention.w_beta"]


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.float().bfloat16().float()


def bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.float().bfloat16().view(torch.int16).numpy().view(np.uint16)


def quantize(w: torch.Tensor, bits: int, group: int = 64):
    """MLX affine quantisation (the study's affine(): the larger-magnitude edge
    is exact, BF16 scale and bias). Returns packed uint32 codes [N, K*bits/32],
    BF16 scale and bias bits [N, K/group] and the weights dequantised as the
    kernel does: bf16(fma(code, scale, bias))."""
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
    # fma in f64 is exact here (8-bit code times 8-bit mantissa), then the
    # single f32 rounding the kernel's fma makes, then its BF16 rounding.
    deq = (q.double() * s16.double() + b16.double()).float()
    deq = bf16_round(deq).reshape(N, K)
    per = 32 // bits
    codes = q.reshape(N, K // per, per)
    packed = torch.zeros(N, K // per, dtype=torch.int64)
    for i in range(per):
        packed |= codes[:, :, i] << (bits * i)
    return (packed.to(torch.int64).numpy().astype(np.uint32), bf16_bits(s16.reshape(N, -1)),
            bf16_bits(b16.reshape(N, -1)), deq)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="0,1,4", help="GDP blocks to capture")
    ap.add_argument("--ids", type=int, default=160, help="prompt IDs (BOS + text, truncated)")
    ap.add_argument("--lengths", default="1,2,3,7,8,9,21,64,100",
                    help="prefix lengths whose outputs and states are saved")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = R.Model(args.model, R.Options(), threads=args.threads)
    c = model.cfg
    want = [int(x) for x in args.blocks.split(",")]
    last = max(want)
    for b in c.blocks[:last + 1]:
        print(f"block {b.index}: {b.mixer} ffn={b.ffn}", file=sys.stderr)
    for i in want:
        assert c.blocks[i].mixer == "gdp", f"block {i} is not GDP"
    c.blocks = c.blocks[:last + 1]

    tok = R.load_tokenizer(args.model)
    ids = R.text_tokens(tok, TEXT)[:args.ids]
    N = len(ids)
    lengths = sorted({int(x) for x in args.lengths.split(",") if int(x) <= N} | {N})
    print(f"{N} IDs; prefix lengths {lengths}", file=sys.stderr)

    captured = {}
    gdp = model._gdp

    def hook(b, W, x, v):
        u = gdp(b, W, x, v)
        if b.index in want:
            keep = {k: W[k].clone() for k in MATS4 + MATS8 +
                    ["q_conv1d", "k_conv1d", "v_conv1d", "o_norm", "A_log", "dt_bias"]}
            captured[b.index] = (b, keep, x[0].clone(), u[0].clone())
        return u

    model._gdp = hook
    t0 = time.time()
    variant = R.Variant("reference", R.Policy())
    model.embed(torch.tensor([ids]), [variant])
    model.run_blocks([variant])
    print(f"oracle through block {last}: {time.time() - t0:.1f} s, "
          f"read {model.ck.bytes_read / 2**30:.2f} GiB", file=sys.stderr)
    model._gdp = gdp

    meta = {"ids": ids, "lengths": lengths, "blocks": [], "eps": c.eps,
            "H": c.gdp_heads, "Dk": c.gdp_qk, "Dv": c.gdp_v, "J": c.gdp_h,
            "conv": c.gdp_conv, "dim": int(captured[want[0]][2].shape[-1])}
    for i in want:
        b, W, x, u_ref = captured[i]
        arrays = {}
        Wq = dict(W)
        for name, bits in [(m, 4) for m in MATS4] + [(m, 8) for m in MATS8]:
            codes, scales, biases, deq = quantize(W[name], bits)
            key = name.split(".")[-1]
            arrays[f"{key}.codes"], arrays[f"{key}.scales"], arrays[f"{key}.biases"] = codes, scales, biases
            Wq[name] = deq
        for k in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
            Wq[k] = bf16_round(W[k])
        conv_w = torch.cat([Wq["q_conv1d"], Wq["k_conv1d"], Wq["v_conv1d"]], 0)
        arrays["conv_w"] = bf16_bits(conv_w)
        arrays["o_norm"] = bf16_bits(Wq["o_norm"])
        arrays["A_log"] = W["A_log"].float().numpy()
        arrays["dt_bias"] = W["dt_bias"].float().numpy()
        xb = bf16_round(x)
        arrays["x"] = bf16_bits(xb)
        arrays["u_ref"] = u_ref.float().numpy()  # checkpoint weights, f32 input

        def run(xs, layout="head"):
            v = R.Variant("q", R.Policy())
            saved = model.opts.k_layout
            model.opts.k_layout = layout
            try:
                y = model._gdp(b, Wq, xs[None], v)[0]
            finally:
                model.opts.k_layout = saved
            st = v.cache[b.index]
            return y, st["S"][0], st["conv"][0]

        for T in lengths:
            y, S, conv = run(xb[:T])
            arrays[f"u.{T}"] = y.float().numpy()
            arrays[f"S.{T}"] = S.float().numpy()  # [H, Dv, Dk]
            arrays[f"conv.{T}"] = conv.float().numpy()  # [conv - 1, C], pre-activation inputs
        arrays["u_neg"] = run(xb, "householder")[0].float().numpy()
        np.savez(out / f"block{i:02d}.npz", **arrays)
        full = arrays[f"u.{N}"]
        gap = float(np.abs(full - arrays["u_ref"]).max() / np.abs(arrays["u_ref"]).max())
        print(f"block {i}: |u| max {np.abs(full).max():.3f}; quantisation gap "
              f"(max diff / max ref) {gap:.4f}", file=sys.stderr)
        meta["blocks"].append({"index": i, "file": f"block{i:02d}.npz", "quant_gap": gap})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
