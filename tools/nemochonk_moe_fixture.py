"""Fixture for the Metal latent MoE test (tests/nemochonk_moe_test.py).

Usage: build/venv/bin/python -I tools/nemochonk_moe_fixture.py --model DIR --out build/nemochonk_moe

Runs Quench's Python oracle (tools/nemochonk_reference.py) over the first
blocks of NemoChonk only (up to the last chosen block) and captures, for each
chosen MoE block, the three F32 residual streams at the block input (what the
shortcut reader reads) and after the mixer's write (what the shared expert's
reader reads), and the oracle's MoE update with the checkpoint's own weights.

It then requantises the block's MoE weights to the formats the Metal kernels
read and reruns the oracle's own MoE code (Model._read, rms_norm, Model._route,
Model._experts, Model._dense, as Model.run_blocks calls them) with them:

- routed experts (from MXFP4) at 2, 3 or 4 bits by expert ID (ID mod 3: q2g128a,
  q3g128c, q4g128c, the study's free affine with clip search), BF16 scale and
  bias per 128 codes, packed in the pinned layout (docs/nemochonk.md#expert-layout);
- router gate q8g64; latent down and up projections and the shared expert
  q4g64 (MLX's rule), from the BF16 source as the study's requantising policies do;
- norms BF16, read logits and router bias F32 as stored.

Weights are dequantised exactly, code * scale + bias in F32 (one rounding),
which is what the decode kernels compute; the matrix-unit kernels round each
weight to BF16 on top. The reader outputs (the router and latent input, the
shared expert's input) are rounded to BF16 before the rest of the block, as the
kernels store them. Saved per block: inputs, packed weights, routing (IDs,
weights, the 10th-to-11th key margin), the reference update and its parts, the
update with the router bias dropped (a negative control) and the gap to the
checkpoint's own weights.

Test tooling only: CPU, float32, under nice; nothing here is on the engine path.
"""
import argparse
import json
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
    "final newlines. Collapse and truncate the given text to fit in the given width. "
    "A ferry leaves the north pier every forty minutes between six in the morning and ten at "
    "night; on Sundays the first crossing is at eight. Tickets bought on board cost a little "
    "more than those from the machine by the gate, which takes cards and coins but not notes. "
    "Bicycles travel free, though the crew may ask riders to wait for the next boat when the "
    "deck is full. In winter the timetable thins out and the last return leaves at half past "
    "seven, so check the board before planning an evening on the island. "
    "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
    "            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n"
    "The function merges two sorted lists in linear time; it keeps equal elements in their "
    "original order, so the sort built on it is stable. "
    "Bread dough needs flour, water, salt and yeast. Mix them until no dry flour remains, rest "
    "the dough for half an hour, then fold it every thirty minutes for two hours. Shape it, let "
    "it rise until it springs back slowly when pressed, and bake it in a hot oven with steam "
    "for the first fifteen minutes. A loaf is done when its base sounds hollow. "
    "Le train de nuit part de la gare a vingt-deux heures et arrive a l'aube; les couchettes "
    "sont reservees a l'avance. Der Zug hat Verspaetung, weil ein Signal ausgefallen ist. "
    "In 1969 the first message on the network was meant to be LOGIN, but the system crashed "
    "after two letters. Prime numbers below fifty: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, "
    "41, 43, 47. The sum of the first hundred integers is 5050, as the schoolboy story goes. "
    "Volcanic soil is often fertile because it is rich in minerals released as the rock "
    "weathers, which is why vineyards and orchards cling to the slopes of active mountains. "
    "When a request fails, retry it with exponential backoff and a little random jitter, and "
    "give up after a fixed number of attempts so that a broken dependency cannot stall the "
    "whole queue. Log the final error with enough context to reproduce it."
)

MATS = {"gate": 8, "routed_expert_down_proj": 4, "routed_expert_up_proj": 4,
        "shared_experts.w1": 4, "shared_experts.w2": 4}
SMALL = {"sc_read", "ffn_read", "router_bias", "sc_norm", "ffn_norm", "latent_norm"}
EXPERT_FMT = [(2, "a"), (3, "c"), (4, "c")]  # by expert ID mod 3


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.float().bfloat16().float()


def bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.float().bfloat16().view(torch.int16).numpy().view(np.uint16)


def pack_stream(codes: np.ndarray, bits: int) -> np.ndarray:
    """(rows, cols) codes -> (rows, cols*bits/32) uint32, one LSB-first stream per row."""
    rows, cols = codes.shape
    c = codes.astype(np.uint64).reshape(rows, cols // 32, 32)
    words = np.zeros((rows, cols // 32, bits), np.uint64)
    for i in range(32):
        k, sh = divmod(i * bits, 32)
        words[:, :, k] |= (c[:, :, i] << np.uint64(sh)) & np.uint64(0xFFFFFFFF)
        if sh + bits > 32:
            words[:, :, k + 1] |= c[:, :, i] >> np.uint64(32 - sh)
    return words.astype(np.uint32).reshape(rows, cols * bits // 32)


def quantize_mlx(w: torch.Tensor, bits: int, group: int = 64):
    """MLX's affine rule (the study's affine(), clip off): codes, BF16 scale and
    bias, and the exact dequantisation code * scale + bias (one F32 rounding)."""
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
    q = torch.clamp(torch.round((x - bias) / scale), 0, n)
    s16, b16 = bf16_round(scale), bf16_round(bias)
    deq = (q.double() * s16.double() + b16.double()).float().reshape(N, K)
    codes = pack_stream(q.reshape(N, K).to(torch.int64).numpy(), bits)
    return codes, bf16_bits(s16.reshape(N, -1)), bf16_bits(b16.reshape(N, -1)), deq


def quantize_free(w: torch.Tensor, bits: int, mode: str, group: int = 128):
    """The study's affine_free() with codes: BF16 scale (hi - lo) / n and bias lo
    per group, over the clip pairs of mode 'c' or 'a', least squared error kept.
    w [..., rows, cols]. Returns codes [..., rows, cols] (uint8), scale and bias
    bits [..., rows, cols / group], and code * scale + bias in F32."""
    shape = w.shape
    x = w.reshape(-1, group).float()
    n = float((1 << bits) - 1)
    lo0 = x.amin(-1, keepdim=True)
    hi0 = x.amax(-1, keepdim=True)
    if mode == "c":
        pairs = [(r, r) for r in (1.0, 0.9, 0.8, 0.7, 0.6)]
    else:
        pairs = [(a, b) for a in (1.0, 0.85, 0.7, 0.55) for b in (1.0, 0.85, 0.7, 0.55)]
    best = None
    for a, b in pairs:
        lo, hi = lo0 * a, hi0 * b
        scale = ((hi - lo) / n).clamp_min(1e-8).bfloat16().float()
        bias = lo.bfloat16().float()
        q = torch.clamp(torch.round((x - bias) / scale), 0, n)
        y = q * scale + bias
        err = (y - x).pow(2).sum(-1, keepdim=True)
        if best is None:
            best = [q, scale, bias, y, err]
        else:
            better = err < best[4]
            for i, t in enumerate((q, scale, bias, y, err)):
                best[i] = torch.where(better, t, best[i])
    q, scale, bias, y, _ = best
    gshape = (*shape[:-1], shape[-1] // group)
    return (q.to(torch.uint8).reshape(shape).numpy(), bf16_bits(scale.reshape(gshape)),
            bf16_bits(bias.reshape(gshape)), y.reshape(shape))


class Experts(R.Policy):
    """Routed experts at 2, 3 or 4 bits by expert ID; the rest untouched (the
    fixture passes requantised matrices itself)."""

    name = "moe-fixture"

    def expert_format(self, block, expert):
        bits, mode = EXPERT_FMT[expert % 3]
        return f"q{bits}g128{mode}"

    def expert(self, fmt, w):
        return quantize_free(w, int(fmt[1]), fmt[-1])[3]


class Source(R.Policy):
    """BF16 source matrices (no FP8 rounding), as the study's requantising policies see them."""

    name = "source"
    requantizes = True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="3,4", help="MoE blocks to capture")
    ap.add_argument("--ids", type=int, default=512, help="prompt IDs (BOS + text, truncated)")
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
        assert c.blocks[i].ffn == "moe", f"block {i} has no MoE"
    c.blocks = c.blocks[:last + 1]

    tok = R.load_tokenizer(args.model)
    ids = R.text_tokens(tok, TEXT)[:args.ids]
    N = len(ids)
    assert N == args.ids, f"text gives only {N} IDs"
    print(f"{N} IDs", file=sys.stderr)

    # Capture the streams at each block's input and every stream write.
    state = {"block": 0}
    before, writes = {}, {}
    write = model._write

    def write_hook(streams, update, wl, rl, v):
        o = write(streams, update, wl, rl, v)
        if state["block"] in want:
            writes.setdefault(state["block"], []).append((update[0].clone(), o[0].clone()))
        return o

    def on_block(b, v, s):
        state["block"] = b.index + 1
        if b.index + 1 in want:
            before[b.index + 1] = s[0].clone()

    model._write = write_hook
    model.on_block = on_block
    t0 = time.time()
    variant = R.Variant("reference", R.Policy())
    model.embed(torch.tensor([ids]), [variant])
    if 0 in want:
        before[0] = variant.streams[0].clone()
    model.run_blocks([variant])
    model._write, model.on_block = write, None
    print(f"oracle through block {last}: {time.time() - t0:.1f} s, "
          f"read {model.ck.bytes_read / 2**30:.2f} GiB", file=sys.stderr)

    meta = {"ids": ids, "blocks": [], "eps": c.eps, "dim": c.dim, "latent": c.latent,
            "hidden": c.expert_hidden, "shared_hidden": None, "experts": c.n_experts,
            "topk": c.topk, "streams": c.streams, "routed_scale": c.routed_scale,
            "clamp": c.clamp, "expert_formats": [f"q{b}g128{m}" for b, m in EXPERT_FMT]}
    pol = Experts()
    for i in want:
        b = c.blocks[i]
        t1 = time.time()
        W = model.load_block(b, [Source()])["source"]
        s_in, s_mid = before[i], writes[i][0][1]
        u_ref = writes[i][1][0]  # the MoE update, checkpoint weights, F32 input
        a = {}
        Wq = dict(W)
        for name, bits in MATS.items():
            codes, scales, biases, deq = quantize_mlx(W[name], bits)
            key = name.replace("shared_experts.", "shared_").replace("routed_expert_", "")
            a[f"{key}.codes"], a[f"{key}.scales"], a[f"{key}.biases"] = codes, scales, biases
            Wq[name] = deq
        for k in ("sc_norm", "ffn_norm", "latent_norm"):
            Wq[k] = bf16_round(W[k])
            a[k] = bf16_bits(W[k])
        for k in ("sc_read", "ffn_read", "router_bias"):
            a[k] = W[k].float().numpy()
        meta["shared_hidden"] = int(W["shared_experts.w1"].shape[0])

        # The reference, with the oracle's own pieces in run_blocks' order.
        v = R.Variant("q", pol)
        sc_f32 = R.rms_norm(model._read(s_in, Wq["sc_read"]), Wq["sc_norm"], c.eps)
        sc = bf16_round(sc_f32)
        xf = bf16_round(R.rms_norm(model._read(s_mid, Wq["ffn_read"]), Wq["ffn_norm"], c.eps))

        def moe(Wr):
            rid, rw = model._route(Wr, sc)
            lat = sc @ Wq["routed_expert_down_proj"].T
            acc = model._experts(b, [(v, lat, rid, rw)], chunk=4)[0]
            routed = R.rms_norm(acc, Wq["latent_norm"], c.eps) @ Wq["routed_expert_up_proj"].T
            return rid, rw, lat, acc, routed

        rid, rw, lat, acc, routed = moe(Wq)
        shared = model._dense(Wq, xf, v, "shared_experts")
        u = routed + shared
        scores = torch.sigmoid(sc @ Wq["gate"].T)
        keys = (scores + Wq["router_bias"]).sort(-1, descending=True).values
        a["margin"] = (keys[:, c.topk - 1] - keys[:, c.topk]).numpy()
        a["ids_f32"] = model._route(Wq, sc_f32)[0].numpy().astype(np.int32)
        Wnb = dict(Wq)
        Wnb["router_bias"] = torch.zeros_like(Wq["router_bias"])
        nb_ids, _, _, _, nb_routed = moe(Wnb)
        a["ids_nobias"] = nb_ids.numpy().astype(np.int32)
        a["u_nobias"] = (nb_routed + shared).numpy()
        a.update(s_in=s_in.numpy(), s_mid=s_mid.numpy(), sc=sc.numpy(), xf=xf.numpy(),
                 ids=rid.numpy().astype(np.int32), wts=rw.numpy(), lat=lat.numpy(),
                 acc=acc.numpy(), routed=routed.numpy(), shared=shared.numpy(), u=u.numpy(),
                 u_ref=u_ref.numpy())

        # Every expert of the layer, packed: up codes then down codes, in ID order.
        p = f"layers.{b.ffn_at}.experts."
        bits = np.array([EXPERT_FMT[e % 3][0] for e in range(c.n_experts)], np.uint8)
        table = np.zeros((c.n_experts, 5), np.uint32)
        word = value = 0
        checked = 0
        with open(out / f"experts{i:02d}.codes", "wb") as fc, open(out / f"experts{i:02d}.sb", "wb") as fs:
            for e0 in range(0, c.n_experts, 8):
                es = list(range(e0, min(e0 + 8, c.n_experts)))
                raw = model.ck.read_many([f"{p}{e}.{m}.{s}" for e in es for m in ("w1", "w2")
                                          for s in ("weight", "weight_scale")])
                for e in es:
                    nb, mode = EXPERT_FMT[e % 3]
                    rec = [nb, word, value, 0, 0]
                    for j, m in enumerate(("w1", "w2")):
                        w = R.dequant_mxfp4(raw[f"{p}{e}.{m}.weight"], raw[f"{p}{e}.{m}.weight_scale"])
                        q, s16, b16, deq = quantize_free(w, nb, mode)
                        if checked < 6 and j == 0:  # the policy's stacked call gives the same weights
                            assert torch.equal(pol.expert(pol.expert_format(i, e), w[None])[0], deq)
                            checked += 1
                        words = pack_stream(q, nb)
                        if j:
                            rec[3], rec[4] = word, value
                        fc.write(words.tobytes())
                        fs.write(s16.tobytes())
                        fs.write(b16.tobytes())
                        word += words.size
                        value += s16.size + b16.size
                    table[e] = rec
                del raw
        a["expert_bits"], a["table"] = bits, table
        np.savez(out / f"block{i:02d}.npz", **a)
        gap = float((u - u_ref).abs().max() / u_ref.abs().max())
        sel = np.bincount(bits[rid.numpy().ravel()], minlength=5)[2:5].tolist()
        flips = int((np.sort(a["ids_f32"], 1) != np.sort(a["ids"], 1)).any(1).sum())
        print(f"block {i}: {time.time() - t1:.1f} s; |u| max {float(u.abs().max()):.3f}; "
              f"quantisation gap (max diff / max ref) {gap:.4f}; slots at 2/3/4 bits {sel}; "
              f"rows whose top-10 moves with BF16 reader output {flips}; "
              f"smallest margin {float(a['margin'].min()):.3g}", file=sys.stderr)
        meta["blocks"].append({"index": i, "file": f"block{i:02d}.npz",
                               "codes": f"experts{i:02d}.codes", "scales": f"experts{i:02d}.sb",
                               "code_words": int(word), "scale_values": int(value),
                               "quant_gap": gap, "slots_by_bits": sel, "bf16_reader_flips": flips})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
