"""Fixture for the Metal wide residual test (tests/nemochonk_residual_test.py).

Usage: build/venv/bin/python -I tools/nemochonk_residual_fixture.py --model DIR --out build/nemochonk_residual

Quench's Python oracle (tools/nemochonk_reference.py) is the reference
throughout; nothing here is compared with Mistral's implementation.

1. The oracle over all 40 blocks on 512 IDs with the checkpoint's weights
   (Model.run_blocks unchanged). Saved: the streams after blocks 0 to 4, the
   final streams, the readout before the final norm and after it (as
   Model.final_hidden computes them), and two stream writes as the oracle made
   them (block 0's mixer write and block 3's MoE write) for the writer alone.
2. Blocks 0 to 4 (GDP + dense, GDP + dense, GDP, attention + MoE, GDP + MoE)
   requantised to what the Metal kernels read, and rerun as one chain from the
   embedding with the oracle's own pieces in Model.run_blocks' order
   (Model._read, rms_norm, _gdp, _attn, _write, _dense, _route, _experts):
   - the embedding rows of the prompt's IDs, q4g64 (MLX's rule), dequantised
     exactly (code * scale + bias in F32), as ncr_embed computes;
   - GDP, attention, dense, latent and shared-expert matrices q4g64, decay,
     beta and the indexer's weights_proj q8g64, dequantised as the
     q35_affine_linear and affine_staged kernels do (bf16(fma(code, scale,
     bias)));
   - the router gate q8g64 and the routed experts (from MXFP4, 2, 3 or 4 bits
     by expert ID mod 3, the study's free affine) dequantised exactly, as
     ncm_router_logits and the decode experts do;
   - norms BF16, read, write and retention logits, the router bias, A_log and
     dt_bias F32 as loaded.
   Every value a kernel stores in BF16 at a block boundary is rounded to BF16
   here: each reader's output (mixer, shortcut, FFN), the mixer's output, the
   dense FFN's output, and the MoE's routed and shared outputs before their F32
   sum. The streams stay F32.
3. A self-check of that composition: the same chain without the rounding and
   with the checkpoint's weights must reproduce step 1's streams after blocks 0
   to 4 (printed and saved; the test reports it).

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
import nemochonk_gdp_fixture as GF  # noqa: E402
import nemochonk_moe_fixture as MF  # noqa: E402

CHAIN = 5  # blocks 0 .. 4
GDP4 = ["attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.wo"]
GDP8 = ["attention.w_decay", "attention.w_beta"]
ATTN4 = ["attention.wq", "attention.wk", "attention.wv", "attention.wo",
         "attention.indexer.wq_b", "attention.indexer.wk"]
ATTN8 = ["attention.indexer.weights_proj"]
ATTN_KEY = {"attention.wq": "wq", "attention.wk": "wk", "attention.wv": "wv",
            "attention.wo": "wo", "attention.indexer.wq_b": "iq", "attention.indexer.wk": "ik",
            "attention.indexer.weights_proj": "iw"}
MOE_Q4 = {"routed_expert_down_proj": "down_proj", "routed_expert_up_proj": "up_proj",
          "shared_experts.w1": "shared_w1", "shared_experts.w2": "shared_w2"}
bf16_round, bf16_bits = MF.bf16_round, MF.bf16_bits


def ident(t):
    return t


def step(model, b, W, s, v, rnd):
    """One block in Model.run_blocks' order on streams s [1, T, S, D]. rnd
    rounds what the kernels store in BF16. Returns the block's arrays."""
    c = model.cfg
    r = bf16_round if rnd else ident
    out = {}
    x = r(R.rms_norm(model._read(s, W["attn_read"]), W["attn_norm"], c.eps))
    xsc = None
    if b.ffn == "moe":
        xsc = r(R.rms_norm(model._read(s, W["sc_read"]), W["sc_norm"], c.eps))
    u = r(model._gdp(b, W, x, v) if b.mixer == "gdp" else model._attn(b, W, x, v))
    mid = model._write(s, u, W["attn_write"], W["attn_keep"], v)
    out.update(u_mix=u[0], mid=mid[0])
    if b.ffn is None:
        out["s"] = mid[0]
        return mid, out
    xf = r(R.rms_norm(model._read(mid, W["ffn_read"]), W["ffn_norm"], c.eps))
    if b.ffn == "dense":
        u2 = r(model._dense(W, xf, v, "ffn.ffn"))
    else:
        xs = xsc.reshape(-1, xsc.shape[-1])
        ids, wts = model._route(W, xs)
        lat = xs @ W["routed_expert_down_proj"].T
        acc = model._experts(b, [(v, lat, ids, wts)])[0]
        routed = R.rms_norm(acc, W["latent_norm"], c.eps) @ W["routed_expert_up_proj"].T
        shared = model._dense(W, xf, v, "shared_experts")
        u2 = r(routed.view(*xf.shape[:-1], -1)) + r(shared)
        keys = (torch.sigmoid(xs @ W["gate"].T) + W["router_bias"]).sort(-1, descending=True).values
        out.update(ids=ids.numpy().astype(np.int32),
                   margin=(keys[:, c.topk - 1] - keys[:, c.topk]).numpy())
    s2 = model._write(mid, u2, W["ffn_write"], W["ffn_keep"], v)
    out.update(u_ffn=u2[0], s=s2[0])
    return s2, out


def pack_experts(model, b, out, i, pol):
    """Every expert of block b's layer, as tools/nemochonk_moe_fixture.py packs
    them: up codes then down codes in ID order (2/3/4 bits by ID mod 3), BF16
    scales then biases. Returns (bits, table, code words, scale values)."""
    c = model.cfg
    p = f"layers.{b.ffn_at}.experts."
    bits = np.array([MF.EXPERT_FMT[e % 3][0] for e in range(c.n_experts)], np.uint8)
    table = np.zeros((c.n_experts, 5), np.uint32)
    word = value = 0
    checked = 0
    with open(out / f"experts{i:02d}.codes", "wb") as fc, open(out / f"experts{i:02d}.sb", "wb") as fs:
        for e0 in range(0, c.n_experts, 8):
            es = list(range(e0, min(e0 + 8, c.n_experts)))
            raw = model.ck.read_many([f"{p}{e}.{m}.{s}" for e in es for m in ("w1", "w2")
                                      for s in ("weight", "weight_scale")])
            for e in es:
                nb, mode = MF.EXPERT_FMT[e % 3]
                rec = [nb, word, value, 0, 0]
                for j, m in enumerate(("w1", "w2")):
                    w = R.dequant_mxfp4(raw[f"{p}{e}.{m}.weight"], raw[f"{p}{e}.{m}.weight_scale"])
                    q, s16, b16, deq = MF.quantize_free(w, nb, mode)
                    if checked < 6 and j == 0:  # the policy gives the same weights
                        assert torch.equal(pol.expert(pol.expert_format(i, e), w[None])[0], deq)
                        checked += 1
                    words = MF.pack_stream(q, nb)
                    if j:
                        rec[3], rec[4] = word, value
                    fc.write(words.tobytes())
                    fs.write(s16.tobytes())
                    fs.write(b16.tobytes())
                    word += words.size
                    value += s16.size + b16.size
                table[e] = rec
            del raw
    return bits, table, int(word), int(value)


def requantise(model, b, W, out, a, pol):
    """Block b's weights as the kernels read them: arrays into a, the weights
    the reference uses returned."""
    Wq = dict(W)

    def q35(name, key, bits):
        codes, scales, biases, deq = GF.quantize(W[name], bits)
        a[f"{key}.codes"], a[f"{key}.scales"], a[f"{key}.biases"] = codes, scales, biases
        Wq[name] = deq

    for k in ("attn_read", "attn_write", "attn_keep"):
        a[k] = W[k].float().numpy()
    Wq["attn_norm"] = bf16_round(W["attn_norm"])
    a["attn_norm"] = bf16_bits(W["attn_norm"])
    if b.ffn is not None:
        for k in ("ffn_read", "ffn_write", "ffn_keep"):
            a[k] = W[k].float().numpy()
        Wq["ffn_norm"] = bf16_round(W["ffn_norm"])
        a["ffn_norm"] = bf16_bits(W["ffn_norm"])
    if b.mixer == "gdp":
        for name in GDP4:
            q35(name, name.split(".")[-1], 4)
        for name in GDP8:
            q35(name, name.split(".")[-1], 8)
        for k in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
            Wq[k] = bf16_round(W[k])
        a["conv_w"] = bf16_bits(torch.cat([Wq["q_conv1d"], Wq["k_conv1d"], Wq["v_conv1d"]], 0))
        a["o_norm"] = bf16_bits(Wq["o_norm"])
        a["A_log"] = W["A_log"].float().numpy()
        a["dt_bias"] = W["dt_bias"].float().numpy()
    else:
        assert b.has_indexer
        for name in ATTN4:
            q35(name, ATTN_KEY[name], 4)
        for name in ATTN8:
            q35(name, ATTN_KEY[name], 8)
        for k in ("q_input_norm.w", "q_input_norm.b", "k_norm.w", "k_norm.b"):
            Wq[k] = bf16_round(W[k])
            a[k] = bf16_bits(W[k])
    if b.ffn == "dense":
        q35("ffn.ffn.w1", "w1", 4)
        q35("ffn.ffn.w2", "w2", 4)
    elif b.ffn == "moe":
        codes, scales, biases, deq = MF.quantize_mlx(W["gate"], 8)
        a["gate.codes"], a["gate.scales"], a["gate.biases"] = codes, scales, biases
        Wq["gate"] = deq
        for name, key in MOE_Q4.items():
            q35(name, key, 4)
        for k in ("sc_norm", "latent_norm"):
            Wq[k] = bf16_round(W[k])
            a[k] = bf16_bits(W[k])
        a["sc_read"] = W["sc_read"].float().numpy()
        a["router_bias"] = W["router_bias"].float().numpy()
        bits, table, words, values = pack_experts(model, b, out, b.index, pol)
        a["expert_bits"], a["table"] = bits, table
        a["code_words"], a["scale_values"] = np.array(words), np.array(values)
    return Wq


def rel(got, ref):
    return float((got - ref).abs().max() / ref.abs().max())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", type=int, default=512, help="prompt IDs (BOS + text, truncated)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = R.Model(args.model, R.Options(), threads=args.threads)
    c = model.cfg
    blocks = c.blocks[:CHAIN]
    shapes = [(b.mixer, b.ffn) for b in blocks]
    print(f"chain: {shapes}", file=sys.stderr)
    assert shapes == [("gdp", "dense"), ("gdp", "dense"), ("gdp", None), ("attn", "moe"),
                      ("gdp", "moe")], shapes
    tok = R.load_tokenizer(args.model)
    ids = R.text_tokens(tok, MF.TEXT)[:args.ids]
    N = len(ids)
    assert N == args.ids, f"text gives only {N} IDs"
    tokens = torch.tensor([ids])

    # 1. The oracle over all 40 blocks, checkpoint weights.
    after, writes = {}, {}
    state = {"block": 0, "n": 0}
    write = model._write

    def write_hook(streams, update, wl, rl, v):
        o = write(streams, update, wl, rl, v)
        key = (state["block"], state["n"])
        state["n"] += 1
        if key in ((0, 0), (3, 1)):  # block 0's mixer write, block 3's MoE write
            writes[key] = dict(src=streams[0].clone(), u=update[0].clone(), wl=wl.clone(),
                               rl=rl.clone(), out=o[0].clone(),
                               out_bf16=write(streams, bf16_round(update), wl, rl, v)[0].clone())
        return o

    def on_block(b, v, s):
        if b.index < CHAIN:
            after[b.index] = s[0].clone()
        state["block"], state["n"] = b.index + 1, 0

    model._write, model.on_block = write_hook, on_block
    t0 = time.time()
    ref = R.Variant("reference", R.Policy())
    model.embed(tokens, [ref])
    model.run_blocks([ref])
    model._write, model.on_block = write, None
    final = ref.streams[0].clone()
    logit = model.ck.read("wide_residual_readout.read_logit").float()
    norm = model.ck.read("norm.weight").float()
    pre = model._read(final, logit)
    hidden = model.final_hidden([ref])[0][0]
    print(f"final_hidden against rms_norm(readout): "
          f"{float((hidden - R.rms_norm(pre, norm, c.eps)).abs().max()):.3g}", file=sys.stderr)
    print(f"oracle over {len(c.blocks)} blocks: {time.time() - t0:.1f} s, "
          f"read {model.ck.bytes_read / 2**30:.1f} GiB", file=sys.stderr)
    np.savez(out / "final.npz", streams=final.numpy(), pre=pre.numpy(), normed=hidden.numpy(),
             readout_logit=logit.numpy(), norm=bf16_bits(norm))
    wa = {}
    for (bi, n), d in writes.items():
        for k, t in d.items():
            wa[f"b{bi}w{n}.{k}"] = t.float().numpy()
    np.savez(out / "writes.npz", **wa)
    del ref

    # 2 and 3. The chain, requantised and rounded, and the self-check.
    uniq = sorted(set(ids))
    rows = model.ck.rows("tok_embeddings.weight", torch.tensor(uniq)).float()
    codes, scales, biases, emb = MF.quantize_mlx(rows, 4)
    remap = np.searchsorted(np.array(uniq), np.array(ids)).astype(np.uint32)
    np.savez(out / "embed.npz", codes=codes, scales=scales, biases=biases, ids=remap,
             table_ids=np.array(uniq, np.int32))
    S = c.streams
    s_q = emb[torch.from_numpy(remap.astype(np.int64))][None, :, None, :].repeat(1, 1, S, 1)
    base = R.Variant("base", R.Policy())
    model.embed(tokens, [base])
    s_b = base.streams
    pol = MF.Experts()
    vq = R.Variant("q", pol)
    meta = {"ids": ids, "dim": c.dim, "streams": S, "eps": c.eps,
            "max_forget": c.max_forget, "clamp": c.clamp, "dense_hidden": None,
            "gdp": {"H": c.gdp_heads, "Dk": c.gdp_qk, "Dv": c.gdp_v, "J": c.gdp_h,
                    "conv": c.gdp_conv},
            "attn": {"heads": c.n_heads, "head_dim": c.head_dim, "index_heads": c.dsa_heads,
                     "index_dim": c.dsa_dim, "topk": c.dsa_topk, "eps": c.dsa_eps},
            "moe": {"latent": c.latent, "hidden": c.expert_hidden, "experts": c.n_experts,
                    "topk": c.topk, "routed_scale": c.routed_scale, "shared_hidden": None},
            "blocks": []}
    for b in blocks:
        t1 = time.time()
        Wb = model.load_block(b, [R.Policy()])[R.Policy().key()]
        s_b, ob = step(model, b, Wb, s_b, base, False)
        selfcheck = rel(ob["s"], after[b.index])
        del Wb
        a = {}
        W = model.load_block(b, [MF.Source()])["source"]
        Wq = requantise(model, b, W, out, a, pol)
        if b.ffn == "dense":
            meta["dense_hidden"] = int(W["ffn.ffn.w1"].shape[0])
        if b.ffn == "moe":
            meta["moe"]["shared_hidden"] = int(W["shared_experts.w1"].shape[0])
        del W
        s_prev = s_q[0].clone()
        s_q, oq = step(model, b, Wq, s_q, vq, True)
        for k, t in oq.items():
            a[f"ref.{k}"] = t.numpy() if isinstance(t, torch.Tensor) else t
        a["ref.s_in"] = s_prev.numpy()
        a["ref.ck"] = after[b.index].numpy()  # checkpoint weights, unrounded
        np.savez(out / f"block{b.index:02d}.npz", **a)
        info = {"index": b.index, "mixer": b.mixer, "ffn": b.ffn or "none",
                "file": f"block{b.index:02d}.npz", "selfcheck_max_rel": selfcheck,
                "quant_gap_streams": rel(oq["s"], after[b.index])}
        if b.ffn == "moe":
            info.update(codes=f"experts{b.index:02d}.codes", scales=f"experts{b.index:02d}.sb",
                        min_margin=float(oq["margin"].min()),
                        rows_margin_below_1e4=int((oq["margin"] < 1e-4).sum()))
        meta["blocks"].append(info)
        print(f"block {b.index} {b.mixer}+{b.ffn}: {time.time() - t1:.1f} s; self-check "
              f"{selfcheck:.3g}; |s| max {float(oq['s'].abs().max()):.1f}; quantisation gap "
              f"{info['quant_gap_streams']:.4f}"
              + (f"; smallest routing margin {info['min_margin']:.3g}" if b.ffn == "moe" else ""),
              file=sys.stderr)
        del Wq
    hq = R.rms_norm(model._read(s_q[0], logit), norm, c.eps)
    np.savez(out / "chain_readout.npz", pre=model._read(s_q[0], logit).numpy(), normed=hq.numpy())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
