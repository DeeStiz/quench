#!/usr/bin/env python3
"""The requantisation study's KL eval with the converted checkpoint's bytes.

Usage: build/venv/bin/python -I tools/nemochonk_convert_eval.py --model SRC --out DST
       [--results build/nemochonk-study/results_converted.json]

Runs Quench's Python oracle (tools/nemochonk_reference.py) once over the study's
nine eval rows and its twelve held-out chat prompts with two variants that share
the block reads: the unmodified model (the study's base: MXFP4 experts,
FP8-rounded qscale weights, BF16 rest) and the converted checkpoint, every
weight of which is read back from DST's safetensors and dequantised there
(code * scale + bias in F32; routed experts through the stored U32 table; small
tensors as written). It prints the study's numbers (mean KL(base || converted),
top-1 agreement, dNLL, held-out chat agreement and KL), which for KS-33mg/R-q4
were 0.1812, 85.3%, +0.138, 83.5% and 0.206 with a q6g64 head. The converted
head is q8g64. A layer or expert mapping error would move them far more than
the head does.

Test tooling only (CPU, torch); not on the engine path.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_convert as NC  # noqa: E402
import nemochonk_quant_study as S  # noqa: E402
import nemochonk_reference as R  # noqa: E402

KEY = "converted"


class Converted(R.Policy):
    name = KEY
    requantizes = True

    def key(self):
        return KEY


def t32(a):
    return torch.from_numpy(np.ascontiguousarray(a, np.float32))


class Model(R.Model):
    def __init__(self, path, out, threads):
        super().__init__(path, R.Options(), threads=threads)
        self.out = NC.Output(out)
        cfg = self.out.cfg
        self.H, self.L = cfg["dims"]["moe"]["hidden"], cfg["dims"]["moe"]["latent"]
        rows = cfg["dims"]["gdp"]["conv_rows"]
        self.conv_rows = [rows["q"], rows["k"], rows["v"]]

    # -- converted weights ----------------------------------------------------
    def mat(self, name):
        q, meta = self.out.matrix(name)
        return t32(NC.dequantize(q, meta["bits"], meta["group"]))

    def small(self, name):
        f, off, n, dt, shape = self.out.info(name)
        return t32(NC.as_f32(self.out.read(name), dt))

    def expert(self, prefix, table, e):
        b, up, usb, dn, dsb = (int(x) for x in table[e])
        H, L = self.H, self.L
        m, half = H * L * b // 32, H * L // NC.EXPERT_GROUP
        codes = self.out.read(prefix + "experts.codes", up, 2 * m)
        sb = self.out.read(prefix + "experts.scales", usb, 4 * half)
        assert dn == up + m and dsb == usb + 2 * half
        q1 = NC.dequantize(NC.Quant(codes[:m].reshape(H, -1), sb[:half].reshape(H, -1),
                                    sb[half:2 * half].reshape(H, -1)), b, NC.EXPERT_GROUP)
        q2 = NC.dequantize(NC.Quant(codes[m:].reshape(L, -1), sb[2 * half:3 * half].reshape(L, -1),
                                    sb[3 * half:].reshape(L, -1)), b, NC.EXPERT_GROUP)
        return t32(q1), t32(q2)

    # -- oracle hooks -----------------------------------------------------------
    def load_block(self, b, policies):
        others = [p for p in policies if p.key() != KEY]
        out = super().load_block(b, others) if others else {}
        if len(others) == len(policies):
            return out
        d = {}
        for full, rel in self._matrices(b):
            d[rel] = self.mat(full)
        for k, n in self._small(b).items():
            if k not in ("q_conv1d", "k_conv1d", "v_conv1d"):
                d[k] = self.small(n)
        if b.mixer == "gdp":
            conv = self.small(f"layers.{b.mix}.attention.conv_w")
            d["q_conv1d"], d["k_conv1d"], d["v_conv1d"] = torch.split(conv, self.conv_rows)
        out[KEY] = d
        return out

    def _experts(self, b, jobs, chunk=32):
        rest = [j for j in jobs if j[0].policy.key() != KEY]
        accs = iter(super()._experts(b, rest, chunk) if rest else [])
        prefix = f"layers.{b.ffn_at}."
        table = None
        result = []
        for v, lat, ids, w in jobs:
            if v.policy.key() != KEY:
                result.append(next(accs))
                continue
            if table is None:
                table = self.out.read(prefix + "experts.table")
            acc = torch.zeros_like(lat)
            k = ids.shape[1]
            flat = ids.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=self.cfg.n_experts)
            starts = torch.cumsum(counts, 0) - counts
            for e in torch.nonzero(counts).flatten().tolist():
                q1, q2 = self.expert(prefix, table, e)
                sl = order[int(starts[e]):int(starts[e]) + int(counts[e])]
                rows = sl // k
                h = R.clamped_relu2(lat[rows] @ q1.T, self.cfg.clamp)
                acc.index_add_(0, rows, (h @ q2.T) * w.reshape(-1)[sl][:, None])
            result.append(acc)
        return result

    def embed(self, tokens, variants):
        others = [v for v in variants if v.policy.key() != KEY]
        if others:
            super().embed(tokens, others)
        mine = [v for v in variants if v.policy.key() == KEY]
        if not mine:
            return
        q, meta = self.out.matrix("tok_embeddings")
        for v in mine:
            t = v.tokens if v.tokens is not None else tokens
            uniq = torch.unique(t.reshape(-1))
            u = uniq.numpy()
            rows = NC.dequantize(NC.Quant(q.codes[u], q.scales[u], q.biases[u]), meta["bits"], meta["group"])
            e = t32(rows)[torch.searchsorted(uniq, t)]
            v.streams = e.unsqueeze(-2).repeat_interleave(self.cfg.streams, -2).clone()

    def final_hidden(self, variants):
        base = super().final_hidden(variants)
        logit = self.small("wide_residual_readout.read_logit")
        norm = self.small("norm.weight")
        return [R.rms_norm(self._read(v.streams, logit), norm, self.cfg.eps) if v.policy.key() == KEY else h
                for v, h in zip(variants, base)]

    def converted_logits(self, h, rows=32768):
        q, meta = self.head
        out = torch.empty(h.shape[0], q.codes.shape[0])
        for r in range(0, q.codes.shape[0], rows):
            w = NC.dequantize(NC.Quant(q.codes[r:r + rows], q.scales[r:r + rows], q.biases[r:r + rows]),
                              meta["bits"], meta["group"])
            out[:, r:r + rows] = h @ t32(w).T
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="the converted checkpoint")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rows", type=int, default=0, help="eval rows (0: all nine)")
    ap.add_argument("--results", default=os.path.join(S.REPO, "build", "nemochonk-study", "results_converted.json"))
    args = ap.parse_args(argv)
    model = Model(args.model, args.out, args.threads)
    tok = R.load_tokenizer(args.model)
    ids, meta = S.rows(tok, "eval")
    if args.rows:
        ids, meta = ids[:args.rows], meta[:args.rows]
    sargs = argparse.Namespace(model=args.model, out=os.path.join(S.REPO, "build", "nemochonk-study"))
    chat = [dict(r, set="heldout") for r in S.load_chat_rows(sargs) if r["split"] == "heldout"]
    seqs = [c["prompt_ids"] + c["ids"] for c in chat]
    Lmax = max(len(s) for s in seqs)
    tchat = torch.tensor([s + [0] * (Lmax - len(s)) for s in seqs])
    base, conv = R.Policy(), Converted()
    variants = [R.Variant("base", base, tokens=ids), R.Variant("base#chat", base, tokens=tchat),
                R.Variant(KEY, conv, tokens=ids), R.Variant(KEY + "#chat", conv, tokens=tchat)]
    model.on_block = lambda b, vv, s: vv.cache.pop(b.index, None)
    t0 = time.time()
    hidden = dict(zip([v.name for v in variants], model.forward(None, variants)))
    t_blocks = time.time() - t0
    del variants
    print(f"blocks done in {t_blocks:.0f} s", file=sys.stderr, flush=True)
    base_head = model.head_weight(base)
    model.head = model.out.matrix("output")
    st = S._new_stats()
    for r in range(ids.shape[0]):
        lb = torch.log_softmax(R.Model.logits(hidden["base"][r], base_head), -1)
        lc = torch.log_softmax(model.converted_logits(hidden[KEY][r]), -1)
        S._accumulate(st, lb, lc, ids[r], meta[r]["category"])
    sets = {"match": 0, "total": 0, "kl": 0.0, "rows": []}
    for i, c in enumerate(chat):
        P, n = len(c["prompt_ids"]), len(c["ids"])
        lpb = torch.log_softmax(R.Model.logits(hidden["base#chat"][i, P - 1:P - 1 + n], base_head), -1)
        lc = model.converted_logits(hidden[KEY + "#chat"][i, P - 1:P - 1 + n])
        ok = (lc.argmax(-1) == torch.tensor(c["ids"])).tolist()
        kl = float((lpb.exp() * (lpb - torch.log_softmax(lc, -1))).sum(-1).sum())
        sets["rows"].append({"category": c.get("category"), "effort": c.get("effort"), "match": sum(ok),
                             "ids": len(ok), "kl": kl})
        sets["match"] += sum(ok)
        sets["total"] += len(ok)
        sets["kl"] += kl
    fin = S._finish(st)
    fin["heldout"] = {"match": sets["match"] / sets["total"], "ids": sets["total"],
                      "kl": sets["kl"] / sets["total"], "rows": sets["rows"]}
    fin["seconds_blocks"] = t_blocks
    fin["converted"] = {"path": str(model.out.root), "allocation_sha256": model.out.cfg["allocation"]["sha256"],
                        "plan_sha256": model.out.cfg.get("plan_sha256")}
    os.makedirs(os.path.dirname(args.results), exist_ok=True)
    with open(args.results, "w") as f:
        json.dump(fin, f, indent=1)
    print(f"KL {fin['kl']:.4f}  top-1 {100 * fin['top1']:.1f}%  dNLL {fin['nll'] - fin['nll_base']:+.3f}  "
          f"held-out chat {100 * fin['heldout']['match']:.1f}% KL {fin['heldout']['kl']:.3f}  "
          f"({ids.numel()} text IDs, {sets['total']} held-out IDs)")
    for cat, v in sorted(fin["by_cat"].items()):
        print(f"  {cat}: KL {v['kl']:.4f} top-1 {100 * v['top1']:.1f}% dNLL {v['dnll']:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
