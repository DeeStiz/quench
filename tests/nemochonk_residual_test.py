"""Metal wide residual (src/nemochonk_residual.*) and blocks 0 to 4 chained,
against Quench's Python oracle.

Usage: python -I tests/nemochonk_residual_test.py FIXTURE_DIR build/stage_device.dylib build/stages.metallib

FIXTURE_DIR comes from tools/nemochonk_residual_fixture.py (make
nemochonk-residual-fixture, CPU only). The oracle is
tools/nemochonk_reference.py, Quench's own float32 PyTorch reading of the
model, not Mistral's implementation.

Checks:
- the residual ops alone on the oracle's own tensors: ncr_write on two stream
  writes the oracle made (F32 and BF16 updates), ncr_readout on the oracle's
  final streams (before and after the final norm), ncr_embed against the
  fixture's exact dequantisation;
- blocks 0 to 4 (GDP + dense, GDP + dense, GDP, attention + MoE, GDP + MoE)
  chained from the embedding through ncr_emit_block, every block fed the
  previous block's Metal output: each MoE block's routing (differences only at
  near-ties), the streams after each block and the block's increment (streams
  after minus streams before), on the rows routed alike and on all rows,
  against the oracle rerun with the same requantised weights; in prefill (512
  rows, one command buffer a block), decode (16 rows of prefill, then one row
  a step, every block's streams read); prefill in one command buffer, split
  200 + 312, and decode with each step in one command buffer must give the
  same bits;
- MTP-shaped rollback: a captured four-row verify with two rejected drafts,
  the GDP layers restored, then decoding on, against the uninterrupted run;
- the readout of the chain's last streams;
- negative controls: the retention logits negated; the MoE shortcut reading
  the streams after the mixer's write instead of the block input.
Drives the emit helpers through ctypes (numpy only).
"""
import ctypes as ct
import json
from pathlib import Path
import sys
import time

import numpy as np

U32 = ct.c_uint32
P = ct.POINTER

# Largest |difference| / largest |reference| over a block's streams, and over
# its increment (streams after minus streams before, both sides from their own
# input), on the rows whose MoE routing agreed with the oracle's in every MoE
# block so far. The oracle uses the same weights and rounds to BF16 where the
# kernels store BF16 at block boundaries; what remains is the BF16 inside the
# kernels (each block family alone stays under 0.5% of its output) carried
# through five blocks.
TOL = 1e-2
TOL_INC = 1e-2
# All rows, including those whose top-10 differs from the oracle's at a
# near-tie: one swapped expert moves that row's update by a few percent.
TOL_ALL = 2e-2
TOL_INC_ALL = 4e-2
# In the chain the router's input carries the upstream blocks' BF16 noise
# (about 0.4% of the streams), so near-ties are wider than in the MoE test
# (1e-4 there): a differing top-10 passes when the oracle's 10th-to-11th key
# margin is under CHAIN_TIE (the largest measured was 1.6e-3), and at most
# MAX_FLIPS of the rows may differ (3.7-5.9% measured). The margin bound is
# weak on its own: 53% (block 3) and 66% (block 4) of the rows have margins
# under 2e-3. The share of rows is the binding routing gate.
CHAIN_TIE = 2e-3
MAX_FLIPS = 0.1
# The residual ops alone, on F32 inputs: fma against a product and a sum.
TOL_EXACT = 1e-6
TOL_BF16 = 5e-3  # one BF16 rounding of the normed readout (2^-8)


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", U32 * 15), ("params", U32 * 8),
                ("groups", U32 * 3), ("width", U32), ("count", ct.c_uint8)]


class Graph(ct.Structure):
    _fields_ = [("ops", P(Op)), ("count", U32), ("max", U32), ("failed", ct.c_int),
                ("error", ct.c_char_p), ("error_size", ct.c_size_t)]


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Matrix(ct.Structure):
    _fields_ = [("weight", U32), ("scales", U32), ("biases", U32), ("bits", U32), ("group", U32)]


def struct(name, fields):
    return type(name, (ct.Structure,), {"_fields_": fields})


GDims = struct("GDims", [(n, U32) for n in ("heads", "key_dim", "value_dim", "householder",
                                             "conv", "dim")] + [("eps", ct.c_float)])
GWeights = struct("GWeights", [(n, Matrix) for n in ("wq", "wk", "wv", "wo_gate", "w_decay",
                                                     "w_beta", "wo")] +
                  [(n, U32) for n in ("conv_w", "a_log", "dt_bias", "o_norm", "wk_row", "wv_row",
                                     "wo_gate_row", "w_beta_row")])
GScratch = struct("GScratch", [(n, U32) for n in ("qkv", "ab", "z", "conv_out", "y", "normed")])
GCache = struct("GCache", [(n, U32) for n in ("state", "conv", "state_ckpt", "conv_ckpt", "dummy")])
ADims = struct("ADims", [(n, U32) for n in ("heads", "head_dim", "kv_heads", "index_heads",
                                            "index_dim", "topk", "dim")] + [("eps", ct.c_float)])
AWeights = struct("AWeights", [(n, Matrix) for n in ("wq", "wk", "wv", "wo", "iq", "ik", "iw")] +
                  [(n, U32) for n in ("q_norm_w", "q_norm_b", "k_norm_w", "k_norm_b",
                                     "wk_row", "wv_row")])
AScratch = struct("AScratch", [(n, U32) for n in ("q", "ik", "xn", "iq", "iw", "scores", "sel",
                                                  "attn")])
ASizes = struct("ASizes", [(n, ct.c_uint64) for n in ("q", "ik", "xn", "iq", "iw", "scores", "sel",
                                                      "attn")])
ACache = struct("ACache", [(n, U32) for n in ("k", "v", "ik", "iks", "cap")])
MDims = struct("MDims", [(n, U32) for n in ("dim", "latent", "hidden", "shared_hidden", "experts",
                                            "topk", "streams")] +
               [(n, ct.c_float) for n in ("routed_scale", "clamp", "eps")])
MWeights = struct("MWeights", [("gate", Matrix), ("router_bias", U32), ("down", Matrix),
                               ("up", Matrix), ("shared_w1", Matrix), ("shared_w2", Matrix)] +
                  [(n, U32) for n in ("latent_norm", "sc_read", "ffn_read", "sc_norm", "ffn_norm",
                                      "table", "codes", "scales", "up_codes", "up_scales",
                                      "down_codes", "down_scales", "up_ggml", "down_ggml",
                                      "up_stride", "down_stride")])
M_SCRATCH = ("sc", "xf", "logits", "ids", "wts", "lat", "mid", "y", "normed", "routed", "sh_mid",
             "shared", "pos", "runs", "packed")
MScratch = struct("MScratch", [(n, U32) for n in M_SCRATCH])
MSizes = struct("MSizes", [(n, ct.c_uint64) for n in M_SCRATCH])
RDims = struct("RDims", [(n, U32) for n in ("dim", "streams", "dense_hidden")] +
               [(n, ct.c_float) for n in ("max_forget", "eps", "clamp")])
Conn = struct("Conn", [(n, U32) for n in ("read", "norm", "write", "keep")])
DWeights = struct("DWeights", [("w1", Matrix), ("w2", Matrix)])
RBlock = struct("RBlock", [("mixer", U32), ("ffn", U32), ("mix", Conn), ("ffn_conn", Conn),
                           ("gdp", P(GWeights)), ("gdp_cache", P(GCache)), ("attn", P(AWeights)),
                           ("attn_cache", P(ACache)), ("moe", P(MWeights)),
                           ("dense", P(DWeights))])
ModelDims = struct("ModelDims", [("res", RDims), ("gdp", GDims), ("attn", ADims), ("moe", MDims)])
R_SCRATCH = ("x", "mix", "upd", "dense_mid", "dense_out", "alt")
RScratch = struct("RScratch", [(n, U32) for n in R_SCRATCH] +
                  [("gdp", P(GScratch)), ("attn", P(AScratch)), ("moe", P(MScratch))])
RSizes = struct("RSizes", [(n, ct.c_uint64) for n in R_SCRATCH])

GDP, ATTN = 0, 1
FFN = {"none": 0, "dense": 1, "moe": 2}
PREFILL, DECODE, CAPTURE = 0, 1, 2
MAX_OPS = 2048


class Device:
    def __init__(self, dylib, metallib):
        lib = self.lib = ct.CDLL(dylib)
        lib.stage_open.argtypes = [ct.c_char_p]
        lib.stage_buffer.argtypes = [ct.c_size_t]
        lib.stage_data.argtypes = [ct.c_uint]
        lib.stage_data.restype = ct.c_void_p
        lib.stage_op_with_read_mask.argtypes = [ct.c_char_p, P(U32), U32, P(U32), U32, U32, U32,
                                                U32, U32]
        lib.stage_run_range.argtypes = [U32, U32]
        lib.stage_run_range.restype = ct.c_double
        lib.stage_truncate_ops.argtypes = [U32]
        lib.qd_lookup.argtypes = [ct.c_char_p]
        lib.qd_lookup.restype = P(Signature)
        V = ct.c_void_p
        lib.ncr_emit_block.argtypes = [V, P(ModelDims), P(RBlock), P(RScratch), U32, U32, U32, U32]
        lib.ncr_emit_embed.argtypes = [V, P(RDims), U32, Matrix, U32, U32]
        lib.ncr_emit_write.argtypes = [V, P(RDims), U32, U32, U32, U32, U32, U32, U32]
        lib.ncr_emit_readout.argtypes = [V, P(RDims), U32, U32, U32, U32, U32, U32]
        lib.ncr_emit_read_norm.argtypes = [V, P(RDims), U32, U32, U32, U32, U32]
        lib.ncr_scratch_size.argtypes = [P(RDims), U32]
        lib.ncr_scratch_size.restype = RSizes
        lib.ncg_emit_block.argtypes = [V, P(GDims), P(GWeights), P(GScratch), P(GCache), U32, U32,
                                       U32, U32]
        lib.ncg_emit_restore.argtypes = [V, P(GDims), P(GCache), U32]
        lib.nca_emit_block.argtypes = [V, P(ADims), P(AWeights), P(AScratch), P(ACache), U32, U32,
                                       U32, U32]
        lib.nca_scratch_size.argtypes = [P(ADims), U32, U32]
        lib.nca_scratch_size.restype = ASizes
        lib.ncm_emit_block.argtypes = [V, P(MDims), P(MWeights), P(MScratch), U32, U32, U32, U32,
                                       U32]
        lib.ncm_scratch_size.argtypes = [P(MDims), U32, U32]
        lib.ncm_scratch_size.restype = MSizes
        assert lib.ncr_ops_register() == 0
        assert lib.stage_open(metallib.encode()) == 0, "cannot open Metal"
        self.ops = (Op * MAX_OPS)()
        self.error = ct.create_string_buffer(256)
        self.graph = Graph(ct.cast(self.ops, P(Op)), 0, MAX_OPS, 0,
                           ct.cast(self.error, ct.c_char_p), 256)
        self.sizes = {}

    def buffer(self, data=None, nbytes=None):
        size = data.nbytes if data is not None else nbytes
        h = self.lib.stage_buffer(max(size, 16))
        assert h >= 0, f"cannot allocate {size} bytes"
        self.sizes[h] = size
        ct.memset(self.lib.stage_data(h), 0, max(size, 16))
        if data is not None:
            self.write(h, data)
        return h

    def write(self, h, data):
        data = np.ascontiguousarray(data)
        assert data.nbytes <= self.sizes[h]
        ct.memmove(self.lib.stage_data(h), data.ctypes.data, data.nbytes)

    def fill(self, h, byte):
        ct.memset(self.lib.stage_data(h), byte, self.sizes[h])

    def read(self, h, dtype, count=None):
        n = self.sizes[h] // np.dtype(dtype).itemsize if count is None else count
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), P(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def run(self, *emits):
        """Records the emits into one graph and runs it as one command buffer;
        returns GPU seconds."""
        self.graph.count = 0
        self.graph.failed = 0
        for emit in emits:
            assert emit(ct.byref(self.graph)) == 0 and not self.graph.failed, self.error.value
        for i in range(self.graph.count):
            o = self.ops[i]
            sig = self.lib.qd_lookup(o.kernel)
            assert sig, o.kernel
            mask = ((1 << o.count) - 1) & ~sig.contents.writes
            assert self.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                    o.groups[0], o.groups[1], o.groups[2],
                                                    o.width, mask) == 0, o.kernel
        seconds = self.lib.stage_run_range(0, self.graph.count)
        self.lib.stage_truncate_ops(0)
        assert seconds >= 0, "Metal dispatch failed"
        return seconds


def rel(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    top = float(np.abs(ref).max())
    d = np.abs(got - ref)
    return {"max_rel": float(d.max() / top),
            "rms_rel": float(np.sqrt((d ** 2).mean() / (ref ** 2).mean())), "max_ref": top}


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def matrix(dev, a, key):
    codes = a[f"{key}.codes"]
    bits = 32 * codes.shape[1] // a[f"{key}.scales"].shape[1] // 64
    return Matrix(dev.buffer(codes), dev.buffer(a[f"{key}.scales"]), dev.buffer(a[f"{key}.biases"]),
                  bits, 64)


class Model:
    """Blocks 0 to 4 on the GPU, with the residual scratch for rows rows."""

    def __init__(self, dev, root, meta, rows):
        self.dev, self.meta, self.root = dev, meta, root
        D, S, g, at, mo = meta["dim"], meta["streams"], meta["gdp"], meta["attn"], meta["moe"]
        self.D, self.S, self.rows = D, S, rows
        self.dims = ModelDims(
            RDims(D, S, meta["dense_hidden"], meta["max_forget"], meta["eps"], meta["clamp"]),
            GDims(g["H"], g["Dk"], g["Dv"], g["J"], g["conv"], D, meta["eps"]),
            ADims(at["heads"], at["head_dim"], 1, at["index_heads"], at["index_dim"], at["topk"], D,
                  at["eps"]),
            MDims(D, mo["latent"], mo["hidden"], mo["shared_hidden"], mo["experts"], mo["topk"], S,
                  mo["routed_scale"], meta["clamp"], meta["eps"]))
        L = dev.lib
        e = np.load(root / "embed.npz")
        self.embed_m = Matrix(dev.buffer(e["codes"]), dev.buffer(e["scales"]), dev.buffer(e["biases"]),
                              4, 64)
        self.ids = e["ids"].astype(np.uint32)
        self.ids_buf = dev.buffer(nbytes=rows * 4)
        self.A = dev.buffer(nbytes=rows * S * D * 4)
        rs = L.ncr_scratch_size(ct.byref(self.dims.res), rows)
        self.rbuf = {n: dev.buffer(nbytes=max(getattr(rs, n), 16)) for n in R_SCRATCH}
        gs = (g["H"] * g["Dk"] * (1 + g["J"]) + g["H"] * g["J"] * g["Dv"])
        o = g["H"] * g["Dv"]
        self.C = gs
        self.gs = GScratch(dev.buffer(nbytes=rows * gs * 2), dev.buffer(nbytes=rows * g["H"] * (1 + g["J"]) * 2),
                           dev.buffer(nbytes=rows * o * 2), dev.buffer(nbytes=rows * gs * 2),
                           dev.buffer(nbytes=rows * o * 4), dev.buffer(nbytes=rows * o * 2))
        need = {}
        for p0, r in ((0, rows), (rows - 8, 8)):
            s = L.nca_scratch_size(ct.byref(self.dims.attn), p0, r)
            for n, _ in ASizes._fields_:
                need[n] = max(need.get(n, 0), getattr(s, n))
        self.as_ = AScratch(**{n: dev.buffer(nbytes=max(v, 16)) for n, v in need.items()})
        need = {}
        for mode, r in ((PREFILL, rows), (DECODE, 8)):
            s = L.ncm_scratch_size(ct.byref(self.dims.moe), r, mode)
            for n in M_SCRATCH:
                need[n] = max(need.get(n, 0), getattr(s, n))
        self.ms = MScratch(**{n: dev.buffer(nbytes=max(need[n], 16)) for n in M_SCRATCH})
        self.scratch = RScratch(**self.rbuf, gdp=ct.pointer(self.gs), attn=ct.pointer(self.as_),
                                moe=ct.pointer(self.ms))
        self.blocks, self.keep = [], []
        self.cap = rows + 8
        for info in meta["blocks"]:
            self.blocks.append(self._block(info))

    def _block(self, info):
        dev, a = self.dev, dict(np.load(self.root / info["file"]))
        g = self.meta["gdp"]
        hold = {"a": a}
        mix = Conn(dev.buffer(a["attn_read"]), dev.buffer(a["attn_norm"]), dev.buffer(a["attn_write"]),
                   dev.buffer(a["attn_keep"]))
        ffn = Conn(0, 0, 0, 0)
        if info["ffn"] != "none":
            ffn = Conn(dev.buffer(a["ffn_read"]), dev.buffer(a["ffn_norm"]), dev.buffer(a["ffn_write"]),
                       dev.buffer(a["ffn_keep"]))
        blk = RBlock(mixer=GDP if info["mixer"] == "gdp" else ATTN, ffn=FFN[info["ffn"]], mix=mix,
                     ffn_conn=ffn)
        if info["mixer"] == "gdp":
            w = GWeights(**{n: matrix(dev, a, n) for n in ("wq", "wk", "wv", "wo_gate", "w_decay",
                                                           "w_beta", "wo")},
                         conv_w=dev.buffer(a["conv_w"]), a_log=dev.buffer(a["A_log"]),
                         dt_bias=dev.buffer(a["dt_bias"]), o_norm=dev.buffer(a["o_norm"]))
            sw = g["H"] * g["Dv"] * g["Dk"]
            c = GCache(dev.buffer(nbytes=sw * 4), dev.buffer(nbytes=(g["conv"] - 1) * self.C * 2),
                       dev.buffer(nbytes=8 * sw * 4), dev.buffer(nbytes=8 * (g["conv"] - 1) * self.C * 2),
                       dev.buffer(nbytes=16))
            hold.update(w=w, c=c)
            blk.gdp, blk.gdp_cache = ct.pointer(w), ct.pointer(c)
        else:
            w = AWeights(**{n: matrix(dev, a, n) for n in ("wq", "wk", "wv", "wo", "iq", "ik", "iw")},
                         q_norm_w=dev.buffer(a["q_input_norm.w"]), q_norm_b=dev.buffer(a["q_input_norm.b"]),
                         k_norm_w=dev.buffer(a["k_norm.w"]), k_norm_b=dev.buffer(a["k_norm.b"]))
            hd, di = self.meta["attn"]["head_dim"], self.meta["attn"]["index_dim"]
            c = ACache(dev.buffer(nbytes=self.cap * hd * 2), dev.buffer(nbytes=self.cap * hd * 2),
                       dev.buffer(nbytes=self.cap * di), dev.buffer(nbytes=self.cap * 4), self.cap)
            hold.update(w=w, c=c)
            blk.attn, blk.attn_cache = ct.pointer(w), ct.pointer(c)
        if info["ffn"] == "dense":
            d = DWeights(matrix(dev, a, "w1"), matrix(dev, a, "w2"))
            hold["d"] = d
            blk.dense = ct.pointer(d)
        elif info["ffn"] == "moe":
            codes = np.fromfile(self.root / info["codes"], np.uint32)
            sb = np.fromfile(self.root / info["scales"], np.uint16)
            assert codes.size == int(a["code_words"]) and sb.size == int(a["scale_values"])
            m = MWeights(gate=matrix(dev, a, "gate"), router_bias=dev.buffer(a["router_bias"]),
                         down=matrix(dev, a, "down_proj"), up=matrix(dev, a, "up_proj"),
                         shared_w1=matrix(dev, a, "shared_w1"), shared_w2=matrix(dev, a, "shared_w2"),
                         latent_norm=dev.buffer(a["latent_norm"]), sc_read=dev.buffer(a["sc_read"]),
                         ffn_read=0, sc_norm=dev.buffer(a["sc_norm"]), ffn_norm=0,
                         table=dev.buffer(a["table"]), codes=dev.buffer(codes), scales=dev.buffer(sb))
            del codes, sb
            hold["m"] = m
            blk.moe = ct.pointer(m)
        hold["blk"] = blk
        hold["info"] = info
        return hold

    def reset(self):
        for h in self.blocks:
            if h["info"]["mixer"] == "gdp":
                self.dev.fill(h["c"].state, 0)
                self.dev.fill(h["c"].conv, 0)
            else:
                for b in (h["c"].k, h["c"].v, h["c"].ik, h["c"].iks):
                    self.dev.fill(b, 0xFF)  # NaN: a read past the live length shows

    def emit_embed(self, n):
        L, P_ = self.dev.lib, ct.byref
        return lambda g: L.ncr_emit_embed(g, P_(self.dims.res), self.ids_buf, self.embed_m, self.A, n)

    def emit_block(self, k, pos0, n, mode, blk=None):
        L, P_ = self.dev.lib, ct.byref
        b = blk or self.blocks[k]["blk"]
        return lambda g: L.ncr_emit_block(g, P_(self.dims), P_(b), P_(self.scratch), self.A, pos0, n,
                                          mode)

    def streams(self, n):
        return self.dev.read(self.A, np.float32, n * self.S * self.D).reshape(n, self.S, self.D)

    def forward(self, ids, pos0, mode, per_block=False, blocks=None, times=None):
        """Embedding then blocks 0..4 for ids at pos0. Returns the streams after
        each block (per_block: one command buffer a block) or after the last."""
        n = len(ids)
        self.dev.write(self.ids_buf, np.asarray(ids, np.uint32))
        blocks = blocks or [h["blk"] for h in self.blocks]
        if not per_block:
            sec = self.dev.run(self.emit_embed(n),
                               *[self.emit_block(k, pos0, n, mode, b) for k, b in enumerate(blocks)])
            if times is not None:
                times.append(sec)
            return [self.streams(n)]
        self.dev.run(self.emit_embed(n))
        out = [self.streams(n)]
        self.routes = {}
        for k, b in enumerate(blocks):
            sec = self.dev.run(self.emit_block(k, pos0, n, mode, b))
            if times is not None:
                times.append(sec)
            out.append(self.streams(n))
            if self.blocks[k]["info"]["ffn"] == "moe":
                K = self.meta["moe"]["topk"]
                self.routes[k] = self.dev.read(self.ms.ids, np.uint32, n * K).reshape(n, K)
        return out

    def restore(self, accepted):
        L, P_ = self.dev.lib, ct.byref
        emits = [(lambda h: (lambda g: L.ncg_emit_restore(g, P_(self.dims.gdp), P_(h["c"]),
                                                          accepted)))(h)
                 for h in self.blocks if h["info"]["mixer"] == "gdp"]
        self.dev.run(*emits)


def main():
    root = Path(sys.argv[1])
    if not (root / "meta.json").exists():
        sys.exit(f"{root}/meta.json missing: run make nemochonk-residual-fixture first (CPU)")
    meta = json.loads((root / "meta.json").read_text())
    dev = Device(sys.argv[2], sys.argv[3])
    N, D, S = len(meta["ids"]), meta["dim"], meta["streams"]
    failures, report = [], []

    def note(case, **kw):
        report.append({"case": case, **kw})
        print(json.dumps(report[-1]), flush=True)

    def gate(name, ok, **kw):
        note(name, **kw, **{"pass": bool(ok)})
        if not ok:
            failures.append(name)

    def check(name, got, ref, tol, **kw):
        st = rel(got, ref)
        gate(name, st["max_rel"] <= tol, **{k: round(v, 8) for k, v in st.items()}, tol=tol, **kw)
        return st

    # ---- The residual ops alone, on the oracle's own tensors. ------------------
    rd = RDims(D, S, meta["dense_hidden"], meta["max_forget"], meta["eps"], meta["clamp"])
    L, P_ = dev.lib, ct.byref
    wz = np.load(root / "writes.npz")
    for tag in sorted({k.split(".")[0] for k in wz.files}):
        src, u = wz[f"{tag}.src"], wz[f"{tag}.u"]
        n = src.shape[0]
        b_src, b_dst = dev.buffer(src), dev.buffer(nbytes=src.nbytes)
        b_wl, b_rl = dev.buffer(wz[f"{tag}.wl"]), dev.buffer(wz[f"{tag}.rl"])
        b_u = dev.buffer(u.astype(np.float32))
        dev.run(lambda g: L.ncr_emit_write(g, P_(rd), b_src, b_u, 1, b_wl, b_rl, b_dst, n))
        check(f"ncr_write {tag} F32 update against the oracle's write",
              dev.read(b_dst, np.float32).reshape(src.shape), wz[f"{tag}.out"], TOL_EXACT)
        ub = (u.astype(np.float32).view(np.uint32) + 0x7FFF + ((u.astype(np.float32).view(np.uint32) >> 16) & 1)) >> 16
        b_ub = dev.buffer(ub.astype(np.uint16))
        dev.run(lambda g: L.ncr_emit_write(g, P_(rd), b_src, b_ub, 0, b_wl, b_rl, b_src, n))
        check(f"ncr_write {tag} BF16 update in place against the oracle's write",
              dev.read(b_src, np.float32).reshape(src.shape), wz[f"{tag}.out_bf16"], TOL_EXACT)
    fz = np.load(root / "final.npz")
    fs = fz["streams"]
    n = fs.shape[0]
    b_s, b_l, b_n = dev.buffer(fs), dev.buffer(fz["readout_logit"]), dev.buffer(fz["norm"])
    b_pre, b_out = dev.buffer(nbytes=n * D * 4), dev.buffer(nbytes=n * D * 2)
    dev.run(lambda g: L.ncr_emit_readout(g, P_(rd), b_s, b_l, b_n, b_pre, b_out, n))
    got_pre = dev.read(b_pre, np.float32).reshape(n, D)
    check("ncr_readout on the oracle's final streams: before the norm", got_pre, fz["pre"], TOL_EXACT,
          max_stream=round(float(np.abs(fs).max()), 2), same_bits=bool(np.array_equal(got_pre, fz["pre"])))
    check("ncr_readout on the oracle's final streams: normed (BF16)",
          bf16_float(dev.read(b_out, np.uint16)).reshape(n, D), fz["normed"], TOL_BF16)

    model = Model(dev, root, meta, N)
    refs = [dict(np.load(root / h["info"]["file"])) for h in model.blocks]
    ids = model.ids
    for i, info in enumerate(meta["blocks"]):
        note(f"fixture block {i} (not gated)", self_check_max_rel=info["selfcheck_max_rel"],
             quant_gap_streams=round(info["quant_gap_streams"], 5),
             **({"min_margin": info["min_margin"], "rows_margin_below_1e4":
                 info["rows_margin_below_1e4"]} if "min_margin" in info else {}))
    model.reset()
    s0 = model.forward(ids, 0, PREFILL, per_block=True)[0]
    gate("ncr_embed against the exact dequantisation", np.array_equal(s0, refs[0]["ref.s_in"]),
         max_abs=float(np.abs(s0 - refs[0]["ref.s_in"]).max()))

    def chain(name, outs, routes):
        """Streams after each block, and each block's increment, against the
        reference; outs[k] holds the streams before block k (outs[0] the
        embedding), routes[k] the GPU's top-10 of MoE block k. Returns the rows
        whose routing differed somewhere."""
        flipped = np.zeros(N, bool)
        for k in range(len(refs)):
            ref, s_in = refs[k]["ref.s"], refs[k]["ref.s_in"]
            got, got_in = outs[k + 1], outs[k]
            if k in routes:
                same = (np.sort(routes[k].astype(np.int64), 1) ==
                        np.sort(refs[k]["ref.ids"].astype(np.int64), 1)).all(1)
                bad = np.flatnonzero(~same)
                margins = refs[k]["ref.margin"][bad]
                swaps = [int(np.setdiff1d(routes[k][r], refs[k]["ref.ids"][r]).size) for r in bad]
                gate(f"{name} block {k} routing", bool((margins < CHAIN_TIE).all()) and
                     bad.size <= MAX_FLIPS * N, differing=int(bad.size), rows=N,
                     largest_margin=float(f"{margins.max():.3g}") if bad.size else 0.0,
                     experts_swapped_per_row=np.bincount(swaps, minlength=2)[1:].tolist() if swaps else [],
                     tie=CHAIN_TIE, max_share=MAX_FLIPS)
                flipped |= ~same
            ok = ~flipped
            check(f"{name} block {k} streams, rows routed alike", got[ok], ref[ok], TOL,
                  rows=int(ok.sum()))
            check(f"{name} block {k} increment, rows routed alike", (got - got_in)[ok],
                  (ref - s_in)[ok], TOL_INC)
            check(f"{name} block {k} streams, all rows", got, ref, TOL_ALL)
            check(f"{name} block {k} increment, all rows", got - got_in, ref - s_in, TOL_INC_ALL)
        return flipped

    # ---- Prefill: one command buffer a block, then all in one, then split. -------
    t_pre = []
    model.reset()
    outs = model.forward(ids, 0, PREFILL, per_block=True, times=t_pre)
    pre_routes = dict(model.routes)
    chain(f"prefill {N}", outs, pre_routes)
    model.reset()
    one = model.forward(ids, 0, PREFILL)[0]
    gate(f"prefill {N} in one command buffer: same bits as one a block", np.array_equal(one, outs[-1]))
    model.reset()
    split = 200
    a = model.forward(ids[:split], 0, PREFILL)[0]
    b = model.forward(ids[split:], split, PREFILL)[0]
    both = np.concatenate([a, b])
    gate(f"prefill split {split} + {N - split}: same bits as one dispatch", np.array_equal(both, one))
    hq = np.load(root / "chain_readout.npz")
    b_pre2, b_out2 = dev.buffer(nbytes=N * D * 4), dev.buffer(nbytes=N * D * 2)
    model.dev.write(model.A, one)
    dev.run(lambda g: L.ncr_emit_readout(g, P_(rd), model.A, b_l, b_n, b_pre2, b_out2, N))
    pre_flipped = np.zeros(N, bool)
    for k, v in pre_routes.items():
        pre_flipped |= ~(np.sort(v.astype(np.int64), 1) ==
                         np.sort(refs[k]["ref.ids"].astype(np.int64), 1)).all(1)
    got_pre = dev.read(b_pre2, np.float32).reshape(N, D)
    got_out = bf16_float(dev.read(b_out2, np.uint16)).reshape(N, D)
    ok = ~pre_flipped
    check("readout of the chain's last streams: before the norm, rows routed alike", got_pre[ok],
          hq["pre"][ok], TOL, rows=int(ok.sum()))
    check("readout of the chain's last streams: normed, rows routed alike", got_out[ok],
          hq["normed"][ok], TOL)
    check("readout of the chain's last streams: before the norm, all rows", got_pre, hq["pre"], TOL_ALL)
    check("readout of the chain's last streams: normed, all rows", got_out, hq["normed"], TOL_ALL)

    # ---- Decode: 16 rows of prefill, then one row a command buffer. -------------
    P0 = 16
    model.reset()
    pre_outs = model.forward(ids[:P0], 0, PREFILL, per_block=True)
    dec = [[o] for o in pre_outs]
    dec_routes = {k: [v] for k, v in model.routes.items()}
    t_dec = []
    for t in range(P0, N):
        o = model.forward(ids[t:t + 1], t, DECODE, per_block=True)
        for k in range(len(o)):
            dec[k].append(o[k])
        for k, v in model.routes.items():
            dec_routes[k].append(v)
    dec = [np.concatenate(d) for d in dec]
    dec_flipped = chain(f"decode (prefill {P0}, then one row a step to {N})", dec,
                        {k: np.concatenate(v) for k, v in dec_routes.items()})
    model.reset()
    model.forward(ids[:P0], 0, PREFILL)
    whole = [model.forward(ids[t:t + 1], t, DECODE, times=t_dec)[0] for t in range(P0, N)]
    whole = np.concatenate([dec[-1][:P0]] + whole)
    gate("decode with each step in one command buffer: same bits as one a block",
         np.array_equal(whole, dec[-1]))
    note("decode vs prefill, final streams (not gated)", **{k: round(v, 7) for k, v in rel(dec[-1], outs[-1]).items()})

    # ---- MTP-shaped rollback: a captured four-row verify, two drafts rejected. -----
    V0, END = 200, 240
    junk = [int(ids[7]), int(ids[11])]
    model.reset()
    model.forward(ids[:V0], 0, PREFILL)
    plain = [model.forward(ids[t:t + 1], t, DECODE)[0] for t in range(V0, END)]
    model.reset()
    model.forward(ids[:V0], 0, PREFILL)
    ver = model.forward(list(ids[V0:V0 + 2]) + junk, V0, DECODE | CAPTURE)[0]
    model.restore(2)
    after = [model.forward(ids[t:t + 1], t, DECODE)[0] for t in range(V0 + 2, END)]
    plain = np.concatenate(plain)
    after = np.concatenate(after)
    st = rel(after, plain[2:])
    gate(f"rollback at {V0}: rows {V0 + 2}..{END - 1} after restoring against the uninterrupted run",
         st["max_rel"] <= TOL_EXACT, same_bits=bool(np.array_equal(after, plain[2:])),
         verify_rows_same_bits=bool(np.array_equal(ver[:2], plain[:2])),
         verify_rows_max_rel=round(rel(ver[:2], plain[:2])["max_rel"], 8),
         max_rel=round(st["max_rel"], 9), tol=TOL_EXACT)
    ok = ~dec_flipped[V0 + 2:END]
    check(f"rollback at {V0}: against the oracle, rows the decode run routed alike", after[ok],
          refs[-1]["ref.s"][V0 + 2:END][ok], TOL, rows=int(ok.sum()))

    # ---- Negative controls. --------------------------------------------------
    # Retention logits negated: block 0's increment, from the same embedding.
    neg = []
    for h in model.blocks:
        b = RBlock.from_buffer_copy(h["blk"])
        a = h["a"]
        b.mix = Conn(b.mix.read, b.mix.norm, b.mix.write, dev.buffer(-a["attn_keep"]))
        if h["info"]["ffn"] != "none":
            b.ffn_conn = Conn(b.ffn_conn.read, b.ffn_conn.norm, b.ffn_conn.write,
                              dev.buffer(-a["ffn_keep"]))
        neg.append(b)
    model.reset()
    o = model.forward(ids, 0, PREFILL, per_block=True, blocks=neg)
    m0 = rel(o[1] - o[0], refs[0]["ref.s"] - refs[0]["ref.s_in"])["max_rel"]
    m4 = rel(o[-1], refs[-1]["ref.s"])["max_rel"]
    keep = [float(1 - meta["max_forget"] * sigmoid(-h["a"]["attn_keep"]).min()) for h in model.blocks]
    # It must fail the loosest gates the real path passes (block 0's increment
    # is 0.38% there, the streams after block 4 1.0%).
    gate("negative control: retention logits negated", m0 > TOL_INC_ALL and m4 > TOL_ALL,
         block0_increment_max_rel=round(m0, 4), block4_streams_max_rel=round(m4, 4),
         must_exceed=[TOL_INC_ALL, TOL_ALL], smallest_keep=round(min(keep), 6))

    # The MoE shortcut reading the streams after the mixer's write: block 3
    # built by hand with streams_in = the second buffer, after blocks 0 to 2
    # as usual (so its input is outs[3]).
    def wrong_moe(k, pos0, n, mode):
        h, sc = model.blocks[k], model.scratch
        b = h["blk"]
        if h["info"]["ffn"] != "moe":
            return [model.emit_block(k, pos0, n, mode)]
        x, mix, upd, alt = sc.x, sc.mix, sc.upd, sc.alt
        w = MWeights.from_buffer_copy(h["m"])
        w.ffn_read, w.ffn_norm = b.ffn_conn.read, b.ffn_conn.norm
        h["w_wrong"] = w
        out = [lambda g: L.ncr_emit_read_norm(g, P_(model.dims.res), model.A, b.mix.read, b.mix.norm, x, n)]
        if b.mixer == GDP:
            out.append(lambda g: L.ncg_emit_block(g, P_(model.dims.gdp), b.gdp, P_(model.gs), b.gdp_cache,
                                                  x, mix, n, mode))
        else:
            out.append(lambda g: L.nca_emit_block(g, P_(model.dims.attn), b.attn, P_(model.as_),
                                                  b.attn_cache, x, mix, pos0, n))
        out += [lambda g: L.ncr_emit_write(g, P_(model.dims.res), model.A, mix, 0, b.mix.write, b.mix.keep,
                                           alt, n),
                lambda g: L.ncm_emit_block(g, P_(model.dims.moe), P_(w), P_(model.ms), alt, alt, upd, n, mode),
                lambda g: L.ncr_emit_write(g, P_(model.dims.res), alt, upd, 1, b.ffn_conn.write,
                                           b.ffn_conn.keep, model.A, n)]
        return out

    model.reset()
    dev.write(model.ids_buf, ids)
    dev.run(model.emit_embed(N), *[e for k in range(4) for e in wrong_moe(k, 0, N, PREFILL)])
    o3 = model.streams(N)
    ids3 = dev.read(model.ms.ids, np.uint32, N * meta["moe"]["topk"]).reshape(N, -1)
    moved = ~(np.sort(ids3.astype(np.int64), 1) == np.sort(refs[3]["ref.ids"].astype(np.int64), 1)).all(1)
    wide = int((moved & (refs[3]["ref.margin"] >= CHAIN_TIE)).sum())
    ok = ~moved
    inc3 = rel((o3 - outs[3])[ok], (refs[3]["ref.s"] - refs[3]["ref.s_in"])[ok])["max_rel"]
    # It must fail both gates the real path passes: the routing (more than
    # MAX_FLIPS of the rows move, some outside the near-tie band) and the
    # increment on the rows still routed alike.
    gate("negative control: MoE shortcut reads the streams after the mixer",
         moved.sum() > MAX_FLIPS * N and wide > 0 and inc3 > TOL_INC,
         rows_moved=int(moved.sum()), rows_moved_outside_ties=wide,
         block3_increment_max_rel_rows_routed_alike=round(inc3, 4), must_exceed=TOL_INC)

    # ---- Timing (not tuned, not gated). ----------------------------------------
    note("timing (not gated)", prefill_ms_per_block=[round(1e3 * t, 3) for t in t_pre],
         decode_ms_per_token_median=round(1e3 * float(np.median(t_dec)), 3),
         decode_ms_per_token_range=[round(1e3 * min(t_dec), 3), round(1e3 * max(t_dec), 3)])

    (root / "results.json").write_text(json.dumps(report, indent=1))
    if failures:
        print(f"FAILED: {failures}", file=sys.stderr)
        sys.exit(1)
    print("nemochonk residual GPU test: all checks pass")


if __name__ == "__main__":
    main()
