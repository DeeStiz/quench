#!/usr/bin/env python3
"""CPU reference oracle for Mistral 5 Nano "NemoChonk" 95B-A7B (test tooling).

This is a test oracle, not part of Quench's inference path. It is an
independent PyTorch implementation written from the checkpoint's params.json
and from a reading of Mistral's vLLM fork (Mistral5-NemoChonk-Preview,
vllm/models/mistral/mistral_large5/nvidia). See docs/nemochonk.md for the
architecture as read, the ambiguous points and the reading chosen for each.

Design:
- Weights are read tensor by tensor from the consolidated safetensors shards
  with pread (F_NOCACHE on macOS, so the 59 GB checkpoint does not displace the
  live server's page cache). One block's weights are resident at a time; the
  whole sequence goes through a block before the next block is read. MXFP4
  routed experts are dequantized in chunks of 32 experts.
- All arithmetic is float32. Tensors the checkpoint pairs with a
  qscale_weight (full-attention projections, indexer wq_b, shared experts,
  dense FFNs) are rounded to FP8 E4M3 with those scales, as the official
  loader does (--no-fp8-weights turns that off).
- Several weight variants can run through the model together, block by block
  (used by tools/nemochonk_quant_study.py); this script runs one.
- Text only: the Pixtral vision encoder and the MTP head are not loaded.

Run with the worktree's Python 3.15 venv, for example:
  build/venv/bin/python -I tools/nemochonk_reference.py \
      --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
      --chat "How many primes are there below 100?" --max-new 32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
}
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
FP8_MAX = 448.0


# --------------------------------------------------------------------------
# Checkpoint access
# --------------------------------------------------------------------------


def _pread(fd: int, n: int, off: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        step = min(n - got, 1 << 30)
        k = os.preadv(fd, [view[got:got + step]], off + got)
        if k <= 0:
            raise OSError(f"short read at {off + got}")
        got += k
    return buf


class Checkpoint:
    """Tensors of a Mistral consolidated checkpoint, read on demand."""

    def __init__(self, root: str, nocache: bool = True):
        self.root = os.path.expanduser(root)
        with open(os.path.join(self.root, "consolidated.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        with open(os.path.join(self.root, "params.json")) as f:
            self.params = json.load(f)
        self.files = {}
        for name in sorted(set(self.where.values())):
            fd = os.open(os.path.join(self.root, name), os.O_RDONLY)
            if nocache and fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, n, 8))
            self.files[name] = (fd, 8 + n, header)
        self.bytes_read = 0

    def has(self, name: str) -> bool:
        return name in self.where

    def info(self, name: str):
        fname = self.where[name]
        fd, base, header = self.files[fname]
        h = header[name]
        a, b = h["data_offsets"]
        return fname, fd, base + a, b - a, h["dtype"], h["shape"]

    def nbytes(self, name: str) -> int:
        return self.info(name)[3]

    def shape(self, name: str) -> list[int]:
        return self.info(name)[5]

    def read_many(self, names, gap: int = 1 << 20) -> dict[str, torch.Tensor]:
        """Read several tensors, coalescing neighbours in a file into one read."""
        items = sorted((self.info(n) + (n,) for n in names), key=lambda t: (t[0], t[2]))
        out: dict[str, torch.Tensor] = {}
        i = 0
        while i < len(items):
            fname, fd, start, n, _, _, _ = items[i]
            end = start + n
            j = i + 1
            while j < len(items) and items[j][0] == fname and items[j][2] - end <= gap:
                end = max(end, items[j][2] + items[j][3])
                j += 1
            buf = _pread(fd, end - start, start)
            self.bytes_read += end - start
            for _, _, off, nb, dt, shape, name in items[i:j]:
                t = torch.frombuffer(buf, dtype=torch.uint8, count=nb, offset=off - start)
                dtype = DTYPES[dt]
                if dtype is not torch.uint8:
                    t = t.clone().view(dtype)  # aligned copy
                out[name] = t.view(shape)
            i = j
        return out

    def read(self, name: str) -> torch.Tensor:
        return self.read_many([name])[name]

    def rows(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """Selected rows of a 2-D tensor (embedding lookup without reading it all)."""
        fname, fd, off, nb, dt, shape = self.info(name)
        dtype = DTYPES[dt]
        row = nb // shape[0]
        out = torch.empty(len(ids), shape[1], dtype=dtype)
        for k, r in enumerate(ids.tolist()):
            buf = _pread(fd, row, off + r * row)
            self.bytes_read += row
            out[k] = torch.frombuffer(buf, dtype=dtype)
        return out


# --------------------------------------------------------------------------
# Numeric helpers
# --------------------------------------------------------------------------


def fp8_weight(w: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """Round a weight to FP8 E4M3 with its stored per-(1x32) power-of-two
    scales, as the official loader does before serving it as MXFP8."""
    rows, cols = w.shape
    s = qscale.float().view(rows, cols // 32, 1)
    q = (w.float().view(rows, cols // 32, 32) / s).clamp(-FP8_MAX, FP8_MAX)
    return (q.to(torch.float8_e4m3fn).float() * s).view(rows, cols)


def fp8_block(x: torch.Tensor, block: int) -> torch.Tensor:
    """FP8 E4M3 with a power-of-two scale (rounded up) per 'block' values:
    the serving path's MXFP8 activations (block 32) and FP8 KV (block 128)."""
    shape = x.shape
    y = x.float().reshape(-1, shape[-1] // block, block)
    amax = y.abs().amax(-1, keepdim=True) / FP8_MAX
    scale = torch.where(amax > 0, torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-38)))),
                        torch.ones_like(amax))
    return ((y / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale).view(shape)


def mxfp8_act(x: torch.Tensor) -> torch.Tensor:
    return fp8_block(x, 32)


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """MXFP4: two E2M1 codes a byte (even element in the low nibble), one
    E8M0 scale per 32 elements. codes [..., K/2] u8, scales [..., K/32] u8."""
    lo = (codes & 0xF).long()
    hi = (codes >> 4).long()
    vals = torch.stack((E2M1[lo], E2M1[hi]), dim=-1).flatten(-2)
    vals = vals.view(*scales.shape, 32)
    s = torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    return (vals * s).flatten(-2)


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def layer_norm(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.relu(scale * torch.tanh(x / scale)).square()


def gdp_recurrence(q, k, v, g, beta, S):
    """Gated DeltaProduct over T tokens.

    q [B,T,H,Dk], k [B,T,H,J,Dk] (both L2-normalized), v [B,T,H,J,Dv],
    g [B,T,H] log decays, beta [B,T,H,J], state S [B,H,Dv,Dk].
    Each token: S *= exp(g); for j in 0..J-1: S += beta_j (v_j - S k_j) k_j^T;
    output S q / sqrt(Dk).
    """
    B, T, H, J, Dk = k.shape
    Dv = v.shape[-1]
    S = S.reshape(B * H, Dv, Dk).clone()
    decay = torch.exp(g).reshape(B, T, H)
    out = torch.empty(B, T, H, Dv)
    scale = Dk ** -0.5
    for t in range(T):
        S.mul_(decay[:, t].reshape(B * H, 1, 1))
        for j in range(J):
            kj = k[:, t, :, j].reshape(B * H, Dk, 1)
            r = v[:, t, :, j].reshape(B * H, Dv, 1) - torch.bmm(S, kj)
            r = r * beta[:, t, :, j].reshape(B * H, 1, 1)
            S.baddbmm_(r, kj.transpose(1, 2))
        out[:, t] = torch.bmm(S, q[:, t].reshape(B * H, Dk, 1)).view(B, H, Dv) * scale
    return out, S.view(B, H, Dv, Dk)


# --------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------


@dataclass
class Block:
    index: int
    mixer: str  # "gdp" or "attn"
    mix: int  # sublayer index of the mixer weights
    ffn: str | None = None  # None, "dense" or "moe"
    ffn_at: int | None = None  # sublayer index of the FFN weights
    has_indexer: bool = False


@dataclass
class Config:
    dim: int
    eps: float
    vocab: int
    n_heads: int
    head_dim: int
    gdp_heads: int
    gdp_qk: int
    gdp_v: int
    gdp_conv: int
    gdp_h: int
    n_experts: int
    topk: int
    routed_scale: float
    latent: int
    expert_hidden: int
    clamp: float
    streams: int
    max_forget: float
    dsa_topk: int
    dsa_heads: int
    dsa_dim: int
    dsa_eps: float
    blocks: list[Block]

    @staticmethod
    def from_checkpoint(ck: Checkpoint) -> "Config":
        p = ck.params
        pattern = p["hybrid_layer_pattern"]
        assert len(pattern) == p["n_layers"], "pattern length != n_layers"
        assert p["layer_naming_convention"] == "megatron"
        assert p["ffn_type"] == "squared_relu" and p["nope"] == "nope"
        gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
        assert gdp["output_gate"] == "mamba2" and gdp["decay"]["activation"] == "softplus"
        assert gdp["decay"].get("lower_bound") is None
        assert gdp["n_qk_heads"] == gdp["n_v_heads"]
        assert moe["renorm_strategy"] == "NORMALIZED_SIGMOID" and moe["router_bias_space"] == "score"
        assert moe["shortcut_moe_pos1"] and moe["expert_latent_rms_norm"]
        assert moe["num_shared_experts"] == 1 and moe["num_expert_groups"] == 1
        wide = p["residual"]["wide_residual"]
        assert not wide.get("wide_embedding") and p["residual"].get("residual_discount") is None
        sharing = dsa["sharing"].split(",") if dsa.get("sharing") else None
        blocks: list[Block] = []
        for i, ch in enumerate(pattern):
            if ch in "M*":
                b = Block(len(blocks), "gdp" if ch == "M" else "attn", i)
                if ch == "*":
                    mode = sharing[i] if sharing else "full"
                    if mode != "full":
                        raise NotImplementedError(f"DSA sharing mode {mode!r} at sublayer {i}")
                    b.has_indexer = ck.has(f"layers.{i}.attention.indexer.wk.weight")
                blocks.append(b)
            elif ch in "-E":
                b = blocks[-1]
                assert b.ffn is None, f"two FFNs after mixer {b.mix}"
                b.ffn = "dense" if ch == "-" else "moe"
                # The consolidated file keeps a shortcut MoE under its mixer's
                # index and a dense FFN under its own.
                for j in (i, b.mix):
                    if ck.has(f"layers.{j}.ffn_norm.weight"):
                        b.ffn_at = j
                        break
                assert b.ffn_at is not None, f"no FFN weights for sublayer {i}"
            else:
                raise ValueError(f"unknown pattern symbol {ch!r}")
        return Config(
            dim=p["dim"], eps=p["norm_eps"], vocab=p["vocab_size"],
            n_heads=p["n_heads"], head_dim=p["head_dim"],
            gdp_heads=gdp["n_qk_heads"], gdp_qk=gdp["qk_head_dim"], gdp_v=gdp["v_head_dim"],
            gdp_conv=gdp["conv_kernel_size"], gdp_h=gdp["num_householder"],
            n_experts=moe["num_experts"], topk=moe["num_experts_per_tok"],
            routed_scale=float(moe["routed_scale"]), latent=moe["expert_latent_dim"],
            expert_hidden=moe["expert_hidden_dim"], clamp=float(p["squared_relu_tanh_clamp_scale"]),
            streams=wide["num_residuals"], max_forget=float(wide["retention"]["max_forget"]),
            dsa_topk=dsa["topk"], dsa_heads=dsa["n_heads"], dsa_dim=dsa["head_dim"],
            dsa_eps=float(dsa.get("norm_eps", 1e-6)), blocks=blocks,
        )


# Names (relative to a sublayer prefix) of the 2-D matrices each block uses.
GDP_MATS = ["attention.wq", "attention.wk", "attention.wv", "attention.wo_gate",
            "attention.w_decay", "attention.w_beta", "attention.wo"]
ATTN_MATS = ["attention.wq", "attention.wk", "attention.wv", "attention.wo"]
INDEXER_MATS = ["attention.indexer.wq_b", "attention.indexer.wk", "attention.indexer.weights_proj"]
MOE_MATS = ["gate", "routed_expert_down_proj", "routed_expert_up_proj",
            "shared_experts.w1", "shared_experts.w2"]
DENSE_MATS = ["ffn.ffn.w1", "ffn.ffn.w2"]


def matrix_kind(rel: str, mixer: str) -> str:
    """Category of a 2-D matrix, used by precision policies."""
    if rel.startswith("attention.indexer."):
        return "indexer_small" if rel.endswith("weights_proj") else "indexer"
    if rel.startswith("attention."):
        if rel in ("attention.w_decay", "attention.w_beta"):
            return "gdp_small"
        return "gdp" if mixer == "gdp" else "attn"
    if rel == "gate":
        return "router"
    if rel.startswith("routed_expert_"):
        return "latent"
    if rel.startswith("shared_experts."):
        return "shared"
    if rel.startswith("ffn.ffn."):
        return "dense"
    raise KeyError(rel)


class Policy:
    """Weight precision of one variant. The base policy is the checkpoint as
    served: BF16 matrices (FP8-rounded where the checkpoint has qscales) and
    MXFP4 experts. Subclasses fake-quantize."""

    name = "mxfp4"
    requantizes = False  # True: matrix() gets the BF16 source, not the FP8-rounded weight

    def matrix(self, kind: str, w: torch.Tensor) -> torch.Tensor:
        return w

    def embed_rows(self, w: torch.Tensor) -> torch.Tensor:
        return w

    def head(self, w: torch.Tensor) -> torch.Tensor:
        return w

    def expert_format(self, block: int, expert: int) -> str:
        return "mxfp4"

    def router_mask(self, block: int) -> torch.Tensor | None:
        """Experts this variant may route to (None: all). Used for pruning studies."""
        return None

    def expert(self, fmt: str, w: torch.Tensor) -> torch.Tensor:
        """w: dequantized MXFP4 experts [n, rows, cols] -> fake-quantized."""
        return w

    def key(self) -> str:
        """Variants with equal keys share non-expert weights."""
        return self.name


@dataclass
class Options:
    fp8_weights: bool = True  # round qscale tensors to FP8 E4M3
    fp8_acts: bool = False  # MXFP8 activation rounding before FP8/MXFP4 GEMMs
    fp8_kv: bool = False  # FP8 (per-128 UE8M0) attention K/V cache
    # FP8 E4M3 indexer keys with a power-of-two scale per position (params.json
    # dsa.fp8_indexer; the Metal cache format). Not part of --served.
    fp8_index_keys: bool = False
    bf16_streams: bool = False  # keep the residual streams in BF16
    k_layout: str = "head"  # GDP k/v/beta layout: "head" (h, j) or "householder" (j, h)
    norm_offset: bool = False  # RMSNorm weight is w (False) or 1 + w (True)
    attn_chunk: int = 512


@dataclass
class Variant:
    name: str
    policy: Policy
    served: bool = False  # emulate the serving path's FP8 activations / BF16 streams / FP8 KV
    cache: dict = field(default_factory=dict)
    streams: torch.Tensor | None = None
    usage: dict = field(default_factory=dict)  # block -> [counts, weight sums] per expert
    tokens: torch.Tensor | None = None  # per-variant input IDs (else the shared ones)


class Model:
    """Block-major runner over one or more weight variants."""

    def __init__(self, path: str, opts: Options | None = None, threads: int = 8,
                 verbose: bool = True):
        torch.set_num_threads(threads)
        self.ck = Checkpoint(path)
        self.cfg = Config.from_checkpoint(self.ck)
        self.opts = opts or Options()
        self.verbose = verbose
        self.on_block = None  # callback(block, variant, streams)
        self.collect_usage = False
        self.timings: dict[str, float] = {}

    # ---- weights ----------------------------------------------------------

    def _matrices(self, b: Block) -> list[tuple[str, str]]:
        """(full name, relative name) of the block's matrices."""
        m = f"layers.{b.mix}."
        out = [(m + rel, rel) for rel in (GDP_MATS if b.mixer == "gdp" else ATTN_MATS)]
        if b.has_indexer:
            out += [(m + rel, rel) for rel in INDEXER_MATS]
        if b.ffn is not None:
            f = f"layers.{b.ffn_at}."
            out += [(f + rel, rel) for rel in (MOE_MATS if b.ffn == "moe" else DENSE_MATS)]
        return out

    def _small(self, b: Block) -> dict[str, str]:
        m, f = f"layers.{b.mix}.", f"layers.{b.ffn_at}."
        names = {
            "attn_norm": m + "attention_norm.weight",
            "attn_read": m + "attention_connection.reader.read_logit",
            "attn_write": m + "attention_connection.writer.write_logit",
            "attn_keep": m + "attention_connection.writer.discount.retention_logit",
        }
        if b.mixer == "gdp":
            for k in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
                names[k] = m + f"attention.{k}.weight"
            names["A_log"] = m + "attention.decay.A_log"
            names["dt_bias"] = m + "attention.decay.dt_bias"
        if b.has_indexer:
            for k in ("q_input_norm", "k_norm"):
                names[k + ".w"] = m + f"attention.indexer.{k}.weight"
                names[k + ".b"] = m + f"attention.indexer.{k}.bias"
        if b.ffn is not None:
            names["ffn_norm"] = f + "ffn_norm.weight"
            names["ffn_read"] = f + "ffn_connection.reader.read_logit"
            names["ffn_write"] = f + "ffn_connection.writer.write_logit"
            names["ffn_keep"] = f + "ffn_connection.writer.discount.retention_logit"
        if b.ffn == "moe":
            names["sc_norm"] = f + "shortcut_moe_pre_norm.weight"
            names["sc_read"] = f + "shortcut_moe_reader.read_logit"
            names["router_bias"] = f + "router_biases"
            names["latent_norm"] = f + "routed_expert_norm.weight"
        return names

    def load_block(self, b: Block, policies: list[Policy]) -> dict[str, dict[str, torch.Tensor]]:
        """FP32 weights of a block for each distinct policy key."""
        t0 = time.time()
        mats = self._matrices(b)
        small = self._small(b)
        want = [n + ".weight" for n, _ in mats] + list(small.values())
        want += [n + ".qscale_weight" for n, _ in mats if self.ck.has(n + ".qscale_weight")]
        raw = self.ck.read_many(want)
        base: dict[str, torch.Tensor] = {}
        source: dict[str, torch.Tensor] = {}
        for full, rel in mats:
            w = raw[full + ".weight"]
            qs = raw.get(full + ".qscale_weight")
            source[rel] = w.float()
            base[rel] = fp8_weight(w, qs) if (qs is not None and self.opts.fp8_weights) else source[rel]
        for k, n in small.items():
            v = raw[n].float()
            if self.opts.norm_offset and k in ("attn_norm", "ffn_norm", "sc_norm", "latent_norm", "o_norm"):
                v = v + 1.0
            base[k] = v
        out = {}
        for pol in policies:
            if pol.key() in out:
                continue
            d = dict(base)
            for _, rel in mats:
                src = source[rel] if pol.requantizes else base[rel]
                d[rel] = pol.matrix(matrix_kind(rel, b.mixer), src)
            out[pol.key()] = d
        self.timings["load"] = self.timings.get("load", 0.0) + time.time() - t0
        return out

    # ---- residual streams -------------------------------------------------

    def _read(self, streams, logit):
        return torch.einsum("s,...sd->...d", torch.sigmoid(logit), streams)

    def _write(self, streams, update, wl, rl, v: Variant):
        wr = 2.0 * torch.sigmoid(wl)
        keep = 1.0 - self.cfg.max_forget * torch.sigmoid(-rl)
        out = streams * keep[:, None] + update.unsqueeze(-2) * wr[:, None]
        if v.served or self.opts.bf16_streams:
            out = out.bfloat16().float()
        return out

    # ---- mixers -------------------------------------------------------------

    def _lin(self, x, w, v: Variant, fp8: bool = False):
        if fp8 and (v.served or self.opts.fp8_acts):
            x = mxfp8_act(x)
        return x @ w.T

    def _gdp(self, b: Block, W, x, v: Variant):
        c = self.cfg
        B, T, _ = x.shape
        H, Dk, Dv, J = c.gdp_heads, c.gdp_qk, c.gdp_v, c.gdp_h
        q = x @ W["attention.wq"].T
        k = x @ W["attention.wk"].T
        vv = x @ W["attention.wv"].T
        z = x @ W["attention.wo_gate"].T
        a = x @ W["attention.w_decay"].T
        beta = x @ W["attention.w_beta"].T
        qkv = torch.cat([q, k, vv], -1)
        conv_w = torch.cat([W["q_conv1d"], W["k_conv1d"], W["v_conv1d"]], 0)  # [C, width]
        st = v.cache.setdefault(b.index, {})
        width = conv_w.shape[1]
        prev = st.get("conv")
        if prev is None:
            prev = qkv.new_zeros(B, width - 1, qkv.shape[-1])
        xp = torch.cat([prev, qkv], 1)
        conv = sum(xp[:, i:i + T] * conv_w[:, i] for i in range(width))
        st["conv"] = xp[:, -(width - 1):].clone()
        conv = F.silu(conv)
        q, k, vv = conv.split([H * Dk, H * J * Dk, H * J * Dv], -1)
        q = l2norm(q.reshape(B, T, H, Dk))
        if self.opts.k_layout == "head":
            k = k.reshape(B, T, H, J, Dk)
            vv = vv.reshape(B, T, H, J, Dv)
            beta = beta.reshape(B, T, H, J)
        else:
            k = k.reshape(B, T, J, H, Dk).transpose(2, 3)
            vv = vv.reshape(B, T, J, H, Dv).transpose(2, 3)
            beta = beta.reshape(B, T, J, H).transpose(2, 3)
        k = l2norm(k)
        g = -torch.exp(W["A_log"]) * F.softplus(a + W["dt_bias"])  # [B,T,H]
        beta = torch.sigmoid(beta)
        S = st.get("S")
        if S is None:
            S = x.new_zeros(B, H, Dv, Dk)
        o, S = gdp_recurrence(q, k, vv, g, beta, S)
        st["S"] = S
        y = o * F.silu(z.reshape(B, T, H, Dv))
        y = rms_norm(y, None, c.eps).reshape(B, T, H * Dv) * W["o_norm"]
        return y @ W["attention.wo"].T

    def _indexer_select(self, W, x, st, p0, T, L):
        """DSA lightning indexer: per query, the top-k past positions."""
        c = self.cfg
        B = x.shape[0]
        qi = layer_norm(x, W["q_input_norm.w"], W["q_input_norm.b"], c.dsa_eps) @ W["attention.indexer.wq_b"].T
        qi = qi.view(B, T, c.dsa_heads, c.dsa_dim)
        wts = (x @ W["attention.indexer.weights_proj"].T) * (c.dsa_dim ** -0.5 * c.dsa_heads ** -0.5)
        KI = st["KI"]
        score = torch.einsum("bthd,bld->bthl", qi, KI).relu()
        score = torch.einsum("bthl,bth->btl", score, wts)
        pos = torch.arange(L)
        causal = pos[None, :] <= (p0 + torch.arange(T))[:, None]
        score = score.masked_fill(~causal, float("-inf"))
        # Ties go to the lower position (a stable descending sort), so the
        # selection is reproducible; topk leaves their order unspecified.
        top = torch.sort(score, dim=-1, descending=True, stable=True).indices[..., :min(c.dsa_topk, L)]
        sel = torch.zeros(B, T, L, dtype=torch.bool)
        sel.scatter_(-1, top, True)
        return sel & causal

    def _attn(self, b: Block, W, x, v: Variant):
        c = self.cfg
        B, T, _ = x.shape
        st = v.cache.setdefault(b.index, {})
        q = self._lin(x, W["attention.wq"], v, True).view(B, T, c.n_heads, c.head_dim)
        k = self._lin(x, W["attention.wk"], v, True)
        vv = self._lin(x, W["attention.wv"], v, True)
        if v.served or self.opts.fp8_kv:
            k, vv = fp8_block(k, 128), fp8_block(vv, 128)
        K = torch.cat([st["K"], k], 1) if "K" in st else k
        V = torch.cat([st["V"], vv], 1) if "V" in st else vv
        st["K"], st["V"] = K, V
        L = K.shape[1]
        p0 = L - T
        sel = None
        if b.has_indexer:
            ki = layer_norm(x @ W["attention.indexer.wk"].T, W["k_norm.w"], W["k_norm.b"], c.dsa_eps)
            if self.opts.fp8_index_keys:
                ki = fp8_block(ki, 128)
            st["KI"] = torch.cat([st["KI"], ki], 1) if "KI" in st else ki
            if L > c.dsa_topk:
                sel = self._indexer_select(W, x, st, p0, T, L)
        out = torch.empty(B, T, c.n_heads, c.head_dim)
        scale = c.head_dim ** -0.5
        pos = torch.arange(L)
        for t0 in range(0, T, self.opts.attn_chunk):
            t1 = min(T, t0 + self.opts.attn_chunk)
            s = torch.einsum("bthd,bld->bhtl", q[:, t0:t1], K) * scale
            allow = (pos[None, :] <= (p0 + torch.arange(t0, t1))[:, None])[None, None]
            if sel is not None:
                allow = allow & sel[:, None, t0:t1]
            s = s.masked_fill(~allow, float("-inf"))
            out[:, t0:t1] = torch.einsum("bhtl,bld->bthd", torch.softmax(s, -1), V)
        return self._lin(out.reshape(B, T, -1), W["attention.wo"], v, True)

    # ---- feed-forward -------------------------------------------------------

    def _dense(self, W, x, v, prefix):
        h = clamped_relu2(self._lin(x, W[prefix + ".w1"], v, True), self.cfg.clamp)
        return self._lin(h, W[prefix + ".w2"], v, True)

    def _route(self, W, xs, allowed=None):
        c = self.cfg
        scores = torch.sigmoid(xs @ W["gate"].T)
        keys = scores + W["router_bias"]
        if allowed is not None:
            keys = keys.masked_fill(~allowed, float("-inf"))
        ids = torch.topk(keys, c.topk, dim=-1).indices
        w = scores.gather(-1, ids)
        return ids, w / w.sum(-1, keepdim=True) * c.routed_scale

    def _experts(self, b: Block, jobs, chunk: int = 32):
        """jobs: list of (variant, latent [N, latent], ids [N, k], weights [N, k]).
        Returns each job's routed output [N, latent] before the latent norm."""
        c = self.cfg
        t0 = time.time()
        need: dict[str, set[int]] = {}
        per_job = []
        for v, lat, ids, w in jobs:
            flat = ids.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=c.n_experts)
            starts = torch.cumsum(counts, 0) - counts
            per_job.append((order, counts, starts, ids.shape[1]))
            for e in torch.nonzero(counts).flatten().tolist():
                need.setdefault(v.policy.expert_format(b.index, e), set()).add(e)
            if self.collect_usage:
                u = v.usage.setdefault(b.index, [torch.zeros(c.n_experts), torch.zeros(c.n_experts)])
                u[0] += counts.float()
                u[1] += torch.zeros(c.n_experts).index_add_(0, flat, w.reshape(-1))
        accs = [torch.zeros_like(lat) for _, lat, _, _ in jobs]
        experts = sorted(set().union(*need.values())) if need else []
        p = f"layers.{b.ffn_at}.experts."
        names = []
        for e in experts:
            names += [f"{p}{e}.w1.weight", f"{p}{e}.w1.weight_scale",
                      f"{p}{e}.w2.weight", f"{p}{e}.w2.weight_scale"]
        raw = self.ck.read_many(names)
        for fmt, es in need.items():
            es = sorted(es)
            for i in range(0, len(es), chunk):
                part = es[i:i + chunk]
                w1 = torch.stack([dequant_mxfp4(raw[f"{p}{e}.w1.weight"], raw[f"{p}{e}.w1.weight_scale"]) for e in part])
                w2 = torch.stack([dequant_mxfp4(raw[f"{p}{e}.w2.weight"], raw[f"{p}{e}.w2.weight_scale"]) for e in part])
                quantized = None
                for n, e in enumerate(part):
                    for j, (v, lat, ids, wts) in enumerate(jobs):
                        if v.policy.expert_format(b.index, e) != fmt:
                            continue
                        order, counts, starts, k = per_job[j]
                        cnt = int(counts[e])
                        if cnt == 0:
                            continue
                        if quantized is None:  # the format alone decides the weights
                            t2 = time.time()
                            quantized = (v.policy.expert(fmt, w1), v.policy.expert(fmt, w2))
                            self.timings["quantize"] = self.timings.get("quantize", 0.0) + time.time() - t2
                        q1, q2 = quantized
                        sl = order[int(starts[e]):int(starts[e]) + cnt]
                        rows = sl // k
                        xs = lat[rows]
                        if v.served or self.opts.fp8_acts:
                            xs = mxfp8_act(xs)
                        h = clamped_relu2(xs @ q1[n].T, c.clamp)
                        if v.served or self.opts.fp8_acts:
                            h = mxfp8_act(h)
                        accs[j].index_add_(0, rows, (h @ q2[n].T) * wts.reshape(-1)[sl][:, None])
        self.timings["experts"] = self.timings.get("experts", 0.0) + time.time() - t0
        return accs

    # ---- whole model ------------------------------------------------------

    def embed(self, tokens: torch.Tensor | None, variants: list[Variant]):
        toks = [v.tokens if v.tokens is not None else tokens for v in variants]
        uniq = torch.unique(torch.cat([t.reshape(-1) for t in toks]))
        rows = self.ck.rows("tok_embeddings.weight", uniq).float()
        done = {}
        for v, t in zip(variants, toks):
            key = v.policy.key()
            if key not in done:
                done[key] = v.policy.embed_rows(rows)
            e = done[key][torch.searchsorted(uniq, t)]
            v.streams = e.unsqueeze(-2).repeat_interleave(self.cfg.streams, -2).clone()

    def run_blocks(self, variants: list[Variant]):
        c = self.cfg
        for b in c.blocks:
            t0 = time.time()
            Ws = self.load_block(b, [v.policy for v in variants])
            jobs, ffn_inputs = [], []
            for v in variants:
                W = Ws[v.policy.key()]
                s = v.streams
                xm = rms_norm(self._read(s, W["attn_read"]), W["attn_norm"], c.eps)
                xsc = None
                if b.ffn == "moe":
                    xsc = rms_norm(self._read(s, W["sc_read"]), W["sc_norm"], c.eps)
                t1 = time.time()
                u = self._gdp(b, W, xm, v) if b.mixer == "gdp" else self._attn(b, W, xm, v)
                key = "gdp" if b.mixer == "gdp" else "attn"
                self.timings[key] = self.timings.get(key, 0.0) + time.time() - t1
                s = self._write(s, u, W["attn_write"], W["attn_keep"], v)
                v.streams = s
                if b.ffn is None:
                    continue
                xf = rms_norm(self._read(s, W["ffn_read"]), W["ffn_norm"], c.eps)
                if b.ffn == "dense":
                    u = self._dense(W, xf, v, "ffn.ffn")
                    v.streams = self._write(s, u, W["ffn_write"], W["ffn_keep"], v)
                    continue
                xs = xsc.reshape(-1, xsc.shape[-1])
                ids, wts = self._route(W, xs, v.policy.router_mask(b.index))
                lat = xs @ W["routed_expert_down_proj"].T
                jobs.append((v, lat, ids, wts))
                ffn_inputs.append((v, W, xf))
            if jobs:
                accs = self._experts(b, jobs)
                for (v, W, xf), acc in zip(ffn_inputs, accs):
                    routed = rms_norm(acc, W["latent_norm"], c.eps) @ W["routed_expert_up_proj"].T
                    shared = self._dense(W, xf, v, "shared_experts")
                    u = routed.view(*xf.shape[:-1], -1) + shared
                    v.streams = self._write(v.streams, u, W["ffn_write"], W["ffn_keep"], v)
            del Ws
            if self.on_block is not None:
                for v in variants:
                    self.on_block(b, v, v.streams)
            if self.verbose:
                print(f"  block {b.index:2d} {b.mixer}{'+' + b.ffn if b.ffn else ''}"
                      f" {time.time() - t0:6.2f}s", file=sys.stderr, flush=True)

    def final_hidden(self, variants: list[Variant]) -> list[torch.Tensor]:
        logit = self.ck.read("wide_residual_readout.read_logit").float()
        norm = self.ck.read("norm.weight").float()
        if self.opts.norm_offset:
            norm = norm + 1.0
        return [rms_norm(self._read(v.streams, logit), norm, self.cfg.eps) for v in variants]

    def head_weight(self, policy: Policy) -> torch.Tensor:
        """Output projection as BF16 (rows are converted to FP32 in chunks)."""
        w = self.ck.read("output.weight")
        if type(policy).head is Policy.head:
            return w
        out = torch.empty_like(w)
        for r in range(0, w.shape[0], 16384):
            out[r:r + 16384] = policy.head(w[r:r + 16384].float()).bfloat16()
        return out

    @staticmethod
    def logits(h: torch.Tensor, head: torch.Tensor, rows: int = 32768) -> torch.Tensor:
        """FP32 logits [N, vocab] of hidden states h [N, dim]."""
        out = torch.empty(h.shape[0], head.shape[0])
        for r in range(0, head.shape[0], rows):
            out[:, r:r + rows] = h @ head[r:r + rows].float().T
        return out

    def forward(self, tokens: torch.Tensor, variants: list[Variant]) -> list[torch.Tensor]:
        """Run tokens [B, T] (appended to each variant's cache). Returns the
        final normed hidden states [B, T, dim] per variant."""
        self.embed(tokens, variants)
        self.run_blocks(variants)
        return self.final_hidden(variants)


# --------------------------------------------------------------------------
# Tokenizer (mistral-common, as an oracle)
# --------------------------------------------------------------------------


def load_tokenizer(path: str):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    return MistralTokenizer.from_file(os.path.join(os.path.expanduser(path), "tekken.json"))


def chat_tokens(tok, text: str, effort: str = "low") -> list[int]:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    req = ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort=effort)
    return tok.encode_chat_completion(req).tokens


def text_tokens(tok, text: str, bos: bool = True) -> list[int]:
    return tok.instruct_tokenizer.tokenizer.encode(text, bos=bos, eos=False)


def decode(tok, ids: list[int]) -> str:
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    return tok.instruct_tokenizer.tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def greedy(model: Model, variant: Variant, head: torch.Tensor, prompt: list[int],
           max_new: int, eos: int | None, log=None):
    """Prefill then greedy decode one token at a time. Returns the new IDs and
    the seconds each decode step took."""
    variant.cache = {}
    h = model.forward(torch.tensor([prompt]), [variant])[0]
    logits = Model.logits(h[0, -1:], head)[0]
    ids, times = [], []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        ids.append(nxt)
        if log:
            log(nxt)
        if eos is not None and nxt == eos:
            break
        t0 = time.time()
        h = model.forward(torch.tensor([[nxt]]), [variant])[0]
        logits = Model.logits(h[0, -1:], head)[0]
        times.append(time.time() - t0)
    return ids, times


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="raw text (BOS + text)")
    g.add_argument("--chat", help="one user message with the official chat template")
    g.add_argument("--ids", help="comma-separated token IDs")
    g.add_argument("--prompt-file", help="raw text file (BOS + text)")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-new", type=int, default=0, help="greedy decode steps")
    ap.add_argument("--dump", help="safetensors file for per-block streams and logits")
    ap.add_argument("--dump-last", type=int, default=0, help="positions to dump (0 = all)")
    ap.add_argument("--check-decode", type=int, default=0,
                    help="also prefill all but the last N prompt IDs and decode them one by one; compare logits")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-fp8-weights", action="store_true")
    ap.add_argument("--served", action="store_true",
                    help="emulate serving rounding: MXFP8 activations, BF16 streams, FP8 KV")
    ap.add_argument("--k-layout", choices=("head", "householder"), default="head")
    ap.add_argument("--norm-offset", action="store_true", help="read RMSNorm weights as 1 + w")
    ap.add_argument("--topk", type=int, default=0, help="override the DSA top-k (indexer checks)")
    ap.add_argument("--fp8-index-keys", action="store_true",
                    help="round indexer keys to FP8 E4M3 with a power-of-two scale per position")
    args = ap.parse_args(argv)

    opts = Options(fp8_weights=not args.no_fp8_weights, k_layout=args.k_layout,
                   norm_offset=args.norm_offset, fp8_index_keys=args.fp8_index_keys)
    model = Model(args.model, opts, threads=args.threads)
    if args.topk:
        model.cfg.dsa_topk = args.topk
    tok = load_tokenizer(args.model)
    if args.ids:
        ids = [int(x) for x in args.ids.split(",")]
    elif args.chat:
        ids = chat_tokens(tok, args.chat, args.reasoning_effort)
    elif args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            ids = text_tokens(tok, f.read())
    else:
        ids = text_tokens(tok, args.prompt)
    print(f"prompt: {len(ids)} IDs: {ids[:16]}{'...' if len(ids) > 16 else ''}", file=sys.stderr)
    variant = Variant("reference", Policy(), served=args.served)

    dump: dict[str, torch.Tensor] = {}
    T = len(ids)
    keep = slice(None) if args.dump_last <= 0 else slice(max(0, T - args.dump_last), None)
    if args.dump:
        def on_block(b, v, s):
            dump[f"block.{b.index:02d}.streams"] = s[0, keep].clone()
        model.on_block = on_block

    t0 = time.time()
    head = model.head_weight(Policy())
    h = model.forward(torch.tensor([ids]), [variant])[0]
    logits = Model.logits(h[0, keep], head)
    t_prefill = time.time() - t0
    model.on_block = None
    lp = torch.log_softmax(logits[-1], -1)
    top = torch.topk(lp, 10)
    print(f"prefill {T} IDs in {t_prefill:.1f} s ({T / t_prefill:.2f} IDs/s); "
          f"read {model.ck.bytes_read / 2**30:.1f} GiB; "
          f"{json.dumps({k: round(v, 1) for k, v in model.timings.items()})}", file=sys.stderr)
    print("next-token top 10:")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {i:7d} {math.exp(p):.4f} {decode(tok, [i])!r}")
    if T > 1 and args.dump_last <= 0:
        lp_all = torch.log_softmax(logits[:-1], -1)
        tgt = torch.tensor(ids[1:])
        nll = -lp_all.gather(-1, tgt[:, None]).mean()
        print(f"prompt NLL {float(nll):.4f} (ppl {math.exp(float(nll)):.2f}) over {tgt.shape[0]} positions")
    if args.dump:
        from safetensors.torch import save_file
        dump["tokens"] = torch.tensor(ids, dtype=torch.int64)
        dump["final_hidden"] = h[0, keep].contiguous()
        dump["logits"] = logits.contiguous()
        save_file(dump, args.dump, metadata={"model": "NemoChonk-Nano-95B-A7B", "positions": str(keep)})
        print(f"wrote {args.dump}", file=sys.stderr)

    if args.check_decode:
        n = args.check_decode
        model.verbose = False
        v2 = Variant("decode-check", Policy(), served=args.served)
        model.forward(torch.tensor([ids[:-n]]), [v2])
        for k in range(n):
            pos = T - n + k
            hh = model.forward(torch.tensor([[ids[pos]]]), [v2])[0]
            lk = Model.logits(hh[0, -1:], head)[0]
            ref = Model.logits(h[0, pos:pos + 1], head)[0]
            same = int(lk.argmax()) == int(ref.argmax())
            print(f"decode check position {pos}: max |dlogit| {float((lk - ref).abs().max()):.3e}"
                  f" (logit scale {float(ref.abs().max()):.1f}) argmax same {same}")

    if args.max_new:
        eos = tok.instruct_tokenizer.tokenizer.eos_id
        model.verbose = False
        v3 = Variant("greedy", Policy(), served=args.served)
        new, times = greedy(model, v3, head, ids, args.max_new, eos,
                            log=lambda i: print(decode(tok, [i]), end="", flush=True))
        print()
        if times:
            print(f"decode: {len(times)} steps, median {sorted(times)[len(times) // 2]:.2f} s/token",
                  file=sys.stderr)
        print("greedy:", repr(decode(tok, new)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
