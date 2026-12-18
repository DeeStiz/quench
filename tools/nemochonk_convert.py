#!/usr/bin/env python3
"""NemoChonk converter: requantise the consolidated checkpoint for Quench.

Turns ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL (MXFP4 routed experts,
BF16 and FP8-qscale rest) into the format the requantisation study recommends
(docs/nemochonk.md#recommendation, #converted-checkpoint):

- routed experts at 2, 3 or 4 bits per (layer, expert) from an allocation file
  (tools/nemochonk_alloc_ks33mg.json): q2g128a, q3g128c, q4g128c, BF16 scale and
  bias per 128 codes, packed per layer in the pinned expert layout with the
  U32 [experts, 5] table the MoE kernels read (src/nemochonk_moe.h);
- the other matrices at q4g64 (MLX's rule), router, decay, beta and indexer
  head weights at q8g64, the output head at q8g64, all from the BF16 source
  (the FP8 qscales are dropped, as the study's requantising policies do);
- read, write and retention logits and A_log, dt_bias widened to F32; the
  q, k and v conv weights joined into one BF16 [C, conv]; norms stay BF16;
- the MTP head included, the vision encoder left out.

Core (numpy and the standard library only; tests/nemochonk_convert_test.py):
    mxfp4_dequant, quantize, dequantize, pack_codes, unpack_codes, LADDER,
    allocate, write_safetensors (and the streaming ShardWriter).

Commands (python3.15 tools/nemochonk_convert.py CMD ...):
    plan     --model SRC --alloc FILE              tensor list and sizes, no writes
    convert  --model SRC --alloc FILE --out DST    stream the conversion (resumable)
    verify   --model SRC --out DST [--study]       headers, alignment, sizes, and a
             round trip of sampled tensors against the source (--study: against
             tools/nemochonk_quant_study.py's torch rules; needs torch)

Tooling only: nothing here is on the inference path.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import shutil
import struct
import sys
import time
from collections import namedtuple
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

F32 = np.float32
FORMAT = "quench-nemochonk/1"
EXPERT_LAYOUT = "lsb-stream-u32/g128/bf16-scale-then-bias/record5"
EXPERT_GROUP = 128

# ---------------------------------------------------------------------------
# BF16 helpers
# ---------------------------------------------------------------------------


def bf16_bits(x) -> np.ndarray:
    """float32 -> BF16 bits (uint16), round to nearest even (as torch)."""
    b = np.ascontiguousarray(x, F32).view(np.uint32)
    r = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    nan = np.isnan(np.ascontiguousarray(x, F32))
    if nan.any():
        r = np.where(nan, (b >> np.uint32(16)) | np.uint32(0x40), r)
    return r.astype(np.uint16)


def bf16_value(bits) -> np.ndarray:
    """BF16 bits (uint16) -> float32."""
    return (np.asarray(bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)


def bf16_round(x) -> np.ndarray:
    return bf16_value(bf16_bits(x))


# ---------------------------------------------------------------------------
# Code packing: one LSB-first bit stream per row in little-endian uint32 words
# ---------------------------------------------------------------------------


def pack_codes(codes, bits: int) -> np.ndarray:
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError("codes must be 2-D (rows, cols)")
    if not 1 <= bits <= 8:
        raise ValueError(f"bits {bits} outside 1..8")
    rows, cols = codes.shape
    if cols % 32:
        raise ValueError(f"{cols} columns is not a multiple of 32")
    if codes.size and int(codes.max()) >> bits:
        raise ValueError(f"a code does not fit in {bits} bits")
    c = codes.astype(np.uint64).reshape(rows, cols // 32, 32)
    words = np.zeros((rows, cols // 32, bits), np.uint64)
    for i in range(32):  # 32 code positions per run of 'bits' words, vectorised over rows
        k, sh = divmod(i * bits, 32)
        words[:, :, k] |= (c[:, :, i] << np.uint64(sh)) & np.uint64(0xFFFFFFFF)
        if sh + bits > 32:
            words[:, :, k + 1] |= c[:, :, i] >> np.uint64(32 - sh)
    return words.astype(np.uint32).reshape(rows, cols * bits // 32)


def unpack_codes(words, bits: int, cols: int) -> np.ndarray:
    words = np.asarray(words, np.uint32)
    rows = words.shape[0]
    if cols % 32 or words.shape[1] != cols * bits // 32:
        raise ValueError("word count does not match the columns")
    w = words.astype(np.uint64).reshape(rows, cols // 32, bits)
    out = np.empty((rows, cols // 32, 32), np.uint32)
    mask = np.uint64((1 << bits) - 1)
    for i in range(32):
        k, sh = divmod(i * bits, 32)
        v = w[:, :, k] >> np.uint64(sh)
        if sh + bits > 32:
            v = v | (w[:, :, k + 1] << np.uint64(32 - sh))
        out[:, :, i] = (v & mask).astype(np.uint32)
    return out.reshape(rows, cols)


# ---------------------------------------------------------------------------
# MXFP4 (OCP): E2M1 codes, low nibble first, UE8M0 scale per 32 values
# ---------------------------------------------------------------------------

_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], F32)


def mxfp4_dequant(words, scales) -> np.ndarray:
    words = np.asarray(words, np.uint8)
    scales = np.asarray(scales, np.uint8)
    n = words.shape[-1] * 2
    if scales.shape[-1] * 32 != n or scales.shape[:-1] != words.shape[:-1]:
        raise ValueError("MXFP4 words and scales disagree")
    out = np.empty((*words.shape[:-1], words.shape[-1], 2), F32)
    out[..., 0] = _E2M1[words & 0xF]
    out[..., 1] = _E2M1[words >> 4]
    out = out.reshape(*scales.shape, 32)
    s = np.ldexp(F32(1), scales.astype(np.int32) - 127).astype(F32)
    out *= s[..., None]
    return out.reshape(*words.shape[:-1], n)


# ---------------------------------------------------------------------------
# Affine quantisation (b-bit codes, BF16 scale and bias per group)
# ---------------------------------------------------------------------------

Quant = namedtuple("Quant", "codes scales biases")
MODES = ("", "c", "a")
_PAIRS = {
    "c": [(r, r) for r in (1.0, 0.9, 0.8, 0.7, 0.6)],
    "a": [(a, b) for a in (1.0, 0.85, 0.7, 0.55) for b in (1.0, 0.85, 0.7, 0.55)],
}
CHUNK_GROUPS = 1 << 13  # groups per pass: keeps temporaries in cache


def _mlx(x, n):
    """MLX's rule (mx.quantize; the study's affine() without clip): the
    larger-magnitude edge is exact. x (G, group) -> codes, scale, bias (F32)."""
    lo = x.min(-1, keepdims=True)
    hi = x.max(-1, keepdims=True)
    mask = np.abs(lo) > np.abs(hi)
    scale = np.maximum((hi - lo) / n, F32(1e-7)).astype(F32)
    scale = np.where(mask, scale, -scale).astype(F32)
    edge = np.where(mask, lo, hi).astype(F32)
    q0 = np.round(edge / scale).astype(F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(q0 != 0, edge / q0, scale).astype(F32)
    bias = np.where(q0 == 0, F32(0), edge).astype(F32)
    t = x - bias
    t /= scale
    np.rint(t, out=t)
    np.clip(t, 0, n, out=t)
    return t, scale, bias


def _free(x, n, mode):
    """The study's affine_free(): a BF16 scale (hi - lo) / n and bias lo per
    group over the clip pairs of the mode, least squared error kept (the first
    on ties). x (G, group) -> codes, scale, bias (F32, BF16-exact)."""
    lo0 = x.min(-1, keepdims=True)
    hi0 = x.max(-1, keepdims=True)
    t = np.empty_like(x)
    best_err = best_s = best_b = None
    for a, b in _PAIRS[mode]:
        lo, hi = lo0 * F32(a), hi0 * F32(b)
        scale = bf16_round(np.maximum((hi - lo) / n, F32(1e-8)))
        bias = bf16_round(lo)
        np.subtract(x, bias, out=t)
        np.divide(t, scale, out=t)
        np.rint(t, out=t)
        np.clip(t, 0, n, out=t)
        np.multiply(t, scale, out=t)
        np.add(t, bias, out=t)
        np.subtract(t, x, out=t)
        np.square(t, out=t)
        err = t.sum(-1, keepdims=True, dtype=F32)
        if best_err is None:
            best_err, best_s, best_b = err, scale, bias
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, scale, best_s)
            best_b = np.where(better, bias, best_b)
    np.subtract(x, best_b, out=t)
    np.divide(t, best_s, out=t)
    np.rint(t, out=t)
    np.clip(t, 0, n, out=t)
    return t, best_s, best_b


def quantize(w, bits: int, group: int, mode: str = "") -> Quant:
    """w float32 (rows, cols) -> Quant(codes uint32 (rows, cols*bits/32),
    scales and biases BF16 bits uint16 (rows, cols/group)). mode '' is MLX's
    rule, 'c' and 'a' the study's free-range searches."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    w = np.asarray(w)
    if w.ndim != 2:
        raise ValueError("w must be 2-D")
    rows, cols = w.shape
    if not 1 <= bits <= 8 or group <= 0 or cols % group or (cols * bits) % 32 or cols % 32:
        raise ValueError(f"cannot quantise {cols} columns at {bits} bits, group {group}")
    x = np.ascontiguousarray(w, F32).reshape(-1, group)
    n = F32((1 << bits) - 1)
    G = x.shape[0]
    codes = np.empty((G, group), np.uint8)
    scales = np.empty((G, 1), F32)
    biases = np.empty((G, 1), F32)
    step = max(1, CHUNK_GROUPS * 128 // group)
    for g0 in range(0, G, step):
        sl = slice(g0, min(G, g0 + step))
        q, s, b = _mlx(x[sl], n) if mode == "" else _free(x[sl], n, mode)
        codes[sl], scales[sl], biases[sl] = q, s, b
    return Quant(pack_codes(codes.reshape(rows, cols), bits),
                 bf16_bits(scales).reshape(rows, cols // group),
                 bf16_bits(biases).reshape(rows, cols // group))


def dequantize(q: Quant, bits: int, group: int) -> np.ndarray:
    """code * scale + bias in F32 (two roundings, as the study computes it)."""
    rows = q.codes.shape[0]
    cols = q.codes.shape[1] * 32 // bits
    c = unpack_codes(q.codes, bits, cols).astype(F32).reshape(rows, cols // group, group)
    s = bf16_value(q.scales)[..., None]
    b = bf16_value(q.biases)[..., None]
    return (c * s + b).astype(F32).reshape(rows, cols)


# ---------------------------------------------------------------------------
# Allocation: the study's greedy knapsack (tools/nemochonk_quant_study.py)
# ---------------------------------------------------------------------------

LADDER = [("q2g128a", 2.25, 0.122), ("q3g128c", 3.25, 0.036), ("q4g128c", 4.25, 0.0097)]


def allocate(usage, budget_bpw, ladder=LADDER, smooth="mean"):
    """usage {layer: [routing weight per expert]} -> {(layer, expert): format}.
    Every expert starts on the lowest rung; the expert with the largest usage x
    MSE drop per added bit is upgraded while the mean stays within budget_bpw.
    Ties go to the lowest (layer, expert). The converter itself reads widths
    from an allocation file; this reproduces how such files are made."""
    u = {}
    for layer, ws in usage.items():
        ws = [float(v) for v in ws]
        mean = sum(ws) / len(ws)
        for e, w in enumerate(ws):
            v = math.sqrt(w) if smooth == "sqrt" else w + mean if smooth == "mean" else w
            u[(int(layer), e)] = v + 1e-9
    level = {k: 0 for k in u}
    budget = budget_bpw * len(u)
    spent = ladder[0][1] * len(u)

    def gain(k, lv):
        return u[k] * (ladder[lv][2] - ladder[lv + 1][2]) / (ladder[lv + 1][1] - ladder[lv][1])

    heap = [(-gain(k, 0), k) for k in u] if len(ladder) > 1 else []
    heapq.heapify(heap)
    while heap:
        _, k = heapq.heappop(heap)
        lv = level[k]
        step = ladder[lv + 1][1] - ladder[lv][1]
        if spent + step > budget + 1e-9:
            continue
        spent += step
        level[k] = lv + 1
        if lv + 2 < len(ladder):
            heapq.heappush(heap, (-gain(k, lv + 1), k))
    return {k: ladder[lv][0] for k, lv in level.items()}


# ---------------------------------------------------------------------------
# Safetensors with every tensor on a 16-byte file offset
# ---------------------------------------------------------------------------

DTYPE_SIZE = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "U16": 2, "I16": 2, "F16": 2,
              "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
ALIGN = 16


def tensor_bytes(dtype: str, shape) -> int:
    if dtype not in DTYPE_SIZE:
        raise ValueError(f"unknown dtype {dtype}")
    return DTYPE_SIZE[dtype] * math.prod(shape)


PAD_PREFIX = "__pad__."


def _layout(tensors, metadata):
    """[(name, dtype, shape)] -> (header bytes incl. length prefix, {name: (begin, end)},
    payload bytes). Each gap before a 16-byte boundary is indexed as a zero
    U8 [gap] tensor named __pad__.<n>, so the byte buffer has no holes (the
    safetensors format forbids them) and every real tensor stays aligned."""
    offsets, pos, pads = {}, 0, 0
    header = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    for name, dtype, shape in tensors:
        if name in offsets:
            raise ValueError(f"duplicate tensor {name}")
        if name.startswith(PAD_PREFIX):
            raise ValueError(f"{name}: the {PAD_PREFIX} prefix is reserved for padding")
        n = tensor_bytes(dtype, shape)
        aligned = -(-pos // ALIGN) * ALIGN
        if aligned > pos:
            header[f"{PAD_PREFIX}{pads}"] = {"dtype": "U8", "shape": [aligned - pos],
                                             "data_offsets": [pos, aligned]}
            pads += 1
        pos = aligned
        offsets[name] = (pos, pos + n)
        header[name] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [pos, pos + n]}
        pos += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-(8 + len(raw))) % ALIGN)
    return struct.pack("<Q", len(raw)) + raw, offsets, pos


class ShardWriter:
    """Writes the header first, then each tensor's bytes in layout order,
    possibly in several pieces, padding to 16 bytes between tensors."""

    def __init__(self, path, tensors, metadata, nocache=True):
        self.path = Path(path)
        self.order = [(n, tensor_bytes(d, s)) for n, d, s in tensors]
        self.head, self.offsets, self.payload = _layout(tensors, metadata)
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        if nocache and fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        self._write(self.head)
        self.pos = 0  # payload bytes written
        self.i = 0  # current tensor
        self.left = self.order[0][1] if self.order else 0
        self._skip_empty()

    def _write(self, data):
        view = memoryview(data).cast("B")
        while len(view):
            k = os.write(self.fd, view[:1 << 30])
            view = view[k:]

    def _skip_empty(self):
        while self.i < len(self.order) and self.left == 0:
            self.i += 1
            if self.i < len(self.order):
                self._pad()
                self.left = self.order[self.i][1]

    def _pad(self):
        begin = self.offsets[self.order[self.i][0]][0]
        if begin > self.pos:
            self._write(b"\0" * (begin - self.pos))
            self.pos = begin

    def write(self, name, data):
        if self.i >= len(self.order) or self.order[self.i][0] != name:
            want = self.order[self.i][0] if self.i < len(self.order) else None
            raise ValueError(f"wrote {name}, expected {want}")
        if isinstance(data, np.ndarray):
            data = np.ascontiguousarray(data)
        n = memoryview(data).nbytes
        if n > self.left:
            raise ValueError(f"{name}: {n} bytes, {self.left} left")
        self._write(data)
        self.pos += n
        self.left -= n
        self._skip_empty()

    def close(self):
        if self.i < len(self.order):
            raise ValueError(f"{self.path.name}: {self.order[self.i][0]} incomplete")
        os.fsync(self.fd)
        os.close(self.fd)
        self.fd = None
        return len(self.head) + self.pos

    def abort(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def write_safetensors(path, tensors, metadata):
    """tensors {name: (dtype, shape, bytes)} in order; every tensor starts on
    a 16-byte file offset. Refuses data whose size disagrees with the shape."""
    for name, (dtype, shape, data) in tensors.items():
        if len(data) != tensor_bytes(dtype, shape):
            raise ValueError(f"{name}: {len(data)} bytes for {dtype} {list(shape)}")
    w = ShardWriter(path, [(n, d, s) for n, (d, s, _) in tensors.items()], metadata, nocache=False)
    try:
        for name, (_, _, data) in tensors.items():
            w.write(name, data)
        return w.close()
    except BaseException:
        w.abort()
        raise


def read_header(path):
    """(header dict without __metadata__, metadata, payload start)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, meta, 8 + n


# ---------------------------------------------------------------------------
# Source checkpoint (Mistral consolidated), read with pread and F_NOCACHE
# ---------------------------------------------------------------------------


def _pread(fd, n, off):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = os.preadv(fd, [view[got:got + min(n - got, 1 << 30)]], off + got)
        if k <= 0:
            raise OSError(f"short read at {off + got}")
        got += k
    return buf


NP_DTYPE = {"U8": np.uint8, "BF16": np.uint16, "F32": np.float32, "U32": np.uint32, "F16": np.float16}


class Source:
    """Tensors of a consolidated checkpoint, read on demand without filling the
    page cache (the live server's pages stay put)."""

    def __init__(self, root, nocache=True):
        self.root = Path(os.path.expanduser(root))
        self.where = json.loads((self.root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.params = json.loads((self.root / "params.json").read_text())
        self.files = {}
        for fname in sorted(set(self.where.values())):
            fd = os.open(self.root / fname, os.O_RDONLY)
            if nocache and fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            self.files[fname] = (fd, 8 + n, json.loads(os.pread(fd, n, 8)))
        self.bytes_read = 0

    def info(self, name):
        fname = self.where[name]
        fd, base, header = self.files[fname]
        h = header[name]
        a, b = h["data_offsets"]
        return fname, fd, base + a, b - a, h["dtype"], h["shape"]

    def dtype(self, name):
        return self.info(name)[4]

    def shape(self, name):
        return list(self.info(name)[5])

    def read_many(self, names, gap=1 << 20):
        """{name: ndarray} (BF16 as uint16 bits), neighbours coalesced into one read."""
        items = sorted((self.info(n) + (n,) for n in names), key=lambda t: (t[0], t[2]))
        out, i = {}, 0
        while i < len(items):
            fname, fd, start, n = items[i][:4]
            end, j = start + n, i + 1
            while j < len(items) and items[j][0] == fname and items[j][2] - end <= gap:
                end = max(end, items[j][2] + items[j][3])
                j += 1
            buf = _pread(fd, end - start, start)
            self.bytes_read += end - start
            for _, _, off, nb, dt, shape, name in items[i:j]:
                a = np.frombuffer(buf, np.uint8, nb, off - start).view(NP_DTYPE[dt]).reshape(shape)
                out[name] = a
            i = j
        return out

    def read(self, name):
        return self.read_many([name])[name]

    def read_rows(self, name, r0, r1):
        """Rows r0..r1 of a 2-D tensor."""
        _, fd, off, nb, dt, shape = self.info(name)
        row = nb // shape[0]
        buf = _pread(fd, (r1 - r0) * row, off + r0 * row)
        self.bytes_read += (r1 - r0) * row
        return np.frombuffer(buf, NP_DTYPE[dt]).reshape(r1 - r0, *shape[1:])

    def float32(self, name):
        a = self.read(name)
        return bf16_value(a) if self.dtype(name) == "BF16" else np.asarray(a, F32)


def as_f32(a, dtype):
    return bf16_value(a) if dtype == "BF16" else np.asarray(a, F32)


# ---------------------------------------------------------------------------
# The conversion plan
# ---------------------------------------------------------------------------

VISION_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
RUNGS = {2: ("q2g128a", "a"), 3: ("q3g128c", "c"), 4: ("q4g128c", "c")}
LOGIT_SUFFIXES = ("read_logit", "write_logit", "retention_logit")
# 2-D matrices (relative names) and their format: (bits, group, kind)
Q8 = (8, 64)
Q4 = (4, 64)
MATRIX_FMT = {
    # GDP mixer
    "attention.wq": Q4, "attention.wk": Q4, "attention.wv": Q4, "attention.wo": Q4,
    "attention.wo_gate": Q4, "attention.w_decay": Q8, "attention.w_beta": Q8,
    # DSA indexer
    "attention.indexer.wq_b": Q4, "attention.indexer.wk": Q4, "attention.indexer.weights_proj": Q8,
    # MoE and dense FFNs
    "gate": Q8, "routed_expert_down_proj": Q4, "routed_expert_up_proj": Q4,
    "shared_experts.w1": Q4, "shared_experts.w2": Q4, "ffn.ffn.w1": Q4, "ffn.ffn.w2": Q4,
}
TOP_FMT = {"tok_embeddings": Q4, "output": Q8, "mtp_linear": Q4}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_blocks(params):
    """Blocks of the hybrid pattern as the oracle and the C reader read them:
    [{block, mixer, mix_layer, ffn, ffn_layer}] (an MoE block's weights sit
    under its mixer's sublayer index, a dense FFN's under its own)."""
    blocks = []
    for i, ch in enumerate(params["hybrid_layer_pattern"]):
        if ch in "M*":
            blocks.append({"block": len(blocks), "mixer": "gdp" if ch == "M" else "attn",
                           "mix_layer": i, "ffn": None, "ffn_layer": None})
        elif ch in "-E":
            b = blocks[-1]
            b["ffn"] = "dense" if ch == "-" else "moe"
            b["ffn_layer"] = i if ch == "-" else b["mix_layer"]
        else:
            raise ValueError(f"unknown pattern symbol {ch!r}")
    return blocks


def _split(name):
    """'layers.12.attention.wq.weight' -> ('layers.12.', 'attention.wq', 'weight')."""
    if name.startswith(("layers.", "mtp_layers.")):
        a, b, rest = name.split(".", 2)
        prefix = f"{a}.{b}."
    else:
        prefix, rest = "", name
    stem, _, suffix = rest.rpartition(".")
    return prefix, stem, suffix


class Plan:
    """Every output tensor with its dtype, shape and how it is made, from the
    source index and the allocation alone (no weights read)."""

    def __init__(self, src: Source, alloc_path, mtp_expert_bits=2, shard_gib=2.0):
        self.src = src
        p = src.params
        self.alloc_path = Path(alloc_path)
        self.alloc_sha = sha256_file(self.alloc_path)
        alloc = json.loads(self.alloc_path.read_text())
        self.alloc = alloc
        self.mtp_expert_bits = int(mtp_expert_bits)
        if self.mtp_expert_bits not in RUNGS:
            raise ValueError("--mtp-expert-bits must be 2, 3 or 4")
        moe = p["moe"]
        self.n_experts = moe["num_experts"]
        self.hidden = moe["expert_hidden_dim"]
        self.latent = moe["expert_latent_dim"]
        self.blocks = model_blocks(p)
        moe_layers = [b["ffn_layer"] for b in self.blocks if b["ffn"] == "moe"]
        self.widths = {}
        for row in alloc["layers"]:
            if len(row["bits"]) != self.n_experts or not set(row["bits"]) <= set(RUNGS):
                raise ValueError(f"allocation layer {row['layer']}: bad widths")
            blk = self.blocks[row["block"]]
            if blk["ffn"] != "moe" or blk["ffn_layer"] != row["layer"]:
                raise ValueError(f"allocation block {row['block']} is not MoE layer {row['layer']}")
            self.widths[f"layers.{row['layer']}."] = [int(b) for b in row["bits"]]
        if sorted(int(k.split(".")[1]) for k in self.widths) != sorted(moe_layers):
            raise ValueError("the allocation's layers are not the checkpoint's MoE layers")
        counts = {RUNGS[b][0]: 0 for b in RUNGS}
        for ws in self.widths.values():
            for b in ws:
                counts[RUNGS[b][0]] += 1
        if "counts" in alloc and {k: alloc["counts"].get(k, 0) for k in counts} != counts:
            raise ValueError(f"allocation counts {alloc['counts']} disagree with its widths {counts}")
        self.counts = counts
        has_mtp = any(n.startswith("mtp_layers.0.experts.") for n in src.where)
        if has_mtp:
            self.widths["mtp_layers.0."] = [self.mtp_expert_bits] * self.n_experts

        self.items = []  # (shard key, kind, out name, dtype, shape, info)
        self.quant = {}  # packed matrix -> {"bits", "group", "mode"}
        self.dropped = {"qscale": [], "vision": [], "expert_sources": 0}
        self.handled = set()
        self._build()

    # -- naming ----------------------------------------------------------
    def _matrix(self, shard, name, out, bits, group, mode=""):
        rows, cols = self.src.shape(name)
        if self.src.dtype(name) != "BF16":
            raise ValueError(f"{name}: expected BF16, found {self.src.dtype(name)}")
        info = {"src": [name], "bits": bits, "group": group, "mode": mode, "rows": rows, "cols": cols}
        self.items.append((shard, "matrix", out, None, None, info))
        self.quant[out] = {"bits": bits, "group": group, "mode": mode, "shape": [rows, cols]}
        self.handled.add(name)

    def _copy(self, shard, name, out, dtype):
        sdt = self.src.dtype(name)
        if sdt not in ("BF16", "F32"):
            raise ValueError(f"{name}: {sdt} not copied")
        self.items.append((shard, "copy", out, dtype, self.src.shape(name), {"src": [name], "from": sdt}))
        self.handled.add(name)

    def _build(self):
        src = self.src
        names = list(src.where)
        rest = []
        experts = {}
        for n in names:
            if n.startswith(VISION_PREFIXES):
                self.dropped["vision"].append(n)
                continue
            if n.endswith(".qscale_weight"):
                self.dropped["qscale"].append(n)
                continue
            if ".experts." in n:
                experts.setdefault(n.split(".experts.")[0] + ".", []).append(n)
                continue
            rest.append(n)
        # Shards: one per MoE layer's experts (in layer order), then the rest in
        # chunks of about shard_gib.
        def layer_key(prefix):
            a, b = prefix.rstrip(".").split(".")
            return (1 if a == "mtp_layers" else 0, int(b))

        for prefix in sorted(experts, key=layer_key):
            self._experts(prefix, experts[prefix])
        # Rest: embedding, blocks in sublayer order, readout, norm, head, MTP.
        def rest_key(n):
            pre, stem, suf = _split(n)
            if n.startswith("tok_embeddings."):
                return (0, 0, n)
            if pre.startswith("layers."):
                return (1, int(pre.split(".")[1]), n)
            if n.startswith(("wide_residual_readout.", "norm.", "output.")):
                return (2, ("wide_residual_readout.", "norm.", "output.").index(n.split(".")[0] + "."), n)
            return (3, 0, n)

        conv_done = set()
        for n in sorted(rest, key=rest_key):
            pre, stem, suf = _split(n)
            shard = "rest"
            if pre == "" and stem in TOP_FMT and suf == "weight":
                bits, group = TOP_FMT[stem]
                self._matrix(shard, n, stem, bits, group)
            elif stem in MATRIX_FMT and suf == "weight":
                bits, group = MATRIX_FMT[stem]
                self._matrix(shard, n, pre + stem, bits, group)
            elif stem in ("attention.q_conv1d", "attention.k_conv1d", "attention.v_conv1d"):
                if pre in conv_done:
                    continue
                conv_done.add(pre)
                parts = [f"{pre}attention.{k}_conv1d.weight" for k in "qkv"]
                shapes = [src.shape(x) for x in parts]
                if len({s[1] for s in shapes}) != 1:
                    raise ValueError(f"{pre}: conv widths differ")
                shape = [sum(s[0] for s in shapes), shapes[0][1]]
                self.items.append((shard, "concat", pre + "attention.conv_w", "BF16", shape, {"src": parts}))
                self.handled.update(parts)
            elif suf in LOGIT_SUFFIXES or stem in ("attention.decay",) or suf == "router_biases" \
                    or stem == "router_biases":
                self._copy(shard, n, n, "F32")
            elif src.dtype(n) in ("BF16", "F32") and len(src.shape(n)) == 1:
                self._copy(shard, n, n, src.dtype(n))
            else:
                raise ValueError(f"no rule for {n} {src.dtype(n)} {src.shape(n)}")
        # assign rest shards by size
        self._assign_rest_shards()

    def _experts(self, prefix, names):
        widths = self.widths.get(prefix)
        if widths is None:
            raise ValueError(f"no widths for {prefix}experts")
        E, H, L = self.n_experts, self.hidden, self.latent
        want = {f"{prefix}experts.{e}.{m}.{s}" for e in range(E) for m in ("w1", "w2")
                for s in ("weight", "weight_scale")}
        if set(names) != want:
            raise ValueError(f"{prefix}experts: unexpected tensor set")
        for e in (0, E - 1):
            if self.src.shape(f"{prefix}experts.{e}.w1.weight") != [H, L // 2] or \
                    self.src.shape(f"{prefix}experts.{e}.w2.weight") != [L, H // 2]:
                raise ValueError(f"{prefix}experts: unexpected shapes")
        table, words, values = expert_table(widths, H, L)
        shard = prefix + "experts"
        info = {"widths": widths, "words": words, "values": values}
        self.items.append((shard, "table", prefix + "experts.table", "U32", [E, 5], {"table": table}))
        self.items.append((shard, "expert_codes", prefix + "experts.codes", "U32", [words], info))
        self.items.append((shard, "expert_scales", prefix + "experts.scales", "BF16", [values], info))
        self.handled.update(names)
        self.dropped["expert_sources"] += len(names)

    def _assign_rest_shards(self):
        cap = 2 << 30
        k, size, out = 0, 0, []
        for it in self.items:
            if it[0] != "rest":
                out.append(it)
                continue
            n = self.item_bytes(it)
            if size and size + n > cap:
                k, size = k + 1, 0
            size += n
            out.append((f"rest{k}",) + it[1:])
        self.items = out

    # -- sizes -------------------------------------------------------------
    def outputs(self, it):
        """[(name, dtype, shape)] an item writes."""
        shard, kind, out, dtype, shape, info = it
        if kind == "matrix":
            r, c, b, g = info["rows"], info["cols"], info["bits"], info["group"]
            return [(out + ".weight", "U32", [r, c * b // 32]),
                    (out + ".scales", "BF16", [r, c // g]), (out + ".biases", "BF16", [r, c // g])]
        return [(out, dtype, shape)]

    def item_bytes(self, it):
        return sum(-(-tensor_bytes(d, s) // ALIGN) * ALIGN for _, d, s in self.outputs(it))

    def shards(self):
        """[(shard file name, [items])] in order."""
        keys = []
        groups = {}
        for it in self.items:
            if it[0] not in groups:
                keys.append(it[0])
                groups[it[0]] = []
            groups[it[0]].append(it)
        n = len(keys)
        return [(f"model-{i + 1:05d}-of-{n:05d}.safetensors", groups[k]) for i, k in enumerate(keys)]

    def check_coverage(self):
        missing = [n for n in self.src.where if n not in self.handled
                   and not n.startswith(VISION_PREFIXES) and not n.endswith(".qscale_weight")]
        if missing:
            raise ValueError(f"{len(missing)} source tensors have no rule, e.g. {missing[:3]}")

    def config(self):
        """The metadata block (quench_nemochonk.json)."""
        p = self.src.params
        gdp, dsa, moe, wide = p["gdp"], p["dsa"], p["moe"], p["residual"]["wide_residual"]
        mtp = p.get("mtp") or {}
        H = gdp["n_qk_heads"]
        J = gdp["num_householder"]
        C = H * gdp["qk_head_dim"] * (1 + J) + H * J * gdp["v_head_dim"]
        return {
            "format": FORMAT,
            "source": {"name": self.src.root.name,
                       "params_sha256": sha256_file(self.src.root / "params.json"),
                       "index_sha256": sha256_file(self.src.root / "consolidated.safetensors.index.json")},
            "recipe": self.alloc.get("recipe", "?") + ", head q8g64",
            "allocation": {"file": "tools/" + self.alloc_path.name, "sha256": self.alloc_sha,
                           "recipe": self.alloc.get("recipe"), "counts": self.counts,
                           "experts_bpw": self.alloc.get("experts_bpw")},
            "mtp_expert_format": RUNGS[self.mtp_expert_bits][0],
            "affine": {"packing": "one LSB-first bit stream per row in little-endian uint32 words",
                       "scale_dtype": "BF16", "value": "code * scale + bias",
                       "rules": {"": "MLX mx.quantize (zero exact)",
                                 "c": "free bias, symmetric clip search 1.0-0.6",
                                 "a": "free bias, ends shrunk independently 1.0-0.55"}},
            "expert_layout": EXPERT_LAYOUT,
            "expert_record": ["bits", "up_word", "up_scale", "down_word", "down_scale"],
            "expert_matrices": {"up": [self.hidden, self.latent], "down": [self.latent, self.hidden],
                                "source": {"up": "w1", "down": "w2"}},
            "expert_rungs": {str(b): RUNGS[b][0] for b in RUNGS},
            "dims": {
                "dim": p["dim"], "vocab": p["vocab_size"], "eps": p["norm_eps"],
                "residual": {"streams": wide["num_residuals"], "max_forget": wide["retention"]["max_forget"],
                             "dense_hidden": p["hidden_dim"], "clamp": p["squared_relu_tanh_clamp_scale"]},
                "gdp": {"heads": H, "key_dim": gdp["qk_head_dim"], "value_dim": gdp["v_head_dim"],
                        "householder": J, "conv": gdp["conv_kernel_size"], "channels": C,
                        "conv_rows": {"q": H * gdp["qk_head_dim"], "k": H * J * gdp["qk_head_dim"],
                                      "v": H * J * gdp["v_head_dim"]}},
                "attn": {"heads": p["n_heads"], "head_dim": p["head_dim"], "kv_heads": p["n_kv_heads"],
                         "index_heads": dsa["n_heads"], "index_dim": dsa["head_dim"], "topk": dsa["topk"],
                         "eps": dsa.get("norm_eps", 1e-6), "fp8_indexer": dsa.get("fp8_indexer", False),
                         "index_key_cache": "FP8 E4M3, power-of-two scale 2^ceil(log2(amax/448)) per "
                                            "position, F32 scale (computed at run time by nca_index_key)"},
                "moe": {"experts": moe["num_experts"], "topk": moe["num_experts_per_tok"],
                        "latent": moe["expert_latent_dim"], "hidden": moe["expert_hidden_dim"],
                        "routed_scale": moe["routed_scale"], "group": EXPERT_GROUP},
            },
            "blocks": self.blocks,
            "mtp": {"included": "mtp_layers.0." in self.widths, "depth": mtp.get("depth"),
                    "layers": mtp.get("n_layers"), "prefix": "mtp_layers.0.",
                    "top": ["mtp_linear", "mtp_norm", "mtp_norm_e", "mtp_norm_h"]},
            "vision": {"included": False, "dropped_tensors": len(self.dropped["vision"]),
                       "reason": "text-only conversion; image input is refused by chat"},
            "dropped": {"qscale_weight": len(self.dropped["qscale"]),
                        "expert_mxfp4_sources": self.dropped["expert_sources"],
                        "note": "matrices are requantised from their BF16 source; the FP8 qscales "
                                "and MXFP4 scales are not kept"},
            "widened_to_f32": ["*_connection.*_logit", "shortcut_moe_reader.read_logit",
                               "wide_residual_readout.read_logit", "attention.decay.A_log",
                               "attention.decay.dt_bias"],
            "joined": {"attention.conv_w": ["attention.q_conv1d.weight", "attention.k_conv1d.weight",
                                            "attention.v_conv1d.weight"]},
            "quant": self.quant,
        }


def expert_table(widths, hidden, latent):
    """src/nemochonk_moe.c ncm_expert_table: experts in ID order, each its up
    [hidden, latent] then down [latent, hidden] codes; scales then biases per
    matrix. Returns (U32 [E, 5], code words, scale values)."""
    half = hidden * latent // EXPERT_GROUP
    t = np.zeros((len(widths), 5), np.uint32)
    w = v = 0
    for e, b in enumerate(widths):
        m = hidden * latent * b // 32
        t[e] = (b, w, v, w + m, v + 2 * half)
        w += 2 * m
        v += 4 * half
    if w > 0xFFFFFFFF or v > 0xFFFFFFFF:
        raise ValueError("expert offsets exceed 32 bits")
    return t, w, v


# ---------------------------------------------------------------------------
# Producing the tensors
# ---------------------------------------------------------------------------

ROW_CHUNK_ELEMS = 1 << 24  # source elements per read of a large matrix


def produce_matrix(src: Source, info, sink):
    """Quantise a BF16 matrix in row chunks; sink(codes, scales, biases)."""
    name = info["src"][0]
    rows, cols = info["rows"], info["cols"]
    step = max(1, ROW_CHUNK_ELEMS // cols)
    parts = ([], [], [])
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        w = bf16_value(src.read_rows(name, r0, r1))
        q = quantize(w, info["bits"], info["group"], info["mode"])
        for lst, a in zip(parts, q):
            lst.append(a)
    sink(*(np.concatenate(p) for p in parts))


def produce_copy(src: Source, it):
    _, kind, out, dtype, shape, info = it
    if kind == "concat":
        return np.concatenate([src.read(n) for n in info["src"]]).astype(np.uint16)
    a = src.read(info["src"][0])
    if dtype == "F32":
        return as_f32(a, info["from"]).astype(F32)
    return np.ascontiguousarray(a)


def quantize_expert(w1, w1s, w2, w2s, bits):
    """One expert from MXFP4 -> (codes uint32 [up words + down words],
    BF16 bits [up scales, up biases, down scales, down biases])."""
    mode = RUNGS[bits][1]
    up = quantize(mxfp4_dequant(w1, w1s), bits, EXPERT_GROUP, mode)
    down = quantize(mxfp4_dequant(w2, w2s), bits, EXPERT_GROUP, mode)
    codes = np.concatenate([up.codes.ravel(), down.codes.ravel()])
    sb = np.concatenate([up.scales.ravel(), up.biases.ravel(), down.scales.ravel(), down.biases.ravel()])
    return codes, sb


_WORKER_SRC = None


def _expert_job(args):
    """Worker: quantise experts (prefix, [(e, bits)]) read by this process."""
    global _WORKER_SRC
    root, prefix, jobs = args
    if _WORKER_SRC is None or str(_WORKER_SRC.root) != root:
        _WORKER_SRC = Source(root)
    names = [f"{prefix}experts.{e}.{m}.{s}" for e, _ in jobs for m in ("w1", "w2")
             for s in ("weight", "weight_scale")]
    raw = _WORKER_SRC.read_many(names)
    out = []
    for e, b in jobs:
        p = f"{prefix}experts.{e}."
        c, sb = quantize_expert(raw[p + "w1.weight"], raw[p + "w1.weight_scale"],
                                raw[p + "w2.weight"], raw[p + "w2.weight_scale"], b)
        out.append((e, c.tobytes(), sb.tobytes()))
    return out


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


SOURCE_FILES = ("params.json", "consolidated.safetensors.index.json", "tekken.json")


def source_identity(root, chunk=64 << 20):
    """SHA-256 over the source checkpoint's content: params.json, the index and
    tekken.json (when present), then every shard the index names, by name,
    size and every byte (read with F_NOCACHE; about 30 s for the 59 GB
    preview). A resumed or replaced conversion reuses shards only when this
    and everything else in the plan are unchanged."""
    root = Path(os.path.expanduser(root))
    h = hashlib.sha256()
    for f in SOURCE_FILES:
        p = root / f
        if p.exists():
            h.update(f"{f}\0{sha256_file(p)}\0".encode())
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    for f in sorted(set(index.values())):
        p = root / f
        size = p.stat().st_size
        h.update(f"{f}\0{size}\0".encode())
        fd = os.open(p, os.O_RDONLY)
        try:
            if fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            off = 0
            while off < size:
                buf = os.pread(fd, min(chunk, size - off), off)
                if not buf:
                    raise OSError(f"{p}: short read at {off}")
                h.update(buf)
                off += len(buf)
        finally:
            os.close(fd)
    return h.hexdigest()


def plan_digest(plan: Plan, source_sha):
    rows = []
    for fname, items in plan.shards():
        for it in items:
            rows.append([fname, it[1], plan.outputs(it)])
    blob = json.dumps({"alloc": plan.alloc_sha, "mtp": plan.mtp_expert_bits, "rows": rows,
                       "format": FORMAT, "layout": "u8-pad-tensors", "source": source_sha},
                      sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def shard_metadata(plan: Plan, digest, source_sha=""):
    return {"format": FORMAT, "expert_layout": EXPERT_LAYOUT, "allocation_sha256": plan.alloc_sha,
            "source_sha256": source_sha, "plan_sha256": digest, "config": "quench_nemochonk.json"}


def write_shard(plan: Plan, path, items, meta, pool, chunk):
    tensors = [o for it in items for o in plan.outputs(it)]
    w = ShardWriter(path, tensors, meta)
    src = plan.src
    try:
        for it in items:
            shard, kind, out, dtype, shape, info = it
            if kind == "matrix":
                produce_matrix(src, info, lambda c, s, b: (w.write(out + ".weight", c),
                                                           w.write(out + ".scales", s),
                                                           w.write(out + ".biases", b)))
            elif kind in ("copy", "concat"):
                w.write(out, produce_copy(src, it))
            elif kind == "table":
                w.write(out, info["table"])
            elif kind == "expert_codes":
                prefix = out[:-len("experts.codes")]
                widths = info["widths"]
                sb = bytearray()
                jobs = [(str(src.root), prefix, [(e, widths[e]) for e in range(e0, min(len(widths), e0 + chunk))])
                        for e0 in range(0, len(widths), chunk)]
                t0 = time.time()
                results = pool.imap(_expert_job, jobs) if pool else map(_expert_job, jobs)
                done = 0
                for res in results:
                    for e, c, s in res:
                        w.write(out, c)
                        sb += s
                        done += 1
                    if done % 128 == 0 or done == len(widths):
                        _log(f"  {prefix}experts {done}/{len(widths)} ({time.time() - t0:.0f} s)")
                if len(sb) != info["values"] * 2:
                    raise RuntimeError("expert scale size mismatch")
                it_sc = next(x for x in items if x[1] == "expert_scales" and x[2] == prefix + "experts.scales")
                it_sc[5]["_data"] = sb
            elif kind == "expert_scales":
                w.write(out, info.pop("_data"))
            else:
                raise ValueError(kind)
        return w.close()
    except BaseException:
        w.abort()
        raise


COPY_FILES = ("params.json", "tekken.json")


def cmd_convert(args):
    src = Source(args.model)
    plan = Plan(src, args.alloc, args.mtp_expert_bits)
    plan.check_coverage()
    if args.expect_alloc_sha and plan.alloc_sha != args.expect_alloc_sha:
        raise SystemExit(f"allocation SHA-256 {plan.alloc_sha} is not {args.expect_alloc_sha}")
    out = Path(os.path.expanduser(args.out))
    if out.resolve() == src.root.resolve() or src.root.resolve() in out.resolve().parents:
        raise SystemExit("refusing to write inside the source checkpoint")
    t_id = time.time()
    source_sha = source_identity(src.root)
    _log(f"source content SHA-256 {source_sha} ({time.time() - t_id:.0f} s)")
    digest = plan_digest(plan, source_sha)
    out.mkdir(parents=True, exist_ok=True)
    lock = os.open(out / ".convert-lock", os.O_RDWR | os.O_CREAT, 0o644)
    if fcntl is not None:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another conversion is writing {out}")
    stamp = out / ".convert-plan"
    if (out / "model.safetensors.index.json").exists():
        if not args.replace:
            raise SystemExit(f"{out} already holds a finished conversion (--replace rewrites it)")
        # Unfinished from here on; shards from another plan are rewritten below.
        (out / "model.safetensors.index.json").unlink()
        stamp.unlink(missing_ok=True)
    if stamp.exists() and stamp.read_text().strip() != digest:
        raise SystemExit(f"{out} holds a different plan; remove it or choose another --out")
    stamp.write_text(digest + "\n")
    shards = plan.shards()
    meta = shard_metadata(plan, digest, source_sha)
    pool = None
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs)
    t0 = time.time()
    try:
        for i, (fname, items) in enumerate(shards):
            final = out / fname
            tensors = [o for it in items for o in plan.outputs(it)]
            head, _, payload = _layout(tensors, meta)
            size = len(head) + payload
            if final.exists() and final.stat().st_size == size and \
                    read_header(final)[1].get("plan_sha256") == digest:
                _log(f"{fname}: done earlier, skipped")
                continue
            part = out / (fname + ".partial")
            _log(f"{fname} ({i + 1}/{len(shards)}): {len(tensors)} tensors, {size / 2**30:.2f} GiB")
            t1 = time.time()
            n = write_shard(plan, part, items, meta, pool, args.chunk)
            if n != size:
                raise RuntimeError(f"{fname}: wrote {n} bytes, planned {size}")
            os.replace(part, final)
            _log(f"{fname}: {time.time() - t1:.0f} s, read {src.bytes_read / 2**30:.1f} GiB so far")
    finally:
        if pool:
            pool.close()
            pool.join()
    # Index, config and tokenizer last: a folder without the index is unfinished.
    weight_map, total = {}, 0
    for fname, items in shards:
        for name, _, _ in (o for it in items for o in plan.outputs(it)):
            weight_map[name] = fname
        total += (out / fname).stat().st_size
    cfg = plan.config()
    cfg["shards"] = [f for f, _ in shards]
    cfg["plan_sha256"] = digest
    cfg["source"]["content_sha256"] = source_sha
    cfg["total_bytes"] = total
    for f in COPY_FILES:
        shutil.copyfile(src.root / f, out / (f + ".tmp"))
        os.replace(out / (f + ".tmp"), out / f)
    _atomic_json(out / "quench_nemochonk.json", cfg)
    _atomic_json(out / "model.safetensors.index.json",
                 {"metadata": {"format": FORMAT, "total_size": total, "allocation_sha256": plan.alloc_sha,
                               "config": "quench_nemochonk.json"}, "weight_map": weight_map})
    stamp.unlink()
    (out / ".convert-lock").unlink()
    os.close(lock)
    _log(f"finished in {time.time() - t0:.0f} s: {total} bytes ({total / 2**30:.3f} GiB) in {out}")


def _atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def cmd_plan(args):
    src = Source(args.model)
    plan = Plan(src, args.alloc, args.mtp_expert_bits)
    plan.check_coverage()
    by = {}
    total = 0
    for fname, items in plan.shards():
        tensors = [o for it in items for o in plan.outputs(it)]
        head, _, payload = _layout(tensors, shard_metadata(plan, "0" * 64, "0" * 64))
        total += len(head) + payload
        for it in items:
            pre, stem, _ = _split(it[2])
            cat = ("mtp " if it[2].startswith("mtp") else "") + (
                "experts" if it[1].startswith(("expert", "table")) else
                "head" if it[2] == "output" else "embedding" if it[2] == "tok_embeddings" else
                f"q{it[5]['bits']}g{it[5]['group']} matrices" if it[1] == "matrix" else "small")
            by[cat] = by.get(cat, 0) + plan.item_bytes(it)
    print(json.dumps({"alloc_sha256": plan.alloc_sha, "counts": plan.counts,
                      "mtp_expert_format": RUNGS[plan.mtp_expert_bits][0],
                      "shards": len(plan.shards()), "total_bytes": total, "total_gib": total / 2**30,
                      "by_category_gib": {k: round(v / 2**30, 4) for k, v in sorted(by.items())},
                      "dropped": {"vision": len(plan.dropped["vision"]), "qscale": len(plan.dropped["qscale"])}},
                     indent=1))


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


class Output:
    def __init__(self, root):
        self.root = Path(os.path.expanduser(root))
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.cfg = json.loads((self.root / "quench_nemochonk.json").read_text())
        self.headers = {}
        for f in sorted(set(self.index["weight_map"].values())):
            self.headers[f] = read_header(self.root / f)

    def info(self, name):
        f = self.index["weight_map"][name]
        h, _, base = self.headers[f]
        a, b = h[name]["data_offsets"]
        return f, base + a, b - a, h[name]["dtype"], h[name]["shape"]

    def read(self, name, start=0, count=None):
        f, off, n, dt, shape = self.info(name)
        isz = DTYPE_SIZE[dt]
        count = n // isz - start if count is None else count
        with open(self.root / f, "rb") as fh:
            if fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fh.fileno(), fcntl.F_NOCACHE, 1)
            buf = _pread(fh.fileno(), count * isz, off + start * isz)
        a = np.frombuffer(buf, NP_DTYPE[dt])
        return a.reshape(shape) if start == 0 and count * isz == n else a

    def matrix(self, out):
        q = self.cfg["quant"][out]
        return Quant(self.read(out + ".weight"), self.read(out + ".scales"), self.read(out + ".biases")), q


def check_structure(out: Output):
    """Every tensor 16-byte aligned, contiguous ranges inside the file, sizes,
    and the index agreeing with the headers."""
    problems, n = [], 0
    for f, (h, meta, base) in out.headers.items():
        if meta.get("format") != FORMAT:
            problems.append(f"{f}: format {meta.get('format')}")
        size = (out.root / f).stat().st_size
        if base % ALIGN:
            problems.append(f"{f}: payload at {base}")
        end_max = 0
        pos = 0  # the ranges, padding included, must tile the buffer
        for name, t in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"]):
            a, b = t["data_offsets"]
            if a != pos:
                problems.append(f"{f}: hole or overlap before {name} ({pos} to {a})")
            pos = b
        for name, t in h.items():
            a, b = t["data_offsets"]
            if name.startswith(PAD_PREFIX):
                if t["dtype"] != "U8" or not 0 < b - a < ALIGN:
                    problems.append(f"{f}: bad padding {name}")
                end_max = max(end_max, b)
                continue
            n += 1
            if (base + a) % ALIGN:
                problems.append(f"{name}: offset {base + a}")
            if b - a != tensor_bytes(t["dtype"], t["shape"]):
                problems.append(f"{name}: size")
            if out.index["weight_map"].get(name) != f:
                problems.append(f"{name}: index says {out.index['weight_map'].get(name)}")
            end_max = max(end_max, b)
        if base + end_max != size:
            problems.append(f"{f}: payload ends at {base + end_max}, file is {size}")
    if n != len(out.index["weight_map"]):
        problems.append(f"index lists {len(out.index['weight_map'])} tensors, headers {n}")
    return n, problems


def cmd_verify(args):
    out = Output(args.out)
    src = Source(args.model)
    cfg = out.cfg
    n, problems = check_structure(out)
    total = sum((out.root / f).stat().st_size for f in out.headers)
    report = {"tensors": n, "structure_problems": problems[:20], "total_bytes": total,
              "total_gib": total / 2**30, "alloc_sha256": cfg["allocation"]["sha256"]}
    if args.alloc:
        report["alloc_sha_matches_file"] = cfg["allocation"]["sha256"] == sha256_file(args.alloc)
    rng = np.random.default_rng(args.seed)
    study = None
    if args.study:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch  # noqa: F401
        import nemochonk_quant_study as study  # noqa: E402
    results = []

    def compare(label, got, want_np, want_study=None, group=None, mode=""):
        r = {"what": label, "values": int(got.size),
             "numpy_rule_equal": bool(np.array_equal(got, want_np))}
        if want_study is not None:
            eq = got == want_study
            r["study_equal"] = bool(eq.all())
            if not eq.all() and group:
                gx = eq.reshape(-1, group).all(-1)
                r["study_groups_differing"] = int((~gx).sum())
                r["study_groups"] = int(gx.size)
        results.append(r)

    def study_fake(fmt, w):
        import torch
        return study.fake(fmt, torch.from_numpy(np.ascontiguousarray(w))).numpy()

    # Matrices: the head, the embedding, router gates and a spread of others.
    names = sorted(cfg["quant"])
    pick = [n for n in names if n in ("output", "tok_embeddings", "mtp_linear")]
    pick += [n for n in names if n.endswith(".gate")][:2] + [n for n in names if n.endswith(".gate")][-1:]
    others = [n for n in names if n not in pick]
    pick += [others[i] for i in rng.choice(len(others), size=min(args.matrices, len(others)), replace=False)]
    for name in pick:
        q, meta = out.matrix(name)
        rows, cols = meta["shape"]
        sname = "tok_embeddings.weight" if name == "tok_embeddings" else name + ".weight"
        r = np.sort(rng.choice(rows, size=min(rows, args.rows), replace=False))
        w = bf16_value(np.stack([src.read_rows(sname, int(i), int(i) + 1)[0] for i in r]))
        qs = Quant(q.codes[r], q.scales[r], q.biases[r])
        got = dequantize(qs, meta["bits"], meta["group"])
        want = dequantize(quantize(w, meta["bits"], meta["group"], meta["mode"]), meta["bits"], meta["group"])
        ws = study_fake(f"q{meta['bits']}g{meta['group']}{meta['mode']}", w) if study else None
        compare(f"{name} q{meta['bits']}g{meta['group']} ({len(r)} rows)", got, want, ws)
    # Experts: through the stored table, several layers, every width.
    E = cfg["dims"]["moe"]["experts"]
    H, L = cfg["dims"]["moe"]["hidden"], cfg["dims"]["moe"]["latent"]
    half = H * L // EXPERT_GROUP
    layers = [b["ffn_layer"] for b in cfg["blocks"] if b["ffn"] == "moe"]
    want_layers = [layers[0], layers[len(layers) // 2], layers[-1]]
    prefixes = [f"layers.{x}." for x in want_layers] + (["mtp_layers.0."] if cfg["mtp"]["included"] else [])
    widths_seen = {}
    for prefix in prefixes:
        table = out.read(prefix + "experts.table")
        chosen = []
        for b in (2, 3, 4):
            ids = np.nonzero(table[:, 0] == b)[0]
            if len(ids):
                chosen += [int(i) for i in rng.choice(ids, size=min(args.experts, len(ids)), replace=False)]
        for e in chosen:
            b, up, usb, dn, dsb = (int(v) for v in table[e])
            widths_seen[b] = widths_seen.get(b, 0) + 1
            m = H * L * b // 32
            codes = out.read(prefix + "experts.codes", up, 2 * m)
            sb = out.read(prefix + "experts.scales", usb, 4 * half)
            if dn != up + m or dsb != usb + 2 * half:
                problems.append(f"{prefix}{e}: table record")
            got_up = dequantize(Quant(codes[:m].reshape(H, L * b // 32), sb[:half].reshape(H, -1),
                                      sb[half:2 * half].reshape(H, -1)), b, EXPERT_GROUP)
            got_dn = dequantize(Quant(codes[m:].reshape(L, H * b // 32), sb[2 * half:3 * half].reshape(L, -1),
                                      sb[3 * half:].reshape(L, -1)), b, EXPERT_GROUP)
            p = f"{prefix}experts.{e}."
            raw = src.read_many([p + "w1.weight", p + "w1.weight_scale", p + "w2.weight", p + "w2.weight_scale"])
            fmt, mode = RUNGS[b]
            for tag, got, wkey in (("up", got_up, "w1"), ("down", got_dn, "w2")):
                w = mxfp4_dequant(raw[p + wkey + ".weight"], raw[p + wkey + ".weight_scale"])
                want = dequantize(quantize(w, b, EXPERT_GROUP, mode), b, EXPERT_GROUP)
                ws = study_fake(fmt, w) if study else None
                compare(f"{prefix}expert {e} {tag} {fmt}", got, want, ws, EXPERT_GROUP, mode)
    # Copied tensors: a sample, exactly.
    for name in [n for n in out.index["weight_map"] if n.endswith(("read_logit", "A_log", "conv_w", "o_norm.weight"))][:8]:
        got = out.read(name)
        if name.endswith("conv_w"):
            pre = name[:-len("attention.conv_w")]
            want = np.concatenate([src.read(f"{pre}attention.{k}_conv1d.weight") for k in "qkv"])
        else:
            want = src.read(name)
            if got.dtype == np.float32:
                want = as_f32(want, src.dtype(name))
        results.append({"what": name, "values": int(got.size), "exact": bool(np.array_equal(got, want))})
    report["structure_problems"] = problems[:20]
    report["expert_widths_checked"] = widths_seen
    report["checks"] = results
    bad = [r for r in results if not r.get("numpy_rule_equal", r.get("exact", True))]
    report["numpy_rule_mismatches"] = len(bad)
    if study:
        sb = [r for r in results if "study_equal" in r and not r["study_equal"]]
        report["study_mismatches"] = [{k: r[k] for k in r if k != "numpy_rule_equal"} for r in sb]
    report["failures"] = verify_failures(report)
    print(json.dumps(report, indent=1))
    return 1 if report["failures"] else 0


def verify_failures(report):
    """Every requested check that failed: structure, the NumPy round trip,
    the study's torch rules (--study) and the allocation file (--alloc)."""
    out = []
    if report.get("structure_problems"):
        out.append(f"{len(report['structure_problems'])} structure problems")
    if report.get("numpy_rule_mismatches"):
        out.append(f"{report['numpy_rule_mismatches']} NumPy round-trip mismatches")
    if report.get("study_mismatches"):
        out.append(f"{len(report['study_mismatches'])} mismatches with the study's torch rules")
    if report.get("alloc_sha_matches_file") is False:
        out.append("the recorded allocation SHA-256 is not --alloc's")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "convert", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="source consolidated checkpoint")
        p.add_argument("--alloc", required=name != "verify", help="allocation JSON")
        p.add_argument("--mtp-expert-bits", type=int, default=2, help="MTP routed experts (2, 3 or 4)")
        if name == "convert":
            p.add_argument("--out", required=True)
            p.add_argument("--jobs", type=int, default=2, help="expert worker processes")
            p.add_argument("--chunk", type=int, default=4, help="experts per worker job")
            p.add_argument("--expect-alloc-sha", default=None)
            p.add_argument("--replace", action="store_true",
                           help="rewrite a finished conversion in place (shards of the same plan are kept)")
        if name == "verify":
            p.add_argument("--out", required=True)
            p.add_argument("--study", action="store_true", help="also compare with the study's torch rules")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--matrices", type=int, default=12)
            p.add_argument("--rows", type=int, default=256)
            p.add_argument("--experts", type=int, default=3, help="experts per width per layer")
    args = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    return {"plan": cmd_plan, "convert": cmd_convert, "verify": cmd_verify}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
