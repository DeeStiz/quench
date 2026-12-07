"""Build the batch-one oQ4 stage graphs from checkpoint tensors and incoming state."""

import ctypes as ct
import json
import math
import re
from pathlib import Path

import mlx.core as mx
import numpy as np


SOURCES = Path(__file__).resolve().parents[1] / "src"


def _closing(text, start):
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i
    raise ValueError("unbalanced kernel signature")


def _buffers(params):
    """Buffer slots and the slots a kernel may write, from its parameter list.

    A device pointer without const may be written; atomics count as writes.
    Slots follow parameter order unless a [[buffer(n)]] attribute names one.
    """
    slots, writes, depth, part = [], set(), 0, ""
    parts = []
    for ch in params:
        depth += {"(": 1, ")": -1, "[": 1, "]": -1, "<": 1, ">": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            parts.append(part)
            part = ""
        else:
            part += ch
    parts.append(part)
    for raw in parts:
        text = " ".join(raw.replace("\\", " ").split())
        if not text.startswith("device "):
            continue
        explicit = re.search(r"\[\[\s*buffer\((\d+)\)", text)
        slot = int(explicit.group(1)) if explicit else len(slots)
        slots.append(slot)
        if not text.startswith("device const "):
            writes.add(slot)
    return len(slots), frozenset(writes)


def kernel_signatures(sources=SOURCES):
    """Map kernel names to (buffer slot count, writable slots) from MSL sources."""
    found, macros = {}, {}
    for path in sorted(Path(sources).glob("*.metal")):
        text = path.read_text()
        for m in re.finditer(r"\bkernel\s+void\s+(\w+)\s*(?:<[^>]*>)?\s*\(", text):
            sig = _buffers(text[m.end() : _closing(text, m.end() - 1)])
            define = text.rfind("#define", 0, m.start())
            head = re.match(r"#define\s+(\w+)\(\s*(\w+)", text[define:]) if define >= 0 else None
            if head and head.group(2) == m.group(1):
                macros[head.group(1)] = sig
            else:
                found.setdefault(m.group(1), sig)
        for name, sig in macros.items():
            for call in re.finditer(rf"^{name}\(\s*(\w+)", text, re.M):
                found[call.group(1)] = sig
    return found


def lookup(signatures, kernel):
    """Exact name, else the longest template base name the kernel extends."""
    if kernel in signatures:
        return signatures[kernel]
    bases = [k for k in signatures if kernel.startswith(k + "_")]
    return signatures[max(bases, key=len)] if bases else None


def barrier_plan(ops, signatures):
    """One flag per op: keep the dispatch barrier before it.

    A barrier is kept before an op that touches a buffer written since the
    last barrier, or writes a buffer read since then. Kernels whose signature
    is unknown keep a barrier on both sides.
    """
    plan, written, read = [], set(), set()
    for i, (kernel, buffers) in enumerate(ops):
        sig = lookup(signatures, kernel)
        if sig is None or sig[0] != len(buffers):
            touched, writes, unknown = set(buffers), set(buffers), True
        else:
            touched = set(buffers)
            writes = {b for slot, b in enumerate(buffers) if slot in sig[1]}
            unknown = False
        keep = i > 0 and (unknown or touched & written or writes & read)
        if keep:
            written, read = set(), set()
        plan.append(bool(keep))
        written |= writes
        read |= touched
        if unknown:
            written, read = set(touched), set(touched)
    return plan


def tiles(n):
    return (n + 31) // 32


class Weights:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_bytes()
        )["weight_map"]
        self.headers = {}

    def tensor(self, key):
        path = self.root / self.index[key]
        if path not in self.headers:
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                self.headers[path] = json.loads(f.read(n)), n + 8
        header, base = self.headers[path]
        field = header[key]
        dtype = {"U32": "<u4", "BF16": "<u2"}[field["dtype"]]
        begin, end = field["data_offsets"]
        if end - begin != math.prod(field["shape"]) * np.dtype(dtype).itemsize:
            raise ValueError(key)
        return np.memmap(
            path,
            dtype=dtype,
            mode="r",
            offset=base + begin,
            shape=tuple(field["shape"]),
        )


class Device:
    def __init__(self, host, lib, barriers="hazards"):
        """barriers: "hazards" keeps a dispatch barrier only before an op that
        depends on an earlier one; "all" keeps one before every op."""
        if barriers not in ("hazards", "all"):
            raise ValueError(barriers)
        self.barriers = barriers
        self.graph = []
        self.signatures = kernel_signatures()
        self.api = a = ct.CDLL(str(Path(host).resolve()))
        u = ct.c_uint32
        a.stage_open.argtypes = [ct.c_char_p]
        a.stage_buffer.argtypes = [ct.c_size_t]
        a.stage_data.argtypes = [u]
        a.stage_data.restype = ct.c_void_p
        a.stage_op.argtypes = [ct.c_char_p, ct.POINTER(u), u, ct.POINTER(u), u, u, u, u]
        a.stage_run.restype = a.stage_gpu_seconds.restype = ct.c_double
        a.stage_run_mask.argtypes = [u, u, ct.POINTER(ct.c_uint8)]
        a.stage_run_mask.restype = ct.c_double
        a.stage_op_count.restype = u
        a.stage_bytes.restype = ct.c_uint64
        a.stage_footprint.restype = ct.c_uint64
        a.stage_close.restype = None
        if a.stage_open(str(Path(lib).resolve()).encode()) != 0:
            raise RuntimeError("could not open the Metal 4 stage library")
        self.sizes = {}
        self.dummy = self.alloc(4)

    def alloc(self, n):
        if n <= 0:
            raise ValueError("empty Metal buffer")
        handle = self.api.stage_buffer(n)
        if handle < 0:
            raise MemoryError(f"Metal buffer of {n} bytes")
        self.sizes[handle] = n
        return handle

    def upload(self, array, reserve=0):
        if isinstance(array, mx.array):
            if array.dtype == mx.bfloat16:
                array = array.view(mx.uint16)
            array = np.asarray(array)
        data = np.ascontiguousarray(array)
        handle = self.alloc(max(data.nbytes, reserve))
        ct.memmove(self.api.stage_data(handle), data.ctypes.data, data.nbytes)
        return handle

    def op(self, kernel, buffers, params, groups, width=32):
        if len(params) > 8 or min(groups) <= 0 or len(buffers) > 15:
            raise ValueError(kernel)
        if self.api.stage_op(
            kernel.encode(),
            (ct.c_uint32 * len(buffers))(*buffers),
            len(buffers),
            (ct.c_uint32 * 8)(*params),
            *groups,
            width,
        ):
            raise RuntimeError(f"failed to encode {kernel}")
        self.graph.append((kernel, tuple(buffers)))

    def flat(self, kernel, buffers, count, *params):
        self.op(kernel, buffers, params, ((count + 127) // 128, 1, 1), 128)

    def plan(self, begin=0, end=None):
        end = len(self.graph) if end is None else end
        return barrier_plan(self.graph[begin:end], self.signatures)

    def run(self):
        if self.barriers == "hazards":
            return self.run_range(0, len(self.graph), self.plan())
        seconds = self.api.stage_run()
        if not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Metal dispatch failed")
        return seconds

    def count(self):
        return self.api.stage_op_count()

    def run_range(self, begin, end, barriers=None):
        """Run ops [begin, end) as one submission.

        barriers[i] is truthy to keep the barrier before op begin + i. Dropping
        one between dependent ops races; only timing probes do that.
        """
        mask = None
        if barriers is not None:
            if len(barriers) != end - begin:
                raise ValueError("one barrier flag per op")
            mask = (ct.c_uint8 * len(barriers))(*(1 if b else 0 for b in barriers))
        seconds = self.api.stage_run_mask(begin, end, mask)
        if not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Metal dispatch failed")
        return seconds

    def read(self, handle, shape, dtype):
        return self.view(handle, shape, dtype).copy()

    def view(self, handle, shape, dtype):
        """Borrow shared Metal storage. Valid until close or the next dispatch."""

        size = math.prod(shape) * np.dtype(dtype).itemsize
        if size > self.sizes[handle]:
            raise ValueError("output exceeds buffer")
        return np.frombuffer(
            (ct.c_ubyte * size).from_address(self.api.stage_data(handle)), dtype=dtype
        ).reshape(shape)

    def close(self):
        self.api.stage_close()


def validate_boundary(name, fields, start, rows):
    """Validate each buffer extent before exposing it to an unchecked Metal pointer."""
    is_hyper = name in ("attn_hyper_connection", "mlp_hyper_connection")

    def tensor(key, shape, dtype=mx.bfloat16):
        value = fields.get(key)
        if (
            not isinstance(value, mx.array)
            or value.shape != shape
            or value.dtype != dtype
        ):
            raise ValueError(f"{name}: expected {key} {shape} {dtype}")

    tensor("input", (1, rows, 8192 if is_hyper else 2048))
    if fields.get("target_verify", False) or fields.get("cache_meta", "") != "":
        raise ValueError("only the captured text-prefill path is supported")
    if is_hyper and ("write.0" in fields or "write.1" in fields):
        tensor("write.0", (1, rows, 2048))
        tensor("write.1", (1, rows, 4))
    if name == "linear_attn":
        if fields.get("mask") is not None:
            raise ValueError("unexpected DeltaNet mask")
        if start:
            tensor("cache_state.0", (1, 3, 8192))
            tensor("cache_state.1", (1, 32, 128, 128), mx.float32)
        elif any(fields.get(f"cache_state.{j}") is not None for j in range(2)):
            raise ValueError("expected empty recurrent history")
    if name == "self_attn":
        if start + rows > 65536 or fields.get("mask") not in ("causal", None):
            raise ValueError("unexpected sparse-attention boundary")
        tensor("position_ids", (1, rows), mx.int32)
        if start:
            tensor("cache_state.0", (1, 2, start, 256))
            tensor("cache_state.1", (1, 2, start, 256))
            tensor("cache_state.2", (1, start, 128))
            tensor("cache_state.3", (1, start), mx.int32)
        elif any(fields.get(f"cache_state.{j}") is not None for j in range(4)):
            raise ValueError("expected empty attention history")


class Stage:
    def __init__(self, device, weights, layer, name, fields, start):
        self.d, self.weights, self.fields = device, weights, fields
        self.name = name
        self.prefix = f"language_model.model.layers.{layer}.{name}."
        self.rows = fields["input"].shape[1]
        self.padded = tiles(self.rows) * 32
        if not 1 <= self.rows <= 2048 or fields["input"].shape[0] != 1:
            raise ValueError("expected one observed oQ4 prefill chunk")
        validate_boundary(name, fields, start, self.rows)
        self.x = self.d.upload(
            fields["input"], self.padded * fields["input"].shape[2] * 2
        )
        self.outputs = {}
        self.scalars = {}
        if name == "mlp":
            self.moe()
        elif name == "linear_attn":
            self.delta()
        elif name == "self_attn":
            self.attention()
        elif name in ("attn_hyper_connection", "mlp_hyper_connection"):
            self.hyper()
        else:
            raise ValueError(name)

    def weight(self, name):
        return self.d.upload(self.weights.tensor(self.prefix + name))

    def linear(self, x, name, k, *, grouped=None):
        """Decode the checkpoint's actual affine group layout inside the graph."""
        raw = self.weights.tensor(self.prefix + name + ".weight")
        n = raw.shape[-2]
        d = self.d
        w = d.upload(raw)
        m, owner, total = grouped or (self.padded, d.dummy, d.dummy)
        window = self.rows <= 8 and self.name.endswith("hyper_connection")
        y = d.alloc(m * n * (4 if window else 2))
        if raw.dtype.itemsize == 4:
            bits = raw.shape[-1] * 32 // k
            scales = self.weights.tensor(self.prefix + name + ".scales")
            biases = self.weights.tensor(self.prefix + name + ".biases")
            group_size = k // scales.shape[-1]
            if (
                bits not in (4, 8)
                or raw.shape[-1] * 32 != k * bits
                or group_size not in (32, 64, 128)
                or scales.shape != biases.shape
            ):
                raise ValueError("unexpected affine layout " + name)
            scale, bias = d.upload(scales), d.upload(biases)
            if window:
                d.op(
                    "hc_window_linear",
                    [x, w, scale, bias, y],
                    [k, n, bits, group_size],
                    (n, self.rows, 1),
                )
                return y
            if (
                2 <= self.rows <= 8 and grouped is None and n >= 4
            ) or name == "block_inject_weight":
                d.op(
                    "affine_short_batch",
                    [x, w, scale, bias, y],
                    [k, n, bits, group_size, self.rows],
                    ((n + 3) // 4, (self.rows + 3) // 4, 1),
                )
                return y
            if self.rows <= 8:
                ids, inverse = self.route_map if grouped else (d.dummy, d.dummy)
                d.op(
                    "affine_vector",
                    [x, w, scale, bias, y, ids, inverse],
                    [k, n, bits, group_size, int(grouped is not None)],
                    (n, self.rows * (8 if grouped else 1), 1),
                )
                return y
            if n >= 32 and self.name != "self_attn":
                if n % 32 or k % 64:
                    raise ValueError(name)
                parts = 1
                if name == "input_mix_weight_down":
                    output_tiles = ((self.rows + 63) // 64) * (n // 64)
                    while parts < 4 and 2 * parts * output_tiles <= 256:
                        parts *= 2
                # Whole 64-channel tiles take the staged kernel. An expert
                # projection passes its runs of up to two 32-row tiles.
                if n % 64 == 0 and k % (64 * parts) == 0:
                    partials = d.alloc(parts * m * n * 4) if parts > 1 else y
                    d.op(
                        f"affine_staged_q{bits}",
                        [x, w, scale, bias, partials, owner]
                        + [self.runs if grouped else owner],
                        [k, n, m, group_size, int(grouped is not None), parts],
                        (n // 64, m // 32 if grouped else (m + 63) // 64, parts),
                        128,
                    )
                    if parts > 1:
                        d.flat("sum_partitions", [partials, y], m * n, m * n, parts)
                    return y
                partials = d.alloc(parts * m * n * 4) if parts > 1 else y
                d.op(
                    "affine_projection",
                    [x, w, scale, bias, partials, owner, total],
                    [k, n, m, int(grouped is not None), bits, group_size, parts],
                    (n // 32, m // 32, parts),
                    128,
                )
                if parts > 1:
                    d.flat("sum_partitions", [partials, y], m * n, m * n, parts)
                return y
            unpacked = d.alloc(raw.size * (32 // bits) * 2)
            d.flat(
                "affine",
                [w, scale, bias, unpacked],
                raw.size,
                raw.size,
                bits,
                group_size,
            )
            w = unpacked
        elif raw.shape[-1] != k:
            raise ValueError(name)
        if self.name == "self_attn" and self.rows >= 32 and n % 64 == 0 and m % 64 == 0:
            d.op("projection_wide", [x, w, y], [k, n, m], (n // 64, m // 64, 1), 128)
        elif n < 32:
            d.op("skinny", [x, w, y], [k, n], (n, self.rows, 1))
        else:
            if n % 32 or k % 32:
                raise ValueError(name)
            d.op(
                "projection",
                [x, w, y, owner, total],
                [k, n, m, int(grouped is not None)],
                (n // 32, m // 32, 1),
                128,
            )
        return y

    def output(self, key, handle, dims, dtype="uint16"):
        self.outputs[key] = (handle, tuple(dims), dtype)

    def hyper(self):
        r, d, x = self.rows, self.d, self.x
        if "write.0" in self.fields:
            x = d.alloc(self.padded * 8192 * 2)
            d.flat(
                "residual_write",
                [
                    self.x,
                    d.upload(self.fields["write.0"]),
                    d.upload(self.fields["write.1"]),
                    x,
                ],
                r * 8192,
                r,
            )
        norm = d.alloc(self.padded * 8192 * 2)
        d.op(
            "hc_norm", [x, self.weight("hc_norm.weight"), norm], [], (r * 4, 1, 1), 256
        )
        low = self.linear(norm, "input_mix_weight_down", 8192)
        window = r <= 8
        active = d.alloc(self.padded * 256 * 2) if window else low
        d.flat("hc_window_low" if window else "hc_low", [low, active], r * 256, r * 256)
        mix = self.linear(active, "input_mix_weight_up", 256)
        inject = self.linear(norm, "block_inject_weight", 8192)
        mixed = d.alloc(r * 2048 * 2)
        d.flat(
            "hc_window_mix" if window else "hc_combine", [mix, norm, mixed], r * 2048, r
        )
        injection = d.alloc(r * 4 * 2) if window else inject
        d.flat(
            "hc_window_inject" if window else "hc_injection",
            [inject, injection],
            r * 4,
            r * 4,
        )
        self.output("output.0", mixed, (1, r, 2048))
        self.output("output.1", x, (1, r, 8192))
        self.output("output.2", injection, (1, r, 4))

    def glu(self, x, name, k, hidden, m, grouped=None):
        gate = self.linear(x, name + ".gate_proj", k, grouped=grouped)
        up = self.linear(x, name + ".up_proj", k, grouped=grouped)
        self.d.flat("swiglu", [gate, up, gate], m * hidden, m * hidden)
        return self.linear(gate, name + ".down_proj", hidden, grouped=grouped)

    def moe(self):
        r, d = self.rows, self.d
        logits = self.linear(self.x, "gate", 2048)
        ids, ordinal, inverse = [d.alloc(r * 8 * 4) for _ in range(3)]
        self.route_map = (ids, inverse)
        probs = d.alloc(r * 8 * 2)
        self.routing = (ids, probs)
        counts, base = d.alloc(256 * 4), d.alloc(256 * 4)
        capacity = tiles(r * 8 + min(256, r * 8) * 31) * 32
        owner, total = d.alloc(capacity // 32 * 4), d.alloc(4)
        d.flat("clear_counts", [counts], 256)
        d.op("route", [logits, ids, probs, ordinal, counts], [r], (r, 1, 1))
        self.runs = d.alloc(capacity // 32 * 4 + 4)
        d.op("expert_offsets", [counts, base, owner, total, self.runs], [], (1, 1, 1), 1)
        packed = d.alloc(capacity * 2048 * 2)
        d.op(
            "pack_tokens",
            [self.x, ids, ordinal, base, packed, inverse],
            [],
            (r * 8, 1, 1),
        )
        experts = self.glu(
            packed, "switch_mlp", 2048, 512, capacity, (capacity, owner, total)
        )
        shared = self.glu(self.x, "shared_expert", 2048, 512, self.padded)
        shared_gate = self.linear(self.x, "shared_expert_gate", 2048)
        out = d.alloc(r * 2048 * 2)
        d.flat(
            "moe_scatter",
            [experts, inverse, probs, shared, shared_gate, out],
            r * 2048,
            r,
        )
        self.output("output", out, (1, r, 2048))

    def prior(self, key, n):
        field = self.fields.get(key)
        return (
            self.d.upload(field)
            if field is not None
            else self.d.upload(np.zeros(n, np.uint8))
        )

    def delta(self):
        r, d = self.rows, self.d
        qkv = self.linear(self.x, "in_proj_qkv", 2048)
        z = self.linear(self.x, "in_proj_z", 2048)
        a = self.linear(self.x, "in_proj_a", 2048)
        b = self.linear(self.x, "in_proj_b", 2048)
        conv = d.alloc(r * 8192 * 2)
        recent = d.alloc(3 * 8192 * 2)
        prior = self.prior("cache_state.0", 3 * 8192 * 2)
        d.flat(
            "causal_conv",
            [qkv, prior, self.weight("conv1d.weight"), conv, recent],
            r * 8192,
            r,
        )
        d.op("delta_qk", [conv], [], (32, r, 1))
        gb = d.alloc(r * 32 * 8)
        d.flat(
            "delta_gates",
            [a, b, self.weight("A_log"), self.weight("dt_bias"), gb],
            r * 32,
            r,
        )
        prev = self.prior("cache_state.1", 32 * 128 * 128 * 4)
        state = d.alloc(32 * 128 * 128 * 4)
        recur = d.alloc(self.padded * 4096 * 2)
        prefill = r >= 64
        d.op(
            "delta_scan_prefill" if prefill else "delta_scan",
            [conv, gb, prev, state, recur],
            [r],
            (32 if prefill else 128, 32, 1),
        )
        d.op(
            "delta_norm_gate",
            [recur, z, self.weight("norm.weight"), recur],
            [],
            (r * 32, 1, 1),
        )
        out = self.linear(recur, "out_proj", 4096)
        self.output("output", out, (1, r, 2048))
        self.output("cache_state.0", recent, (1, 3, 8192))
        self.output("cache_state.1", state, (1, 32, 128, 128), "float32")
        self.scalars["cache_meta"] = self.fields["cache_meta"]

    def attention(self):
        r, d = self.rows, self.d
        old = self.fields.get("cache_state.0")
        past = old.shape[2] if old is not None else 0
        total = past + r
        if total > 65536 or self.fields.get("mask") not in ("causal", None):
            raise ValueError("unsupported attention history or mask")
        pos = d.upload(self.fields["position_ids"])
        query = self.linear(self.x, "q_proj", 2048)
        key = self.linear(self.x, "k_proj", 2048)
        value = self.linear(self.x, "v_proj", 2048)
        raw = self.linear(self.x, "indexer.index_qk_proj", 2048)

        def normalized(x, weight, dim, heads, stride, step, rows, positions, capacity):
            out = d.alloc(capacity * heads * dim * 2)
            d.op(
                "normalize_rope",
                [x, self.weight(weight + ".weight"), positions, out],
                [dim, heads, stride, step],
                (heads, rows, 1),
                dim // 4,
            )
            return out

        q = normalized(query, "q_norm", 256, 16, 8192, 512, r, pos, r)
        k = normalized(key, "k_norm", 256, 2, 512, 256, r, pos, r)
        caches = []
        for j, src in enumerate((k, value)):
            dst = d.alloc(2 * total * 256 * 2)
            d.flat(
                "kv_append",
                [self.prior(f"cache_state.{j}", 2), src, dst],
                2 * total * 256,
                past,
                r,
            )
            self.output(f"cache_state.{j}", dst, (1, 2, total, 256))
            caches.append(dst)
        keys = d.alloc(total * 128 * 2)
        positions = d.alloc(total * 4)
        d.flat(
            "index_append",
            [
                self.prior("cache_state.2", 2),
                raw,
                self.prior("cache_state.3", 4),
                pos,
                keys,
                positions,
            ],
            total * 128,
            past,
            r,
        )
        self.output("cache_state.2", keys, (1, total, 128))
        self.output("cache_state.3", positions, (1, total), "int32")
        self.scalars["cache_meta"] = self.fields["cache_meta"]
        picks = d.alloc(r * 512 * 4)
        blocks = total // 4
        if blocks > 512:
            width = tiles(blocks) * 32
            pooled = d.alloc(width * 128 * 2)
            pp = d.alloc(width * 4)
            d.flat("pool_index", [keys, positions, pooled, pp], blocks * 128, blocks)
            bank = normalized(
                pooled, "indexer.k_layernorm", 128, 1, 128, 128, blocks, pp, width
            )
            count = tiles(r * 4) * 32
            iq = normalized(
                raw, "indexer.q_layernorm", 128, 4, 640, 128, r, pos, (count + 3) // 4
            )
            # Scores for the four heads are summed in the scoring tile, so
            # the per-head FP32 matrix never reaches device memory.
            combined = d.alloc(r * width * 4)
            d.op(
                "index_scores_reduced_32x128",
                [iq, bank, combined],
                [count, width, r],
                ((width + 127) // 128, count // 32, 1),
                128,
            )
            d.op("select_blocks", [combined, picks], [past, width], (r, 1, 1), 256)
        splits = 1 if r >= 32 else 8
        partial = d.alloc(r * 16 * splits * 258 * 4)
        gated = d.alloc(self.padded * 4096 * 2)
        if blocks > 512 and r >= 32:
            d.op(
                "attention_selected",
                [q, *caches, picks, partial],
                [past, r],
                (2, r, 1),
                64,
            )
        elif r >= 32:
            d.op(
                "attention_dense_staged",
                [q, *caches, partial],
                [past, r],
                (16, (r + 63) // 64, 1),
                256,
            )
        else:
            d.op(
                "attention_partial", [q, *caches, picks, partial], [past, r], (16, r, 8)
            )
        d.flat("attention_gate", [partial, query, gated], r * 4096, r, splits)
        out = self.linear(gated, "o_proj", 4096)
        self.output("output", out, (1, r, 2048))
