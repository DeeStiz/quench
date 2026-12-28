"""Build the batch-one oQ4 stage graphs from checkpoint tensors and incoming state."""

import ctypes as ct
import math
import os
import re
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))  # shared tools
from checkpoint_weights import Weights


SOURCES = Path(__file__).resolve().parents[2] / "src"
GGML_FORMATS = tuple(re.findall(r"X\(\d+,\s*(\w+)\)", (SOURCES / "ggml_types.h").read_text()))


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
        # These have their own libraries. In particular, fish.metal's
        # route writes logits and sorts before the text model's route.
        if path.name in ("fish.metal", "qwen3_tts.metal", "router.metal"):
            continue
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
        # Template instances that a macro's first argument names.
        instance = (r"#define\s+(\w+)\((\w+)[^)]*\)\s*template\s*\[\[host_name\(\2\)\]\]"
                    r"\s*kernel\s+void\s+(\w+)<")
        for name, _, base in re.findall(instance, text.replace("\\\n", " ")):
            for call in re.finditer(rf'^{name}\(\s*"(\w+)"', text, re.M):
                found[call.group(1)] = found[base]
        # QD_GGML_TYPES pastes or stringifies the format name. Resolve these
        # before prefix lookup mistakes e.g. a packed dual GLU for a plain Q4.
        if path.name == "staged.metal":
            for fmt in GGML_FORMATS:
                found[f"affine_staged_{fmt}"] = macros["STAGED_KERNEL"]
                found[f"affine_staged_{fmt}_glu_dual32"] = found["affine_staged_glu_dual32"]
        if path.name == "ggml_experts.metal":
            for fmt in GGML_FORMATS:
                for op in ("glu", "down_combine", "down_parallel"):
                    found[f"moe_routed_{op}_{fmt}"] = found[f"ggml_routed_{op}"]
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


# The most rows one batched verification takes (QD_VERIFY_ROWS).
VERIFY_ROWS = 8


def three_rows_kernel(rows, n, bits):
    """decode_build.c's three_rows_kernel: the 2- to 8-row kernels' arithmetic, two output rows a simdgroup."""
    if not 2 <= rows <= VERIFY_ROWS or n % 4 or bits not in (4, 8):
        return None
    base = {3: "affine_vector_three", 4: "affine_vector_four"}.get(rows, f"affine_vector_n_{rows}")
    return f"{base}_q{bits}_r2"


def multi_row_kernel(rows):
    """The batched verifier's projection of 3 to 8 rows, each row with the same arithmetic."""
    return {3: "affine_vector_three", 4: "affine_vector_four"}.get(rows, f"affine_vector_n_{rows}")


def masked_attention_partitions(rows, total, verify=False):
    # Short masked vector attention on Max-class Apple GPUs rounds each
    # partial value to BF16. Match its partition count at each context length.
    # One row takes the same plan: 128 or more partitions per head keep the GPU
    # busier than eight splits over the 2,048 selected keys.
    # Prefill takes it for up to four rows, batched verification for all.
    if total // 4 <= 512 or not 1 <= rows <= (VERIFY_ROWS if verify else 4):
        return 0
    if not mx.device_info()["architecture"].endswith("s"):
        return 0
    for limit, partitions in ((8192, 128), (32768, 256), (65536, 512)):
        if total <= limit:
            return partitions
    return 1024


class Device:
    def __init__(self, host, lib, barriers="hazards"):
        """barriers: "hazards" keeps a dispatch barrier only before an op that
        depends on an earlier one; "all" keeps one before every op."""
        if barriers not in ("hazards", "all"):
            raise ValueError(barriers)
        self.barriers = barriers
        self.fuse_decode_experts = False
        self.decode_expert_handles = {}
        self.graph = []
        self.signatures = kernel_signatures()
        self.api = a = ct.CDLL(str(Path(host).resolve()), use_errno=True)
        u = ct.c_uint32
        a.stage_open.argtypes = [ct.c_char_p]
        a.stage_buffer.argtypes = [ct.c_size_t]
        a.stage_read_file.argtypes = [u, ct.c_int, ct.c_uint64, ct.c_size_t]
        a.stage_data.argtypes = [u]
        a.stage_data.restype = ct.c_void_p
        a.stage_op.argtypes = [ct.c_char_p, ct.POINTER(u), u, ct.POINTER(u), u, u, u, u]
        a.stage_run.restype = a.stage_gpu_seconds.restype = ct.c_double
        a.stage_run_mask.argtypes = [u, u, ct.POINTER(ct.c_uint8)]
        a.stage_run_mask.restype = ct.c_double
        a.stage_op_count.restype = u
        a.stage_truncate_ops.argtypes = [u]
        a.stage_truncate_ops.restype = None
        a.stage_bytes.restype = ct.c_uint64
        a.stage_footprint.restype = ct.c_uint64
        a.stage_close.restype = None
        if a.stage_open(str(Path(lib).resolve()).encode()) != 0:
            raise RuntimeError("could not open the Metal 4 stage library")
        self.sizes = {}
        self.mapped = set()
        self.dummy = self.alloc(4)

    def alloc(self, n):
        if n <= 0:
            raise ValueError("empty Metal buffer")
        handle = self.api.stage_buffer(n)
        if handle < 0:
            raise MemoryError(f"Metal buffer of {n} bytes")
        self.sizes[handle] = n
        return handle

    def load_file(self, fd, offset, size):
        handle = self.alloc(size)
        if self.api.stage_read_file(handle, fd, offset, size):
            code = ct.get_errno()
            raise OSError(code, os.strerror(code))
        return handle

    def map_file(self, fd, offset, size):
        if not (0 <= offset < 2**63 and 0 < size <= 2**63 - 1 - offset):
            raise ValueError("invalid mapped file range")
        api = self.api
        self._mapping_api()
        handle = api.stage_map_file(fd, offset, size)
        if handle < 0:
            error = ct.get_errno()
            raise OSError(error, os.strerror(error))
        self.mapped.add(handle)
        self.sizes[handle] = size
        return handle

    def _mapping_api(self):
        if not self.mapped:
            api = self.api
            api.stage_map_file.argtypes = [ct.c_int, ct.c_uint64, ct.c_size_t]
            api.stage_mapped_slice.argtypes = [ct.c_uint32, ct.c_size_t, ct.c_size_t]
            api.stage_mapped_data.argtypes = [ct.c_uint32]
            api.stage_mapped_data.restype = ct.c_void_p
            api.stage_op_with_read_mask.argtypes = [*api.stage_op.argtypes, ct.c_uint32]
    def seal(self, handle):
        self._mapping_api()
        self.api.stage_seal_buffer.argtypes = [ct.c_uint32]
        if self.api.stage_seal_buffer(handle) != 0:
            raise ValueError("cannot seal Metal buffer")
        self.mapped.add(handle)

    def mapped_slice(self, source, skip, size):
        if source not in self.mapped or skip < 0 or size <= 0 or skip + size > self.sizes[source]:
            raise ValueError("invalid mapped tensor range")
        if skip == 0 and size == self.sizes[source]:
            return source
        handle = self.api.stage_mapped_slice(source, skip, size)
        if handle < 0:
            raise ValueError("invalid mapped tensor range")
        self.mapped.add(handle)
        self.sizes[handle] = size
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
        encode = self.api.stage_op
        extra = ()
        if self.mapped and not self.mapped.isdisjoint(buffers):
            signature = lookup(self.signatures, kernel)
            if signature is None or signature[0] != len(buffers):
                raise ValueError("unknown access to read-only mapping in " + kernel)
            if any(buffers[i] in self.mapped for i in signature[1]):
                raise ValueError("write to read-only mapping in " + kernel)
            encode = self.api.stage_op_with_read_mask
            extra = (sum(1 << i for i in range(len(buffers)) if i not in signature[1]),)
        if encode(
            kernel.encode(),
            (ct.c_uint32 * len(buffers))(*buffers),
            len(buffers),
            (ct.c_uint32 * 8)(*params),
            *groups,
            width,
            *extra,
        ):
            raise RuntimeError(f"failed to encode {kernel}")
        self.graph.append((kernel, tuple(buffers)))

    def flat(self, kernel, buffers, count, *params):
        self.op(kernel, buffers, params, ((count + 127) // 128, 1, 1), 128)

    def initialize(self, ops):
        """Build imported cache state once, before timing the replay graph."""
        begin = len(self.graph)
        try:
            for op in ops:
                Device.op(self, *op)
            end = len(self.graph)
            if end > begin:
                self.run_range(begin, end, self.plan(begin, end))
        finally:
            self.api.stage_truncate_ops(begin)
            del self.graph[begin:]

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

        Return wall seconds from the start of encoding through the completion
        notification. Read self.api.stage_gpu_seconds() after this call for the
        Metal command buffer's GPU interval.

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
        if handle in self.mapped:
            address = self.api.stage_mapped_data(handle)
            data = memoryview((ct.c_ubyte * size).from_address(address)).toreadonly()
        else:
            data = (ct.c_ubyte * size).from_address(self.api.stage_data(handle))
        return np.frombuffer(data, dtype=dtype).reshape(shape)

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


class AttentionCache:
    """Fixed-stride BF16 KV and a bank of normalized, completed index blocks.

    The caller records appends in order and carries the logical length. Rewinding
    means appending again at the shorter length, overwriting the exposed tail.
    """

    def __init__(self, device, capacity, index_norm=None):
        if not 1 <= capacity <= 65536:
            raise ValueError("invalid attention cache capacity")
        sparse = capacity // 4 > 512
        if sparse and index_norm is None:
            raise ValueError("sparse attention requires an index normalization weight")
        self.device = device
        self.capacity = capacity
        self.k, self.v = (device.alloc(2 * capacity * 256 * 2) for _ in range(2))
        self.index = device.alloc(capacity * 128 * 2)
        self.positions = device.alloc(capacity * 4)
        self.bank = None
        if sparse:
            width = tiles(capacity // 4) * 32
            self.bank = device.alloc(width * 128 * 2)
            self.pooled = device.alloc(width * 128 * 2)
            self.block_positions = device.alloc(width * 4)
            self.index_norm = index_norm

    def state(self, total):
        if not 1 <= total <= self.capacity:
            raise ValueError("invalid visible attention history")
        d = self.device
        dims = (1, 2, self.capacity, 256)
        return (
            d.view(self.k, dims, "uint16")[:, :, :total, :],
            d.view(self.v, dims, "uint16")[:, :, :total, :],
            d.view(self.index, (1, total, 128), "uint16"),
            d.view(self.positions, (1, total), "int32"),
        )

    def seed(self, fields, past):
        if past:
            for j, destination in enumerate(self.state(past)):
                value = fields[f"cache_state.{j}"]
                destination[...] = np.asarray(value.view(mx.uint16) if j < 3 else value)
            self.device.initialize(self.index_ops(0, past // 4))

    def index_ops(self, first, end):
        if self.bank is None or end <= first:
            return []
        count = end - first
        return [
            (
                "pool_index",
                [self.index, self.positions, self.pooled, self.block_positions],
                [end, first], (count, 1, 1), 128,
            ),
            (
                "normalize_rope",
                [self.pooled, self.index_norm, self.block_positions, self.bank],
                [128, 1, 128, 128, first], (1, count, 1), 32,
            ),
        ]

    def append(self, start, rows, key, value, index, positions, index_width):
        if not 0 <= start < start + rows <= self.capacity or index_width not in (128, 640):
            raise ValueError("invalid attention append")
        inputs = (key, value, index, positions)
        widths = (512 * 2, 512 * 2, index_width * 2, 4)
        if any(self.device.sizes.get(handle, 0) < rows * width
               for handle, width in zip(inputs, widths)):
            raise ValueError("attention append input is too small")
        self.device.flat(
            "attention_append",
            [*inputs, self.k, self.v, self.index, self.positions],
            rows * 512, start, rows, self.capacity, index_width,
        )
        # A resumed chunk or rewind can change its first, previously partial block.
        for op in self.index_ops(start // 4, (start + rows) // 4):
            self.device.op(*op)


class Stage:
    def __init__(
        self, device, weights, layer, name, fields, start, *, input_handle=None,
        incoming_write=None, attention_cache=None, tune=None, wide_delta=False,
        expert_tile=None, pair_qkv_z=None, compact_expert_grid=False, live_rows=None,
        prefix=None, recurrent_state=None, position_handle=None, destinations=None,
        cache_only=False,
    ):
        self.d, self.weights, self.fields = device, weights, fields
        self.name = name
        self.prefix = (prefix or f"language_model.model.layers.{layer}.{name}") + "."
        self.recurrent_state = recurrent_state
        self.position_handle = position_handle
        self.cache_only = cache_only
        self.destinations = destinations or {}
        self.rows = fields["input"].shape[1] if live_rows is None else live_rows
        self.padded = tiles(self.rows) * 32
        max_rows = 4096 if name == "mlp" else 2048
        if not 1 <= self.rows <= max_rows or (live_rows is None and fields["input"].shape[0] != 1):
            raise ValueError("unsupported batch or prefill length for " + name)
        self.tune = self.rows >= 64 if tune is None else tune
        if (name == "mlp" and tune is None and expert_tile is None
                and 8 < self.rows < 64 and self.short_q4_experts()):
            self.tune, expert_tile = True, 16
        if expert_tile is None:
            expert_tile = 32
            if name == "mlp" and self.tune and self.rows >= 64:
                # The fused gate/up path validates its Q4 layout. The down
                # projection can also be BF16 and needs the older 32-row layout.
                down = self.weight_tensor("switch_mlp.down_proj.weight")
                if down.dtype == np.uint32 and down.shape in ((256, 2048, 64), (256, 2048, 128)):
                    expert_tile = 16
        if expert_tile not in (16, 32):
            raise ValueError("expert_tile must be 16 or 32")
        self.expert_tile = expert_tile if self.rows > 8 else 32
        self.compact_expert_grid = compact_expert_grid or self.expert_tile == 16
        if live_rows is None:
            validate_boundary(name, fields, start, self.rows)
        else:
            width = 8192 if "hyper_connection" in name else 2048
            if start < 0 or device.sizes.get(input_handle, 0) < self.padded * width * 2:
                raise ValueError("invalid native stage input for " + name)
        self.x = input_handle
        if self.x is None:
            self.x = self.d.upload(
                fields["input"], self.padded * fields["input"].shape[2] * 2
            )
        self.incoming_write = incoming_write
        self.attention_cache = attention_cache
        self.wide_delta = wide_delta
        self.pair_qkv_z = self.rows in (2043, 2048) if pair_qkv_z is None else pair_qkv_z
        self.outputs = {}
        self.scalars = {}
        if name == "mlp":
            self.moe()
        elif name == "linear_attn":
            self.delta()
        elif name == "self_attn":
            self.attention(start)
        elif name in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):
            self.hyper()
        else:
            raise ValueError(name)

    def weight_tensor(self, name):
        return self.weights.tensor(self.prefix + name)

    def weight(self, name):
        return self.d.upload(self.weight_tensor(name))

    def linear(self, x, name, k, *, grouped=None, columns=None, paired=None):
        """Decode the checkpoint's actual affine group layout inside the graph."""
        def parameter(suffix):
            value = self.weight_tensor(name + suffix)
            if paired is not None:
                other = self.weight_tensor(paired + suffix)
                if value.shape != other.shape or value.dtype != other.dtype:
                    raise ValueError("paired projections must have the same layout")
                return np.concatenate((value, other), axis=-2)
            return value if columns is None else value[..., columns, :]

        raw = parameter(".weight")
        n = raw.shape[-2]
        if grouped and self.expert_tile == 16 and (raw.dtype != np.uint32 or n % 64 or k % 64):
            raise ValueError("16-row expert tiles need staged packed affine projections")
        d = self.d
        w = d.upload(raw)
        m, owner, total = grouped or (self.padded, d.dummy, d.dummy)
        window = self.rows <= 8 and "hyper_connection" in self.name
        y = d.alloc(m * n * (4 if window else 2))
        if raw.dtype.itemsize == 4:
            bits = raw.shape[-1] * 32 // k
            scales = parameter(".scales")
            biases = parameter(".biases")
            group_size = k // scales.shape[-1]
            if (
                bits not in (4, 8)
                or raw.shape[-1] * 32 != k * bits
                or group_size not in (32, 64, 128)
                or scales.shape != biases.shape
            ):
                raise ValueError("unexpected affine layout " + name)
            scale, bias = d.upload(scales), d.upload(biases)
            if (self.name == "linear_attn" and name in ("in_proj_a", "in_proj_b")
                    and self.rows >= 64 and bits == 8):
                # Match MLX's split for the original 32-column projection even
                # when A and B share a single dispatch.
                parts = min(k // max(32, group_size), max(1, 512 // tiles(self.rows)))
                while k % (parts * max(32, group_size)):
                    parts -= 1
                partial = d.alloc(parts * m * n * 4)
                d.op("delta_gate_partials", [x, w, scale, bias, partial],
                     [k, n, m, group_size, parts], (n // 16, m // 16, parts))
                d.flat("sum_partitions", [partial, y], m * n, m * n, parts)
                return y
            if window:
                if bits == 8:
                    if k == 8192 and n == 256:
                        d.op("hc_window_down8_grouped", [x, w, scale, bias, y],
                             [k, n, group_size], (n // 4, self.rows, 1), 512)
                        return y
                    if k == 256 and n != 4:
                        d.op("hc_window_up8", [x, w, scale, bias, y],
                             [k, n, group_size], ((n + 3) // 4, self.rows, 1), 128)
                        return y
                    if k == 8192 and n == 4:
                        d.op("hc_window_inject8_wide", [x, w, scale, bias, y],
                             [k, n, group_size], (n, self.rows, 1), 1024)
                        return y
                    d.op("hc_window_linear8", [x, w, scale, bias, y],
                         [k, n, group_size], (n, self.rows, 1), 32 if k == 256 else 128)
                    return y
                d.op(
                    "hc_window_linear",
                    [x, w, scale, bias, y],
                    [k, n, bits, group_size],
                    (n, self.rows, 1),
                )
                return y
            if (self.name == "mlp" and name == "shared_expert.down_proj"
                    and self.rows == 8 and k == 512 and n == 2048 and bits == 8
                    and group_size == 128 and not getattr(d, "verify_rows", False)):
                if hasattr(d, "aligned_weight"):
                    w, scale, bias = (d.aligned_weight(handle) for handle in (w, scale, bias))
                parts = 2
                partials = d.alloc(parts * m * n * 4)
                d.op("affine_staged_q8", [x, w, scale, bias, partials, owner, owner],
                     [k, n, m, group_size, 0, parts], (n // 64, (m + 63) // 64, parts), 128)
                d.flat("sum_partitions", [partials, y], m * n, m * n, parts)
                return y
            if (6 <= self.rows <= 8 and n % 32 == 0 and k >= 1024 and k % 128 == 0
                    and not getattr(d, "verify_rows", False)
                    and ((self.name == "linear_attn" and name in ("in_proj_qkv", "in_proj_z", "out_proj"))
                         or (self.name == "mlp" and name.startswith("shared_expert."))
                         or self.name == "self_attn")):
                d.op("affine_short_nax", [x, w, scale, bias, y],
                     [k, n, bits, group_size, self.rows], (n // 32, 1, 1), 256)
                return y
            if (
                2 <= self.rows <= 8 and grouped is None and n >= 4
                and not getattr(d, "verify_rows", False)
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
                if (self.rows >= 2 and bits in (4, 8) and getattr(d, "verify_rows", False) and grouped is None
                        and k % 512 == 0 and n % 8 == 0):
                    three = three_rows_kernel(self.rows, n, bits)
                    if three:
                        d.op(three, [x, w, scale, bias, y], [k, n, bits, group_size], (n // 4, 1, 1), 64)
                    else:
                        d.op(multi_row_kernel(self.rows), [x, w, scale, bias, y],
                             [k, n, bits, group_size], (n, 1, 1))
                    return y
                if self.rows == 1 and grouped is None and k % 512 == 0 and bits in (4, 8):
                    if bits == 8 and k in (2048, 4096) and n >= 2048:
                        d.op("affine_split_q8", [x, w, scale, bias, y],
                             [k, n, bits, group_size], (n, 1, 1), 128)
                        return y
                    # Same per-row arithmetic as affine_vector, two simdgroups
                    # per threadgroup and several output rows per simdgroup.
                    per = 4 if k >= 4096 else 2
                    if n % (2 * per) == 0:
                        d.op(f"affine_vector_rows_q{bits}_r{per}", [x, w, scale, bias, y],
                             [k, n, bits, group_size], (n // (2 * per), 1, 1), 64)
                        return y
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
                # Whole 64-channel tiles take the staged kernel. A grouped
                # projection passes the per-expert runs of at most 64 rows.
                if n % 64 == 0 and k % (64 * parts) == 0:
                    wide = (
                        self.wide_delta and self.name == "linear_attn" and self.rows >= 256
                        and name in ("in_proj_qkv", "in_proj_z", "out_proj")
                    )
                    tile_rows = 128 if wide else 64
                    kernel = f"affine_staged_q{bits}" + ("_rows128" if wide else "")
                    partials = d.alloc(parts * m * n * 4) if parts > 1 else y
                    d.op(
                        kernel,
                        [x, w, scale, bias, partials, owner]
                        + [self.runs if grouped else owner],
                        [k, n, m, group_size, 32 // self.expert_tile if grouped else 0, parts],
                        (n // 64, self.expert_run_bound if grouped else (m + tile_rows - 1) // tile_rows, parts),
                        256 if wide else 128,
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
        if self.name == "mlp" and name == "gate" and self.rows <= 8 and k == 2048 and n == 256:
            d.op("moe_router_vector", [x, w, y], [k, n], (n, self.rows, 1))
        elif self.name == "self_attn" and self.rows >= 32 and n % 64 == 0 and m % 64 == 0:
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

    def output_buffer(self, key, size, existing=None):
        target = self.destinations.get(key)
        if target is None:
            return self.d.alloc(size) if existing is None else existing
        if target in self.d.mapped or self.d.sizes.get(target, 0) < size:
            raise ValueError(f"invalid destination for {self.prefix}{key}")
        return target

    def output(self, key, handle, dims, dtype="uint16"):
        self.outputs[key] = (handle, tuple(dims), dtype)

    def view_output(self, key):
        handle, shape, dtype = self.outputs[key]
        if self.name == "self_attn" and key in ("cache_state.0", "cache_state.1"):
            storage = self.d.view(handle, (1, 2, self.attention_cache.capacity, 256), dtype)
            return storage[:, :, :shape[2], :]
        return self.d.view(handle, shape, dtype)

    def window_affine(self, name, k, n):
        """An 8-bit [n, k] hyper-connection projection's buffers and group size, or None."""
        raw = self.weight_tensor(name + ".weight")
        if raw.dtype.itemsize != 4 or raw.shape[-2] != n or raw.shape[-1] * 32 != k * 8:
            return None
        scales, biases = self.weight_tensor(name + ".scales"), self.weight_tensor(name + ".biases")
        d = self.d
        return (d.upload(raw), d.upload(scales), d.upload(biases)), k // scales.shape[-1]

    def hyper(self):
        r, d, x = self.rows, self.d, self.x
        window = r <= 8
        write = self.incoming_write
        if write is None and "write.0" in self.fields:
            write = tuple(d.upload(self.fields[f"write.{j}"]) for j in range(2))
        if write is not None:
            x = self.output_buffer("output.1", self.padded * 8192 * 2)
        norm = d.alloc(self.padded * 8192 * 2)
        if write is not None:
            # residual_write and the norm in one dispatch (src/stages.metal).
            d.op("hc_window_merge_norm" if window else "hc_merge_norm",
                 [self.x, *write, self.weight("hc_norm.weight"), x, norm], [], (r * 4, 1, 1), 256)
        else:
            d.op(
                "hc_window_norm" if window else "hc_norm", [x, self.weight("hc_norm.weight"), norm],
                [], (r * 4, 1, 1), 256
            )
        down = self.window_affine("input_mix_weight_down", 8192, 256) if window else None
        if down:
            # The down projection and hc_window_low in one dispatch.
            active = d.alloc(self.padded * 256 * 2)
            if 2 <= r <= 8:  # one threadgroup reads each code byte once for every row
                d.op(f"hc_window_down8_low_r{r}", [norm, *down[0], active], [8192, 256, down[1]],
                     (256 // 4, 1, 1), 512)
            else:
                d.op("hc_window_down8_low", [norm, *down[0], active], [8192, 256, down[1]],
                     (256 // 4, r, 1), 512)
        else:
            low = self.linear(norm, "input_mix_weight_down", 8192)
            active = d.alloc(self.padded * 256 * 2) if window else low
            d.flat("hc_window_low" if window else "hc_low", [low, active], r * 256, r * 256)
        mixed = self.output_buffer("output.0", self.padded * 2048 * 2)
        up = self.window_affine("input_mix_weight_up", 256, 8192)
        if up and window:
            # The up projection and hc_window_mix in one dispatch.
            if 2 <= r <= 8:
                d.op(f"hc_window_up8_mix_r{r}", [active, *up[0], norm, mixed], [256, 8192, up[1]],
                     (2048, 1, 1), 128)
            else:
                d.op("hc_window_up8_mix", [active, *up[0], norm, mixed], [256, 8192, up[1]],
                     (2048, r, 1), 128)
        elif up:
            # The up projection and hc_combine in one dispatch (src/staged.metal).
            d.op("hc_up_combine", [active, *up[0], norm, mixed], [256, self.padded, up[1], r],
                 (2048 // 16, (self.padded + 63) // 64, 1), 128)
        else:
            mix = self.linear(active, "input_mix_weight_up", 256)
            if window:
                d.op("hc_window_mix", [mix, norm, mixed], [], (r * 8192 // 128, 1, 1), 128)
            else:
                d.flat("hc_combine", [mix, norm, mixed], r * 2048, r)
        self.output("output.0", mixed, (1, r, 2048))
        self.output("output.1", x, (1, r, 8192))
        if self.name == "hyper_connection_mixer":
            return
        packed = self.weight_tensor("block_inject_weight.weight")
        q8 = not window and packed.shape == (4, 2048) and packed.dtype.itemsize == 4
        if q8:
            scales = self.weight_tensor("block_inject_weight.scales")
            biases = self.weight_tensor("block_inject_weight.biases")
        if q8 and scales.shape == biases.shape == (4, 128):
            injection = self.output_buffer("output.2", r * 4 * 2)
            d.op("hc_prefill_inject_q8", [norm, d.upload(packed), d.upload(scales),
                 d.upload(biases), injection], [], (4, r, 1), 256)
        else:
            inject = self.linear(norm, "block_inject_weight", 8192)
            injection = self.output_buffer("output.2", r * 4 * 2, None if window else inject)
            d.flat("hc_window_inject" if window else "hc_injection",
                   [inject, injection], r * 4, r * 4)
        self.output("output.2", injection, (1, r, 4))

    def glu(self, x, name, k, hidden, m, grouped=None):
        if self.tune and grouped is not None and self.rows > 8:
            gate = self.routed_glu(x, name, k, hidden, grouped)
        else:
            gate = self.linear(x, name + ".gate_proj", k, grouped=grouped)
            up = self.linear(x, name + ".up_proj", k, grouped=grouped)
            self.d.flat("swiglu", [gate, up, gate], m * hidden, m * hidden)
        return self.linear(gate, name + ".down_proj", hidden, grouped=grouped)

    def routed_glu(self, x, name, k, hidden, grouped):
        capacity, owner, _ = grouped
        projections = [
            tuple(
                self.weight_tensor(f"{name}.{kind}_proj.{suffix}")
                for suffix in ("weight", "scales", "biases")
            )
            for kind in ("gate", "up")
        ]
        group = k // projections[0][1].shape[-1]
        if group not in (32, 64, 128):
            raise ValueError("unexpected routed Q4 group size")
        for code, scale, bias in projections:
            if (
                code.shape != (256, hidden, k // 8) or code.dtype != np.uint32
                or scale.shape != (256, hidden, k // group) or bias.shape != scale.shape
                or scale.dtype != np.uint16 or bias.dtype != np.uint16
            ):
                raise ValueError("unexpected routed Q4 gate/up layout")
        d = self.d
        gate, up = [[d.upload(v) for v in p] for p in projections]
        out = d.alloc(capacity * hidden * 2)
        d.op(
            "affine_staged_q4_glu",
            [x, *gate, out, owner, self.runs, *up],
            [k, hidden, capacity, group, 32 // self.expert_tile, 1],
            (hidden // 64, self.expert_run_bound, 1), 128,
        )
        return out

    def short_q4_experts(self):
        """Match the native Q4 g64 binding before fusing a short prompt."""
        for proj, k, n in (("down", 512, 2048), ("gate", 2048, 512), ("up", 2048, 512)):
            name = f"switch_mlp.{proj}_proj."
            weight = self.weight_tensor(name + "weight")
            if weight.dtype != np.uint32 or weight.shape != (256, n, k // 8):
                return False
            for suffix in ("scales", "biases"):
                field = self.weight_tensor(name + suffix)
                if field.dtype != np.uint16 or field.shape != (256, n, k // 64):
                    return False
        return True

    def decode_expert_weights(self):
        """Bind the exact layouts consumed by the one-token expert kernels."""
        tensors = {}
        for family, leading, bits, group in (
            ("switch_mlp", (256,), 4, 64), ("shared_expert", (), 8, 128),
        ):
            for projection, k, n in (("gate_proj", 2048, 512), ("up_proj", 2048, 512),
                                     ("down_proj", 512, 2048)):
                name = f"{family}.{projection}"
                code = self.weight_tensor(name + ".weight")
                if code.dtype != np.uint32 or code.shape != (*leading, n, k * bits // 32):
                    return None
                scale = self.weight_tensor(name + ".scales")
                bias = self.weight_tensor(name + ".biases")
                if (scale.dtype != np.uint16 or scale.shape != (*leading, n, k // group)
                    or bias.shape != scale.shape or bias.dtype != scale.dtype):
                    return None
                tensors[family, projection] = code, scale, bias
        return {name: tuple(self.d.upload(a) for a in triplet) for name, triplet in tensors.items()}

    def moe_one(self, weights):
        d = self.d
        rows = self.rows
        logits = self.linear(self.x, "gate", 2048)
        ids, probs = d.alloc(rows * 8 * 4), d.alloc(rows * 8 * 2)
        # Each verification row must use the single-token softmax order.
        d.op("route_rows", [logits, ids, probs], [1], (rows, 1, 1))
        self.routing = ids, probs
        # Group rows 0–7 select routed experts; row 8 is the shared expert.
        hidden, projected = d.alloc(rows * 9 * 512 * 2), d.alloc(rows * 9 * 2048 * 2)
        d.op("moe_one_glu",
             [self.x, *weights["switch_mlp", "gate_proj"], *weights["switch_mlp", "up_proj"],
              *weights["shared_expert", "gate_proj"], *weights["shared_expert", "up_proj"],
              ids, hidden], [], (512 // 4, 9, rows), 128)
        d.op("moe_one_down",
             [hidden, *weights["switch_mlp", "down_proj"], *weights["shared_expert", "down_proj"],
              ids, projected], [], (2048 // 4, 9, rows), 128)
        gate = self.linear(self.x, "shared_expert_gate", 2048)
        out = self.output_buffer("output", rows * 2048 * 2)
        d.flat("moe_one_combine", [projected, probs, gate, out], rows * 2048, rows)
        self.output("output", out, (1, rows, 2048))

    def moe(self):
        r, d = self.rows, self.d
        if (r == 1 or (r <= VERIFY_ROWS and getattr(d, "verify_rows", False))) and d.fuse_decode_experts:
            key = self.weights, self.prefix
            if key not in d.decode_expert_handles:
                d.decode_expert_handles[key] = self.decode_expert_weights()
            weights = d.decode_expert_handles[key]
            if weights is not None:
                self.moe_one(weights)
                return
        logits = self.linear(self.x, "gate", 2048)
        ids, ordinal, inverse = [d.alloc(r * 8 * 4) for _ in range(3)]
        self.route_map = (ids, inverse)
        probs = d.alloc(r * 8 * 2)
        self.routing = (ids, probs)
        counts, base = d.alloc(256 * 4), d.alloc(256 * 4)
        self.expert_counts = counts
        tile = self.expert_tile
        active_bound = min(256, r * 8)
        capacity = tiles(r * 8 + active_bound * (tile - 1)) * 32
        # At most one partial 64-row run per active expert.
        self.expert_run_bound = capacity // tile
        if self.compact_expert_grid:
            self.expert_run_bound = min(self.expert_run_bound, active_bound + (r * 8 - 1) // 64)
        owner, total = d.alloc(capacity // tile * 4), d.alloc(4)
        d.flat("clear_counts", [counts], 256)
        d.op("route", [logits, ids, probs, ordinal, counts], [r], (r, 1, 1))
        self.runs = d.alloc((self.expert_run_bound + 1) * 4)
        d.op("expert_offsets16_parallel" if tile == 16 else "expert_offsets32_parallel",
             [counts, base, owner, total, self.runs], [], (1, 1, 1), 256)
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
        out = self.output_buffer("output", r * 2048 * 2)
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

    def delta_inputs(self):
        k, nq, nz = 2048, 8192, 4096
        if self.pair_qkv_z and self.rows >= 64:
            projections, group_size = [], None
            for name, channels in (("in_proj_qkv", nq), ("in_proj_z", nz)):
                raw = self.weight_tensor(name + ".weight")
                if raw.dtype != np.uint32 or raw.shape != (channels, k // 4):
                    break
                scales = self.weight_tensor(name + ".scales")
                biases = self.weight_tensor(name + ".biases")
                group = k // scales.shape[-1]
                if (group not in (32, 64, 128) or group_size not in (None, group)
                        or scales.shape != (channels, k // group) or biases.shape != scales.shape):
                    break
                group_size = group
                projections.extend((raw, scales, biases))
            else:
                buffers = [self.d.upload(tensor) for tensor in projections]
                qkv, z = (self.d.alloc(self.padded * channels * 2) for channels in (nq, nz))
                self.d.op("delta_qkv_z", [self.x, *buffers, qkv, z],
                          [k, nq, nz, self.padded, group_size],
                          ((nq + nz) // 64, (self.padded + 63) // 64, 1), 128)
                return qkv, z
        return self.linear(self.x, "in_proj_qkv", k), self.linear(self.x, "in_proj_z", k)

    def delta(self):
        r, d = self.rows, self.d
        qkv, z = self.delta_inputs()
        # Separate a and b projections: delta_gate_partials computes each
        # column alone, so pairing them in one dispatch gave the same values
        # but needed a concatenated copy of the weights.
        a = self.linear(self.x, "in_proj_a", 2048)
        b = self.linear(self.x, "in_proj_b", 2048)
        conv = d.alloc(r * 8192 * 2)
        if self.recurrent_state is None:
            prior = self.prior("cache_state.0", 3 * 8192 * 2)
            prev = self.prior("cache_state.1", 32 * 128 * 128 * 4)
            recent = d.alloc(3 * 8192 * 2)
            state = d.alloc(32 * 128 * 128 * 4)
        else:
            prior, prev, recent, state = self.recurrent_state
        capture = getattr(d, "capture_verify_states", False) and 1 < r <= VERIFY_ROWS
        if capture:
            layer_prefix = self.prefix.removesuffix(".linear_attn.")
            if layer_prefix not in d.verify_state_buffers:
                d.verify_state_buffers[layer_prefix] = (
                    d.persistent_alloc(VERIFY_ROWS * 3 * 8192 * 2),
                    d.persistent_alloc(VERIFY_ROWS * 32 * 128 * 128 * 4),
                )
            conv_snapshots, state_snapshots = d.verify_state_buffers[layer_prefix]
        d.flat(
            "causal_conv_checkpoints" if capture else "causal_conv",
            [qkv, prior, self.weight("conv1d.weight"), conv, recent] +
            ([conv_snapshots] if capture else []),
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
            0,
        )
        recur = d.alloc(self.padded * 4096 * 2)
        prefill = r >= 64
        d.op(
            "delta_scan_checkpoints" if capture else ("delta_scan_prefill" if prefill else "delta_scan"),
            [conv, gb, prev, state, recur] + ([state_snapshots] if capture else []),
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

    def attention(self, past):
        r, d = self.rows, self.d
        total = past + r
        blocks = total // 4
        sparse = blocks > 512
        cache = self.attention_cache
        if cache is None:
            norm = self.weight("indexer.k_layernorm.weight") if sparse else None
            cache = self.attention_cache = AttentionCache(d, total, norm)
            cache.seed(self.fields, past)
        elif cache.device is not d or cache.capacity < total:
            raise ValueError("attention cache belongs to another device or is too small")

        pos = self.position_handle if self.position_handle is not None else d.upload(self.fields["position_ids"])
        query = None if self.cache_only else self.linear(self.x, "q_proj", 2048)
        key = self.linear(self.x, "k_proj", 2048)
        value = self.linear(self.x, "v_proj", 2048)
        # Index keys alone are sufficient when the head only folds confirmed history.
        use_index_queries = sparse and not self.cache_only
        raw = self.linear(
            self.x, "indexer.index_qk_proj", 2048,
            columns=None if use_index_queries else slice(512, 640),
        )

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

        if query is not None:
            q = normalized(query, "q_norm", 256, 16, 8192, 512, r, pos, r)
        k = normalized(key, "k_norm", 256, 2, 512, 256, r, pos, r)
        cache.append(past, r, k, value, raw, pos, 640 if use_index_queries else 128)
        self.output("cache_state.0", cache.k, (1, 2, total, 256))
        self.output("cache_state.1", cache.v, (1, 2, total, 256))
        self.output("cache_state.2", cache.index, (1, total, 128))
        self.output("cache_state.3", cache.positions, (1, total), "int32")
        self.scalars["cache_meta"] = self.fields["cache_meta"]
        if self.cache_only:
            return
        picks = d.alloc(r * 512 * 4) if sparse else d.dummy
        if sparse:
            width = tiles(blocks) * 32
            count = tiles(r * 4) * 32
            iq = normalized(
                raw, "indexer.q_layernorm", 128, 4, 640, 128, r, pos, (count + 3) // 4
            )
            # Scores for the four heads are summed in the scoring tile, so
            # the per-head FP32 matrix never reaches device memory.
            combined = d.alloc(r * width * 4)
            d.op(
                "index_scores_reduced_32x128",
                [iq, cache.bank, combined],
                [count, width, r],
                ((width + 127) // 128, count // 32, 1),
                128,
            )
            d.op("select_blocks", [combined, picks], [past, width], (r, 1, 1), 256)
        if r <= 8 and not sparse:
            gated = self.short_dense_attention(q, query, cache, past)
            self.output("output", self.linear(gated, "o_proj", 4096), (1, r, 2048))
            return
        # QUENCH_REFERENCE_PICKED=PARTS: the engine's partitions over the
        # selected keys (qd_model_long_attention) for sparse rows, for accuracy
        # checks.
        picked = int(os.environ.get("QUENCH_REFERENCE_PICKED", "0")) if sparse and r <= 8 else 0
        masked = picked or masked_attention_partitions(r, total, getattr(d, "verify_rows", False))
        splits = masked or (1 if r >= 32 else 8)
        partial = d.alloc(r * 16 * splits * 258 * 4)
        gated = d.alloc(self.padded * 4096 * 2)
        if blocks > 512 and r >= 32:
            d.op(
                "attention_selected",
                [q, cache.k, cache.v, picks, partial],
                [past, r, cache.capacity],
                (2, r, 1),
                64,
            )
        elif picked:
            d.op("attention_picked_partition", [q, cache.k, cache.v, picks, partial],
                 [past, r, cache.capacity, splits], (16, r, splits))
        elif masked:
            width = (total + 3) // 4
            padded_width = tiles(width) * 32
            mask = d.alloc(r * padded_width)
            d.op("attention_mask_blocks", [picks, mask], [width, r, past],
                 ((r * padded_width + 127) // 128, 1, 1), 128)
            d.op("attention_masked_partition", [q, cache.k, cache.v, mask, partial],
                 [past, r, cache.capacity, splits], (16, r, splits))
        elif r >= 32:
            d.op(
                "attention_dense_staged",
                [q, cache.k, cache.v, partial],
                [past, r, cache.capacity],
                (16, (r + 63) // 64, 1),
                256,
            )
        else:
            d.op(
                "attention_partial", [q, cache.k, cache.v, picks, partial], [past, r, cache.capacity], (16, r, 8)
            )
        if masked:
            d.op("attention_masked_gate", [partial, query, gated], [splits], (256, r * 16, 1))
        else:
            d.flat("attention_gate", [partial, query, gated], r * 4096, r, splits)
        out = self.linear(gated, "o_proj", 4096)
        self.output("output", out, (1, r, 2048))

    def short_dense_attention(self, q, query, cache, past):
        """Match the three MLX plans used before the block index becomes sparse."""
        d, rows = self.d, self.rows
        total = past + rows
        gated = d.alloc(self.padded * 4096 * 2)
        if 5 <= rows <= 8 and total < 128 and not getattr(d, "verify_rows", False):
            probs = d.alloc(rows * 16 * 128 * 2)
            d.op("attention_bf16_probs", [q, cache.k, probs],
                 [past, cache.capacity], (16, rows, 1), 32)
            d.op("attention_bf16_value", [probs, cache.v, query, gated],
                 [rows, total, cache.capacity], (8, 16, 1), 32)
        elif rows > 4 and total >= 128 and not getattr(d, "verify_rows", False):
            # Sixteen packed rows per matrix tile across the eight query heads
            # sharing each KV head. Distribute 32-key tiles over 320 groups.
            key_tiles = (total + 31) // 32
            row_groups = (8 * rows + 15) // 16
            target_parts = 320 // (2 * row_groups)
            tiles_per_part = (key_tiles + target_parts - 1) // target_parts
            parts = (key_tiles + tiles_per_part - 1) // tiles_per_part
            partial = d.alloc(rows * 16 * parts * 258 * 4)
            d.op("attention_short_split", [q, cache.k, cache.v, partial],
                 [past, rows, cache.capacity, tiles_per_part, parts], (16, 1, parts), 256)
            d.op("attention_short_split_gate", [partial, query, gated], [parts], (16, rows, 1))
        elif total >= 1024:
            parts = 64 if total == 1024 else 128
            partial = d.alloc(rows * 16 * parts * 258 * 4)
            d.op("attention_masked_partition", [q, cache.k, cache.v, d.dummy, partial],
                 [past, rows, cache.capacity, parts, 1], (16, rows, parts))
            d.op("attention_masked_gate", [partial, query, gated], [parts], (256, rows * 16, 1))
        else:
            d.op("attention_dense_vector", [q, cache.k, cache.v, query, gated],
                 [past, cache.capacity], (16, rows, 1), 1024)
        return gated
