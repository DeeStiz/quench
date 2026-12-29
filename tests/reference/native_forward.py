"""Connected batch-one Qwen4 forward on Metal, with retained attention and DeltaNet state."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import stat
import subprocess
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))  # shared tools
from bench_loader import mapped_spans
from checkpoint_weights import file_extent
from native_stages import AttentionCache, Device, GGML_FORMATS, Stage, VERIFY_ROWS, masked_attention_partitions, tiles


STAGED_FORMATS = (*GGML_FORMATS, "q3", "q4", "q5", "q6", "q8")


class BoundTensor(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("shard", ct.c_char_p), ("offset", ct.c_uint64),
                ("bytes", ct.c_uint64), ("rows", ct.c_uint64), ("handle", ct.c_uint32),
                ("remainder", ct.c_uint32), ("source", ct.c_uint32), ("mapped", ct.c_uint8),
                ("quantized", ct.c_uint8), ("dtype", ct.c_uint8), ("rank", ct.c_uint32),
                ("columns", ct.c_uint64)]


class BoundSpan(ct.Structure):
    _fields_ = [("handle", ct.c_uint32), ("shard", ct.c_char_p), ("offset", ct.c_uint64),
                ("bytes", ct.c_uint64)]


class ForwardDevice(Device):
    """Read-only checkpoint mappings and writable layer-scoped temporary storage."""

    def __init__(self, host, lib, barriers="hazards"):
        self.gpu_seconds = 0.0
        self.saved_layers = {}
        self.saved_attention = {}
        self.saved_operations = {}
        self.verify_state_buffers = {}
        self.cache_operations = False
        self.barrier_plans = {}
        # Per-interval GPU time by kernel group while enabled; diagnostic only.
        self.profile = None
        self.reuse_decode_layers = True
        self.resident = {}
        self.extents = {}
        self.view_handles = {}
        self.byte_aligned = set()
        self.address_remainders = {}
        self.affine_handles = set()
        self.aligned_weights = {}
        self.direct_outputs = True
        self.copied_bytes = 0
        self.file_bytes = 0
        self.origins = {}
        # Checkpoint component -> (qd_weights pointer, directory).
        self.native_weights = {}
        self.arena = defaultdict(list)
        self.cursor = None
        self.cpu_arena = defaultdict(list)
        self.cpu_cursor = defaultdict(int)
        super().__init__(host, lib, barriers)
        self.api.stage_patch_saved_u32.argtypes = [ct.c_uint32] * 4
        self.api.stage_patch_saved_u32.restype = ct.c_int
        self.fuse_decode_experts = True

    def bind_backbone(self, checkpoint, inspector):
        if os.environ.get("QUENCH_PYTHON_BIND") == "1":
            manifest = subprocess.check_output([inspector, "backbone-manifest", checkpoint])
            return self.bind_extents(checkpoint, json.loads(manifest))
        return self._bind_native(checkpoint, 0)

    def bind_mtp(self, checkpoint):
        """Bind the checkpoint's MTP head; returns the resident bindings."""
        if os.environ.get("QUENCH_PYTHON_BIND") == "1":
            from native_mtp import mtp_extents
            return self.bind_extents(checkpoint, mtp_extents(checkpoint))
        return self._bind_native(checkpoint, 1)

    def _weights_api(self):
        api = self.api
        api.qd_weights_bind.argtypes = [ct.c_char_p, ct.c_uint32, ct.c_char_p, ct.c_size_t]
        api.qd_weights_bind.restype = ct.c_void_p
        api.qd_weights_align.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        api.qd_weights_free.argtypes = [ct.c_void_p]
        for name in ("count", "spans"):
            getattr(api, f"qd_weights_{name}").argtypes = [ct.c_void_p]
            getattr(api, f"qd_weights_{name}").restype = ct.c_uint32
        api.qd_weights_tensor.argtypes = api.qd_weights_span.argtypes = [ct.c_void_p, ct.c_uint32]
        api.qd_weights_tensor.restype = ct.POINTER(BoundTensor)
        api.qd_weights_span.restype = ct.POINTER(BoundSpan)
        self._mapping_api()

    def _bind_native(self, checkpoint, component):
        """Bind with src/checkpoint_bind.c and record its bindings."""
        if component in self.native_weights:
            raise ValueError("checkpoint component already bound")
        self._weights_api()
        root = Path(checkpoint).resolve()
        error = ct.create_string_buffer(512)
        bound = self.api.qd_weights_bind(os.fsencode(root), component, error, len(error))
        if not bound:
            raise ValueError(error.value.decode(errors="replace"))
        self.native_weights[component] = (bound, root)
        api = self.api
        for i in range(api.qd_weights_spans(bound)):
            span = api.qd_weights_span(bound, i).contents
            self.mapped.add(span.handle)
            self.sizes[span.handle] = span.bytes
            self._track_address(span.handle, span.offset)
        self._record_native(component, 0)
        return self.resident

    def native_align(self, pattern):
        """Aligned copies of the byte-aligned backbone tensors matching pattern."""
        if 0 not in self.native_weights:
            return
        bound, _ = self.native_weights[0]
        start = self.api.qd_weights_count(bound)
        error = ct.create_string_buffer(512)
        if self.api.qd_weights_align(bound, pattern.encode(), error, len(error)):
            raise ValueError(error.value.decode(errors="replace"))
        self._record_native(0, start)

    def _record_native(self, component, start):
        api = self.api
        bound, root = self.native_weights[component]
        for i in range(start, api.qd_weights_count(bound)):
            t = api.qd_weights_tensor(bound, i).contents
            name, path = t.name.decode(), str((root / t.shard.decode()).resolve())
            handle, size = t.handle, t.bytes
            self.mapped.add(handle)
            self.sizes[handle] = size
            if t.mapped:
                self._track_address(handle, t.offset)
                if t.quantized and not t.source:
                    self.affine_handles.add(handle)
            if t.source:
                source = api.qd_weights_tensor(bound, t.source - 1).contents.handle
                if name.endswith("@aligned"):
                    self.aligned_weights[source] = handle
                    self.copied_bytes += size
                else:
                    self.extents[(path, t.offset, size)] = handle
                    if not t.mapped:
                        self.copied_bytes += size
                continue
            if name in self.resident:
                raise ValueError(f"weight already bound: {name}")
            if t.mapped:
                self.file_bytes += size
            else:
                self.copied_bytes += size
            self.resident[name] = self.extents[(path, t.offset, size)] = handle
            self.origins[(path, t.offset)] = (size, handle)

    def native_names(self):
        """(name, handle) of every C binding, derived views included."""
        api = self.api
        for bound, _ in self.native_weights.values():
            for i in range(api.qd_weights_count(bound)):
                t = api.qd_weights_tensor(bound, i).contents
                yield t.name.decode(), t.handle

    def close(self):
        for bound, _ in self.native_weights.values():
            self.api.qd_weights_free(bound)
        self.native_weights.clear()
        super().close()

    def bind_extents(self, checkpoint, extents):
        root = Path(checkpoint).resolve()
        # Packed projection weights and their two BF16 affine tables have
        # byte-aligned Metal readers on the short-token path.
        quantized = set()
        for name in extents:
            prefix, _, suffix = name.rpartition(".")
            if suffix == "scales":
                stem = prefix + "." if prefix else ""
                family = {stem + s for s in ("weight", "scales", "biases")}
                if family <= extents.keys():
                    quantized.update(family)
        entries = sorted(extents.items(), key=lambda item: (item[1]["shard"], item[1]["offset"]))
        for shard, tensors in groupby(entries, key=lambda item: item[1]["shard"]):
            path = (root / shard).resolve()
            with path.open("rb") as file:
                info = os.fstat(file.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"{shard}: expected a regular file")
                for start, end, group in mapped_spans(tensors):
                    if not 0 <= start < end <= info.st_size:
                        raise ValueError(f"{shard}: invalid tensor range")
                    # A safetensors data section can start on an odd file byte.
                    # Align dense operands for typed/matrix loads and keep the
                    # much larger packed affine families directly file-backed.
                    backing = None
                    source = None
                    for name, offset, size in group:
                        key = (str(path), offset, size)
                        if name in self.resident:
                            raise ValueError(f"weight already bound: {name}")
                        if offset % 16 == 0 or name in quantized:
                            if backing is None:
                                backing = self.map_file(file.fileno(), start, end - start)
                            handle = self.mapped_slice(backing, offset - start, size)
                            if name in quantized:
                                self.affine_handles.add(handle)
                            self.file_bytes += size
                        else:
                            if source is None:
                                source = np.memmap(path, mode="r", dtype=np.uint8,
                                                   offset=start, shape=(end - start,))
                            handle = self.persistent_alloc(size)
                            ct.memmove(self.api.stage_data(handle), source.ctypes.data + offset - start, size)
                            self.seal(handle)
                            self.copied_bytes += size
                        self.resident[name] = self.extents[key] = handle
                        self.origins[(str(path), offset)] = (size, handle)
        return self.resident

    _byte_reader_slots = dict.fromkeys((
        "affine_vector", "affine_split_q8", "affine_vector_three", "affine_vector_n_2_q4_r2", "affine_vector_n_2_q8_r2",
        "affine_vector_three_q4_r2", "affine_vector_three_q8_r2", "affine_vector_four_q4_r2", "affine_vector_four_q8_r2", "affine_vector_n_5_q4_r2", "affine_vector_n_5_q8_r2", "affine_vector_n_6_q4_r2", "affine_vector_n_6_q8_r2", "affine_vector_n_7_q4_r2", "affine_vector_n_7_q8_r2", "affine_vector_n_8_q4_r2", "affine_vector_n_8_q8_r2", "affine_vector_four", "affine_vector_n_5", "affine_vector_n_6",
        "affine_vector_n_7", "affine_vector_n_8", "affine_short_batch", "affine_short_nax",
        "affine_short_nax_fast_q4", "affine_short_nax_fast_q8",
        *(f"affine_vector_fast_q{q}_r{r}" for q in (4, 8) for r in range(5, 9)),
        *(f"vocab_project_q6_fast_r{r}" for r in range(1, 9)),
        *(f"vocab_project_q6_nax_batch_r{r}" for r in range(5, 9)),
        "affine_vector_rows_q4_r1", "affine_vector_rows_q4_r2", "affine_vector_rows_q4_r4", "affine_vector_rows_q4_r8",
        "affine_vector_rows_q8_r1", "affine_vector_rows_q8_r2", "affine_vector_rows_q8_r4",
        "hc_window_linear", "hc_window_linear8", "hc_window_up8", "hc_window_up8_mix", "hc_window_inject8_wide", "hc_window_down8_grouped",
        "hc_window_down8_low", "hc_window_down8_low_r2", "hc_window_up8_mix_r2", "hc_window_down8_low_r3", "hc_window_up8_mix_r3", "hc_window_down8_low_r4", "hc_window_up8_mix_r4", "hc_window_down8_low_r5", "hc_window_up8_mix_r5", "hc_window_down8_low_r6", "hc_window_up8_mix_r6", "hc_window_down8_low_r7", "hc_window_up8_mix_r7", "hc_window_down8_low_r8", "hc_window_up8_mix_r8",
        *(f"hc_window_up8_mix_fast_r{r}" for r in range(1, 9)),
        *(f"moe_shared_down_r{r}" for r in range(1, 9)),
        *(f"moe_shared_down_q4_r{r}" for r in range(1, 9)),
        "moe_routed_down_combine", "moe_routed_down_parallel",
        "moe_routed_down_parallel_r3", "qt_hc_up", "qt_shared_down",
        *(f"moe_routed_down_{op}_{fmt}" for fmt in GGML_FORMATS for op in ("combine", "parallel")),
        "hc_up_combine", "vocab_embed_q8", "vocab_project_q6", "vocab_project_q6_three", "vocab_project_q6_four", "vocab_project_q6_n_5",
        "vocab_project_q6_n_6", "vocab_project_q6_n_7", "vocab_project_q6_n_8", "vocab_project_q6_nax", "vocab_project_q6_wide",
        # Large-row prefill projections.
        *(f"affine_staged_{fmt}" for fmt in STAGED_FORMATS),
        "affine_staged_q4_rows128",
        "affine_staged_q8_rows128",
        "affine_projection", "hc_prefill_inject_q8",
    ), (1, 2, 3)) | {
        **dict.fromkeys((*(f"hc_window_down8_inject_r{r}" for r in range(1, 9)),
                         *(f"moe_shared_glu_r{r}" for r in range(1, 9)),
                         *(f"moe_shared_glu_q4_r{r}" for r in range(1, 9)),
                         *(f"moe_routed_glu_{fmt}" for fmt in GGML_FORMATS),
                         "moe_routed_glu", "qt_hc_down"), range(1, 7)),
        "weight_touch": (0,), "moe_one_glu": range(1, 13),
        "moe_one_down": range(1, 7), "affine": (0, 1, 2),
        "affine_q8_vec": (0, 1, 2),
        "affine_staged_q4_glu": (1, 2, 3, 7, 8, 9),
        "affine_staged_q4_glu_dense32": (1, 2, 3, 7, 8, 9),
        **{f"affine_staged_{fmt}_glu_dual32": (1, 2, 3, 7, 8, 9)
           for fmt in STAGED_FORMATS},
        **{f"affine_staged_{fmt}_glu_dual32_softcap": (1, 2, 3, 7, 8, 9)
           for fmt in GGML_FORMATS},
        **{f"tq_{op}_{w}": (1,) for op in ("product", "batch")
           for w in (16, 20, 24, 28, 32, 40, 48)},
        "delta_qkv_z": range(1, 7),
        "delta_gate_partials": (1, 2, 3),
        **dict.fromkeys((f"quant_affine_q4_r{r}" for r in range(1, 9)), (1, 2, 3)),
        "quant_affine_q4_nax": (1, 2, 3),
        "quant_moe_nvfp4_glu_r1": (2, 3, 5, 6),
        "quant_moe_mxfp8_glu_r1": (2, 3, 4, 5),
        "quant_moe_nvfp4_glu_grouped_small": (4, 5, 7, 8),
        "quant_moe_mxfp8_glu_grouped_small": (4, 5, 6, 7),
        **{f"quant_moe_{kind}_down_r1": (2, 3) for kind in ("nvfp4", "mxfp8")},
        **{f"quant_moe_{kind}_down_combine_r1": (3, 4) for kind in ("nvfp4", "mxfp8")},
        **{f"quant_moe_{kind}_down_grouped_small": (4, 5) for kind in ("nvfp4", "mxfp8")},
        "dspark_fold_q4_lm_head_q8": (0, 1, 2),
        "nh_embed_q4": (1, 2, 3),
        "nh_moe_fc1": (2, 3, 4),
        "nh_moe_fc2": (3, 4, 5),
        "ink_embed_q4_norm": (1, 2, 3),
        **dict.fromkeys((f"ink_affine_q4_r{r}" for r in range(1, 9)), (1, 2, 3)),
        "ink_moe_nvfp4_glu": (2, 3, 5, 6),
        "ink_moe_nvfp4_down_combine": (3, 4),
        "ink_moe_mxfp8_glu": (2, 3, 4, 5),
        "ink_moe_mxfp8_down_combine": (3, 4),
        "ink_moe_nvfp4_glu_grouped": (3, 4, 6, 7),
        "ink_moe_nvfp4_down_grouped": (3, 4),
        "ink_moe_mxfp8_glu_grouped": (3, 4, 5, 6),
        "ink_moe_mxfp8_down_grouped": (3, 4),
    }

    def op(self, kernel, buffers, params, groups, width=32):
        if not self.byte_aligned.isdisjoint(buffers):
            allowed = self._byte_reader_slots.get(kernel, ())
            if any(handle in self.byte_aligned and slot not in allowed for slot, handle in enumerate(buffers)):
                raise ValueError(f"{kernel} needs an aligned weight binding")
        if not self.cache_operations:
            super().op(kernel, buffers, params, groups, width)
            return
        # The handles and immutable dispatch parameters define the argument
        # table. Buffer contents may change before the next submission.
        key = (kernel, tuple(buffers), tuple(params), tuple(groups), width)
        saved = self.saved_operations.get(key)
        if saved is not None:
            if self.api.stage_replay_saved(saved):
                raise RuntimeError("failed to replay Metal operation")
            self.graph.append((kernel, tuple(buffers)))
            return
        begin = len(self.graph)
        super().op(kernel, buffers, params, groups, width)
        if len(self.saved_operations) < 2048:
            saved = self.api.stage_save_range(begin, begin + 1)
            if saved < 0:
                raise RuntimeError("failed to retain Metal operation")
            self.saved_operations[key] = saved

    def map_file(self, fd, offset, size):
        handle = super().map_file(fd, offset, size)
        self._track_address(handle, offset)
        return handle

    def mapped_slice(self, source, skip, size):
        handle = super().mapped_slice(source, skip, size)
        self._track_address(handle, self.address_remainders.get(source, 0) + skip)
        return handle

    def _track_address(self, handle, offset):
        remainder = offset % 16
        self.address_remainders[handle] = remainder
        if remainder:
            self.byte_aligned.add(handle)
        else:
            self.byte_aligned.discard(handle)

    def persistent_alloc(self, size):
        return super().alloc(size)

    def aligned_weight(self, handle):
        """Retain an aligned, read-only copy for kernels with typed file loads."""
        if handle not in self.byte_aligned:
            return handle
        if handle not in self.aligned_weights:
            self._mapping_api()
            source = self.api.stage_mapped_data(handle)
            if not source:
                raise ValueError("unaligned weight is not a readable mapping")
            size = self.sizes[handle]
            target = self.persistent_alloc(size)
            ct.memmove(self.api.stage_data(target), source, size)
            self.seal(target)
            self.aligned_weights[handle] = target
            self.copied_bytes += size
        return self.aligned_weights[handle]

    def _pooled(self, size, arena, cursor):
        slot = cursor[size]
        cursor[size] += 1
        if slot == len(arena[size]):
            arena[size].append(self.persistent_alloc(size))
        return arena[size][slot]

    def alloc(self, size):
        if self.cursor is None:
            return self.persistent_alloc(size)
        # Scratch sizes round up to a power of two (at least 16 KiB), as
        # src/decode_build.c size_class does, so both share buffers alike.
        return self._pooled(max(16384, 1 << (size - 1).bit_length()), self.arena, self.cursor)

    @contextmanager
    def scratch_scope(self):
        """GPU scratch stays valid until the next scope. Submission is explicit."""
        if self.cursor is not None:
            raise RuntimeError("nested scratch scope")
        self.cursor = defaultdict(int)
        try:
            yield
        finally:
            self.cursor = None

    def upload(self, array, reserve=0):
        if isinstance(array, np.memmap) and array.flags.c_contiguous and reserve <= array.nbytes:
            # Tensor views recur across decode steps. Weak references avoid
            # keeping transient slices and their file mappings alive.
            cached = self.view_handles.get(id(array))
            if cached is not None:
                ref, root_ref, pointer, size, offset, root_offset, filename, handle = cached
                root = root_ref()
                if (ref() is array and root is not None and array.ctypes.data == pointer
                        and array.nbytes == size and array.offset == offset
                        and root.offset == root_offset and str(root.filename) == filename):
                    return handle
            key = file_extent(array)
            if key in self.extents:
                handle = self.extents[key]
                root = array
                while isinstance(root.base, np.memmap):
                    root = root.base
                if len(self.view_handles) >= 4096:
                    self.view_handles.clear()
                self.view_handles[id(array)] = (
                    weakref.ref(array), weakref.ref(root), array.ctypes.data, array.nbytes,
                    array.offset, root.offset, str(root.filename), handle,
                )
                return handle
            path, start, size = key
            origin = array.offset
            parent = self.origins.get((path, origin))
            if parent is not None:
                span, source = parent
                skip = start - origin
                aligned = (self.address_remainders.get(source, 0) + skip) % 16 == 0
                if (0 <= skip <= span - size and source in self.mapped
                        and (aligned or source in self.affine_handles)):
                    handle = self.mapped_slice(source, skip, size)
                    self.extents[key] = handle
                    return handle
            # A dense matrix subview can lose alignment even when its parent
            # was aligned. Copy just that view, or the requested out-of-manifest
            # tensor for PLE, without materializing its enclosing shard.
            handle = self.persistent_alloc(size)
            ct.memmove(self.api.stage_data(handle), array.ctypes.data, size)
            if parent is not None:
                self.seal(handle)
            self.extents[key] = handle
            return handle
        if self.cursor is None:
            return super().upload(array, reserve)
        # CPU writes happen immediately. Keep uploads distinct until GPU completion,
        # even when command construction has already moved on to the next layer.
        data = np.ascontiguousarray(array)
        handle = self._pooled(max(reserve, data.nbytes), self.cpu_arena, self.cpu_cursor)
        ct.memmove(self.api.stage_data(handle), data.ctypes.data, data.nbytes)
        return handle

    def copy_bf16(self, source, destination, count):
        if min(self.sizes[source], self.sizes[destination]) < count * 2 or count < 1:
            raise ValueError("invalid BF16 copy extent")
        self.flat("forward_copy_bf16", [source, destination], count, count)

    def flush(self):
        if not self.graph:
            return 0.0
        try:
            if self.barriers == "hazards":
                graph = tuple(self.graph)
                plan = self.barrier_plans.get(graph)
                if plan is None:
                    plan = self.plan()
                    if len(self.barrier_plans) >= 8:
                        self.barrier_plans.pop(next(iter(self.barrier_plans)))
                    self.barrier_plans[graph] = plan
                elapsed = self.run_range(0, len(graph), plan)
            else:
                elapsed = super().run()
            self.gpu_seconds += self.api.stage_gpu_seconds()
            if getattr(self, "profile", None) is not None:
                self._record_profile()
            return elapsed
        finally:
            self.api.stage_truncate_ops(0)
            self.graph.clear()
            self.cpu_cursor.clear()

    def enable_profile(self, mode="precise", only=None, skip=None):
        api = self.api
        api.stage_profile_dispatches.argtypes = [ct.c_uint32]
        api.stage_stamp_op.argtypes = [ct.c_uint32]
        api.stage_stamp_op.restype = ct.c_uint32
        api.stage_stamp_seconds.argtypes = [ct.c_uint32]
        api.stage_stamp_seconds.restype = ct.c_double
        api.stage_stamp_count.restype = ct.c_uint32
        api.stage_op_kernel.argtypes = [ct.c_uint32]
        api.stage_op_kernel.restype = ct.c_char_p
        api.stage_phase_seconds.argtypes = [ct.c_uint32]
        api.stage_phase_seconds.restype = ct.c_double
        api.stage_profile_filter.argtypes = [ct.c_char_p]
        api.stage_profile_filter.restype = None
        api.stage_profile_filter(only.encode() if only else None)
        api.stage_profile_skip.argtypes = [ct.c_char_p]
        api.stage_profile_skip.restype = None
        api.stage_profile_skip(skip.encode() if skip else None)
        self.profile_only = tuple(only.split(",")) if only else None
        if api.stage_profile_dispatches({"host": 0, "precise": 1, "relaxed": 2}[mode]):
            raise RuntimeError("GPU timestamp heap unavailable")
        self.reset_profile()

    def reset_profile(self):
        self.profile = dict(groups={}, phases=[0.0] * 5, submissions=0, ops=0,
                            intervals=0, stamped_s=0.0, gpu_s=0.0)

    def _record_profile(self):
        api, prof = self.api, self.profile
        prof["submissions"] += 1
        prof["gpu_s"] += api.stage_gpu_seconds()
        for i in range(5):
            prof["phases"][i] += api.stage_phase_seconds(i)
        n = api.stage_stamp_count()
        if n < 2:
            return
        names = [api.stage_op_kernel(i).decode() for i in range(api.stage_stamp_op(n - 1))]
        prof["ops"] += len(names)
        groups = prof["groups"]
        for k in range(n - 1):
            first = names[api.stage_stamp_op(k)]
            # With a filter, a stamp may close a selected interval and open
            # an unselected stretch; only selected intervals are measured.
            if self.profile_only and not first.startswith(self.profile_only):
                continue
            label = "+".join(names[api.stage_stamp_op(k):api.stage_stamp_op(k + 1)])
            dt = api.stage_stamp_seconds(k + 1) - api.stage_stamp_seconds(k)
            prof["intervals"] += 1
            prof["stamped_s"] += dt
            entry = groups.setdefault(label, [0.0, 0])
            entry[0] += dt
            entry[1] += 1


@dataclass(frozen=True)
class ForwardCheckpoint:
    owner: object
    serial: int
    position: int
    bank: int
    ple: object
    residual: object


class NativeForward:
    """A single append-only session; a checkpoint can undo one speculative append."""

    model = "language_model.model"
    max_chunk = 8
    max_capacity = 65536

    def __init__(self, device, weights, capacity, ple):
        self.d, self.weights, self.capacity, self.ple = device, weights, capacity, ple
        if not 1 <= capacity <= self.max_capacity:
            raise ValueError("unsupported token capacity")
        # Cache immutable tensor metadata/views across decode steps.
        self.weights.share_views()
        self.position = self.bank = self.serial = 0
        self.failed = False
        self.last_residual = None
        self.boundaries = {}
        self.attention, self.recurrent = {}, {}
        config = json.loads((weights.root / "config.json").read_bytes())["text_config"]
        self.types = config["layer_types"]
        self.ple_layers = set(i - 1 for i in config["ple_layer_ids"])
        if len(self.types) != 40 or self.ple_layers != {1}:
            raise ValueError("unsupported Qwen4 layer configuration")
        for i, kind in enumerate(self.types):
            prefix = f"{self.model}.layers.{i}"
            if kind == "linear_attention":
                # The inactive bank preserves exactly one previous checkpoint.
                banks = []
                for index in range(2):
                    conv = device.persistent_alloc(3 * 8192 * 2)
                    state = device.persistent_alloc(32 * 128 * 128 * 4)
                    if index == 0:
                        device.view(conv, (3, 8192), np.uint16).fill(0)
                        device.view(state, (32, 128, 128), np.float32).fill(0)
                    banks.append((conv, state))
                self.recurrent[prefix] = banks
            elif kind == "full_attention":
                norm = device.upload(weights.tensor(prefix + ".self_attn.indexer.k_layernorm.weight"))
                self.attention[prefix] = AttentionCache(device, capacity, norm)
            else:
                raise ValueError(f"unsupported layer type {kind}")

    def _stage(self, prefix, name, x, rows, start, **kwargs):
        return Stage(self.d, self.weights, None, name, {"cache_meta": ""}, start,
                     input_handle=x, prefix=prefix, live_rows=rows, **kwargs)

    def encode_layer(self, prefix, streams, token_ids, start, *, attention_cache=None,
                     recurrent=None, write=None, positions=None, destinations=None):
        d = self.d
        # Recurrent layers have no position-dependent attention schedule.
        # Verification checkpoints depend on the row count and capture mode.
        rows = len(token_ids)
        verify = getattr(d, "verify_rows", False)
        # Attention has stable graphs for index updates and
        # non-updates. Patch their positions only after the prior submission
        # has completed; keep their constants separate from immutable replays.
        if (d.reuse_decode_layers and attention_cache is not None and
                prefix.startswith(self.model + ".layers.") and
                positions is not None and start + rows <= 8192 and rows <= VERIFY_ROWS and
                (rows == 1 or verify) and d.cursor is not None and not d.cursor):
            updates_index = attention_cache.bank is not None and start // 4 != (start + rows) // 4
            total = start + rows
            if total < 1024:
                attention_layout = (0,)
            elif total == 1024:
                attention_layout = (1,)
            elif total <= 2051:
                attention_layout = (2,)
            else:
                width = ((total // 4 + 31) // 32) * 32
                partitions = masked_attention_partitions(rows, total, verify)
                mask_padded = ((((total + 3) // 4) + 31) // 32) * 32
                attention_layout = (3, width, partitions, mask_padded)
            key = (prefix, streams, write, id(attention_cache), positions, destinations,
                   d.fuse_decode_experts, rows, verify, getattr(d, "capture_verify_states", False),
                   updates_index, attention_layout)
            saved = d.saved_attention.get(key)
            if saved is not None:
                index, ops, after, outputs, patch = saved
                values = {"start": start, "first": start // 4, "end": (start + rows) // 4,
                          "mask_width": (start + rows + 3) // 4}
                for op, slot, value in patch:
                    if d.api.stage_patch_saved_u32(index, op, slot, values[value]):
                        raise RuntimeError("failed to update cached attention position")
                if d.api.stage_replay_saved(index):
                    raise RuntimeError("failed to replay cached attention layer")
                d.graph.extend(ops)
                d.cursor.update(after)
                return outputs
            before = dict(d.cpu_cursor)
            begin = len(d.graph)
            old_cache = d.cache_operations
            d.cache_operations = False
            try:
                outputs = self._encode_layer(prefix, streams, token_ids, start,
                                             attention_cache=attention_cache, write=write,
                                             positions=positions, destinations=destinations)
            finally:
                d.cache_operations = old_cache
            ops = tuple(d.graph[begin:])
            patch = []
            dynamic = []
            for i, (name, buffers) in enumerate(ops):
                if name in ("attention_append", "attention_dense_vector", "attention_masked_partition",
                            "attention_partial", "select_blocks"):
                    patch.append((i, 0, "start"))
                    dynamic.append(name)
                elif name == "attention_mask_blocks":
                    patch.extend(((i, 0, "mask_width"), (i, 2, "start")))
                    dynamic.append(name)
                elif name == "pool_index" and attention_cache.bank is not None:
                    patch.extend(((i, 0, "end"), (i, 1, "first")))
                    dynamic.append(name)
                elif name == "normalize_rope" and attention_cache.bank is not None and buffers[-1] == attention_cache.bank:
                    patch.append((i, 4, "first"))
                    dynamic.append("normalize_index_bank")
            prefix_ops = (("attention_append", "pool_index", "normalize_index_bank")
                          if updates_index else ("attention_append",))
            if attention_layout[0] == 0:
                expected = (*prefix_ops, "attention_dense_vector")
            elif attention_layout[0] < 3:
                expected = (*prefix_ops, "attention_masked_partition")
            elif attention_layout[2] == 0:
                expected = (*prefix_ops, "select_blocks", "attention_partial")
            else:
                expected = (*prefix_ops, "select_blocks", "attention_mask_blocks", "attention_masked_partition")
            if (before == d.cpu_cursor and tuple(dynamic) == expected and len(d.saved_attention) < 1024):
                index = d.api.stage_save_range(begin, len(d.graph))
                if index < 0:
                    raise RuntimeError("failed to retain attention layer")
                d.saved_attention[key] = (index, ops, dict(d.cursor), outputs, patch)
            return outputs
        if (d.reuse_decode_layers and recurrent is not None and
                (rows == 1 or (verify and rows <= VERIFY_ROWS))
                and d.cursor is not None and not d.cursor):
            key = (prefix, streams, write, recurrent, destinations, d.fuse_decode_experts,
                   rows, verify, getattr(d, "capture_verify_states", False))
            saved = d.saved_layers.get(key)
            if saved is not None:
                index, ops, after, outputs = saved
                if d.api.stage_replay_saved(index):
                    raise RuntimeError("invalid cached Metal layer")
                d.graph.extend(ops)
                d.cursor.update(after)
                return outputs
            if len(d.saved_layers) < 256:
                before = dict(d.cpu_cursor)
                begin = len(d.graph)
                outputs = self._encode_layer(prefix, streams, token_ids, start,
                                             recurrent=recurrent, write=write, positions=positions, destinations=destinations)
                # Only retain a layer whose graph reads no per-call CPU uploads.
                if before == d.cpu_cursor:
                    index = d.api.stage_save_range(begin, len(d.graph))
                    if index < 0:
                        raise RuntimeError("failed to retain Metal layer")
                    d.saved_layers[key] = (index, tuple(d.graph[begin:]), dict(d.cursor), outputs)
                return outputs
        return self._encode_layer(prefix, streams, token_ids, start, attention_cache=attention_cache,
                                  recurrent=recurrent, write=write, positions=positions, destinations=destinations)

    def _encode_layer(self, prefix, streams, token_ids, start, *, attention_cache=None,
                      recurrent=None, write=None, positions=None, destinations=None):
        rows = len(token_ids)
        if (attention_cache is None) == (recurrent is None):
            raise ValueError("each layer needs one attention cache or DeltaNet state")
        def stage(name, x, **kwargs):
            result = self._stage(prefix + "." + name, name, x, rows, start, **kwargs)
            return result.outputs

        hc = stage("attn_hyper_connection", streams, incoming_write=write)
        mixed, residual, injection = [hc[f"output.{i}"][0] for i in range(3)]
        if recurrent is None:
            if positions is None:
                positions = self.d.upload(np.arange(start, start + rows, dtype=np.int32))
            attn = stage("self_attn", mixed, attention_cache=attention_cache, position_handle=positions)
        else:
            attn = stage("linear_attn", mixed, recurrent_state=recurrent)
        hc_dest = {"output.1": destinations[0], "output.2": destinations[2]} if destinations else None
        hc = stage("mlp_hyper_connection", residual, incoming_write=(attn["output"][0], injection),
                   destinations=hc_dest)
        mixed, residual, injection = [hc[f"output.{i}"][0] for i in range(3)]
        moe_dest = {"output": destinations[1]} if destinations else None
        branch = stage("mlp", mixed, destinations=moe_dest)["output"][0]
        return residual, branch, injection

    def encode_mixer(self, prefix, streams, rows, write=None, destinations=None):
        mixer = self._stage(prefix, "hyper_connection_mixer", streams, rows, 0,
                            incoming_write=write, destinations=destinations)
        return mixer.outputs["output.0"][0], mixer.outputs["output.1"][0]

    def _storage(self, padded):
        if padded not in self.boundaries:
            # Per-layer copies make the next layer independent of this layer's scratch.
            allocate = self.d.persistent_alloc
            self.boundaries[padded] = (
                allocate(padded * 8192 * 2), allocate(padded * 2048 * 2), allocate(padded * 4 * 2),
                [allocate(padded * 8192 * 2) for _ in range(2)], allocate(padded * 2048 * 2),
                allocate(padded * 4),
            )
        return self.boundaries[padded]

    def forward(self, token_ids, embedded_streams, observe=None, *, on_encoded=None):
        """Append tokens and finish GPU work before committing the new state.

        on_encoded may append work that consumes the mixed output, including
        a submission. An exception invalidates this session before state is advanced.
        """
        rows = len(token_ids)
        self.d.cache_operations = rows == 1 or (rows <= VERIFY_ROWS and getattr(self.d, "verify_rows", False))
        padded = tiles(rows) * 32
        if self.failed:
            raise RuntimeError("native session encountered an earlier dispatch failure")
        if not 1 <= rows <= self.max_chunk or self.position + rows > self.capacity:
            raise ValueError("invalid native token chunk length")
        if self.d.sizes.get(embedded_streams, 0) < padded * 8192 * 2:
            raise ValueError("undersized embedded streams")
        d = self.d
        boundary, output, gate, residuals, mixed_out, positions = self._storage(padded)
        d.view(positions, (rows,), np.int32)[:] = np.arange(self.position, self.position + rows)
        streams, write = embedded_streams, None
        try:
            for i, kind in enumerate(self.types):
                prefix = f"{self.model}.layers.{i}"
                with d.scratch_scope():
                    if i in self.ple_layers:
                        if write is not None:
                            full = d.alloc(padded * 8192 * 2)
                            d.flat("residual_write", [streams, *write, full], rows * 8192, rows)
                            streams, write = full, None
                        streams = self.ple.encode(streams, token_ids, self.position, padded)
                    banks = self.recurrent.get(prefix)
                    state = (*banks[self.bank], *banks[1 - self.bank]) if banks else None
                    residual, branch, inject = self.encode_layer(
                        prefix, streams, token_ids, self.position, write=write, positions=positions,
                        attention_cache=self.attention.get(prefix), recurrent=state,
                        destinations=(boundary, output, gate) if d.direct_outputs else None,
                    )
                    if observe is not None:
                        merged = d.alloc(padded * 8192 * 2)
                        d.flat("residual_write", [residual, branch, inject, merged], rows * 8192, rows)
                        observe(i, merged)
                    if not d.direct_outputs:
                        d.copy_bf16(residual, boundary, rows * 8192)
                        d.copy_bf16(branch, output, rows * 2048)
                        d.copy_bf16(inject, gate, rows * 4)
                streams, write = boundary, (output, gate)
            with d.scratch_scope():
                dest = {"output.0": mixed_out, "output.1": residuals[1 - self.bank]} if d.direct_outputs else None
                mixed, residual = self.encode_mixer(self.model + ".hyper_connection_mixer",
                                                    streams, rows, write, destinations=dest)
                if not d.direct_outputs:
                    d.copy_bf16(residual, residuals[1 - self.bank], rows * 8192)
                    d.copy_bf16(mixed, mixed_out, rows * 2048)
            if on_encoded is not None:
                on_encoded(mixed_out)
            d.flush()
        except BaseException:
            self.failed = True
            raise
        self.bank = 1 - self.bank
        self.last_residual = residuals[self.bank]
        self.position += rows
        self.serial += 1
        return mixed_out

    def checkpoint(self):
        if self.failed:
            raise RuntimeError("cannot checkpoint a failed native session")
        return ForwardCheckpoint(self, self.serial, self.position, self.bank,
                                 self.ple.checkpoint(), self.last_residual)

    def restore(self, checkpoint):
        if (self.failed or checkpoint.owner is not self or self.serial != checkpoint.serial + 1
                or self.d.graph):
            raise ValueError("native rollback needs one completed forward since the checkpoint")
        self.ple.restore(checkpoint.ple)
        self.position, self.bank = checkpoint.position, checkpoint.bank
        self.last_residual = checkpoint.residual
        self.serial += 1

    def restore_prefix(self, checkpoint, tokens, count):
        if (self.failed or checkpoint.owner is not self or self.serial != checkpoint.serial + 1
                or self.d.graph or not 1 <= count < len(tokens) <= VERIFY_ROWS):
            raise ValueError("invalid verifier prefix restoration")
        d = self.d
        if set(d.verify_state_buffers) != set(self.recurrent):
            self.failed = True
            raise ValueError("incomplete recurrent checkpoints")
        try:
            self.ple.restore(checkpoint.ple)
            _, history = self.ple.rows.indices(tokens[:count], checkpoint.ple[1])
            self.ple.history = history
            self.ple.position = checkpoint.position + count
            d.flat("ple_save_conv", [self.ple.verify_normed, self.ple.conv_state],
                   count * 8192, count, checkpoint.position)
            for prefix, banks in self.recurrent.items():
                conv, state = banks[self.bank]
                conv_snapshots, state_snapshots = d.verify_state_buffers[prefix]
                d.flat("checkpoint_select_u16", [conv_snapshots, conv], 3 * 8192, 3 * 8192, count - 1)
                d.flat("checkpoint_select_f32", [state_snapshots, state],
                       32 * 128 * 128, 32 * 128 * 128, count - 1)
            if not hasattr(self, "accepted_residual"):
                self.accepted_residual = d.persistent_alloc(8192 * 2)
            d.flat("checkpoint_select_u16", [self.last_residual, self.accepted_residual],
                   8192, 8192, count - 1)
            d.flush()
        except BaseException:
            self.failed = True
            raise
        self.last_residual = self.accepted_residual
        self.position = checkpoint.position + count
        self.serial += 1
