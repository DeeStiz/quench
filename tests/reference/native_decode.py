"""Hand one-row greedy decode to the native C loop (src/decode_loop.c).

Python only binds the C model to the runner's weights, state and PLE tables
once; every decode step (PLE rows, graph patching, submission, argmax) runs
in C. The native entry point will replace this binding.
"""
import ctypes as ct
import os

import numpy as np

from native_stages import VERIFY_ROWS

PLE_PREFIX = "language_model.model.layers.1.ple."
LIMIT = 65536  # the C graph covers positions up to this (src/decode_graph.h QD_POSITION_LIMIT)


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", ct.c_uint32 * 15), ("params", ct.c_uint32 * 8),
                ("groups", ct.c_uint32 * 3), ("width", ct.c_uint32), ("count", ct.c_uint8)]


def declare(lib):
    u, p, u64 = ct.c_uint32, ct.c_void_p, ct.c_uint64
    lib.qd_model_new.argtypes = [u, u, ct.POINTER(ct.c_uint8), u]
    lib.qd_model_new.restype = p
    lib.qd_model_free.argtypes = [p]
    lib.qd_model_max_rows.argtypes = [p, u]
    lib.qd_model_scratch_limit.argtypes = [p, u64]
    lib.qd_model_scratch_bytes.argtypes = [p]
    lib.qd_model_scratch_bytes.restype = u64
    lib.qd_error.argtypes = [p]
    lib.qd_error.restype = ct.c_char_p
    lib.qd_bind.argtypes = [p, ct.c_char_p, u, u64]
    lib.qd_bind_weight.argtypes = [p, ct.c_char_p, u, u64, u]
    lib.qd_model_bind_weights.argtypes = [p, p]
    lib.qd_model_own_state.argtypes = [p, ct.c_int]
    lib.qd_binding.argtypes = [p, ct.c_char_p, ct.POINTER(u)]
    lib.qd_prepare.argtypes = [p]
    lib.qd_build.argtypes = [p, u, u, ct.POINTER(Op), u, ct.POINTER(u)]
    lib.qd_build_verify.argtypes = [p, u, u, ct.POINTER(Op), u, ct.POINTER(u)]
    lib.qd_build_head.argtypes = [p, u, u, ct.c_int, u, ct.POINTER(Op), u, ct.POINTER(u), ct.POINTER(u)]
    lib.qd_plan_ops.argtypes = [ct.POINTER(Op), u, ct.POINTER(ct.c_uint8)]
    lib.qd_submit.argtypes = [ct.POINTER(Op), u]
    lib.qd_submit.restype = ct.c_double
    lib.qd_decoder_new.argtypes = [p]
    lib.qd_decoder_new.restype = p
    lib.qd_decoder_free.argtypes = [p]
    lib.qd_decoder_error.argtypes = [p]
    lib.qd_decoder_error.restype = ct.c_char_p
    P64, P32 = ct.POINTER(u64), ct.POINTER(u)
    lib.qd_decoder_ple.argtypes = [p, u64, P64, P64, P64, u, ct.POINTER(ct.c_int32), P64, P32, P64]
    lib.qd_decoder_start.argtypes = [p, u, u, u, u]
    lib.qd_decoder_state.argtypes = [p, P32, P32, P32, P32]
    lib.qd_decoder_state.restype = None
    lib.qd_decoder_gpu_seconds.argtypes = [p]
    lib.qd_decoder_gpu_seconds.restype = ct.c_double
    lib.qd_decoder_step.argtypes = [p, u, P32]
    lib.qd_decoder_run.argtypes = [p, u, u, P32, ct.POINTER(ct.c_double)]
    lib.qd_decoder_phase_seconds.argtypes = [p, u]
    lib.qd_decoder_phase_seconds.restype = ct.c_double
    lib.qd_build_verify_rows.argtypes = [p, u, u, u, ct.POINTER(Op), u, P32]
    lib.qd_build_restore.argtypes = [p, u, u, u, ct.POINTER(Op), u, P32]
    lib.qd_decoder_prewarm.argtypes = [p, u, u, ct.c_int]
    lib.qd_decoder_variants.argtypes = [p]
    lib.qd_decoder_variants.restype = u
    lib.qd_decoder_evictions.argtypes = [p]
    lib.qd_decoder_evictions.restype = u
    lib.qd_decoder_variant_limit.argtypes = [p, u]
    lib.qd_decoder_mtp.argtypes = [p, u, u, u, ct.c_int]
    lib.qd_decoder_head_offset.argtypes = [p]
    lib.qd_decoder_head_offset.restype = u
    lib.qd_decoder_overlap.argtypes = [p, ct.c_int]
    lib.qd_build_prefill.argtypes = [p, u, u, u, ct.c_int, ct.POINTER(Op), u, P32]
    lib.qd_decoder_prefill.argtypes = [p, P32, u, P32, u, P32, ct.POINTER(ct.c_uint16),
                                       ct.POINTER(ct.c_double)]
    lib.qd_decoder_overlapped.argtypes = [p]
    lib.qd_decoder_overlapped.restype = u
    lib.qd_decoder_speculate.argtypes = [p, u, ct.POINTER(ct.c_uint16), u, P32, P32, P32]


def persistent_state(engine, ple):
    """Role name -> handle for state the decode graph reads or writes."""
    boundary, output, gate, residuals, mixed, positions = engine._storage(32)
    state = {"ple.conv_state": ple.conv_state, "io.residual.0": residuals[0], "io.residual.1": residuals[1]}
    for prefix, banks in engine.recurrent.items():
        i = int(prefix.rsplit(".", 1)[1])
        for bank, (conv, rec) in enumerate(banks):
            state[f"state.layers.{i}.conv.{bank}"] = conv
            state[f"state.layers.{i}.recurrent.{bank}"] = rec
    for prefix, cache in engine.attention.items():
        i = int(prefix.rsplit(".", 1)[1])
        roles = dict(keys=cache.k, values=cache.v, index=cache.index, positions=cache.positions)
        if cache.bank is not None:
            roles.update(bank=cache.bank, pooled=cache.pooled, block_positions=cache.block_positions)
        for role, handle in roles.items():
            state[f"state.layers.{i}.{role}"] = handle
    return state


def head_state(head):
    """Role name -> handle for the draft head's attention cache."""
    cache = head.cache
    roles = dict(keys=cache.k, values=cache.v, index=cache.index, positions=cache.positions)
    if cache.bank is not None:
        roles.update(bank=cache.bank, pooled=cache.pooled, block_positions=cache.block_positions)
    return {f"state.mtp.{role}": handle for role, handle in roles.items()}


def batch_state(d, engine, vocab, ple):
    """Role name -> handle for batched verification, shared with the Python runner.

    The Python runner creates these lazily; creating them here first makes
    both paths use the same buffers (about 258 MB of recurrent snapshots).
    """
    roles = {}
    for i, kind in enumerate(engine.types):
        if kind == "linear_attention":
            prefix = f"{engine.model}.layers.{i}"
            if prefix not in d.verify_state_buffers:
                d.verify_state_buffers[prefix] = (d.persistent_alloc(VERIFY_ROWS * 3 * 8192 * 2),
                                                  d.persistent_alloc(VERIFY_ROWS * 32 * 128 * 128 * 4))
            conv, state = d.verify_state_buffers[prefix]
            roles[f"state.layers.{i}.conv_snapshots"] = conv
            roles[f"state.layers.{i}.state_snapshots"] = state
    if not hasattr(ple, "verify_normed"):
        ple.verify_normed = d.persistent_alloc(VERIFY_ROWS * 8192 * 2)
    if not hasattr(engine, "accepted_residual"):
        engine.accepted_residual = d.persistent_alloc(8192 * 2)
    for rows in range(3, VERIFY_ROWS + 1):
        if rows not in vocab.batch_scores:
            vocab.batch_scores[rows] = d.persistent_alloc(rows * vocab.size * 2)
        roles[f"vocab.batch_scores.{rows}"] = vocab.batch_scores[rows]
    while len(vocab.row_tokens) < VERIFY_ROWS:
        vocab.row_tokens.append(d.persistent_alloc(4))
    roles.update({f"vocab.row_token.{j}": vocab.row_tokens[j] for j in range(VERIFY_ROWS)})
    roles.update({"ple.verify_normed": ple.verify_normed, "io.accepted_residual": engine.accepted_residual})
    return roles


def share_storage(d, engine, vocab, rows):
    """Give every chunk up to rows one set of I/O buffers, as the C graph's
    roles are bound once: the Python session's storage and embedding buffers
    for each 32-row tile count up to rows become the largest one's."""
    padded = (rows + 31) // 32 * 32
    if padded <= 32:
        return
    storage = engine._storage(padded)
    buffers = d.persistent_alloc(padded * 4), d.persistent_alloc(padded * 4 * 2048 * 2)
    for tiles in range(32, padded + 1, 32):
        engine.boundaries[tiles] = storage
        vocab.embedding_buffers[tiles, 4] = buffers


class NativeModel:
    """A prepared C decode graph bound to the Python runner's buffers."""

    def __init__(self, device, weights, engine, vocab, ple, packed=None, head=None, batch=False,
                 prefill=False, rows=8, fast_decode=False):
        d = self.d = device
        self.lib = lib = d.api
        declare(lib)
        kinds = [0 if k == "linear_attention" else 1 for k in engine.types]
        self.handle = lib.qd_model_new(engine.capacity, len(kinds), (ct.c_uint8 * len(kinds))(*kinds),
                                       min(engine.ple_layers))
        if not self.handle:
            raise RuntimeError("invalid native decode model")
        self.bound = {}
        try:
            if d.native_weights:
                # src/checkpoint_bind.c bound the weights, index slices and
                # (for 8-row chunks) aligned shared down projections.
                if prefill:
                    d.native_align(".mlp.shared_expert.down_proj.")
                # A device can host both a plain and an MTP test session.
                for component, (bound, _) in d.native_weights.items():
                    if component == 1 and head is None:
                        continue
                    self.check(lib.qd_model_bind_weights(self.handle, bound), "bind weights")
                self.bound.update((name, handle) for name, handle in d.native_names()
                                  if head is not None or not name.startswith("mtp."))
            else:
                self._bind_python_weights(weights, engine, head, prefill)
            for name, handle in ple.params.items():
                if PLE_PREFIX + name not in self.bound:
                    self.bind(PLE_PREFIX + name, handle)
            if rows > 8:
                self.check(lib.qd_model_max_rows(self.handle, rows), "max rows")
            # QUENCH_REFERENCE_PICKED=PARTS: the engine's attention over the
            # selected keys (qd_model_long_attention), for accuracy checks.
            picked = 32 if fast_decode else int(os.environ.get("QUENCH_REFERENCE_PICKED", "0"))
            if fast_decode:
                lib.qd_model_fast_decode.argtypes = [ct.c_void_p, ct.c_int]
                lib.qd_model_fast_decode.restype = None
                lib.qd_model_fast_decode(self.handle, 1)
            if picked:
                lib.qd_model_long_attention.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int]
                lib.qd_model_long_attention(self.handle, picked, 1)
            share_storage(d, engine, vocab, rows)
            boundary, output, gate, _, mixed, positions = engine._storage(32)
            key = 32, 4
            if key not in vocab.embedding_buffers:
                vocab.embedding_buffers[key] = d.persistent_alloc(32 * 4), d.persistent_alloc(32 * 4 * 2048 * 2)
            ids, embedded = vocab.embedding_buffers[key]
            # The largest prefill chunk's rows of 16 packed n-gram rows.
            self.packed = d.persistent_alloc(max(8, rows) * 16 * 80) if packed is None else packed
            roles = {"dummy": d.dummy, "io.ids": ids, "io.embedded": embedded, "io.positions": positions,
                     "io.boundary": boundary, "io.output": output, "io.gate": gate, "io.mixed": mixed,
                     "vocab.scores": vocab.scores, "vocab.winners": vocab.winners, "vocab.token": vocab.token,
                     "ple.packed": self.packed, **persistent_state(engine, ple)}
            if head is not None:
                # Large chunks prime the head in one fold from the trunk
                # residual, with a padded ID and position buffer.
                prime = (rows + 31) // 32 * 32 if rows > 8 else 8
                key = 32, 1
                if key not in vocab.embedding_buffers:
                    vocab.embedding_buffers[key] = (d.persistent_alloc(max(32, prime) * 4),
                                                    d.persistent_alloc(32 * 2048 * 2))
                self.head_ids, self.head_embedded = vocab.embedding_buffers[key]
                if d.sizes[self.head_ids] < prime * 4:
                    self.head_ids = d.persistent_alloc(prime * 4)
                    vocab.embedding_buffers[key] = self.head_ids, self.head_embedded
                self.head_hidden = d.persistent_alloc(8 * 8192 * 2)
                self.head_positions = d.persistent_alloc(prime * 4)
                if not vocab.row_tokens:
                    vocab.row_tokens.append(d.persistent_alloc(4))
                roles.update({"mtp.ids": self.head_ids, "mtp.embedded": self.head_embedded,
                              "mtp.hidden": self.head_hidden, "mtp.positions": self.head_positions,
                              "vocab.row_token.0": vocab.row_tokens[0], **head_state(head)})
            if head is not None and batch:
                roles.update(batch_state(d, engine, vocab, ple))
            for name, handle in roles.items():
                self.bind(name, handle)
            self.check(lib.qd_prepare(self.handle), "prepare")
        except BaseException:
            self.close()
            raise

    def _bind_python_weights(self, weights, engine, head, prefill):
        """QUENCH_PYTHON_BIND=1: bind the Python runner's weight buffers."""
        d = self.d
        for name, handle in d.resident.items():
            if head is not None or not name.startswith("mtp."):
                self.bind(name, handle)
        for prefix in [*engine.attention, *(["mtp.layers.0"] if head else [])]:
            base = prefix + ".self_attn.indexer.index_qk_proj."
            for suffix in ("weight", "scales", "biases"):
                self.bind(f"{base}{suffix}[512:640]", d.upload(weights.tensor(base + suffix)[..., 512:640, :]))
        if prefill:
            # 8-row chunks read aligned copies of the shared down projection.
            for i in range(len(engine.types)):
                base = f"{engine.model}.layers.{i}.mlp.shared_expert.down_proj."
                for suffix in ("weight", "scales", "biases"):
                    handle = self.bound[base + suffix]
                    aligned = d.aligned_weight(handle)
                    if aligned != handle:
                        self.bind(base + suffix + "@aligned", aligned)

    def bind(self, name, handle):
        remainder = self.d.address_remainders.get(handle, 0) if handle in self.d.byte_aligned else 0
        self.check(self.lib.qd_bind_weight(self.handle, name.encode(), handle, self.d.sizes[handle], remainder),
                   "bind " + name)
        self.bound[name] = handle

    def check(self, status, what):
        if status:
            raise RuntimeError(f"{what}: {self.lib.qd_error(self.handle).decode()}")

    def close(self):
        if self.handle:
            self.lib.qd_model_free(self.handle)
            self.handle = None


def ple_tables(rows):
    """qd_decoder_ple's arguments after the decoder for an NGramRows reader."""
    fds, starts, strides, counts = [], [], [], []
    previous = 0
    for parts, stop in zip(rows.tables, rows.stops):
        for fd, offset, stride in parts:
            fds.append(fd)
            starts.append(offset)
            strides.append(stride)
        counts.append(stop - previous)
        previous = stop
    u64 = ct.c_uint64
    return (rows.eos, (u64 * 3)(*rows.multipliers), (u64 * 16)(*rows.sizes),
            (u64 * 16)(*rows.offsets), len(counts), (ct.c_int32 * len(fds))(*fds),
            (u64 * len(starts))(*starts), (ct.c_uint32 * len(strides))(*strides),
            (u64 * len(counts))(*counts))


class NativeDecoder:
    """Greedy decode steps in C, continuing the Python runner's session."""

    def __init__(self, model, engine, ple):
        self.model, self.engine, self.ple = model, engine, ple
        self.remaining = 0
        lib = self.lib = model.lib
        self.handle = lib.qd_decoder_new(model.handle)
        # Tests set QUENCH_TEST_VARIANT_LIMIT to force graph variant eviction.
        limit = int(os.environ.get("QUENCH_TEST_VARIANT_LIMIT", "0"))
        if self.handle and limit:
            self.check(lib.qd_decoder_variant_limit(self.handle, limit))
        if not self.handle:
            raise RuntimeError("native decoder needs io.ids, io.positions, vocab.token and ple.packed")
        self.check(lib.qd_decoder_ple(self.handle, *ple_tables(ple.rows)))

    def check(self, status):
        if status:
            raise RuntimeError("native decode: " + self.lib.qd_decoder_error(self.handle).decode())

    def available(self):
        return self.engine.position < min(LIMIT, self.engine.capacity)

    def gpu_seconds(self):
        return self.lib.qd_decoder_gpu_seconds(self.handle)

    def start(self):
        """Continue from the Python session's current position."""
        e, ple = self.engine, self.ple
        # Steps the C graph can take before the attention layout changes.
        self.remaining = max(0, min(LIMIT, e.capacity) - e.position)
        if e.failed or e.d.graph or ple.position != e.position:
            raise RuntimeError("the Python session cannot hand over")
        self.check(self.lib.qd_decoder_start(self.handle, e.position, e.bank, *ple.history))
        self.gpu_start = self.gpu_seconds()

    def prefill(self, ids, chunks, head=None, depth=0, batch_verify=False):
        """Prefill the prompt in C from the Python session's position (normally 0).

        chunks lists each chunk's rows. With head, its cache is primed as
        NativeMTP.prime would. Returns the next ID, the last residual row and
        each chunk's seconds; the Python session then continues from C.
        """
        if head is not None:
            self.check(self.lib.qd_decoder_mtp(self.handle, depth, head.draft_vocab_limit, head.offset,
                                                int(batch_verify)))
        self.start()
        hidden = np.zeros(8192, np.uint16)
        seconds = (ct.c_double * len(chunks))()
        result = ct.c_uint32()
        status = self.lib.qd_decoder_prefill(
            self.handle, (ct.c_uint32 * len(ids))(*ids), len(ids), (ct.c_uint32 * len(chunks))(*chunks),
            len(chunks), ct.byref(result), hidden.ctypes.data_as(ct.POINTER(ct.c_uint16)), seconds)
        if head is not None:
            head.offset = self.lib.qd_decoder_head_offset(self.handle)
        if status:
            self.engine.failed = True
            self.check(status)
        self.finish()
        # Phase totals from here on describe decoding.
        self.phase_base = self.phases()
        return result.value, hidden, list(seconds)

    def run(self, token, count):
        """Decode count tokens after token in C; returns the IDs and step times."""
        out, seconds = (ct.c_uint32 * count)(), (ct.c_double * count)()
        status = self.lib.qd_decoder_run(self.handle, token, count, out, seconds)
        if status:
            self.engine.failed = True
            self.check(status)
        return list(out), list(seconds)

    def step(self, token):
        result = ct.c_uint32()
        status = self.lib.qd_decoder_step(self.handle, token, ct.byref(result))
        if status:
            self.engine.failed = True
            self.check(status)
        return result.value

    def speculate(self, head, first, first_hidden, max_tokens, depth, batch_verify=False, overlap=True):
        """native_mtp.speculative_greedy (single-row or batched verification) in C.

        Returns the tokens, the stats dict and every draft guess. The head's
        offset follows the C loop.
        """
        hidden = np.ascontiguousarray(first_hidden, dtype=np.uint16).reshape(-1)
        if hidden.size != 8192:
            raise ValueError("MTP needs one four-stream residual")
        self.check(self.lib.qd_decoder_mtp(self.handle, depth, head.draft_vocab_limit, head.offset,
                                            int(batch_verify)))
        self.lib.qd_decoder_overlap(self.handle, int(overlap))
        overlapped = self.lib.qd_decoder_overlapped(self.handle)
        tokens = (ct.c_uint32 * max_tokens)()
        drafts = (ct.c_uint32 * max(1, max_tokens * depth))()
        stats = (ct.c_uint32 * 5)()
        status = self.lib.qd_decoder_speculate(
            self.handle, first, hidden.ctypes.data_as(ct.POINTER(ct.c_uint16)), max_tokens,
            tokens, drafts, stats)
        head.offset = self.lib.qd_decoder_head_offset(self.handle)
        # Verifications encoded while their drafts ran; not part of the stats
        # compared with the Python loop.
        self.overlapped = self.lib.qd_decoder_overlapped(self.handle) - overlapped
        if status:
            self.engine.failed = True
            self.check(status)
        proposed, accepted, calls, blocks, drafted = stats
        verifier = "experimental_batch" if batch_verify else "single_row"
        return list(tokens), {"verifier": verifier, "proposed": proposed,
                              "accepted": accepted, "target_calls": calls,
                              "verification_blocks": blocks,
                              "replayed_prefixes": 0}, list(drafts[:drafted])

    def variants(self):
        """(saved graph variants, evictions so far)."""
        return self.lib.qd_decoder_variants(self.handle), self.lib.qd_decoder_evictions(self.handle)

    def prewarm(self, depth=0, vocab_limit=0, batch_verify=False):
        """Encode the graphs a run will replay; returns (seconds, saved variants)."""
        from time import perf_counter
        start = perf_counter()
        self.check(self.lib.qd_decoder_prewarm(self.handle, depth, vocab_limit, int(batch_verify)))
        return perf_counter() - start, self.lib.qd_decoder_variants(self.handle)

    def finish(self):
        """Advance the Python session to the native position."""
        values = [ct.c_uint32() for _ in range(4)]
        self.lib.qd_decoder_state(self.handle, *(ct.byref(v) for v in values))
        position, bank, older, last = (v.value for v in values)
        e, ple = self.engine, self.ple
        e.serial += position - e.position
        e.position, e.bank = position, bank
        e.last_residual = e._storage(32)[3][bank]
        ple.position, ple.history = position, (older, last)
        gpu = self.lib.qd_decoder_gpu_seconds(self.handle) - self.gpu_start
        e.d.gpu_seconds += gpu
        return gpu

    PHASES = ("build", "patch", "setup", "encode", "commit", "gpu_start", "wake", "ple_wait")

    def phases(self):
        base = getattr(self, "phase_base", {})
        return {name: self.lib.qd_decoder_phase_seconds(self.handle, i) - base.get(name, 0.0)
                for i, name in enumerate(self.PHASES)}

    def close(self):
        if self.handle:
            self.lib.qd_decoder_free(self.handle)
            self.handle = None
