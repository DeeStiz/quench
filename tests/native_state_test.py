"""Decode state created by the C model against the Python runner's state.

Usage: python tests/native_state_test.py MODEL IDS_FILE [--tokens N] [--capacity C]

One decode model is bound to the Python runner's state buffers, as
tests/reference/reference_generate.py does. A second gets the same C-bound weights and
creates every state and I/O role itself (qd_model_own_state); it is driven
through the C API alone. Fresh, every role the Python model binds must exist
in the C model, at least as large and zero-filled like the Python state. Then,
for plain decoding and for MTP with single-row and batched verification, both
prefill the prompt in C and continue; the IDs, drafts, MTP stats, final
position, bank, PLE history and head offset, and every state buffer must
match bit for bit.
"""
import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_decode import (NativeDecoder, NativeModel, batch_state, head_state,  # noqa: E402
                           persistent_state, ple_tables)
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_mtp import NativeMTP  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

# (depth, batched verification); depth 0 decodes without the draft head.
CASES = ((0, False), (2, True), (3, False), (1, True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    a = p.parse_args()
    ids = [int(x) for x in a.ids.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]
    if len(ids) + a.tokens > min(65536, a.capacity):
        raise SystemExit("the request must stay below position 65,536 and the capacity")
    d = ForwardDevice(a.build / "stage_device.dylib", a.build / "stages.metallib")
    try:
        run(a, ids, d)
    finally:
        d.close()


class OwnedModel:
    """A decode model holding its own state, driven through the C API."""

    def __init__(self, d, engine, rows, limit):
        lib = self.lib = d.api
        kinds = [0 if k == "linear_attention" else 1 for k in engine.types]
        self.handle = lib.qd_model_new(engine.capacity, len(kinds), (ct.c_uint8 * len(kinds))(*kinds),
                                       min(engine.ple_layers))
        if not self.handle:
            raise RuntimeError("invalid native decode model")
        for bound, _ in d.native_weights.values():
            self.check(lib.qd_model_bind_weights(self.handle, bound))
        lib.qd_model_own_state(self.handle, 1)
        self.check(lib.qd_prepare(self.handle))
        self.capacity = engine.capacity
        self.rows, self.limit, self.eos = rows, limit, rows.eos

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.qd_error(self.handle).decode())

    def binding(self, name):
        handle = ct.c_uint32()
        self.check(self.lib.qd_binding(self.handle, name.encode(), ct.byref(handle)))
        return handle.value

    def generate(self, ids, chunks, depth, batch, tokens):
        lib = self.lib
        h = lib.qd_decoder_new(self.handle)
        if not h:
            raise RuntimeError("cannot create a decoder")

        def check(status):
            if status:
                raise RuntimeError(lib.qd_decoder_error(h).decode())
        try:
            check(lib.qd_decoder_ple(h, *ple_tables(self.rows)))
            if depth:
                check(lib.qd_decoder_mtp(h, depth, self.limit, 0, int(batch)))
            assert lib.qd_decoder_start(h, 2**32 - 1, 0, self.eos, self.eos)
            # With just one free position, a two-chunk prefill must reject
            # the entire range before the first chunk advances either bank.
            check(lib.qd_decoder_start(h, self.capacity - 1, 0, self.eos, self.eos))
            two = (ct.c_uint32 * 2)(1, 1)
            first = ct.c_uint32()
            assert lib.qd_decoder_prefill(h, two, 2, two, 2, ct.byref(first), None, None)
            assert b"capacity" in lib.qd_decoder_error(h)
            values = [ct.c_uint32() for _ in range(4)]
            lib.qd_decoder_state(h, *(ct.byref(v) for v in values))
            assert [v.value for v in values] == [self.capacity - 1, 0, self.eos, self.eos]
            check(lib.qd_decoder_start(h, 0, 0, self.eos, self.eos))
            hidden = np.zeros(8192, np.uint16)
            first = ct.c_uint32()
            check(lib.qd_decoder_prefill(
                h, (ct.c_uint32 * len(ids))(*ids), len(ids), (ct.c_uint32 * len(chunks))(*chunks),
                len(chunks), ct.byref(first), hidden.ctypes.data_as(ct.POINTER(ct.c_uint16)),
                (ct.c_double * len(chunks))()))
            out = (ct.c_uint32 * tokens)()
            drafts, stats = [], None
            if depth:
                check(lib.qd_decoder_mtp(h, depth, self.limit, lib.qd_decoder_head_offset(h), int(batch)))
                guesses = (ct.c_uint32 * (tokens * depth))()
                counts = (ct.c_uint32 * 5)()
                check(lib.qd_decoder_speculate(h, first.value, hidden.ctypes.data_as(ct.POINTER(ct.c_uint16)),
                                               tokens, out, guesses, counts))
                stats = list(counts[:4])
                drafts = list(guesses[:counts[4]])
            else:
                check(lib.qd_decoder_run(h, first.value, tokens, out, (ct.c_double * tokens)()))
            values = [ct.c_uint32() for _ in range(4)]
            lib.qd_decoder_state(h, *(ct.byref(v) for v in values))
            after = (*(v.value for v in values), lib.qd_decoder_head_offset(h) if depth else None)
            return [first.value, *out], drafts, stats, after
        finally:
            lib.qd_decoder_free(h)

    def close(self):
        if self.handle:
            self.lib.qd_model_free(self.handle)
            self.handle = None


def run(a, ids, d):
    handles = d.bind_backbone(a.model, a.build / "quench")
    weights = Weights(a.model)
    vocab = NativeVocabulary(d, handles)
    ple = NativePLE(d, weights, a.model)
    engine = NativeForward(d, weights, a.capacity, ple)
    head = NativeMTP(d, engine, vocab, a.model, a.capacity, draft_vocab_limit=32768)
    model = NativeModel(d, weights, engine, vocab, ple, head=head, batch=True, prefill=True)
    if not d.native_weights:
        raise SystemExit("needs the C weight binding (unset QUENCH_PYTHON_BIND)")
    owned = OwnedModel(d, engine, ple.rows, head.draft_vocab_limit)
    try:
        check(a, ids, d, weights, vocab, ple, engine, head, model, owned)
    finally:
        owned.close()
        model.close()


def check(a, ids, d, weights, vocab, ple, engine, head, model, owned):
    # Reject an invalid position before writing even the first op. A null
    # output and zero op slots distinguish this from a later capacity error
    # in the op buffer. None of these graphs should reach submission.
    lib, m = owned.lib, owned.handle
    for position in (a.capacity, 2**32 - 1):
        count = ct.c_uint32(1)
        out = (None, 0, ct.byref(count))
        for fn, args, why in (
            (lib.qd_build, (position, 0, *out), b"outside the decode graph"),
            (lib.qd_build_prefill, (position, 0, 2, 1, *out), b"outside the decode graph"),
            (lib.qd_build_verify_rows, (position, 0, 2, *out), b"outside the decode graph"),
            (lib.qd_build_restore, (position, 0, 2, *out), b"invalid verifier prefix"),
            (lib.qd_build_head, (position, 2, 0, 32768, *out, None), b"outside the decode graph"),
        ):
            assert fn(m, *args) and not count.value and why in lib.qd_error(m), fn.__name__

    weight_names = {name for name, _ in d.native_names()}
    roles = sorted(n for n in model.bound if n not in weight_names)
    # The graph's state: what the next step reads beyond its inputs.
    state = sorted({**persistent_state(engine, ple), **head_state(head),
                    **batch_state(d, engine, vocab, ple)})

    d.api.stage_length.argtypes = [ct.c_uint32]
    d.api.stage_length.restype = ct.c_size_t

    def read(handle):
        return d.read(handle, (d.sizes[handle],), np.uint8)

    def owned_view(name):
        handle = owned.binding(name)
        return np.ctypeslib.as_array(ct.cast(d.api.stage_data(handle), ct.POINTER(ct.c_uint8)),
                                     (d.api.stage_length(handle),))

    python_handles = set(d.sizes)
    for name in roles:
        theirs = model.bound[name]
        if owned.binding(name) in python_handles:
            raise AssertionError(f"{name}: the owned model reuses a Python buffer")
        data = owned_view(name)
        if data.any():
            raise AssertionError(f"{name}: created state is not zero")
        if name in state:
            if data.size != d.sizes[theirs]:
                raise AssertionError(f"{name}: {data.size} bytes created, Python holds {d.sizes[theirs]}")
            if read(theirs).any():
                raise AssertionError(f"{name}: fresh Python state is not zero")
    print(f"fresh: {len(roles)} roles created and zero; {len(state)} state buffers match Python's sizes")

    snapshot_names = [n for n in state if n in model.bound]
    initial = {n: read(model.bound[n]).copy() for n in snapshot_names}
    scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
               ple.position, ple.history, head.offset)

    def reset():
        for n in snapshot_names:
            d.view(model.bound[n], (d.sizes[model.bound[n]],), np.uint8)[:] = initial[n]
            owned_view(n)[:] = 0
        (engine.position, engine.bank, engine.serial, engine.last_residual,
         ple.position, ple.history, head.offset) = scalars

    chunks = [len(c) for c in prompt_chunks(ids, 8)]
    for depth, batch in CASES:
        label = f"depth {depth}{' batched' if batch else ''}" if depth else "plain decode"
        reset()
        decoder = NativeDecoder(model, engine, ple)
        try:
            first, hidden, _ = decoder.prefill(ids, chunks, head=head if depth else None, depth=depth,
                                               batch_verify=batch)
            if depth:
                tokens, stats, drafts = decoder.speculate(head, first, hidden, a.tokens, depth, batch)
                stats = [stats[k] for k in ("proposed", "accepted", "target_calls", "verification_blocks")]
            else:
                tokens, _ = decoder.run(first, a.tokens)
                stats, drafts = None, []
            decoder.finish()
        finally:
            decoder.close()
        expected = ([first, *tokens], drafts, stats,
                    (engine.position, engine.bank, *ple.history, head.offset if depth else None))
        got = owned.generate(ids, chunks, depth, batch, a.tokens)
        for what, x, y in zip(("IDs", "drafts", "stats", "position, bank, history, head offset"), got, expected):
            if x != y:
                raise AssertionError(f"{label}: {what} differ: C state {x}, Python state {y}")
        different = [n for n in snapshot_names
                     if not np.array_equal(owned_view(n), read(model.bound[n]))]
        if different:
            raise AssertionError(f"{label}: state differs: {different[:8]}")
        print(f"{label}: {len(ids)} prompt IDs, {a.tokens} tokens, stats {stats}; IDs, drafts and "
              f"{len(snapshot_names)} state buffers identical")


if __name__ == "__main__":
    main()
