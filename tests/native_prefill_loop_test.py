"""The native prefill loop against Python prefill and NativeMTP.prime.

Usage: python tests/native_prefill_loop_test.py MODEL IDS_FILE [--length N] [--capacity C]

The prompt is repeated to --length IDs (default 160, so chunks reach both
short-attention plans). For several chunk schedules, Python prefills it as
tests/reference/reference_generate.py does: NativeForward.forward per chunk, then, with
the draft head, NativeMTP.prime with each chunk's residual rows and the prompt
IDs after them. From the same initial state, qd_decoder_prefill must produce
the same next ID, last residual row, position, bank, PLE history and head
offset, and every trunk and head state buffer bit for bit. Each schedule runs
with the head and without it.
"""
import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_decode import NativeDecoder, NativeModel, head_state, persistent_state  # noqa: E402
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_mtp import NativeMTP  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

SCHEDULES = ((8, True), (8, False), (4, False), (3, True), (5, False), (7, False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--length", type=int, default=160)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    a = p.parse_args()
    ids = [int(x) for x in a.ids.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]
    while len(ids) < a.length:
        ids = ids + ids
    ids = ids[:a.length]
    if a.length > min(65536, a.capacity):
        raise SystemExit("the prompt must stay below position 65,536 and the capacity")
    d = ForwardDevice(a.build / "stage_device.dylib", a.build / "stages.metallib")
    try:
        run(a, ids, d)
    finally:
        d.close()


def run(a, ids, d):
    handles = d.bind_backbone(a.model, a.build / "quench")
    weights = Weights(a.model)
    vocab = NativeVocabulary(d, handles)
    ple = NativePLE(d, weights, a.model)
    engine = NativeForward(d, weights, a.capacity, ple)
    head = NativeMTP(d, engine, vocab, a.model, a.capacity)
    models = {"head": NativeModel(d, weights, engine, vocab, ple, head=head, prefill=True),
              "plain": NativeModel(d, weights, engine, vocab, ple, prefill=True)}
    decoders = {k: NativeDecoder(m, engine, ple) for k, m in models.items()}
    state = {**persistent_state(engine, ple), **head_state(head)}

    def snapshot():
        return {n: d.read(h, (d.sizes[h],), np.uint8) for n, h in state.items()}

    initial = snapshot()
    scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
               ple.position, ple.history, head.offset)

    def reset():
        for n, h in state.items():
            d.view(h, (d.sizes[h],), np.uint8)[:] = initial[n]
        (engine.position, engine.bank, engine.serial, engine.last_residual,
         ple.position, ple.history, head.offset) = scalars

    def python_prefill(chunks, primed):
        offset, hidden, rows = 0, None, 0
        for i, tokens in enumerate(chunks):
            rows = len(tokens)
            last = i + 1 == len(chunks)
            selected = []

            def select(h):
                selected.append(vocab.greedy(vocab.project(h, rows)))

            hidden = engine.forward(tokens, vocab.embed(tokens),
                                    on_encoded=select if last and not primed else None)
            residual = d.read(engine.last_residual, (rows, 8192), "uint16")
            if primed:
                following = ids[offset + 1:offset + 1 + rows]
                head.prime(residual[:len(following)], following)
            offset += rows
        token = selected[0] if selected else vocab.greedy(vocab.project(hidden, rows))
        return token, residual[-1].copy()

    d.api.stage_constant_slots.argtypes = [ct.c_int]
    d.api.stage_constant_slots.restype = ct.c_uint64
    slots = d.api.stage_constant_slots
    cases = 0
    for chunk, reserve in SCHEDULES:
        chunks = prompt_chunks(ids, chunk, reserve_last=reserve)
        sizes = [len(c) for c in chunks]
        for kind in ("head", "plain"):
            primed = kind == "head"
            label = f"chunk {chunk}{' reserve last' if reserve else ''} {kind}"
            reset()
            token, hidden = python_prefill(chunks, primed)
            expected = snapshot()
            after = (engine.position, engine.bank, ple.history, head.offset)

            reset()
            c_token, c_hidden, seconds = decoders[kind].prefill(
                ids, sizes, head=head if primed else None, depth=2)
            if c_token != token:
                raise AssertionError(f"{label}: next ID C {c_token}, Python {token}")
            if not np.array_equal(c_hidden, hidden):
                raise AssertionError(f"{label}: last residual rows differ")
            c_after = (engine.position, engine.bank, ple.history, head.offset)
            if c_after != after:
                raise AssertionError(f"{label}: C ended at {c_after}, Python at {after}")
            current = snapshot()
            different = [n for n in state if not np.array_equal(current[n], expected[n])]
            if different:
                raise AssertionError(f"{label}: state differs: {different[:8]}")
            cases += 1
            print(f"{label}: {len(ids)} IDs in {len(sizes)} chunks, next ID {token}, "
                  f"head offset {head.offset}, {len(state)} state buffers identical "
                  f"({sum(seconds) * 1e3:.1f} ms in C; variants, evictions {decoders[kind].variants()}; "
                  f"parameter slots live, made {slots(1)}, {slots(0)})")
    for decoder in decoders.values():
        decoder.close()
    for model in models.values():
        model.close()
    print(f"{cases} prefill runs matched")


if __name__ == "__main__":
    main()
