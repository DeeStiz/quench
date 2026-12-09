"""Native one-row decode graph against the Python runner.

Usage: python tests/native_decode_test.py MODEL IDS_FILE [--tokens N] [--capacity C]

After a Python prefill, each Python decode token is compared op for op with
the C graph built for the same position and bank: kernel, params, groups and
width identical, bound buffers identical, scratch buffers one-to-one, barrier
plans identical. Then the state is restored and the same tokens are decoded
by submitting the C graph, with PLE rows read on the host side, and again by
the native C decode loop. Each time IDs, logits and the final persistent
state must match the Python run bit for bit.
"""
import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_stages  # noqa: E402
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights, barrier_plan  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from native_decode import NativeDecoder, NativeModel, Op, persistent_state  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

MAX_OPS = 2048


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    a = p.parse_args()
    ids = [int(x) for x in a.ids.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]

    recorded = []
    original_op = native_stages.Device.op

    def record(self, kernel, buffers, params, groups, width=32):
        recorded.append((kernel, tuple(int(b) for b in buffers), tuple(int(x) for x in params),
                         tuple(int(g) for g in groups), int(width)))
        return original_op(self, kernel, buffers, params, groups, width)

    native_stages.Device.op = record
    original_fop = ForwardDevice.op

    def uncached(self, *args, **kwargs):
        self.cache_operations = False
        return original_fop(self, *args, **kwargs)

    ForwardDevice.op = uncached

    d = ForwardDevice(a.build / "stage_device.dylib", a.build / "stages.metallib")
    try:
        run(a, ids, d, recorded)
    finally:
        d.close()


def run(a, ids, d, recorded):
    lib = d.api
    handles = d.bind_backbone(a.model, a.build / "quench")
    weights = Weights(a.model)
    vocab = NativeVocabulary(d, handles)
    ple = NativePLE(d, weights, a.model)
    engine = NativeForward(d, weights, a.capacity, ple)
    d.reuse_decode_layers = False
    d.direct_outputs = True
    d.fuse_decode_experts = True
    if len(ids) + a.tokens > min(a.capacity, 65536):
        raise SystemExit("prompt and tokens must stay below 65,536 and the capacity")

    selected = []

    def select(hidden):
        selected.append(vocab.greedy(vocab.project(hidden, 1)))

    chunks = prompt_chunks(ids, 4, reserve_last=True)
    for i, chunk in enumerate(chunks):
        last = i == len(chunks) - 1
        engine.forward(chunk, vocab.embed(chunk), on_encoded=select if last else None)
    recorded.clear()
    first = selected[-1]

    state = persistent_state(engine, ple)

    def snapshot():
        return {name: d.read(h, (d.sizes[h],), np.uint8) for name, h in state.items()}

    saved = snapshot()
    saved_scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
                     ple.position, ple.history)

    def restore():
        for name, h in state.items():
            d.view(h, (d.sizes[h],), np.uint8)[:] = saved[name]
        (engine.position, engine.bank, engine.serial, engine.last_residual,
         ple.position, ple.history) = saved_scalars

    # Python decode, recording each token's ops, ID and logits.
    python_ops, python_ids, python_logits, steps = [], [first], [], []
    for _ in range(a.tokens):
        steps.append((engine.position, engine.bank))
        token = python_ids[-1]
        selected.clear()
        engine.forward([token], vocab.embed([token]), on_encoded=select)
        python_ops.append(list(recorded))
        recorded.clear()
        python_ids.append(selected[-1])
        python_logits.append(d.read(vocab.scores, (vocab.size,), np.uint16))
    python_state = snapshot()

    def compare(label, ids_, logits):
        for t, row in enumerate(logits):
            if not np.array_equal(row, python_logits[t]):
                raise AssertionError(f"{label}: token {t} logits differ")
        if ids_ != python_ids:
            raise AssertionError(f"{label}: IDs differ: C {ids_}, Python {python_ids}")
        current = snapshot()
        different = [n for n in state if not np.array_equal(current[n], python_state[n])]
        if different:
            raise AssertionError(f"{label}: state differs: {different[:8]}")

    # Bind the C model to the same buffers, including the Python PLE row upload.
    packed = python_ops[0][[op[0] for op in python_ops[0]].index("ple_dequantize")][1][0]
    native = NativeModel(d, weights, engine, vocab, ple, packed=packed)
    model = native.handle
    decoder = None
    try:
        fixed = set(native.bound.values())
        embed_ids, positions = native.bound["io.ids"], native.bound["io.positions"]

        # Structure: op for op, every Python decode token.
        ops = (Op * MAX_OPS)()
        count = ct.c_uint32()
        forward, backward = {}, {}
        updates = set()
        for t, ((position, bank), expected) in enumerate(zip(steps, python_ops)):
            native.check(lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)), "build")
            built = [(ops[i].kernel.decode(), tuple(ops[i].buffers[:ops[i].count]), tuple(ops[i].params),
                      tuple(ops[i].groups), ops[i].width) for i in range(count.value)]
            if len(built) != len(expected):
                raise AssertionError(f"token {t}: {len(built)} ops, Python {len(expected)}")
            for i, (c, py) in enumerate(zip(built, expected)):
                params = py[2] + (0,) * (8 - len(py[2]))
                if c[0] != py[0] or c[2] != params or c[3] != py[3] or c[4] != py[4] or len(c[1]) != len(py[1]):
                    raise AssertionError(f"token {t} op {i}: C {c[0]} {c[2]} {c[3]} {c[4]}, "
                                         f"Python {py[0]} {params} {py[3]} {py[4]}")
                for slot, (ch, ph) in enumerate(zip(c[1], py[1])):
                    if ph in fixed or ch in fixed:
                        ok = ch == ph
                    else:
                        ok = forward.setdefault(ph, ch) == ch and backward.setdefault(ch, ph) == ph
                    if not ok:
                        raise AssertionError(f"token {t} op {i} {c[0]} slot {slot}: C buffer {ch}, Python {ph}")
            plan = (ct.c_uint8 * len(built))()
            native.check(lib.qd_plan_ops(ops, len(built), plan), "plan")
            python_plan = barrier_plan([(k, list(b)) for k, b, *_ in expected], d.signatures)
            if [bool(x) for x in plan] != python_plan:
                raise AssertionError(f"token {t}: barrier plans differ")
            if any(k == "pool_index" for k, *_ in built):
                updates.add(t)
        # Outside the short-context regime the builder fails instead of building.
        refused = [(65536, 0), (0, 2)] + ([(a.capacity, 0)] if a.capacity < 65536 else [])
        for position, bank in refused:
            if not lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)):
                raise AssertionError(f"built position {position} bank {bank}")
        parities = {bank for _, bank in steps}
        print(f"structure: {a.tokens} tokens, {len(python_ops[0])}-op graphs identical; "
              f"banks {sorted(parities)}, index updates at tokens {sorted(updates)}")

        # Execution: C graphs submitted one by one, PLE rows read by Python.
        restore()
        native_ids, logits = [first], []
        for position, bank in steps:
            token = native_ids[-1]
            d.view(embed_ids, (1,), np.uint32)[0] = token
            d.view(positions, (1,), np.int32)[0] = position
            rows, ple.history = ple.rows.indices([token], ple.history)
            data = np.ascontiguousarray(ple.rows.gather(rows))
            ct.memmove(lib.stage_data(packed), data.ctypes.data, data.nbytes)
            native.check(lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)), "build")
            if not lib.qd_submit(ops, count.value) > 0:
                raise RuntimeError("native submission failed")
            native_ids.append(int(d.view(vocab.token, (1,), np.uint32)[0]))
            logits.append(d.read(vocab.scores, (vocab.size,), np.uint16))
        compare("submit", native_ids, logits)
        print(f"submit: {a.tokens} tokens, IDs {native_ids[1:]}, logits and {len(state)} state buffers identical")

        # The native loop: PLE rows, patched graph replay and argmax in C.
        restore()
        decoder = NativeDecoder(native, engine, ple)
        # Graphs encoded at other positions are then patched for this run.
        decoder.prewarm()
        decoder.start()
        loop_ids, logits = [first], []
        for _ in steps:
            loop_ids.append(decoder.step(loop_ids[-1]))
            logits.append(d.read(vocab.scores, (vocab.size,), np.uint16))
        decoder.finish()
        compare("loop", loop_ids, logits)
        if (engine.position, ple.history) != (steps[-1][0] + 1, tuple(python_ids[-3:-1])):
            raise AssertionError("loop: session state not advanced")
        print(f"loop: {a.tokens} tokens, IDs, logits and state identical")

        # The runner's entry point: every step in one C call.
        restore()
        decoder.start()
        run_ids, _ = decoder.run(first, a.tokens)
        decoder.finish()
        compare("run", [first] + run_ids, [])  # IDs and state
        if not np.array_equal(d.read(vocab.scores, (vocab.size,), np.uint16), python_logits[-1]):
            raise AssertionError("run: final logits differ")
        print(f"run: {a.tokens} tokens in one call, IDs, final logits and state identical")
        print(json.dumps(dict(tokens=a.tokens, ops=len(python_ops[0]), banks=sorted(parities),
                              index_updates=sorted(updates))))
    finally:
        if decoder is not None:
            decoder.close()
        native.close()

if __name__ == "__main__":
    main()
