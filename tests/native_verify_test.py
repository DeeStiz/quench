"""Native batched-verification graphs against NativeTarget.verify and restore_prefix.

Usage: python tests/native_verify_test.py MODEL IDS_FILE [--capacity C]

From two starting states (after prefill, and one decode step later, so both
recurrent banks are covered), each case verifies 2 through 8 rows and keeps a
prefix of 1 to all of them, restoring the rest as speculative_greedy does on a
rejected draft. The C verify and restore graphs must match the Python
submissions op for op (kernel, parameters, threadgroups, width, bound buffers,
scratch buffers one to one, barrier plan). Executing the C graphs from the same
state must reproduce every row's greedy ID and residual, the accepted residual,
the trunk's persistent state and the per-row recurrent snapshots bit for bit.
"""
import argparse
import ctypes as ct
import difflib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_stages  # noqa: E402
from native_decode import NativeModel, Op, persistent_state  # noqa: E402
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_mtp import NativeMTP, NativeTarget  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights, barrier_plan  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

MAX_OPS = 2048


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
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
    head = NativeMTP(d, engine, vocab, a.model, a.capacity)
    d.reuse_decode_layers = False
    d.direct_outputs = True
    d.fuse_decode_experts = True
    if len(ids) + 8 > min(a.capacity, 65536):
        raise SystemExit("the prompt must leave eight positions below 65,536 and the capacity")
    for chunk in prompt_chunks(ids, 8, reserve_last=True):
        engine.forward(chunk, vocab.embed(chunk))
    recorded.clear()

    native = NativeModel(d, weights, engine, vocab, ple, head=head, batch=True)
    model = native.handle
    target = NativeTarget(engine, vocab)
    state = {**persistent_state(engine, ple),
             **{k: v for k, v in native.bound.items() if k.endswith("_snapshots")}}
    outputs = {"io.accepted_residual": engine.accepted_residual}
    residuals = engine._storage(32)[3]
    fixed = set(native.bound.values()) - {native.packed}
    ops = (Op * MAX_OPS)()
    count = ct.c_uint32()

    def snapshot(names):
        return {n: d.read(h, (d.sizes[h],), np.uint8) for n, h in names.items()}

    def compare_ops(label, built, expected):
        if len(built) != len(expected):
            for line in list(difflib.unified_diff([c[0] for c in built], [p[0] for p in expected], lineterm="", n=2))[:40]:
                print(line)
            raise AssertionError(f"{label}: {len(built)} ops, Python {len(expected)}")
        forward, backward = {}, {}
        for i, (c, py) in enumerate(zip(built, expected)):
            params = py[2] + (0,) * (8 - len(py[2]))
            if c[0] != py[0] or c[2] != params or c[3] != py[3] or c[4] != py[4] or len(c[1]) != len(py[1]):
                raise AssertionError(f"{label} op {i}: C {c[0]} {c[2]} {c[3]} {c[4]}, "
                                     f"Python {py[0]} {params} {py[3]} {py[4]}")
            for slot, (ch, ph) in enumerate(zip(c[1], py[1])):
                if ph in fixed or ch in fixed:
                    ok = ch == ph
                else:
                    ok = forward.setdefault(ph, ch) == ch and backward.setdefault(ch, ph) == ph
                if not ok:
                    raise AssertionError(f"{label} op {i} {c[0]} slot {slot}: C buffer {ch}, Python {ph}")
        plan = (ct.c_uint8 * len(built))()
        native.check(lib.qd_plan_ops(ops, len(built), plan), "plan")
        if [bool(x) for x in plan] != barrier_plan([(k, list(b)) for k, b, *_ in expected], d.signatures):
            raise AssertionError(f"{label}: barrier plans differ")

    def built_ops():
        return [(ops[i].kernel.decode(), tuple(ops[i].buffers[:ops[i].count]), tuple(ops[i].params),
                 tuple(ops[i].groups), ops[i].width) for i in range(count.value)]

    def submit(label):
        if not lib.qd_submit(ops, count.value) > 0:
            raise RuntimeError(f"{label}: native submission failed")

    cases = 0
    for start in range(2):
        if start:
            # One more token moves the trunk to the other bank and position.
            target.verify([ids[-1]])
            recorded.clear()
        base = snapshot(state)
        base_scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
                        ple.position, ple.history)

        def reset():
            for n, h in state.items():
                d.view(h, (d.sizes[h],), np.uint8)[:] = base[n]
            (engine.position, engine.bank, engine.serial, engine.last_residual,
             ple.position, ple.history) = base_scalars

        for rows in range(2, 9):
            inputs = [ids[(start + rows * 7 + j * 5) % len(ids)] for j in range(rows)]
            for keep in range(1, rows + 1):
                label = f"start {start} rows {rows} keep {keep}"
                position, bank = base_scalars[0], base_scalars[1]
                # Python: verify, then keep a prefix as speculative_greedy does.
                reset()
                snap = engine.checkpoint()
                verified = target.verify(inputs)
                python_verify = list(recorded)
                recorded.clear()
                python_rows = d.read(residuals[1 - bank], (rows, 8192), np.uint16)
                python_restore = []
                if keep < rows:
                    engine.restore_prefix(snap, inputs, keep)
                    python_restore = list(recorded)
                    recorded.clear()
                python_state = snapshot({**state, **outputs})
                python_after = (engine.position, engine.bank, ple.history)

                # C: the same graphs, structurally and then executed.
                native.check(lib.qd_build_verify_rows(model, position, bank, rows, ops, MAX_OPS,
                                                      ct.byref(count)), "verify")
                compare_ops(label + " verify", built_ops(), python_verify)
                reset()
                conv_state = d.read(ple.conv_state, (9, 8192), np.uint16)
                d.view(native.bound["io.ids"], (rows,), np.uint32)[:] = inputs
                d.view(native.bound["io.positions"], (rows,), np.int32)[:] = np.arange(position, position + rows)
                rows_ids, history = ple.rows.indices(inputs, ple.history)
                data = np.ascontiguousarray(ple.rows.gather(rows_ids))
                ct.memmove(lib.stage_data(native.packed), data.ctypes.data, data.nbytes)
                submit(label + " verify")
                tokens = [int(d.view(vocab.row_tokens[j], (1,), np.uint32)[0]) for j in range(rows)]
                if tokens != [int(t) for t, _ in verified]:
                    raise AssertionError(f"{label}: tokens C {tokens}, Python {[t for t, _ in verified]}")
                if not np.array_equal(d.read(residuals[1 - bank], (rows, 8192), np.uint16), python_rows):
                    raise AssertionError(f"{label}: residual rows differ")
                if keep < rows:
                    native.check(lib.qd_build_restore(model, position, 1 - bank, keep, ops, MAX_OPS,
                                                      ct.byref(count)), "restore")
                    compare_ops(label + " restore", built_ops(), python_restore)
                    d.view(ple.conv_state, (9, 8192), np.uint16)[:] = conv_state
                    submit(label + " restore")
                    _, history = ple.rows.indices(inputs[:keep], base_scalars[5])
                current = snapshot({**state, **outputs})
                names = state if keep == rows else {**state, **outputs}
                different = [n for n in names if not np.array_equal(current[n], python_state[n])]
                if different:
                    raise AssertionError(f"{label}: state differs: {different[:8]}")
                if python_after != (position + keep, 1 - bank, history):
                    raise AssertionError(f"{label}: Python ended at {python_after}, "
                                         f"expected {(position + keep, 1 - bank, history)}")
                cases += 1
                updates = position // 4 != (position + rows) // 4
                print(f"{label}: position {position} bank {bank}{' index update' if updates else ''}; "
                      f"{len(python_verify)}+{len(python_restore)} ops, tokens {tokens}, state identical")
    native.close()
    print(f"{cases} cases matched")


if __name__ == "__main__":
    main()
