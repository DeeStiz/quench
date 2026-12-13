"""Native prefill graphs against NativeForward.forward.

Usage: python tests/native_prefill_test.py MODEL IDS_FILE [--capacity C] [--rows 1 2 ... 8] [--starts 24 133]
       [--large]

The prompt is repeated to at least 160 IDs and prefilled in Python up to each
start position. The default two are one where every chunk ends below 128
tokens and one past 128, so 5-8 row chunks take both short-attention plans;
starts such as 1016 and 2040 cover the masked plans from 1,024 keys. From
each start, and again one token later so both recurrent banks are covered,
every row count (1-8) is appended as a prefill chunk, with and without the
last row's greedy ID. The C graph from qd_build_prefill must match the Python submission op for
op (kernel, parameters, threadgroups, width, bound buffers, scratch buffers
one to one, barrier plan). Executing it from the same state must reproduce the
greedy ID, the new residual rows and every persistent state buffer bit for bit.

--large allows --rows up to 2,048 (qd_model_max_rows): the Python runner takes
tests/large_chunk_reference.py's large-chunk path, and every chunk size uses
one set of I/O buffers sized for the largest, which the model binds.
"""
import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_stages  # noqa: E402
from native_decode import NativeModel, Op, persistent_state  # noqa: E402
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights, barrier_plan  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

MAX_OPS = 2048


def check_binding_sizes(native, engine):
    """Shorten one real binding at a time. Never submit these graphs."""
    lib = native.lib
    kinds = [0 if k == "linear_attention" else 1 for k in engine.types]
    layers = f"{engine.model}.layers."
    linear = layers + f"{kinds.index(0)}.linear_attn."
    attn = layers + f"{kinds.index(1)}.self_attn."
    ple = layers + f"{min(engine.ple_layers)}.ple."
    required = {
        linear + "conv1d.weight": 8192 * 4 * 2,
        linear + "A_log": 32 * 2, linear + "dt_bias": 32 * 2,
        linear + "norm.weight": 128 * 2,
        attn + "q_norm.weight": 256 * 2, attn + "k_norm.weight": 256 * 2,
        ple + "conv1d.weight": 8192 * 4 * 2,
        ple + "ple_embedding.ngram_embedding.weight_scale": 2,
        **{ple + f"norm_{name}.weight": 8192 * 2 for name in ("key", "query", "conv")},
    }
    if engine.capacity >= 2052:
        for key in ("k", "q"):
            required[attn + f"indexer.{key}_layernorm.weight"] = 128 * 2
    bindings = dict(native.bound)
    for suffix in ("weight", "scales", "biases"):
        name = layers + "0.mlp.shared_expert.down_proj." + suffix
        bindings.setdefault(name + "@aligned", bindings[name])
        required[name + "@aligned"] = native.d.sizes[bindings[name]]

    for short, size in required.items():
        model = lib.qd_model_new(engine.capacity, len(kinds), (ct.c_uint8 * len(kinds))(*kinds),
                                 min(engine.ple_layers))
        assert model
        try:
            for name, handle in bindings.items():
                length = size - 1 if name == short else native.d.sizes[handle]
                assert not lib.qd_bind_weight(model, name.encode(), handle, length, 0), name
            assert lib.qd_prepare(model), short
            assert lib.qd_error(model).decode() == f"{short} holds {size - 1} bytes, needs {size}"
        finally:
            lib.qd_model_free(model)
    print(f"Rejected {len(required)} truncated graph bindings")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--rows", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--starts", type=int, nargs="+", default=[24, 133])
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--large", action="store_true", help="test chunks above 8 rows")
    a = p.parse_args()
    if any(not 1 <= r <= (2048 if a.large else 8) for r in a.rows):
        p.error("rows must be 1-8, or 1-2,048 with --large")
    if a.large:
        sys.path.insert(0, str(ROOT / "tests"))
        import large_chunk_reference as large
        import native_ple
        NativeForward.max_chunk = large.LIMIT
        native_ple.NativePLE._project = large.ple_project
        native_ple.NativePLE.encode = large.ple_encode
    ids = [int(x) for x in a.ids.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]
    while len(ids) < max(160, max(a.starts) + max(a.rows) + 10):
        ids = ids + ids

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
    need = max(150, max(a.starts) + max(a.rows) + 1)
    if min(a.capacity, 65536) < need:
        raise SystemExit(f"the capacity must leave positions up to {need}")

    # Up to eight rows (or the largest --rows) of 16 packed n-gram rows.
    packed = d.persistent_alloc(max(8, *a.rows) * 16 * 80)
    # Above 8 rows every chunk size shares one set of I/O buffers
    # (native_decode.share_storage).
    native = NativeModel(d, weights, engine, vocab, ple, packed=packed, rows=max(8, *a.rows))
    model = native.handle
    lib.qd_build_prefill.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_int,
                                     ct.POINTER(Op), ct.c_uint32, ct.POINTER(ct.c_uint32)]
    # The 8-row shared expert down projection reads aligned copies.
    for i in range(len(engine.types)):
        base = f"{engine.model}.layers.{i}.mlp.shared_expert.down_proj."
        for suffix in ("weight", "scales", "biases"):
            handle = native.bound[base + suffix]
            aligned = d.aligned_weight(handle)
            if aligned != handle:
                native.bind(base + suffix + "@aligned", aligned)
    native.check(lib.qd_prepare(model), "prepare")
    check_binding_sizes(native, engine)
    state = persistent_state(engine, ple)
    residuals = engine._storage(32)[3]
    fixed = set(native.bound.values()) - {native.packed}
    ops = (Op * MAX_OPS)()
    count = ct.c_uint32()

    def snapshot(names):
        return {n: d.read(h, (d.sizes[h],), np.uint8) for n, h in names.items()}

    def compare_ops(label, built, expected):
        if len(built) != len(expected):
            names = lambda ops: [k for k, *_ in ops]  # noqa: E731
            first = next((i for i, (x, y) in enumerate(zip(names(built), names(expected))) if x != y), None)
            raise AssertionError(f"{label}: {len(built)} ops, Python {len(expected)}; first kernel difference "
                                 f"at {first}: C {built[first][0] if first is not None else None}, "
                                 f"Python {expected[first][0] if first is not None else None}")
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

    def python_chunk(tokens, logits):
        selected = []

        def select(hidden):
            selected.append(vocab.greedy(vocab.project(hidden, len(tokens))))

        engine.forward(tokens, vocab.embed(tokens), on_encoded=select if logits else None)
        return selected[0] if logits else None

    def advance(target):
        while engine.position < target:
            chunk = ids[engine.position:min(target, engine.position + 8)]
            python_chunk(chunk, False)

    cases = 0
    for start in a.starts:
        advance(start)
        for extra in range(2):
            if extra:
                # One more token moves the trunk to the other bank.
                python_chunk([ids[engine.position]], False)
            recorded.clear()
            base = snapshot(state)
            base_scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
                            ple.position, ple.history)

            def reset():
                for n, h in state.items():
                    d.view(h, (d.sizes[h],), np.uint8)[:] = base[n]
                (engine.position, engine.bank, engine.serial, engine.last_residual,
                 ple.position, ple.history) = base_scalars

            position, bank = base_scalars[0], base_scalars[1]
            for rows in a.rows:
                tokens = ids[position:position + rows]
                for logits in (0, 1):
                    label = f"position {position} bank {bank} rows {rows}{' logits' if logits else ''}"
                    reset()
                    recorded.clear()
                    token = python_chunk(tokens, logits)
                    python_ops = list(recorded)
                    recorded.clear()
                    python_rows = d.read(residuals[1 - bank], (rows, 8192), np.uint16)
                    python_state = snapshot(state)

                    native.check(lib.qd_build_prefill(model, position, bank, rows, logits, ops, MAX_OPS,
                                                      ct.byref(count)), "prefill")
                    compare_ops(label, built_ops(), python_ops)
                    reset()
                    d.view(native.bound["io.ids"], (rows,), np.uint32)[:] = tokens
                    d.view(native.bound["io.positions"], (rows,), np.int32)[:] = np.arange(position, position + rows)
                    row_ids, _ = ple.rows.indices(tokens, ple.history)
                    data = np.ascontiguousarray(ple.rows.gather(row_ids))
                    ct.memmove(lib.stage_data(native.packed), data.ctypes.data, data.nbytes)
                    if not lib.qd_submit(ops, count.value) > 0:
                        raise RuntimeError(f"{label}: native submission failed")
                    if logits:
                        c_token = int(d.view(vocab.token, (1,), np.uint32)[0])
                        if c_token != token:
                            raise AssertionError(f"{label}: token C {c_token}, Python {token}")
                    if not np.array_equal(d.read(residuals[1 - bank], (rows, 8192), np.uint16), python_rows):
                        raise AssertionError(f"{label}: residual rows differ")
                    current = snapshot(state)
                    different = [n for n in state if not np.array_equal(current[n], python_state[n])]
                    if different:
                        raise AssertionError(f"{label}: state differs: {different[:8]}")
                    cases += 1
                    updates = position // 4 != (position + rows) // 4
                    print(f"{label}{' index update' if updates else ''}: {len(python_ops)} ops"
                          f"{f', token {token}' if logits else ''}, state identical")
            reset()
    native.close()
    print(f"{cases} cases matched")


if __name__ == "__main__":
    main()
