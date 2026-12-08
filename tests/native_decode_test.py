"""Native one-row decode graph against the Python runner.

Usage: python tests/native_decode_test.py MODEL IDS_FILE [--tokens N] [--capacity C]

After a Python prefill, each Python decode token is compared op for op with
the C graph built for the same position and bank: kernel, params, groups and
width identical, bound buffers identical, scratch buffers one-to-one, barrier
plans identical. Then the state is restored and the same tokens are decoded
by submitting the C graph; IDs, logits and the final persistent state must
match the Python run bit for bit.

The test binds the C model to the Python runner's buffers and fills the PLE
rows and positions on the host side; the native decode loop replaces that.
"""
import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import native_stages  # noqa: E402
from native_forward import ForwardDevice, NativeForward  # noqa: E402
from native_ple import NativePLE  # noqa: E402
from native_stages import Weights, barrier_plan  # noqa: E402
from native_vocabulary import NativeVocabulary  # noqa: E402
from prompt_chunks import prompt_chunks  # noqa: E402

MAX_OPS = 2048


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", ct.c_uint32 * 15), ("params", ct.c_uint32 * 8),
                ("groups", ct.c_uint32 * 3), ("width", ct.c_uint32), ("count", ct.c_uint8)]


def api(lib):
    u, p = ct.c_uint32, ct.c_void_p
    lib.qd_model_new.argtypes = [u, u, ct.POINTER(ct.c_uint8), u]
    lib.qd_model_new.restype = p
    lib.qd_model_free.argtypes = [p]
    lib.qd_error.argtypes = [p]
    lib.qd_error.restype = ct.c_char_p
    lib.qd_bind.argtypes = [p, ct.c_char_p, u, ct.c_uint64]
    lib.qd_prepare.argtypes = [p]
    lib.qd_build.argtypes = [p, u, u, ct.POINTER(Op), u, ct.POINTER(u)]
    lib.qd_plan_ops.argtypes = [ct.POINTER(Op), u, ct.POINTER(ct.c_uint8)]
    lib.qd_submit.argtypes = [ct.POINTER(Op), u]
    lib.qd_submit.restype = ct.c_double


def check(lib, model, status, what):
    if status:
        raise RuntimeError(f"{what}: {lib.qd_error(model).decode()}")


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
    api(lib)
    handles = d.bind_backbone(a.model, a.build / "quench")
    weights = Weights(a.model)
    vocab = NativeVocabulary(d, handles)
    ple = NativePLE(d, weights, a.model)
    engine = NativeForward(d, weights, a.capacity, ple)
    d.reuse_decode_layers = False
    d.direct_outputs = True
    d.fuse_decode_experts = True
    if len(ids) + a.tokens > min(a.capacity, 1023):
        raise SystemExit("prompt and tokens must stay below 1,024 and the capacity")

    selected = []

    def select(hidden):
        selected.append(vocab.greedy(vocab.project(hidden, 1)))

    chunks = prompt_chunks(ids, 4, reserve_last=True)
    for i, chunk in enumerate(chunks):
        last = i == len(chunks) - 1
        engine.forward(chunk, vocab.embed(chunk), on_encoded=select if last else None)
    recorded.clear()
    first = selected[-1]

    # Persistent state the decode graph reads or writes.
    boundary, output, gate, residuals, mixed, positions = engine._storage(32)
    embed_ids, embedded = vocab.embedding_buffers[32, 4]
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

    def snapshot():
        return {name: d.read(h, (d.sizes[h],), np.uint8) for name, h in state.items()}

    saved = snapshot()
    saved_scalars = (engine.position, engine.bank, engine.serial, engine.last_residual,
                     ple.position, ple.history)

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

    # Bind the C model to the same buffers.
    kinds = [0 if k == "linear_attention" else 1 for k in engine.types]
    model = lib.qd_model_new(a.capacity, len(kinds), (ct.c_uint8 * len(kinds))(*kinds),
                             min(engine.ple_layers))
    if not model:
        raise RuntimeError("qd_model_new failed")
    try:
        bound = {}

        def bind(name, handle):
            check(lib, model, lib.qd_bind(model, name.encode(), handle, d.sizes[handle]), "bind")
            bound[name] = handle

        for name, handle in d.resident.items():
            bind(name, handle)
        for prefix in engine.attention:
            base = prefix + ".self_attn.indexer.index_qk_proj."
            for suffix in ("weight", "scales", "biases"):
                bind(f"{base}{suffix}[512:640]", d.upload(weights.tensor(base + suffix)[..., 512:640, :]))
        for name, handle in ple.params.items():
            full = "language_model.model.layers.1.ple." + name
            if full not in bound:
                bind(full, handle)
        packed = python_ops[0][[op[0] for op in python_ops[0]].index("ple_dequantize")][1][0]
        roles = {"dummy": d.dummy, "io.ids": embed_ids, "io.embedded": embedded, "io.positions": positions,
                 "io.boundary": boundary, "io.output": output, "io.gate": gate, "io.mixed": mixed,
                 "vocab.scores": vocab.scores, "vocab.winners": vocab.winners, "vocab.token": vocab.token,
                 "ple.packed": packed}
        for name, handle in {**roles, **state}.items():
            bind(name, handle)
        check(lib, model, lib.qd_prepare(model), "prepare")
        fixed = set(bound.values())

        # Structure: op for op, every Python decode token.
        ops = (Op * MAX_OPS)()
        count = ct.c_uint32()
        forward, backward = {}, {}
        updates = set()
        for t, ((position, bank), expected) in enumerate(zip(steps, python_ops)):
            check(lib, model, lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)), "build")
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
            check(lib, model, lib.qd_plan_ops(ops, len(built), plan), "plan")
            python_plan = barrier_plan([(k, list(b)) for k, b, *_ in expected], d.signatures)
            if [bool(x) for x in plan] != python_plan:
                raise AssertionError(f"token {t}: barrier plans differ")
            if any(k == "pool_index" for k, *_ in built):
                updates.add(t)
        # Outside the short-context regime the builder fails instead of building.
        refused = [(1023, 0), (0, 2)] + ([(a.capacity, 0)] if a.capacity < 1023 else [])
        for position, bank in refused:
            if not lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)):
                raise AssertionError(f"built position {position} bank {bank}")
        parities = {bank for _, bank in steps}
        print(f"structure: {a.tokens} tokens, {len(python_ops[0])}-op graphs identical; "
              f"banks {sorted(parities)}, index updates at tokens {sorted(updates)}")

        # Execution: restore the post-prefill state and decode with the C graph.
        for name, h in state.items():
            d.view(h, (d.sizes[h],), np.uint8)[:] = saved[name]
        (engine.position, engine.bank, engine.serial, engine.last_residual,
         ple.position, ple.history) = saved_scalars
        native_ids = [first]
        for t, (position, bank) in enumerate(steps):
            token = native_ids[-1]
            d.view(embed_ids, (1,), np.uint32)[0] = token
            d.view(positions, (1,), np.int32)[0] = position
            rows, ple.history = ple.rows.indices([token], ple.history)
            data = np.ascontiguousarray(ple.rows.gather(rows))
            ct.memmove(lib.stage_data(packed), data.ctypes.data, data.nbytes)
            check(lib, model, lib.qd_build(model, position, bank, ops, MAX_OPS, ct.byref(count)), "build")
            if not lib.qd_submit(ops, count.value) > 0:
                raise RuntimeError("native submission failed")
            native_ids.append(int(d.view(vocab.token, (1,), np.uint32)[0]))
            logits = d.read(vocab.scores, (vocab.size,), np.uint16)
            if not np.array_equal(logits, python_logits[t]):
                raise AssertionError(f"token {t}: logits differ")
        if native_ids != python_ids:
            raise AssertionError(f"IDs differ: C {native_ids}, Python {python_ids}")
        native_state = snapshot()
        different = [n for n in state if not np.array_equal(native_state[n], python_state[n])]
        if different:
            raise AssertionError(f"state differs: {different[:8]}")
        print(f"execution: {a.tokens} tokens, IDs {native_ids[1:]} and logits identical; "
              f"{len(state)} state buffers identical")
        print(json.dumps(dict(tokens=a.tokens, ops=len(python_ops[0]), banks=sorted(parities),
                              index_updates=sorted(updates))))
    finally:
        lib.qd_model_free(model)


if __name__ == "__main__":
    main()
