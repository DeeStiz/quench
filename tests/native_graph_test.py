"""Check the native decode graph helpers against the Python runner.

Usage: python tests/native_graph_test.py build/stage_device.dylib [CAPTURE.json]
A capture comes from tools/capture_decode_graph.py.
"""
import ctypes as ct
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice  # noqa: E402
from native_stages import barrier_plan, kernel_signatures, lookup  # noqa: E402


PREFILL = ("affine_short_", "affine_staged_", "attention_bf16_", "clear_counts",
           "expert_offsets", "moe_scatter", "pack_tokens", "sum_partitions", "swiglu")


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


def native(lib):
    lib.qd_lookup.argtypes = [ct.c_char_p]
    lib.qd_lookup.restype = ct.POINTER(Signature)
    lib.qd_signature_at.argtypes = [ct.c_uint32]
    lib.qd_signature_at.restype = ct.POINTER(Signature)
    lib.qd_barrier_plan.argtypes = [ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_uint32),
                                    ct.POINTER(ct.c_uint32), ct.c_uint32, ct.c_uint32,
                                    ct.POINTER(ct.c_uint8)]
    lib.qd_barrier_plan.restype = ct.c_int

    def plan(ops):
        names = (ct.c_char_p * len(ops))(*(k.encode() for k, _ in ops))
        flat = [b for _, bs in ops for b in bs]
        offsets = [0]
        for _, bs in ops:
            offsets.append(offsets[-1] + len(bs))
        out = (ct.c_uint8 * len(ops))()
        limit = max(flat, default=0) + 1
        if lib.qd_barrier_plan(names, (ct.c_uint32 * len(flat))(*flat),
                               (ct.c_uint32 * len(offsets))(*offsets), len(ops), limit, out):
            raise RuntimeError("native barrier plan failed")
        return [bool(x) for x in out]
    return plan


def main():
    lib = ct.CDLL(sys.argv[1])
    plan = native(lib)
    parsed = kernel_signatures()
    table = []
    while lib.qd_signature_at(len(table)):
        table.append(lib.qd_signature_at(len(table)).contents.name.decode())
    for name in table:
        ptr = lib.qd_lookup(name.encode())
        sig = lookup(parsed, name)
        writes = {s for s in range(16) if ptr.contents.writes >> s & 1}
        assert sig is not None and (ptr.contents.count, writes) == (sig[0], set(sig[1])), name
        byte_reads = {s for s in range(16) if ptr.contents.byte_reads >> s & 1}
        assert byte_reads == set(ForwardDevice._byte_reader_slots.get(name, ())), name
    assert len(table) == len(set(table)) and not lib.qd_lookup(b"no_such_kernel")

    # The builder refuses to build before its bindings are resolved.
    lib.qd_model_new.argtypes = [ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_uint8), ct.c_uint32]
    lib.qd_model_new.restype = ct.c_void_p
    lib.qd_model_free.argtypes = [ct.c_void_p]
    lib.qd_build.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_uint32,
                             ct.POINTER(ct.c_uint32)]
    kinds = (ct.c_uint8 * 2)(0, 1)
    assert not lib.qd_model_new(0, 2, kinds, 1) and not lib.qd_model_new(16, 2, kinds, 2)
    assert not lib.qd_model_new(1048577, 2, kinds, 1)
    largest = lib.qd_model_new(1048576, 2, kinds, 1)
    assert largest
    lib.qd_model_free(largest)
    lib.qd_prepare.argtypes = [ct.c_void_p]
    lib.qd_error.argtypes = [ct.c_void_p]
    lib.qd_error.restype = ct.c_char_p
    lib.qd_bind.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint32, ct.c_uint64]
    model = lib.qd_model_new(16, 2, kinds, 1)
    # The missing optional head and verification buffers used to erase
    # both errors and mark an empty graph as prepared.
    norm = b"language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"
    assert lib.qd_prepare(model) and lib.qd_error(model) == b"missing binding " + norm
    assert not lib.qd_bind(model, norm, 1, 2)
    assert lib.qd_prepare(model) and lib.qd_error(model) == norm + b" holds 2 bytes, needs 16384"
    count = ct.c_uint32(7)
    assert lib.qd_build(model, 0, 0, None, 0, ct.byref(count)) and count.value == 0
    lib.qd_model_free(model)

    rng = random.Random(11)
    kinds = [(k, lookup(parsed, k)[0]) for k in table] + [("unknown_kernel", 3)]
    for _ in range(300):
        ops = [(k, [rng.randrange(12) for _ in range(n)])
               for k, n in (rng.choice(kinds) for _ in range(rng.randrange(1, 40)))]
        assert plan(ops) == barrier_plan(ops, parsed), ops

    if len(sys.argv) > 2:
        records = json.loads(Path(sys.argv[2]).read_text())["records"]
        checked = skipped = 0
        for record in records:
            graph = [(k, list(bs)) for k, bs in record["graph"]]
            if not graph or record["plan"] is None:
                continue
            # The C table covers decode kernels only; prefill graphs are skipped.
            if any(k == "route" or k.startswith(PREFILL) for k, _ in graph):
                skipped += 1
                continue
            missing = {k for k, _ in graph if not lib.qd_lookup(k.encode())}
            assert not missing, f"decode kernels missing from the C table: {sorted(missing)}"
            assert plan(graph) == [bool(x) for x in record["plan"]]
            checked += 1
        assert checked
        print(f"native barrier plan matched {checked} captured decode submissions "
              f"({skipped} prefill submissions skipped)")
    print(f"native signatures matched {len(table)} kernels; 300 random graphs planned identically")


if __name__ == "__main__":
    main()
