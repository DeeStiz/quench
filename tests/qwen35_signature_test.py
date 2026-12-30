"""Check the q35_* signature tables against the shaders: src/layer_ops.c
against src/layer_ops.metal and src/step_ops.c against src/step_ops.metal.

Usage: python tests/qwen35_signature_test.py build/stage_device.dylib

For every kernel in the .metal source: the table entry exists, its slot count is
the number of `device` buffer arguments and its writable mask is exactly the
non-const ones; the table has no extra or duplicate entries; registration makes
qd_lookup find them (idempotently) and the kernel list the adapter precompiles
covers the table apart from kernels compiled from the prompt graph. No GPU work.
"""
import ctypes as ct
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


def parse(source):
    kernels = {}
    for match in re.finditer(r"kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", source, re.S):
        name, args = match.group(1), match.group(2)
        slots = [a.strip() for a in args.split(",") if a.strip().startswith("device")]
        writes = {i for i, a in enumerate(slots) if not re.match(r"device\s+const\b", a)}
        kernels[name] = (len(slots), writes)
    return kernels


def check_decode_steps():
    """The decode kernels, which src/qwen35.c registers after the others. Most
    are macro instances, so the C preprocessor expands the shader first."""
    lib = ct.CDLL(sys.argv[1])
    lib.qd_step_signatures.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_step_signatures.restype = ct.POINTER(Signature)
    lib.qd_step_register.restype = ct.c_int
    lib.qd_registered_signature_at.argtypes = [ct.c_uint32]
    lib.qd_registered_signature_at.restype = ct.POINTER(Signature)

    def registered():
        names = []
        while lib.qd_registered_signature_at(len(names)):
            names.append(lib.qd_registered_signature_at(len(names)).contents.name.decode())
        return names

    source = (ROOT / "src" / "step_ops.metal").read_text()
    source = (ROOT / "src" / "ggml_types.h").read_text() + source
    source = subprocess.run(["cc", "-E", "-P", "-x", "c", "-"], text=True, check=True,
                            input=re.sub(r"^#include.*$", "", source, flags=re.M),
                            stdout=subprocess.PIPE).stdout
    expected = parse(source)
    count = ct.c_uint32()
    table = lib.qd_step_signatures(ct.byref(count))
    names = []
    for i in range(count.value):
        entry = table[i]
        name = entry.name.decode()
        names.append(name)
        writes = {s for s in range(16) if entry.writes >> s & 1}
        assert (entry.count, writes) == expected[name], (name, entry.count, writes, expected[name])
        assert entry.byte_reads == 0, name
    assert sorted(names) == sorted(expected)
    before = registered()
    assert not set(names) & set(before)
    assert lib.qd_step_register() == 0 and lib.qd_step_register() == 0
    assert registered() == before + names, "registered twice or out of order"
    print(f"qwen35 signatures: {len(names)} decode kernels match step_ops.metal")


def main():
    lib = ct.CDLL(sys.argv[1])
    lib.qd_ops_signatures.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_ops_signatures.restype = ct.POINTER(Signature)
    lib.qd_ops_kernels.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_ops_kernels.restype = ct.POINTER(ct.c_char_p)
    lib.qd_ops_register.restype = ct.c_int
    lib.qd_lookup.argtypes = [ct.c_char_p]
    lib.qd_lookup.restype = ct.POINTER(Signature)
    lib.qd_registered_signature_at.argtypes = [ct.c_uint32]
    lib.qd_registered_signature_at.restype = ct.POINTER(Signature)

    parsed = parse((ROOT / "src" / "layer_ops.metal").read_text())
    count = ct.c_uint32()
    table = lib.qd_ops_signatures(ct.byref(count))
    names = []
    for i in range(count.value):
        entry = table[i]
        name = entry.name.decode()
        names.append(name)
        assert name in parsed, f"{name}: not in layer_ops.metal"
        writes = {s for s in range(16) if entry.writes >> s & 1}
        assert (entry.count, writes) == parsed[name], (name, entry.count, writes, parsed[name])
        assert entry.byte_reads == 0, name
    assert len(names) == len(set(names)), "duplicate entries"

    # Matrix-unit prefill kernels: the staged ones are macro instances whose
    # slots are the macro's `device` arguments (checkpoint tensors: FileWord
    # and TABLE, which is FileBF16 or FileF16, read at any byte offset).
    lib.qd_prefill_table.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_prefill_table.restype = ct.POINTER(Signature)
    staged = (ROOT / "src" / "staged.metal").read_text().replace("\\\n", "\n")
    ggml = re.findall(r"X\(\d+, (\w+)\)", (ROOT / "src" / "ggml_types.h").read_text())
    expected = {}
    for macro, params, call in (
        ("STAGED_ROWS_KERNEL", "NAME, BITS, TABLE", r"(\w+), \d, File\w+"),
        ("STAGED_ROWS_LUT4_KERNEL", "NAME, TABLE", r"(\w+), File\w+"),
        ("STAGED_ROWS_GLU", "NAME, BITS, TABLE, ACTIVATION", r"(\w+), \d, File\w+, \w+"),
    ):
        body = re.search(rf"#define {macro}\({params}\)(.*?)\{{", staged, re.S).group(1)
        args = [a.strip() for a in body.split("(", 1)[1].split(",")]
        slots = [a for a in args if a.startswith("device")]
        shape = (len(slots), {i for i, a in enumerate(slots) if not a.startswith("device const")},
                 {i for i, a in enumerate(slots) if re.search(r"\b(File\w+|TABLE)\b", a)})
        for name in re.findall(rf"^{macro}\({call}\)", staged, re.M):
            expected[name] = shape
        # One for each type of ggml, from #define X(TYPE, NAME).
        for before, after in re.findall(rf"{macro}\((\w+)##NAME(?:##(\w+))?, GGML", staged):
            expected.update({before + name + after: shape for name in ggml})
    prefill = parse((ROOT / "src" / "layer_prefill.metal").read_text())
    expected.update({k: (n, w, set()) for k, (n, w) in prefill.items()})
    # src/affine_format.c lists the staged kernels of every affine format. Some
    # are the ones Qwen3.5 registers under the same names.
    lib.qd_affine_register.restype = ct.c_int
    affine = {}
    assert lib.qd_affine_register() == 0
    while lib.qd_registered_signature_at(len(affine)):
        entry = lib.qd_registered_signature_at(len(affine)).contents
        bits = [{s for s in range(16) if m >> s & 1} for m in (entry.writes, entry.byte_reads)]
        affine[entry.name.decode()] = (entry.count, *bits)
    shared = {k: v for k, v in affine.items() if k.startswith("affine_staged_rows_")}
    for name, shape in shared.items():
        assert shape == expected[name], (name, shape, expected[name])
    # 5 and 6-bit matrices have kernels of their own, here and in staged.metal.
    # Most files have none, so neither precompiled list names them.
    expected.update({k: (*parsed[k], set()) for k in set(parsed) - set(names)})
    lib.qd_wide_table.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_wide_table.restype = ct.POINTER(Signature)
    tables = []
    for get in (lib.qd_prefill_table, lib.qd_wide_table):
        table = get(ct.byref(count))
        tables.append([table[i] for i in range(count.value)])
    extra, wide = ([entry.name.decode() for entry in entries] for entries in tables)
    for entry in tables[0] + tables[1]:
        name = entry.name.decode()
        bits = [{s for s in range(16) if m >> s & 1} for m in (entry.writes, entry.byte_reads)]
        assert (entry.count, *bits) == expected[name], (name, entry.count, bits, expected[name])
    assert sorted(extra + wide) == sorted(set(expected) - (set(shared) - set(extra + wide)))
    assert not set(extra + wide) & set(names)

    assert not lib.qd_lookup(b"q35_attention")  # not registered yet
    assert lib.qd_ops_register() == 0 and lib.qd_ops_register() == 0
    for name in names + extra + wide:
        found = lib.qd_lookup(name.encode())
        assert found and found.contents.name.decode() == name, name
    registered = []
    while lib.qd_registered_signature_at(len(registered)):
        registered.append(lib.qd_registered_signature_at(len(registered)).contents.name.decode())
    assert registered == [*affine, *names, *extra, *wide], "registered twice or out of order"

    kcount = ct.c_uint32()
    kernels = lib.qd_ops_kernels(ct.byref(kcount))
    lib.qd_prefill_kernels.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qd_prefill_kernels.restype = ct.POINTER(ct.c_char_p)
    pcount = ct.c_uint32()
    pnames = lib.qd_prefill_kernels(ct.byref(pcount))
    assert sorted(pnames[i].decode() for i in range(pcount.value)) == sorted(extra)
    listed = {kernels[i].decode() for i in range(kcount.value)}
    # qwen35.c compiles these from the actual prompt graph. The other
    # adapters using qd_ops_kernels need none of them.
    prompt = {"q35_conv_silu_prefill4", "q35_gdn_prepare", "q35_gdn_prefill", "q35_gdn_prefill_4"}
    assert set(names) - listed == prompt, set(names) - listed
    assert not set(wide) & listed, set(wide) & listed
    # Projections reuse the built-in quant_bf16_linear_small entry.
    reused = lib.qd_lookup(b"quant_bf16_linear_small")
    assert reused and reused.contents.count == 3 and reused.contents.writes == 4
    print(f"qwen35 signatures: {len(names)} kernels match layer_ops.metal, "
          f"{len(extra)} matrix-unit prefill kernels, {len(wide)} for 5 and 6 bits and "
          f"{len(shared)} shared staged kernels match theirs")


if __name__ == "__main__":
    main()
    check_decode_steps()
