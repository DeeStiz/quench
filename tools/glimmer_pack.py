"""Construct a sharded MLX affine conversion, streaming a block of rows at a time."""
import fcntl
import json
import math
import struct
import sys

import numpy as np

SOURCE_TEXT = "model.language_model."
TARGET_TEXT = "language_model.model."
EMBED = SOURCE_TEXT + "embed_tokens"
HEAD = "lm_head"
MATRIX = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
          "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def widths(recipe):
    """Fixed layer decisions from the M5 Max profile. Layer zero is the first digit."""
    layout = recipe["layer_bits"]
    if (set(layout) != set(MATRIX) or any(len(row) != 52 for row in layout.values()) or
            layout["mlp.gate_proj"] != layout["mlp.up_proj"]):
        raise ValueError("invalid per-layer precision recipe")
    result = {EMBED: recipe["embedding"], HEAD: recipe["head"]}
    for op, row in layout.items():
        for i, digit in enumerate(row):
            result[f"{SOURCE_TEXT}layers.{i}.{op}"] = int(digit)
    if not set(result.values()).issubset({4, 5, 6, 8}):
        raise ValueError("invalid affine bit width")
    return result


def mapped(name):
    if name.startswith(SOURCE_TEXT):
        return TARGET_TEXT + name.removeprefix(SOURCE_TEXT)
    if name == HEAD:
        return "language_model.lm_head"
    if name.startswith("model.vision"):
        return name.removeprefix("model.")
    raise ValueError(f"unexpected tensor {name}")


def observed(module):
    if module == HEAD or module.endswith((".down_proj", ".o_proj")):
        return module
    return module.rsplit(".", 1)[0]


def direct(file):
    if sys.platform == "darwin":
        fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def ordered(names, layers):
    """Group four consecutive blocks per shard. Keep vision off the text path."""
    yield [EMBED + ".weight"]
    for start in range(0, layers, 4):
        group = []
        for i in range(start, min(start + 4, layers)):
            prefix = f"{SOURCE_TEXT}layers.{i}."
            order = ("input_layernorm", *MATRIX[:5], "post_attention_layernorm",
                     "pre_feedforward_layernorm", *MATRIX[5:], "post_feedforward_layernorm")
            group.extend(prefix + k + ".weight" for k in order)
        yield group
    yield [SOURCE_TEXT + "norm.weight", HEAD + ".weight"]
    vision = sorted(k for k in names if k.startswith("model.vision"))
    if vision:
        yield vision


def layout(group, index, bits):
    header = {"__metadata__": {"format": "mlx"}}
    offset = 0

    def add(key, shape, dtype):
        nonlocal offset
        end = offset + math.prod(shape) * (4 if dtype == "U32" else 2)
        if key in header:
            raise ValueError(f"duplicate key {key}")
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end

    for name in group:
        module = name.removesuffix(".weight")
        src, start, end, dtype, shape = index[name]
        if (dtype != "BF16" or not shape or min(shape) < 1 or start < 0 or
                end > src.stat().st_size or end - start != math.prod(shape) * 2):
            raise ValueError(f"invalid BF16 input at {name}")
        if module not in bits:
            add(mapped(name), shape, dtype)
            continue
        n, k = shape
        b = bits[module]
        if b not in (4, 5, 6, 8) or k % 64:
            raise ValueError(f"invalid layout at {name}")
        key = mapped(module)
        add(key + ".weight", [n, k * b // 32], "U32")
        for suffix in (".scales", ".biases"):
            add(key + suffix, [n, k // 64], "F16")
    return header, offset


def write_shard(path, group, header, index, bits, fit):
    sizes = {}
    data = json.dumps(header, separators=(",", ":")).encode()
    # Keep the first tensor on a 16 KiB boundary for mapped Metal reads.
    data += b" " * (-(len(data) + 8) % 16384)
    base = 8 + len(data)
    with path.open("xb", buffering=0) as out:
        direct(out)
        if out.write(struct.pack("<Q", len(data)) + data) != base:
            raise OSError("short header write")

        def append(key, data):
            lo, hi = header[key]["data_offsets"]
            pos = lo + sizes.get(key, 0)
            out.seek(base + pos)
            if pos + len(data) > hi or out.write(data) != len(data):
                raise OSError(f"write failed at {key}")
            sizes[key] = pos - lo + len(data)

        for name in group:
            module = name.removesuffix(".weight")
            src, start, end, _, shape = index[name]
            with src.open("rb", buffering=0) as inp:
                direct(inp)
                inp.seek(start)
                if module not in bits:
                    left = end - start
                    while left:
                        data = inp.read(min(left, 16 << 20))
                        if not data:
                            raise EOFError(name)
                        append(mapped(name), data)
                        left -= len(data)
                    continue
                n, k = shape
                key = mapped(module)
                rows = max(1, (8 << 20) // k)
                for first in range(0, n, rows):
                    count = min(n - first, rows)
                    x = np.fromfile(inp, dtype="<u2", count=count * k).reshape(count, k)
                    w = (x.astype(np.uint32) << 16).view(np.float32)
                    arrays = fit(module, bits[module], w)
                    for suffix, buf in zip((".weight", ".scales", ".biases"), arrays, strict=True):
                        append(key + suffix, memoryview(buf).cast("B"))
    for key, desc in header.items():
        if key != "__metadata__":
            lo, hi = desc["data_offsets"]
            if sizes.get(key) != hi - lo:
                raise ValueError(f"unwritten tensor {key}")


def plan(index, layers, bits):
    groups = list(ordered(index, layers))
    names = [name for group in groups for name in group]
    if set(names) != set(index) or len(names) != len(index):
        raise ValueError(f"unexpected keys {sorted(set(names) ^ set(index))[:5]}")
    matrices = {k.removesuffix(".weight") for k in names if not k.startswith("model.vision")
                and len(index[k][-1]) == 2}
    if matrices != bits.keys():
        raise ValueError("width plan does not cover exactly the text matrices")
    for i, group in enumerate(groups, 1):
        filename = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        header, size = layout(group, index, bits)
        yield filename, group, header, size


def pack(index, dest, layers, bits, fit):
    total, files = 0, {}
    for filename, group, header, size in plan(index, layers, bits):
        write_shard(dest / filename, group, header, index, bits, fit)
        for key in header:
            if key != "__metadata__":
                if key in files:
                    raise ValueError(f"duplicate tensor {key}")
                files[key] = filename
        total += size
        print(filename, size, flush=True)
    save(dest / "model.safetensors.index.json",
         dict(metadata=dict(total_size=total), weight_map=files))
    return total


def config(source, dest, bits):
    original = json.loads((source / "config.json").read_bytes())
    generation = json.loads((source / "generation_config.json").read_bytes())
    original["eos_token_id"] = generation["eos_token_id"]
    quant = dict(group_size=64, bits=4, mode="affine")
    for name, b in bits.items():
        if b != 4:
            quant[mapped(name)] = dict(group_size=64, bits=b, mode="affine")
    original["quantization"] = original["quantization_config"] = quant
    save(dest / "config.json", original)
