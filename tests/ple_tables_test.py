"""Model-free PLE checkpoint and decoder checks. Each case changes one field."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

PREFIX = "language_model.model.layers.1.ple.ple_embedding."
SHARD = "test.safetensors"


PER_HEAD = "model.layers.1.ple.ple_embedding."
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def check(path, case, error=None):
    if case.startswith("per head"):
        return check_per_head(path, case, error)
    config = dict(ple_layer_ids=[2], eos_token_id=248044, vocab_size=248320,
                  ngram_size=3, heads_per_ngram=8, ple_embed_dim=2048, split_ngram_parts=1)
    config.update({
        "vocab": {"vocab_size": 248321},
        "eos": {"eos_token_id": 248320},
        "eos list": {"eos_token_id": [248044, 248046]},
        "heads": {"heads_per_ngram": [8]},
        "parts": {"split_ngram_parts": 257},
        "missing hash": {"ngram_vocab_size_base": 2},
    }.get(case, {}))
    (path / "config.json").write_text(json.dumps(config))
    data, header = bytearray(), {}

    def add(name, dtype, shape, payload):
        start = len(data)
        data.extend(payload)
        header[PREFIX + name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    if case != "missing hash" and not case.startswith("whole"):
        add("layer_multipliers", "U64" if case == "unsigned" else "I64", [3], struct.pack("<3q", 1, 3, 5))
    sizes = [1] * 16
    if case == "wrap":
        sizes[0] += 1 << 32
    if case == "short":
        sizes[-1] += 1
    if case.startswith("whole"):
        config.update(layer_multipliers=[1, 3, 5], ngram_heads_vocab_sizes=[1] * 16,
                      ngram_heads_offsets=list(range(16)))
        (path / "config.json").write_text(json.dumps(config))
        width = 64 if case == "whole narrow" else 128
        add("ngram_embedding.weight", "BF16", [16, width], bytes(16 * width * 2))
        return run(path, case, error, data, header)
    add("ngram_heads_vocab_sizes", "I64", [16, 1] if case == "rank" else [16], struct.pack("<16q", *sizes))
    add("ngram_heads_offsets", "I64", [16], struct.pack("<16q", *range(16)))
    parts = "ngram_embedding.shards.0."
    add(parts + "weight", "F32" if case == "codes" else "U32",
        [16, 4, 4] if case == "axes" else [16, 16], bytes(16 * 64))
    add(parts + "scales", "F16" if case == "scales" else "BF16", [16, 4], bytes(16 * 8))
    add(parts + "biases", "BF16", [16, 4], bytes(16 * 8))
    run(path, case, error, data, header)


def run(path, case, error, data, header):
    index = {"weight_map": dict.fromkeys(header, SHARD)}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    raw = json.dumps(header).encode()
    (path / SHARD).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    result = subprocess.run(["build/ple_tables_test", path], capture_output=True, text=True)
    assert result.returncode == int(error is not None), (case, result.stderr)
    if error:
        assert error in result.stderr, (case, result.stderr)


def check_per_head(path, case, error):
    """An mlx-lm export: model. names, a table per head with one scale and
    bias per 64 values, and hash constants rebuilt from the config."""
    config = dict(ple_layer_ids=[2], eos_token_id=248044, vocab_size=248320,
                  ngram_size=3, heads_per_ngram=8, ple_embed_dim=2048, split_ngram_parts=128,
                  ngram_vocab_size_base=2)
    if case == "per head no base":
        del config["ngram_vocab_size_base"]
    (path / "config.json").write_text(json.dumps(config))
    data, header = bytearray(), {}
    for h, rows in enumerate(PRIMES):
        if case == "per head short" and h == 15:
            rows -= 1
        for name, dtype, width in (("weight", "U32", 16), ("scales", "BF16", 2), ("biases", "BF16", 2)):
            start = len(data)
            # Distinguish rows and fields in the mapped read check.
            stride = width * (4 if dtype == "U32" else 2)
            data.extend((start + i) % 251 for i in range(rows * stride))
            header[f"{PER_HEAD}ngram_embedding.{h}.{name}"] = dict(
                dtype=dtype, shape=[rows, width], data_offsets=[start, len(data)])
    run(path, case, error, data, header)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check(root, "valid")
        check(root, "eos list")
        for name in ("vocab", "eos", "heads", "parts"):
            check(root, name, "unsupported Qwen4 PLE configuration")
        for name in ("unsigned", "rank"):
            check(root, name, "invalid PLE hash table")
        for name in ("axes", "codes", "scales"):
            check(root, name, "invalid packed PLE table")
        check(root, "wrap", "invalid PLE head ranges")
        check(root, "short", "do not cover the head ranges")
        check(root, "missing hash", "missing PLE hash table")
        check(root, "whole rows")
        check(root, "whole narrow", "128 values of Q8_0 or BF16")
        check(root, "per head")
        check(root, "per head short", "invalid packed PLE table")
        check(root, "per head no base", "PLE hash constants are missing")
    print("PLE config, table layouts, head ranges and piece extents passed")
