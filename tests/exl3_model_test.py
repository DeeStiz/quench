"""Greedy Qwen3 EXL3 prefill and decode on Metal.

  python tests/exl3_model_test.py MODEL build/qwen35_cli build/stages.metallib [--dry-run]

Use turboderp/Qwen3-0.6B-exl3 at c24eb896c739f9dea5801dea865866d940d139e6
(4-bit projections, separate 6-bit head). Only --dry-run is GPU-free.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

WEIGHTS_SHA256 = "fa99060c619159b504655a967c547334cc72447184649b04bdfbbf8d92300e8a"


def ids(text):
    # Qwen3 tokenizes digits individually, with a separate space before each number.
    vocab = {str(i): 15 + i for i in range(10)} | {",": 11, " ": 220}
    return [vocab[c] for c in text]


def check_marker(args, correct):
    # A tiny tied Llama with one half-rate mul1 projection, packed signs
    # and an MCG projection. Both markers are I32 scalars as in new files.
    config = dict(model_type="llama", architectures=["LlamaForCausalLM"],
                  hidden_size=128, intermediate_size=128, vocab_size=128,
                  num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                  head_dim=128, rms_norm_eps=1e-6, rope_theta=10000,
                  max_position_embeddings=256, tie_word_embeddings=True,
                  quantization_config=dict(quant_method="exl3"))
    tensors, data = {}, bytearray()

    def add(key, dtype, shape, payload):
        begin = len(data)
        data.extend(payload)
        tensors[key] = dict(dtype=dtype, shape=shape, data_offsets=[begin, len(data)])

    layer = "model.layers.0."
    add("model.embed_tokens.weight", "F16", [128, 128], bytes(128 * 128 * 2))
    for name in ("model.norm", layer + "input_layernorm", layer + "post_attention_layernorm"):
        add(name + ".weight", "F16", [128], bytes(256))
    for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                 "mlp.gate", "mlp.up", "mlp.down"):
        key = layer + name + "_proj."
        mul1 = name == "self_attn.q"
        width = 40 if mul1 else 64
        add(key + "trellis", "I16", [8, 8, width], bytes(128 * width))
        for factor in ("su", "sv"):
            add(key + factor, "I16", [8], bytes(16))
        if mul1:
            add(key + "mul1", "I32", [], struct.pack("<I", 0x83DCD12D if correct else 0))
        else:
            add(key + "mcg", "I32", [], struct.pack("<I", 0xCBAC1FED))

    with tempfile.TemporaryDirectory(dir="build") as tmp:
        header = json.dumps(tensors).encode()
        header += b" " * (-len(header) % 8)
        (Path(tmp) / "config.json").write_text(json.dumps(config))
        (Path(tmp) / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
        if args.dry_run:
            return
        options = dict(model=tmp, metallib=str(args.metallib), capacity=128, chunk=8)
        result = subprocess.run([args.cli], input=json.dumps({"open": options}) + "\n",
                                text=True, stdout=subprocess.PIPE, check=True)
        opened = json.loads(result.stdout)
        if opened["opened"] != correct or (
                not correct and "unsupported EXL3 codebook multiplier" not in opened["error"]):
            raise SystemExit(f"wrong result for correct={correct}: {opened}")
        print(f"EXL3 marker check passed (valid={correct})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("metallib", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.cli.is_file() or not os.access(args.cli, os.X_OK) or not args.metallib.is_file():
        parser.error("build qwen35_cli and stages.metallib first")
    config = json.loads((args.model / "config.json").read_text())
    if config["model_type"] != "qwen3" or config["quantization_config"]["quant_method"] != "exl3":
        parser.error("expected a Qwen3 EXL3 checkpoint")
    with (args.model / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            parser.error("expected the pinned Qwen3-0.6B-exl3 4.0bpw weights")

    for correct in (False, True):
        check_marker(args, correct)

    prompt = ids(", ".join(map(str, range(1, 20))) + ", ")
    expected = ids("20, 21, 22, 23")
    options = dict(model=str(args.model), metallib=str(args.metallib), capacity=128, chunk=128)
    batch = dict(ids=prompt, max_tokens=len(expected))
    single = dict(batch, splits=list(range(1, len(prompt))))
    commands = [{"open": options}, batch, single, {"close": True}]
    lines = "".join(json.dumps(command) + "\n" for command in commands)
    if args.dry_run:
        print(f"EXL3 inputs verified, {len(prompt)} prompt IDs and {len(expected)} output IDs")
        return

    result = subprocess.run([args.cli], input=lines, text=True, stdout=subprocess.PIPE, check=True)
    opened, whole, rows, closed = map(json.loads, result.stdout.splitlines())
    if not opened["opened"] or not closed["closed"]:
        raise SystemExit(result.stdout)
    for reply, chunks in ((whole, 1), (rows, len(prompt))):
        if reply.get("chunks") != chunks or reply.get("generated") != len(expected):
            raise SystemExit(f"expected {chunks} prefill chunks and {len(expected)} IDs, got {reply}")
    if whole["out"] != rows["out"] or whole["out"] != expected:
        raise SystemExit(f"expected {expected}, batch {whole['out']}, single {rows['out']}")
    print(f"EXL3 single-row and batched prefill both decoded 20, 21, 22, 23 {expected}")


if __name__ == "__main__":
    main()
