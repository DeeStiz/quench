#!/usr/bin/env python3
"""Build Glimmer 30B Quench4 from the pinned, local BF16 release on an Apple CPU."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory

import mlx.core as mx

from glimmer_calibrate import CHATS, CORPUS, STRENGTH, calibration_ids, collect, quantizer
from glimmer_pack import config, direct, pack, plan, save, widths
from muse_glimmer_reference import ShardReader

RECIPE = Path(__file__).with_name("glimmer_quench4.json")
COPIED = ("LICENSE", "USAGE_POLICY.md", "GETTING_STARTED.md", "tokenizer.json",
          "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
          "processor_config.json")


def sha256(path):
    with path.open("rb", buffering=0) as file:
        direct(file)
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(source, recipe):
    """Pin models by content. Never load checkpoint Python or take shard paths from the index."""
    digests = recipe["source_sha256"]
    expected = {name for name in digests if name.endswith(".safetensors")}
    if {p.name for p in source.glob("*.safetensors")} != expected:
        raise ValueError("expected exactly the BF16 release shards")
    for name, digest in digests.items():
        if Path(name).name != name or sha256(source / name) != digest:
            raise ValueError(f"wrong source file for {recipe['revision']}: {name}")
    print("Verified", recipe["base_model"], recipe["revision"], flush=True)


def metadata(source, dest, recipe, index, total, ids, chats):
    """Keep the upstream notices, make the conversion explicit and record portable hashes."""
    for name in COPIED:
        shutil.copyfile(source / name, dest / name)
    shutil.copyfile(source / "README.md", dest / "UPSTREAM.md")
    count = sum(math.prod(t[-1]) for t in index.values())
    vision = sum(math.prod(t[-1]) for name, t in index.items() if name.startswith("model.vision"))
    text_bpw = 8 * (total - 2 * vision) / (count - vision)
    full_bpw = 8 * total / count
    tools = ("glimmer_quantize.py", "glimmer_calibrate.py", "glimmer_pack.py",
             "muse_glimmer_reference.py", "affine_fit.py", "affine_fit.c")
    save(dest / "quench_quant.json", dict(
        **recipe, version=1, group_size=64, tables="F16", iterations=8, starts=10,
        python=platform.python_version(), mlx=version("mlx"), numpy=version("numpy"),
        tool_sha256={name: sha256(RECIPE.with_name(name)) for name in tools},
        correction_rank=32, rounding_sweeps=1,
        correction_strength=STRENGTH, calibration_tokens=len(ids) + sum(map(len, chats)),
        calibration_sha256={p.name: sha256(p) for p in (CORPUS, CHATS)},
        parameters=count, text_bpw=text_bpw, full_bpw=full_bpw))
    card = f"""---
base_model: {recipe['base_model']}
base_model_relation: quantized
license: apache-2.0
tags:
- mlx
- quench
---

# {recipe['display']}

`{recipe['long']}` uses the short name **{recipe['short']}** in comparisons.
It is a mixed-precision conversion of [Meta's BF16 model](https://huggingface.co/{recipe['base_model']}/tree/{recipe['revision']}).
Quench runs the text path. The optional DFlash2 assistant is a separate
download. The [Quench4 guide](https://github.com/DeeStiz/quench/blob/main/docs/quench4.md)
describes the conversion.

From the Quench checkout, inspect memory use with
`build/quench check {recipe['long']}` after installing this folder in
`~/models`.

The text matrices use 4, 5, 6 or 8 bits with one F16 scale and bias per
64 weights. Quench used original text and synthetic chat to fit each group,
refined the codes and biases across groups, and arranged the tensors in
execution order. The configuration records the per-matrix widths. The
normalization weights and vision weights retain their BF16 values. The vision
shard is included for completeness. Image and video inference have
not been evaluated.

| Measurement | Value |
| --- | ---: |
| Tensor bytes | {total:,} |
| Text bits per weight including tables and norms | {text_bpw:.3f} |
| Complete bits per weight including vision | {full_bpw:.3f} |

[Recipe and source hashes](quench_quant.json) · [Original model card](UPSTREAM.md) · [License](LICENSE) · [Usage policy](USAGE_POLICY.md)

The original getting-started notes refer to the upstream checkpoints.
Run `shasum -a 256 -c SHA256SUMS` in this directory to check the local files.
"""
    (dest / "README.md").write_text(card)
    sums = [f"{sha256(path)}  {path.name}\n" for path in sorted(dest.iterdir())]
    (dest / "SHA256SUMS").write_text("".join(sums))


def install(staged, target):
    """Expose a complete new folder. Refuse to replace an existing one."""
    target.mkdir(mode=0o700)
    # The staging area and target are siblings on the same filesystem.
    # Install the discovery marker last. Hard links also reject collisions.
    for path in sorted(staged.iterdir(), key=lambda p: p.name == "config.json"):
        (target / path.name).hardlink_to(path)


def build(source, parent, dry):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(128 << 20)
    recipe = json.loads(RECIPE.read_bytes())
    target = parent / recipe["long"]
    if not dry and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    verify(source, recipe)
    reader = ShardReader(source)
    cfg = json.loads((source / "config.json").read_bytes())
    bits = widths(recipe)
    layers = cfg["text_config"]["num_hidden_layers"]
    total = sum(size for _, _, _, size in plan(reader.index, layers, bits))
    if total != recipe["tensor_bytes"]:
        raise ValueError("tensor byte count disagrees with the recipe")
    ids, chats = calibration_ids(source)
    n = len(ids) + sum(map(len, chats))
    print(f"{len(bits)} matrices, {n} calibration IDs, {total:,} tensor bytes", flush=True)
    if dry:
        return
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(parent).free < total + (64 << 20):
        raise OSError("insufficient space for the checkpoint and tokenizer")
    with TemporaryDirectory(dir=parent, prefix=".quench-build-") as folder:
        dest = Path(folder)
        records = collect(reader, cfg, ids, chats)
        size = pack(reader.index, dest, layers, bits, quantizer(records))
        if size != total:
            raise ValueError("written tensor sizes disagree with the plan")
        config(source, dest, bits)
        metadata(source, dest, recipe, reader.index, size, ids, chats)
        install(dest, target)
    print("Built", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Meta BF16 checkpoint folder")
    parser.add_argument("--output-parent", type=Path, default=Path.home() / "models")
    parser.add_argument("--dry-run", action="store_true", help="verify inputs and size without writing")
    args = parser.parse_args()
    build(args.source, args.output_parent, args.dry_run)
