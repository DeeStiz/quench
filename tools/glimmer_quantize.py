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
library_name: quench
pipeline_tag: text-generation
tags:
- quench
- metal
- apple-silicon
---

# {recipe['display']}

A mixed-precision version of [Meta's Muse Glimmer 1.5 30B](https://huggingface.co/{recipe['base_model']}/tree/{recipe['revision']})
for text on Macs with Apple silicon. It runs in [Quench](https://github.com/DeeStiz/quench)
and was tested with version 0.4.0. Other engines have not been tried.

Most matrices use 4 bits. Those where rounding costs the most accuracy for
their size use 5, 6 or 8. In the tests below the scores of this version,
**{recipe['short']}** in the tables, stay closer to the original's than those of
three other compressed versions.

## Run it

Install Quench with `brew install deestiz/tap/quench` and put this folder in
`~/.quench/models` under the name `{recipe['long']}`. Then:

```sh
quench check {recipe['long']}
quench run {recipe['long']}
```

`quench check` says whether it fits your Mac and how long a conversation can
get. `quench serve` starts a server for apps that speak the OpenAI or
Anthropic API. Replies come faster with Meta's draft model,
[Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).
`quench serve` uses it when it is in the same place and fits.

By Quench's estimate a Mac with 32 GB of memory runs both, and one with 24 GB
runs neither at the default conversation length.

## Measurements

On a MacBook Pro with M5 Max and 48 GB, all in the same build of Quench.
Speed is with the draft model, over five short prompts. KL is the distance
from the original's next-token scores over one passage of 640 tokens, where
lower is closer. The last column counts correct answers to 299 science
questions (ARC-Challenge), of which the original gets 289.

| Version | Text and draft in GPU memory | Tokens/s | First token | KL | Science |
| --- | ---: | ---: | ---: | ---: | ---: |
| {recipe['short']} | 17.34 GiB | 127.5 | 461 ms | 0.0127 | 286 |
| Meta INT4 | 15.35 GiB | 116.2 | 446 ms | 0.0406 | 283 |
| oQ4e | 17.54 GiB | 109.4 | 493 ms | 0.0180 | 286 |
| GSQ-RCO IQ3_S | 13.33 GiB | 79.4 | 567 ms | 0.0481 | 286 |

These are small samples. The differences in science answers are too small to
rank the versions, and speed varied by prompt: Meta INT4 was faster on one of
the five. Without a draft model, one run of each gave 29.4 tokens/s here and
33.0 for Meta INT4. The [full report](https://github.com/DeeStiz/quench/blob/main/docs/experiments.md#glimmer-30b-quench4)
has the inputs and conditions.

## What was changed

- The text matrices were rounded to 4, 5, 6 or 8 bits, with an F16 scale and
  bias for each 64 weights. `config.json` lists the width of each matrix.
- Text and chats written for this conversion were used to choose the rounding.
  The model was not trained further.
- The normalization weights keep their BF16 values, and so do the vision
  weights. Quench does not use the vision weights, and pictures and video have
  not been tried.

| Size | |
| --- | ---: |
| Tensor bytes | {total:,} |
| Bits per weight, text | {text_bpw:.3f} |
| Bits per weight, with vision | {full_bpw:.3f} |

The [guide](https://github.com/DeeStiz/quench/blob/main/docs/quench4.md) explains
the method and how to build the same files. [quench_quant.json](quench_quant.json)
has the recipe and the checksums of the source files. `shasum -a 256 -c SHA256SUMS`
checks this folder.

## Limits and license

The limits in [Meta's model card](UPSTREAM.md) apply here too, and Meta's
safety results were not repeated for this version. The license is
[Apache 2.0](LICENSE), as for the original, with Meta's [usage policy](USAGE_POLICY.md).
[GETTING_STARTED.md](GETTING_STARTED.md) is Meta's and describes the original files.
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
