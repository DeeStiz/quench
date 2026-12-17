"""Pack Sabi-Noema 1.5 text weights as MLX affine Q4, preserving LoopRes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import mlx.core as mx

REPO = "sabicap/sabi-noema-1.5"
REV = "5124b31c9d04218c82623a0bd963a4db5e16ef99"
INDEX = "model.safetensors.index.json"
COPY = ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "generation_config.json", "loopres_adapter/adapter_config.json",
        "loopres_adapter/adapter.safetensors")
OFFSET_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight",
                ".q_norm.weight", ".k_norm.weight", "language_model.norm.weight")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path):
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "4",
                    "--connect-timeout", "30", "--speed-time", "120", "--speed-limit",
                    "1024", "-o", path, url], check=True)


def convert(weights):
    out = {}
    for name, x in weights.items():
        if name.startswith("model.visual."):
            continue
        if x.ndim == 2:
            if not name.endswith(".weight") or x.shape[1] % 64 or x.dtype != mx.bfloat16:
                raise ValueError(f"unexpected matrix {name}")
            # Bound the working set even for the full-vocabulary embedding and head.
            parts = []
            for start in range(0, x.shape[0], 4096):
                part = mx.quantize(x[start:start + 4096], group_size=64, bits=4, mode="affine")
                mx.eval(part)
                parts.append(part)
            for suffix, arrays in zip(("weight", "scales", "biases"), zip(*parts), strict=True):
                y = mx.concatenate(arrays)
                mx.eval(y)
                out[name.removesuffix("weight") + suffix] = y
        else:
            # Match mlx-lm's text checkpoint layout. DeltaNet's gated norm is
            # a direct multiplier, unlike the offset norms in the decoder.
            if name.endswith("conv1d.weight"):
                if x.shape[1:] != (1, 4):
                    raise ValueError(f"unexpected convolution {name}")
                x = x.swapaxes(1, 2)
            elif name.endswith(".linear_attn.norm.weight"):
                # Published FP32 gated norms follow the decoder dtype in
                # mlx-lm conversion. A_log, the decay vector, stays FP32.
                x = x.astype(mx.bfloat16)
            elif name.endswith(OFFSET_NORMS):
                x = (x.astype(mx.float32) + 1).astype(mx.bfloat16)
            mx.eval(x)
            out[name] = x
    return out


def align_header(path):
    """Pad the JSON header so Quench can map the MLX payload directly."""
    with path.open("rb") as src:
        size = int.from_bytes(src.read(8), "little")
        padding = -size % 8
        if not padding:
            return
        header = src.read(size)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            aligned = Path(tmp) / path.name
            with aligned.open("wb") as dst:
                dst.write((size + padding).to_bytes(8, "little"))
                dst.write(header + b" " * padding)
                shutil.copyfileobj(src, dst, 4 << 20)
            aligned.replace(path)


def pack_shard(src, dst, names):
    weights = mx.load(str(src))
    if weights.keys() != names:
        raise ValueError(f"source index mismatch in {src.name}")
    out = convert(weights)
    mx.save_safetensors(str(dst), out, metadata={"format": "mlx"})
    align_header(dst)
    check = mx.load(str(dst))
    if check.keys() != out.keys():
        raise ValueError(f"output index mismatch in {dst.name}")
    for name, x in check.items():
        y = out[name]
        if x.dtype != y.dtype or x.shape != y.shape or not mx.array_equal(x, y).item():
            raise ValueError(f"readback failed for {name}")
    return {name: dst.name for name in out}, sum(x.nbytes for x in out.values())


def pack(dest):
    mx.set_default_device(mx.cpu)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".sabi-") as tmp:
        root = Path(tmp)
        out = root / "output"
        (out / "loopres_adapter").mkdir(parents=True)
        fetch(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
              root / "revision.json")
        data = json.loads((root / "revision.json").read_text())
        if data["sha"] != REV:
            raise ValueError("unexpected revision")
        files = {f["rfilename"]: f for f in data["siblings"]}

        def download(name, directory):
            path = directory / name
            fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", path)
            info = files[name]
            if path.stat().st_size != info["size"] or (
                    "lfs" in info and digest(path) != info["lfs"]["sha256"]):
                raise ValueError(f"bad download for {name}")
            return path

        for name in COPY:
            download(name, out)
        config = json.loads(download("config.json", root).read_text())
        config.pop("vision_config", None)
        config["quantization"] = config["quantization_config"] = dict(
            mode="affine", group_size=64, bits=4)
        config["quench_loopres"] = "loopres_adapter"
        index = json.loads(download(INDEX, root).read_text())["weight_map"]
        shards = [f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)]
        if set(index.values()) != set(shards):
            raise ValueError("unexpected source shard names")
        weight_map, total = {}, 0
        for name in shards:
            src = download(name, root)
            entries, size = pack_shard(src, out / name, {k for k, v in index.items() if v == name})
            src.unlink()
            weight_map.update(entries)
            total += size
            print(f"Verified {name}, {total:,} packed bytes so far", flush=True)
        manifest = dict(repo=REPO, revision=REV, mlx=mx.__version__,
                        sha256={name: digest(out / name) for name in shards})
        for name, obj in [("config.json", config), ("conversion.json", manifest),
                          (INDEX, dict(metadata={"total_size": total}, weight_map=weight_map))]:
            (out / name).write_text(json.dumps(obj, indent=2) + "\n")
        out.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    pack(parser.parse_args().destination)
