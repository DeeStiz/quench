"""Sparse fixtures for the Nano BF16 and Q8_0 vision companions."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from nemochonk_gguf_test import text, value


SETTINGS = {
    "general.architecture": "clip", "general.type": "mmproj",
    "general.name": "NemoChonk Nano 95B A7B Preview",
    "clip.has_vision_encoder": True, "clip.use_silu": True,
    "clip.projector_type": "pixtral", "clip.rope.freq_base": 10000.0,
    "clip.vision.attention.layer_norm_epsilon": 1e-5,
    "clip.vision.image_size": 1540, "clip.vision.preproc_image_size": 1540,
    "clip.vision.image_resize_algo": "bicubic_opencv", "clip.vision.patch_size": 14,
    "clip.vision.embedding_length": 2048, "clip.vision.feed_forward_length": 6144,
    "clip.vision.block_count": 30, "clip.vision.attention.head_count": 16,
    "clip.vision.spatial_merge_size": 2, "clip.vision.projection_dim": 3072,
    "clip.vision.image_mean": [0.48145467, 0.45782751, 0.40821072],
    "clip.vision.image_std": [0.26862955, 0.26130259, 0.27577710],
}


def manifest(kind):
    tensors = {
        "mm.patch_merger.weight": (0, 8192, 2048), "mm.input_norm.weight": (0, 2048),
        "v.token_embd.img_break": (0, 3072), "v.pre_ln.weight": (0, 2048),
        "v.patch_embd.weight": (0, 14, 14, 3, 2048),
        "mm.1.weight": (kind, 2048, 3072), "mm.2.weight": (kind, 3072, 3072),
    }
    for i in range(30):
        prefix = f"v.blk.{i}."
        for name in ("attn_q", "attn_k", "attn_v", "attn_out"):
            tensors[prefix + name + ".weight"] = kind, 2048, 2048
        for name in ("ln1", "ln2"):
            tensors[prefix + name + ".weight"] = 0, 2048
        for name in ("ffn_gate", "ffn_up"):
            tensors[prefix + name + ".weight"] = kind, 2048, 6144
        tensors[prefix + "ffn_down.weight"] = kind, 6144, 2048
    return tensors


def write_sparse(path, kind, *, metadata=None, replacements=None):
    settings = SETTINGS | {"general.file_type": 7 if kind == 8 else 32} | (metadata or {})
    tensors = manifest(kind) | (replacements or {})
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(settings)))
    for key, v in settings.items():
        header += text(key)
        if isinstance(v, list):
            header += struct.pack(f"<IIQ{len(v)}f", 9, 6, len(v), *v)
        else:
            header += value(v)
    offset = 0
    spans = {}
    for name, (dtype, *shape) in tensors.items():
        header += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, dtype, offset)
        block, size = {0: (1, 4), 8: (32, 34), 30: (1, 2)}[dtype]
        end = offset + math.prod(shape) // block * size
        spans[name] = offset, end
        offset = end + (-end % 32)
    header += bytes(-len(header) % 32)
    with path.open("wb") as f:
        f.write(header)
        f.truncate(len(header) + offset)

        def edges(name, first, last):
            start, end = spans[name]
            f.seek(len(header) + start)
            f.write(first)
            f.seek(len(header) + end - len(last))
            f.write(last)

        edges("v.pre_ln.weight", struct.pack("<f", -1.25), struct.pack("<f", 3.25))
        if kind == 8:
            edges("v.blk.29.attn_q.weight", struct.pack("<eb", 1 + 1 / 1024, -127),
                  struct.pack("<e31xb", 1 / 8, 9))
        else:
            edges("v.blk.29.attn_q.weight", struct.pack("<H", 0xbfc0), struct.pack("<H", 0x4008))


def main():
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        root = Path(tmp)
        (root / "companions").mkdir()
        prefix = "mmproj-NemoChonk-Nano-95B-A7B-Preview-"
        bf = root / "companions" / (prefix + "BF16.gguf")
        q8 = root / "companions" / (prefix + "Q8_0.gguf")

        def probe(expected=None, choice=None, fixture=False):
            env = os.environ.copy()
            env.pop("QUENCH_NEMO_PROJECTOR", None)
            if choice is not None:
                env["QUENCH_NEMO_PROJECTOR"] = choice
            args = [sys.argv[1], root] + (["--fixture"] if fixture else [])
            result = subprocess.run(args, env=env, text=True, capture_output=True)
            assert result.returncode == int(expected is None), (expected, result)
            if expected:
                assert result.stdout.strip() == expected, result
            else:
                assert result.stderr.strip(), result

        probe()
        write_sparse(bf, 30)
        probe("bf16", fixture=True)
        probe(choice="q8_0")
        write_sparse(q8, 8)
        probe("q8_0", fixture=True)
        probe("bf16", "bf16")
        probe("q8_0", "q8_0")
        probe(choice="other")
        bf.unlink()
        probe(choice="bf16")
        write_sparse(bf, 30)
        # A damaged preferred file must fail closed even with valid BF16.
        with q8.open("rb+") as f:
            f.truncate(q8.stat().st_size - 1)
        probe()
        for key, bad in (("clip.vision.spatial_merge_size", 1), ("clip.use_silu", False),
                         ("clip.vision.image_std", [0.0, 1.0, 1.0]),
                         ("clip.vision.image_mean", [1.0, math.nan, 1.0])):
            write_sparse(q8, 8, metadata={key: bad})
            probe()
        for key, bad in (("v.patch_embd.weight", (0, 14, 14, 4, 2048)),
                         ("v.blk.29.ffn_down.weight", (8, 2048, 6144)),
                         ("v.blk.0.attn_v.weight", (30, 2048, 2048)),
                         ("v.token_embd.img_break", (0, 2048))):
            write_sparse(q8, 8, replacements={key: bad})
            probe()
            probe("bf16", "bf16")
    print("NemoChonk projector selection, tensor reads and Pixtral geometry passed")


if __name__ == "__main__":
    main()
