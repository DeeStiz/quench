"""Sparse fixtures of Gemma 4's published image projectors. No model or GPU."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from nemochonk_gguf_test import text, value


def settings(width, heads, ff, depth, out, kind="gemma4v"):
    return {
        "general.architecture": "clip", "general.type": "mmproj",
        "clip.has_vision_encoder": True, "clip.vision.projection_dim": out,
        "clip.vision.patch_size": 16, "clip.vision.embedding_length": width,
        "clip.vision.feed_forward_length": ff, "clip.vision.block_count": depth,
        "clip.vision.attention.head_count": heads, "clip.vision.projector_type": kind,
        "clip.vision.image_mean": [0.0, 0.0, 0.0], "clip.vision.image_std": [1.0, 1.0, 1.0],
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
    }


def encoder(width, heads, ff, depth, out, kind=30):
    small = width == 768
    tensors = {"mm.input_projection.weight": (kind, width, out),
               "v.patch_embd.weight": (0, 16, 16, 3, width),
               "v.position_embd.weight": (0, width, 10240, 2)}
    if small:  # E2B and E4B have an audio encoder too, which Quench leaves alone
        tensors |= {"a.input_projection.weight": (0, 1024, 1024), "mm.a.input_projection.weight": (kind, 1536, 1536)}
    else:
        tensors |= {"v.std_bias": (0, width), "v.std_scale": (0, width)}
    for i in range(depth):
        for name in ("ln1", "ln2", "attn_post_norm", "ffn_post_norm"):
            tensors[f"v.blk.{i}.{name}.weight"] = 0, width
        for name in ("attn_q_norm", "attn_k_norm"):
            tensors[f"v.blk.{i}.{name}.weight"] = 0, width // heads
        for name, *shape in (("attn_q", width, width), ("attn_k", width, width),
                             ("attn_v", width, width), ("attn_out", width, width),
                             ("ffn_gate", width, ff), ("ffn_up", width, ff), ("ffn_down", ff, width)):
            tensors[f"v.blk.{i}.{name}.weight"] = kind, *shape
            for bound in ("input_min", "input_max", "output_min", "output_max") if small else ():
                tensors[f"v.blk.{i}.{name}.{bound}"] = 0, 1
    return tensors


def projections(kind=30):
    tensors = {"mm.input_projection.weight": (kind, 3840, 3840),
               "mm.a.input_projection.weight": (kind, 640, 3840),
               "v.patch_embd.weight": (0, 6912, 3840), "v.patch_embd.bias": (0, 3840),
               "v.position_embd.weight": (0, 3840, 1120, 2)}
    for i, width in (1, 6912), (2, 3840), (3, 3840):
        tensors |= {f"v.patch_norm.{i}.weight": (0, width), f"v.patch_norm.{i}.bias": (0, width)}
    return tensors


SMALL, LARGE, UNIFIED = (768, 12, 3072, 16, 1536), (1152, 16, 4304, 27, 2816), (3840, 1, 0, 0, 3840)


def write_sparse(path, meta, tensors, values=None):
    """values: tensor name to an array with its first values."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for key, v in meta.items():
        header += text(key)
        header += (struct.pack(f"<IIQ{len(v)}f", 9, 6, len(v), *v) if isinstance(v, list) else value(v))
    offset, starts = 0, {}
    for name, (dtype, *shape) in tensors.items():
        header += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, dtype, offset)
        block, size = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2)}[dtype]
        starts[name] = offset
        offset += math.prod(shape) // block * size
        offset += -offset % 32
    header += bytes(-len(header) % 32)
    with path.open("wb") as f:
        f.write(header)
        f.truncate(len(header) + offset)
        for name, x in (values or {}).items():
            f.seek(len(header) + starts[name])
            x = np.asarray(x, np.float32)
            kind = tensors[name][0]
            f.write((x if kind == 0 else x.astype("<f2") if kind == 1
                     else (x.view("<u4") >> 16).astype("<u2")).tobytes())


def main():
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        root = Path(tmp)
        folder = root / "companions"
        path = folder / "mmproj-BF16.gguf"

        def run(width, *args):
            return subprocess.run([sys.argv[1], root, str(width), *map(str, args)], capture_output=True)

        def refused(width, *words, status=1):
            result = run(width)
            message = result.stderr.decode()
            assert result.returncode == status and all(w in message for w in words), (words, result)

        def read(width, name, first, count):
            result = run(width, name, first, count)
            assert result.returncode == 0, result
            return np.frombuffer(result.stdout, "<f4")

        def shown(width, line):
            result = run(width)
            assert result.returncode == 0 and result.stdout.decode().strip() == line, result

        refused(1536, "no image projector", status=3)
        folder.mkdir()
        refused(1536, "no image projector", status=3)

        # Values with a different one everywhere, exact in all three types.
        rng = np.random.default_rng(4)
        exact = lambda n: rng.integers(-127, 128, n).astype(np.float32) / 64
        planes, rows, matrix = exact(2 * 768), exact(3 * 768), exact(4096)
        for kind in 0, 1, 30:
            write_sparse(path, settings(*SMALL), encoder(*SMALL, kind=kind), {
                "v.patch_embd.weight": planes, "v.position_embd.weight": rows,
                "v.blk.15.ffn_down.weight": matrix, "v.blk.3.attn_out.input_min": [-7.5],
                "v.blk.3.attn_q_norm.weight": matrix[:64]})
            shown(1536, "encoder 768 64 3072 16 1536")
            layer = "vision_tower.encoder.layers."
            assert (read(1536, layer + "15.mlp.down_proj.linear.weight", 0, 768 * 3072)[:4096] == matrix).all()
            assert (read(1536, layer + "15.mlp.down_proj.linear.weight", 5, 100) == matrix[5:105]).all()
            assert read(1536, layer + "3.self_attn.o_proj.input_min", 0, 1) == [-7.5]
            assert (read(1536, layer + "3.self_attn.q_norm.weight", 0, 64) == matrix[:64]).all()
        table = "vision_tower.patch_embedder.position_embedding_table"
        assert (read(1536, table, 768, 1536) == rows[768:]).all()
        got = read(1536, "vision_tower.patch_embedder.input_proj.weight", 0, 768 * 768)
        assert (got[:1536] == planes.reshape(2, 3, 256).transpose(0, 2, 1).ravel()).all()
        assert not got[1536:].any()
        for args in (("vision_tower.patch_embedder.input_proj.weight", 0, 768),  # only whole
                     (table, 0, 2 * 10240 * 768 + 1), ("vision_tower.std_bias", 0, 768),
                     (layer + "16.mlp.down_proj.linear.weight", 0, 1), (layer + "0.mlp", 0, 1), ("other", 0, 1)):
            assert run(1536, *args).returncode == 1, args

        # It belongs to the model whose width it makes.
        refused(2560, "belongs to another model", "1536", "2560")
        two = folder / "mmproj-F16.gguf"
        two.write_bytes(b"")
        refused(1536, "more than one", "mmproj-BF16.gguf", "mmproj-F16.gguf")
        two.unlink()
        (folder / "mtp-model.gguf").write_bytes(b"")  # a draft model beside it is another matter
        shown(1536, "encoder 768 64 3072 16 1536")

        for key, bad in (("clip.vision.projector_type", "gemma3"), ("clip.vision.patch_size", 14),
                         ("clip.vision.block_count", 15), ("clip.vision.feed_forward_length", 4304),
                         ("clip.vision.attention.head_count", 0),
                         ("clip.vision.image_mean", [0.5, 0.5, 0.5]),
                         ("clip.vision.image_std", [1.0, 1.0]),
                         ("clip.vision.projector.scale_factor", 2),
                         ("clip.vision.attention.layer_norm_epsilon", 1e-5)):
            write_sparse(path, settings(*SMALL) | {key: bad}, encoder(*SMALL))
            refused(1536, "settings")
        write_sparse(path, settings(*SMALL) | {"general.architecture": "gemma4"}, encoder(*SMALL))
        refused(1536, "isn't an image projector")
        good = encoder(*SMALL)
        for name, bad in (("v.blk.15.ffn_down.weight", (30, 768, 3072)), ("v.blk.0.attn_q.weight", (8, 768, 768)),
                          ("v.patch_embd.weight", (0, 768, 768)), ("v.blk.7.ffn_up.input_max", (0, 2)),
                          ("mm.input_projection.weight", (30, 1536, 768))):
            write_sparse(path, settings(*SMALL), good | {name: bad})
            refused(1536, name)
        write_sparse(path, settings(*SMALL), {k: v for k, v in good.items() if k != "v.blk.9.attn_v.output_min"})
        refused(1536, "v.blk.9.attn_v.output_min")
        write_sparse(path, settings(*SMALL), good | {"v.post_ln.weight": (0, 768)})
        refused(1536, "doesn't know")
        write_sparse(path, settings(*SMALL), good)
        with path.open("rb+") as f:
            f.truncate(path.stat().st_size - 64)
        refused(1536)

        write_sparse(path, settings(*LARGE), encoder(*LARGE), {"v.std_scale": matrix[:1152]})
        shown(2816, "encoder 1152 72 4304 27 2816")
        assert (read(2816, "vision_tower.std_scale", 0, 1152) == matrix[:1152]).all()
        write_sparse(path, settings(*LARGE), encoder(*LARGE) | {"v.std_bias": (0, 768)})
        refused(2816, "v.std_bias")

        # The 12B: colour planes of 48 x 48 pixels, and a table by axis first.
        planes, table = exact(6912), exact(2 * 1120 * 3840)
        write_sparse(path, settings(*UNIFIED, "gemma4uv"), projections(), {
            "v.patch_embd.weight": planes, "v.patch_norm.1.bias": planes, "v.patch_norm.2.bias": planes[:3840],
            "v.position_embd.weight": table, "mm.a.input_projection.weight": planes[:640]})
        shown(3840, "projections 3840")
        pixels = planes.reshape(3, 2304).T.ravel()
        assert (read(3840, "vision_embedder.patch_dense.weight", 0, 6912 * 3840)[:6912] == pixels).all()
        assert (read(3840, "vision_embedder.patch_ln1.bias", 0, 6912) == pixels).all()
        assert (read(3840, "vision_embedder.patch_ln2.bias", 0, 3840) == planes[:3840]).all()
        assert (read(3840, "embed_audio.embedding_projection.weight", 0, 640) == planes[:640]).all()
        assert (read(3840, "vision_embedder.pos_embedding", 0, len(table))
                == table.reshape(2, 1120, 3840).transpose(1, 0, 2).ravel()).all()
        write_sparse(path, settings(*UNIFIED, "gemma4v"), projections())
        refused(3840, "settings")
    print("Gemma 4 image projectors: discovery, checks and tensor reads passed")


if __name__ == "__main__":
    main()
