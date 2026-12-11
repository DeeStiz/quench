"""quench-dit --check (CPU only): config and safetensors header manifest of the DiT.

Usage: python tests/ace_dit_manifest_test.py build/quench-dit WORK_DIR [REAL_DIT_DIR]

Writes the synthetic checkpoint of tests/ace_dit_reference.py, checks that it passes, then
that damaged header-only copies (sparse files: the JSON header is rewritten, payload bytes
are never read) are rejected: a missing tensor, an unexpected tensor, a wrong dtype, a wrong
shape, a refiner on the wrong layer, a payload range past the end of the file, and configs
whose layer pattern or refiner width is inconsistent. With REAL_DIT_DIR (the pinned
ACE-Music-V1-Flash dit/), the real headers must pass with all 1,003 tensors and the
production shapes. Only JSON headers and file sizes are read.
"""

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def write_sparse(path, head, payload_bytes):
    """A safetensors file with this header and an unwritten (sparse) payload."""
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        f.truncate(8 + len(text) + payload_bytes)


def check(binary, model):
    run = subprocess.run([binary, "--model", str(model), "--check"], capture_output=True, text=True)
    return run.returncode, (run.stdout + run.stderr).strip()


def main():
    binary, work = sys.argv[1], Path(sys.argv[2])
    real = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    import ace_dit_reference as ref
    import mlx.core as mx

    synth = work / "manifest" / "synthetic"
    synth.mkdir(parents=True, exist_ok=True)
    config = {"patch_size": 1, "tower": ref.TOWER, "text_tower": ref.TEXT, "sampler": ref.SAMPLER}
    (synth / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(synth / "weights.safetensors"), ref.synthetic_weights())
    code, out = check(binary, synth)
    assert code == 0 and " 579 tensors" in out, out
    print(f"synthetic: {out}")
    head, base = header(synth / "weights.safetensors")
    size = (synth / "weights.safetensors").stat().st_size - base
    head.pop("__metadata__", None)

    def damaged(name, edit, cfg=None, expect=""):
        d = work / "manifest" / name
        d.mkdir(parents=True, exist_ok=True)
        h = json.loads(json.dumps(head))
        edit(h)
        write_sparse(d / "weights.safetensors", h, size)
        (d / "config.json").write_text(json.dumps(cfg or config))
        code, out = check(binary, d)
        assert code != 0 and expect in out, (name, code, out)
        print(f"rejected {name}: {out}")

    layer = "model.transformer.layers."
    damaged("missing", lambda h: h.pop(layer + "5.mlp.up_proj.weight"), expect="missing tensor")
    damaged("unexpected", lambda h: h.__setitem__("model.extra.weight", h[layer + "0.input_layernorm.weight"]),
            expect="unexpected tensor")
    damaged("dtype", lambda h: h[layer + "3.self_attn.q_norm.weight"].__setitem__("dtype", "F16"),
            expect="expected BF16")
    damaged("shape", lambda h: h[layer + "0.linear_attn.conv1d.weight"].__setitem__("shape", [640, 1, 3]),
            expect="dimension")

    def move_refiner(h):
        for field in ("refiner_key", "refiner_value", "refiner_scale"):
            h[f"{layer}17.{field}"] = h.pop(f"{layer}18.{field}")

    damaged("refiner_layer", move_refiner, expect="unexpected tensor")
    damaged("past_end", lambda h: h["silence_latents"].__setitem__(
        "data_offsets", [size - 4, size - 4 + 200 * 128 * 4]), expect="bad data offsets")
    bad_types = json.loads(json.dumps(config))
    bad_types["text_tower"]["layer_types"][2] = "full_attention"
    damaged("layer_types", lambda h: None, bad_types, expect="layer_types")
    bad_width = json.loads(json.dumps(config))
    bad_width["tower"]["linear_key_head_dim"] = 32
    damaged("refiner_width", lambda h: None, bad_width, expect="refiner")

    if real:
        code, out = check(binary, real)
        assert code == 0, out
        for part in ("1003 tensors", "tower 24 x 2048", "text towers 24 x 1024 (vocab 248320)",
                     "music 32768 x 512", "time rows 4096", "silence rows 10000"):
            assert part in out, (part, out)
        print(f"real headers: {out}")
    shutil.rmtree(work / "manifest")
    print("DiT manifest: ok")


if __name__ == "__main__":
    main()
