"""Shared stage session test: two Qwen3.5 engines and the ACE audio decoder in one process.

Usage: python tests/qwen35_session_test.py MODEL_ROOT WORK_DIR BUILD_DIR

MODEL_ROOT comes from tests/qwen35_reference.py (plain/, loop/, reference.json).
Writes a small synthetic audio decoder (width 8, 24-frame chunks, the real
tensor names; tests/audio_ace_reference.synthetic_weights) and a latent to
WORK_DIR (CPU), then runs BUILD_DIR/qwen35_session_cli through
tests/qwen35_gpu_guard.sh (GPU, one short process). The CLI compares every
borrowed component against the same component on a stage device of its own,
bit for bit, so no tolerance is involved.
"""
import json
from pathlib import Path
import subprocess
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)

import numpy as np  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_ace_reference import synthetic_weights  # noqa: E402

FRAMES = 24


def main():
    root, work, build = (Path(a) for a in sys.argv[1:4])
    tests = Path(__file__).resolve().parent
    ref = json.loads((root / "reference.json").read_text())
    decoder = work / "decoder"
    decoder.mkdir(parents=True, exist_ok=True)
    (decoder / "config.json").write_text(json.dumps(dict(
        latent_channels=128, fft_size=4096, hop_size=480, samples_per_latent=1920,
        width=8, chunk_frames=FRAMES, chunk_overlap=6)))
    save_file(synthetic_weights(8, seed=7), str(decoder / "weights.safetensors"))
    latent = np.random.default_rng(99).standard_normal((FRAMES, 128)).astype(np.float32)
    latent.tofile(work / "latent.f32")
    config = {"metallib": str(build / "stages.metallib"), "plain": str(root / "plain"),
              "loop": str(root / "loop"), "decoder": str(decoder),
              "latent": str(work / "latent.f32"), "frames": FRAMES,
              "prompts": ref["prompts"], "tokens": ref["tokens"], "taps": [1, 3, 5]}
    (work / "session.json").write_text(json.dumps(config))
    run = subprocess.run(["sh", str(tests / "qwen35_gpu_guard.sh"),
                          str(build / "qwen35_session_cli"), str(work / "session.json")],
                         timeout=600)
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
