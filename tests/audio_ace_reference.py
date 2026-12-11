"""Upstream ACE-Music MLX audio decoder on the CPU, as a test oracle.

Usage (via tests/audio_ace_parity_test.py, or alone):
    python tests/audio_ace_reference.py --ref ~/Worktrees/ace-music-ref --out DIR

Writes a synthetic decoder (the real tensor names and structure, random F32
weights at a small width) to DIR/model/{config.json,weights.safetensors}, the
test latents to DIR/<case>.npy and upstream's PCM to DIR/<case>.ref.npy, plus
DIR/cases.json.

Oracle path: acemusic/backend/mlx/audio_decoder.py @ 7a47038 with
dtype=mx.float32 on the CPU device. That dtype selects upstream's plain path:
mx.conv2d / mx.conv_general convolutions (tensor_conv is FP16-only, and
compile_blocks needs FP16 on an M5 Max), the per-phase transposed
convolutions of _phase_convolutions, and _block(staged=True). Three pieces
upstream runs as custom Metal kernels (mx.fast.metal_kernel), or pins to the
GPU stream, are replaced by the same math in plain array ops, written next to
the kernel source they mirror:
  - snake_per_frequency      -> _snake_plain (y = x + (inverse_beta * s) * s, s = sin(alpha * x))
  - interleave_frequency_phases -> _interleave_plain
  - istft.overlap_add / irfft(stream=mx.gpu) -> _overlap_add_plain, CPU irfft
Everything else (bottleneck, chunking, iter_pcm/decode, start_sample) is
upstream's own code, imported without its package __init__ (which needs the
app's logging dependencies). Never imported by the engine.
"""

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import types

import mlx.core as mx

mx.set_default_device(mx.cpu)

import numpy as np  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

# Upstream SpecDecoder stream specs: (in mult, out mult, (time, freq) stride, freq divisor).
SPECS = [
    (8, 8, (2, 2), 256),
    (8, 4, (2, 2), 128),
    (4, 4, (1, 2), 64),
    (4, 4, (1, 2), 32),
    (4, 2, (1, 4), 16),
    (2, 2, (1, 2), 4),
    (2, 1, (1, 2), 2),
]


def load_upstream(ref):
    """acemusic.backend.mlx.audio_decoder from the reference checkout, without package __init__s."""
    package = types.ModuleType("ace_ref_mlx")
    package.__path__ = [str(Path(ref) / "acemusic" / "backend" / "mlx")]
    sys.modules["ace_ref_mlx"] = package
    return importlib.import_module("ace_ref_mlx.audio_decoder")


def synthetic_weights(width, latent=128, fft=4096, seed=0):
    """Random F32 weights with the checkpoint's names and the shapes SpecDecoder(C0=width) has."""
    rng = np.random.default_rng(seed)
    w = {}

    def conv(name, out, kh, kw, inp, gain=1.0):
        fan = kh * kw * inp
        shape = (out, inp) if kh == kw == 1 and name.startswith("bottleneck") else (out, kh, kw, inp)
        if name.endswith("projection"):
            shape = (out, inp)
        w[f"{name}.weight"] = (rng.standard_normal(shape) * gain / math.sqrt(fan)).astype(np.float32)
        w[f"{name}.bias"] = (rng.standard_normal(out) * 0.05).astype(np.float32)

    def snake(name, n):
        w[f"{name}.alpha"] = rng.uniform(0.5, 2.0, n).astype(np.float32)
        w[f"{name}.inverse_beta"] = rng.uniform(0.2, 1.0, n).astype(np.float32)

    wide = 64 * width
    snake("bottleneck_block.act", latent)
    snake("bottleneck_block.act2", wide)
    conv("bottleneck_block.conv1", wide, 1, 1, latent)
    conv("bottleneck_block.conv2", wide, 1, 1, wide)
    conv("bottleneck_block.shortcut", wide, 1, 1, latent)
    bins = fft // 2

    def block(name, inp, out, stride, nbins):
        kt, kf = (max(3, 2 * s) for s in stride)
        snake(f"{name}.act", nbins)
        conv(f"{name}.conv1", out, 3, 3, inp)
        conv(f"{name}.projection", out, 1, 1, inp)
        # The transposed convolution writes each output from kernel / stride taps.
        conv(f"{name}.transposed_conv", out, kt, kf, out, gain=math.sqrt(stride[0] * stride[1]))

    block("pre_split_block", 8 * width, 16 * width, (1, 1), bins // 256)
    for i, (im, om, st, fd) in enumerate(SPECS):
        block(f"decoder_stream.{i}", im * width, om * width, st, bins // fd)
    conv("output_conv", 2, 7, 7, width)
    return w


def _snake_plain(inputs, template, **_):
    # snake_per_frequency: bin = (index / CHANNELS) % BINS; wave = sin(x * alpha[bin]);
    # y = fma(inverse_beta[bin] * wave, wave, x).
    x, alpha, inverse_beta = inputs
    wave = mx.sin(x * alpha[:, None])
    return [x + (inverse_beta[:, None] * wave) * wave]


def _interleave_plain(inputs, template, output_shapes, **_):
    # interleave_frequency_phases: output phase p < STRIDE / 2 of input bin f comes from
    # low[.., f, p % group, c], the rest from high, plus shortcut[.., f, c] (bias included).
    low, high, shortcut = inputs
    values = dict(template)
    stride, channels = values["STRIDE"], values["CHANNELS"]
    group = stride // 2
    b, t, f, _ = low.shape
    phases = mx.concatenate(
        [low.reshape(b, t, f, group, channels), high.reshape(b, t, f, group, channels)], axis=3
    )
    return [(phases + shortcut[:, :, :, None, :]).reshape(output_shapes[0])]


def _overlap_add_plain(frames, samples, fft, hop):
    # decoder_istft_overlap_add: sample' = index + FFT/2; frames first..last cover it;
    # audio = sum(frame * w) / sum(w * w), w = 0.5 - 0.5 cos(2 pi t / FFT), in frame order.
    frames = np.array(frames, dtype=np.float32)
    window = np.array(0.5 - 0.5 * mx.cos(mx.arange(fft, dtype=mx.float32) * (2 * math.pi / fft)))
    channels, count, _ = frames.shape
    sample = np.arange(samples, dtype=np.int64) + fft // 2
    first = np.maximum(0, (sample - fft + hop) // hop)
    last = np.minimum(count - 1, sample // hop)
    signal = np.zeros((channels, samples), np.float32)
    norm = np.zeros(samples, np.float32)
    for j in range(-(-fft // hop) + 1):
        frame = first + j
        live = frame <= last
        f = np.where(live, frame, 0)
        offset = np.where(live, sample - f * hop, 0)
        w = np.where(live, window[offset], np.float32(0))
        signal += np.where(live, frames[:, f, offset] * w, np.float32(0))
        norm += w * w
    return mx.array(signal / norm)


def cpu_decoder(ad, assets):
    class CpuDecoder(ad.AceMusicFlashAudioDecoder):
        def _decode_chunks(self, chunks):
            """Upstream _decode_chunks with the CPU irfft and the plain overlap-add."""
            count, frames, _ = chunks.shape
            spectrum = self._spectrum(chunks.astype(self.dtype)).astype(mx.float32)
            bins = mx.pad(spectrum[..., 0] + 1j * spectrum[..., 1], [(0, 0), (0, 0), (0, 1)])
            signal = mx.fft.irfft(bins, n=self.config["fft_size"])
            audio = _overlap_add_plain(
                signal, frames * self.samples_per_latent, self.config["fft_size"], self.config["hop_size"]
            )
            return audio.reshape(2, count, -1).swapaxes(0, 1)

    decoder = CpuDecoder(assets, dtype=mx.float32)
    assert not decoder.tensor and not decoder.compile_blocks
    decoder.snake_kernel = _snake_plain
    decoder.interleave_kernel = _interleave_plain
    return decoder


# name: (config overrides, latent frames, start_sample)
CONFIGS = {
    "w4": dict(width=4, chunk_frames=128, chunk_overlap=32),
    "w8": dict(width=8, chunk_frames=24, chunk_overlap=6),
}
CASES = [
    # one exact chunk; three chunks (the last end-aligned) from 0 and from inside chunk 0's
    # stable range; a start past chunk 0's stable end (chunk 0 skipped); a short window;
    # whole-hop multiple (no end-aligned extra chunk)
    ("w4", "single", 128, 0),
    ("w4", "multi", 300, 0),
    ("w4", "multi_start", 300, 96 * 1920 + 12345),
    ("w4", "skip_first", 300, 112 * 1920 + 7),
    ("w4", "short", 50, 0),
    ("w4", "exact_hops", 224, 1),
    ("w8", "many", 101, 0),
    ("w8", "many_start", 101, 40 * 1920 + 999),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    ad = load_upstream(args.ref)
    decoders = {}
    for name, overrides in CONFIGS.items():
        model = out / name
        model.mkdir(parents=True, exist_ok=True)
        config = dict(
            latent_channels=128, fft_size=4096, hop_size=480, samples_per_latent=1920, **overrides
        )
        (model / "config.json").write_text(json.dumps(config))
        save_file(synthetic_weights(config["width"], seed=len(decoders)), str(model / "weights.safetensors"))
        decoders[name] = cpu_decoder(ad, model)
    rng = np.random.default_rng(1234)
    cases = []
    for config, case, frames, start in CASES:
        latent = rng.standard_normal((frames, 128)).astype(np.float32)
        np.save(out / f"{case}.npy", latent)
        pcm = np.array(decoders[config].decode(mx.array(latent), start_sample=start))
        np.save(out / f"{case}.ref.npy", pcm)
        cases.append(dict(case=case, model=str(out / config), frames=frames, start=start))
        print(f"{case}: {frames} frames from {start}: {pcm.shape[0]} samples, peak {np.abs(pcm).max():.4g}")
    (out / "cases.json").write_text(json.dumps(cases, indent=1))


if __name__ == "__main__":
    main()
