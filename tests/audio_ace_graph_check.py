"""CPU check of the ACE decoder graph's composition (no GPU, no checkpoint).

Usage: python tests/audio_ace_graph_check.py WORK_DIR
(WORK_DIR from tests/audio_ace_reference.py: synthetic weights, latents and
upstream PCM.)

Replays the op sequence src/ace_decoder.c records -- the swaps, snake
indexing, bias and shortcut placement, the transposed convolutions as
ConvTranspose2d, the narrow head and the centred iSTFT -- in float64 NumPy,
using the same references the GPU kernels and the CPU iSTFT are tested
against (tests/audio_dsp_test.py), and compares single-chunk windows with
upstream's MLX decoder. It checks that the decomposition matches upstream;
it does not run the C code (tests/audio_ace_parity_test.py does, on the GPU).
"""

import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_dsp_test import conv_reference, irfft_reference, istft_reference  # noqa: E402

SPECS = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]


def snake(x, w, name, inner_axis_bins):
    a, b = w[f"{name}.alpha"].astype(np.float64), w[f"{name}.inverse_beta"].astype(np.float64)
    if inner_axis_bins:  # per frequency bin of [B, T, F, C]
        a, b = a[:, None], b[:, None]
    return x + b * np.sin(a * x) ** 2


def block(x, w, name, stride):
    cin = x.shape[-1]
    proj = w[f"{name}.projection.weight"]
    cout = proj.shape[0]
    skip = conv_reference(x, proj.reshape(cout, 1, 1, cin), w[f"{name}.projection.bias"], (0, 0), (1, 1), False,
                          x.shape[1:3])
    x = snake(x, w, f"{name}.act", True)
    h = conv_reference(x, w[f"{name}.conv1.weight"], w[f"{name}.conv1.bias"], (1, 1), (1, 1), False, x.shape[1:3])
    h = snake(h, w, f"{name}.act", True)
    tw = w[f"{name}.transposed_conv.weight"]
    kt, kf = tw.shape[1:3]
    pad = ((kt - stride[0]) // 2, (kf - stride[1]) // 2)
    out_hw = (x.shape[1] * stride[0], x.shape[2] * stride[1])
    y = conv_reference(h, tw, w[f"{name}.transposed_conv.bias"], pad, stride, True, out_hw)
    return y + skip.repeat(stride[0], axis=1).repeat(stride[1], axis=2)


def decode_chunk(w, config, latent):
    T, D = latent.shape
    C0 = config["width"]
    lat = latent.astype(np.float64)[None, :, None, :]  # [1, T, 1, D]

    def linear(x, name, residual=None):
        weight = w[f"{name}.weight"]
        y = conv_reference(x, weight.reshape(weight.shape[0], 1, 1, -1), w[f"{name}.bias"], (0, 0), (1, 1), False,
                           x.shape[1:3])
        return y if residual is None else y + residual

    h = linear(snake(lat, w, "bottleneck_block.act", False), "bottleneck_block.conv1")
    h = snake(h, w, "bottleneck_block.act2", False)
    bn = linear(h, "bottleneck_block.conv2", linear(lat, "bottleneck_block.shortcut"))
    x = bn.reshape(T, 8 * C0, 8).transpose(0, 2, 1)[None]  # swap [T, 8C0, 8] -> [T, 8, 8C0]
    x = block(x, w, "pre_split_block", (1, 1))
    x = x.reshape(1, T * 8, 2, 8 * C0).transpose(0, 2, 1, 3).reshape(2, T, 8, 8 * C0)
    for i, stride in enumerate(SPECS):
        x = block(x, w, f"decoder_stream.{i}", stride)
    spec = conv_reference(x, w["output_conv.weight"], w["output_conv.bias"], (3, 3), (1, 1), False, x.shape[1:3])
    n, hop = config["fft_size"], config["hop_size"]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    out = []
    for ch in range(2):
        blocks = irfft_reference(spec[ch, ..., 0] + 1j * spec[ch, ..., 1], n)
        out.append(istft_reference(blocks, n, hop, window, 0, T * config["samples_per_latent"]))
    return np.stack(out, axis=1)


def main():
    work = Path(sys.argv[1])
    cases = json.loads((work / "cases.json").read_text())
    checked = 0
    for case in cases:
        model = Path(case["model"])
        config = json.loads((model / "config.json").read_text())
        if case["start"] or case["frames"] > config["chunk_frames"]:
            continue  # single-chunk windows only: the chunk loop is C code
        w = load_file(str(model / "weights.safetensors"))
        got = decode_chunk(w, config, np.load(work / f"{case['case']}.npy"))
        ref = np.load(work / f"{case['case']}.ref.npy").astype(np.float64)
        err = np.abs(got - ref)
        snr = 10 * np.log10(np.sum(ref ** 2) / np.sum(err ** 2))
        print(f"{case['case']}: graph replay vs upstream: max abs error {err.max():.3e} "
              f"(peak {np.abs(ref).max():.3f}), SNR {snr:.1f} dB")
        assert got.shape == ref.shape and snr > 100 and err.max() < 1e-4 * np.abs(ref).max()
        checked += 1
    assert checked
    print(f"graph replay: {checked} single-chunk windows match upstream")


if __name__ == "__main__":
    main()
