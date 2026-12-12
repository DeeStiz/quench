"""quench-decode against upstream's MLX audio decoder on synthetic weights.

Usage:
    python tests/audio_ace_parity_test.py --ref ~/Worktrees/ace-music-ref \
        --decode build/quench-decode --metallib build/stages.metallib [--work DIR]

Runs tests/audio_ace_reference.py (upstream on the CPU, random small-width
weights with the checkpoint's tensor names) into a work directory, then decodes
every case with build/quench-decode on the GPU (float32 WAV, plus one PCM16
run) and compares the samples. No checkpoint is read.

Tolerance, not bit-exactness: both sides compute in F32, but the GPU sums
each convolution in a different order (64x64 simdgroup tiles against MLX's CPU
convolution), uses Metal's sin and vDSP's FFT against libm and pocketfft, and
the differences pass through nine conv layers, a 2048-bin inverse FFT and a
window-normalised overlap-add. A few F32 ulps per op give relative errors of
1e-6 to 1e-5; the gates are SNR >= 100 dB and max error <= 1e-4 of the peak,
far below the 16-bit quantisation step (3e-5 of full scale) the output is
listened through, and far above what a wrong tap, phase, chunk or sample
offset produces (those give SNR near 0 dB).
"""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_wav(path):
    data = Path(path).read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    pos, fmt, samples = 12, None, None
    while pos < len(data):
        tag, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif tag == b"data":
            samples = body
        pos += 8 + size + (size & 1)
    tag, channels, rate, _, block, bits = fmt
    assert channels == 2 and rate == 48000
    if tag == 3:
        return np.frombuffer(samples, "<f4").reshape(-1, 2), "float"
    assert tag == 1 and bits == 16
    return np.frombuffer(samples, "<i2").reshape(-1, 2), "pcm16"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--metallib", required=True)
    parser.add_argument("--work")
    args = parser.parse_args()
    work = Path(args.work or tempfile.mkdtemp(prefix="ace-audio-", dir=os.environ.get("TMPDIR")))
    if not (work / "cases.json").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "audio_ace_reference.py"), "--ref", args.ref,
                        "--out", str(work)], check=True)
    cases = json.loads((work / "cases.json").read_text())
    failures = 0
    for case in cases:
        name = case["case"]
        ref = np.load(work / f"{name}.ref.npy")
        out = work / f"{name}.wav"
        run = subprocess.run([args.decode, "--model", case["model"], "--latent", str(work / f"{name}.npy"),
                              "-o", str(out), "--start-sample", str(case["start"]), "--metallib", args.metallib],
                             capture_output=True, text=True)
        if run.returncode:
            print(f"{name}: quench-decode failed ({run.returncode}): {run.stderr.strip()}")
            failures += 1
            continue
        got, kind = read_wav(out)
        assert kind == "float"
        if got.shape != ref.shape:
            print(f"{name}: {got.shape[0]} samples, expected {ref.shape[0]}")
            failures += 1
            continue
        err = np.abs(got.astype(np.float64) - ref)
        snr = 10 * np.log10(np.sum(ref.astype(np.float64) ** 2) / max(np.sum(err ** 2), 1e-300))
        peak = np.abs(ref).max()
        ok = snr >= 100 and err.max() <= 1e-4 * peak
        failures += not ok
        print(f"{name}: {case['frames']} frames from sample {case['start']}: {got.shape[0]} samples, "
              f"max abs error {err.max():.3e} (peak {peak:.3f}), SNR {snr:.1f} dB "
              f"{'ok' if ok else 'FAIL'}  [{run.stderr.strip().splitlines()[-1]}]")
        if name == "multi":
            # A seek deep into the end-aligned chunk must be bit-exact, even
            # at a non-hop boundary and for a single remaining stereo sample.
            for flags in ([], ["--fast-decoder"]):
                cmd = [args.decode, "--model", case["model"], "--latent",
                       str(work / f"{name}.npy"), "--metallib", args.metallib, *flags]
                full = got
                if flags:
                    subprocess.run([*cmd, "-o", str(out)], check=True)
                    full, kind = read_wav(out)
                    assert kind == "float" and full.shape == got.shape and np.isfinite(full).all()
                for start in (len(got) - 41731, len(got) - 1):
                    suffix = work / "suffix.wav"
                    subprocess.run([*cmd, "-o", str(suffix), "--start-sample", str(start)], check=True)
                    pcm, kind = read_wav(suffix)
                    assert kind == "float" and pcm.tobytes() == full[start:].tobytes()
    # PCM16: the same samples quantised as np.rint(x * 32768).clip(-32768, 32767).
    case = cases[0]
    name = case["case"]
    out = work / f"{name}.pcm16.wav"
    subprocess.run([args.decode, "--model", case["model"], "--latent", str(work / f"{name}.npy"), "-o",
                    str(out), "--pcm16", "--metallib", args.metallib], check=True, capture_output=True)
    got, kind = read_wav(out)
    expect = np.rint(np.load(work / f"{name}.ref.npy").astype(np.float64) * 32768).clip(-32768, 32767)
    lsb = np.abs(got.astype(np.int64) - expect).max()
    ok = kind == "pcm16" and lsb <= 1
    failures += not ok
    print(f"{name} --pcm16: max difference {lsb} LSB from the quantised reference {'ok' if ok else 'FAIL'}")
    if failures:
        sys.exit(f"{failures} decoder parity failures")
    print(f"decoder parity: {len(cases)} cases ok")


if __name__ == "__main__":
    main()
