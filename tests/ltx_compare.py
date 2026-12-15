"""Compare every decoded frame and the complete audio track of two LTX exports."""
import argparse
import filecmp
import json
import math
import re
from pathlib import Path
import subprocess


def read_steps(path):
    steps = []
    for line in path.read_text().splitlines():
        if not line.startswith("LTX step "):
            continue
        match = re.fullmatch(r"LTX step (\d+)/8 ([0-9]+\.[0-9]+) s", line)
        if not match or int(match[1]) != len(steps) + 1:
            raise ValueError(f"{path} has invalid step data")
        elapsed = float(match[2])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{path} has invalid step duration")
        steps.append(elapsed)
    if len(steps) != 8:
        raise ValueError(f"{path} must contain one eight-step run")
    return steps


def probe(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))["streams"]
    video, audio = streams
    if video["avg_frame_rate"] != "24/1" or audio["sample_rate"] != "48000":
        raise ValueError("expected LTX video at 24 fps with 48 kHz audio")
    return int(video["nb_frames"]), video["height"], video["width"], 3


def decode(path, *options):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-xerror",
                                    "-i", path, *options, "-"])


def compare(reference, candidate):
    import numpy as np

    shape = probe(reference)
    if shape != probe(candidate):
        raise ValueError("frame counts or dimensions differ")
    paths = [reference, candidate]
    audio = [decode(p, "-vn", "-f", "f32le") for p in paths]
    if not audio[0] or audio[0] != audio[1]:
        raise ValueError("decoded audio differs")
    args = ["-an", "-pix_fmt", "rgb24", "-f", "rawvideo"]
    a, b = [np.frombuffer(decode(p, *args), np.uint8).reshape(shape) for p in paths]
    worst = 0
    total = 0
    for x, y in zip(a, b, strict=True):
        mse = float(np.mean(np.square(np.subtract(x, y, dtype=np.float32))))
        total += mse
        worst = max(worst, mse)

    def psnr(mse):
        return 10 * math.log10(255**2 / mse) if mse else math.inf

    overall = psnr(total / len(a))
    print(f"{len(a)} frames, RGB PSNR {overall:.2f} dB, worst frame {psnr(worst):.2f} dB, identical audio")
    if overall < 35 or psnr(worst) < 30:
        raise ValueError("excessive difference from the reference decoder")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--step-logs", nargs=2, type=Path, metavar=("BASE", "TEST"),
                        help="require byte-identical MP4s and compare eight-step timings")
    args = parser.parse_args()
    if args.step_logs:
        if not filecmp.cmp(args.reference, args.candidate, shallow=False):
            parser.error("sampler comparison requires byte-identical MP4s")
        for path in args.step_logs:
            steps = read_steps(path)
            print(f"{path} step 1 {steps[0]:.4f} s, steps 2-8 {sum(steps[1:]):.4f} s, "
                  f"all eight {sum(steps):.4f} s")
    compare(args.reference.resolve(), args.candidate.resolve())
