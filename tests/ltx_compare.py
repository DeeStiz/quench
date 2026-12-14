"""Compare every decoded frame and the complete audio track of two LTX exports."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np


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
    args = parser.parse_args()
    compare(args.reference.resolve(), args.candidate.resolve())
