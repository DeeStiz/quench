"""Decode and check a Quench MP4. This verifies transport, not semantic sync."""
import argparse
from array import array
import json
import math
from pathlib import Path
import subprocess


def verify(path, seconds):
    src = str(path.resolve())
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_streams", src]))
    picture, sound = data["streams"]
    if (picture["codec_name"] != "h264" or picture["avg_frame_rate"] != "24/1"
            or sound["codec_name"] != "aac"):
        raise ValueError("expected 24 fps H.264 and AAC")
    for stream in (picture, sound):
        if abs(float(stream["duration"]) - seconds) > 1/24 or abs(float(stream["start_time"])) > 1/24:
            raise ValueError("stream timing outside one frame")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", src]
    decoded = subprocess.check_output(cmd + ["-an", "-f", "framemd5", "-"]).splitlines()
    hashes = [line.rsplit(b",", 1)[-1] for line in decoded if not line.startswith(b"#")]
    if len(hashes) != 24 * seconds or len(set(hashes)) < 2:
        raise ValueError("missing or static frames")
    samples = array("f", subprocess.check_output(cmd + ["-vn", "-f", "f32le", "-"]))
    if not samples or not all(map(math.isfinite, samples)) or not any(samples):
        raise ValueError("missing, non-finite or silent audio")
    rms = math.sqrt(sum(x*x for x in samples) / len(samples))
    db = 20 * math.log10(rms)
    print(f'{picture["width"]}x{picture["height"]}, {len(set(hashes))}/{len(hashes)} distinct frames, '
          f'{sound["channels"]} channels at {sound["sample_rate"]} Hz, {db:.1f} dBFS RMS')
    return db


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("seconds", type=int)
    args = parser.parse_args()
    verify(args.path, args.seconds)
