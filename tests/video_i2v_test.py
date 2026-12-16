#!/usr/bin/env python3
"""End-to-end GPU test for LTX-2.5 quality presets, image_b64 I2V, and
one-shot FLUX.2 Klein -> LTX-2.5 (init_image) video generation.

Run inside an approved exclusive GPU window:
  quench-build gpu --consumers-paused -- python3.15 tests/video_i2v_test.py
"""

import argparse
import base64
import http.client
import json
import struct
import subprocess
import sys
import time
from pathlib import Path


def http_req(host, port, method, path, body=None, headers=None, timeout=600):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    ct = resp.getheader("Content-Type", "")
    conn.close()
    return resp.status, ct, raw


def http_json(host, port, method, path, payload=None, timeout=600):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    st, _, raw = http_req(host, port, method, path, body, headers, timeout)
    return st, json.loads(raw.decode("utf-8"))


def wait_health(host, port, proc, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with {proc.returncode}")
        try:
            st, body = http_json(host, port, "GET", "/health", timeout=2)
            if st == 200 and body.get("status") == "ok":
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("server did not become healthy")


def check_png_dims(png_bytes):
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    assert png_bytes[12:16] == b"IHDR", "missing PNG IHDR"
    return struct.unpack(">II", png_bytes[16:24])


def check_mp4(mp4_bytes):
    assert len(mp4_bytes) > 4096, f"MP4 too small: {len(mp4_bytes)}"
    assert b"ftyp" in mp4_bytes[:32], "missing MP4 ftyp header"


def main():
    home = Path.home()
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="build/quench-server")
    p.add_argument("--metallib", default="build/stages.metallib")
    p.add_argument("--port", type=int, default=18112)
    p.add_argument(
        "--chat-model",
        default=str(home / "models" / "mlx-community" / "Qwen3.5-4B-4bit"),
    )
    p.add_argument(
        "--image-model", default=str(home / "models" / "FLUX.2-klein-4B")
    )
    p.add_argument("--video-model", default=str(home / "models" / "LTX-2.5"))
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        args.server,
        args.chat_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-name",
        "chat-small",
        "--image-model",
        f"flux2-klein={args.image_model}",
        "--video-model",
        f"ltx-2.5={args.video_model}",
        "--gpu-budget-gib",
        "48",
        "--capacity",
        "4096",
        "--parallel",
        "4",
        "--keep-warm",
        "0",
        "--no-reuse",
        "--metallib",
        args.metallib,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    try:
        wait_health("127.0.0.1", args.port, proc)

        # 1. Verify video model metadata advertises I2V + mlx-q6 + 768x512 defaults.
        st, info = http_json("127.0.0.1", args.port, "GET", "/v1/models/ltx-2.5")
        assert st == 200, info
        q = info["quench"]
        assert "image_to_video" in q["capabilities"], q
        assert q["default_sampler"] == "mlx-q6", q
        assert q["default_size"] == "768x512", q
        print("Metadata OK:", q)

        # 2. Verify 400 validation paths cleanly reject bad arguments.
        st, err = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            {"model": "ltx-2.5", "prompt": "x", "quality": "ultra"},
        )
        assert st == 400, (st, err)
        st, err = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            {
                "model": "ltx-2.5",
                "prompt": "x",
                "image_b64": "AAAA",
                "init_image": True,
            },
        )
        assert st == 400, (st, err)
        st, err = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            {"model": "ltx-2.5", "prompt": "x", "image_b64": "bm90LWEtcG5n"},
        )
        assert st == 400, (st, err)
        print("Validation checks OK (400 on bad quality / conflict / bad image)")

        # 3. One-shot FLUX.2 Klein -> LTX-2.5 (high quality, 768x512, mlx-q6 single-stage).
        print("\n=== Phase 1: One-shot init_image=flux2-klein -> LTX-2.5 (quality=high, 768x512, 2s) ===")
        t0 = time.monotonic()
        st, data = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            {
                "model": "ltx-2.5",
                "init_image": "flux2-klein",
                "image_prompt": (
                    "Photorealistic close-up macro photo of a glossy red ceramic teapot "
                    "centered on a warm oak table in crisp morning sunlight, dark softly "
                    "blurred kitchen background, clean spout pointing right, crisp ceramic glaze"
                ),
                "prompt": (
                    "Static close-up film shot of the glossy red ceramic teapot on the oak "
                    "table. A narrow curl of white steam rises steadily from the very tip of "
                    "the teapot spout into the morning sunlight while the dark background "
                    "stays completely still. Gentle simmering kettle sound."
                ),
                "quality": "high",
                "seconds": 2,
                "seed": 42,
                "return_first_frame": True,
            },
        )
        wall1 = time.monotonic() - t0
        assert st == 200, (st, data)
        meta1 = data["quench"]
        assert meta1["width"] == 768 and meta1["height"] == 512, meta1
        assert meta1["quality"] == "high", meta1
        assert meta1["sampler"] == "mlx-q6", meta1
        assert meta1["two_stage"] is False, meta1
        assert meta1["i2v"] is True, meta1
        assert meta1["init_image_model"] == "flux2-klein", meta1
        assert meta1["first_frame_s"] > 0 and meta1["video_s"] > 0, meta1

        ff_png = base64.b64decode(meta1["first_frame_b64"])
        assert check_png_dims(ff_png) == (768, 512)
        mp4_1 = base64.b64decode(data["data"][0]["b64_json"])
        check_mp4(mp4_1)
        print(
            f"Phase 1 OK: 768x512 high/mlx-q6 single-stage I2V "
            f"(first_frame={meta1['first_frame_s']:.2f}s, video={meta1['video_s']:.2f}s, "
            f"wall={wall1:.2f}s, mp4={len(mp4_1)} bytes)"
        )
        if out_dir:
            (out_dir / "teapot_first_frame.png").write_bytes(ff_png)
            (out_dir / "teapot_init_image_high.mp4").write_bytes(mp4_1)

        # 4. Explicit image_b64 with mismatched aspect ratio (512x512 -> 768x512 center-crop)
        #    and balanced default preset + raw MP4 response_format.
        print("\n=== Phase 2: Explicit image_b64 (512x512 -> 768x512 crop) + balanced preset + raw MP4 ===")
        st, img_data = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/images/generations",
            {
                "model": "flux2-klein",
                "prompt": "A glossy red ceramic teapot on a wooden table in morning light",
                "size": "512x512",
                "seed": 19,
            },
        )
        assert st == 200, (st, img_data)
        src_b64 = "data:image/png;base64," + img_data["data"][0]["b64_json"]

        t1 = time.monotonic()
        st, ct, mp4_2 = http_req(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            json.dumps(
                {
                    "model": "ltx-2.5",
                    "image_b64": src_b64,
                    "prompt": "Static shot of the red ceramic teapot; thin white steam curls upward from the spout tip in sunlight.",
                    "seconds": 2,
                    "seed": 19,
                    "response_format": "mp4",
                }
            ).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        wall2 = time.monotonic() - t1
        assert st == 200 and "video/mp4" in ct, (st, ct, mp4_2[:200])
        check_mp4(mp4_2)
        print(
            f"Phase 2 OK: explicit 512x512->768x512 data-URI I2V (balanced default, raw MP4) "
            f"in {wall2:.2f}s ({len(mp4_2)} bytes)"
        )
        if out_dir:
            (out_dir / "teapot_explicit_i2v_balanced.mp4").write_bytes(mp4_2)

        print("\nALL VIDEO QUALITY + I2V TESTS PASSED")
    finally:
        proc.terminate()
        try:
            _, err_log = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err_log = proc.communicate()
        if err_log:
            sys.stderr.write("--- server stderr ---\n" + err_log + "\n")


if __name__ == "__main__":
    main()
