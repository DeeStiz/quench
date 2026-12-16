#!/usr/bin/env python3
"""End-to-end GPU test for all quench-server lanes:
  1. 3-way simultaneous Chat (Metal 4) + Image (MLX C) + Voice TTS/ASR (CPU ONNX)
  2. 2K (2048x2048) FLUX.2 Klein 4B generation with auto-eviction headroom
  3. LTX-2.5 native MLX C audio-video (512x512, 2s, two-stage) + clean reload

Run inside an approved exclusive GPU window:
  quench-build gpu --consumers-paused -- python3.15 tests/multimodal_server_test.py
"""

import argparse
import base64
import http.client
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def http_req(host, port, method, path, body=None, headers=None, timeout=300):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    ct = resp.getheader("Content-Type", "")
    conn.close()
    return resp.status, ct, raw


def http_json(host, port, method, path, payload=None, timeout=300):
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


def multipart_wav(wav_bytes, model="qwen3-asr"):
    boundary = "----QuenchTestBoundary98765"
    parts = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n'
        f"{model}\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return f"multipart/form-data; boundary={boundary}", parts


def main():
    home = Path.home()
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="build/quench-server")
    p.add_argument("--metallib", default="build/stages.metallib")
    p.add_argument("--port", type=int, default=18110)
    p.add_argument(
        "--chat-model",
        default=str(home / "models" / "mlx-community" / "Qwen3.5-4B-4bit"),
    )
    p.add_argument(
        "--image-model", default=str(home / "models" / "FLUX.2-klein-4B")
    )
    p.add_argument(
        "--tts-model", default=str(home / "models" / "supertonic-2-quench")
    )
    p.add_argument(
        "--asr-model", default=str(home / "models" / "qwen3-asr-0.6b-onnx-int4")
    )
    p.add_argument("--video-model", default=str(home / "models" / "LTX-2.5"))
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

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
        "--tts-model",
        f"supertonic={args.tts_model}",
        "--asr-model",
        f"qwen3-asr={args.asr_model}",
        "--video-model",
        f"ltx-2.5={args.video_model}",
        "--gpu-budget-gib",
        "32",
        "--capacity",
        "4096",
        "--parallel",
        "6",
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

        # 1. Verify unified catalog across all 5 lanes.
        st, cat = http_json("127.0.0.1", args.port, "GET", "/v1/models")
        assert st == 200, cat
        by_id = {m["id"]: m["quench"] for m in cat["data"]}
        assert by_id["chat-small"]["lane"] == "llm"
        assert by_id["flux2-klein"]["lane"] == "image"
        assert by_id["flux2-klein"]["max_size"] == 2048
        assert by_id["supertonic"]["lane"] == "tts"
        assert by_id["qwen3-asr"]["lane"] == "asr"
        assert by_id["ltx-2.5"]["lane"] == "video"
        print("Catalog OK (5 lanes):", list(by_id.keys()))

        # 2. 3-way simultaneous: Chat (Metal 4) + Image 512x512 (MLX C) + Voice TTS->ASR (CPU)
        print("\n=== Phase 1: 3-Way Simultaneous Chat + Image + Voice (TTS -> ASR) ===")
        barrier = threading.Barrier(3)
        res = {}
        errs = []

        def do_chat():
            try:
                barrier.wait()
                t0 = time.monotonic()
                st, data = http_json(
                    "127.0.0.1",
                    args.port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "chat-small",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Write 120 words about Siberian huskies.",
                            }
                        ],
                        "temperature": 0,
                        "max_tokens": 180,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert st == 200, data
                res["chat"] = (time.monotonic() - t0, data)
            except Exception as exc:
                errs.append(("chat", exc))

        def do_img():
            try:
                barrier.wait()
                t0 = time.monotonic()
                st, data = http_json(
                    "127.0.0.1",
                    args.port,
                    "POST",
                    "/v1/images/generations",
                    {
                        "model": "flux2-klein",
                        "prompt": "A playful siberian husky in snow",
                        "size": "512x512",
                        "seed": 7,
                    },
                )
                assert st == 200, data
                png = base64.b64decode(data["data"][0]["b64_json"])
                assert png[:8] == b"\x89PNG\r\n\x1a\n"
                res["img"] = (time.monotonic() - t0, data["quench"], len(png))
            except Exception as exc:
                errs.append(("img", exc))

        def do_voice():
            try:
                barrier.wait()
                t0 = time.monotonic()
                st1, ct1, wav = http_req(
                    "127.0.0.1",
                    args.port,
                    "POST",
                    "/v1/audio/speech",
                    json.dumps(
                        {
                            "model": "supertonic",
                            "input": "Two Siberian huskies are playing in the snow.",
                        }
                    ).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
                t_tts = time.monotonic() - t0
                assert st1 == 200 and "audio/wav" in ct1, (st1, ct1)
                assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"

                ct_mp, mp_body = multipart_wav(wav, "qwen3-asr")
                t1 = time.monotonic()
                st2, _, raw2 = http_req(
                    "127.0.0.1",
                    args.port,
                    "POST",
                    "/v1/audio/transcriptions",
                    mp_body,
                    {"Content-Type": ct_mp},
                )
                t_asr = time.monotonic() - t1
                assert st2 == 200, (st2, raw2)
                asr = json.loads(raw2.decode("utf-8"))
                assert asr["text"].strip(), asr
                res["voice"] = (t_tts, t_asr, len(wav), asr["text"])
            except Exception as exc:
                errs.append(("voice", exc))

        threads = [
            threading.Thread(target=fn) for fn in (do_chat, do_img, do_voice)
        ]
        wt0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall3 = time.monotonic() - wt0
        if errs:
            raise RuntimeError(f"3-way errors: {errs}")
        ct, cdata = res["chat"]
        it, imeta, ilen = res["img"]
        tt, at, wlen, transcript = res["voice"]
        print(
            f"3-way wall:  {wall3:.2f}s total | "
            f"chat {ct:.2f}s ({cdata['usage']['completion_tokens']} tok) | "
            f"image {it:.2f}s (concurrent={imeta['concurrent_with_llm']}, {ilen}B) | "
            f"TTS {tt:.2f}s ({wlen}B WAV) -> ASR {at:.2f}s: {transcript!r}"
        )

        # 3. 2K (2048x2048) FLUX.2 Klein 4B image generation!
        print("\n=== Phase 2: 2K (2048x2048) FLUX.2 Klein 4B ===")
        t0 = time.monotonic()
        st, d2k = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/images/generations",
            {
                "model": "flux2-klein",
                "prompt": "A red husky sitting on top of a black and white siberian husky",
                "size": "2048x2048",
                "seed": 42,
            },
            timeout=300,
        )
        t2k = time.monotonic() - t0
        assert st == 200, d2k
        png2k = base64.b64decode(d2k["data"][0]["b64_json"])
        assert png2k[:8] == b"\x89PNG\r\n\x1a\n"
        w2k, h2k = struct.unpack(">II", png2k[16:24])
        assert (w2k, h2k) == (2048, 2048), (w2k, h2k)
        m2k = d2k["quench"]
        print(
            f"2K image:    {w2k}x{h2k} in {t2k:.2f}s "
            f"(enc {m2k['encode_s']:.2f}s, sample {m2k['sample_s']:.2f}s, "
            f"dec {m2k['decode_s']:.2f}s, peak MLX {m2k['peak_mlx_gib']:.2f} GiB, "
            f"{len(png2k)/1e6:.2f} MB PNG)"
        )
        if args.out_dir:
            outp = Path(args.out_dir) / "husky_2k.png"
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_bytes(png2k)
            print(f"Saved 2K:    {outp}")

        # 4. LTX-2.5 native MLX C audio-video (512x512, 2s, two-stage mlx-q4)
        print("\n=== Phase 3: LTX-2.5 Video (512x512, 2s, two-stage mlx-q4) ===")
        t0 = time.monotonic()
        st, vdata = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/videos/generations",
            {
                "model": "ltx-2.5",
                "prompt": "A red ceramic teapot steaming gently on a rustic oak table in golden morning sunlight, subtle kitchen ambiance",
                "size": "512x512",
                "seconds": 2,
                "seed": 42,
                "sampler": "mlx-q4",
                "two_stage": True,
                "response_format": "b64_json",
            },
            timeout=300,
        )
        tvid = time.monotonic() - t0
        assert st == 200, vdata
        mp4 = base64.b64decode(vdata["data"][0]["b64_json"])
        assert b"ftyp" in mp4[:32], "invalid MP4 header"
        vm = vdata["quench"]
        print(
            f"LTX-2.5:     {vm['width']}x{vm['height']} {vm['seconds']}s "
            f"({vm['sampler']}, two_stage={vm['two_stage']}) in {tvid:.2f}s "
            f"({len(mp4)/1e6:.2f} MB MP4)"
        )
        if args.out_dir:
            vout = Path(args.out_dir) / "ltx_teapot.mp4"
            vout.write_bytes(mp4)
            print(f"Saved MP4:   {vout}")

        # Confirm LLM transparently reloads after video eviction!
        t0 = time.monotonic()
        st, post = http_json(
            "127.0.0.1",
            args.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "chat-small",
                "messages": [{"role": "user", "content": "Say OK"}],
                "temperature": 0,
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert st == 200, post
        reply = post["choices"][0]["message"]["content"].strip()
        print(f"Post-video LLM reload + reply in {time.monotonic()-t0:.2f}s: {reply!r}")
        print("\nALL MULTIMODAL LANES (CHAT + 2K IMAGE + TTS/ASR + LTX-2.5 VIDEO) PASSED!")
    finally:
        proc.terminate()
        try:
            _, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
        for line in err.splitlines():
            if any(
                k in line
                for k in (
                    "serving ",
                    "lane ready",
                    "evicted",
                    "reloaded",
                    "image ",
                    "tts ",
                    "asr ",
                    "video ",
                    "prompt ",
                )
            ):
                print("  [server]", line)


if __name__ == "__main__":
    main()
