#!/usr/bin/env python3
"""End-to-end GPU test for concurrent LLM + Image lanes and budget eviction.

Run inside an approved exclusive GPU window:
  quench-build gpu --consumers-paused -- python3.15 tests/concurrent_lanes_test.py
"""

import argparse
import base64
import hashlib
import http.client
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def http_json(host, port, method, path, payload=None, timeout=180):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw.decode("utf-8"))


def stream_chat(host, port, model, prompt, max_tokens=220, timeout=180):
    t0 = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"chat HTTP {resp.status}: {err}")

    chunks = []
    token_times = []
    usage = None
    first_tok_t = None
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data: "):
            continue
        data = s[6:]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            delta = ch.get("delta", {})
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.monotonic()
                if first_tok_t is None:
                    first_tok_t = now
                token_times.append(now)
                chunks.append(piece)
    conn.close()
    t1 = time.monotonic()
    text = "".join(chunks)
    return {
        "t0": t0,
        "t_first": first_tok_t or t1,
        "t1": t1,
        "wall_s": t1 - t0,
        "ttft_s": (first_tok_t - t0) if first_tok_t else (t1 - t0),
        "text": text,
        "token_times": token_times,
        "usage": usage or {},
    }


def generate_image(host, port, model, prompt, size="512x512", seed=42, timeout=180):
    t0 = time.monotonic()
    status, data = http_json(
        host,
        port,
        "POST",
        "/v1/images/generations",
        {
            "model": model,
            "prompt": prompt,
            "size": size,
            "seed": seed,
            "response_format": "b64_json",
        },
        timeout=timeout,
    )
    t1 = time.monotonic()
    if status != 200:
        raise RuntimeError(f"image HTTP {status}: {data}")
    png = base64.b64decode(data["data"][0]["b64_json"])
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("invalid PNG signature")
    w, h = struct.unpack(">II", png[16:24])
    exp_w, exp_h = (int(x) for x in size.split("x"))
    if (w, h) != (exp_w, exp_h):
        raise RuntimeError(f"PNG size {w}x{h} != {exp_w}x{exp_h}")
    return {
        "t0": t0,
        "t1": t1,
        "wall_s": t1 - t0,
        "png": png,
        "sha256": hashlib.sha256(png).hexdigest(),
        "meta": data.get("quench", {}),
    }


def wait_health(host, port, proc, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with {proc.returncode}")
        try:
            status, body = http_json(host, port, "GET", "/health", timeout=2)
            if status == 200 and body.get("status") == "ok":
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("server did not become healthy in time")


def start_server(args, port, budget_gib, extra_flags=()):
    cmd = [
        args.server,
        args.chat_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-name",
        "chat-small",
        "--image-model",
        f"flux2-klein={args.image_model}",
        "--gpu-budget-gib",
        str(budget_gib),
        "--capacity",
        str(args.capacity),
        "--parallel",
        "4",
        "--keep-warm",
        "0",
        "--no-reuse",
        "--metallib",
        args.metallib,
        *extra_flags,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        wait_health("127.0.0.1", port, proc)
    except Exception:
        proc.terminate()
        out, err = proc.communicate(timeout=10)
        print(err, file=sys.stderr)
        raise
    return proc


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            _, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
    else:
        _, err = proc.communicate()
    return err


def main():
    home = Path.home()
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="build/quench-server")
    p.add_argument("--metallib", default="build/stages.metallib")
    p.add_argument(
        "--chat-model",
        default=str(home / "models" / "mlx-community" / "Qwen3.5-4B-4bit"),
    )
    p.add_argument(
        "--image-model", default=str(home / "models" / "FLUX.2-klein-4B")
    )
    p.add_argument("--port", type=int, default=18099)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--budget-gib", type=float, default=32.0)
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--size", default="512x512")
    p.add_argument("--save-png", default="")
    args = p.parse_args()

    chat_prompt = (
        "Explain in clear prose how Metal command queues and unified memory "
        "allow two independent neural networks to run on an Apple Silicon GPU. "
        "Write two concise paragraphs totaling about 240 words."
    )
    img_prompt = (
        "A red ceramic teapot on a weathered wooden oak table, warm golden "
        "studio lighting, shallow depth of field, high detail photography"
    )

    print("=== Phase 1: Co-resident & Simultaneous LLM + Image (budget "
          f"{args.budget_gib:.1f} GiB) ===")
    proc = start_server(args, args.port, args.budget_gib)
    try:
        status, catalog = http_json("127.0.0.1", args.port, "GET", "/v1/models")
        assert status == 200, catalog
        ids = {m["id"]: m["quench"] for m in catalog["data"]}
        assert "chat-small" in ids and ids["chat-small"]["lane"] == "llm"
        assert ids["chat-small"]["active"] is True
        assert "flux2-klein" in ids and ids["flux2-klein"]["lane"] == "image"
        assert "image_generation" in ids["flux2-klein"]["capabilities"]
        print(f"Catalog OK: {list(ids.keys())}")

        # 1. Solo Chat baseline
        solo_chat = stream_chat(
            "127.0.0.1", args.port, "chat-small", chat_prompt, args.max_tokens
        )
        ctok = solo_chat["usage"].get("completion_tokens", len(solo_chat["token_times"]))
        print(
            f"Solo chat:       {ctok} tok in {solo_chat['wall_s']:.2f}s "
            f"(TTFT {solo_chat['ttft_s']*1e3:.0f} ms, {ctok/solo_chat['wall_s']:.1f} tok/s)"
        )

        # 2. Solo Image #1 (cold load -> resident)
        cold_img = generate_image(
            "127.0.0.1", args.port, "flux2-klein", img_prompt, args.size, seed=42
        )
        m1 = cold_img["meta"]
        print(
            f"Solo image cold: {cold_img['wall_s']:.2f}s "
            f"(enc {m1['encode_s']:.2f}s, sample {m1['sample_s']:.2f}s, "
            f"dec {m1['decode_s']:.2f}s, peak MLX {m1['peak_mlx_gib']:.2f} GiB) "
            f"sha={cold_img['sha256'][:12]}"
        )

        # Verify both lanes show active=True in /v1/models
        _, cat2 = http_json("127.0.0.1", args.port, "GET", "/v1/models")
        ids2 = {m["id"]: m["quench"] for m in cat2["data"]}
        assert ids2["chat-small"]["active"] is True, ids2
        assert ids2["flux2-klein"]["active"] is True, ids2

        # 3. Solo Image #2 (warm resident)
        warm_img = generate_image(
            "127.0.0.1", args.port, "flux2-klein", img_prompt, args.size, seed=42
        )
        m2 = warm_img["meta"]
        print(
            f"Solo image warm: {warm_img['wall_s']:.2f}s "
            f"(enc {m2['encode_s']:.2f}s, sample {m2['sample_s']:.2f}s, "
            f"dec {m2['decode_s']:.2f}s, peak MLX {m2['peak_mlx_gib']:.2f} GiB) "
            f"sha={warm_img['sha256'][:12]}"
        )
        assert warm_img["sha256"] == cold_img["sha256"], "warm PNG differed from cold PNG"

        # 4. SIMULTANEOUS Chat + Image launched on a barrier
        barrier = threading.Barrier(2)
        results = {}
        errors = []

        def run_chat():
            try:
                barrier.wait()
                results["chat"] = stream_chat(
                    "127.0.0.1", args.port, "chat-small", chat_prompt, args.max_tokens
                )
            except Exception as exc:
                errors.append(("chat", exc))

        def run_img():
            try:
                barrier.wait()
                results["img"] = generate_image(
                    "127.0.0.1",
                    args.port,
                    "flux2-klein",
                    img_prompt,
                    args.size,
                    seed=42,
                )
            except Exception as exc:
                errors.append(("img", exc))

        t_chat = threading.Thread(target=run_chat)
        t_img = threading.Thread(target=run_img)
        wall_t0 = time.monotonic()
        t_chat.start()
        t_img.start()
        t_chat.join()
        t_img.join()
        wall_total = time.monotonic() - wall_t0

        if errors:
            raise RuntimeError(f"concurrent errors: {errors}")

        cc = results["chat"]
        ci = results["img"]
        overlap_start = max(cc["t0"], ci["t0"])
        overlap_end = min(cc["t1"], ci["t1"])
        overlap_s = max(0.0, overlap_end - overlap_start)
        tokens_during_img = sum(
            1 for ts in cc["token_times"] if ci["t0"] <= ts <= ci["t1"]
        )
        cctok = cc["usage"].get("completion_tokens", len(cc["token_times"]))
        mc = ci["meta"]

        print(
            f"Concurrent chat: {cctok} tok in {cc['wall_s']:.2f}s "
            f"(TTFT {cc['ttft_s']*1e3:.0f} ms, {cctok/cc['wall_s']:.1f} tok/s)"
        )
        print(
            f"Concurrent img:  {ci['wall_s']:.2f}s "
            f"(enc {mc['encode_s']:.2f}s, sample {mc['sample_s']:.2f}s, "
            f"dec {mc['decode_s']:.2f}s, peak MLX {mc['peak_mlx_gib']:.2f} GiB) "
            f"sha={ci['sha256'][:12]}"
        )
        print(
            f"Overlap:         {overlap_s:.2f}s wall overlap, "
            f"{tokens_during_img}/{len(cc['token_times'])} chat chunks streamed "
            f"DURING image gen; combined wall={wall_total:.2f}s vs "
            f"sequential={solo_chat['wall_s'] + warm_img['wall_s']:.2f}s"
        )

        assert overlap_s > 0.5, f"expected true overlap >0.5s, got {overlap_s:.3f}s"
        assert tokens_during_img > 0, "expected chat tokens streamed during image gen"
        assert (
            cc["text"] == solo_chat["text"]
        ), f"concurrent greedy chat text differed!\nsolo: {solo_chat['text']!r}\nconc: {cc['text']!r}"
        assert (
            ci["sha256"] == warm_img["sha256"]
        ), f"concurrent PNG SHA differed ({ci['sha256']} != {warm_img['sha256']})"
        print("Parity OK:       bit-exact greedy chat text + bit-exact PNG SHA-256!")

        if args.save_png:
            out_path = Path(args.save_png)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(ci["png"])
            print(f"Saved PNG:       {out_path} ({len(ci['png'])} bytes)")
    finally:
        log1 = stop_server(proc)
        for line in log1.splitlines():
            if any(
                k in line
                for k in ("serving ", "image lane", "concurrent", "evicted", "image flux2", "prompt ")
            ):
                print("  [server]", line)

    print("\n=== Phase 2: Tight GPU Budget Auto-Eviction (budget 12.0 GiB) ===")
    proc2 = start_server(args, args.port + 1, 12.0)
    try:
        # Chat starts active; requesting image (est 16.4 GiB) must auto-evict LLM.
        ev_img = generate_image(
            "127.0.0.1",
            args.port + 1,
            "flux2-klein",
            "Minimalist white mug on a desk",
            "256x256",
            seed=9,
        )
        _, cat_a = http_json("127.0.0.1", args.port + 1, "GET", "/v1/models")
        by_id_a = {m["id"]: m["quench"] for m in cat_a["data"]}
        assert by_id_a["chat-small"]["active"] is False, by_id_a
        assert by_id_a["flux2-klein"]["active"] is True, by_id_a
        print(
            f"After image:     LLM evicted (active=False), image active=True "
            f"({ev_img['wall_s']:.2f}s)"
        )

        # Next chat must auto-evict image lane and transparently reload LLM.
        ev_chat = stream_chat(
            "127.0.0.1", args.port + 1, "chat-small", "Reply with just: OK", 16
        )
        _, cat_b = http_json("127.0.0.1", args.port + 1, "GET", "/v1/models")
        by_id_b = {m["id"]: m["quench"] for m in cat_b["data"]}
        assert by_id_b["chat-small"]["active"] is True, by_id_b
        assert by_id_b["flux2-klein"]["active"] is False, by_id_b
        assert ev_chat["text"].strip(), "empty chat reply after reload"
        print(
            f"After chat:      image evicted (active=False), LLM reloaded "
            f"({ev_chat['wall_s']:.2f}s, reply={ev_chat['text'].strip()!r})"
        )
    finally:
        log2 = stop_server(proc2)
        for line in log2.splitlines():
            if any(k in line for k in ("evicted", "reloaded", "serving ")):
                print("  [server]", line)

    print("\nALL CONCURRENT MULTI-LANE GPU TESTS PASSED!")


if __name__ == "__main__":
    main()
