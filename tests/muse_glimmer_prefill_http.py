"""Check Glimmer prefill progress, client departure and parked retry."""
import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import tempfile
import time
from urllib.request import urlopen

from server_test import stream


def prompt(text):
    return dict(model="target", reasoning_effort="xhigh", temperature=1.0,
                top_p=0.95, top_k=64, max_tokens=32, seed=20261219,
                stream=True, stream_options={"include_usage": True},
                messages=[dict(role="user", content=text)])


def exercise(port, base):
    body = prompt("Read this list." + " oak elm fir ash" * 1350 +
                  "\nWhich tree is listed first?")
    # A client that has finished sending can still be reading the response.
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        conn.sock.shutdown(socket.SHUT_WR)
        with conn.getresponse() as response:
            assert response.status == 200
            lines = [line.strip() for line in response]
    finally:
        conn.close()
    events = [line[6:] for line in lines if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    usage, = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    count = usage["prompt_tokens"]
    assert 4096 < count < 16384 and usage["completion_tokens"]
    progress = [line for line in lines if line.startswith(b": prefill ")]
    assert progress == [f": prefill {n}/{count}".encode() for n in range(2048, count, 2048)]
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    reason = "".join(c["delta"].get("reasoning_content") or "" for c in choices)
    text = "".join(c["delta"].get("content") or "" for c in choices)
    assert reason or text

    # Reset a different stream after the first batch. There must be another
    # boundary to detect the reset before generation.
    other = prompt("Choose one fish." + " red blue green black" * 2500)
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(other),
                     {"Content-Type": "application/json"})
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with conn.getresponse() as response:
            assert response.status == 200
            first = next(line for line in response if line.startswith(b": prefill "))
            pos, total = map(int, first.split()[-1].split(b"/"))
            assert pos + 2048 < total
    finally:
        conn.close()

    retry = stream(base, body)
    assert retry[:4] == (reason, text, [], choices[-1]["finish_reason"])
    assert retry[4]["prompt_tokens_details"]["cached_tokens"] == count
    assert retry[4]["completion_tokens"] == usage["completion_tokens"]
    # Cancellation may checkpoint completed chunks, never partial logits.
    other_retry = stream(base, other)
    assert other_retry[4]["prompt_tokens"] == total
    assert other_retry[4]["completion_tokens"]
    return pos, total, other_retry[4]["prompt_tokens_details"]["cached_tokens"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("assistant", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--port", type=int, default=18198)
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    cmd = [args.build / "quench-server", args.model, "--model-name", "target",
           "--metallib", args.build / "stages.metallib", "--port", str(args.port),
           "--strict-model", "--kv-cache", "bf16", "--capacity", "16384",
           "--dflash", args.assistant, "--dflash-max-rows", "5", "--keep-warm", "0",
           "--chunk", "2048", "--early-prefix-mark", "--park", "6", "--park-gib", "2"]
    base = f"http://127.0.0.1:{args.port}/v1"
    with tempfile.TemporaryFile(mode="w+") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("Glimmer exited early")
                try:
                    with urlopen(base + "/models", timeout=2):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("loading Glimmer")
            pos, total, cached = exercise(args.port, base)
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            output = log.read()
            print(output[-1200:], flush=True)
    cancelled, = re.findall(r"prefill cancelled at (\d+)/(\d+)", output)
    assert pos < int(cancelled[0]) < int(cancelled[1]) == total
    # Up to the usual early mark, each completed chunk is eligible.
    assert cached == min(int(cancelled[0]), pos + ((total - 1 - pos) // 2048) * 2048)
    assert "request failed" not in output
    print("Glimmer prefill half-close, cancellation and parked xhigh retry passed")


if __name__ == "__main__":
    main()
