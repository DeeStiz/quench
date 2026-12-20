"""Check prefill progress and mid-prefill cancellation for any chat family.

Starts a fresh quench-server on MODEL, then:
1. a short greedy request (the baseline),
2. a long streamed greedy request whose client closes its write side: its
   `: prefill done/total` comments must rise by at most one chunk, stay below
   the prompt length and end within one chunk of it,
3. another long request reset after its first progress comment: it must stop
   at a chunk boundary before generation (server log),
4. the baseline again and the long prompt again: both must return the same
   text, finish reason and completion count as before the cancellation.

The chunk is the one the server reports in its memory plan line: --chunk
for Qwen4, the family's own prefill chunk otherwise (the server applies
--chunk only to families with tuning; Inkling-2 defaults to 1,024, the
others to 2,048).

Requires an exclusive GPU window (QUENCH_SLOT=exclusive).
"""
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


def body(text, max_tokens):
    return dict(model="target", temperature=0, max_tokens=max_tokens,
                messages=[dict(role="user", content=text)])


def progress_of(lines):
    out = []
    for line in lines:
        if line.startswith(b": prefill "):
            done, total = map(int, line.split()[-1].split(b"/"))
            out.append((done, total))
    return out


def exercise(port, base, chunk):
    short = body("Name one primary colour. Answer in one word.", 16)
    before = stream(base, short)
    assert before[3] and before[4]["completion_tokens"]

    long = dict(body("Read this list." + " oak elm fir ash" * 1600 +
                     "\nWhich tree is listed first? Answer in one word.", 16),
                stream=True, stream_options={"include_usage": True})
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(long),
                     {"Content-Type": "application/json"})
        conn.sock.shutdown(socket.SHUT_WR)  # finished sending, still reading
        with conn.getresponse() as response:
            assert response.status == 200
            lines = [line.strip() for line in response]
    finally:
        conn.close()
    events = [line[6:] for line in lines if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    usage, = [c["usage"] for c in chunks if c.get("usage")]
    count = usage["prompt_tokens"]
    assert count > 3 * chunk, (count, chunk)
    marks = progress_of(lines)
    assert marks and all(total == count for _, total in marks), marks
    done = [d for d, _ in marks]
    assert done == sorted(set(done)) and done[-1] < count, done
    # A reused template prefix can move the first boundary.
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert done[0] - cached <= chunk and count - done[-1] <= chunk, (cached, done)
    assert all(b - a <= chunk for a, b in zip(done, done[1:])), done
    choices = [c for chunk_ in chunks for c in chunk_["choices"]]
    first = ("".join(c["delta"].get("reasoning_content") or "" for c in choices),
             "".join(c["delta"].get("content") or "" for c in choices),
             choices[-1]["finish_reason"], usage["completion_tokens"])

    # Reset a different long prompt after its first boundary.
    other = dict(body("Choose one fish." + " red blue green black" * 2500, 16),
                 stream=True)
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(other),
                     {"Content-Type": "application/json"})
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with conn.getresponse() as response:
            assert response.status == 200
            line = next(l for l in response if l.startswith(b": prefill "))
            pos, total = map(int, line.split()[-1].split(b"/"))
            assert pos + chunk < total, (pos, total)
    finally:
        conn.close()

    # The next requests see the same model state as before the cancellation.
    after = stream(base, short)
    assert after[:4] == before[:4], (before, after)
    assert after[4]["completion_tokens"] == before[4]["completion_tokens"]
    again = stream(base, {k: v for k, v in long.items() if k != "stream_options"})
    assert (again[0], again[1], again[3], again[4]["completion_tokens"]) == first, (first, again)
    assert again[4]["prompt_tokens"] == count
    other_done = stream(base, {k: v for k, v in other.items() if k != "stream"})
    assert other_done[4]["prompt_tokens"] == total and other_done[4]["completion_tokens"]
    return pos, total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--port", type=int, default=18197)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("server_args", nargs="*",
                   help="extra quench-server arguments (after --)")
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    cmd = [args.build / "quench-server", args.model, "--model-name", "target",
           "--metallib", args.build / "stages.metallib", "--port", str(args.port),
           "--strict-model", "--capacity", "16384", "--keep-warm", "0",
           "--chunk", str(args.chunk), *args.server_args]
    base = f"http://127.0.0.1:{args.port}/v1"
    with tempfile.TemporaryFile(mode="w+") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
        try:
            for _ in range(900):
                if server.poll() is not None:
                    raise RuntimeError("server exited early")
                try:
                    with urlopen(base + "/models", timeout=2):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("loading the model")
            # pread leaves the offset the server shares with this file alone.
            startup = os.pread(log.fileno(), 1 << 20, 0).decode(errors="replace")
            planned = re.findall(r"memory plan for target: .*?, chunk (\d+),", startup)
            chunk = int(planned[0]) if planned else args.chunk
            print(f"prefill chunk {chunk} (--chunk {args.chunk}"
                  f"{', from the memory plan' if planned else ', no memory plan line'})",
                  flush=True)
            pos, total = exercise(args.port, base, chunk)
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            output = log.read()
            print(output[-1500:], flush=True)
    cancelled = re.findall(r"prefill cancelled at (\d+)/(\d+)", output)
    assert len(cancelled) == 1, cancelled
    at, of = map(int, cancelled[0])
    assert pos < at < of == total, (pos, at, of, total)
    assert "request failed" not in output
    print(f"{args.model.name}: prefill progress, half-close and cancellation at "
          f"{at}/{of} passed")


if __name__ == "__main__":
    main()
