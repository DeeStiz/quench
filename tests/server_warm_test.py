"""Exercise the server's idle timer while HTTP workers are reading requests.

Run with one text model in an exclusive window, e.g.
    python3.15 tests/server_warm_test.py "$QWEN35"
"""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


def exercise(model, workers, seconds):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        address = probe.getsockname()
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        log = Path(tmp, "warm.log")
        with log.open("w") as output:
            proc = subprocess.Popen(
                ["build/quench-server", model, "--host", address[0], "--port", str(address[1]),
                 "--no-autotune", "--capacity", "2048", "--parallel", str(workers),
                 "--keep-warm", str(seconds)],
                stdout=output, stderr=output, env=dict(os.environ, QUENCH_PROFILE_WARM="1"))

        def dispatches():
            text = log.read_text()
            assert proc.poll() is None and "keep-warm failed" not in text, text
            assert "keep-warm wait failed" not in text, text
            starts = re.findall(r"keep-warm start ([0-9.]+) s idle", text)
            assert all(.74 <= float(t) <= seconds for t in starts), text
            return text.count("keep-warm dispatch")

        def request():
            with urlopen(f"http://127.0.0.1:{address[1]}/v1/models", timeout=5) as response:
                assert json.load(response)["data"][0]["quench"]["active"]

        pending = []
        try:
            deadline = time.monotonic() + 120
            while "serving " not in log.read_text():
                assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(.05)
            request()
            # Hold every connection reader just short of a full request.
            for _ in range(workers):
                client = socket.create_connection(address, timeout=10)
                pending.append(client)
                client.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n")
            start = dispatches()
            began = time.monotonic()
            time.sleep(2.4)
            count = dispatches() - start
            assert (count >= 1 if seconds else count == 0), log.read_text()
            for client in pending:
                client.sendall(b"\r\n")
                with client.makefile("rb") as reply:
                    assert reply.readline().startswith(b"HTTP/1.1 200")
            if seconds:
                # /health neither uses the engine nor extends its idle timer.
                time.sleep(max(0, began + seconds + 1 - time.monotonic()))
                expired = dispatches()
                time.sleep(1.2)
                assert dispatches() == expired, log.read_text()
                request()
                # A previously idle GPU can take hundreds of milliseconds to
                # wake. Observe a completed dispatch, allowing the full window.
                deadline = time.monotonic() + seconds + 1
                while dispatches() == expired:
                    assert time.monotonic() < deadline, log.read_text()
                    time.sleep(.05)
                assert dispatches() > expired, log.read_text()
            request()
        finally:
            for client in pending:
                client.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
        print(f"workers={workers}, keep-warm={seconds}s passed")


if __name__ == "__main__":
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve the GPU with quench-build first")
    for workers, seconds in ((1, 3), (4, 3), (4, 0)):
        exercise(sys.argv[1], workers, seconds)
