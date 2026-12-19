"""Memory-pressure shedding through the real server, with no model and no GPU.

    make server-memory-http-test
    python3.15 tests/server_memory_http_test.py build/quench-server-stub

SIGUSR2 and SIGUSR1 simulate a warning and a critical event (macOS). An idle
server sheds at once; during a request the shed waits until the request's
engine work ends. The scripted engine logs whether a shed ever overlapped a
request.
"""
import sys
import tempfile
import time
import signal
from pathlib import Path

from server_queue_http_test import Server, check, write_model
import server_queue_http_test as base


def wait_for(server, text, count, seconds=10):
    deadline = time.monotonic() + seconds
    while server.log().count(text) < count:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def main():
    binary = sys.argv[1]
    if sys.platform != "darwin":
        print("server memory over HTTP: skipped (no memory-pressure source)")
        return
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build", prefix="memory-http-") as tmp:
        model = Path(tmp, "stub-model")
        model.mkdir()
        write_model(model)
        with Server(binary, model) as server:
            server.proc.send_signal(signal.SIGUSR2)
            check("idle warning sheds at once",
                  wait_for(server, "memory pressure warning: shed 2 parked conversations (3.0 MiB)", 1)
                  and "stub: shed level 1 between requests" in server.log(), server.log())

            holder = server.hold()
            server.proc.send_signal(signal.SIGUSR1)
            server.proc.send_signal(signal.SIGUSR2)
            time.sleep(0.3)
            check("no shed during a request",
                  server.log().count("stub: shed") == 1 and server.queue()["running"], server.log())
            server.release(holder)
            check("the request sheds the highest level when it ends",
                  wait_for(server, "memory pressure critical: shed 2 parked conversations", 1),
                  server.log())
            status, _, _, _ = server.post("/v1/chat/completions", base.chat("after", 3))
            check("requests still run", status == 200, server.log())
            log = server.log()
            check("never during a request",
                  "stub: shed level" in log and "during a request" not in log
                  and log.count("stub: shed level") == 2, log)
    if base.failures:
        raise SystemExit(f"{base.failures} check(s) failed")
    print("server memory over HTTP: passed")


if __name__ == "__main__":
    main()
