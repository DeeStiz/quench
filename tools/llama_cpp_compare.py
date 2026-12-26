"""Measure a fresh llama.cpp process on fixed IDs inside a Quench benchmark window."""
from contextlib import contextmanager
import ctypes
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time

HOST = "127.0.0.1"


def _ids(values):
    return isinstance(values, list) and all(type(i) is int and 0 <= i < 2**31 for i in values)


def _positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def checked_result(reply, prompt_count, tokens):
    """The first output comes from prefill. predicted_ms spans the remaining N−1."""
    if not isinstance(reply, dict) or not isinstance(reply.get("timings"), dict):
        raise ValueError("llama.cpp response missing timings")
    out, t = reply.get("tokens"), reply["timings"]
    counts = (reply.get("tokens_evaluated"), reply.get("tokens_predicted"),
              t.get("prompt_n"), t.get("cache_n", 0), t.get("predicted_n"))
    if (not _ids(out) or len(out) != tokens or reply.get("truncated") or
            any(type(n) is not int for n in counts) or
            counts[:4] != (prompt_count, tokens, prompt_count, 0) or
            counts[4] not in (tokens, tokens - 1)):
        raise ValueError("llama.cpp returned unexpected token IDs, counts or cached prompt")
    prompt, decode = t.get("prompt_ms"), t.get("predicted_ms")
    if tokens < 2 or not _positive(prompt) or not _positive(decode):
        raise ValueError("invalid llama.cpp timing")
    # llama.cpp 1.2.0 reports predicted_n=N even though the rate counts N−1.
    if counts[4] == tokens or "predicted_per_token_ms" in t:
        per = t.get("predicted_per_token_ms")
        if not _positive(per) or not math.isclose(per * (tokens - 1), decode, rel_tol=1e-5):
            raise ValueError("llama.cpp timing does not cover N−1 decode intervals")
    return dict(generated_ids=out, prompt_s=prompt / 1000, decode_wall_s=decode / 1000)


def _remaining(deadline):
    left = deadline - time.monotonic()
    if not math.isfinite(left) or left <= 0:
        raise TimeoutError("llama.cpp benchmark deadline reached")
    return left


def _request(port, key, path, timeout, data=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        body = json.dumps(data) if data is not None else None
        conn.request("POST" if body else "GET", path, body, headers)
        response = conn.getresponse()
        if response.status == 503 and path == "/health":
            return {}
        if response.status != 200:
            raise RuntimeError(f"llama.cpp {path} returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def _stop(proc):
    # Only the private process group created below. Reap the leader and
    # check for helpers even when the leader has already exited.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
    proc.wait(timeout=2)
    for _ in range(20):
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise RuntimeError(f"llama.cpp process group {proc.pid} is still present")


@contextmanager
def _server(command, key):
    # Defer cancellation until Popen gives us the PID, and through cleanup.
    proc, active, interrupted = None, False, 0
    saved = {}

    def cancel(signum, frame):
        nonlocal interrupted, active
        interrupted = signum
        if active:
            active = False
            raise SystemExit(128 + signum)

    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            saved[sig] = signal.signal(sig, cancel)
        proc = subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        active = True
        if interrupted:
            raise SystemExit(128 + interrupted)
        yield proc
    finally:
        active = False
        try:
            if proc is not None:
                _stop(proc)
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)
        if interrupted:
            raise SystemExit(128 + interrupted)


def _peak(pid):
    # Darwin rusage_info_v4 (sys/resource.h), ri_lifetime_max_phys_footprint.
    if sys.platform == "darwin":
        data = (ctypes.c_uint64 * 37)()
        try:
            lib = ctypes.CDLL("/usr/lib/libproc.dylib")
            if lib.proc_pid_rusage(pid, 4, ctypes.byref(data)) == 0:
                return data[30]
        except (AttributeError, OSError):
            pass
    return None


def measure(server: Path, gguf: Path, ids: list[int], tokens: int, deadline: float) -> dict:
    """Run on the main thread with an absolute time.monotonic() deadline."""
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        raise RuntimeError("llama.cpp requires an exclusive quench-build benchmark window")
    if not ids or not _ids(ids) or type(tokens) is not int or tokens < 2:
        raise ValueError("expected a nonempty prompt of token IDs and at least two outputs")
    _remaining(deadline)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [str(server), "--host", HOST, "--port", str(port), "--model", str(gguf),
               "--no-webui", "--parallel", "1", "--ctx-size", str(max(4096, len(ids) + tokens)),
               "--batch-size", "2048", "--ubatch-size", "2048", "--n-gpu-layers", "99",
               "--cache-type-k", "bf16", "--cache-type-v", "bf16"]
    key = secrets.token_hex(24)
    with _server(command, key) as proc:
        ready = min(deadline, time.monotonic() + 24)
        while proc.poll() is None:
            try:
                health = _request(port, key, "/health", min(0.7, _remaining(ready)))
                if health.get("status") == "ok":
                    break
            except (ConnectionRefusedError, ConnectionResetError, TimeoutError):
                pass
            time.sleep(min(0.08, _remaining(ready)))
        else:
            raise RuntimeError(f"llama-server exited with status {proc.returncode} during startup")
        payload = dict(prompt=ids, temperature=0, n_predict=tokens, ignore_eos=True,
                       cache_prompt=False, return_tokens=True, stream=False)
        reply = _request(port, key, "/completion", _remaining(deadline), payload)
        _remaining(deadline)
        result = checked_result(reply, len(ids), tokens)
        if peak := _peak(proc.pid):
            result["peak_process_bytes"] = peak
        return result
