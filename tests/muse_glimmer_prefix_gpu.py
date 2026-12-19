"""Opt-in, cold-start Glimmer prefix reuse on four fresh servers."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

from server_test import stream


def run_server(cmd, base, body, want_disk):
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
            reason, text, calls, finish, usage, _ = stream(base, body)
            count = usage["prompt_tokens"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert 4096 < count < 16384 and usage["completion_tokens"] > 0
            expected = min(12288, (count - 1) // 2048 * 2048) if want_disk else 0
            assert cached == expected, (count, cached, expected)
            assert reason or text
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            output = log.read()
            print(output[-750:], flush=True)
    assert ("disk prefix)" in output) == want_disk
    return reason, text, calls, finish, count, usage["completion_tokens"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("assistant", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--port", type=int, default=18197)
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    cmd = [args.build / "quench-server", args.model, "--model-name", "target",
           "--metallib", args.build / "stages.metallib", "--port", str(args.port),
           "--strict-model", "--kv-cache", "bf16", "--capacity", "16384",
           "--dflash", args.assistant, "--dflash-max-rows", "5", "--keep-warm", "0",
           "--park", "3", "--park-gib", "1"]
    body = dict(model="target", reasoning_effort="xhigh", temperature=1.0,
                top_p=0.95, top_k=64, max_tokens=32, seed=20261219,
                messages=[dict(role="user", content="Read this list." +
                               " oak elm fir ash" * 1350 + "\nWhich tree is listed first?")])
    base = f"http://127.0.0.1:{args.port}/v1"
    with tempfile.TemporaryDirectory(dir=args.build) as tmp:
        root = Path(tmp).resolve() / "private"
        path = ["--glimmer-prefix-dir", root]
        size = ["--glimmer-prefix-gib", "1"]
        enabled = ["--early-prefix-mark"]
        for extra in (path, size, path + size, enabled + path + size + ["--no-reuse"],
                      enabled + path + size + ["--park", "0"],
                      enabled + path + size + ["--park-gib", "0"],
                      enabled + path + ["--glimmer-prefix-gib", "nan"]):
            assert subprocess.run(cmd + extra + ["--plan"], capture_output=True).returncode == 2
        args_cache = cmd + enabled + path + size
        subprocess.run(args_cache + ["--plan"], check=True, capture_output=True)
        assert not root.exists(), "planning must not create a store"
        baseline = run_server(cmd + enabled, base, body, False)
        assert not root.exists()
        assert run_server(args_cache, base, body, False) == baseline
        files = list((root / "glimmer-v1").glob("*.qpk"))
        assert files and all(f.stat().st_mode & 0o077 == 0 for f in files)
        assert sum(f.stat().st_size for f in files) <= 2**30
        assert run_server(args_cache, base, body, True) == baseline
        assert run_server(cmd + enabled, base, body, False) == baseline
    print("Glimmer prefix cache, fresh-process xhigh stream and cached usage matched")


if __name__ == "__main__":
    main()
