"""Run inside an exclusive GPU window. Check named alternate drafters and usage."""
import argparse
import json
import os
import tempfile
import subprocess
import sys
import time
from urllib.request import urlopen

from adapter_switch_test import load
from server_test import stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary")
    p.add_argument("alternate")
    p.add_argument("drafter")
    p.add_argument("--port", type=int, default=18197)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    cmd = ["build/quench-server", args.primary, "--model-name", "original",
           "--port", str(args.port), "--strict-model", "--kv-cache", "nvfp4"]
    flag = ["--alt-dflash", "candidate=" + args.drafter]
    alt = ["--alt-model", "candidate=" + args.alternate]
    for name, value in (("--port", "65536"), ("--park", "-1"), ("--park-gib", "17179869184"),
                        ("--keep-warm", "-1"), ("--top-p", "1.01"), ("--temperature", "1e50"),
                        ("--presence-penalty", "nan"), ("--top-k", "4294967296"), ("--top-k", "7x")):
        result = subprocess.run(cmd + [name, value], capture_output=True, timeout=15)
        assert result.returncode == 2 and name.encode() in result.stderr.splitlines()[0], result
    for bad in (["--alt-dflash", "candidate"], ["--alt-dflash", "candidate="],
                ["--alt-dflash", "unknown=x"], ["--alt-dflash", "original=x"],
                flag + flag):
        result = subprocess.run(cmd + alt + bad, capture_output=True, timeout=15)
        assert result.returncode and b"--alt-dflash" in result.stderr.splitlines()[0], result
    for rows in ("2", "9", "4x"):
        for exe, opts in (("build/quench-server", alt + flag),
                          ("build/quench-generate", ["--dflash", args.drafter, "--ids", "1"])):
            result = subprocess.run([exe, args.primary, *opts, "--dflash-max-rows", rows],
                                    capture_output=True, timeout=15)
            assert result.returncode == 2 and b"invalid --dflash-max-rows" in result.stderr, result
    limit = ["--dflash-max-rows", "candidate=4"]
    for bad in (["--dflash-max-rows", "candidate=2"], ["--dflash-max-rows", "4"], ["--dflash-max-rows", "unknown=4"],
                limit + limit):
        result = subprocess.run(cmd + alt + flag + bad, capture_output=True, timeout=15)
        assert result.returncode == 2 and b"--dflash-max-rows" in result.stderr.splitlines()[0]
    for option, good, bad in (("--kv-cache", "bf16", "float"),
                              ("--capacity", "4096", "1048577"),
                              ("--park-gib", "1.5", "nan")):
        for value in ("unknown=" + good, "=" + good, "candidate=" + bad, "candidate="):
            result = subprocess.run(cmd + alt + [option, value], capture_output=True, timeout=15)
            assert result.returncode == 2, (option, value, result)
        result = subprocess.run(cmd + [option, "candidate=" + good] * 2 + alt,
                                capture_output=True, timeout=15)
        assert result.returncode == 2 and b"unique registered" in result.stderr
    # Place named values before the global options and model registrations.
    # Override only the primary precision, alternate capacity and alternate
    # parking budget. Each model must recover its own values on switching.
    named = ["--kv-cache", "original=bf16", "--capacity", "candidate=4096",
             "--park-gib", "candidate=0.5"]
    common = ["--capacity", "3072", "--park-gib", "1.5", "--explain", "--chunk", "2048"]
    env = dict(os.environ, QUENCH_KV_CACHE="nvfp4")
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd[:2] + named + cmd[2:] + common + limit + flag + alt,
                            stderr=log, env=env)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError("server exited during startup")
            try:
                with urlopen(base + "/models", timeout=2):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise TimeoutError("loading primary")
        expected = {}
        for name, mode in [("original", "mtp"), ("candidate", "dflash2")] * 2:
            result, elapsed = load(base, {"model": name})
            assert result["model"]["id"] == name, result
            precision, capacity = ("bf16", 3072) if name == "original" else ("nvfp4", 4096)
            assert result["model"]["quench"]["kv_cache"] == precision, result
            assert result["model"]["context_length"] == capacity, result
            assert result["model"]["quench"]["draft_mode"] == mode, result
            rows = result["model"]["quench"].get("dflash_max_rows")
            assert rows == (4 if mode == "dflash2" else None), result
            body = dict(model=name, messages=[dict(role="user", content="Return only 7 plus 8.")],
                        reasoning_effort="off", temperature=0, max_tokens=32)
            reason, content, calls, finish, usage, _ = stream(base, body)
            assert not reason and not calls and content.strip() == "15" and finish == "stop", content
            assert usage["completion_tokens_details"]["reasoning_tokens"] == 0
            assert expected.setdefault(name, content) == content
            print(name, mode, round(elapsed, 3), repr(content), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        log.seek(0)
        lines = log.readlines()
        log.close()
        if sys.exc_info()[0]:
            sys.stderr.writelines(lines[-10:])
    plans = [json.loads(line) for line in lines if line.startswith("{")]
    assert [(p["kv_cache"], p["park_bytes"]) for p in plans] == [
        ("bf16", 3 << 29), ("nvfp4", 1 << 29)] * 2, plans


if __name__ == "__main__":
    main()
