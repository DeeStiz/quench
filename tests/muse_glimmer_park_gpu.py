"""Glimmer continuation, retry, and eviction parity on Metal, with a real model."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        raise SystemExit("run via quench-build gpu --consumers-paused")
    model = sys.argv[1]
    prompt = json.loads(subprocess.check_output(
        ["build/chat_cli", model], text=True,
        input=json.dumps(dict(messages=[dict(role="user", content="Which file? " * 2400)],
                              reasoning_effort="xhigh")) + "\n"))["ids"]
    assert len(prompt) > 4608
    first = prompt[:4100]
    second = [*first[:100], *first[123:1470]]
    second[55] = (second[55] + 1) % 10000
    continuation = prompt[:4160]
    fork = [*first[:4096], *first[4060:]]
    fork[4096] = (fork[4096]+1) % 10000
    samples = {"temperature": 1, "top_p": 0.95, "top_k": 64, "seed": 57}

    with subprocess.Popen(["build/stream_cli"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as cli:
        def call(**body):
            cli.stdin.write(json.dumps(body) + "\n")
            cli.stdin.flush()
            r = json.loads(cli.stdout.readline())
            assert "error" not in r, r.get("error")
            return r

        def start(park, budget, capacity=8192):
            assert call(open=dict(model=model, metallib="build/stages.metallib",
                                  capacity=capacity, chunk=256, park=park,
                                  park_bytes=budget))["opened"]

        def turn(ids, n=6, reuse=True, mark=False, sampled=True):
            args = dict(ids=ids, max_tokens=n, reuse=reuse, early_mark=mark, measure=True)
            if sampled:
                args["sampling"] = samples
            r = call(**args)
            assert r["generated"] == n
            return r

        start(1, 2**30)
        a = turn(first)
        b = turn(second, sampled=False)
        retry = turn(first)
        assert retry["out"] == a["out"] and retry["reused"] == len(first)
        assert retry["source"] == 4 and retry["parked"] == 1
        retry_b = turn(second, sampled=False)
        assert b["out"] == retry_b["out"] and retry_b["source"] == 4
        resumed = turn(continuation)
        assert resumed["reused"] >= len(first) and resumed["source"] == 4
        assert resumed["out"] == turn(continuation, reuse=False)["out"]
        assert call(close=True)["closed"]

        start(2, 2**30)
        turn(prompt[:4608], mark=True)
        turn(second)
        r = turn(fork)
        assert r["reused"] == 4096 and r["source"] == 4
        assert r["out"] == turn(fork, reuse=False)["out"]
        assert call(close=True)["closed"]

        # A short title primes a 31-token prefix. Mark an existing chunk
        # boundary relative to that prefix, without changing the schedule.
        start(2, 2**30)
        title = prompt[:80]
        title[31] = (title[31] + 1) % 10000
        turn(title)
        marked = turn(prompt[:4608], mark=True)
        assert marked["reused"] == 31 and marked["parked"] == 1
        assert marked["chunks"] == (4608 - 31 + 255) // 256
        turn(second)
        branch = prompt[:4410]
        branch[4383] = (branch[4383] + 1) % 10000
        r = turn(branch)
        assert r["source"] == 4 and r["reused"] == 4383
        assert call(close=True)["closed"]

        # A different project shares the harness but changes the catalog
        # before the main checkpoint's oldest retained sliding key.
        start(4, 2**30, capacity=10240)
        long_prompt = prompt[:4608] * 2
        marked = turn(long_prompt, mark=True)
        assert marked["parked"] == 2 and marked["chunks"] == len(long_prompt) // 256
        other = prompt[:3800]
        other[3262] = (other[3262] + 1) % 10000
        r = turn(other, mark=True)
        assert r["source"] == 4 and r["reused"] == 2048
        assert r["out"] == turn(other, reuse=False)["out"]
        assert call(close=True)["closed"]

        start(1, 128)
        turn(first)
        assert not turn(second)["parked"]
        # Only the 55 shared tokens of the shorter live prompt remain.
        short = turn(first)
        assert short["reused"] == 55 and short["source"] == 2
        assert short["parked"] == short["parked_bytes"] == 0
        cli.stdin.close()
        assert not cli.wait()
    print("Glimmer parked xhigh retry, continuation, fork and budget checks passed")


if __name__ == "__main__":
    main()
