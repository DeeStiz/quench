"""Glimmer conversations that go to disk and come back (--save-conversations):
the same output IDs, reuse and drafts as when they stay in memory.

    quench-build gpu --consumers-paused -- PYTHON tests/save_conversations_gpu.py MODEL \\
        [--dflash DRAFT] [--prefill int8|bf16] [--long TOKENS] [--dry-run]

One engine keeps every conversation in memory. The other has no room for one
that isn't in use, and closes and opens again halfway and while it reads the
last prompt. Then a server is stopped by a signal and started again between two
messages, and must answer as one that kept running. --long times one
conversation of that many tokens across a restart.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import tempfile
import time

from server_queue_http_test import Server

GIB = 2**30
PARKED, DISK = 4, 5  # QD_REUSE_PARKED, QD_REUSE_PREFIX_DISK
CHUNK = 2048
TEXT = (Path(__file__).parent.parent / "docs/experiments.md").read_text()


def prompt_ids(model, count):
    request = dict(messages=[dict(role="user", content=TEXT[:count * 6])])
    out = subprocess.run(["build/chat_cli", model], input=json.dumps(request) + "\n",
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["ids"]


class Engine:
    def __init__(self, options, log):
        self.cli = subprocess.Popen(["build/stream_cli"], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=log, text=True)
        start = time.monotonic()
        assert self.call(open=options)["opened"], "see the log"
        self.open_s = time.monotonic() - start

    def call(self, **body):
        self.cli.stdin.write(json.dumps(body) + "\n")
        self.cli.stdin.flush()
        reply = json.loads(self.cli.stdout.readline())
        assert "error" not in reply, reply
        return reply

    def close(self):
        """Seconds it took, saving included."""
        start = time.monotonic()
        assert self.call(close=True)["closed"]
        took = time.monotonic() - start
        self.cli.stdin.close()
        assert not self.cli.wait()
        return took


def compare(o, ids, options, root, log):
    """The same eight turns of two conversations in both engines."""
    sampling = dict(temperature=1, top_p=0.95, top_k=64, seed=57)
    runs = {}
    for name in ("memory", "disk"):
        disk = name == "disk"
        keep = dict(park=4, park_bytes=1 if disk else 8 * GIB)
        if disk:
            keep |= dict(prefix_dir=str(root), prefix_bytes=8 * GIB, save_chats=True)
        engine = Engine(options | keep, log)
        turns = runs[name] = []

        def turn(what, prompt, **extra):
            r = engine.call(ids=prompt, max_tokens=64, reuse=True, **extra)
            turns.append((what, r))
            print(f"{name:6}  {what:32} {len(prompt):6} tokens, reused {r['reused']:6} "
                  f"(source {r['source']}), first ID {r['first_id_s']:6.2f} s, moving conversations "
                  f"{r['park_s']:5.2f} s, drafts {r['accepted']}/{r['proposed']}", flush=True)
            return prompt + r["out"][:-1]

        a = turn("a, past the first growth step", ids[:18_000])
        b = turn("b", ids[20_000:26_000])
        a = turn("a goes on", a + ids[18_000:18_700], sampling=sampling)
        b = turn("b goes on", b + ids[26_000:26_050])
        if disk:
            engine.close()
            files = saved(root)
            assert len(files) == 2, files  # one each, its newest state
            engine = Engine(options | keep, log)
        a = turn("a goes on", a + ids[18_700:18_800])
        b = turn("b, its last 300 tokens changed", b[:-300] + ids[30_000:30_500], sampling=sampling)
        a = turn("a goes on", a + ids[18_800:18_900])
        a += ids[18_900:24_000]
        if disk:  # the client leaves after a chunk, and the engine closes
            gone = engine.call(ids=a, max_tokens=64, reuse=True, cancel_at=1)
            assert not gone["out"] and gone["progress"] == [gone["reused"] + CHUNK], gone
            engine.close()
            engine = Engine(options | keep, log)
        turn("a goes on, once cancelled", a)
        engine.close()
    runs["disk"][-1][1]["reused"] -= CHUNK  # read before the client left
    for (what, ram), (_, ssd) in zip(runs["memory"], runs["disk"], strict=True):
        for key in ("out", "reused", "proposed", "accepted"):
            assert ram[key] == ssd[key], (what, key, ram[key], ssd[key])
    assert [r["source"] for _, r in runs["memory"][2:7]] == [PARKED] * 5
    assert [r["source"] for _, r in runs["disk"][2:]] == [DISK] * 6
    print("the output IDs, reuse and drafts of all eight turns are the same\n", flush=True)


def saved(root):
    folder = root / "glimmer-v1"
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o700 for p in (root, folder))
    files = sorted(folder.glob("*.qpk"))
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    return files


def serve(o, root):
    """Two messages to a server that keeps running, and to one that restarts between them."""
    flags = ["--metallib", "build/stages.metallib", "--early-prefix-mark", "--park-gib", "4"]
    for name in ("dflash", "prefill"):
        flags += [f"--{name}", getattr(o, name)] if getattr(o, name) else []
    keep = ["--park-dir", str(root), "--park-disk-gib", "8", "--save-conversations"]

    def start(*more):
        return Server("build/quench-server", o.model, *flags, *more, token_ms=None,
                      log_dir=root.parent, capacity=32_768)

    def body(messages, **extra):
        return dict(model="stub", messages=messages, temperature=0, max_tokens=1024,
                    reasoning_effort="low", **extra)

    def ask(server, messages):
        status, _, reply, _ = server.post("/v1/chat/completions", body(messages), timeout=300)
        assert status == 200, reply
        print("server ", re.findall(r"prompt \d+ \(.*first token [\d.]+ s", server.log())[-1],
              flush=True)
        return reply["choices"][0]["message"], reply["usage"]["prompt_tokens_details"]

    def user(text):
        return dict(role="user", content=text)

    first = [user(TEXT[:40_000] + "\n\nWhich heading comes first? Reply with the heading only.")]

    def second(reply):
        return [*first, dict(role="assistant", content=reply["content"] or "I don't know."),
                user("And which comes second?")]

    with start() as server:
        one, _ = ask(server, first)
        two = ask(server, second(one))
    with start(*keep) as server:
        assert "stored unencrypted" in server.log()
        assert ask(server, first)[0] == one
        reading = server.send(body([user(TEXT[100_000:200_000])], stream=True))
        data = b""
        while b": prefill" not in data:
            part = reading.recv(4096)
            assert part, data
            data += part
        begin = time.monotonic()
        server.proc.send_signal(signal.SIGTERM)
        assert server.proc.wait(timeout=60) == -signal.SIGTERM
        print(f"server  stopped in {time.monotonic() - begin:.2f} s")
        reading.close()
        print(*re.findall(r"Glimmer conversation of.*", server.log()), sep="\n", flush=True)
    with start(*keep) as server:
        after = ask(server, second(one))
        assert "disk prefix)" in server.log(), server.log()
    assert after == two, (two, after)
    print("the restarted server's second reply is the same\n", flush=True)


def restart(o, ids, options, root, log):
    keep = dict(park=4, park_bytes=4 * GIB, prefix_dir=str(root), prefix_bytes=8 * GIB,
                save_chats=True)
    for f in saved(root):
        f.unlink()
    engine = Engine(options | keep, log)
    prompt = ids[:o.long]
    cold = engine.call(ids=prompt, max_tokens=64, reuse=True)
    closing = engine.close()
    file, = saved(root)
    size = file.stat().st_size
    engine = Engine(options | keep, log)
    more = prompt + cold["out"][:-1] + ids[o.long:o.long + 200]
    warm = engine.call(ids=more, max_tokens=64, reuse=True)
    assert warm["source"] == DISK and warm["reused"] == o.long + 63, warm
    print(f"{o.long} tokens: first ID after {cold['first_id_s']:.2f} s\n"
          f"closing the engine took {closing:.2f} s, and the file {size / GIB:.2f} GiB\n"
          f"after the restart, 200 tokens more: first ID after {warm['first_id_s']:.2f} s, of which "
          f"{warm['park_s']:.2f} s to read the file", flush=True)
    engine.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--dflash")
    p.add_argument("--prefill")
    p.add_argument("--long", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    o = p.parse_args()
    if not o.dry_run and os.environ.get("QUENCH_SLOT") != "exclusive":
        raise SystemExit("run via quench-build gpu --consumers-paused")
    ids = prompt_ids(o.model, max(o.long, 31_000))
    assert len(ids) >= max(o.long + 200, 30_500), len(ids)
    options = dict(model=o.model, metallib="build/stages.metallib", capacity=131_072, chunk=CHUNK,
                   dflash_max_rows=16 if o.dflash else 0)
    options |= {k: v for k, v in dict(dflash=o.dflash, prefill=o.prefill).items() if v}
    if o.dry_run:
        for path in ("build/stream_cli", "build/quench-server", "build/stages.metallib"):
            assert Path(path).is_file(), path
        print("ready,", len(ids), "input IDs")
        return
    with tempfile.TemporaryDirectory(dir="build", prefix="save-gpu-") as tmp, \
            tempfile.TemporaryFile("w+") as log:
        root = Path(tmp).resolve() / "conversations"
        try:
            compare(o, ids, options, root, log)
            serve(o, root)
            if o.long:
                restart(o, ids, options, root, log)
        finally:
            log.seek(0)
            print(*re.findall(r"^Glimmer conversation.*$", log.read(), re.M), sep="\n")


if __name__ == "__main__":
    main()
