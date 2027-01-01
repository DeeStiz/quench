"""--save-conversations through the real server, with no model and no GPU.

    make save-conversations-http-test
    python3.15 tests/save_conversations_http_test.py build/quench-server-stub

Nothing may be saved unless it is asked for, and the server must say that the
files are unencrypted. With the option a signal ends the running request and
closes the engine, which is when a real one saves, before it ends the server.
"""
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from server_queue_http_test import Server, chat, check, read_some, write_model
import server_queue_http_test as base

SAVING = "saving conversations before stopping"


def refused(binary, model, *flags):
    """The message of a start that the options rule out."""
    run = subprocess.run([binary, str(model), "--port", "1", *flags], capture_output=True,
                         text=True, timeout=60)
    return run.stderr if run.returncode == 2 else f"exit {run.returncode}: {run.stderr}"


def stop(server, number=signal.SIGTERM, seconds=10):
    """Signals the server. Returns its exit status and how long it took."""
    start = time.monotonic()
    server.proc.send_signal(number)
    try:
        return server.proc.wait(timeout=seconds), time.monotonic() - start
    except subprocess.TimeoutExpired:
        return None, seconds


def wait_for(server, text, seconds=10):
    deadline = time.monotonic() + seconds
    while text not in server.log() and time.monotonic() < deadline:
        time.sleep(0.01)
    return text in server.log()


def main():
    binary = sys.argv[1]
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build", prefix="save-http-") as tmp:
        root = Path(tmp).resolve()
        glimmer, other = root / "glimmer", root / "other"
        for folder, kind in ((glimmer, "muse_glimmer_text"), (other, "qwen3_5_text")):
            folder.mkdir()
            write_model(folder, kind)
        files = root / "files"
        ram = ["--park", "2", "--park-gib", "1", "--early-prefix-mark"]
        cache = [*ram, "--glimmer-prefix-dir", str(files), "--glimmer-prefix-gib", "1"]
        shared = [*ram, "--park-dir", str(files), "--park-disk-gib", "1"]
        save = "--save-conversations"

        needs = "--save-conversations requires a registered Muse Glimmer model and a disk cache"
        check("needs a disk cache", needs in refused(binary, glimmer, *ram, save))
        check("needs a Glimmer model", needs in refused(binary, other, *shared, save))

        # A disk cache alone saves prompt prefixes, not conversations.
        for flags in ([], cache, shared):
            with Server(binary, glimmer, *flags) as s:
                status, _ = stop(s)
                log = s.log()
                check("off unless asked for" + (f" ({flags[5]})" if flags else ""),
                      save not in log and "stub: conversations" not in log and SAVING not in log
                      and "aving Glimmer conversations" not in log, log)
                check("a signal then stops the server at once",
                      status == -signal.SIGTERM and "stub: clos" not in log, (status, log))

        for flags in (cache, shared):
            with Server(binary, glimmer, *flags, save) as s:
                log = s.log()
                check("the start says where and that it is unencrypted",
                      f"saving Glimmer conversations in {files}. WARNING: prompts, replies and "
                      "tool results are stored unencrypted. Make sure this disk is encrypted, for "
                      "example with FileVault." in log, log)
                check("the engine saves there", f"stub: conversations go to {files}" in log, log)

        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with Server(binary, glimmer, *cache, save) as s:
                s.post("/v1/chat/completions", chat("hi", 3))
                status, _ = stop(s, number)
                log = s.log()
                check(f"{number.name} closes the engine first",
                      status == -number and SAVING in log and "stub: closed" in log, (status, log))

        # A reply that would take a minute, and a request behind it.
        with Server(binary, glimmer, *cache, save) as s:
            holder = s.hold()
            waiting = s.send(chat("later", 3000, stream=True), agent="tool-b")
            s.until("a request to wait", lambda q: q["waiting"] == 1)
            status, seconds = stop(s)
            log = s.log()
            check("running and waiting requests end", status == -signal.SIGTERM and seconds < 5,
                  (status, seconds, log))
            check("the engine closes between requests", "stub: closing between requests" in log
                  and log.count("prompt starts") == 1, log)
            check("their streams end without a finish", b"finish_reason\":\"stop" not in
                  read_some(holder, 1) + read_some(waiting, 1))
            holder.close()
            waiting.close()

        # The same while the prompt is being read: 100 chunks of half a second.
        with Server(binary, glimmer, *cache, save, QUENCH_STUB_PREFILL_MS="500") as s:
            reader = s.send(chat("long", 3, stream=True))
            check("a prompt is being read", wait_for(s, "prompt starts"), s.log())
            status, seconds = stop(s)
            check("a prompt ends at its next chunk", status == -signal.SIGTERM and seconds < 5
                  and "cancelled at chunk" in s.log() and "stub: closed" in s.log(),
                  (status, seconds, s.log()))
            reader.close()

        # Saving too slowly for someone: a second signal ends it.
        with Server(binary, glimmer, *cache, save, QUENCH_STUB_CLOSE_MS="60000") as s:
            s.proc.send_signal(signal.SIGTERM)
            check("closing has begun", wait_for(s, "stub: closing"), s.log())
            check("it keeps going", s.proc.poll() is None)
            status, seconds = stop(s)
            check("a second signal stops it at once", status == -signal.SIGTERM and seconds < 2
                  and "stub: closed" not in s.log(), (status, seconds, s.log()))

        # A terminal window that closes: the system and zsh each send a SIGHUP.
        with Server(binary, glimmer, *cache, save, QUENCH_STUB_CLOSE_MS="500") as s:
            s.proc.send_signal(signal.SIGHUP)
            check("closing has begun", wait_for(s, "stub: closing"), s.log())
            status, _ = stop(s, signal.SIGHUP)
            check("a second SIGHUP leaves it time", status == -signal.SIGHUP
                  and "stub: closed" in s.log(), (status, s.log()))

        # Another family beside Glimmer keeps its conversations in memory.
        with Server(binary, other, "--alt-model", f"glimmer={glimmer}", *shared, save) as s:
            check("another family's engine saves nothing",
                  "stub: open" in s.log() and "stub: conversations" not in s.log(), s.log())
            s.post("/v1/chat/completions", {**chat("hi", 3), "model": "glimmer"})
            check("Glimmer's does after a switch",
                  s.log().count("stub: conversations go to") == 1, s.log())
    print(f"{base.failures} failures")
    sys.exit(base.failures > 0)


if __name__ == "__main__":
    main()
