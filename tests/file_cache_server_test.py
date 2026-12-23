"""Switching models must not compress the new one's weights (needs a running server).

  python tests/file_cache_server_test.py build/quench http://127.0.0.1:8090 FROM TO...

FROM is a model that is read in place (Qwen4). Once it closes, its pages stay in macOS's
file cache. Each TO copies its weights into new buffers. If those aren't pinned before
they're read, macOS compresses them and keeps FROM's pages. So while TO loads, the memory
that the compressor holds may grow by at most a quarter of what TO copies. Other programs
count too, so run it on an otherwise idle Mac. TO is a folder, FROM a name the server lists.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

GIB = 2**30


def compressed():
    text = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", text)[1])
    return int(re.search(r"occupied by compressor:\s+(\d+)", text)[1]) * page


def ask(server, model):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
    request = urllib.request.Request(f"{server}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.monotonic()
    urllib.request.urlopen(request, timeout=300).read()
    return time.monotonic() - start


def main(quench, server, first, *models):
    failed = 0
    for model in models:
        plan = subprocess.run([quench, "check", model, "--json"], capture_output=True, text=True)
        copied = json.loads(plan.stdout)["weight_copies"]
        ask(server, first)
        before, seen, done = compressed(), [0], threading.Event()

        def watch():
            while not done.is_set():
                seen.append(compressed())
                time.sleep(0.05)

        thread = threading.Thread(target=watch)
        thread.start()
        try:
            took = ask(server, Path(model).name)
        finally:
            done.set()
            thread.join()
        grew = max(seen) - before
        ok = grew <= copied / 4
        failed += not ok
        print(f"{'ok' if ok else 'FAILED':6} {first} to {Path(model).name}: {took:.1f} s, compressor grew "
              f"{grew / GIB:.1f} GiB for {copied / GIB:.1f} GiB of copies", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
