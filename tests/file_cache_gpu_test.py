"""Loading a model must not leave its copied weights in macOS's file cache (needs the GPU).

  python tests/file_cache_gpu_test.py build/quench build/stream_cli build/stages.metallib OUT MODEL...

Weights that the GPU reads in place are mapped, and the file cache is where they live.
Copied ones must not be there too. So once a model has loaded and answered, the cache may
hold at most what `quench check` doesn't count as copies, plus SLACK for the tokenizer and
headers. OUT gets the load time and reply of each model as JSON, to compare two builds.
With --dry-run it stops before the GPU.
"""
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import time

from lfm3_state_test import Engine

SLACK = 64 << 20
GIB = 2**30
IDS = [1000 + 37 * i % 5000 for i in range(200)]
MS_INVALIDATE = 2
libc = ct.CDLL(None, use_errno=True)
libc.mmap.restype = ct.c_void_p
libc.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_longlong]
libc.mincore.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
libc.munmap.argtypes = [ct.c_void_p, ct.c_size_t]
libc.msync.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]


def cache(model, drop=False):
    """Bytes of the model's weight files in the file cache, and in total."""
    held = total = 0
    for path in Path(model).rglob("*"):
        if path.suffix not in (".safetensors", ".bin") or path.stat().st_size < 1 << 20:
            continue
        fd, size = os.open(path, os.O_RDONLY), path.stat().st_size
        at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        pages = (ct.c_ubyte * ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE))()
        if drop:
            assert not libc.msync(at, size, MS_INVALIDATE)
        assert not libc.mincore(at, size, pages)
        held += sum(page & 1 for page in pages) * mmap.PAGESIZE
        total += size
        libc.munmap(at, size)
        os.close(fd)
    return held, total


def main(quench, cli, metallib, out, *models):
    dry = "--dry-run" in models
    results, failed = {}, 0
    for model in (m for m in models if m != "--dry-run"):
        name = Path(model).name
        plan = subprocess.run([quench, "check", model, "--json"], capture_output=True, text=True)
        copied = json.loads(plan.stdout)["weight_copies"]
        before, total = cache(model, drop=True)
        allowed = total - copied + SLACK
        if dry:
            print(f"{name}: {copied / GIB:.2f} of {total / GIB:.2f} GiB copied, {before / GIB:.2f} cached")
            continue
        start = time.monotonic()
        engine = Engine(cli, model=model, metallib=metallib, capacity=4096, chunk=512, plain=True)
        loaded = time.monotonic() - start
        ids = engine.send(ids=IDS, max_tokens=32)["out"]
        held, _ = cache(model)
        engine.close()
        ok = before == 0 and held <= allowed and len(ids) == 32
        failed += not ok
        results[name] = {"load": loaded, "cached": held, "copied": copied, "total": total, "ids": ids}
        print(f"{'ok' if ok else 'FAILED':6} {name}: loaded in {loaded:.2f} s, {copied / GIB:.2f} of "
              f"{total / GIB:.2f} GiB copied, {held / GIB:.2f} GiB in the file cache", flush=True)
        Path(out).write_text(json.dumps(results))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
