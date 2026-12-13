"""Profile the C engine's last prefill chunk by kernel.

Usage: python tools/profile_prefill.py MODEL IDS_FILE [--count N] [--chunk 2048]
       [--granularity precise|relaxed] [--skip PREFIXES] [--top 25] [--build DIR]

One request of the first N IDs of IDS_FILE (one generated token) runs through
the engine in build/stage_device.dylib with GPU timestamps at the start of
every barrier interval. The last prefill chunk is the last submission, so its
intervals are what the device keeps. Each interval's time goes to its first
kernel; an interval may hold further independent kernels. Precise timestamps
can serialize the encoder, so the total is a little above the chunk's time
without them (also printed, from a second, untimed request in the same
engine). --skip leaves kernels with these comma-separated prefixes out of
both requests: their output is garbage, and the drop in chunk time bounds
their cost.

--trace writes tab-separated intervals to stderr for every trunk chunk before
any draft submission. Fields are prefill, position, rows, layer, op, first
kernel and seconds. Redirect stderr to a file and filter for prefill lines.
Layer -1 is embedding and layer count is the final mixer and head.
"""
import argparse
import ctypes as ct
from collections import defaultdict
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from native_engine_reset_test import Options, Result  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=2048)
    # Relaxed timestamps read back as zeros after the first on the M5 Max
    # (December 10, 2026), so precise is the default.
    p.add_argument("--granularity", choices=("precise", "relaxed"), default="precise")
    p.add_argument("--skip", default="")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--kv-cache", choices=("bf16", "nvfp4"), default="bf16")
    p.add_argument("--dflash", type=Path)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    a = p.parse_args()
    if a.dflash and not a.trace:
        p.error("--dflash requires --trace because draft commits replace the last trunk stamps")
    if a.trace:
        os.environ["QUENCH_TRACE_PREFILL"] = "1"
    text = a.ids.read_text()  # a JSON list or whitespace-separated IDs
    ids = [int(t) for t in text.replace("[", " ").replace("]", " ").replace(",", " ").split()][:a.count]
    lib = ct.CDLL(str(a.build / "stage_device.dylib"))
    lib.qd_engine_open.restype = ct.c_void_p
    lib.qd_engine_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(Options), ct.c_char_p, ct.c_size_t]
    lib.qd_engine_generate.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.c_uint32, ct.c_uint32,
                                       ct.POINTER(ct.c_uint32), ct.POINTER(Result)]
    lib.qd_engine_error.restype = ct.c_char_p
    lib.qd_engine_error.argtypes = [ct.c_void_p]
    lib.qd_engine_close.argtypes = [ct.c_void_p]
    lib.stage_stamp_kernel.restype = ct.c_char_p
    lib.stage_stamp_seconds.restype = ct.c_double
    lib.stage_profile_skip.argtypes = [ct.c_char_p]

    error = ct.create_string_buffer(512)
    o = Options(capacity=len(ids) + 1, chunk=a.chunk, prewarm=1, overlap=1,
                kv_cache_q4=int(a.kv_cache == "nvfp4"), batch_verify=int(bool(a.dflash)),
                dflash_dir=os.fsencode(a.dflash) if a.dflash else None)
    engine = lib.qd_engine_open(str(a.model).encode(), str(a.build / "stages.metallib").encode(),
                                ct.byref(o), error, len(error))
    if not engine:
        raise SystemExit(error.value.decode())
    try:
        lib.stage_profile_skip(a.skip.encode())
        buffer = (ct.c_uint32 * len(ids))(*ids)
        out = (ct.c_uint32 * 1)()

        def request():
            r = Result()
            status = lib.qd_engine_generate(engine, buffer, len(ids), 1, out, ct.byref(r))
            if status and not a.skip:
                raise SystemExit(lib.qd_engine_error(engine).decode())
            if not status and r.chunks != (len(ids) + a.chunk - 1) // a.chunk:
                raise SystemExit(f"unexpected prefill schedule: {r.chunks} chunks for {len(ids)} IDs")
            return [r.chunk_seconds[i] for i in range(r.chunks)] if r.chunk_seconds else []

        plain = request()
        if lib.stage_profile_dispatches(1 if a.granularity == "precise" else 2):
            raise SystemExit("no timestamp heap")
        first = out[0]
        request()
        if not a.skip and out[0] != first:
            raise SystemExit(f"profiling changed first ID: {first} -> {out[0]}")
        if a.trace:
            print(f"first ID {first}, chunks {[round(s, 3) for s in plain]} s without stamps")
            return
        count = lib.stage_stamp_count()
        if count < 2:
            raise SystemExit("no timestamps: the last submission was not a timed prefill chunk")
        times = defaultdict(float)
        intervals = defaultdict(int)
        for k in range(count - 1):
            name = lib.stage_stamp_kernel(k).decode()
            times[name] += lib.stage_stamp_seconds(k + 1) - lib.stage_stamp_seconds(k)
            intervals[name] += 1
        total = lib.stage_stamp_seconds(count - 1)
        print(f"chunks {[round(s, 3) for s in plain]} s untimed; last chunk {total * 1e3:.1f} ms timed "
              f"over {count - 1} intervals")
        for name, t in sorted(times.items(), key=lambda kv: -kv[1])[:a.top]:
            print(f"{t * 1e3:8.2f} ms {100 * t / total:5.1f}%  {intervals[name]:4d}  {name}")
    finally:
        lib.qd_engine_close(engine)


if __name__ == "__main__":
    main()
