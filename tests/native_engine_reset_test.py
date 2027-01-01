"""One C engine serving several requests against a fresh process for each.

Usage: python tests/native_engine_reset_test.py MODEL IDS_FILE [IDS_FILE...] [--variant-limit N]

For each configuration (plain, MTP, and chunks above 8 rows), one engine (src/engine.c, through the
library) serves every prompt in order and then the first again, and in
between refuses a request past the configured capacity without losing its state. Each
request must give the IDs and MTP stats that build/quench-generate gives in
a fresh process with the same flags. --variant-limit keeps at most N saved
graph variants in the engine (the fresh processes keep 256), so a low limit
checks that evicting and re-encoding variants leaves the results unchanged.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = (
    ("--omlx-prefill-schedule --chunk 8 --tokens 48 --mtp 2 --experimental-batch-verify "
     "--experimental-draft-vocab 32768"),
    "--chunk 4 --tokens 32 --mtp 0",
    "--chunk 5 --tokens 24 --mtp 3",
    # Chunks above 8 rows: the large-chunk graph, the head primed with each
    # chunk in one fold, and in 8-row parts.
    "--chunk 64 --tokens 24 --mtp 2 --experimental-batch-verify",
    "--chunk 64 --tokens 24 --mtp 2 --experimental-batch-verify --prime-parts",
    # Drafts copied from repeated context, in shapes the prewarm covers.
    "--chunk 64 --tokens 48 --mtp 1 --experimental-batch-verify --copy-drafts 4",
)

u32 = ct.c_uint32


class Options(ct.Structure):
    _fields_ = [("capacity", u32), ("depth", u32), ("vocab_limit", u32), ("chunk", u32), ("short_chunk", u32),
                ("narrow_below", u32),
                ("batch_verify", ct.c_int), ("reserve_last", ct.c_int), ("prewarm", ct.c_int),
                ("overlap", ct.c_int), ("variant_limit", u32), ("scratch_limit", ct.c_uint64),
                ("copy_gram", u32), ("copy_limit", u32),
                ("prime_parts", ct.c_int), ("masked_attention", ct.c_int),
                ("park_count", u32), ("park_bytes", ct.c_uint64),
                ("kv_cache_q4", ct.c_int), ("dflash_dir", ct.c_char_p),
                ("no_dspark", ct.c_int), ("dflash_max_rows", u32),
                ("mtp_optional", ct.c_int),
                ("prefix_dir", ct.c_char_p), ("prefix_bytes", ct.c_uint64),  # glimmer_prefix_* aliases
                ("save_chats", ct.c_int),
                ("expert_bytes", ct.c_uint64),
                ("ext_arch", u32), ("arch_ext", ct.c_void_p)]  # qd_engine_options, in order


class ExpertUse(ct.Structure):
    _fields_ = [("used", ct.c_uint64), ("read", ct.c_uint64), ("wait_s", ct.c_double)]


class Result(ct.Structure):
    _fields_ = [("bind_s", ct.c_double), ("prewarm_s", ct.c_double), ("reset_s", ct.c_double),
                ("first_id_s", ct.c_double), ("decode_wall_s", ct.c_double), ("decode_gpu_s", ct.c_double),
                ("chunks", u32), ("prewarm_variants", u32), ("variants", u32), ("overlapped", u32),
                ("evictions", u32), ("mtp", u32 * 4), ("copy", u32 * 3), ("scratch_bytes", ct.c_uint64),
                ("chunk_seconds", ct.POINTER(ct.c_double)),
                ("reused", u32), ("reuse_source", u32), ("generated", u32),
                ("parked", u32), ("parked_bytes", ct.c_uint64), ("park_s", ct.c_double),
                ("shared", u32), ("fork", u32),
                ("prompt_experts", ExpertUse), ("reply_experts", ExpertUse)]  # qd_engine_result, in order


def options(flags, capacity, variant_limit=0):
    words = flags.split()

    def value(name, default=0):
        return int(words[words.index(name) + 1]) if name in words else default
    return Options(capacity=capacity, depth=value("--mtp"), vocab_limit=value("--experimental-draft-vocab"),
                   chunk=value("--chunk", 4), batch_verify="--experimental-batch-verify" in words,
                   reserve_last="--omlx-prefill-schedule" in words, prewarm=1, overlap=1,
                   variant_limit=variant_limit, copy_gram=value("--copy-drafts"),
                   prime_parts="--prime-parts" in words)


def fresh(a, flags, ids):
    done = subprocess.run([str(a.build / "quench-generate"), str(a.model), "--no-autotune", *flags.split(),
                           "--ids", *map(str, ids)], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    d = json.loads(done.stdout)
    stats = d["mtp"]
    return d["generated_ids"], (stats["proposed"], stats["accepted"], stats["target_calls"],
                                stats["verification_blocks"]) if stats else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path, nargs="+")
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--variant-limit", type=int, default=0)
    a = p.parse_args()
    prompts = [json.loads(f.read_text()) for f in a.ids]
    lib = ct.CDLL(str(a.build / "stage_device.dylib"))
    lib.qd_engine_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(Options), ct.c_char_p, ct.c_size_t]
    lib.qd_engine_open.restype = ct.c_void_p
    lib.qd_engine_generate.argtypes = [ct.c_void_p, ct.POINTER(u32), u32, u32, ct.POINTER(u32),
                                       ct.POINTER(Result)]
    lib.qd_engine_error.argtypes = [ct.c_void_p]
    lib.qd_engine_error.restype = ct.c_char_p
    lib.qd_engine_close.argtypes = [ct.c_void_p]
    for flags in CONFIGS:
        words = flags.split()
        tokens = int(words[words.index("--tokens") + 1])
        capacity = max(len(ids) for ids in prompts) + tokens - 1
        error = ct.create_string_buffer(512)
        config = options(flags, capacity, a.variant_limit)
        engine = lib.qd_engine_open(str(a.model).encode(), str(a.build / "stages.metallib").encode(),
                                    ct.byref(config), error,
                                    len(error))
        if not engine:
            raise AssertionError(error.value.decode())
        served = []
        try:
            sequence = [*range(len(prompts)), "too long", 0]
            for n, which in enumerate(sequence):
                result = Result()
                if which == "too long":
                    ids = [prompts[0][0]] * (capacity - tokens + 2)
                    status = lib.qd_engine_generate(engine, (u32 * len(ids))(*ids), len(ids), tokens,
                                                    (u32 * tokens)(), ct.byref(result))
                    if status == 0 or b"below position" not in lib.qd_engine_error(engine):
                        raise AssertionError("a request one position past capacity was not refused")
                    continue
                ids = prompts[which]
                out = (u32 * tokens)()
                if lib.qd_engine_generate(engine, (u32 * len(ids))(*ids), len(ids), tokens, out,
                                          ct.byref(result)):
                    raise AssertionError(lib.qd_engine_error(engine).decode())
                # Check the schedule too. A missing field in Options once
                # shifted reserve_last and silently changed prefill.
                tail = config.reserve_last
                chunks = (len(ids) - tail + config.chunk - 1) // config.chunk + tail
                assert result.chunks == chunks, (flags, result.chunks, chunks)
                if a.variant_limit:
                    assert result.variants <= a.variant_limit, (flags, result.variants)
                stats = tuple(result.mtp) if config.depth else None
                served.append((n, which, ids, list(out), stats, result.reset_s, result.first_id_s,
                               (tokens - 1) / result.decode_wall_s, result.evictions))
        finally:
            lib.qd_engine_close(engine)
        # Fresh processes only after the engine's requests, so they do not
        # disturb its timings.
        for n, which, ids, out, stats, reset, first, rate, evictions in served:
            expected = fresh(a, flags, ids)
            if (out, stats) != expected:
                raise AssertionError(f"[{flags}] request {n} ({a.ids[which].name}): "
                                     f"C engine {out} {stats}, fresh {expected}")
            print(f"[{flags}] request {n} ({a.ids[which].name}, {len(ids)} IDs): IDs and stats match "
                  f"a fresh process; reset {reset * 1e3:.1f} ms, first ID {first:.3f} s, {rate:.1f} tok/s, "
                  f"{evictions} evictions so far")


if __name__ == "__main__":
    main()
