"""Qwen4 empty-prefix resets after a different conversation, in an exclusive GPU window.

python tests/qwen4_reset_test.py MODEL build/stream_cli build/stages.metallib [DFLASH]
"""
import sys

from prefix_reuse_test import Engine


def main():
    model, cli, lib, *draft = sys.argv[1:]
    # Cross both the sparse-attention and draft-ring boundaries. Finish
    # inside a partial index block, then ask for unrelated shorter prompts.
    dirty = [500 + (71 * i) % 3000 for i in range(4203)]
    sampled = dict(seed=113, temperature=0.8, top_k=100, top_p=0.93, presence=1.0)
    prompts = [([279, 6511, 314, 6124], None),
               ([1000 + (31 * i) % 2300 for i in range(2071)], sampled)]
    for kv, chunk in (("bf16", 513), ("nvfp4", 2048)):
        def open_engine():
            return Engine(cli, model, lib, 8192, chunk, dflash=draft[0] if draft else None, kv_cache=kv)

        def run(engine, ids, sampling, reuse):
            r = engine.run(ids, 24, reuse, sampling=sampling)
            assert r["reused"] == 0 and r["source"] == 0 and r["out"], r
            return r["out"], r["proposed"], r["accepted"]

        expected = []
        for ids, sampling in prompts:
            fresh = open_engine()
            try:
                expected.append(run(fresh, ids, sampling, False))
            finally:
                fresh.close()

        e = open_engine()
        try:
            for reuse in (True, False):
                # Leave cached IDs and partially filled state behind, including
                # an interrupted sampled request with presence penalties.
                e.run(dirty, 32, True, stop_after=9, sampling=sampled)
                for i, (ids, sampling) in enumerate(prompts):
                    got = run(e, ids, sampling, reuse)
                    assert got == expected[i], (kv, reuse, i, got, expected[i])
            print(kv, "matched fresh IDs and draft counts after cache misses and disabled reuse")
        finally:
            e.close()


if __name__ == "__main__":
    main()
