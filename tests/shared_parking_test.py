"""Qwen4 host page sharing across branches, restores and eviction (exclusive GPU)."""

import random
import sys

from prefix_reuse_test import Engine


def main():
    model, cli, lib, *draft = sys.argv[1:]
    rng = random.Random(73)
    common = [rng.randrange(256, 50000) for _ in range(8192)]
    prompts = [common + [1000 + i] * 37 for i in range(4)]
    other = [42] * len(prompts[0])

    def exercise(limit, budget):
        engine = Engine(cli, model, lib, 16384, 2048, park=limit, park_bytes=budget,
                        kv_cache="nvfp4", dflash=draft[0] if draft else None)
        try:
            def run(ids):
                result = engine.send(dict(ids=ids, reuse=True, max_tokens=8))
                assert "error" not in result and len(result["out"]) == 8, result
                assert result["parked"] <= limit and result["parked_bytes"] <= budget
                return result

            first = [run(p) for p in prompts]
            one, two = first[1:3]
            assert one["parked"] == 1 and two["parked"] == 2
            # The second branch adds private state but shares complete KV pages.
            assert one["parked_bytes"] < two["parked_bytes"] < 2 * one["parked_bytes"]
            # Evict the first owner and then replace the live sequence entirely.
            unrelated = run(other)
            assert unrelated["reused"] == 0
            saved = prompts[-1] + first[-1]["out"]
            resumed = run(saved + [91, 92])
            assert resumed["source"] == 4 and resumed["reused"] == len(saved) - 1, resumed
            return first, resumed
        finally:
            engine.close()

    wide, a = exercise(4, 4 << 30)
    tight, b = exercise(2, wide[2]["parked_bytes"])
    assert tight[3]["parked"] == 2
    for x, y in zip(wide + [a], tight + [b], strict=True):
        for key in ("out", "accepted", "proposed"):
            assert x[key] == y[key], (key, x, y)
    print("shared pages, exact byte limit, eviction, unrelated prompt and restore passed")


if __name__ == "__main__":
    main()
