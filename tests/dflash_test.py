"""Check DFlash2 ring wrap, branching, parking and seeded draws on Metal."""
import sys
from pathlib import Path

from prefix_reuse_test import Engine


def aligned_replay(cli, model, lib, draft, ids):
    """Compare with uninterrupted greedy prefill, including across a park."""
    e = Engine(cli, model, lib, 12288, 2048, park=3, park_bytes=2 << 30,
               dflash=draft, kv_cache="bf16")
    try:
        def run(prompt, reuse=True, splits=()):
            result = e.send(dict(ids=prompt, reuse=reuse, max_tokens=48,
                                 early_mark=True, splits=splits))
            assert "error" not in result, result.get("error")
            return result

        target = ids[:11441]
        fresh = run(target, False)
        # Even an aligned mark is unusable if an earlier split shifted it.
        run(ids[:10813], splits=[3073])
        seed = run(ids[:10813])
        assert seed["reused"] == 0
        run(ids[10000:12000])
        warm = run(target)
        assert warm["source"] == 4 and warm["reused"] == 10240 and not warm["fork"]
        exact = run(target)
        assert exact["source"] == 3
        for key in ("out", "proposed", "accepted"):
            assert fresh[key] == warm[key] == exact[key], key
        print("Greedy aligned DFlash2 replay passed", flush=True)
    finally:
        e.close()


def main():
    from tokenizer_test import reference

    model, draft, cli, lib = sys.argv[1:]
    enc = reference(Path(model))
    text = Path("src/decode_loop.c").read_text()
    ids = enc.encode(text, disallowed_special=())
    assert len(ids) > 12000
    aligned_replay(cli, model, lib, draft, ids)
    sampling = dict(temperature=0.6, top_p=0.95, top_k=20, seed=117)
    for kv, chunk in (("nvfp4", 2048), ("bf16", 513)):
        e = Engine(cli, model, lib, 12288, chunk, park=4, park_bytes=3 << 30,
                   dflash=draft, kv_cache=kv)
        try:
            def run(prompt, reuse=True, splits=()):
                return e.run(prompt, 48, reuse, splits, sampling=sampling)

            def check(name, a, b):
                for key in ("out", "proposed", "accepted"):
                    assert a[key] == b[key], (name, kv, key, a, b)
                print(kv, name, a["reused"], a["accepted"], a["proposed"], flush=True)

            # A copied token must not force the two-row graph, which
            # overwrites the first target row before the sample is drawn.
            records = enc.encode("".join(f"record {i:04d} value {7*i:05d}\n"
                                         for i in range(60)), disallowed_special=())
            repeated = records + records[:7]
            greedy = e.run(repeated, 3, False)
            one = e.run(repeated, 3, False, sampling=dict(temperature=1, top_k=1, seed=17))
            assert one["out"] == greedy["out"] and one["proposed"] == 0, (one, greedy)
            for k in (0, 100):
                args = dict(temperature=.8, top_p=1, top_k=k, seed=93)
                check(f"seeded top_k {k}", e.run(ids[:128], 32, False, sampling=args),
                      e.run(ids[:128], 32, False, sampling=args))

            prompt = ids[:9740]
            other = ids[10000:12000]
            # Force the first differing ID at the reference split even
            # when both code fragments happen to start with whitespace.
            branch = ids[:9371] + [(ids[9371] + 1) % 10000] + other[:63]
            second = ids[:9371] + [(ids[9371] + 2) % 10000] + other[:63]
            fresh = run(prompt, False, [8192])
            fork = run(branch, False, [8192, 9371])
            fresh_second = run(second, False, [8192, 9371])
            # Clear the non-reused reference branch before creating marks.
            run(other, False)
            check("wrap", run(prompt), fresh)
            exact = run(prompt)
            assert exact["source"] == 3
            check("exact", exact, fresh)
            assert exact["parked"] > 0, exact  # sampling can branch
            run(other)
            parked = run(branch)
            assert parked["source"] == 4 and parked["reused"] == 8192, parked
            assert parked["fork"] == 9371, parked
            check("parked mark", parked, fork)
            run(other)
            again = run(branch)
            assert again["source"] == 4 and again["reused"] == len(branch), again
            check("restored exact fork", again, fork)
            run(other)
            partial = run(second)
            assert partial["source"] == 4 and partial["reused"] == 9371, partial
            check("restored fork", partial, fresh_second)
            # Use a new sequence, then retry it. Changing the budget
            # must still preserve the longer suffix for continuation.
            unique = ids[4800:6400]
            first = e.run(unique, 24, True)
            retry = e.run(unique, 24, True)
            assert retry["source"] == 3 and retry["parked_bytes"] == first["parked_bytes"]
            check("greedy retry", retry, first)
            shorter = e.run(unique, 16, True)
            resumed = e.run(unique + first["out"] + [1], 8, True)
            assert shorter["source"] == 3 and resumed["source"] == 4, resumed
            assert resumed["reused"] == len(unique) + 23, resumed

            alternate = ids[2500:4201]
            original = e.run(alternate, 24, True)
            run(other)
            short = e.run(alternate, 16, True)
            assert short["source"] == 4 and short["reused"] == len(alternate), short
            assert short["out"] == original["out"][:16]
            resumed = e.run(alternate + original["out"] + [1], 8, True)
            assert resumed["source"] == 4 and resumed["reused"] == len(alternate) + 23, resumed
        finally:
            e.close()


if __name__ == "__main__":
    main()
