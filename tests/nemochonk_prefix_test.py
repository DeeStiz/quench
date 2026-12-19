"""Exercise the resident NemoChonk state on the converted checkpoint."""

import json
import os
import subprocess
import sys

NONE, SNAPSHOT, LIVE, EXACT = range(4)


def main(binary, model, metallib):
    if not __debug__ or os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("run with quench-build gpu and Python assertions enabled")
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as cli:
        def call(**body):
            print(json.dumps(body), file=cli.stdin, flush=True)
            result = json.loads(cli.stdout.readline())
            assert "error" not in result, result.get("error")
            return result

        assert call(open=dict(model=model, metallib=metallib, capacity=4096, chunk=512))["opened"]

        def run(ids, n, reused=0, source=NONE, **kw):
            request = dict(ids=ids, max_tokens=n, logits=True, reuse=True)
            request.update(kw)
            result = call(**request)
            assert (result["reused"], result["source"]) == (reused, source), (
                result["reused"], result["source"], reused, source)
            assert result["logits"] and len(result["out"]) == result["generated"]
            assert result["parked"] == result["parked_bytes"] == 0
            print(len(ids), source, reused, round(1000 * result["first_id_s"], 2), "ms", flush=True)
            return result["out"], result["logits"]

        # Fixed valid IDs straddle the first sparse step. The live frontier
        # includes every output fed back, but not the last one returned.
        a = [1] + [1000 + (73 * i) % 32000 for i in range(2042)]
        answer = run(a, 10)
        assert run(a, 10, len(a), EXACT) == answer
        generated, last = answer
        frontier = a + generated[:-1]
        assert run(frontier, 1, len(frontier), EXACT) == (generated[-1:], last)
        # Promote a live frontier to a new prompt, then cancel during decode.
        short = run(frontier, 9, len(frontier), EXACT, stop_after=3)
        assert len(short[0]) == 3
        assert run(frontier, 3, len(frontier), EXACT) == short
        # A live extension from the consumed tokens must reproduce the
        # continuation of the same replayed sequence.
        more = [4830, 1956, 7111, 1370]
        turn = frontier + short[0][:-1] + more
        extension = run(turn, 4, len(frontier) + 2, LIVE)
        assert run(a, 10) == answer
        assert run(frontier, 3, len(frontier), EXACT) == short
        assert run(turn, 4, len(frontier) + 2, LIVE) == extension

        # A fork inside generated output replays from the prompt snapshot.
        # A fresh prefill with the same boundary is the numerical control.
        b = a[:47]
        reply, _ = run(b, 6)
        fork = b + reply[:2] + [(reply[2] + 1) % 32000, 1234]
        restored = run(fork, 4, len(b), SNAPSHOT)
        assert run(fork, 4, reuse=False, splits=[len(b)]) == restored
        fresh = run(b, 4)
        assert run(b, 4, len(b), EXACT) == fresh
        # A stop emitted before feedback cannot extend the live state.
        stopped, _ = run(b, 8, len(b), EXACT, stops=[fresh[0][0]])
        assert stopped == fresh[0][:1]
        after_stop = run(b + stopped, 3, len(b), LIVE)
        assert run(b + stopped, 3, reuse=False, splits=[len(b)]) == after_stop
        assert run(b, 4) == fresh
        assert run(b, 4, fixed=True) == fresh
        assert run(b, 4) == fresh
        # Sampling must use the restored full logits, including the first
        # draw, with a fresh RNG and penalty history for each request.
        settings = dict(temperature=0.7, top_p=0.95, seed=123, presence=0.25)
        sampled = run(b, 5, len(b), EXACT, sampling=settings)
        assert run(b, 5, len(b), EXACT, sampling=settings) == sampled
        assert run(b, 5, reuse=False, sampling=settings) == sampled
        assert call(close=True)["closed"]
        cli.stdin.close()
        assert cli.wait(timeout=30) == 0
    print("NemoChonk prefix: exact logits, live append, fork, cancellation and sampling passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
