"""NemoChonk conversation reuse equals a fresh request, on the converted checkpoint.

Reuse resumes only at the last prompt's checkpoint and replays everything
after it as prefill (docs/nemochonk.md#prefix-reuse), so every reused
request's complete output IDs and final BF16 logits must equal a request
that prefills the same IDs from position 0. One engine per copy setting
(copy_gram 0 and 8, with parking) runs a conversation: a live extension, an
exact repeat, a cancellation during decode, the live sequence itself, a fork
inside a reply, a stop before feedback, a switch that parks and restores
both conversations, seeded sampling and a fixed-ID run. The fresh controls
run last, since a request without reuse clears the live conversation: once
whole, and once split where the reused state ended. A model with an MTP head
also runs with three drafts from it. The split request must then accept as many
of them, which shows that the head's own state came back too. So must a reply
that is paused and continued.

    quench-build gpu --consumers-paused -- make nemochonk-prefix-gpu-test
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nemochonk_drafts_test import has_head  # noqa: E402

NONE, SNAPSHOT, LIVE, EXACT, PARKED = range(5)


def session(binary, model, metallib, copy_gram, mtp=0):
    failures, plan = [], f"mtp={mtp}" if mtp else f"copy_gram={copy_gram}"
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as cli:
        def call(**body):
            print(json.dumps(body), file=cli.stdin, flush=True)
            result = json.loads(cli.stdout.readline())
            assert "error" not in result, result.get("error")
            return result

        assert call(open=dict(model=model, metallib=metallib, capacity=4096, chunk=512,
                              copy_gram=copy_gram, mtp=mtp, park=2, park_bytes=2 << 30))["opened"]
        controls, accepted = [], 0

        def check(name, ok, detail=""):
            print("ok  " if ok else "FAIL", plan, name, detail, flush=True)
            if not ok:
                failures.append(f"{plan} {name} {detail}")

        def run(name, ids, n, reused=0, source=NONE, fresh=True, **kw):
            nonlocal accepted
            request = dict(ids=ids, max_tokens=n, logits=True, reuse=True)
            request.update(kw)
            r = call(**request)
            check(f"{name}: reuse", (r["reused"], r["source"]) == (reused, source),
                  f"got {(r['reused'], r['source'])} want {(reused, source)} shared {r['shared']}")
            assert r["logits"] and len(r["out"]) == r["generated"]
            accepted += r.get("accepted", 0)
            print(f"  {name}: {len(ids)} IDs, reused {r['reused']} source {r['source']}, "
                  f"first ID {1000 * r['first_id_s']:.1f} ms, accepted {r.get('accepted')}", flush=True)
            if fresh:
                controls.append((name, ids, n, kw, r))
            return r

        # A repeated passage, so copies propose and accept drafts, that
        # crosses the first sparse step (position 2,048) while decoding.
        x = [1000 + (73 * i) % 32000 for i in range(1000)]
        a = [1] + x + x + x[:42]
        more = [4830, 1956, 7111, 1370]
        r1 = run("T1 cold", a, 24)
        t2 = a + r1["out"][:-1] + more
        r2 = run("T2 extends the live sequence", t2, 24, len(a), SNAPSHOT)
        rep = run("T2 exact repeat", t2, 24, len(t2), EXACT, fresh=False)
        check("T2 exact repeat == T2", (rep["out"], rep["logits"]) == (r2["out"], r2["logits"]))
        short = run("T2 cancelled during decode", t2, 9, len(t2), EXACT, fresh=False, stop_after=3)
        check("cancelled == T2 prefix", short["out"] == r2["out"][:3])
        # The live sequence now ends after the two IDs fed back.
        live = t2 + short["out"][:-1]
        r3 = run("equals the live sequence", live, 8, len(t2), SNAPSHOT)
        fork = live + r3["out"][:2] + [(r3["out"][2] + 1) % 32000, 1234]
        r4 = run("fork inside the reply", fork, 6, len(live), SNAPSHOT)
        stop = run("stop before feedback", fork, 8, len(fork), EXACT, stops=[r4["out"][0]])
        check("stop == first ID", stop["out"] == r4["out"][:1])
        after = fork + stop["out"]
        r5 = run("after the stop (live at its prompt)", after, 6, len(fork), LIVE)

        # A second conversation parks the first; each comes back parked.
        b = [1] + [2000 + (311 * i) % 30000 for i in range(46)]
        rb = run("B cold (parks A)", b, 12)
        back = after + r5["out"][:-1] + more
        run("back to A (parked)", back, 12, len(after), PARKED)
        b2 = b + rb["out"][:-1] + more[::-1]
        run("back to B (parked)", b2, 12, len(b), PARKED)

        # Sampling draws from the restored logits with a fresh RNG and penalty
        # history; a fixed-ID run clears the live conversation.
        settings = dict(temperature=0.7, top_p=0.95, seed=123, presence=0.25)
        s1 = run("sampled", b, 5, sampling=settings, fresh=False)
        s2 = run("sampled repeat", b, 5, len(b), EXACT, sampling=settings, fresh=False)
        check("sampled repeat == sampled", s2["out"] == s1["out"])
        fixed = call(ids=b, max_tokens=4, reuse=True, fixed=True)
        if copy_gram or mtp:
            check("accepted drafts", accepted > 0, f"accepted {accepted}")

        for name, ids, n, kw, got in controls:
            cold = call(ids=ids, max_tokens=n, logits=True, reuse=False, **kw)
            check(f"{name} == fresh", (cold["out"], cold["logits"]) == (got["out"], got["logits"]),
                  f"IDs equal {cold['out'] == got['out']}")
            if 0 < got["reused"] < len(ids):
                split = call(ids=ids, max_tokens=n, logits=True, reuse=False, splits=[got["reused"]], **kw)
                check(f"{name} == fresh split at {got['reused']}",
                      (split["out"], split["logits"]) == (got["out"], got["logits"]))
                if mtp:
                    counts = [(x["accepted"], x["proposed"]) for x in (split, got)]
                    check(f"{name}: the head drafts the same", counts[0] == counts[1], str(counts))
        s3 = call(ids=b, max_tokens=5, reuse=False, sampling=settings)
        check("sampled == fresh", s3["out"] == s1["out"])
        cold_b = call(ids=b, max_tokens=4, reuse=False)
        check("fixed == fresh stream", fixed["out"] == cold_b["out"])
        whole = call(ids=a, max_tokens=24, reuse=False, logits=True)
        part = call(ids=a, max_tokens=24, reuse=False, preempt_at=9)
        call(ids=b, max_tokens=4, reuse=False)
        rest = call(ids=[], max_tokens=24, resume_turn=True, logits=True)
        check("paused and continued == whole", part.get("paused") and rest["logits"] == whole["logits"]
              and part["out"] + rest["out"] == whole["out"])
        if mtp:
            check("continued: the head drafts the same", rest["accepted"] == whole["accepted"],
                  f"{rest['accepted']} {whole['accepted']}")
        assert call(close=True)["closed"]
        cli.stdin.close()
        assert cli.wait(timeout=60) == 0
    return failures


def main(binary, model, metallib, *plans):
    """Plans are copy_gram values, or mtp3 for three drafts from the head."""
    if not __debug__ or os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("run with quench-build gpu and Python assertions enabled")
    failures = []
    for plan in plans or ["0", "8"] + ["mtp3"] * has_head(model):
        drafts = plan.startswith("mtp")
        failures += session(binary, model, metallib, 0 if drafts else int(plan), int(plan[3:]) if drafts else 0)
    for f in failures:
        print("FAIL", f)
    print(f"{len(failures)} failures")
    if failures:
        raise SystemExit(1)
    print("NemoChonk prefix: every reused request equals a fresh one (IDs and logits)")


if __name__ == "__main__":
    main(*sys.argv[1:])
