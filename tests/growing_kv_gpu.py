"""Conversation memory that grows, against all of it allocated at the start: the
same output IDs, reuse and drafts. For Qwen4 and Muse Glimmer.

    quench-build gpu --consumers-paused -- PYTHON tests/growing_kv_gpu.py MODEL \\
        [--dflash DRAFT] [--kv bf16|nvfp4] [--prefill int8|bf16] [--rounds N]

Each round runs both, and the order changes from round to round.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

GIB = 2**30
TIMES = {"first_id_s", "decode_s", "decode_gpu_s", "reset_s", "park_s", "experts"}
MEMORY = {"peak_bytes", "footprint_bytes", "metal_bytes", "thermal"}


def prompt_ids(model):
    root = Path(__file__).parent.parent
    text = "\n".join((root / "docs" / name).read_text()
                     for name in ("experiments.md", "server.md", "muse-glimmer.md"))
    request = dict(messages=[dict(role="user", content=text[:200_000])])
    out = subprocess.run(["build/chat_cli", model], input=json.dumps(request) + "\n",
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["ids"]


def requests(ids):
    """Cross 16,384 positions while decoding and 32,768 while reading, then shrink."""
    sampling = dict(temperature=1, top_p=0.95, top_k=64, seed=57)
    chat, other = ids[:16_000], ids[36_000:36_300]
    yield "grows while it answers", dict(ids=chat, max_tokens=600, preempt_at=500)
    yield "continues after a pause", dict(resume_turn=True)
    yield "short", dict(ids=other, max_tokens=40)
    yield "saved chat is longer", dict(ids=ids[:16_001], max_tokens=20)
    yield "grows while it reads", dict(ids=ids[:33_500], max_tokens=300, sampling=sampling)
    yield "short again", dict(ids=other + ids[:50], max_tokens=40)
    yield "long one again", dict(ids=ids[:33_600], max_tokens=40)
    yield "another chat", dict(ids=ids[35_000:36_200], max_tokens=40)
    yield "the long one is dropped", dict(ids=ids[34_000:34_300], max_tokens=40)
    yield "grows once more", dict(ids=ids[100:17_100], max_tokens=40)


def run(o, ids, growing):
    env = dict(os.environ)
    env.pop("QUENCH_GROWING_KV", None)
    if not growing:
        env["QUENCH_GROWING_KV"] = "off"
    options = dict(model=o.model, metallib="build/stages.metallib", capacity=131_072, chunk=2048,
                   copy_gram=8, park=1, park_bytes=2 * GIB)
    options |= {k: v for k, v in dict(dflash=o.dflash, kv_cache=o.kv, prefill=o.prefill).items()
                if v}
    results = []
    with subprocess.Popen(["build/stream_cli"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as cli:
        def call(**body):
            cli.stdin.write(json.dumps(body) + "\n")
            cli.stdin.flush()
            reply = json.loads(cli.stdout.readline())
            assert "error" not in reply, reply
            return reply

        assert call(open=options)["opened"]
        for name, body in requests(ids):
            r = call(reuse=True, measure=True, turn_max_bytes=2 * GIB, **body)
            results.append(r)
            print(f"{'grows' if growing else 'fixed'}  {name:26} reused {r['reused']:6}  "
                  f"first ID {r['first_id_s']:6.2f} s  decode {r['decode_s']:6.2f} s  "
                  f"Metal {r['metal_bytes'] / GIB:6.2f} GiB  "
                  f"footprint {r['footprint_bytes'] / GIB:6.2f} GiB  heat {r['thermal']}", flush=True)
        assert call(close=True)["closed"]
        cli.stdin.close()
        assert not cli.wait()
    return results


def main():
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        raise SystemExit("run via quench-build gpu --consumers-paused")
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--dflash")
    p.add_argument("--kv")
    p.add_argument("--prefill")
    p.add_argument("--rounds", type=int, default=1)
    o = p.parse_args()
    ids = prompt_ids(o.model)
    assert len(ids) > 37_000, len(ids)
    runs = {False: [], True: []}
    for i in range(o.rounds):
        for growing in (False, True) if i % 2 == 0 else (True, False):
            runs[growing].append(run(o, ids, growing))
    fixed, grows = runs[False][0], runs[True][0]
    for growing, name in ((False, "fixed"), (True, "grows")):
        first, decode = (sum(r[i][key] for r in runs[growing] for i in rows) / o.rounds
                         for key, rows in (("first_id_s", (0, 4, 9)), ("decode_s", (0, 1, 4))))
        print(f"{name}: prompts {first:.2f} s, replies {decode:.2f} s a round", flush=True)
    names = [name for name, _ in requests(ids)]
    for other in runs[False][1:] + runs[True]:
        for name, a, b in zip(names, fixed, other, strict=True):
            for key in a.keys() - TIMES - MEMORY:
                assert a[key] == b[key], (name, key, a[key], b[key])
    assert fixed[0].get("paused") and not fixed[1].get("paused")
    assert fixed[4]["reused"] >= 16_000 and fixed[6]["reused"] >= 32_000
    assert not fixed[9]["reused"]
    # Of 131,072 positions, 65,536 have memory in request 6, 32,768 in 0 and 16,384 in 8.
    saved = [a["metal_bytes"] - b["metal_bytes"] for a, b in zip(fixed, grows, strict=True)]
    assert saved[8] > saved[0] > saved[6] > 0, saved
    print(f"same IDs, reuse and drafts; after a short chat Metal has "
          f"{fixed[8]['metal_bytes'] / GIB:.2f} GiB fixed, {grows[8]['metal_bytes'] / GIB:.2f} growing")


if __name__ == "__main__":
    main()
