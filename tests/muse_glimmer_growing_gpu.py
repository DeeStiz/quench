"""Muse Glimmer with memory that grows with the conversation, against all of it
allocated at the start: the same output IDs, reuse and drafts.

    quench-build gpu --consumers-paused -- PYTHON tests/muse_glimmer_growing_gpu.py MODEL DRAFT
"""
import json
import os
from pathlib import Path
import subprocess
import sys

GIB = 2**30
TIMES = {"first_id_s", "decode_s", "decode_gpu_s", "reset_s", "park_s"}
MEMORY = {"peak_bytes", "footprint_bytes", "metal_bytes", "thermal"}


def prompt_ids(model):
    root = Path(__file__).parent.parent
    text = "\n".join((root / "docs" / name).read_text()
                     for name in ("experiments.md", "server.md", "muse-glimmer.md"))
    request = dict(messages=[dict(role="user", content=text[:200_000])], reasoning_effort="low")
    out = subprocess.run(["build/chat_cli", model], input=json.dumps(request) + "\n",
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["ids"]


def requests(ids):
    """Cross 16,384 positions while decoding, 32,768 while reading, and shrink."""
    sampling = dict(temperature=1, top_p=0.95, top_k=64, seed=57)
    chat, other = ids[:16_000], ids[36_000:36_300]
    yield "grows while it answers", dict(ids=chat, max_tokens=600, preempt_at=500)
    yield "continues after a pause", dict(resume_turn=True)
    yield "short, memory given back", dict(ids=other, max_tokens=40)
    yield "saved chat is longer", dict(ids=ids[:16_001], max_tokens=20)
    yield "grows while it reads", dict(ids=ids[:33_500], max_tokens=300, sampling=sampling)
    yield "short again", dict(ids=other + ids[:50], max_tokens=40)
    yield "long one again", dict(ids=ids[:33_600], max_tokens=40)


def run(model, draft, ids, growing):
    env = dict(os.environ)
    env.pop("QUENCH_GROWING_KV", None)
    if not growing:
        env["QUENCH_GROWING_KV"] = "off"
    results = []
    with subprocess.Popen(["build/stream_cli"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as cli:
        def call(**body):
            cli.stdin.write(json.dumps(body) + "\n")
            cli.stdin.flush()
            reply = json.loads(cli.stdout.readline())
            assert "error" not in reply, reply
            return reply

        assert call(open=dict(model=model, metallib="build/stages.metallib", capacity=131_072,
                              chunk=2048, dflash=draft, prefill="int8", copy_gram=8,
                              park=3, park_bytes=2 * GIB))["opened"]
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
    model, draft = sys.argv[1:]
    ids = prompt_ids(model)
    assert len(ids) > 37_000, len(ids)
    fixed = run(model, draft, ids, False)
    grows = run(model, draft, ids, True)
    for (name, _), a, b in zip(requests(ids), fixed, grows, strict=True):
        for key in a.keys() - TIMES - MEMORY:
            assert a[key] == b[key], (name, key, a[key], b[key])
    assert fixed[0].get("paused") and not fixed[1].get("paused")
    assert fixed[3]["reused"] >= 15_000 and fixed[6]["reused"] >= 33_000
    # A short conversation needs an eighth of what 131,072 positions take.
    assert fixed[2]["metal_bytes"] - grows[2]["metal_bytes"] > GIB
    assert grows[5]["metal_bytes"] < grows[4]["metal_bytes"]
    print("Glimmer growing memory: same IDs, reuse and drafts as with all of it allocated")


if __name__ == "__main__":
    main()
