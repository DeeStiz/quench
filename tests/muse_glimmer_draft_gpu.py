"""Single-row vs DFlash-2 checks for a Glimmer 1.5 model (packed INT4 or MLX).

Blocks of up to EXACT rows must reproduce plain decoding bit for bit, on a
prompt that repeats one line, where the assistant fills its blocks. Wider blocks
use the matrix kernels, so they follow the plain run's IDs and must keep its
scores and draws within small limits. They run on ordinary text: the repeated
line is so sensitive to rounding that plain decoding itself is up to 0.19 (KL)
from FP32 there. The scheduler rarely picks wide blocks on such text, so
build/stream_wide_cli gives every block its full width.
tests/muse_glimmer_oracle.py judges wide blocks against FP32.
"""
import argparse
import array
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
EXACT = 5  # widest block on the exact kernels (MGDF_TILE - 1)
MAX_KL = 0.03  # per final distribution; 0.0114 was the largest of 640 measured
MAX_DRAWS = 0.05  # share of target draws that may differ from plain decoding


def log_softmax(text):
    # stream_cli prints each BF16 score with its high byte first.
    bits = array.array("H", bytes.fromhex(text))
    if sys.byteorder == "little":
        bits.byteswap()
    wide = array.array("I", (b << 16 for b in bits))
    scores = array.array("f", wide.tobytes())
    top = max(scores)
    assert math.isfinite(top)
    total = math.log(math.fsum(math.exp(s - top) for s in scores)) + top
    return [s - total for s in scores]


def divergence(a, b):
    a, b = log_softmax(a), log_softmax(b)
    return math.fsum(math.exp(p) * (p - q) for p, q in zip(a, b))


def requests(ids):
    """Turns that cover state changes, with every prompt cut from the same IDs."""
    assert len(ids) >= 4160
    sample = dict(temperature=1, top_k=64, top_p=0.95, seed=20261219)
    # Force a run of groups absent from the long prompt, then retry the
    # same prompt normally. Compare target draws before replacements too.
    seen = {i // 4 for i in ids[:4100]}
    rare = [i for i in range(120000, 121024, 4) if i // 4 not in seen][:15]
    assert len(rare) == 15
    turns = [
        dict(ids=ids[:120], max_tokens=25),
        dict(ids=ids[:126], max_tokens=29, sampling=sample),
        dict(ids=ids[:195], max_tokens=32, sampling=dict(sample, presence=0.7)),
        dict(ids=ids[:278], max_tokens=36, stop_after=3, sampling=sample),
        dict(ids=ids[:278], max_tokens=19, sampling=sample),
        dict(ids=ids[:293], max_tokens=31, sampling=sample),
        dict(ids=ids[:2041], max_tokens=39, sampling=sample),
        dict(ids=ids[:2041], max_tokens=19),
        dict(ids=ids[:4100], max_tokens=41, sampling=sample, early_mark=True),
        dict(ids=[*ids[:45], 801, *ids[46:500]], max_tokens=31, sampling=sample),
        dict(ids=ids[:4100], max_tokens=41, sampling=sample),
        dict(ids=ids[:4100], max_tokens=len(rare), sampling=sample, follow_ids=rare),
        dict(ids=ids[:4100], max_tokens=11, sampling=sample),
        dict(ids=ids[:4111], max_tokens=17),
        dict(ids=ids[:4159], max_tokens=2, sampling=sample),
        dict(ids=ids[:4160], max_tokens=1, sampling=sample),
        # Stopping early leaves the scores of a row inside a full-width block.
        *(dict(ids=ids[:n], max_tokens=40, stop_after=k)
          for n, k in ((500, 4), (900, 3), (1500, 6), (2041, 5), (3000, 4), (4100, 3))),
    ]
    turns[0]["reuse"] = False
    return turns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("assistant", type=Path)
    ap.add_argument("--build", type=Path, default=Path("build"))
    ap.add_argument("--reference", type=Path,
                    help="also compare against plain decoding with this build and its metallib")
    ap.add_argument("--text", type=Path, default=ROOT / "docs/archive/qwen4-history.md",
                    help="ordinary text of 4,160 IDs or more for wider blocks")
    ap.add_argument("--widths", type=int, nargs="+", choices=range(2, 17), default=[2, 4, 5, 6, 16])
    args = ap.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        ap.error("requires an exclusive GPU window")

    def prompt(content):
        chat = dict(messages=[dict(role="user", content=content)], reasoning_effort="xhigh")
        out = subprocess.check_output([args.build / "chat_cli", args.model],
                                      input=json.dumps(chat) + "\n", text=True)
        return requests(json.loads(out)["ids"])

    # Match prefill boundaries in both paths. Crossing 128, 192 and 2048
    # exercises partition count changes while the final turns fill capacity.
    narrow = [w for w in args.widths if w <= EXACT]
    wide = [w for w in args.widths if w > EXACT]
    runs = []
    if narrow or args.reference:
        turns = prompt("Explain this code.\n" + "int f(int x) { return x + 3; }\n" * 330)
        runs += [(args.reference, 0, turns)] if args.reference else []
        runs += [(args.build, w, turns) for w in (0, *narrow)]
    if wide:
        turns = prompt("Explain this file.\n" + args.text.read_text())
        runs += [(args.build, w, turns) for w in (0, *wide)]
    before = None
    for index, (build, width, turns) in enumerate(runs):
        # The first run on each text is the one the others are compared with.
        first, before = turns is not before, turns
        if first:
            reference = []
        options = dict(model=str(args.model), capacity=4160, chunk=256,
                       metallib=str(build / "stages.metallib"),
                       park=3, park_bytes=2**30)
        if width:
            options.update(dflash=str(args.assistant), dflash_max_rows=width)
        exact = width <= EXACT
        with subprocess.Popen([build / ("stream_cli" if exact else "stream_wide_cli")], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cli:
            def call(body):
                cli.stdin.write(json.dumps(body) + "\n")
                cli.stdin.flush()
                row = json.loads(cli.stdout.readline())
                assert "error" not in row, row.get("error")
                return row

            assert call({"open": options})["opened"]
            accepted = proposed = total = 0
            draws = differ = 0
            worst = 0., 0
            scored = 0
            decode = 0.
            start = time.monotonic()
            for i, turn in enumerate(turns):
                if not exact and "stop_after" not in turn and "follow_ids" not in turn:
                    turn = dict(turn, follow_ids=reference[i]["out"])
                data = call({"reuse": True, "logits": True, **turn})
                assert len(data["logits"]) == 202048 * 4
                assert data["generated"] == turn.get("stop_after", turn["max_tokens"])
                if "follow_ids" in turn:
                    assert data["out"] == turn["follow_ids"]
                    assert len(data["steps"]) == len(data["out"])
                if first:
                    reference.append(data)
                else:
                    ref = reference[i]
                    assert ref["reused"] == data["reused"], ("reused", i, width)
                    if exact:
                        assert ref["out"] == data["out"], (i, width, ref["out"], data["out"])
                        assert ref["logits"] == data["logits"], ("logits", i, width)
                    elif ref["out"] == data["out"]:
                        worst = max(worst, (divergence(ref["logits"], data["logits"]), i))
                        scored += "stop_after" in turn and ref["logits"] != data["logits"]
                    if "follow_ids" in turn:
                        # A plain run draws the IDs it emits unless it was fed others.
                        want = [s[0] for s in ref["steps"]] if "steps" in ref else ref["out"]
                        wrong = sum(s[0] != w for s, w in zip(data["steps"], want))
                        assert not exact or not wrong
                        draws += len(want)
                        differ += wrong
                    elif not exact:
                        # A reply that parts from the plain one has no scores to compare.
                        draws += len(ref["out"])
                        differ += ref["out"] != data["out"]
                    if i == 10:
                        assert data["source"] == 4 and data["reused"] == 4100
                accepted += data["accepted"]
                proposed += data["proposed"]
                total += data["generated"] - 1
                decode += data["decode_s"]
            assert (0 < accepted < proposed) if width else (accepted == proposed == 0)
            label = "reference" if args.reference and index == 0 else f"width {width}"
            if not exact:
                assert scored, ("no final scores came from a wide block", width)
                assert worst[0] < MAX_KL and differ <= MAX_DRAWS * draws, (width, worst, differ, draws)
                label += (f", {scored} wide rows, KL at most {worst[0]:.5f} (turn {worst[1]}), "
                          f"{differ}/{draws} draws differ")
            print(f"{label}, {total} verified transitions in {time.monotonic() - start:.2f}s, "
                  f"accepted {accepted}/{proposed}, decode {total/decode:.2f} tok/s", flush=True)
            cli.stdin.close()
            assert not cli.wait()
    print(f"IDs and final BF16 logits match up to {EXACT} rows, and wider blocks stay within limits")


if __name__ == "__main__":
    main()
