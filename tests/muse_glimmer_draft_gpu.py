"""Single-row vs DFlash-2 checks for a Glimmer 1.5 model (packed INT4 or MLX).

Blocks of up to EXACT rows must reproduce plain decoding bit for bit, on a
prompt that repeats one line, where the assistant fills its blocks. Wider blocks
use the matrix kernels, so they follow the plain run's IDs, and the scores
behind nearly every ID must stay close to plain decoding's. Rounding moves a few
sensitive positions far, in plain decoding as well. Draws that differ are
counted without a limit: near ties decide them, so their share depends on the
text. Wider blocks run on ordinary text: the repeated line is so sensitive to
rounding that plain decoding itself is up to 0.19 (KL) from FP32 there. The
scheduler rarely picks wide blocks on such text, so build/stream_wide_cli gives
every block its full width.
tests/muse_glimmer_oracle.py judges wide blocks against FP32.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXACT = 5  # widest block on the exact kernels (MGDF_TILE - 1)
# Limits on wide blocks, as KL from plain decoding at each position. The INT4 file
# has 3.1% of positions above FAR and a median of 0.0004 (docs/experiments.md).
FAR = 0.03
MAX_FAR = 0.05  # share of positions above FAR
MAX_MEDIAN = 0.001


def log_softmax(bf16):
    x = (bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    assert np.isfinite(x).all()
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def divergence(a, b):
    a, b = log_softmax(a), log_softmax(b)
    return (np.exp(a) * (a - b)).sum(-1)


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
        # Replies that stop inside a block.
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
    ap.add_argument("--rows", type=Path, help="save the scores of the ordinary text to this .npz")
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
    runs, ordinary = [], None
    if narrow or args.reference:
        turns = prompt("Explain this code.\n" + "int f(int x) { return x + 3; }\n" * 330)
        runs += [(args.reference, 0, turns)] if args.reference else []
        runs += [(args.build, w, turns) for w in (0, *narrow)]
    if wide:
        turns = ordinary = prompt("Explain this file.\n" + args.text.read_text())
        runs += [(args.build, w, turns) for w in (0, *wide)]
    before, saved, failed = None, {}, []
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
        with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
                [build / ("stream_cli" if exact else "stream_wide_cli")], text=True,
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
            changed, apart = 0, []
            worst = 0., 0, 0
            decode = 0.
            start = time.monotonic()
            for i, turn in enumerate(turns):
                if not exact and "stop_after" not in turn and "follow_ids" not in turn:
                    turn = dict(turn, follow_ids=reference[i]["out"])
                row_file = Path(tmp) / "rows"
                extra = {} if turns is not ordinary else {"row_file": str(row_file)}
                data = call({"reuse": True, "logits": True, **extra, **turn})
                assert len(data["logits"]) == 202048 * 4
                assert data["generated"] == turn.get("stop_after", turn["max_tokens"])
                if "follow_ids" in turn:
                    assert data["out"] == turn["follow_ids"]
                    assert len(data["steps"]) == len(data["out"])
                if extra:
                    data["rows"] = np.fromfile(row_file, np.uint16).reshape(data["generated"], -1)
                    if args.rows:
                        saved[f"{width or 1} rows, {i}"] = data["rows"]
                if first:
                    reference.append(data)
                else:
                    ref = reference[i]
                    assert ref["reused"] == data["reused"], ("reused", i, width)
                    if exact:
                        assert ref["out"] == data["out"], (i, width, ref["out"], data["out"])
                        assert ref["logits"] == data["logits"], ("logits", i, width)
                    # A plain run draws the IDs it emits unless it was fed others.
                    want, got = ([s[0] for s in r["steps"]] if "steps" in r else r["out"]
                                 for r in (ref, data))
                    parts = [j for j, (a, b) in enumerate(zip(want, got, strict=True)) if a != b]
                    assert not exact or not parts, (i, width, want, got)
                    draws += len(want)
                    differ += len(parts)
                    if not exact:
                        # Without follow_ids a reply shares its context with the plain one
                        # up to the first ID that differs.
                        same = len(want) if "follow_ids" in turn or not parts else parts[0] + 1
                        a, b = ref["rows"][:same], data["rows"][:same]
                        kl = divergence(a, b)
                        if "sampling" not in turn:
                            # The greedy draw shows that a row belongs to its position.
                            top = log_softmax(b)
                            assert (top[range(same), got[:same]] == top.max(-1)).all(), (i, width)
                        worst = max(worst, (float(kl.max()), i, int(kl.argmax())))
                        changed += int((a != b).any(-1).sum())
                        apart += kl.tolist()
                    if i == 10:
                        assert data["source"] == 4 and data["reused"] == 4100
                accepted += data["accepted"]
                proposed += data["proposed"]
                total += data["generated"] - 1
                decode += data["decode_s"]
            assert (0 < accepted < proposed) if width else (accepted == proposed == 0)
            label = "reference" if args.reference and index == 0 else f"width {width}"
            if not exact:
                assert changed, ("no scores came from a wide block", width)
                far, median = sum(kl > FAR for kl in apart), float(np.median(apart))
                label += (f", {changed} of {len(apart)} rows differ, KL median {median:.5f}, {far} above "
                          f"{FAR}, at most {worst[0]:.5f} (turn {worst[1]}, ID {worst[2]}), "
                          f"{differ}/{draws} draws differ")
                if far > MAX_FAR * len(apart) or median >= MAX_MEDIAN:
                    failed.append(width)
                    label = "FAILED: " + label
            print(f"{label}, {total} verified transitions in {time.monotonic() - start:.2f}s, "
                  f"accepted {accepted}/{proposed}, decode {total/decode:.2f} tok/s", flush=True)
            cli.stdin.close()
            assert not cli.wait()
    if args.rows:
        np.savez(args.rows, **saved)
    assert not failed, f"scores too far from plain decoding at {failed} rows"
    print(f"IDs and final BF16 logits match up to {EXACT} rows, and wider blocks stay within limits")


if __name__ == "__main__":
    main()
