"""Bit-exact single-row vs DFlash-2 checks for the released INT4 Glimmer model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("assistant", type=Path)
    ap.add_argument("--build", type=Path, default=Path("build"))
    ap.add_argument("--reference", type=Path,
                    help="also compare against plain decoding with this build and its metallib")
    ap.add_argument("--widths", type=int, nargs="+", choices=range(2, 9), default=[2, 4, 8])
    args = ap.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        ap.error("requires an exclusive GPU window")
    chat = dict(messages=[dict(role="user", content="Explain this code.\n" +
                               "int f(int x) { return x + 3; }\n" * 330)],
                reasoning_effort="xhigh")
    ids = json.loads(subprocess.check_output(
        [args.build / "chat_cli", args.model], input=json.dumps(chat) + "\n",
        text=True))["ids"]
    assert len(ids) > 4100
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
    ]
    turns[0]["reuse"] = False
    # Match prefill boundaries in both paths. Crossing 128, 192 and 2048
    # exercises partition count changes while the final turns fill capacity.
    reference = []
    runs = [(args.build, w) for w in [0, *args.widths]]
    if args.reference:
        runs.insert(0, (args.reference, 0))
    for index, (build, width) in enumerate(runs):
        options = dict(model=str(args.model), capacity=4160, chunk=256,
                       metallib=str(build / "stages.metallib"),
                       park=3, park_bytes=2**30)
        if width:
            options.update(dflash=str(args.assistant), dflash_max_rows=width)
        with subprocess.Popen([build / "stream_cli"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cli:
            def call(body):
                cli.stdin.write(json.dumps(body) + "\n")
                cli.stdin.flush()
                row = json.loads(cli.stdout.readline())
                assert "error" not in row, row.get("error")
                return row

            assert call({"open": options})["opened"]
            accepted = proposed = total = 0
            decode = 0.
            start = time.monotonic()
            for i, turn in enumerate(turns):
                data = call({"reuse": True, "logits": True, **turn})
                assert len(data["logits"]) == 202048 * 4
                assert data["generated"] == turn.get("stop_after", turn["max_tokens"])
                if "follow_ids" in turn:
                    assert data["out"] == rare and len(data["steps"]) == len(rare)
                if index == 0:
                    reference.append(data)
                else:
                    ref = reference[i]
                    assert ref["out"] == data["out"], (i, width, ref["out"], data["out"])
                    assert ref["logits"] == data["logits"], ("logits", i, width)
                    assert ref["reused"] == data["reused"], ("reused", i, width)
                    if "follow_ids" in turn:
                        assert [s[0] for s in data["steps"]] == [s[0] for s in ref["steps"]]
                    if i == 10:
                        assert data["source"] == 4 and data["reused"] == 4100
                accepted += data["accepted"]
                proposed += data["proposed"]
                total += data["generated"] - 1
                decode += data["decode_s"]
            assert (0 < accepted < proposed) if width else (accepted == proposed == 0)
            label = "reference" if args.reference and index == 0 else f"width {width}"
            print(f"{label}, {total} verified transitions in {time.monotonic() - start:.2f}s, "
                  f"accepted {accepted}/{proposed}, decode {total/decode:.2f} tok/s", flush=True)
            cli.stdin.close()
            assert not cli.wait()
    print("IDs and all final BF16 logits match at each width")


if __name__ == "__main__":
    main()
