"""Compare two Quench builds on matched Qwen4 prefill. Use an exclusive benchmark window."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess as sp
import time

from adapter_bench import digest as file_hash
from memory_probe import footprint_ok
from trellis_bench import COMMON, DF, digest, host, lookup_prompt, model


def lookup(path):
    body = dict(messages=[dict(role="user", content=lookup_prompt())], enable_thinking=False)
    ids = json.loads(sp.check_output(["build/chat_cli", path], text=True,
                                     input=json.dumps(body) + "\n"))["ids"]
    assert len(ids) == 6184
    return ids


def run(folder, path, ids, tokens, mtp):
    opts = (["--mtp", "2", "--experimental-batch-verify", "--experimental-draft-vocab", "32768"]
            if mtp else DF)
    cmd = [folder / "quench-generate", path, "--metallib", folder / "stages.metallib",
           *COMMON, *opts, "--copy-drafts", "8", "--ids-stdin", "--tokens", str(tokens)]
    before = host()
    result = json.loads(sp.check_output(cmd, text=True, input=json.dumps(ids), timeout=240))
    after = host()
    ok = (not any(result["thermal"]) and before["pressure"] == after["pressure"] == 1
          and before["swapouts"] == after["swapouts"]
          and footprint_ok(result["peak_process_bytes"], before["footprint_limit_bytes"]))
    assert result["prompt_ids"] == len(ids) and len(result["generated_ids"]) == tokens
    return dict(before=before, after=after, result=result, ok=ok,
                output_hash=digest(result["generated_ids"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("build/baseline"))
    parser.add_argument("--candidate", type=Path, default=Path("build"))
    parser.add_argument("--models", nargs="+", default=["oQ3h", "oQ4h"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[6184])
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--cooldown", type=float, default=8)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--after-first", action="store_true",
                        help="start with the candidate when repeating a reverse-order pair")
    args = parser.parse_args()
    if (not __debug__ or args.cooldown < 0 or min(args.pairs, args.tokens, *args.lengths) < 1
            or max(args.lengths) > 6184):
        parser.error("use assertions, positive counts and prompt lengths up to 6184")
    builds = {"before": args.baseline, "after": args.candidate}
    hashes = {k: [file_hash(v / f) for f in ("quench-generate", "stages.metallib")]
              for k, v in builds.items()}
    thermal = ct.CDLL("build/stage_device.dylib").stage_thermal
    ids = lookup(model(args.models[0]))
    with args.output.open("x") as out:
        print(json.dumps(dict(hashes=hashes, prompt=ids, mtp=args.mtp,
                              power=sp.check_output(["pmset", "-g", "batt"], text=True))), file=out)
        for name in args.models:
            path = model(name)
            assert lookup(path) == ids
            for length in args.lengths:
                ref = None
                for pair in range(args.pairs):
                    order = list(builds)
                    if (pair % 2 == 1) != args.after_first:
                        order.reverse()
                    eligible = True
                    for label in order:
                        time.sleep(args.cooldown)
                        deadline = time.monotonic() + 120
                        while thermal():
                            if time.monotonic() > deadline:
                                raise SystemExit("thermal state did not return to nominal")
                            time.sleep(2)
                        row = run(builds[label], path, ids[:length], args.tokens, args.mtp)
                        r = row["result"]
                        if ref is None:
                            ref = r["generated_ids"]
                        match = ref == r["generated_ids"]
                        eligible &= row["ok"] and match
                        row.update(model=name, pair=pair+1, build=label,
                                   prompt_hash=digest(ids[:length]), match=match)
                        print(json.dumps(row), file=out, flush=True)
                        print(name, length, pair+1, label, r["first_id_s"], r["decode_tokens_s"],
                              r["thermal"], row["ok"], match, row["output_hash"][:10], flush=True)
                        if not match:
                            raise SystemExit("output ID mismatch, inspect JSONL")
                    if not eligible:
                        print("Exclude this whole pair from timing", name, length, pair+1, flush=True)


if __name__ == "__main__":
    main()
