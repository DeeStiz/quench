"""Compare Qwen4 DFlash2 checkpoints on the same eight greedy prompts."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from adapter_bench import digest
from block_oracle import STOCK
from competitive_bench import isolated
from router_bench import CASES, TOKENS, generate, launch, prepare


def inputs(model, drafts):
    # Use the existing router trial's prompt renderer and checkpoint checks.
    info = None
    pins = {}
    for name, path in drafts.items():
        args = argparse.Namespace(model=model, draft=path, cases=list(CASES), policy="drafts")
        current = prepare(args, router=STOCK)
        pins[name] = current.pop("draft")
        if info is not None and current != info:
            raise ValueError("inputs changed between drafts")
        info = current
    info["files"][Path(__file__).name] = digest(Path(__file__))
    return dict(**info, drafts=pins, reference=next(iter(drafts)))


def plain(model, prompt, deadline):
    cmd = [STOCK, model, "--ids-stdin", "--tokens", str(TOKENS),
           "--no-autotune", "--chunk", "2048", "--kv-cache", "bf16", "--mtp", "0"]
    record, _ = launch("plain", cmd, prompt, deadline, {})
    data = record["result"]
    if (data["mtp"] is not None or data["mtp_depth"] or data["prompt_ids"] != len(prompt)
            or data["chunk"] != min(2048, len(prompt)) or data["prefill"] != "bf16"
            or data["kv_cache"] != "bf16" or len(data["generated_ids"]) != TOKENS
            or not all(type(i) is int and 0 <= i < 248320 for i in data["generated_ids"])):
        raise ValueError("unexpected plain generation")
    return record


def first_difference(ids, other):
    return next((i for i, (a, b) in enumerate(zip(ids, other, strict=True)) if a != b), None)


def compare(model, drafts, prompts, deadline, save, *, compare_verifiers=False):
    if compare_verifiers:
        drafts = {**drafts, "matrix": drafts[next(iter(drafts))]}
    names = list(drafts)
    for index, (case, prompt) in enumerate(prompts.items()):
        # Plain is a numerical control. Speed pairs compare to the first draft.
        control = plain(model, prompt, deadline)
        plain_ids = control["result"]["generated_ids"]
        save(case=case, pair=0, **control)
        offset = index % len(names)
        order = names[offset:] + names[:offset]
        previous = {}
        for pair in (1, 2):
            records = {}
            for name in order:
                args = argparse.Namespace(model=model, draft=drafts[name])
                route = None
                if compare_verifiers:
                    route = "matrix" if name == "matrix" else "rows"
                record, _ = generate(args, name, prompt, deadline, STOCK, {}, verifier=route)
                ids = record["result"]["generated_ids"]
                if previous.setdefault(name, ids) != ids:
                    raise ValueError(f"unstable output for {case} with {name}")
                records[name] = record
            ref = records[names[0]]
            for name, record in records.items():
                ids = record["result"]["generated_ids"]
                diff = first_difference(ref["result"]["generated_ids"], ids)
                eligible = ref["clean"] and record["clean"] and diff is None
                save(case=case, pair=pair, first_diff=diff,
                     plain_diff=first_difference(plain_ids, ids), eligible=eligible, **record)
                print(case, pair, name, round(record["result"]["decode_tokens_s"], 1),
                      "diff", diff, "eligible", eligible, flush=True)
            order.reverse()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("drafts", nargs="+", metavar="NAME=DIR", help="reference first")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--compare-verifiers", action="store_true",
                        help="verify each draft with rows and the first also with matrix, without bulk copies")
    args = parser.parse_args()
    drafts = {}
    for spec in args.drafts:
        name, _, path = spec.partition("=")
        if not name or not path or name == "plain" or name in drafts or Path(path).resolve() in drafts.values():
            parser.error("give each draft a different name and directory, reserving plain")
        if args.compare_verifiers and name == "matrix":
            parser.error("matrix is reserved for the arithmetic control")
        drafts[name] = Path(path).resolve()
    if len(drafts) < 2:
        parser.error("give at least two draft models")
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()
    info = inputs(args.model, drafts)
    if args.dry_run:
        help_text = subprocess.check_output([STOCK, "--help"], text=True)
        if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--ids-stdin", "--mtp", "--explain")):
            parser.error("incompatible generator")
        print(list(drafts), {k: len(v) for k, v in info["prompts"].items()})
        return
    with args.output.open("x") as out:
        def save(**record):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)

        if args.compare_verifiers:
            save(**info, bulk_copy=False, matrix_draft=info["reference"])
        else:
            save(**info)
        compare(args.model, drafts, info["prompts"], deadline, save,
                compare_verifiers=args.compare_verifiers)
        if info != inputs(args.model, drafts):
            raise RuntimeError("inputs changed during the comparison")
        save(complete=True)


if __name__ == "__main__":
    main()
