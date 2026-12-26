"""Time Quench on EXL3 and compare complete logits with ExLlamaV3.

  python tests/exl3_compare.py measure OUT [MODEL ...] [--short] [--dry-run]
  python tests/exl3_reference.py MODEL OUT/NAME/request.json REF
  python tests/exl3_compare.py compare OUT/NAME REF [--conditional-only] [--exact]

Use a new OUT inside an exclusive benchmark window. The dry run reads inputs
without starting Metal. Each model gets a separate untimed cold capture, then
fresh processes in alternating order without disk writes during generation.
Prefill measures through the first greedy ID. Decode counts subsequent IDs.
--short uses 544 input IDs, 16 outputs and two timed runs instead of 1024, 64
and three. --rounds 0 captures logits only. --exact additionally requires every
logit to equal the upstream value. Normal comparison requires the same greedy
IDs both independently and on matched histories. --conditional-only requires a
streamed reference and checks each ID on the matched history only.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

from exl3_reference import VERSION, checkpoint, digest
from lfm3_oracle import distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from adapter_bench import host

# turboderp/Qwen3-0.6B-exl3 c24eb896c739f9dea5801dea865866d940d139e6
# turboderp/Llama-3.2-1B-Instruct-exl3 0d6cbb561e8a7b4786eeb56cd51a530389d77678
PINNED = {
    "Qwen3-0.6B-exl3-4.0bpw": "fa99060c619159b504655a967c547334cc72447184649b04bdfbbf8d92300e8a",
    "Llama-3.2-1B-Instruct-exl3-4.0bpw": "7072b6a278ffddae95b669691f1dc3cabc4ce596c46df0701d09388d9e4dd71e",
}
CLI = ROOT / "build/stream_cli"
LIB = ROOT / "build/stages.metallib"


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare(model, length):
    from tokenizers import Tokenizer
    vocab, files = checkpoint(model)
    if model.name in PINNED and files.get("model.safetensors") != PINNED[model.name]:
        raise ValueError(f"{model} differs from its pinned EXL3 weights")
    # Raw code completion. Save every ID so the oracle needs no tokenizer.
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    text = "\n".join((ROOT / "src" / name).read_text() for name in ("scratch_pool.c", "row_engine.c"))
    prompt = tokenizer.encode(text, add_special_tokens=False).ids[:length]
    if len(prompt) != length or not all(0 <= i < vocab for i in prompt):
        raise ValueError(f"bad input for {model}")
    return dict(model=model.name, files=files, vocab=vocab, prompt=prompt, capacity=2048)


def run(model, request, tokens, dump=None):
    options = dict(model=str(model), metallib=str(LIB), capacity=request["capacity"],
                   chunk=1024, kv_cache="bf16", prefill="bf16", plain=True)
    command = dict(ids=request["prompt"], max_tokens=tokens, measure=True)
    if dump:
        command["dump"] = str(dump)
    lines = "".join(json.dumps(c) + "\n" for c in ({"open": options}, command, {"close": True}))
    before = host()
    start = time.monotonic()
    raw = subprocess.check_output([CLI], text=True, input=lines)
    elapsed = time.monotonic() - start
    after = host()
    opened, result, closed = map(json.loads, raw.splitlines())
    if not opened["opened"] or not closed["closed"] or "error" in result:
        raise RuntimeError(raw)
    if (result["reused"] or result["proposed"] or result["generated"] != tokens or
            len(result["out"]) != tokens or result["chunks"] != 1):
        raise RuntimeError(f"expected plain, cold, single-chunk generation: {result}")

    def swaps(snapshot):
        return int(next(row.split()[1].rstrip(".") for row in snapshot["vm_stat"].splitlines()
                        if row.startswith("Swapouts:")))

    delta = swaps(after) - swaps(before)
    result.update(prefill=opened["prefill"], process_s=elapsed, before=before, after=after,
                  swapouts=delta, eligible=not delta and result["thermal"] == [0, 0])
    if not dump:
        result.update(prefill_ids_s=len(request["prompt"]) / result["first_id_s"],
                      decode_ids_s=(tokens - 1) / result["decode_s"])
    return result


def vectors(path, request, dtype):
    shape = len(request["out"]), request["vocab"]
    data = np.fromfile(path, dtype=dtype).reshape(shape)
    if dtype == "<u2":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinite logits in {path}")
    return data


def check_choices(scores, choices):
    if (not isinstance(choices, list) or len(choices) != len(scores) or
            any(type(i) is not int or not 0 <= i < scores.shape[1] for i in choices)):
        raise ValueError("expected one in-vocabulary token ID per row")
    if not np.array_equal(scores[np.arange(len(scores)), choices], scores.max(axis=1)):
        raise ValueError("generated IDs disagree with saved logits")


def measure(args):
    rounds = args.rounds if args.rounds is not None else (2 if args.short else 3)
    length, tokens = (544, 16) if args.short else (1024, 64)
    models = args.models or [Path.home() / "models" / name for name in PINNED]
    if rounds < 0 or len({p.name for p in models}) != len(models) or args.output.exists():
        raise ValueError("use distinct model names, a new output folder and nonnegative rounds")
    if not os.access(CLI, os.X_OK) or not LIB.is_file():
        raise ValueError("build build/stream_cli and build/stages.metallib first")
    build = dict(cli=digest(CLI), metallib=digest(LIB), host=platform.platform(),
                 revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                  text=True).strip())
    requests = {model: prepare(model, length) for model in models}
    if args.dry_run:
        print(f"Verified {list(p.name for p in models)}, {length} + {tokens} IDs, {rounds} rounds")
        return
    logs = {}
    for model, request in requests.items():
        folder = args.output / model.name
        folder.mkdir(parents=True)
        path = folder / "quench.bf16"
        capture = run(model, request, tokens, path)
        request.update(out=capture["out"], logits_sha256=digest(path))
        check_choices(vectors(path, request, "<u2"), request["out"])
        write(folder / "request.json", request)
        logs[model] = dict(build=build, chunk=1024, kv_cache="bf16", capture=capture, trials=[])
        write(folder / "measurements.json", logs[model])
        print(model.name, "captured", request["out"], flush=True)
    ok = True
    for i in range(rounds):
        for model in (reversed(models) if i % 2 else models):
            result = run(model, requests[model], tokens)
            result["same_ids"] = result["out"] == requests[model]["out"]
            ok &= result["same_ids"]
            logs[model]["trials"].append(result)
            write(args.output / model.name / "measurements.json", logs[model])
            print(model.name, i + 1, "prefill", result["prefill_ids_s"], "decode",
                  result["decode_ids_s"], "eligible", result["eligible"], "same IDs",
                  result["same_ids"], flush=True)
    for model, log in logs.items():
        usable = [r for r in log["trials"] if r["eligible"] and r["same_ids"]]
        if usable:
            print(model.name, len(usable), "eligible, median prefill/decode IDs/s",
                  *(statistics.median(r[key] for r in usable)
                    for key in ("prefill_ids_s", "decode_ids_s")))
    if not ok:
        raise SystemExit("timed generation diverged from the saved trace")


def compare(args):
    path = args.run / "request.json"
    request = json.loads(path.read_text())
    ref = json.loads((args.reference / "reference.json").read_text())
    ours, theirs = args.run / "quench.bf16", args.reference / "reference.f32"
    if (ref["exllamav3"] != VERSION or ref["request_sha256"] != digest(path) or
            digest(ours) != request["logits_sha256"] or digest(theirs) != ref["logits_sha256"]):
        raise ValueError("mismatched reference version, request or logits")
    streamed = ref.get("streamed", False)
    if streamed is not args.conditional_only or streamed != (ref["greedy"] is None):
        raise ValueError("use --conditional-only for a streamed reference only")
    x, y = vectors(ours, request, "<u2"), vectors(theirs, request, "<f4")
    out = request["out"]
    check_choices(x, out)
    check_choices(y, ref["conditional"])
    kl, worst = distance(y, x)
    gap = y.max(axis=1) - np.partition(y, -2, axis=1)[:, -2]
    misses = np.flatnonzero(np.asarray(out) != ref["conditional"])
    diff = x.astype(np.float64) - y
    report = dict(model=request["model"], exllamav3=VERSION, values=x.size,
                  equal=int(np.count_nonzero(x == y)), mean_abs=float(np.abs(diff).mean()),
                  max_abs=float(worst.max()), rms=float(np.sqrt((diff * diff).mean())),
                  mean_kl=float(kl.mean()), kl=kl.tolist(), max_abs_by_row=worst.tolist(),
                  streamed=streamed, quench=out, greedy=ref["greedy"], conditional=ref["conditional"],
                  mismatches=misses.tolist(), clear_mismatches=misses[gap[misses] > .5].tolist())
    print(json.dumps(report, allow_nan=False))
    if (len(misses) or (not streamed and out != ref["greedy"]) or
            (args.exact and report["equal"] != x.size)):
        raise SystemExit("EXL3 parity check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    timing = modes.add_parser("measure")
    timing.add_argument("output", type=Path)
    timing.add_argument("models", nargs="*", type=Path)
    timing.add_argument("--short", action="store_true")
    timing.add_argument("--rounds", type=int)
    timing.add_argument("--dry-run", action="store_true")
    timing.set_defaults(action=measure)
    check = modes.add_parser("compare")
    check.add_argument("run", type=Path)
    check.add_argument("reference", type=Path)
    check.add_argument("--conditional-only", action="store_true")
    check.add_argument("--exact", action="store_true")
    check.set_defaults(action=compare)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
