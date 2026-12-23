"""Alternate fresh native generators against a plain greedy reference.

Run inside an exclusive benchmark window. Inputs are either a JSON object
mapping workload names to ID arrays, or the built-in chat cases. Preserve
the JSONL file even on mismatch. The exit status reports complete ID parity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

CASES = {
    "code": "Implement stable merge sort in C with one scratch allocation. Return only code.",
    "reason": "Find the smallest positive integer divisible by every number from 1 to 12. Explain.",
    "copy": "Repeat this block exactly twice, starting with the first character:\n"
            + "".join(f"record {n:04d} value {n * 7:05d}\n" for n in range(256)),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    return {f.name: digest(f) for f in sorted(path.iterdir()) if f.is_file()
            and (f.suffix == ".safetensors" or f.name in ("config.json", "model.safetensors.index.json"))}


def prompts(model):
    payload = "".join(json.dumps(dict(messages=[dict(role="user", content=text)],
                                      enable_thinking=False)) + "\n" for text in CASES.values())
    lines = subprocess.check_output(["build/chat_cli", model], text=True, input=payload).splitlines()
    return {case: json.loads(line)["ids"] for case, line in zip(CASES, lines, strict=True)}


def host():
    return {cmd[0]: subprocess.check_output(cmd, text=True).strip()
            for cmd in (["vm_stat"], ["sysctl", "vm.swapusage"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ids", type=Path)
    p.add_argument("--compare", choices=["inkling", "qwen4"])
    p.add_argument("--dflash", type=Path)
    p.add_argument("--dflash-max-rows", type=int, choices=range(3, 9))
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
    a = p.parse_args()
    if a.tokens < 2 or a.rounds < 1 or not 1 <= a.chunk <= 2048:
        p.error("need >=2 tokens, >=1 round, chunk in [1, 2048]")
    if a.dflash_max_rows and not a.dflash:
        p.error("--dflash-max-rows requires --dflash")
    if a.dflash and a.compare != "qwen4":
        p.error("--dflash requires --compare qwen4")
    modes = {"plain": ["--mtp", "0"]}
    if a.compare == "inkling":
        modes["copy"] = ["--copy-drafts", "8", "--no-dspark"]
        modes["auto"] = ["--copy-drafts", "8"]
        modes["dspark"] = ["--mtp", "7"]
        modes["dspark+copy"] = ["--mtp", "7", "--copy-drafts", "8"]
    elif a.compare == "qwen4":
        modes["mtp"] = ["--mtp", "2", "--experimental-batch-verify",
                        "--experimental-draft-vocab", "32768", "--copy-drafts", "8"]
        if a.dflash:
            modes["dflash2"] = ["--dflash", str(a.dflash), "--copy-drafts", "8"]
            if a.dflash_max_rows:
                modes["dflash2"] += ["--dflash-max-rows", str(a.dflash_max_rows)]
    cases = json.loads(a.ids.read_text()) if a.ids else prompts(a.model)
    if not isinstance(cases, dict) or not cases or not all(isinstance(v, list) and v for v in cases.values()):
        p.error("expected named, nonempty ID arrays")
    exe = Path("build/quench-generate")
    env = os.environ.copy()
    for key in ("QUENCH_KV_CACHE", "QUENCH_PROFILE_DRAFT", "QUENCH_PICKED_PARTS", "QUENCH_LOOP_DEPTH",
                "QUENCH_QWEN4_VERIFY"):
        env.pop(key, None)
    base = [str(exe), str(a.model), "--ids-stdin", "--tokens", str(a.tokens),
            "--chunk", str(a.chunk), "--kv-cache", a.kv_cache]
    ok = True
    with a.output.open("x") as f:
        def record(**values):
            print(json.dumps(values), file=f, flush=True)

        record(command=base, modes=modes, model=identity(a.model), cases=cases,
               dflash=identity(a.dflash) if a.dflash else None, binary=digest(exe),
               metallib=digest(Path("build/stages.metallib")), rounds=a.rounds)
        for name, ids in cases.items():
            times = {m: [] for m in modes}
            expected = None
            for i in range(a.rounds):
                for mode in (reversed(modes) if i % 2 else modes):
                    before = host()
                    start = time.monotonic()
                    out = subprocess.check_output(base + modes[mode], input=json.dumps(ids),
                                                  text=True, env=env)
                    elapsed = time.monotonic() - start
                    r = json.loads(out)
                    got = r["generated_ids"]
                    if expected is None:
                        expected = got
                    diff = next((j for j in range(a.tokens)
                                 if j >= min(len(got), len(expected)) or got[j] != expected[j]), None)
                    match = diff is None and len(got) == a.tokens and r["prompt_ids"] == len(ids)
                    ok &= match
                    record(case=name, round=i, mode=mode, match=match, first_difference=diff,
                           process_s=elapsed, before=before, after=host(), result=r)
                    if a.compare == "inkling" and (r["mtp"] or {}).get("verifier", "plain") != mode:
                        raise SystemExit(f"wrong verifier for {mode}")
                    times[mode].append(r["decode_tokens_s"])
                    print(name, i, mode, len(ids), r["decode_tokens_s"], "match" if match
                          else f"mismatch at {diff}", flush=True)
            print(name, "median decode IDs/s", {k: statistics.median(v) for k, v in times.items()})
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
