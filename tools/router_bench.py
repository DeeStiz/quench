"""Compare the Qwen4 greedy DFlash2 policy with its online MTP router."""
import argparse
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path

from adapter_bench import digest
from block_oracle import LIB, PROMPTS, STOCK
from competitive_bench import isolated, thermal, weights
from memory_probe import footprint_ok, host_state, limit_bytes

TOKENS = 257
ROUTER = Path("build/quench-router")
ROW_ROUTER = Path("build/quench-row-router")
CASES = {
    **PROMPTS,
    "intervals": "Implement a Python function that merges overlapping intervals. Accept unsorted "
                 "inputs and negative endpoints. Include type annotations and eight unit tests.",
    "letter": "Write a 500-word letter to a school garden club. Explain how to make compost, "
              "how to spot common mistakes and when it is ready for planting.",
    "proof": "Prove that the sum of the first n positive cubes equals the square of the sum of "
             "the first n positive integers. Give two different proofs and a worked example.",
}


def prepare(args, cases=CASES, *, router=ROUTER):
    def pin(folder):
        return dict(weights=weights(folder, "mlx"), config=digest(folder / "config.json"))

    target = json.loads((args.model / "config.json").read_text())
    draft = json.loads((args.draft / "config.json").read_text())
    if (target.get("model_type") != "qwen4_moe" or not target["text_config"].get("mtp_num_hidden_layers")
            or "DFlash2DraftModel" not in draft.get("architectures", [])):
        raise ValueError("expected Qwen4 with an MTP head and a DFlash2 draft")
    payload = "".join(json.dumps(dict(messages=[dict(role="user", content=cases[name])],
                                      enable_thinking=False)) + "\n" for name in args.cases)
    lines = subprocess.check_output(["build/chat_cli", args.model], text=True, input=payload).splitlines()
    prompts = {k: json.loads(line)["ids"] for k, line in zip(args.cases, lines, strict=True)}
    if not all(prompts.values()):
        raise ValueError("empty prompt")
    files = (STOCK, router, LIB, Path("build/chat_cli"), Path(__file__))
    return dict(tokens=TOKENS, policy=args.policy, model=pin(args.model), draft=pin(args.draft),
                prompts=prompts, files={p.name: digest(p) for p in files})


def counters(stderr):
    lines = [line for line in stderr.splitlines() if line.startswith("router ")]
    if len(lines) != 1:
        raise ValueError("expected one router summary")
    counts = {}
    for item in lines[0].split()[1:]:
        key, _, value = item.partition("=")
        if not key or key in counts or not value.isdecimal():
            raise ValueError("invalid router summary")
        counts[key] = int(value)
    if not {"d", "m", "c", "switches", "accepted", "proposed"} <= counts.keys():
        raise ValueError("missing router counters")
    return counts


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def launch(arm, cmd, prompt, deadline, extra_env):
    env = {k: v for k, v in os.environ.items() if not k.startswith("QUENCH_") or k == "QUENCH_SLOT"}
    env.update(extra_env)
    time.sleep(2)
    while thermal() and deadline - time.monotonic() > 35:
        time.sleep(2)
    isolated()
    limit = limit_bytes()
    pressure, swaps = host_state()
    cpu = child_cpu()
    start = time.monotonic()
    if deadline - start < 30:
        raise TimeoutError("exclusive window limit")
    proc = subprocess.run(cmd, env=env, input=json.dumps(prompt), text=True, capture_output=True,
                          timeout=min(60, deadline - start))
    wall = time.monotonic() - start
    cpu = child_cpu() - cpu
    level, after = host_state()
    if proc.returncode:
        raise RuntimeError(f"{arm} failed: {proc.stderr[-1000:]}")
    data = json.loads(proc.stdout)
    if Path(data["shader_library"]).resolve() != LIB.resolve():
        raise ValueError("unexpected shader library")
    data["shader_library"] = str(LIB)
    clean = (pressure == level == 1 and swaps == after and data["thermal"] == [0, 0]
             and footprint_ok(data["peak_process_bytes"], limit))
    return dict(arm=arm, result=data, process_s=wall, cpu_s=cpu,
                footprint_limit_bytes=limit, pressure=[pressure, level], swapouts=after - swaps, clean=clean), proc.stderr


def generate(args, arm, prompt, deadline, exe, env, *, verifier=None):
    cmd = [exe, args.model, "--ids-stdin", "--tokens", str(TOKENS),
           "--no-autotune", "--chunk", "2048", "--kv-cache", "bf16", "--dflash", args.draft,
           "--copy-drafts", "8", "--copy-limit", "7"]
    if verifier is None:
        cmd.append("--bulk-copy")
    else:
        # A bulk copy uses prefill kernels instead of the selected verifier.
        env = {**env, "QUENCH_QWEN4_VERIFY": verifier}
        cmd.append("--explain")
    record, stderr = launch(arm, cmd, prompt, deadline, env)
    if verifier is not None:
        if f"Qwen4, verifier {verifier} (explicit override)" not in stderr:
            raise ValueError(f"generator did not confirm {verifier} verification")
        record["verifier"] = verifier
    data, wall = record["result"], record["process_s"]
    ids, mtp = data["generated_ids"], data["mtp"]
    if (len(ids) != TOKENS or not all(type(i) is int and 0 <= i < 248320 for i in ids)
            or data["prompt_ids"] != len(prompt) or data["chunk"] != min(len(prompt), 2048)
            or data["prefill_chunks"] != len(data["prefill_chunk_s"]) or not data["prefill_chunk_s"]
            or data["kv_cache"] != "bf16" or data["prefill"] != "bf16" or data["mtp_depth"] != 7
            or mtp["verifier"] != "dflash2" or mtp["copy_gram"] != 8
            or mtp["verification_blocks"] + mtp["accepted"] != TOKENS - 1
            or not 0 < data["decode_wall_s"] < wall
            or not math.isclose((TOKENS - 1) / data["decode_wall_s"], data["decode_tokens_s"],
                                rel_tol=2e-5)):
        raise ValueError(f"{arm} returned unexpected configuration, IDs or timing")
    return record, stderr


def run(args, arm, prompt, deadline, *, policy=None, weights_path=None, single=False):
    exe = STOCK if arm == "stock" else ROW_ROUTER if single else ROUTER
    policy = policy or args.policy
    env = {}
    if arm == "router":
        env["QUENCH_ROUTER_POLICY"] = policy
        if weights_path:
            env["QUENCH_ROW_WEIGHTS" if single else "QUENCH_ROUTER_WEIGHTS"] = str(weights_path)
    record, stderr = generate(args, arm, prompt, deadline, exe, env)
    mtp = record["result"]["mtp"]
    counts = counters(stderr) if arm == "router" else {}
    if counts and (sum(counts[k] for k in "dmc") + counts.get("s", 0) != mtp["verification_blocks"]
                   or (single and ("s" not in counts or counts["m"]))
                   or (not single and counts.get("s", 0))
                   or (policy == "collect" and (counts["m"] or counts.get("s", 0)))
                   or counts["c"] != mtp["copy_blocks"]
                   or counts["proposed"] != 2 * counts["m"]
                   or counts["accepted"] > counts["proposed"]
                   or (policy == "stress" and not counts["m"] and not counts["c"])):
        raise ValueError("inconsistent routing decisions")
    record["counters"] = counts
    if policy == "collect":
        record["examples"] = [line for line in stderr.splitlines() if line.startswith("example ")]
    return record


def capture(args, prompts, log, deadline):
    for index, (name, prompt) in enumerate(prompts.items()):
        reference = None
        for pair in (1, 2):
            order = ("stock", "router") if (index + pair) % 2 else ("router", "stock")
            # Neither process receives the other one's continuation.
            runs = {arm: run(args, arm, prompt, deadline) for arm in order}
            stock = runs["stock"]["result"]["generated_ids"]
            routed = runs["router"]["result"]["generated_ids"]
            diff = next((i for i, (a, b) in enumerate(zip(stock, routed)) if a != b), None)
            stable = reference is None or stock == reference
            eligible = stable and diff is None and all(r["clean"] for r in runs.values())
            for arm, record in runs.items():
                record.update(case=name, pair=pair, eligible=eligible,
                              first_difference=diff if arm == "router" else None)
                print(json.dumps(record), file=log, flush=True)
                print(name, pair, arm, f"{record['result']['decode_tokens_s']:.1f} tok/s",
                      f"clean={record['clean']} diff={diff} eligible={eligible}", flush=True)
            if not stable:
                raise ValueError(f"{name} stock output changed between pairs")
            reference = stock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=("adaptive", "conservative", "stress"), default="adaptive")
    parser.add_argument("--cases", default=",".join(CASES), help="comma-separated case names")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.cases = args.cases.split(",")
    if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= CASES.keys():
        parser.error(f"choose distinct cases from {', '.join(CASES)}")
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()
    prepared = prepare(args)
    if args.dry_run:
        for exe in (STOCK, ROUTER):
            help_text = subprocess.check_output([exe, "--help"], text=True)
            if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--ids-stdin")):
                parser.error("incompatible generator")
        print({name: len(p) for name, p in prepared["prompts"].items()}, host_state(), thermal())
        return
    with args.output.open("x") as log:
        print(json.dumps(prepared), file=log, flush=True)
        capture(args, prepared["prompts"], log, deadline)
        if prepared != prepare(args):
            raise RuntimeError("inputs changed")
        print(json.dumps({"complete": True}), file=log)


if __name__ == "__main__":
    main()
