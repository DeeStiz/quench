"""Compare two Qwen4 stream builds on complete chunks and short prompt tails."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from adapter_bench import digest
from bench_prefill import sha
from competitive_bench import isolated, thermal, weights
from memory_probe import host_state
from router_bench import child_cpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from turn_state_parity_gpu import make_prompt_ids, run_session  # noqa: E402

BUILD = ROOT / "build"
WIDTHS = (8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64)


def inputs(model):
    # Take slices only for exact lengths. Keep the two real chat requests intact.
    def render(text):
        return make_prompt_ids(BUILD, model, text)

    log = "".join(f"Tank {i}: pH {6 + i % 3}.{i % 10}, nitrate {7 * i % 39} ppm.\n"
                  for i in range(152))
    rows = render(log + "Which tanks had the highest nitrate?")
    repeated = render("Return the first line unchanged.\n" + "Ready for inspection.\n" * 200)
    prompts = {"short-chat": render("Why do aquarium plants need light?"),
               "long-chat": render(log[:1600] + "How much nitrate was in tank 26?"),
               "whole": rows[:512], "repeat": repeated[:545]}
    for n in WIDTHS:
        prompts[f"step-{n}"] = rows[167:167 + n]
        prompts[f"tail-{n}"] = rows[:512 + n]
    for n in (1024 + 9, 1024 + 63, 2048 + 33):
        prompts[f"long-{n}"] = rows[:n]
    if len(rows) < 2081 or len(repeated) < 545 or any(not 0 < len(p) <= 4000 for p in prompts.values()):
        raise ValueError("unexpected prompt lengths")
    return prompts


def launch(exe, config, cases, tokens, plain):
    isolated()
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        requests = [dict(ids=ids, max_tokens=tokens, measure=True, progress=True, reuse=False)
                    for ids in cases.values()]
        if plain:
            for i, request in enumerate(requests):
                request["dump"] = str(Path(temp) / str(i))
        pressure, swaps = host_state()
        start, cpu = time.monotonic(), child_cpu()
        results = run_session(exe, config, requests)
        wall, used = time.monotonic() - start, child_cpu() - cpu
        level, after = host_state()
        clean = pressure == level == 1 and after == swaps
        for (key, ids), request, r in zip(cases.items(), requests, results, strict=True):
            if (r["reused"] or len(r["out"]) != tokens or r["generated"] != tokens
                    or r["first_id_s"] <= 0 or r["chunks"] != (len(ids) + 511) // 512
                    or r["progress"] != list(range(512, len(ids), 512))):
                raise ValueError(f"unexpected generation or chunk schedule for {key}: {r}")
            if plain:
                path = Path(request["dump"])
                if path.stat().st_size != tokens * 2 * 248320:
                    raise ValueError(f"incomplete logit dump for {key}")
                r["logits"] = digest(path)
            r.update(case=key, rows=len(ids), prompt_sha256=sha(ids))
            clean &= r["thermal"] == [0, 0]
        return dict(process_s=wall, cpu_s=used, pressure=[pressure, level],
                    swapouts=after - swaps, clean=clean, results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("before", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--dflash", type=Path)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.pairs < 1:
        ap.error("--pairs must be positive")
    if os.getenv("QUENCH_QWEN4_VERIFY") or os.getenv("QUENCH_PICKED_PARTS"):
        ap.error("clear the verifier and picked-attention overrides for this comparison")
    exes = {"before": args.before.resolve(), "after": (BUILD / "stream_cli").resolve()}
    metal = BUILD / "stages.metallib"
    # The automatic verifier checks the library beside the running program.
    # Identical bytes at a second path are insufficient for that check.
    for exe in exes.values():
        sibling = exe.with_name("stages.metallib")
        if not sibling.is_file() or not sibling.samefile(metal):
            ap.error(f"put {exe.name} beside {metal} to keep verifier selection identical")
    pins = {str(p): digest(p) for p in (*exes.values(), metal, BUILD / "chat_cli")}
    if pins[str(exes["before"])] == pins[str(exes["after"])]:
        ap.error("identical stream_cli binaries")
    for model in (args.model, args.dflash):
        if model:
            pins[str(model)] = weights(model, "mlx")
            for p in model.glob("*.json"):
                pins[str(p)] = digest(p)
    prompts = inputs(args.model)
    print(len(prompts), "prompts", sha(prompts), {k: len(v) for k, v in prompts.items()})
    if args.dry_run:
        print(json.dumps(pins, sort_keys=True))
        return
    isolated()
    end = time.monotonic() + 510
    # Separate correctness checks with logit capture from timed MTP runs.
    trials = [("plain", 0, "bf16", 4), ("plain", 0, "nvfp4", 4)]
    if args.dflash:
        trials.append(("dflash", 0, "bf16", 17))
    trials += [("mtp", i, "bf16", 17) for i in range(args.pairs + 1)]
    known, differences = {}, []
    with args.output.open("x") as out:
        print(json.dumps(dict(pins=pins, prompts=prompts)), file=out, flush=True)
        for i, (mode, pair, kv, tokens) in enumerate(trials):
            config = dict(model=str(args.model), capacity=4096, chunk=512, kv_cache=kv,
                          metallib=str(metal), plain=mode == "plain", park=0, park_bytes=0)
            if mode == "dflash":
                config["dflash"] = str(args.dflash)
            for arm in (("before", "after") if i % 2 else ("after", "before")):
                while thermal() and end - time.monotonic() > 40:
                    time.sleep(2)
                if end - time.monotonic() < 40:
                    raise TimeoutError("exclusive window limit")
                shot = launch(exes[arm], config, prompts, tokens, mode == "plain")
                print(json.dumps(dict(mode=mode, pair=pair, kv=kv, arm=arm, **shot)), file=out, flush=True)
                print(mode, pair, kv, arm, round(shot["process_s"], 2), shot["clean"], flush=True)
                for r in shot["results"]:
                    key = (mode, kv, r["case"])
                    summary = (r["out"], r.get("logits"), r["proposed"], r["accepted"])
                    if known.setdefault(key, summary) != summary:
                        differences.append((key, arm, pair))
    if differences:
        raise ValueError(f"IDs, logits or draft counts changed for {differences[:10]}")


if __name__ == "__main__":
    main()
