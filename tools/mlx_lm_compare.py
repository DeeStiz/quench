"""Time build/quench-generate against mlx-lm on the same files, in fresh processes.

  quench-build benchmark --consumers-paused -- \\
    python3.15 tools/mlx_lm_compare.py OUT.csv MODEL [MODEL ...]

The prompt asks for the start of src/tokenizer.c with one variable renamed, cut
so that the model's chat template gives --prompt tokens. Copied drafts then have
something to copy. That file changes, so compare runs from different commits only
with the same --source. Each round runs mlx-lm, then Quench without and with copied
drafts, and every second round runs them in reverse. mlx-lm reads the prompt
once before its timed pass, which compiles the kernels Quench ships compiled.
--build NAME=DIR adds another Quench build, such as one from before a change.
The CSV has the columns of benchmarks/models-2026-12-22.csv.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MLX_PYTHON = Path.home() / ".local/share/omlx-python315/0.8.5/bin/python"
TASK = ("Print this C file again with the variable `capacity` renamed to `room` and nothing else "
        "changed. Reply with the code only.\n\n")
COLUMNS = ("series model prompt_ids round order engine copy_drafts generated_ids generated_sha256 "
           "first_id_s decode_s decode_ids_s copy_proposed copy_accepted metal_allocated_bytes "
           "peak_process_bytes thermal_before thermal_after swap_used_mib").split()


def mlx_child(model):
    """The mlx-lm side, in its own process and interpreter."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.utils import load_model
    request = json.load(sys.stdin)
    net, _ = load_model(Path(model))
    ids = mx.array(request["ids"])
    for _ in generate_step(ids, net, max_tokens=1):
        pass
    mx.clear_cache()
    out, times = [], [time.perf_counter()]
    for token, _ in generate_step(ids, net, max_tokens=request["tokens"]):
        out.append(int(token))
        times.append(time.perf_counter())
    print(json.dumps({"generated_ids": out, "first_id_s": times[1] - times[0],
                      "decode_wall_s": times[-1] - times[1],
                      "mlx_peak_bytes": mx.get_peak_memory()}))


def prompt(model, chat_cli, tokens, source):
    code, low, high = source.read_text(), 0, None
    while True:
        end = len(code) if high is None else high
        step = max(1, (end - low) // 32)
        cuts = range(low, end + 1, step)
        lines = "".join(json.dumps({"messages": [{"role": "user", "content": TASK + code[:n]}]})
                        + "\n" for n in cuts)
        made = subprocess.check_output([chat_cli, model], input=lines, text=True).splitlines()
        fits = [(n, ids) for n, ids in zip(cuts, (json.loads(line)["ids"] for line in made))
                if len(ids) <= tokens]
        if not fits:
            raise SystemExit(f"{model}: the task alone is longer than {tokens} tokens")
        low, ids = fits[-1]
        if len(ids) == tokens or step == 1:
            return ids
        high = min(end, low + step)


def swap_mib():
    text = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(text.split("used =")[1].split("M")[0])


def run(command, request):
    done = subprocess.run([str(c) for c in command], input=json.dumps(request), text=True,
                          capture_output=True)
    if done.returncode:
        raise SystemExit(f"{' '.join(map(str, command))}\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--build", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--prompt", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--source", type=Path, default=ROOT / "src/tokenizer.c",
                   help="the C file to print again")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--no-copies", action="store_true", help="skip the runs with copied drafts")
    p.add_argument("--no-mlx", action="store_true", help="only compare Quench builds")
    p.add_argument("--mlx-python", type=Path, default=MLX_PYTHON)
    a = p.parse_args()
    if min(a.prompt, a.rounds) < 1 or a.tokens < 2:
        p.error("prompt and rounds must be positive, tokens at least 2")
    builds = {"quench": ROOT / "build"} | dict(b.split("=", 1) for b in a.build)
    arms = [] if a.no_mlx else [("mlx-lm", 0)]
    arms += [(name, copies) for copies in ((0,) if a.no_copies else (0, 1)) for name in builds]
    new = not a.out.exists()
    with a.out.open("a", newline="") as f:
        table = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        if new:
            table.writeheader()
        for model in a.models:
            ids = prompt(model, ROOT / "build/chat_cli", a.prompt, a.source)
            kept = {arm: [] for arm in arms}
            for turn in range(a.rounds):
                for order, arm in enumerate(arms if turn % 2 == 0 else arms[::-1]):
                    engine, copies = arm
                    if engine == "mlx-lm":
                        got = run([a.mlx_python, "-I", __file__, "--mlx-child", model],
                                  {"ids": ids, "tokens": a.tokens})
                    else:
                        build = Path(builds[engine])
                        got = run([build / "quench-generate", model, "--ids-stdin",
                                   "--tokens", a.tokens, "--chunk", 2048,
                                   "--metallib", build / "stages.metallib",
                                   *(["--copy-drafts"] if copies else [])], ids)
                    out, seconds = got["generated_ids"], got["decode_wall_s"]
                    drafts, heat = got.get("mtp") or {}, got.get("thermal", ("", ""))
                    row = dict(zip(COLUMNS, (
                        a.prompt, model.name, len(ids), turn + 1, order + 1, engine, copies, len(out),
                        hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                        f"{got['first_id_s']:.4f}", f"{seconds:.4f}", f"{(len(out) - 1) / seconds:.2f}",
                        drafts.get("copy_proposed", ""), drafts.get("copy_accepted", ""),
                        got.get("metal_allocated_bytes", ""), got.get("peak_process_bytes", ""),
                        *heat, f"{swap_mib():.2f}"), strict=True))
                    table.writerow(row)
                    f.flush()
                    kept[arm].append((row, out))
            first = kept[arms[0]][0][1]
            for (engine, copies), runs in kept.items():
                rates = [float(row["decode_ids_s"]) for row, _ in runs]
                same = [next((i for i, (x, y) in enumerate(zip(first, out)) if x != y), len(first))
                        for _, out in runs]
                print(f"{model.name}: {engine}{' with copies' if copies else ''}: first ID "
                      f"{median(float(row['first_id_s']) for row, _ in runs):.3f} s, "
                      f"{median(rates):.1f} IDs/s ({min(rates):.1f}-{max(rates):.1f}), "
                      f"{min(same)} of {len(first)} IDs as {arms[0][0]}, "
                      f"{len({tuple(out) for _, out in runs})} distinct output(s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mlx-child"]:
        mlx_child(sys.argv[2])
    else:
        main()
