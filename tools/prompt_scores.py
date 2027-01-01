"""Score a fixed continuation after long prompts, under different prompt paths.

Each setup runs in a fresh stream_cli process with plain greedy decoding. The
prompt is read with the setup's precision, then the next IDs of the same text
are forced one at a time and the BF16 scores behind each are saved. The first
setup is the reference. Compare the others with it by mean KL, likelihood of the
real next ID and how often the top choice changed.

Texts come from tracked files at a fixed commit, so the IDs repeat. Run it in an
exclusive GPU window:

    python3.15 tools/prompt_scores.py MODEL OUT_DIR --commit SHA \
        --setup bf16:bf16 --setup int8:int8 --setup s256:int8:QUENCH_INT8_SCALE256=1
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# name: (files at the commit, prompt IDs)
TEXTS = {
    "readme": (["README.md"], 3000),
    "runtime": (["docs/runtime.md"], 8000),
    "source": (["src/engine.c", "src/decode_loop.c"], 12000),
    "bench": (["docs/benchmarks.md"], 16000),
    "exper": (["docs/experiments.md"], 30000),
    "code60k": (["src/decode_build_layers.c", "src/server_main.c", "src/engine.c",
                 "src/decode_loop.c", "src/decode_build.c", "src/muse_glimmer.c"], 60000),
}
SCORED = 128


def texts(commit, tokenizer, model):
    names, data = [], []
    for name, (files, _) in TEXTS.items():
        parts = [subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{f}"], check=True,
                                capture_output=True, text=True).stdout for f in files]
        names.append(name)
        data.append(json.dumps(dict(text="\n".join(parts), special=False)))
    proc = subprocess.run([tokenizer, model], input="\n".join(data) + "\n", text=True, check=True,
                          stdout=subprocess.PIPE)
    result = {}
    for name, line in zip(names, proc.stdout.splitlines(), strict=True):
        ids, length = json.loads(line), TEXTS[name][1]
        if len(ids) < length + SCORED:
            raise ValueError(f"{name}: only {len(ids)} IDs")
        result[name] = (ids[:length], ids[length:length + SCORED])
    return result


def run(binary, metallib, model, setup, cases, out, capacity, chunk):
    label, prefill, *env = setup.split(":")
    extra = dict(e.split("=", 1) for e in env)
    proc = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            env={**os.environ, **extra})

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(f"{label}: {reply['error']}")
        return reply

    send(dict(open=dict(model=str(model), metallib=str(metallib), capacity=capacity, chunk=chunk,
                        kv_cache="bf16", prefill=prefill, plain=True)))
    rows = {}
    for name, (prompt, cont) in cases.items():
        path = out / f"{label}-{name}.bf16"
        r = send(dict(ids=prompt, max_tokens=SCORED, force_ids=cont, dump=str(path), measure=True))
        if r["out"] != cont:
            raise RuntimeError(f"{label} {name}: the forced IDs were not followed")
        rows[name] = dict(first_id_s=r["first_id_s"], thermal=r["thermal"])
        print(f"{label} {name}: first ID after {r['first_id_s']:.2f} s, thermal {r['thermal']}",
              flush=True)
    send(dict(close=True))
    proc.stdin.close()
    proc.wait()
    return label, rows


def scores(path, vocab):
    raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    rows = raw.view(np.float32).reshape(-1, vocab).astype(np.float64)
    rows -= rows.max(axis=1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=1, keepdims=True))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument("--setup", action="append", required=True,
                   help="LABEL:PREFILL[:ENV=VALUE...]; the first is the reference")
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--capacity", type=int, default=65536)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    cases = texts(args.commit, str(args.build / "tokenizer_cli"), str(args.model))
    for name, (prompt, cont) in cases.items():
        print(f"{name}: {len(prompt)} prompt IDs, {len(cont)} scored", flush=True)
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    timing = dict(run(args.build / "stream_cli", args.build / "stages.metallib", args.model, s,
                      cases, args.out, args.capacity, args.chunk) for s in args.setup)
    labels = [s.split(":")[0] for s in args.setup]
    reference = labels[0]
    vocab = None
    table = []
    for name, (_, cont) in cases.items():
        if vocab is None:
            size = (args.out / f"{reference}-{name}.bf16").stat().st_size
            vocab = size // 2 // SCORED
        ref = scores(args.out / f"{reference}-{name}.bf16", vocab)
        target = np.array(cont)
        index = np.arange(SCORED)
        for label in labels:
            got = scores(args.out / f"{label}-{name}.bf16", vocab)
            kl = (np.exp(ref) * (ref - got)).sum(axis=1)
            table.append(dict(setup=label, text=name, prompt_ids=len(cases[name][0]), scored_ids=SCORED,
                              nll_reference=f"{-ref[index, target].mean():.4f}",
                              nll_setup=f"{-got[index, target].mean():.4f}",
                              mean_kl=f"{kl.mean():.5f}", p99_kl=f"{np.percentile(kl, 99):.4f}",
                              top_choices_changed=int((ref.argmax(1) != got.argmax(1)).sum()),
                              first_id_s=f"{timing[label][name]['first_id_s']:.3f}",
                              thermal=" ".join(map(str, timing[label][name]['thermal']))))
    with (args.out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    for label in labels[1:]:
        mine = [r for r in table if r["setup"] == label]
        print(f"{label}: mean KL {np.mean([float(r['mean_kl']) for r in mine]):.5f}, "
              f"NLL {np.mean([float(r['nll_setup']) for r in mine]):.4f} vs "
              f"{np.mean([float(r['nll_reference']) for r in mine]):.4f}, "
              f"top changed {sum(r['top_choices_changed'] for r in mine)} of {SCORED * len(mine)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
