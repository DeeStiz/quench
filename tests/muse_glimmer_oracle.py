"""Muse Glimmer MLX conversions against mlx-lm and an FP32 forward (test oracles only).

  python tests/muse_glimmer_oracle.py mlx MODEL build/chat_cli MLX.npz
  python tests/muse_glimmer_oracle.py truth MODEL MLX.npz TRUTH.npz [CASE ...]
  python tests/muse_glimmer_oracle.py run MODEL MLX.npz RUN.npz build [ASSISTANT]
  python tests/muse_glimmer_oracle.py compare MLX.npz TRUTH.npz RUN.npz

mlx generates greedy IDs with mlx-lm in the checkpoint's own precision and
keeps the logits of the first STEPS. truth runs tools/muse_glimmer_reference.py
over the same tokens in FP32 on the CPU, a few minutes per case, and adds the
cases to TRUTH.npz. run feeds them to Quench, which prefills the prompt in
chunks of 2,048 and of 256 and then decodes single rows. It also generates
freely, alone and with the DFlash-2 assistant. mlx and run use the GPU: run
them in an exclusive window. compare only reads the three files. Quench must be
as close to the FP32 logits as mlx-lm is, within a factor, and choose the same
ID wherever the FP32 margin is clear. Where its own IDs part from mlx-lm's,
compare shows which side the FP32 logits take.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from lfm3_oracle import distance  # noqa: E402

STEPS = 32
TOKENS = 256
CAPACITY = 8192
CHUNKS = 2048, 256


def prompts(model, chat_cli):
    guide = "".join((ROOT / f"docs/{name}.md").read_text() for name in ("adding-a-model", "commands"))
    code = (ROOT / "src/scratch_pool.c").read_text()
    texts = ["What is the capital of France? Answer in one sentence.",
             "Write a Python function that merges two sorted lists, with a short test.",
             f"Explain what this C file does and name one edge case it handles.\n\n{code}",
             # Past the 2,048-token window and more than one prefill chunk.
             f"Summarize this guide in five bullet points.\n\n{guide[:14000]}"]
    lines = "".join(json.dumps({"messages": [{"role": "user", "content": t}]}) + "\n" for t in texts)
    out = subprocess.check_output([chat_cli, model], input=lines, text=True)
    return [json.loads(line)["ids"] for line in out.splitlines()]


def mlx(model, chat_cli, out):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.utils import load_model
    net, _ = load_model(Path(model))
    result = {}
    for i, ids in enumerate(prompts(model, chat_cli)):
        made, kept = [], []
        for token, logprobs in generate_step(mx.array(ids), net, max_tokens=TOKENS):
            made.append(int(token))
            if len(kept) < STEPS:
                kept.append(np.array(logprobs.astype(mx.float32)))
        result |= {f"ids{i}": np.array(ids), f"made{i}": np.array(made), f"mlx{i}": np.stack(kept)}
        print(f"case {i}: {len(ids)} prompt IDs, mlx-lm made {len(made)}", flush=True)
    np.savez(out, **result)


def cases(saved):
    n = 0
    while f"ids{n}" in saved:
        yield n, saved[f"ids{n}"].tolist(), saved[f"made{n}"].tolist()
        n += 1


def truth(model, saved, out, *only):
    import mlx.core as mx
    from muse_glimmer_reference import ShardReader, forward
    mx.set_default_device(mx.cpu)
    cfg = json.loads((Path(model) / "config.json").read_text())
    reader = ShardReader(model)
    result = dict(np.load(out)) if Path(out).exists() else {}
    for i, ids, made in cases(np.load(saved)):
        if only and str(i) not in only:
            continue
        # Every generated ID, so a later parting can be judged too.
        logits, _ = forward(reader, cfg, ids + made[:-1], dtype=mx.float32, rows=len(made))
        result[f"f32{i}"] = logits[:STEPS]
        top = np.argsort(logits, -1)[:, -8:]
        result |= {f"top{i}": top, f"score{i}": np.take_along_axis(logits, top, -1)}
        np.savez(out, **result)
        print(f"case {i}: {len(ids) + len(made)} rows", flush=True)


def session(cli, options, requests):
    lines = [{"open": options}, *requests, {"close": True}]
    run = subprocess.run([cli], input="".join(json.dumps(x) + "\n" for x in lines), text=True,
                         capture_output=True)
    replies = [json.loads(x) for x in run.stdout.splitlines()]
    errors = [r["error"] for r in replies if r.get("error")]
    if run.returncode or errors:
        sys.exit(run.stderr + "\n".join(errors))
    return [r["out"] for r in replies if "out" in r]


def run(model, saved, out, build, assistant=None):
    todo, build = list(cases(np.load(saved))), Path(build)
    options = {"model": model, "metallib": str(build / "stages.metallib"), "capacity": CAPACITY}
    result = {}
    for chunk in CHUNKS:
        with tempfile.TemporaryDirectory() as tmp:
            session(build / "qwen35_cli", options | {"chunk": chunk}, [
                {"ids": ids, "max_tokens": STEPS, "force": made[:STEPS], "dump": f"{tmp}/{i}"}
                for i, ids, made in todo])
            for i, _, made in todo:
                raw = np.fromfile(f"{tmp}/{i}.logits", np.uint16)
                result[f"chunk {chunk}, {i}"] = raw.reshape(len(made[:STEPS]), -1)
    runs = {"plain": {}}
    if assistant:
        runs |= {f"DFlash-2, {n} rows": {"dflash": assistant, "dflash_max_rows": n} for n in (5, 16)}
    for name, extra in runs.items():
        outs = session(build / "stream_cli", options | {"chunk": CHUNKS[0]} | extra,
                       [{"ids": ids, "max_tokens": len(made)} for _, ids, made in todo])
        result |= {f"{name}, {i}": np.array(x) for (i, _, _), x in zip(todo, outs, strict=True)}
        print(f"{name}: {sum(map(len, outs))} IDs", flush=True)
    np.savez(out, **result)


def compare(saved, exact, made_by_quench):
    saved, exact, runs = np.load(saved), np.load(exact), np.load(made_by_quench)
    failed = False
    for i, ids, made in cases(saved):
        f32 = exact[f"f32{i}"]
        order = np.sort(f32, -1)
        clear = order[:, -1] - order[:, -2] > 0.5
        kl0, _ = distance(f32, saved[f"mlx{i}"])
        for chunk in CHUNKS:
            raw = runs[f"chunk {chunk}, {i}"].astype(np.uint32) << 16
            got = raw.view(np.float32)
            kl, worst = distance(f32, got)
            same = got.argmax(-1) == f32.argmax(-1)
            ok = same[clear].all() and kl.mean() < 2 * kl0.mean() + 1e-4
            failed |= not ok
            print(f"case {i}, {len(ids)} prompt IDs, chunk {chunk}: KL to FP32 {kl.mean():.2e} "
                  f"(mlx-lm {kl0.mean():.2e}), largest logit error {worst.max():.2f}, greedy "
                  f"{same.sum()}/{len(f32)}: {'ok' if ok else 'FAILED'}")
    names = list(dict.fromkeys(k.rpartition(", ")[0] for k in runs.files if not k.startswith("chunk")))
    for name in names:
        for i, _, made in cases(saved):
            out = runs[f"{name}, {i}"].tolist()
            # Up to 5 rows are verified with the bytes single rows get.
            if name.endswith(" 5 rows") and out != runs[f"plain, {i}"].tolist():
                failed = True
                print(f"FAILED: 5-row drafting changed the IDs of case {i}")
            n = next((j for j, (x, y) in enumerate(zip(made, out, strict=True)) if x != y), None)
            if n is None:
                print(f"{name}, case {i}: {len(out)} IDs match mlx-lm")
                continue
            score = dict(zip(exact[f"top{i}"][n].tolist(), exact[f"score{i}"][n].tolist()))
            theirs, ours = score.get(made[n], -np.inf), score.get(out[n], -np.inf)
            side = "Quench" if ours > theirs else "mlx-lm"
            print(f"{name}, case {i}: parts from mlx-lm at ID {n} of {len(made)}, FP32 takes "
                  f"{side}'s by {abs(ours - theirs):.3f}")
            # A parting must be a near tie, not an error.
            failed |= not theirs - ours < 0.5
    sys.exit(failed)


if __name__ == "__main__":
    {"mlx": mlx, "truth": truth, "run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
