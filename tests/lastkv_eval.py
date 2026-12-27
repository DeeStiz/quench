"""Offline LastKV 8B fixed-ID qualification. See docs/lastkv.md."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from transformers import AutoTokenizer

root, q4 = map(Path, sys.argv[1:3])
cli = "build/lastkv_cli"
library = "build/stages.metallib"
steps = 10
deadline = time.monotonic() + int(os.environ.get("LASTKV_BUDGET_SECONDS", "540"))
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, fix_mistral_regex=False)


def tokens(text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def recall(n, filler):
    prefix = tokens("Archive of aquarium maintenance records. Each aquarium has a six-digit inventory number.\nThe inventory number for Kestrel Reef is 583172.\n")
    suffix = tokens("\nEnd of the archive.\nQuestion: What is the six-digit inventory number for Kestrel Reef?\nAnswer: The inventory number for Kestrel Reef is")
    ids = [tokenizer.bos_token_id] + prefix + filler[:n - 1 - len(prefix) - len(suffix)] + suffix
    assert len(ids) == n and tokenizer.decode(ids).count("583172") == 1
    return ids


def log(**values):
    print(json.dumps(values), flush=True)


def native(folder, ids, chunk, capacity):
    data = np.asarray([len(ids), steps, chunk, capacity] + ids, dtype="<u4").tobytes()
    p = subprocess.run([cli, folder, library], input=data, capture_output=True,
                       timeout=max(1, deadline - time.monotonic()))
    info = p.stderr.decode()
    if p.returncode or len(p.stdout) != 128256 * 2 + steps * 4:
        raise RuntimeError((p.returncode, info, len(p.stdout)))
    load, prefill, decode = map(float, re.search(r"seconds ([.\d]+) ([.\d]+) ([.\d]+)", info).groups())
    metal = int(re.search(r"metal_bytes (\d+)", info)[1])
    rss = int(re.search(r"peak_rss (\d+)", info)[1])
    logits = (np.frombuffer(p.stdout, "<u2", 128256).astype("<u4") << 16).view("<f4")
    out = np.frombuffer(p.stdout, "<u4", steps, 128256 * 2).tolist()
    assert np.isfinite(logits).all() and logits[out[0]] == logits.max()
    return logits, out, dict(load=load, prefill=prefill, decode=decode, rss=rss, metal=metal, capacity=capacity)


def reference(cases):
    import torch
    from lastkv.llm import load_model
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = load_model(root, device="mps", dtype=torch.bfloat16, attention_backend="sdpa")
        model.eval()
        for label, ids in cases.items():
            x = torch.tensor([ids], device="mps")
            cache = None
            out = []
            for i in range(steps):
                result = model(x, past_key_values=cache, logits_to_keep=1, use_cache=True)
                cache = result.past_key_values
                scores = result.logits[0, -1].float().cpu()
                if not i:
                    first = scores.numpy()
                out.append(scores.argmax().item())
                x = torch.tensor([[out[-1]]], device="mps")
            np.savez(f"build/ref-{label}.npz", logits=first, ids=out)
            log(case=label, reference=out, text=tokenizer.decode(out))


def run(label, ids, folder, chunk=1024, capacity=None):
    if capacity is None:
        capacity = (len(ids) + steps + 1023) // 1024 * 1024
    logits, out, info = native(folder, ids, chunk, capacity)
    text = tokenizer.decode(out)
    if label.isdigit():
        info["retrieved"] = bool(re.match(r"583172(?!\d)", text.strip()))
    if label in short:
        ref = np.load(f"build/ref-{label}.npz")
        delta = np.abs(logits - ref["logits"])
        info.update(match=out == ref["ids"].tolist(), top1=out[0] == int(ref["ids"][0]),
                    mae=float(delta.mean()), maximum=float(delta.max()))
    log(case=label, format="q4" if folder == q4 else "bf16", chunk=chunk, ids=out,
        text=text, **info)
    if folder == root and label in short:
        if not info["match"] or not np.isfinite(delta).all() or info["maximum"] > 0.5:
            raise ValueError(f"BF16 reference mismatch at {label} with chunk {chunk}")


filler = tokens("".join(f"Tank {i:04d} in wing {i%13} has inventory number {120000+i*7}. Water temperature {21+i%5} degrees Celsius, pH {6.2+i%12/10:.1f}. Filter inspected.\n" for i in range(9000)))
short = {str(n): recall(n, filler) for n in (1023, 1024, 1025, 2049, 4096)}
for name, prompt in {
    "code": 'def clamp(x, lo, hi):\n    """Return x bounded to the inclusive range [lo, hi]."""\n    return',
    "math": "Q: What is 17 times 23?\nA: 17 times 23 is",
    "update": "The blue tank was assigned 452. The blue tank's number changed to 718. The red tank is 223.\nThe current number of the blue tank is",
}.items():
    short[name] = [tokenizer.bos_token_id] + tokens(prompt)
if "--reference" not in sys.argv:
    long = {str(n): recall(n, filler) for n in (65536, 131072, 262144 - steps)}
    for label, ids in (short | long).items():
        log(prompt=label, sha256=hashlib.sha256(np.asarray(ids, "<u4").tobytes()).hexdigest())
    for folder in (root, q4):
        subprocess.run([cli, "--check", folder], check=True)
    assert Path(library).is_file()
if "--dry-run" in sys.argv:
    from lastkv.llm import load_model
    sys.exit(0)
assert os.environ.get("QUENCH_SLOT") == "exclusive" and os.environ.get("BUILD_ROUTER_PID")
if "--memory" in sys.argv:
    # Same 1K input and actual allocation at each capacity, no long prefill.
    for i, capacity in enumerate((65536, 131072, 262144)):
        for folder in ((root, q4) if i % 2 == 0 else (q4, root)):
            run("memory", short["1024"], folder, capacity=capacity)
    if "--largest" in sys.argv:
        try:
            run("262134", long["262134"], q4)
        except subprocess.TimeoutExpired:
            log(timeout="262134")
            sys.exit(3)
elif "--reference" in sys.argv:
    reference(short)
else:
    subprocess.run([sys.executable, *sys.argv, "--reference"], check=True, timeout=150)
    for i, (label, ids) in enumerate(short.items()):
        for folder in ((root, q4) if i % 2 == 0 else (q4, root)):
            run(label, ids, folder)
    run("4096", short["4096"], root, 511)
    for label, ids in long.items():
        try:
            run(label, ids, q4)
        except subprocess.TimeoutExpired:
            log(timeout=label)
            sys.exit(3)
