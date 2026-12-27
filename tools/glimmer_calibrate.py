"""Calibrate on original BF16 projections. Uses MLX on the CPU, one sequence at a time."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import mlx.core as mx
import numpy as np

from affine_fit import BiasCorrection, fit
from glimmer_pack import EMBED, observed
from muse_glimmer_reference import forward

CORPUS = Path(__file__).with_name("glimmer_calibration.txt")
CHATS = CORPUS.with_name("glimmer_calibration.json")
BUILD = CORPUS.parents[1] / "build"
STRENGTH = 0.05


def calibration_ids(source):
    text = CORPUS.read_text().strip()
    request = json.dumps(dict(text=text, special=False)) + "\n"
    proc = subprocess.run([BUILD / "tokenizer_cli", source], input=request, text=True,
                          stdout=subprocess.PIPE, check=True)
    ids = [200000, *json.loads(proc.stdout)]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if digest != "c5b68c6e6f4834bee4aca59e094827635b2b3febb7890a440c5f3f2b7bf6083c":
        raise ValueError("calibration tokenizer or corpus changed")
    requests = json.loads(CHATS.read_bytes())
    prompts = "".join(json.dumps(req) + "\n" for req in requests)
    proc = subprocess.run([BUILD / "chat_cli", source], input=prompts, text=True,
                          stdout=subprocess.PIPE, check=True)
    chats = [json.loads(row)["ids"] for row in proc.stdout.splitlines()]
    digest = hashlib.sha256(json.dumps(chats).encode()).hexdigest()
    if digest != "33b69a38f0cba18f52e9e7a29c2d5d582e3e2499e95adebc602755a3aef42edb":
        raise ValueError("calibration chat prompts or renderer changed")
    return ids, chats


def collect(reader, cfg, ids, chats, rows=640, samples=32):
    """One second moment per input channel and a small sample for cross-group effects."""
    totals, inputs, moments = {}, {}, {}

    def observe(key, x):
        f = x.astype(mx.float32)
        row = (f * f).sum(axis=0)
        idx = np.linspace(0, x.shape[0] - 1, samples, dtype=np.int32)
        sub = f[mx.array(idx)]
        mx.eval(row, sub)
        totals[key] = totals.get(key, 0) + np.array(row).astype(np.float64)
        inputs.setdefault(key, []).append(np.array(sub))

    def accumulate(sequences, count):
        totals.clear()
        for sequence in sequences:
            scores, _ = forward(reader, cfg, sequence, dtype=mx.float32, observe=observe)
            if not np.isfinite(scores).all():
                raise ValueError("invalid BF16 calibration pass")
            mx.clear_cache()
        for k, v in totals.items():
            moments.setdefault(k, []).append((v / count).astype(np.float32))

    # Give half the diagonal weight to plain text and half to conversation.
    # Keep each tool history intact, without resetting it in the middle.
    splits = np.array_split(ids, (len(ids) + rows - 1) // rows)
    accumulate((block.tolist() for block in splits), len(ids))
    for chat in chats:
        accumulate([chat], len(chat))
    records = {}
    for key, (text, *per_chat) in moments.items():
        h = .5 * text + .5 * np.mean(per_chat, axis=0)
        records[key] = h, np.concatenate(inputs.pop(key))
    return records


def quantizer(records):
    """Reuse a fit across matrices with the same input, including gate and up."""
    @lru_cache(maxsize=3)
    def calibrated(name):
        h, sample = records[name]
        mean = h.mean(dtype=np.float64)
        if not np.isfinite(mean) or mean <= 0 or np.any(h < 0):
            raise ValueError(f"invalid second moments for {name}")
        diag = np.maximum(h, 0.01 * mean).astype(np.float32)
        importance = np.maximum(h / mean, 0.01).astype(np.float32)
        return importance, BiasCorrection(sample, diag, strength=STRENGTH)

    def encode(module, bits, w):
        if module == EMBED:
            # Embeddings are a row lookup with no preceding projection input.
            return fit(w, np.ones(w.shape[1], np.float32), bits)[:3]
        h, correction = calibrated(observed(module))
        q, s, b, residual = fit(w, h, bits)
        return q, s, correction.refine(bits, q, s, b, residual)

    return encode
