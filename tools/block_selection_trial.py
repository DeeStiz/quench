"""Would answering from a few old KV blocks, or from 3-bit KV, keep a model's answers?

  quench-build gpu --consumers-paused -- \\
    ~/.local/share/omlx-python315/0.8.5/bin/python tools/block_selection_trial.py OUT.json MODEL

Simulates the block picker and 3-bit cache of github.com/project-89/coherence-llm (v0.8) in
mlx-lm, by masking keys and rounding values, so it says nothing about speed. The document is
read once with exact attention. Every arm then reads the same question and reply from that
cache, which flatters the arms: a real engine would also have read the document their way.

Each arm is scored on the exact arm's greedy reply. Where its first choices differ, it also
writes its own reply. Works with Llama and Qwen3 checkpoints. --cpu --few --length 6144
with a 1B model checks the script without the GPU, and --dry-run only builds the prompts.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import llama, qwen3
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import dequantize_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from long_context_test import corpus  # noqa: E402

BLOCK, SUB, SINKS, WINDOW, HALO = 32, 8, 4, 256, 8
# name: (KV format of the document, picker, blocks per KV head and row)
ARMS = {
    "exact": ("bf16", None, 0),
    "all_blocks": ("bf16", "all", 0),  # must equal exact: checks the masks
    "window_only": ("bf16", "none", 0),
    "picker_48": ("bf16", "centroid", 48),
    "oracle_48": ("bf16", "oracle", 48),
    "picker_16": ("bf16", "centroid", 16),
    "oracle_16": ("bf16", "oracle", 16),
    "picker_8": ("bf16", "centroid", 8),
    "random_48": ("bf16", "random", 48),
    "content_picker_48": ("bf16", "content", 48),
    "k8v4": ("k8v4", None, 0),
    "kivi3": ("kivi3", None, 0),
    "kivi3_picker_48": ("kivi3", "centroid", 48),
}
PLACES = ["Marrow Lighthouse", "Tilden Observatory", "Harrow Quarry", "Selby Viaduct",
          "Corvane Mill", "Dunmere Archive", "Ostley Cannery", "Pellan Foundry"]
KEEPERS = ["Ines Varga", "Tobias Renn", "Maud Okafor", "Silas Brandt"]
SITES = ["Wexcombe Dam", "Arlow Pier", "Fenwick Tower", "Kestrel Reef"]


def rotate(x, positions, theta, sign=1):
    """RoPE in mlx-lm's layout: channel j turns with channel j + d/2. sign=-1 undoes it."""
    angle = positions.astype(mx.float32)[:, None] * theta
    cos, sin = mx.cos(angle), sign * mx.sin(angle)
    a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
    return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def rope_theta(rope):
    if hasattr(rope, "_freqs"):
        if hasattr(rope, "_scale"):
            raise SystemExit("this RoPE also scales its input, which the trial does not undo")
        return 1 / rope._freqs
    return rope.scale * rope.base ** (-mx.arange(0, rope.dims, 2) / rope.dims)


def uniform(x, axis, bits, mask=None):
    """Round to 2^bits even steps between the smallest and largest value along axis."""
    low = x if mask is None else mx.where(mask, x, mx.inf)
    high = x if mask is None else mx.where(mask, x, -mx.inf)
    low, high = low.min(axis, keepdims=True), high.max(axis, keepdims=True)
    step = mx.maximum(high - low, 1e-8) / (2**bits - 1)
    low, step = (v.astype(mx.float16).astype(mx.float32) for v in (low, step))
    out = mx.clip(mx.round((x - low) / mx.maximum(step, 1e-8)), 0, 2**bits - 1) * step + low
    return out if mask is None else mx.where(mask, out, 0)


def quantize(kind, keys, values, theta):
    """The document's keys and values after a round trip through a KV format."""
    shape, dtype = keys.shape, keys.dtype
    k, v = keys.astype(mx.float32), values.astype(mx.float32)
    if kind == "k8v4":  # src/kv_q8.h and src/nvfp4.h
        g = k.reshape(*shape[:-1], -1, 32)
        s = (mx.abs(g).max(-1, keepdims=True) / 127).astype(mx.float16).astype(mx.float32)
        k = mx.clip(mx.round(g / mx.maximum(s, 1e-12)), -127, 127) * s
        g = v.reshape(*shape[:-1], -1, 16)
        s = (mx.abs(g).max(-1, keepdims=True) / 6).astype(mx.float16).astype(mx.float32)
        u, code = mx.abs(g) / mx.maximum(s, 1e-12), mx.zeros(g.shape, mx.int32)
        for edge in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
            code = code + (u >= edge)
        v = mx.sign(g) * mx.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])[code] * s
    else:  # KIVI: keys by channel over a block and before RoPE, values by position
        where = mx.arange(SINKS, SINKS + shape[2] - shape[2] % BLOCK)
        g = rotate(k, where, theta, -1).reshape(*shape[:2], -1, BLOCK, shape[-1])
        k = rotate(uniform(g, 3, 3).reshape(shape), where, theta)
        v = uniform(v, -1, 3)
    return k.reshape(shape).astype(dtype), v.reshape(shape).astype(dtype)


class Trial:
    """Stands in for mlx-lm's attention once the document is in the cache."""

    def __init__(self, model, cache):
        self.layer = {id(c): i for i, c in enumerate(cache)}
        self.cache, self.arm = cache, None
        self.theta = rope_theta(model.layers[0].self_attn.rope)
        # Channel pairs that turn less than a quarter circle inside a block.
        slow = self.theta * (BLOCK - 1) < math.pi / 2
        self.slow = mx.concatenate([slow, slow])
        for module in (llama, qwen3):
            module.scaled_dot_product_attention = self
        self.kind, self.stored, self.centers = "bf16", {}, {}

    def document(self, length):
        """Everything but the first tokens and the last window or more can be left out."""
        self.length, self.blocks = length, (length - SINKS - WINDOW) // BLOCK
        self.end = SINKS + self.blocks * BLOCK
        self.stored, self.centers, self.kind = {}, {}, "bf16"

    def use(self, name):
        kind, self.picker, self.k = ARMS[name]
        if kind != self.kind:
            self.kind, self.stored = kind, {}
            mx.clear_cache()
        self.arm = name
        mx.random.seed(7)

    @staticmethod
    def past(rows, total, start=0):
        """Which keys from start on come no later than each of the last rows."""
        return mx.arange(start, total) <= mx.arange(total - rows, total)[:, None]

    def scores(self, layer, q, keys, scale):
        """How much each KV head's queries want each block: [KV heads, rows, blocks]."""
        heads, rows, d = q.shape
        kv = keys.shape[0]
        old = keys[:, SINKS:self.end].astype(mx.float32)
        if self.picker == "random":
            return mx.random.uniform(shape=(kv, rows, self.blocks))
        if self.picker == "oracle":  # the attention each block really gets
            s = (q.reshape(kv, -1, d) @ keys.astype(mx.float32).swapaxes(-1, -2)) * scale
            s = s.reshape(kv, -1, rows, keys.shape[1])
            s = mx.where(self.past(rows, keys.shape[1]), s, -mx.inf)
            p = mx.softmax(s, axis=-1)[..., SINKS:self.end]
            return p.reshape(kv, -1, rows, self.blocks, BLOCK).sum(-1).max(1)
        content = self.picker == "content"
        if (layer, content) not in self.centers:
            where = mx.arange(SINKS, self.end)
            x = mx.where(self.slow, rotate(old, where, self.theta, -1), 0)
            x = x.reshape(kv, -1, SUB, d)
            norm = mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
            c = (x / norm).mean(2) * norm.mean(2)
            if not content:  # put each center back at its mean position
                c = rotate(c, where.reshape(-1, SUB).astype(mx.float32).mean(1), self.theta)
            c = uniform(c, -1, 4, self.slow)
            c = c - c.mean(1, keepdims=True)
            c = c / mx.maximum(mx.linalg.norm(c, axis=-1, keepdims=True), 1e-6)
            self.centers[layer, content] = c.astype(mx.float16)
            mx.eval(self.centers[layer, content])
        if content:
            q = rotate(q, mx.arange(self.now - rows, self.now), self.theta, -1)
        s = q.reshape(kv, -1, d) @ self.centers[layer, content].astype(mx.float32).swapaxes(-1, -2)
        return s.reshape(kv, -1, rows, self.blocks, BLOCK // SUB).max((1, 4))

    def visible(self, layer, q, keys, scale):
        """Which keys each KV head's rows may read: [KV heads, rows, keys]."""
        kv, rows, total = keys.shape[0], q.shape[1], keys.shape[1]
        if self.picker in ("all", "none"):
            picked = mx.full((kv, rows, self.blocks), self.picker == "all")
        else:
            k = min(self.k, self.blocks)
            s = self.scores(layer, q, keys, scale)
            best = mx.argpartition(-s, k - 1, axis=-1)[..., :k]
            picked = mx.put_along_axis(mx.zeros(s.shape, mx.bool_), best, mx.array(True), axis=-1)
        none = mx.zeros((kv, rows, 1), mx.bool_)
        before = mx.concatenate([none, picked[..., :-1]], -1)[..., None]
        after = mx.concatenate([picked[..., 1:], none], -1)[..., None]
        at = mx.arange(BLOCK)
        old = picked[..., None] | (before & (at < HALO)) | (after & (at >= BLOCK - HALO))
        recent = self.past(rows, total, self.end)
        return mx.concatenate([mx.ones((kv, rows, SINKS), mx.bool_), old.reshape(kv, rows, -1),
                               mx.broadcast_to(recent, (kv, *recent.shape))], -1)

    def __call__(self, q, keys, values, cache, scale, mask, **_):
        sdpa = mx.fast.scaled_dot_product_attention
        if self.arm is None:
            return sdpa(q, keys, values, scale=scale, mask=mask)
        layer, self.now = self.layer[id(cache)], keys.shape[2]
        original = keys[0]  # the picker's index is made before the keys are rounded
        if self.kind != "bf16":
            if layer not in self.stored:
                old = [x[:, :, SINKS:self.end] for x in (keys, values)]
                self.stored[layer] = quantize(self.kind, *old, self.theta)
                mx.eval(self.stored[layer])
            keys, values = (mx.concatenate([x[:, :, :SINKS], y, x[:, :, self.end:]], 2)
                            for x, y in zip((keys, values), self.stored[layer]))
        if self.picker:
            seen = self.visible(layer, q[0].astype(mx.float32), original, scale)
            mask = mx.repeat(seen, q.shape[1] // keys.shape[1], axis=0)[None]
        out = sdpa(q, keys, values, scale=scale, mask=mask)
        mx.eval(out)
        return out


def self_check():
    """The parts that a wrong sign or axis would break without an error."""
    mx.random.seed(1)
    rope = mx.random.normal((1, 2, 320, 64))
    theta, where = 10000.0 ** (-mx.arange(0, 64, 2) / 64), mx.arange(320)
    want = mx.fast.rope(rope, 64, traditional=False, base=10000.0, scale=1.0, offset=0)
    turned = rotate(rope, where, theta)
    assert mx.abs(turned - want).max() < 1e-3
    assert mx.abs(rotate(turned, where, theta, -1) - rope).max() < 1e-4
    x = mx.random.normal((4, 64))
    steps = (x.max(-1) - x.min(-1)) / 7
    assert (mx.abs(uniform(x, -1, 3) - x).max(-1) <= steps * 0.51).all()
    k, v = quantize("k8v4", rope, rope, theta)
    assert mx.abs(k - rope).max() < 0.03 and mx.abs(v - rope).mean() < 0.12
    k, v = quantize("kivi3", rope, rope, theta)
    assert mx.abs(k - rope).mean() < 0.25 and mx.abs(v - rope).mean() < 0.25
    # Rows read together must pick the same blocks as rows read one at a time.
    trial = Trial.__new__(Trial)
    trial.theta, trial.slow, trial.k = theta, mx.tile(theta * (BLOCK - 1) < math.pi / 2, 2), 8
    trial.document(2048)
    q, keys = 3 * mx.random.normal((8, 24, 64)), mx.random.normal((2, 2072, 64))
    for trial.picker in ("oracle", "centroid", "content"):
        trial.now = 2072
        together = trial.visible(0, q, keys, 0.125)
        for i in range(24):
            trial.now = 2049 + i
            alone = trial.visible(0, q[:, i:i + 1], keys[:, :trial.now], 0.125)
            assert (alone[:, 0] == together[:, i, :trial.now]).all(), (trial.picker, i)


def document(tok, head, length, seed):
    """Token IDs of this repository's docs and source, with facts between the lines."""
    rng = random.Random(seed)
    codes = {p: str(rng.randrange(10000, 99999)) for p in PLACES}
    lockers = {k: str(rng.randrange(1000, 9999)) for k in KEEPERS}
    half = len(PLACES) // 2
    facts = []
    for i, place in enumerate(PLACES):  # half of all facts lie in each half, clear of its end
        facts.append(((i // half + (i % half + 0.6) / half * 0.9) / 2,
                      f"The access code of the {place} is {codes[place]}.\n"))
    for i, (site, keeper) in enumerate(zip(SITES, KEEPERS)):
        start, share = i // 2 / 2, (0.05 + 0.1 * (i % 2)) / 2
        facts.append((start + share, f"The night keeper of {site} is {keeper}.\n"))
        facts.append((start + 0.45 - share, f"{keeper} keeps locker number {lockers[keeper]}.\n"))
    facts.sort()
    ids, ends = list(head), {}
    for line in corpus().splitlines(keepends=True):
        while facts and len(ids) >= facts[0][0] * length:
            text = facts.pop(0)[1]
            ids += tok.encode(text, add_special_tokens=False)
            ends[text.strip()] = len(ids)
        if len(ids) >= length:
            break
        ids += tok.encode(line, add_special_tokens=False)
    assert not facts and len(ids) >= length, "not enough text"
    assert max(ends.values()) < length - WINDOW - BLOCK, "a fact is inside the window"
    return ids[:length + 128], codes, lockers, ends


def questions(codes, lockers, part):
    """(kind, question, answers). part is 1 when only the first half has been read."""
    places = PLACES[:len(PLACES) // 2] if part == 1 else PLACES
    chains = list(zip(SITES, KEEPERS))[:2 if part == 1 else 4]
    only = "Reply with only the {}."
    singles = places if part == 1 else places[::2]
    out = [("one fact", f"What is the access code of the {p}? " + only.format("code"), [codes[p]])
           for p in singles]
    for a, b in zip(places[:len(places) // 2], places[len(places) // 2:]):
        out.append(("two facts", f"What are the access codes of the {a} and the {b}? "
                    + only.format("two codes, separated by a comma"), [codes[a], codes[b]]))
    out.append(("all facts", "List every place whose access code is given above, with its code, "
                "one per line.", [codes[p] for p in places]))
    out += [("two steps", f"What is the locker number of the night keeper of {s}? "
             + only.format("number"), [lockers[k]]) for s, k in chains]
    return out


def run(a):
    self_check()
    model, tok = load(str(a.model), lazy=a.dry_run)
    if not isinstance(model, (llama.Model, qwen3.Model)):
        raise SystemExit("only Llama and Qwen3 checkpoints")
    if a.cpu:  # packed and BF16 products are very slow there
        model = dequantize_model(model)
        model.set_dtype(mx.float32)
    options = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    head, tail = tok.apply_chat_template([{"role": "user", "content": "@@DOC@@"}],
                                         **options).split("@@DOC@@")
    head, tail = head + "Notes:\n\n", tail

    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    lengths = [a.length // 2, a.length]
    ids, codes, lockers, ends = document(tok, encode(head), a.length, a.seed)
    print(json.dumps({"lengths": lengths, "facts_end": ends}), flush=True)
    first_half = sum(e < lengths[0] - WINDOW - BLOCK for e in ends.values())
    assert first_half == len(ends) // 2, (first_half, len(ends))
    result = {"model": a.model.name, "mlx": mx.__version__, "seed": a.seed,
              "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
              "settings": {"block": BLOCK, "sub_block": SUB, "first": SINKS, "window": WINDOW,
                           "halo": HALO}, "rows": []}
    if a.dry_run:
        for part in (1, 2):
            print(len(questions(codes, lockers, part)), "questions,", len(a.arms), "arms")
        return
    stops = set(tok.eos_token_ids)
    cache = make_prompt_cache(model)
    trial, started, done = Trial(model, cache), time.perf_counter(), 0

    def forward(tokens):
        return model(mx.array([tokens]), cache=cache)[0].astype(mx.float32)

    def back(length):
        for c in cache:
            c.trim(c.offset - length)

    def greedy(prompt, limit):
        out, feed = [], prompt
        while len(out) < limit:
            token = forward(feed)[-1].argmax().item()
            out.append(token)
            if token in stops:
                break
            feed = [token]
        back(trial.length)
        return out

    def log_probs(tokens, last):
        row = forward(tokens)[-last:]
        row = row - mx.logsumexp(row, axis=-1, keepdims=True)
        mx.eval(row)
        back(trial.length)
        return row

    for part, length in enumerate(lengths, 1):
        trial.arm = None
        for i in range(done, length, 2048):
            model.model(mx.array([ids[i:min(i + 2048, length)]]), cache=cache)
            mx.eval([c.state for c in cache])
        mx.clear_cache()
        done = length
        trial.document(length)
        print(f"read {length} IDs after {time.perf_counter() - started:.0f} s", flush=True)
        items = []
        trial.use("exact")
        asked = questions(codes, lockers, part)
        if a.few:
            asked = list({kind: (kind, *rest) for kind, *rest in asked}.values())
        for kind, question, answers in asked:
            prompt = encode("\n\n" + question + tail)
            reply = greedy(prompt, a.tokens)
            items.append((kind, question, answers, prompt, reply))
        if part == 2:  # how well it goes on with the document itself
            items.append(("prose", None, None, ids[length:length + 1], ids[length + 1:]))
        reference = []
        for kind, question, answers, prompt, reply in items:
            reference.append(log_probs(prompt + reply[:-1], len(reply)))
        right = [ans is None or all(x in tok.decode(r) for x in ans)
                 for _, _, ans, _, r in items]
        # Group arms by format, so each is rounded once. The shorter BF16 arms can be cut.
        for name in sorted(a.arms, key=lambda n: ARMS[n][0], reverse=True):
            for item, ref, exact_right in zip(items, reference, right):
                if time.perf_counter() - started > a.limit:
                    result["stopped"] = f"at the time limit, in {name} at {length} IDs"
                    print(result["stopped"], flush=True)
                    return result
                kind, question, answers, prompt, reply = item
                trial.use(name)
                got = log_probs(prompt + reply[:-1], len(reply))
                kl = (mx.exp(ref) * (ref - got)).sum(-1)
                same = got.argmax(-1) == ref.argmax(-1)
                row = {"length": length, "arm": name, "kind": kind, "question": question,
                       "ids": len(reply), "same_first_choice": same.sum().item(),
                       "mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
                       "exact_right": exact_right, "right": exact_right}
                if answers and not same.all().item():
                    trial.use(name)
                    text = tok.decode(greedy(prompt, a.tokens))
                    row |= {"reply": text, "right": all(x in text for x in answers)}
                elif answers and name == "exact":
                    row["reply"] = tok.decode(reply)
                result["rows"].append(row)
            print(f"{length} {name}: {time.perf_counter() - started:.0f} s", flush=True)
    result["peak_bytes"] = mx.get_peak_memory()
    return result


def summary(rows):
    kinds = ["one fact", "two facts", "all facts", "two steps"]
    for length in sorted({r["length"] for r in rows}):
        print(f"\n{length} IDs\n| Arm | " + " | ".join(kinds) + " | Lost | Same first choice | "
              "Mean KL | Prose KL |\n|" + " --- |" * (len(kinds) + 5))
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm and r["length"] == length]
            if not mine:
                continue
            asked = [r for r in mine if r["kind"] != "prose"]
            prose = [r["mean_kl"] for r in mine if r["kind"] == "prose"]
            cells = []
            for kind in kinds:
                of = [r for r in asked if r["kind"] == kind]
                cells.append(f"{sum(r['right'] for r in of)}/{len(of)}")
            n = sum(r["ids"] for r in asked)
            cells += [str(sum(r["exact_right"] and not r["right"] for r in asked)),
                      f"{sum(r['same_first_choice'] for r in asked)}/{n}",
                      f"{sum(r['mean_kl'] * r['ids'] for r in asked) / n:.5f}",
                      f"{prose[0]:.5f}" if prose else ""]
            print(f"| {arm} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--length", type=int, default=65536, help="also asks at half of it")
    p.add_argument("--tokens", type=int, default=96, help="longest reply")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--arms", type=lambda s: s.split(","), default=list(ARMS))
    p.add_argument("--limit", type=float, default=480, help="seconds after loading")
    p.add_argument("--few", action="store_true", help="one question of each kind")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if unknown := set(a.arms) - set(ARMS):
        p.error(f"unknown arms: {', '.join(sorted(unknown))}")
    if a.cpu or a.dry_run:
        mx.set_default_device(mx.cpu)
    if result := run(a):
        a.out.write_text(json.dumps(result, indent=1) + "\n")
        summary(result["rows"])


if __name__ == "__main__":
    main()
