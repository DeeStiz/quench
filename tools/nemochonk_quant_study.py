#!/usr/bin/env python3
"""Requantization study for NemoChonk Nano (test tooling, not inference).

Simulates converting the official checkpoint (MXFP4 routed experts, BF16/FP8
everything else) to smaller formats by fake-quantizing weights inside the
reference oracle (tools/nemochonk_reference.py), and measures each candidate
against the unmodified model on a fixed, locally generated text set.

Subcommands (run in this order; each writes JSON under --out):
  sizes          bytes of each candidate format (no model execution)
  chat-baseline  greedy continuations of the chat prompts with the base model
  calibrate      router usage of every (MoE layer, expert) on the calibration rows
  eval           all candidates block by block over the eval rows and the
                 teacher-forced chat continuations; writes results_round{N}.json
                 (--round 1: MLX-rule rounding; 2: free affine, knapsack
                 allocations, pruning) and prints a markdown table

Formats use Quench's existing MLX-style affine encoding (b-bit codes, one
BF16 scale and bias per group) or OCP MXFP4. Sizes count scales and biases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_reference as R  # noqa: E402

GiB = float(1 << 30)
ROW = 512  # tokens per eval/calibration row
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Fake quantization
# ---------------------------------------------------------------------------


def affine(w: torch.Tensor, bits: int, group: int, clip: bool = False) -> torch.Tensor:
    """MLX-style affine quantize-dequantize along the last axis in groups.

    Follows mx.quantize: the scale is chosen so that the larger-magnitude edge
    of the range is exact, the bias is that edge, and scale and bias are stored
    in BF16. clip=True also tries ranges shrunk to 0.9/0.8/0.7 of the edges and
    keeps the one with the least squared error per group."""
    shape = w.shape
    x = w.reshape(-1, group).float()
    n = float((1 << bits) - 1)
    lo0 = x.amin(-1, keepdim=True)
    hi0 = x.amax(-1, keepdim=True)
    best, best_err = None, None
    for r in ((1.0, 0.9, 0.8, 0.7) if clip else (1.0,)):
        lo, hi = lo0 * r, hi0 * r
        mask = lo.abs() > hi.abs()
        scale = ((hi - lo) / n).clamp_min(1e-7)
        scale = torch.where(mask, scale, -scale)
        edge = torch.where(mask, lo, hi)
        q0 = torch.round(edge / scale)
        scale = torch.where(q0 != 0, edge / q0, scale)
        bias = torch.where(q0 == 0, torch.zeros_like(edge), edge)
        q = torch.clamp(torch.round((x - bias) / scale), 0, n)
        y = q * scale.bfloat16().float() + bias.bfloat16().float()
        if not clip:
            return y.view(shape)
        err = (y - x).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, best_err = y, err
        else:
            better = err < best_err
            best = torch.where(better, y, best)
            best_err = torch.where(better, err, best_err)
    return best.view(shape)


_MX_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
_MX_VAL = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def mxfp4(w: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4 quantize-dequantize: E8M0 scale 2^(floor(log2 amax) - 2) per
    32 values, codes rounded to the nearest E2M1 magnitude."""
    shape = w.shape
    x = w.reshape(-1, 32).float()
    amax = x.abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2
    s = torch.exp2(e)
    mag = (x.abs() / s).clamp(max=6.0)
    q = _MX_VAL[torch.bucketize(mag, _MX_MID)]
    return (torch.sign(x) * q * s).view(shape)


def affine_free(w: torch.Tensor, bits: int, group: int, mode: str) -> torch.Tensor:
    """Affine quantize-dequantize with a free scale and bias per group (the
    same storage as MLX affine; only the converter's choice differs).

    mode 'f': min-max range. 'c': also the range scaled by 0.9..0.6 about
    zero, keeping the least squared error per group. 'a': the low and high
    ends shrunk independently (1.0, 0.85, 0.7, 0.55 each)."""
    shape = w.shape
    x = w.reshape(-1, group).float()
    n = float((1 << bits) - 1)
    lo0 = x.amin(-1, keepdim=True)
    hi0 = x.amax(-1, keepdim=True)
    if mode == "f":
        pairs = [(1.0, 1.0)]
    elif mode == "c":
        pairs = [(r, r) for r in (1.0, 0.9, 0.8, 0.7, 0.6)]
    else:
        pairs = [(a, b) for a in (1.0, 0.85, 0.7, 0.55) for b in (1.0, 0.85, 0.7, 0.55)]
    best, best_err = None, None
    for a, b in pairs:
        lo, hi = lo0 * a, hi0 * b
        scale = ((hi - lo) / n).clamp_min(1e-8).bfloat16().float()
        bias = lo.bfloat16().float()
        y = torch.clamp(torch.round((x - bias) / scale), 0, n) * scale + bias
        err = (y - x).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, best_err = y, err
        else:
            better = err < best_err
            best = torch.where(better, y, best)
            best_err = torch.where(better, err, best_err)
    return best.view(shape)


def fake(fmt: str, w: torch.Tensor) -> torch.Tensor:
    """fmt: 'mxfp4', 'bf16' or 'q{bits}g{group}{mode}'. Modes: '' MLX rule
    (mx.quantize, zero exact), 'x' MLX rule with clip search (round 1),
    'f' free min-max, 'c' free with clip search, 'a' free with asymmetric
    clip search (round 2)."""
    if fmt == "bf16":
        return w
    if fmt == "mxfp4":
        return mxfp4(w)
    bits, rest = fmt[1:].split("g")
    mode = rest.lstrip("0123456789")
    group = int(rest[:len(rest) - len(mode)])
    if mode in ("", "x"):
        return affine(w, int(bits), group, mode == "x")
    return affine_free(w, int(bits), group, mode)


def bits_per_weight(fmt: str) -> float:
    if fmt == "bf16":
        return 16.0
    if fmt == "fp8":
        return 8.25
    if fmt == "mxfp4":
        return 4.25
    bits, rest = fmt[1:].split("g")
    return int(bits) + 32.0 / int(rest.rstrip("xfca"))


# ---------------------------------------------------------------------------
# Candidate policies
# ---------------------------------------------------------------------------

def _rest(fmt4, fmt8, **over):
    d = {k: fmt4 for k in ("gdp", "attn", "shared", "dense", "latent", "indexer", "embed")}
    d.update({k: fmt8 for k in ("router", "gdp_small", "indexer_small")})
    d.update(over)
    return d


REST = {
    "q4c": _rest("q4g64c", "q8g64c"),
    "q4c-gdp8": _rest("q4g64c", "q8g64c", gdp="q8g64c"),
    # kind -> format for the non-expert matrices
    "q4": {"gdp": "q4g64", "attn": "q4g64", "shared": "q4g64", "dense": "q4g64",
           "latent": "q4g64", "indexer": "q4g64", "router": "q8g64",
           "gdp_small": "q8g64", "indexer_small": "q8g64", "embed": "q4g64"},
    "mx": {"gdp": "mxfp4", "attn": "mxfp4", "shared": "mxfp4", "dense": "mxfp4",
           "latent": "mxfp4", "indexer": "mxfp4", "router": "q8g64",
           "gdp_small": "q8g64", "indexer_small": "q8g64", "embed": "mxfp4"},
}


class Candidate(R.Policy):
    requantizes = True

    def __init__(self, name, experts, rest, head="q6g64", hot=None, hot_fmt=None,
                 allocation=None, pruned=None, n_experts=512):
        self.name = name
        self.experts = experts  # default expert format
        self.rest = rest  # key of REST
        self.head_fmt = head
        self.hot = hot or set()  # {(block, expert)} that get hot_fmt
        self.hot_fmt = hot_fmt
        self.allocation = allocation or {}  # {(block, expert): fmt}, overrides the above
        self.pruned = pruned or set()  # {(block, expert)} the router may not pick
        self._masks = {}
        for blk, e in self.pruned:
            m = self._masks.setdefault(blk, torch.ones(n_experts, dtype=torch.bool))
            m[e] = False

    def router_mask(self, block):
        return self._masks.get(block)

    def bits_of(self, block, expert):
        if (block, expert) in self.pruned:
            return 0.0
        return bits_per_weight(self.expert_format(block, expert))

    def key(self):
        return f"rest={self.rest}"

    def matrix(self, kind, w):
        return fake(REST[self.rest][kind], w)

    def embed_rows(self, w):
        return fake(REST[self.rest]["embed"], w)

    def head(self, w):
        return fake(self.head_fmt, w)

    def expert_format(self, block, expert):
        if (block, expert) in self.allocation:
            return self.allocation[(block, expert)]
        return self.hot_fmt if (block, expert) in self.hot else self.experts

    def expert(self, fmt, w):
        return fake(fmt, w)


class Served(R.Policy):
    name = "served"


# ---------------------------------------------------------------------------
# Data (deterministic, local)
# ---------------------------------------------------------------------------


def _stdlib(path):
    import sysconfig
    return os.path.join(sysconfig.get_paths()["stdlib"], path)


def _topic(name):
    from pydoc_data.topics import topics
    return topics[name]


# Quench files are read at this commit (git show), so later edits to the docs
# or sources do not move the rows. CPython 3.15.3 supplies the stdlib and pydoc
# texts. These are the text hashes the published results used; rows() warns on
# any mismatch.
REPO_REV = "edd420444ee683a9f6da36b0333850f2acc41b55"
EXPECTED_SHA = {
    "pydoc topic 'for'+'while'": "5830ea076cc70552",
    "Lib/fractions.py": "26021be3f65366c0",
    "quench docs/memory-planning.md": "75eb2b50c8f72291",
    "quench src/tokenizer.c": "9cb5a1787f9b94e5",
    "synthetic(seed=1)": "dcb14ba4bec920ec",
    "pydoc topic 'class'+'function'": "afecb387d167717d",
    "CPython test/cjkencodings Japanese (utf-8)": "dd49d416607defd6",
    "quench src/delta.metal": "acd2cc3a8d8d798f",
    "quench mk/qwen4.mk+mk/mistral5.mk+mk/media.mk": "700f8ff8d8b8319f",
    "pydoc topic 'if'+'try'": "952bbc7b40a3dd45",
    "Lib/textwrap.py": "b28d4142d06d8b49",
    "quench docs/hardware.md": "887d6c4e7124fc2f",
    "synthetic(seed=2)": "136bbd5e8bf94536",
    "pydoc topic 'with'+'import'": "1cb26962f164296f",
    "Lib/statistics.py": "d2b65e134f51cac5",
    "quench docs/server.md": "8174661ee52f3fdb",
    "maths(seed=5)": "ed7c7eab1977491e",
    "pydoc topic 'types'": "3f7abaf5cfb33f9e",
    "Lib/json/decoder.py": "19e7d9c023281775",
    "quench src/server_queue.c": "8765739b56ddcf12",
    "CPython test/cjkencodings Chinese+Korean (utf-8)": "6a73845fa6533cc0",
    "synthetic(seed=3)": "1f7a189c9cca6692",
    "quench docs/benchmarks.md": "47c442522a6d6039",
    "Lib/argparse.py": "c89be8d86987b857",
    "maths(seed=6)": "840c26b18ff2a938",
}


def _repo(path, start=0):
    import subprocess
    out = subprocess.run(["git", "-C", REPO, "show", f"{REPO_REV}:{path}"], check=True,
                         capture_output=True).stdout
    return out.decode("utf-8")[start:]


def _file(path, start=0):
    with open(path, encoding="utf-8") as f:
        return f.read()[start:]


def _synthetic(seed: int) -> str:
    """Structured text: JSON records, a CSV table and arithmetic statements."""
    rng = random.Random(seed)
    names = ["alder", "birch", "cedar", "dogwood", "elm", "fir", "ginkgo", "hazel", "ironwood", "juniper"]
    cities = ["Lyon", "Osaka", "Quito", "Perth", "Tromso", "Accra", "Lima", "Hanoi"]
    out = []
    for i in range(12):
        rec = {"id": 1000 + i, "species": rng.choice(names), "city": rng.choice(cities),
               "height_m": round(rng.uniform(2, 40), 1), "planted": 1950 + rng.randrange(70),
               "healthy": rng.random() > 0.2}
        out.append(json.dumps(rec))
    out.append("\nspecies,count,mean_height\n")
    for n in names:
        out.append(f"{n},{rng.randrange(5, 300)},{rng.uniform(3, 35):.2f}\n")
    out.append("\n")
    for _ in range(25):
        a, b = rng.randrange(2, 999), rng.randrange(2, 99)
        op = rng.choice(["+", "-", "*"])
        val = a + b if op == "+" else a - b if op == "-" else a * b
        out.append(f"{a} {op} {b} = {val}. ")
    return "".join(out)


def _maths(seed: int) -> str:
    """Worked arithmetic, algebra and LaTeX-style statements with exact answers."""
    rng = random.Random(seed)
    out = []
    for _ in range(14):
        a, b, c = rng.randrange(2, 30), rng.randrange(-40, 40), rng.randrange(1, 12)
        x = rng.randrange(-9, 10)
        out.append(f"Solve {a}x + ({b}) = {a * x + b}. Subtract {b} from both sides: {a}x = {a * x}, so x = {x}.\n")
        p, q = rng.randrange(2, 13), rng.randrange(2, 13)
        out.append(f"$\\frac{{{p}}}{{{q}}} + \\frac{{{c}}}{{{q}}} = \\frac{{{p + c}}}{{{q}}}$; "
                   f"$\\sum_{{k=1}}^{{{p}}} k = {p * (p + 1) // 2}$; $ {q}^2 = {q * q}$.\n")
    return "".join(out)


def _cjk(names) -> str:
    base = os.path.join(_stdlib("test"), "cjkencodings")
    return "\n".join(_file(os.path.join(base, n)) for n in names)


def _cat(paths) -> str:
    return "\n".join(_repo(p) for p in paths)


def sources():
    """(category, name, text, sha256) for the eval and calibration rows."""
    ev = [
        ("prose", "pydoc topic 'for'+'while'", lambda: _topic("for") + "\n\n" + _topic("while")),
        ("code", "Lib/fractions.py", lambda: _file(_stdlib("fractions.py"), 1500)),
        ("prose", "quench docs/memory-planning.md", lambda: _repo("docs/memory-planning.md")),
        ("code", "quench src/tokenizer.c", lambda: _repo("src/tokenizer.c")),
        ("data", "synthetic(seed=1)", lambda: _synthetic(1)),
        ("prose", "pydoc topic 'class'+'function'", lambda: _topic("class") + "\n\n" + _topic("function")),
        # Held out by kind: no Japanese, Metal or Makefile text is in the calibration rows.
        ("ood", "CPython test/cjkencodings Japanese (utf-8)",
         lambda: _cjk(["shift_jis-utf8.txt", "euc_jp-utf8.txt", "iso2022_jp-utf8.txt", "euc_jisx0213-utf8.txt"])),
        ("ood", "quench src/delta.metal", lambda: _repo("src/delta.metal")),
        ("ood", "quench mk/qwen4.mk+mk/mistral5.mk+mk/media.mk", lambda: _cat(["mk/qwen4.mk", "mk/mistral5.mk", "mk/media.mk"])),
    ]
    cal = [
        ("prose", "pydoc topic 'if'+'try'", lambda: _topic("if") + "\n\n" + _topic("try")),
        ("code", "Lib/textwrap.py", lambda: _file(_stdlib("textwrap.py"), 1000)),
        ("prose", "quench docs/hardware.md", lambda: _repo("docs/hardware.md")),
        ("data", "synthetic(seed=2)", lambda: _synthetic(2)),
        ("prose", "pydoc topic 'with'+'import'", lambda: _topic("with") + "\n\n" + _topic("import")),
        ("code", "Lib/statistics.py", lambda: _file(_stdlib("statistics.py"), 2000)),
        ("prose", "quench docs/server.md", lambda: _repo("docs/server.md")),
        ("data", "maths(seed=5)", lambda: _maths(5)),
        ("prose", "pydoc topic 'types'", lambda: _topic("types")),
        ("code", "Lib/json/decoder.py", lambda: _file(_stdlib("json/decoder.py"))),
        ("code", "quench src/server_queue.c", lambda: _repo("src/server_queue.c")),
        ("data", "CPython test/cjkencodings Chinese+Korean (utf-8)",
         lambda: _cjk(["gb2312-utf8.txt", "big5-utf8.txt", "euc_kr-utf8.txt", "cp949-utf8.txt", "gb18030-utf8.txt"])),
        ("data", "synthetic(seed=3)", lambda: _synthetic(3)),
        ("prose", "quench docs/benchmarks.md", lambda: _repo("docs/benchmarks.md")),
        ("code", "Lib/argparse.py", lambda: _file(_stdlib("argparse.py"), 4000)),
        ("data", "maths(seed=6)", lambda: _maths(6)),
    ]
    out = {}
    for split, rows in (("eval", ev), ("calibration", cal)):
        out[split] = []
        for cat, name, fn in rows:
            text = fn()
            out[split].append((cat, name, text, hashlib.sha256(text.encode()).hexdigest()[:16]))
    return out


def rows(tok, split):
    ids, meta = [], []
    for cat, name, text, sha in sources()[split]:
        if EXPECTED_SHA.get(name) not in (None, sha):
            print(f"warning: {name} text differs from the published results "
                  f"({sha} against {EXPECTED_SHA[name]})", file=sys.stderr)
        t = R.text_tokens(tok, text)
        if len(t) < ROW:
            raise ValueError(f"{name}: only {len(t)} tokens")
        ids.append(t[:ROW])
        meta.append({"category": cat, "source": name, "sha256_16": sha})
    return torch.tensor(ids), meta


CHAT = [
    "How many primes are there below 100?",
    "Write a Python function that reverses a singly linked list.",
    "Explain in two sentences why the sky is blue.",
    "Translate into French: The cat sleeps on the warm windowsill.",
    "What is 17 * 23? Show the steps.",
]


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------


def tensor_category(name: str) -> str:
    if name.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
        return "vision"
    if name.startswith("mtp_"):
        return "mtp_experts" if ".experts." in name else "mtp_other"
    if name == "tok_embeddings.weight":
        return "embed"
    if name == "output.weight":
        return "head"
    if ".experts." in name:
        return "experts"
    if name.endswith(".qscale_weight"):
        return "qscale"
    return "rest"


def sizes(ck: R.Checkpoint, cfg: R.Config, cands: dict[str, Candidate], usage_hot: dict | None = None):
    """GiB per candidate for text-only, +MTP and +vision."""
    blocks_by_sub = {}
    for b in cfg.blocks:
        blocks_by_sub[b.mix] = b
        if b.ffn_at is not None:
            blocks_by_sub[b.ffn_at] = b
    params: dict[str, int] = {}
    rest_kinds: dict[str, int] = {}
    small = 0
    for name in ck.where:
        cat = tensor_category(name)
        shape = ck.shape(name)
        n = math.prod(shape)
        if cat == "experts":
            if name.endswith(".weight"):
                params["experts"] = params.get("experts", 0) + n * 2  # packed nibbles
            continue
        if cat == "mtp_experts":
            if name.endswith(".weight"):
                params["mtp_experts"] = params.get("mtp_experts", 0) + n * 2
            continue
        if cat in ("vision", "mtp_other", "embed", "head"):
            params[cat] = params.get(cat, 0) + n * (2 if ck.info(name)[4] == "BF16" else 4 if ck.info(name)[4] == "F32" else 1)
            if cat in ("embed", "head"):
                params[cat] = n
            continue
        if cat == "qscale":
            continue
        if len(shape) == 2 and shape[1] > 8 and name.startswith("layers."):
            sub = int(name.split(".")[1])
            rel = name.split(".", 2)[2].removesuffix(".weight")
            b = blocks_by_sub[sub]
            if rel.endswith("_conv1d"):
                small += n * 2
                continue
            kind = R.matrix_kind(rel, b.mixer)
            rest_kinds[kind] = rest_kinds.get(kind, 0) + n
        else:
            small += n * (4 if ck.info(name)[4] == "F32" else 2)
    out = {}
    n_exp = params["experts"]
    per_expert = n_exp // (len([b for b in cfg.blocks if b.ffn == "moe"]) * cfg.n_experts)
    for key, c in cands.items():
        if isinstance(c, Candidate):
            moe = [b.index for b in cfg.blocks if b.ffn == "moe"]
            eb = sum(c.bits_of(blk, e) for blk in moe for e in range(cfg.n_experts)) * per_expert / 8
            rb = sum(n * bits_per_weight(REST[c.rest][k]) / 8 for k, n in rest_kinds.items())
            emb = params["embed"] * bits_per_weight(REST[c.rest]["embed"]) / 8
            hd = params["head"] * bits_per_weight(c.head_fmt) / 8
            mtp_e = params["mtp_experts"] * bits_per_weight(c.experts) / 8
        else:
            eb = n_exp * 4.25 / 8
            rb = sum(n * 2 for n in rest_kinds.values())  # stored BF16
            emb = params["embed"] * 2
            hd = params["head"] * 2
            mtp_e = params["mtp_experts"] * 4.25 / 8
        text = eb + rb + emb + hd + small
        out[key] = {
            "experts_gib": eb / GiB, "rest_gib": rb / GiB, "embed_gib": emb / GiB, "head_gib": hd / GiB,
            "small_gib": small / GiB, "text_only_gib": text / GiB,
            "plus_mtp_gib": (text + mtp_e + params["mtp_other"] * (4.5 / 16 if isinstance(c, Candidate) else 1)) / GiB,
            "plus_vision_gib": (text + params["vision"] * (4.5 / 16 if isinstance(c, Candidate) else 1)) / GiB,
            "experts_bpw": eb * 8 / n_exp,
        }
    out["_params"] = {"experts": n_exp, "per_expert": per_expert, **{k: v for k, v in params.items() if k != "experts"},
                      "rest_kinds": rest_kinds, "small_bytes": small}
    return out


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def candidates(usage=None, cfg=None):
    c = {
        "base": R.Policy(),
        "served": Served(),
        "E-mxfp4/R-q4": Candidate("E-mxfp4/R-q4", "mxfp4", "q4"),
        "E-mxfp4/R-mx": Candidate("E-mxfp4/R-mx", "mxfp4", "mx"),
        "E-q3g64": Candidate("E-q3g64", "q3g64", "q4"),
        "E-q2g64": Candidate("E-q2g64", "q2g64", "q4"),
        "E-q2g64x": Candidate("E-q2g64x", "q2g64x", "q4"),
        "E-q2g32": Candidate("E-q2g32", "q2g32", "q4"),
    }
    if usage is not None:
        moe = [b.index for b in cfg.blocks if b.ffn == "moe"]
        ranked = sorted(((w, blk, e) for blk in moe for e, w in enumerate(usage[str(blk)]["weight"])), reverse=True)
        total = len(ranked)
        n29 = round(0.29 * total)
        n145 = round(0.145 * total)
        hot29 = {(blk, e) for _, blk, e in ranked[:n29]}
        hot145 = {(blk, e) for _, blk, e in ranked[:n145]}
        layer_hot = {(blk, e) for blk in moe[:4] + moe[-4:] for e in range(cfg.n_experts)}
        c["mix-use29-q3"] = Candidate("mix-use29-q3", "q2g64", "q4", hot=hot29, hot_fmt="q3g64")
        c["mix-layer8-q3"] = Candidate("mix-layer8-q3", "q2g64", "q4", hot=layer_hot, hot_fmt="q3g64")
        c["mix-use14-q4"] = Candidate("mix-use14-q4", "q2g64", "q4", hot=hot145, hot_fmt="q4g64")
        c["mix-use29-q3x"] = Candidate("mix-use29-q3x", "q2g64x", "q4", hot=hot29, hot_fmt="q3g64")
    return c


# Relative weight MSE of each rung on sampled real experts (layer 17, every
# eighth expert; build/scratch/mse.py), the cost model of the allocation.
LADDER = [("q2g128a", 2.25, 0.122), ("q3g128c", 3.25, 0.0359), ("q4g128c", 4.25, 0.0097)]


def allocate(usage, cfg, expert_bits_avg, smooth=None):
    """Greedy knapsack: start every expert on the lowest rung and upgrade the
    expert with the largest (routing weight x MSE drop) per added bit until
    the average bits per weight reach expert_bits_avg."""
    import heapq
    moe = [b.index for b in cfg.blocks if b.ffn == "moe"]
    u = {}
    for blk in moe:
        ws = usage[str(blk)]["weight"]
        mean = sum(ws) / len(ws)
        for e, w in enumerate(ws):
            # smoothing hedges against a hot set that depends on the calibration text
            u[(blk, e)] = (w ** 0.5 if smooth == "sqrt" else w + mean if smooth == "mean" else w) + 1e-9
    level = {k: 0 for k in u}
    budget = expert_bits_avg * len(u)
    spent = LADDER[0][1] * len(u)
    heap = [(-(u[k] * (LADDER[0][2] - LADDER[1][2]) / (LADDER[1][1] - LADDER[0][1])), k) for k in u]
    heapq.heapify(heap)
    while heap:
        _, k = heapq.heappop(heap)
        lv = level[k]
        step = LADDER[lv + 1][1] - LADDER[lv][1]
        if spent + step > budget:
            continue
        spent += step
        level[k] = lv + 1
        if lv + 2 < len(LADDER):
            gain = u[k] * (LADDER[lv + 1][2] - LADDER[lv + 2][2]) / (LADDER[lv + 2][1] - LADDER[lv + 1][1])
            heapq.heappush(heap, (-gain, k))
    return {k: LADDER[lv][0] for k, lv in level.items()}


def candidates_round2(usage, cfg, ck):
    moe = [b.index for b in cfg.blocks if b.ffn == "moe"]
    c = {
        "base": R.Policy(),
        "E-mxfp4/R-q4c": Candidate("E-mxfp4/R-q4c", "mxfp4", "q4c"),
        "E-mxfp4/R-q4c-gdp8": Candidate("E-mxfp4/R-q4c-gdp8", "mxfp4", "q4c-gdp8"),
        "E-q3g64c": Candidate("E-q3g64c", "q3g64c", "q4c"),
        "E-q3g128c": Candidate("E-q3g128c", "q3g128c", "q4c"),
        "E-q2g128a": Candidate("E-q2g128a", "q2g128a", "q4c"),
    }
    n_exp_params = sizes(ck, cfg, {"x": c["E-q2g128a"]})
    p = n_exp_params["_params"]["experts"]
    rest_gib = n_exp_params["x"]["text_only_gib"] - n_exp_params["x"]["experts_gib"]
    # KS-30.2 is the largest that quench check plans as fitting with room (an
    # eighth of the working set spare) with the MTP head at 65,536 positions.
    for total in (30.2, 31.0, 33.0):
        bpw = (total - rest_gib) * GiB * 8 / p
        alloc = allocate(usage, cfg, bpw)
        name = f"KS-{total:g}"
        c[name] = Candidate(name, "q2g128a", "q4c", allocation=alloc)
        for sm in ("sqrt", "mean"):
            if total == 31.0:
                continue  # not measured
            nm = f"{name}{sm[0]}"
            c[nm] = Candidate(nm, "q2g128a", "q4c", allocation=allocate(usage, cfg, bpw, sm))
    # the rest at plain MLX-rule q4 (round 1's rest) under the recommended experts
    c["E-mxfp4/R-q4"] = Candidate("E-mxfp4/R-q4", "mxfp4", "q4")
    c["KS-33m/R-q4"] = Candidate("KS-33m/R-q4", "q2g128a", "q4", allocation=c["KS-33m"].allocation)
    ranked = sorted(((w, blk, e) for blk in moe for e, w in enumerate(usage[str(blk)]["weight"])))
    cold = {(blk, e) for _, blk, e in ranked[:round(0.2 * len(ranked))]}
    c["prune20/q3g128c"] = Candidate("prune20/q3g128c", "q3g128c", "q4c", pruned=cold, n_experts=cfg.n_experts)
    return c


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_sizes(args):
    ck = R.Checkpoint(args.model)
    cfg = R.Config.from_checkpoint(ck)
    usage = _load(args, "usage.json")
    cands = candidates(usage, cfg)
    if usage is not None:
        cands.update(candidates_round2(usage, cfg, ck))
    res = sizes(ck, cfg, cands)
    _save(args, "sizes.json", res)
    for k, v in res.items():
        if not k.startswith("_"):
            print(f"{k:16s} experts {v['experts_bpw']:.2f} bpw  text {v['text_only_gib']:6.2f} GiB"
                  f"  +MTP {v['plus_mtp_gib']:6.2f}  +vision {v['plus_vision_gib']:6.2f}")


def cmd_chat_baseline(args):
    model = R.Model(args.model, threads=args.threads, verbose=False)
    tok = R.load_tokenizer(args.model)
    head = model.head_weight(R.Policy())
    eos = tok.instruct_tokenizer.tokenizer.eos_id
    out = []
    for text in CHAT:
        prompt = R.chat_tokens(tok, text, "low")
        t0 = time.time()
        new, times = R.greedy(model, R.Variant("base", R.Policy()), head, prompt, args.max_new, eos)
        out.append({"prompt": text, "prompt_ids": prompt, "ids": new, "text": R.decode(tok, new),
                    "seconds": time.time() - t0,
                    "median_decode_s": sorted(times)[len(times) // 2] if times else None})
        print(json.dumps(out[-1]["text"]), f"{out[-1]['seconds']:.0f}s", flush=True)
        _save(args, "chat_baseline.json", out)


def cmd_calibrate(args):
    model = R.Model(args.model, threads=args.threads)
    model.collect_usage = True
    tok = R.load_tokenizer(args.model)
    ids, meta = rows(tok, "calibration")
    # Two halves (even and odd rows) as separate variants of one pass, so the
    # stability of the hot set can be measured; usage.json is their sum.
    halves = [R.Variant("a", R.Policy(), tokens=ids[0::2]), R.Variant("b", R.Policy(), tokens=ids[1::2])]
    model.on_block = lambda b, vv, s: vv.cache.pop(b.index, None)
    model.forward(None, halves)
    va, vb = halves
    usage = {str(b): {"count": (va.usage[b][0] + vb.usage[b][0]).tolist(),
                      "weight": (va.usage[b][1] + vb.usage[b][1]).tolist()} for b in va.usage}
    half = {h.name: {str(b): {"count": u[0].tolist(), "weight": u[1].tolist()} for b, u in h.usage.items()}
            for h in halves}
    _save(args, "usage.json", usage)
    _save(args, "usage_halves.json", half)
    _save(args, "calibration_rows.json", meta)
    print(f"calibration: {ids.numel()} tokens; {json.dumps({k: round(x, 1) for k, x in model.timings.items()})}")
    print(json.dumps(hot_overlap(half["a"], half["b"])))


def hot_overlap(ua, ub, frac=0.29):
    """Jaccard overlap of each MoE layer's hottest experts (by routing weight)
    between two calibration halves."""
    out = {}
    for blk in ua:
        k = round(frac * len(ua[blk]["weight"]))
        top = lambda u: set(sorted(range(len(u)), key=lambda e: -u[e])[:k])
        a, b = top(ua[blk]["weight"]), top(ub[blk]["weight"])
        out[blk] = round(len(a & b) / len(a | b), 3)
    vals = sorted(out.values())
    return {"per_layer": out, "median": vals[len(vals) // 2], "min": vals[0], "max": vals[-1]}


def cmd_eval(args):
    model = R.Model(args.model, threads=args.threads)
    tok = R.load_tokenizer(args.model)
    usage = _load(args, "usage.json")
    chat = _load(args, "chat_baseline.json")
    cands = candidates(usage, model.cfg) if args.round == 1 else candidates_round2(usage, model.cfg, model.ck)
    if args.only:
        keep = set(args.only.split(","))
        cands = {k: v for k, v in cands.items() if k in keep or k == "base"}
    ids, meta = rows(tok, "eval")
    if args.rows:
        ids, meta = ids[:args.rows], meta[:args.rows]
    # chat rows: prompt + baseline continuation, right-padded (padding is causal-safe)
    seqs = [c["prompt_ids"] + c["ids"] for c in chat] if chat else []
    tchat = None
    if seqs:
        L = max(len(s) for s in seqs)
        tchat = torch.tensor([s + [0] * (L - len(s)) for s in seqs])
    variants = []
    for name, pol in cands.items():
        variants.append(R.Variant(name, pol, served=isinstance(pol, Served), tokens=ids))
        if tchat is not None:
            variants.append(R.Variant(name + "#chat", pol, served=isinstance(pol, Served), tokens=tchat))
    model.on_block = lambda b, vv, s: vv.cache.pop(b.index, None)
    t0 = time.time()
    hidden = dict(zip([v.name for v in variants], model.forward(None, variants)))
    t_blocks = time.time() - t0
    del variants
    print(f"blocks done in {t_blocks:.0f}s {json.dumps({k: round(x, 1) for k, x in model.timings.items()})}", flush=True)

    base_head = model.head_weight(R.Policy())
    heads_needed = {}
    for name, pol in cands.items():
        fmt = getattr(pol, "head_fmt", "bf16")
        heads_needed.setdefault(fmt, []).append(name)
    # head ablation on the q2g64 candidate: same hidden states, other heads
    extra = {}
    if "E-q2g64" in cands or "KS-31" in cands:
        src_name = "E-q2g64" if "E-q2g64" in cands else "KS-31"
        for fmt in ("q4g64", "q8g64"):
            extra[f"{src_name}/head-{fmt}"] = (src_name, fmt)
            heads_needed.setdefault(fmt, [])
    results = {name: _new_stats() for name in list(cands) + list(extra)}
    tgt = ids[:, 1:]
    N = ids.shape[0]
    for fmt, names in heads_needed.items():
        head = base_head if fmt == "bf16" else model.head_weight(Candidate("h", "mxfp4", "q4", head=fmt))
        users = [(n, n) for n in names] + [(k, v[0]) for k, v in extra.items() if v[1] == fmt]
        for r in range(N):
            hb = hidden["base"][r]
            lb = torch.log_softmax(R.Model.logits(hb, base_head), -1)
            for out_name, src in users:
                hc = hidden[src][r]
                lc = lb if (src == "base" and fmt == "bf16") else torch.log_softmax(R.Model.logits(hc, head), -1)
                _accumulate(results[out_name], lb, lc, ids[r], meta[r]["category"])
            if tchat is not None:
                for i, c in enumerate(chat):
                    P, n = len(c["prompt_ids"]), len(c["ids"])
                    if r != 0:
                        continue
                    hb = hidden["base#chat"][i, P - 1:P - 1 + n]
                    top2 = torch.log_softmax(R.Model.logits(hb, base_head), -1).topk(2, dim=-1).values
                    margin = (top2[:, 0] - top2[:, 1]).tolist()
                    for out_name, src in users:
                        hc = hidden[src + "#chat"][i, P - 1:P - 1 + n]
                        pred = R.Model.logits(hc, head).argmax(-1)
                        ok = (pred == torch.tensor(c["ids"])).tolist()
                        st = results[out_name]
                        st["chat_match"] += sum(ok)
                        st["chat_total"] += len(ok)
                        fm = ok.index(False) if False in ok else len(ok)
                        st["chat_first_miss"].append(fm)
                        st["chat_first_miss_margin"].append(round(margin[fm], 3) if fm < len(ok) else None)
        del head
    final = {name: _finish(s) for name, s in results.items()}
    sz = sizes(model.ck, model.cfg, cands)
    for name in final:
        src = extra[name][0] if name in extra else name
        final[name]["size"] = dict(sz[src])
        if name in extra:
            hp = sz["_params"]["head"]
            final[name]["size"]["text_only_gib"] += hp * (bits_per_weight(extra[name][1]) - bits_per_weight("q6g64")) / 8 / GiB
    _save(args, args.results or f"results_round{args.round}.json", {"rows": meta, "tokens": int(ids.numel()), "chat_prompts": len(chat or []),
                                 "seconds": t_blocks, "timings": model.timings, "results": final})
    print(markdown(final))


def _new_stats():
    return {"kl": 0.0, "n": 0, "top1": 0, "nll": 0.0, "nll_base": 0.0, "by_cat": {},
            "chat_match": 0, "chat_total": 0, "chat_first_miss": [], "chat_first_miss_margin": []}


def _accumulate(st, lb, lc, ids, cat):
    p = lb.exp()
    kl = (p * (lb - lc)).sum(-1)  # KL(base || candidate) per position
    t = ids[1:]
    nll = -lc[:-1].gather(-1, t[:, None]).squeeze(-1)
    nllb = -lb[:-1].gather(-1, t[:, None]).squeeze(-1)
    top = (lb.argmax(-1) == lc.argmax(-1))
    st["kl"] += float(kl.sum())
    st["n"] += kl.numel()
    st["top1"] += int(top.sum())
    st["nll"] += float(nll.sum())
    st["nll_base"] += float(nllb.sum())
    c = st["by_cat"].setdefault(cat, {"kl": 0.0, "n": 0, "top1": 0, "nll": 0.0, "nll_base": 0.0, "m": 0})
    c["kl"] += float(kl.sum())
    c["n"] += kl.numel()
    c["top1"] += int(top.sum())
    c["nll"] += float(nll.sum())
    c["nll_base"] += float(nllb.sum())
    c["m"] += nll.numel()


def _finish(st):
    m = st["n"] - (st["n"] // 512)  # NLL positions (each row loses one)
    out = {"kl": st["kl"] / st["n"], "top1": st["top1"] / st["n"], "nll": st["nll"] / m,
           "nll_base": st["nll_base"] / m,
           "by_cat": {k: {"kl": c["kl"] / c["n"], "top1": c["top1"] / c["n"],
                          "dnll": (c["nll"] - c["nll_base"]) / c["m"]} for k, c in st["by_cat"].items()}}
    if st["chat_total"]:
        out["chat_match"] = st["chat_match"] / st["chat_total"]
        out["chat_first_miss"] = st["chat_first_miss"]
        out["chat_first_miss_margin"] = st["chat_first_miss_margin"]
    return out


def markdown(final):
    lines = ["| Candidate | Expert bpw | Text-only GiB | Mean KL | Top-1 agree | dNLL | Chat TF agree | First miss |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, r in final.items():
        s = r["size"]
        lines.append(f"| {name} | {s['experts_bpw']:.2f} | {s['text_only_gib']:.2f} | {r['kl']:.4f} | "
                     f"{100 * r['top1']:.1f}% | {r['nll'] - r['nll_base']:+.4f} | "
                     f"{100 * r.get('chat_match', float('nan')):.1f}% | {r.get('chat_first_miss')} |")
    return "\n".join(lines)


def _save(args, name, obj):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name), "w") as f:
        json.dump(obj, f, indent=1)


def _load(args, name):
    p = os.path.join(args.out, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("sizes", "chat-baseline", "calibrate", "eval"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "build", "nemochonk-study"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--rows", type=int, default=0, help="use only the first N eval rows")
    ap.add_argument("--only", help="comma-separated candidate names (base is always run)")
    ap.add_argument("--results", help="results file name (default results_round{N}.json)")
    ap.add_argument("--round", type=int, default=2, help="candidate set: 1 (MLX-rule rounding) or 2")
    args = ap.parse_args(argv)
    {"sizes": cmd_sizes, "chat-baseline": cmd_chat_baseline, "calibrate": cmd_calibrate,
     "eval": cmd_eval}[args.command](args)


if __name__ == "__main__":
    main()
