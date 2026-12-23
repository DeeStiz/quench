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
  chat-generate  the base model's greedy continuations of CHAT_CALIB and
                 CHAT_HELDOUT, all prompts decoded together (chat_rows.json)
  save-chat-rows the committed copy, tools/nemochonk_chat_calibration.json
  chat-calibrate router usage of the chat calibration rows (--prompts-only:
                 of their prompts alone)
  mix-usage      text usage plus weighted chat usage, for eval --usage-new
  export-allocation  per-(layer, expert) widths of the KS knapsack as JSON for
                 the converter (tools/nemochonk_alloc_*.json)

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
# texts. rows() warns when a text no longer has the hash recorded here.
# The published results used the text from before the repository's history was
# rewritten for release. Two of these hashes differ from theirs:
# - docs/server.md was 8174661ee52f3fdb. Its row's 512 IDs are the same.
# - The mk/ row was 700f8ff8d8b8319f. One word in its 512 IDs differs.
REPO_REV = "78552febd5d88c0bd43326a360924ea6f253b449"
EXPECTED_SHA = {
    "pydoc topic 'for'+'while'": "5830ea076cc70552",
    "Lib/fractions.py": "26021be3f65366c0",
    "quench docs/memory-planning.md": "75eb2b50c8f72291",
    "quench src/tokenizer.c": "9cb5a1787f9b94e5",
    "synthetic(seed=1)": "dcb14ba4bec920ec",
    "pydoc topic 'class'+'function'": "afecb387d167717d",
    "CPython test/cjkencodings Japanese (utf-8)": "dd49d416607defd6",
    "quench src/delta.metal": "acd2cc3a8d8d798f",
    "quench mk/qwen4.mk+mk/mistral5.mk+mk/media.mk": "8738c6e2f2b609ef",
    "pydoc topic 'if'+'try'": "952bbc7b40a3dd45",
    "Lib/textwrap.py": "b28d4142d06d8b49",
    "quench docs/hardware.md": "887d6c4e7124fc2f",
    "synthetic(seed=2)": "136bbd5e8bf94536",
    "pydoc topic 'with'+'import'": "1cb26962f164296f",
    "Lib/statistics.py": "d2b65e134f51cac5",
    "quench docs/server.md": "edeb3ee634b37ca0",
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
            print(f"warning: {name} text differs from the recorded one "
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


# Chat-format calibration: the model's own continuations of prompts unlike the
# five in CHAT (coding, maths, general, tool calls), at reasoning effort low
# and high. "calib" rows only feed router usage; "heldout" rows only score.
TOOLS = {
    "weather": {"name": "get_weather", "description": "Current weather for a city.",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                    "required": ["city"]}},
    "search": {"name": "web_search", "description": "Search the web and return the top results.",
               "parameters": {"type": "object", "properties": {
                   "query": {"type": "string"}, "count": {"type": "integer"}}, "required": ["query"]}},
    "calendar": {"name": "create_event", "description": "Add an event to the user's calendar.",
                 "parameters": {"type": "object", "properties": {
                     "title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601"},
                     "minutes": {"type": "integer"}}, "required": ["title", "start"]}},
    "files": {"name": "read_file", "description": "Read a file from the user's project.",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                             "required": ["path"]}},
    "sql": {"name": "run_sql", "description": "Run a read-only SQL query on the sales database.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                           "required": ["query"]}},
    "email": {"name": "send_email", "description": "Send an email.",
              "parameters": {"type": "object", "properties": {
                  "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                  "required": ["to", "subject", "body"]}},
}

CHAT_CALIB = [
    # coding
    ("code", None, "Write a C function that checks whether a string is a palindrome, ignoring case."),
    ("code", None, "What does this Python print and why? x = [1, 2, 3]; y = x; y.append(4); print(x)"),
    ("code", None, "Implement binary search in Rust over a sorted slice of i32."),
    ("code", None, "My JavaScript fetch call returns a Promise instead of the data. What am I doing wrong?"),
    ("code", None, "Write a SQL query that returns the three customers with the highest total order value."),
    ("code", None, "Explain the difference between a mutex and a semaphore with a short example in Go."),
    ("code", None, "Refactor this to use a dictionary comprehension: d = {}\nfor k in keys:\n    d[k] = len(k)"),
    ("code", None, "Write a bash one-liner that counts lines in every .c file under src, sorted by size."),
    ("code", None, "How do I avoid a race condition when two goroutines append to the same slice?"),
    ("code", None, "Write a Swift struct for a 2D vector with addition and a dot product."),
    ("code", None, "Why does my C program segfault? int *p; *p = 5; printf(\"%d\", *p);"),
    ("code", None, "Write a Metal compute kernel that adds two float arrays."),
    ("code", None, "Give me a regular expression that matches ISO dates like 2026-12-18."),
    ("code", None, "Write a Python generator that yields Fibonacci numbers forever."),
    ("code", None, "Explain what a closure is in JavaScript with a counter example."),
    ("code", None, "Write a TypeScript type for a function that takes a callback and returns a Promise."),
    ("code", None, "Implement an LRU cache in Python with get and put in O(1)."),
    ("code", None, "What is the time complexity of quicksort in the worst case, and how do you avoid it?"),
    ("code", None, "Write a Makefile rule that rebuilds build/app when any file in src changes."),
    ("code", None, "Convert this loop to use numpy: total = 0\nfor i in range(n):\n    total += a[i] * b[i]"),
    ("code", None, "How do I read a large CSV file in chunks with pandas?"),
    ("code", None, "Write a Kotlin data class for a user with a name, an email and an optional age."),
    ("code", None, "Explain git rebase versus git merge for a feature branch."),
    ("code", None, "Write a C++ RAII wrapper for a FILE pointer."),
    # maths
    ("maths", None, "What is the derivative of x^3 * sin(x)?"),
    ("maths", None, "Solve for x: 3x + 7 = 2x - 5."),
    ("maths", None, "A train travels 180 km in 2.5 hours. What is its average speed in m/s?"),
    ("maths", None, "Is 221 a prime number?"),
    ("maths", None, "What is the sum of the integers from 1 to 250?"),
    ("maths", None, "Integrate 1 / (1 + x^2) from 0 to 1."),
    ("maths", None, "How many ways can 5 people sit in a row if two of them must sit together?"),
    ("maths", None, "What is the probability of rolling at least one six in four rolls of a fair die?"),
    ("maths", None, "Find the eigenvalues of the matrix [[2, 1], [1, 2]]."),
    ("maths", None, "Convert 0.375 to a fraction in lowest terms."),
    ("maths", None, "What is 15% of 840, and what is 840 increased by 15%?"),
    ("maths", None, "Prove that the square root of 2 is irrational."),
    ("maths", None, "If log2(x) = 5, what is x?"),
    ("maths", None, "A rectangle has a perimeter of 36 and an area of 80. What are its sides?"),
    ("maths", None, "What is the greatest common divisor of 462 and 1071?"),
    ("maths", None, "Compute 2^20 and say how many bytes that is in KiB."),
    ("maths", None, "Expand (a + b)^4."),
    ("maths", None, "What is the limit of (1 + 1/n)^n as n goes to infinity?"),
    ("maths", None, "A loan of 10,000 at 5% interest compounded yearly: what is owed after 3 years?"),
    ("maths", None, "Find the area of a triangle with sides 13, 14 and 15."),
    ("maths", None, "How many diagonals does a convex decagon have?"),
    ("maths", None, "Solve the system: x + y = 10, x - y = 4."),
    ("maths", None, "What is the expected value of the maximum of two fair dice?"),
    ("maths", None, "Simplify (x^2 - 9) / (x - 3)."),
    # general
    ("general", None, "Give me three tips for sleeping better."),
    ("general", None, "Summarise the causes of the First World War in a paragraph."),
    ("general", None, "Write a haiku about a lighthouse in winter."),
    ("general", None, "What is the difference between weather and climate?"),
    ("general", None, "How does a refrigerator keep food cold?"),
    ("general", None, "Draft a polite email declining a meeting invitation."),
    ("general", None, "Traduis en anglais : Je voudrais réserver une table pour deux ce soir."),
    ("general", None, "¿Cuál es la capital de Australia y por qué no es Sídney?"),
    ("general", None, "Explain photosynthesis to a ten-year-old."),
    ("general", None, "What should I pack for a three-day hiking trip?"),
    ("general", None, "Why do onions make people cry?"),
    ("general", None, "Recommend a reading order for getting into science fiction."),
    ("general", None, "What are the pros and cons of working from home?"),
    ("general", None, "Write a short product description for a stainless steel water bottle."),
    ("general", None, "How do vaccines train the immune system?"),
    ("general", None, "Was ist der Unterschied zwischen 'seit' und 'seid'?"),
    ("general", None, "Give me a recipe for a simple tomato soup."),
    ("general", None, "Explain how compound interest works with an example."),
    ("general", None, "What happened during the Apollo 13 mission?"),
    ("general", None, "Write a limerick about a cat who learns to code."),
    ("general", None, "How can I improve my public speaking?"),
    ("general", None, "日本の首都はどこですか？簡単に説明してください。"),
    ("general", None, "Compare electric cars and hybrids for someone who drives 20 km a day."),
    ("general", None, "What is the plot of Hamlet in five sentences?"),
    # tool calls
    ("tool", ("weather",), "What's the weather like in Lisbon right now?"),
    ("tool", ("weather", "calendar"), "If it's sunny in Oslo tomorrow, add a picnic at noon to my calendar."),
    ("tool", ("search",), "Find the latest stable release of the Linux kernel."),
    ("tool", ("search", "email"), "Look up today's euro to dollar rate and email it to finance@example.com."),
    ("tool", ("calendar",), "Schedule a 30-minute call with the design team on Monday at 10:00."),
    ("tool", ("files",), "Open src/main.c and tell me what the program does."),
    ("tool", ("sql",), "Which product sold the most units last month?"),
    ("tool", ("sql",), "How many orders were placed in each region in 2025?"),
    ("tool", ("email",), "Email Sam that I'll be ten minutes late to standup."),
    ("tool", ("weather",), "Should I bring an umbrella in Tokyo today?"),
    ("tool", ("search",), "Who won the most recent Tour de France?"),
    ("tool", ("files", "search"), "Read package.json and check whether any dependency has a known vulnerability."),
    ("tool", ("calendar", "email"), "Book a team lunch for Friday at 12:30 and email the team about it."),
    ("tool", ("sql", "email"), "Send me a summary of this week's revenue by product line."),
    ("tool", ("weather",), "Compare the temperature in Paris and Berlin in Fahrenheit."),
    ("tool", ("files",), "What version is set in the README.md of my project?"),
    ("tool", ("search",), "Find three highly rated Italian restaurants near Union Square."),
    ("tool", ("sql",), "List customers who have not ordered anything this year."),
    ("tool", ("calendar",), "Move my dentist appointment to next Thursday at 15:00."),
    ("tool", ("weather", "search"), "Is there a storm warning for Miami this weekend?"),
    ("tool", ("email",), "Write and send a thank-you note to alex@example.com for the interview."),
    ("tool", ("files", "sql"), "Read queries/report.sql and run it."),
    ("tool", ("search",), "What is the population of Iceland?"),
    ("tool", ("calendar", "weather"), "Plan a run for tomorrow morning when it is not raining in London."),
]

CHAT_HELDOUT = [
    ("code", None, "Write a Python function that merges two sorted lists into one sorted list."),
    ("code", None, "What does the static keyword mean on a C function?"),
    ("code", None, "Write a Go HTTP handler that returns the current time as JSON."),
    ("maths", None, "What is 144 divided by 0.12?"),
    ("maths", None, "How many seconds are there in a leap year?"),
    ("maths", None, "Factor x^2 + 5x + 6."),
    ("general", None, "Why is the ocean salty?"),
    ("general", None, "Write two sentences welcoming new members to a chess club."),
    ("general", None, "What is the difference between a virus and a bacterium?"),
    ("tool", ("weather",), "Do I need a coat in Chicago this evening?"),
    ("tool", ("sql",), "What was our best sales day in November?"),
    ("tool", ("calendar", "email"), "Set up a review meeting on Wednesday at 14:00 and tell Priya about it."),
]


def chat_request_ids(tok, text, effort, tools=None):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, Tool
    tl = [Tool(function=Function(**TOOLS[t])) for t in tools] if tools else None
    req = ChatCompletionRequest(messages=[UserMessage(content=text)], tools=tl, reasoning_effort=effort)
    return tok.encode_chat_completion(req).tokens


CHAT_ROWS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nemochonk_chat_calibration.json")


def load_chat_rows(args):
    """chat_rows.json from the study directory, else the committed copy
    (tools/nemochonk_chat_calibration.json, generated IDs only; the prompt IDs
    are re-encoded and checked against the recorded hash)."""
    rows_ = _load(args, "chat_rows.json")
    if rows_ is not None or not os.path.exists(CHAT_ROWS_FILE):
        return rows_
    with open(CHAT_ROWS_FILE) as f:
        saved = json.load(f)
    tok = R.load_tokenizer(args.model)
    for r in saved["rows"]:
        r["prompt_ids"] = chat_request_ids(tok, r["prompt"], r["effort"], r["tools"])
        r["done"] = True
    got = hashlib.sha256(json.dumps([r["prompt_ids"] for r in saved["rows"]]).encode()).hexdigest()
    if got != saved["prompt_ids_sha256"]:
        print(f"warning: prompt IDs differ from the recorded ones ({got})", file=sys.stderr)
    return saved["rows"]


def cmd_save_chat_rows(args):
    """Write the committed copy of chat_rows.json (no prompt IDs)."""
    rows_ = _load(args, "chat_rows.json")
    keep = ("split", "category", "effort", "tools", "prompt", "max_new", "ids")
    out = {"about": "NemoChonk base-model greedy continuations (tools/nemochonk_reference.py, BF16/FP8/MXFP4 "
                    "as stored) of CHAT_CALIB and CHAT_HELDOUT; see docs/nemochonk.md",
           "prompt_ids_sha256": hashlib.sha256(json.dumps([r["prompt_ids"] for r in rows_]).encode()).hexdigest(),
           "rows": [{k: r[k] for k in keep} for r in rows_]}
    text = "{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items() if k != "rows")
    text += ',\n "rows": [\n' + ",\n".join("  " + json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in out["rows"]) + "\n ]\n}\n"
    with open(CHAT_ROWS_FILE, "w") as f:
        f.write(text)
    print(f"{CHAT_ROWS_FILE}: {len(rows_)} rows")


def chat_jobs(calib_new, heldout_new):
    """Calibration prompts alternate effort low/high; held-out ones too."""
    jobs = []
    for split, items, n in (("calib", CHAT_CALIB, calib_new), ("heldout", CHAT_HELDOUT, heldout_new)):
        for i, (cat, tools, text) in enumerate(items):
            jobs.append({"split": split, "category": cat, "effort": ("low", "high")[i % 2],
                         "tools": list(tools) if tools else None, "prompt": text, "max_new": n})
    return jobs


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


def candidates_round2(usage, cfg, ck, usage_new=None):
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
    # extra calibrations: {label: usage}; "c" is text plus chat rows (usage_combined.json)
    for label, un in (usage_new or {}).items():
        bpw = (33.0 - rest_gib) * GiB * 8 / p
        alloc = allocate(un, cfg, bpw, "mean")
        c[f"KS-33m{label}"] = Candidate(f"KS-33m{label}", "q2g128a", "q4c", allocation=alloc)
        c[f"KS-33m{label}/R-q4"] = Candidate(f"KS-33m{label}/R-q4", "q2g128a", "q4", allocation=alloc)
    c["E-q3g128c/R-q4"] = Candidate("E-q3g128c/R-q4", "q3g128c", "q4")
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


def cmd_chat_generate(args):
    """Greedy continuations of CHAT_CALIB and CHAT_HELDOUT with the base model,
    all prompts decoded together (one Variant each, so block and expert reads
    are shared). Resumable: chat_rows.json is rewritten after every step."""
    model = R.Model(args.model, threads=args.threads, verbose=False)
    tok = R.load_tokenizer(args.model)
    head = model.head_weight(R.Policy())
    eos = tok.instruct_tokenizer.tokenizer.eos_id
    rows_ = _load(args, "chat_rows.json")
    if rows_ is None:
        rows_ = chat_jobs(args.calib_new, args.max_new)
        for r in rows_:
            r["prompt_ids"] = chat_request_ids(tok, r["prompt"], r["effort"], r["tools"])
            r["ids"] = []
    live = [r for r in rows_ if not r.get("done")]
    if args.limit:
        live = live[:args.limit]
    vs = []
    for r in live:
        v = R.Variant(f"chat{rows_.index(r)}", R.Policy(), tokens=torch.tensor([r["prompt_ids"] + r["ids"]]))
        vs.append((r, v))
    step = 0
    while vs:
        t0 = time.time()
        hs = model.forward(None, [v for _, v in vs])
        h = torch.cat([x[0, -1:] for x in hs])
        nxt = R.Model.logits(h, head).argmax(-1).tolist()
        keep = []
        for (r, v), t in zip(vs, nxt):
            r["ids"].append(t)
            if t == eos or len(r["ids"]) >= r["max_new"]:
                r["done"] = True
                r["text"] = R.decode(tok, r["ids"])
                v.cache = {}
                continue
            v.tokens = torch.tensor([[t]])
            keep.append((r, v))
        vs = keep
        step += 1
        _save(args, "chat_rows.json", rows_)
        print(f"step {step}: {len(nxt)} rows in {time.time() - t0:.1f}s; {len(vs)} left; "
              f"{json.dumps({k: round(x, 1) for k, x in model.timings.items()})}", flush=True)
    n_new = sum(len(r["ids"]) for r in rows_ if r["split"] == "calib")
    print(f"calibration rows: {n_new} new IDs, "
          f"{sum(len(r['prompt_ids']) + len(r['ids']) for r in rows_ if r['split'] == 'calib')} with prompts")


def cmd_chat_calibrate(args):
    """Router usage over the chat calibration rows (prompt + continuation, one
    unpadded Variant per row). Writes usage_chat.json, its even/odd halves and
    usage_combined.json = usage.json + usage_chat.json (summed weights, so each
    ID counts once whichever set it came from)."""
    model = R.Model(args.model, threads=args.threads)
    model.collect_usage = True
    rows_ = [r for r in load_chat_rows(args) if r["split"] == "calib"]
    if not all(r.get("done") for r in rows_):
        raise SystemExit("chat_rows.json: generation not finished")
    if args.prompts_only:
        # routing is causal, so usage_chat minus this is the continuations' usage
        vs = [R.Variant(f"r{i}", R.Policy(), tokens=torch.tensor([r["prompt_ids"]])) for i, r in enumerate(rows_)]
    else:
        vs = [R.Variant(f"r{i}", R.Policy(), tokens=torch.tensor([r["prompt_ids"] + r["ids"]])) for i, r in enumerate(rows_)]
    model.on_block = lambda b, vv, s: vv.cache.pop(b.index, None)
    model.forward(None, vs)
    def total(sel):
        out = {}
        for v in sel:
            for b, (cnt, w) in v.usage.items():
                o = out.setdefault(str(b), {"count": torch.zeros_like(cnt), "weight": torch.zeros_like(w)})
                o["count"] += cnt
                o["weight"] += w
        return {b: {k: x.tolist() for k, x in d.items()} for b, d in out.items()}
    chat = total(vs)
    if args.prompts_only:
        _save(args, "usage_chat_prompts.json", chat)
        print(f"chat prompts: {sum(len(r['prompt_ids']) for r in rows_)} IDs")
        return
    half = {"a": total(vs[0::2]), "b": total(vs[1::2])}
    text = _load(args, "usage.json")
    comb = {b: {k: [x + y for x, y in zip(text[b][k], chat[b][k])] for k in ("count", "weight")} for b in text}
    _save(args, "usage_chat.json", chat)
    _save(args, "usage_chat_halves.json", half)
    _save(args, "usage_combined.json", comb)
    n = sum(len(r["prompt_ids"]) + len(r["ids"]) for r in rows_)
    print(f"chat calibration: {len(rows_)} rows, {n} IDs; {json.dumps({k: round(x, 1) for k, x in model.timings.items()})}")
    print("chat halves:", json.dumps({k: v for k, v in hot_overlap(half["a"], half["b"]).items() if k != "per_layer"}))
    print("text vs chat:", json.dumps({k: v for k, v in hot_overlap(text, chat).items() if k != "per_layer"}))


def mixed_usage(args):
    """usage.json + chat_weight x usage_chat.json (minus usage_chat_prompts.json
    with --no-prompts: the continuations alone, exact because routing is causal)."""
    if args.chat_weight is None:
        raise SystemExit("--chat-weight is required (0 for the text calibration alone)")
    text = _need(args, "usage.json", "calibrate")
    if not args.chat_weight:
        return text
    chat = _need(args, "usage_chat.json", "chat-calibrate")
    prom = _need(args, "usage_chat_prompts.json", "chat-calibrate --prompts-only") if args.no_prompts else None
    out = {}
    for b in text:
        out[b] = {}
        for k in ("count", "weight"):
            ch = chat[b][k] if prom is None else [x - y for x, y in zip(chat[b][k], prom[b][k])]
            out[b][k] = [x + args.chat_weight * max(y, 0.0) for x, y in zip(text[b][k], ch)]
    return out


def cmd_mix_usage(args):
    _save(args, args.save, mixed_usage(args))
    print(f"{args.save}: text + {args.chat_weight:g} x chat{' continuations' if args.no_prompts else ''}")


def cmd_export_allocation(args):
    """Write the per-(layer, expert) widths of the mean-smoothed knapsack at
    --budget GiB (text-only, R-q4 rest) for the converter. The usage is
    rebuilt from its parts (mixed_usage), so the provenance is exact."""
    if not args.recipe or not args.export:
        raise SystemExit("export-allocation needs --recipe and --export (and --chat-weight/--no-prompts for the mix)")
    ck = R.Checkpoint(args.model)
    cfg = R.Config.from_checkpoint(ck)
    usage = mixed_usage(args)
    usage_sha = hashlib.sha256(json.dumps(usage, sort_keys=True).encode()).hexdigest()
    probe = Candidate("x", "q2g128a", "q4")
    sz = sizes(ck, cfg, {"x": probe})
    p = sz["_params"]["experts"]
    rest_gib = sz["x"]["text_only_gib"] - sz["x"]["experts_gib"]
    bpw = (args.budget - rest_gib) * GiB * 8 / p
    alloc = allocate(usage, cfg, bpw, "mean")
    cand = Candidate("KS", "q2g128a", "q4", allocation=alloc)
    got = sizes(ck, cfg, {"KS": cand})["KS"]
    bits = {f: int(f[1]) for f, _, _ in LADDER}
    moe = [b for b in cfg.blocks if b.ffn == "moe"]
    calib = {"text_ids": 8192, "text_rows": "nemochonk_quant_study.py sources()['calibration'], 16 rows of 512",
             "text_rows_sha256_16": [m["sha256_16"] for m in (_load(args, "calibration_rows.json") or [])]}
    if args.chat_weight:
        rows_ = [r for r in load_chat_rows(args) if r["split"] == "calib"]
        calib.update({
            "chat_weight": args.chat_weight,
            "chat_part": "generated continuations only" if args.no_prompts else "prompts and generated continuations",
            "chat_rows": len(rows_), "chat_prompt_ids": sum(len(r["prompt_ids"]) for r in rows_),
            "chat_generated_ids": sum(len(r["ids"]) for r in rows_),
            "chat_rows_file": "tools/nemochonk_chat_calibration.json",
            "chat_ids_sha256": hashlib.sha256(json.dumps([r["prompt_ids"] + r["ids"] for r in rows_]).encode()).hexdigest(),
        })
    calib["usage_sha256"] = usage_sha
    doc = {
        "format": "nemochonk-expert-allocation/1",
        "recipe": args.recipe,
        "checkpoint": os.path.basename(os.path.normpath(os.path.expanduser(args.model))),
        "budget_text_only_gib": args.budget,
        "text_only_gib": round(got["text_only_gib"], 4),
        "experts_bpw": round(got["experts_bpw"], 4),
        "rungs": {str(bits[f]): {"format": f, "bits_per_weight": b, "relative_mse": m} for f, b, m in LADDER},
        "rung_formats": {"q2g128a": "affine 2-bit, g128, BF16 scale and free bias, low and high ends shrunk independently",
                         "q3g128c": "affine 3-bit, g128, BF16 scale and free bias, symmetric clip search 1.0-0.6",
                         "q4g128c": "affine 4-bit, g128, BF16 scale and free bias, symmetric clip search 1.0-0.6"},
        "rest": "q4g64 MLX rule (GDP, attention, shared, dense, latent, indexer matrices, embedding); "
                "q8g64 router, decay, beta, indexer weights; q6g64 head",
        "allocation": "greedy knapsack on usage x relative-MSE drop per added bit; usage is each expert's summed "
                      "routing weight plus its layer's mean (smoothing 'mean')",
        "calibration": calib,
        "counts": {f: sum(1 for v in alloc.values() if v == f) for f, _, _ in LADDER},
        "layers": [{"block": b.index, "layer": b.ffn_at, "bits": [bits[alloc[(b.index, e)]] for e in range(cfg.n_experts)]}
                   for b in moe],
    }
    text = json.dumps({k: v for k, v in doc.items() if k != "layers"}, indent=1)[:-2]
    text += ',\n "layers": [\n' + ",\n".join("  " + json.dumps(L, separators=(",", ":")) for L in doc["layers"]) + "\n ]\n}\n"
    with open(args.export, "w") as f:
        f.write(text)
    print(f"{args.export}: {doc['counts']} {doc['experts_bpw']} bpw {doc['text_only_gib']} GiB "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")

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
    usage_new = {}
    for i, spec in enumerate((args.usage_new or "").split(",")):
        if spec:
            label, _, fname = spec.rpartition("=")
            usage_new[label or "c"] = _load(args, fname)
    cands = candidates(usage, model.cfg) if args.round == 1 else candidates_round2(usage, model.cfg, model.ck, usage_new)
    if args.only:
        keep = set(args.only.split(","))
        cands = {k: v for k, v in cands.items() if k in keep or k == "base"}
    ids, meta = rows(tok, "eval")
    if args.rows:
        ids, meta = ids[:args.rows], meta[:args.rows]
    chat = [dict(c, set="chat") for c in chat or []]
    if args.heldout:
        chat += [dict(r, set="heldout") for r in load_chat_rows(args) if r["split"] == "heldout"]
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
                    lpb = torch.log_softmax(R.Model.logits(hb, base_head), -1)
                    top2 = lpb.topk(2, dim=-1).values
                    margin = (top2[:, 0] - top2[:, 1]).tolist()
                    for out_name, src in users:
                        hc = hidden[src + "#chat"][i, P - 1:P - 1 + n]
                        lc = R.Model.logits(hc, head)
                        pred = lc.argmax(-1)
                        ok = (pred == torch.tensor(c["ids"])).tolist()
                        st = results[out_name]
                        kl = float((lpb.exp() * (lpb - torch.log_softmax(lc, -1))).sum(-1).sum())
                        s2 = st["sets"].setdefault(c["set"], {"match": 0, "total": 0, "kl": 0.0, "first_miss": [], "rows": []})
                        s2["rows"].append({"category": c.get("category"), "effort": c.get("effort", "low"),
                                           "match": sum(ok), "ids": len(ok), "kl": kl})
                        s2["match"] += sum(ok)
                        s2["total"] += len(ok)
                        s2["kl"] += kl
                        s2["first_miss"].append(ok.index(False) if False in ok else len(ok))
                        if c["set"] != "chat":
                            continue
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
            "chat_match": 0, "chat_total": 0, "chat_first_miss": [], "chat_first_miss_margin": [], "sets": {}}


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
    out["chat_sets"] = {k: {"match": s["match"] / s["total"], "ids": s["total"], "kl": s["kl"] / s["total"],
                            "first_miss": s["first_miss"], "rows": s["rows"]} for k, s in st["sets"].items()}
    return out


def markdown(final):
    lines = ["| Candidate | Expert bpw | Text-only GiB | Mean KL | Top-1 agree | dNLL | Chat TF agree | First miss | Chat KL | Held-out agree | Held-out KL |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for name, r in final.items():
        s = r["size"]
        cs = r.get("chat_sets", {})
        lines.append(f"| {name} | {s['experts_bpw']:.2f} | {s['text_only_gib']:.2f} | {r['kl']:.4f} | "
                     f"{100 * r['top1']:.1f}% | {r['nll'] - r['nll_base']:+.4f} | "
                     f"{100 * r.get('chat_match', float('nan')):.1f}% | {r.get('chat_first_miss')} | "
                     f"{cs.get('chat', {}).get('kl', float('nan')):.4f} | "
                     f"{100 * cs.get('heldout', {}).get('match', float('nan')):.1f}% | "
                     f"{cs.get('heldout', {}).get('kl', float('nan')):.4f} |")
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


def _need(args, name, producer):
    """_load, but a missing file is an error naming the command that writes it."""
    data = _load(args, name)
    if data is None:
        raise SystemExit(f"{os.path.join(args.out, name)} is missing: run {producer} first")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("sizes", "chat-baseline", "calibrate", "eval", "chat-generate", "chat-calibrate", "export-allocation", "mix-usage", "save-chat-rows"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "build", "nemochonk-study"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--calib-new", type=int, default=64, help="chat-generate: new IDs per calibration prompt")
    ap.add_argument("--usage-new", help="eval: usage file for the KS-33mc candidates (e.g. usage_combined.json)")
    ap.add_argument("--prompts-only", action="store_true", help="chat-calibrate: usage of the prompts alone")
    ap.add_argument("--chat-weight", type=float, help="mix-usage, export-allocation (required): weight of the chat usage, 0 for text only")
    ap.add_argument("--no-prompts", action="store_true", help="mix-usage: drop the chat prompts' usage")
    ap.add_argument("--save", help="mix-usage: output usage file name")
    ap.add_argument("--budget", type=float, default=33.0, help="export-allocation: text-only GiB")
    ap.add_argument("--recipe", help="export-allocation: recipe name recorded in the file")
    ap.add_argument("--export", help="export-allocation: output JSON path")
    ap.add_argument("--heldout", action="store_true", help="eval: also score the held-out rows of chat_rows.json")
    ap.add_argument("--limit", type=int, default=0, help="chat-generate: decode only the first N unfinished rows")
    ap.add_argument("--rows", type=int, default=0, help="use only the first N eval rows")
    ap.add_argument("--only", help="comma-separated candidate names (base is always run)")
    ap.add_argument("--results", help="results file name (default results_round{N}.json)")
    ap.add_argument("--round", type=int, default=2, help="candidate set: 1 (MLX-rule rounding) or 2")
    args = ap.parse_args(argv)
    {"sizes": cmd_sizes, "chat-baseline": cmd_chat_baseline, "calibrate": cmd_calibrate,
     "eval": cmd_eval, "chat-generate": cmd_chat_generate, "chat-calibrate": cmd_chat_calibrate,
     "export-allocation": cmd_export_allocation, "mix-usage": cmd_mix_usage,
     "save-chat-rows": cmd_save_chat_rows}[args.command](args)


if __name__ == "__main__":
    main()
