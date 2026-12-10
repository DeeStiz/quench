"""Model copied-draft limit policies on real Codex sessions (CPU, bounded).

Usage: python tools/copy_model.py MODEL SESSIONS CACHE_DIR  (latest SESSIONS rollouts
under ~/.codex/sessions/2026/12; CACHE_DIR holds tokenized sessions, keep it out of
the repository). About 50 s and 0.75 GiB for 60 sessions.

Tokenizes each session once (cached as .npy). For each policy, one pass per
session keeps the copy index (gram 8 -> latest end) incrementally; assistant
outputs (messages, tool-call inputs) are decoded block by block and every other
segment is appended as context. Copy rule as decode_loop.c (>= 2 IDs unless
room is smaller, 2 rejected copies pause 8 blocks). A non-copy block is depth-2
MTP with per-draft acceptance P1, P2 (2.21 IDs a block). Costs (ms, measured
Dec 10): copy block of r rows 11.4 + 2.05 (r - 3); MTP block 12.2.
Rows past 8 extrapolate the per-row cost (no kernels exist for them).
"""
import glob, json, os, random, re, resource, sys, time
import numpy as np

MODEL, N, CACHE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(CACHE, exist_ok=True)
GRAM, P1, P2, CM = 8, 0.75, 0.61, 12.2
HIST_CAP = 300_000

def cost(rows): return 11.4 + 2.05 * (rows - 3)

_enc = None
def enc():
    global _enc
    if _enc is None:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        src = open(MODEL + "/tokenization_qwen4.py").read()
        pat = eval("(" + re.search(r"pat_str = \(([\s\S]*?)\n    \)", src).group(1) + "\n)")
        _enc = tiktoken.Encoding("q4", pat_str=pat if isinstance(pat, str) else "".join(pat),
                                 mergeable_ranks=load_tiktoken_bpe(MODEL + "/tiktoken.model"), special_tokens={})
    return _enc

def load(path):
    key = os.path.join(CACHE, os.path.basename(path) + ".npz")
    if os.path.exists(key):
        z = np.load(key); return z["ids"], z["seg"], z["out"]
    ids, seg, out = [], [], []
    for line in open(path):
        j = json.loads(line)
        if j.get("type") != "response_item": continue
        p = j["payload"]; t = p.get("type")
        if t == "message":
            text = "".join(c.get("text", "") for c in p.get("content", []) if isinstance(c, dict)); o = p.get("role") == "assistant"
        elif t in ("function_call", "custom_tool_call"):
            text = p.get("arguments") or p.get("input") or ""; o = True
        elif t in ("function_call_output", "custom_tool_call_output"):
            x = p.get("output"); text = x if isinstance(x, str) else json.dumps(x); o = False
        else: continue
        tk = enc().encode(text, disallowed_special=())
        if tk: ids.append(tk); seg.append(len(tk)); out.append(o)
    a = np.array([x for t in ids for x in t], dtype=np.uint32)
    np.savez(key, ids=a, seg=np.array(seg, dtype=np.int64), out=np.array(out, dtype=bool))
    return a, np.array(seg), np.array(out)

def run(ids, seg, out, policy, tot):
    rng = random.Random(1)
    toks, latest = [], {}
    def add(x):
        toks.append(x)
        if len(toks) > GRAM:
            e = len(toks) - 2
            latest[hash(tuple(toks[e + 1 - GRAM:e + 1]))] = e
    pos = 0
    for n_seg, o in zip(seg.tolist(), out.tolist()):
        piece = ids[pos:pos + n_seg].tolist(); pos += n_seg
        if len(toks) > HIST_CAP:        # bound memory: keep the recent window
            keep = toks[-HIST_CAP // 2:]; toks.clear(); latest.clear()
            for x in keep: add(x)
        if not o:
            for x in piece: add(x)
            continue
        add(piece[0]); n = 1; pause = misses = 0; full_last = False
        tot["tokens"] += len(piece)
        while n < len(piece):
            remaining = len(piece) - n
            prop = []
            if policy and not pause and len(toks) > GRAM:
                f = latest.get(hash(tuple(toks[-GRAM:])))
                if f is not None and toks[f + 1 - GRAM:f + 1] == toks[-GRAM:]:
                    lim = policy[1] if full_last else policy[0]
                    room = min(lim, remaining)
                    prop = toks[f + 1:min(f + 1 + room, len(toks))]
                    if len(prop) < 2 and len(prop) < room: prop = []
            elif pause:
                pause -= 1
            if prop:
                a = 0
                while a < len(prop) and prop[a] == piece[n + a]: a += 1
                gain = min(a + 1, remaining)
                tot["copy_blocks"] += 1; tot["copy_tokens"] += gain; tot["ms"] += cost(len(prop) + 1)
                tot["full"] += a == len(prop)
                if a == 0:
                    misses += 1
                    if misses >= 2: pause, misses = 8, 0
                else: misses = 0
                full_last = a == len(prop)
            else:
                a = 1 if rng.random() < P1 else 0
                if a and rng.random() < P2: a = 2
                gain = min(a + 1, remaining)
                tot["mtp_blocks"] += 1; tot["ms"] += CM
                full_last = False
            for x in piece[n:n + gain]: add(x)
            n += gain

files = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/2026/12/*/*.jsonl")))[-N:]
policies = {"none": None, "4": (4, 4), "5": (5, 5), "6": (6, 6), "7": (7, 7), "8": (8, 8), "10": (10, 10), "15": (15, 15),
            "5->7": (5, 7), "7->10": (7, 10), "7->15": (7, 15), "4->15": (4, 15)}
t0 = time.time()
data = [load(f) for f in files]
print(f"loaded {len(files)} sessions, {sum(len(d[0]) for d in data)/1e6:.1f}M IDs, {time.time()-t0:.0f} s", flush=True)
base = None
for name, pol in policies.items():
    tot = dict(tokens=0, copy_blocks=0, copy_tokens=0, mtp_blocks=0, ms=0.0, full=0)
    for d in data: run(*d, pol, tot)
    rate = tot["tokens"] / tot["ms"] * 1e3
    base = base or rate
    print(f"{name:6s} {rate:6.1f} tok/s ({100*(rate/base-1):+5.1f}%)  copy share {100*tot['copy_tokens']/tot['tokens']:4.1f}%  "
          f"copy blocks {tot['copy_blocks']}  full {tot['full']}  output {tot['tokens']}  "
          f"[{time.time()-t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB]", flush=True)
