"""Score the logits of one recorded replay against another's.

  python tools/logit_score.py REFERENCE.jsonl CANDIDATE.jsonl... [--model DIR]

Each argument is the output of tools/glimmer_replay.py --follow-output --dump DIR.
All runs must have consumed the same prompts and recorded IDs, so every position
compares the same history. Over the whole vocabulary it reports

  perplexity  exp of the mean negative log probability of the recorded IDs;
  delta       candidate minus reference in nats per ID, with a 95% interval from
              resampling blocks of 64 neighbouring positions;
  kl          KL(reference || candidate) in nats: mean, median, 99th percentile, max;
  top, draws  positions where the best ID or the seeded draw changed.

With --model, Glimmer's reasoning, tool calls and answers are scored apart.
Only totals are printed. Needs numpy (and tokenizers with --model).
"""
import argparse
import json
from pathlib import Path

START, MESSAGE, ENDS = "<|start|>", "<|message|>", ("<|eom|>", "<|eot|>", "<|end_of_text|>")
BLOCK, ROWS = 64, 32


def labels(ids, special, decode):
    """Name each ID of one Glimmer reply: header, reasoning, answer, progress or tool."""
    names, header, kind = [], [], None
    for i in ids:
        name = special.get(i)
        if name == MESSAGE:
            to = decode(header).split("to=")[-1].strip()
            kind = {"self": "reasoning", "user": "answer", "commentary": "progress"}.get(to, "tool")
            names.append("header")
            continue
        if name:  # a start or end token closes the part
            header, kind = [], None
        elif kind is None:
            header.append(i)
        names.append(kind or "header")
    return names


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    heads, turns = [r for r in rows if "sha256" in r], [r for r in rows if "out" in r]
    if not turns or len(heads) != len(turns) or not all(r.get("dump") for r in turns):
        raise SystemExit(f"{path}: expected a finished replay with --dump")
    return heads, turns


def same_path(a, b):
    keys = "sha256", "output_sha256", "sampling"
    return [[h.get(k) for k in keys] for h in a[0]] == [[h.get(k) for k in keys] for h in b[0]] \
        and [r["reused"] for r in a[1]] == [r["reused"] for r in b[1]]


def score(np, files, ids):
    """Per position: both negative log probabilities, the KL and whether the top ID moved."""
    out = np.empty((len(ids), 4))
    for at in range(0, len(ids), ROWS):
        want = np.asarray(ids[at:at + ROWS])
        logs = []
        for f in files:
            x = (np.asarray(f[at:at + ROWS], np.uint32) << 16).view(np.float32).astype(np.float64)
            x -= x.max(-1, keepdims=True)
            logs.append(x - np.log(np.exp(x).sum(-1, keepdims=True)))
        p, q = logs
        row = np.arange(len(want))
        out[at:at + ROWS] = np.stack([-p[row, want], -q[row, want], (np.exp(p) * (p - q)).sum(-1),
                                      p.argmax(-1) != q.argmax(-1)], -1)
    return out


def interval(np, delta):
    """95% interval of the mean, resampling blocks because neighbours are not independent."""
    blocks = [delta[i:i + BLOCK] for i in range(0, len(delta), BLOCK)]
    total, size = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    pick = np.random.default_rng(0).integers(0, len(blocks), (4000, len(blocks)))
    return np.percentile(total[pick].sum(-1) / size[pick].sum(-1), [2.5, 97.5]).tolist()


def summary(np, s, drawn):
    ref, new, kl = s[:, 0], s[:, 1], s[:, 2]
    return dict(ids=len(s), perplexity=[round(float(np.exp(x.mean())), 6) for x in (ref, new)],
                delta=round(float((new - ref).mean()), 6),
                delta_95=[round(x, 6) for x in interval(np, new - ref)],
                kl=[round(float(x), 6) for x in (kl.mean(), np.median(kl), np.percentile(kl, 99), kl.max())],
                top=int(s[:, 3].sum()), draws=int(sum(drawn)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    import numpy as np
    ref = read(args.reference)
    names = None
    if args.model:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        special = {t.token_to_id(n): n for n in (START, MESSAGE, *ENDS)}
        names = np.array([n for r in ref[1] for n in labels(
            r["out"], special, lambda ids: t.decode(ids, skip_special_tokens=False))])
    for path in args.candidates:
        new = read(path)
        if not same_path(ref, new):
            parser.error(f"{path} did not follow the reference's prompts, IDs and reuse")
        s = np.concatenate([score(np, [np.memmap(r["dump"], np.uint16, "r").reshape(len(x["out"]), -1)
                                       for r in (x, y)], x["out"]) for x, y in zip(ref[1], new[1])])
        drawn = np.array([v[0] != w[0] for x, y in zip(ref[1], new[1])
                          for v, w in zip(x["steps"], y["steps"], strict=True)])
        report = {"candidate": Path(path).stem, "all": summary(np, s, drawn)}
        for kind in sorted(set(names.tolist())) if names is not None else ():
            report[kind] = summary(np, s[names == kind], drawn[names == kind])
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
