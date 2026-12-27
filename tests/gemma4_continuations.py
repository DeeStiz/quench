"""Score Gemma 4 on paired source and documentation continuations. See docs/benchmarks.md."""
import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from affine_oracle import FAR, bf16, cases
from lfm3_oracle import log_softmax

LENGTH = 64
SOURCES = (
    ("docs/server.md", 51),
    ("src/cli.c", 51),
    ("docs/hardware.md", 173),
    ("src/server_queue.c", 173),
    ("docs/google-models.md", 541),
    ("src/step_ops.metal", 541),
    ("docs/memory-planning.md", 1025),
    ("src/graph_cache.c", 1025),
    ("docs/qwen4.md", 1551),
    ("src/json_grammar.c", 1551),
    ("docs/server-api.md", 2137),
    ("src/expert_store.c", 2137),
)



def corpus(model, revision, out):
    from tokenizers import Tokenizer
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    rev = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    start = tokenizer.token_to_id("<bos>")
    if start is None:
        raise ValueError("expected a Gemma tokenizer with <bos>")
    digest = hashlib.sha256()
    result = {}
    for i, (name, n) in enumerate(SOURCES):
        text = git("show", f"{rev}:{name}").decode()
        ids = [start] + tokenizer.encode(text, add_special_tokens=False).ids[:n + LENGTH - 1]
        if len(ids) != n + LENGTH:
            raise ValueError(f"short input: {name}")
        digest.update(np.asarray(ids, "<u4").tobytes())
        result[f"ids{i}"] = np.array(ids[:n])
        result[f"made{i}"] = np.array(ids[n:])
    print("revision", rev, "input SHA-256", digest.hexdigest())
    np.savez(out, **result)


def measures(truth, scores, tokens, rows):
    """One value per position. NLL uses the actual next ID, KL the entire vocabulary."""
    if not np.isfinite(scores).all() or not np.isfinite(truth).all():
        raise ValueError("nonfinite scores")
    p, q = log_softmax(truth), log_softmax(scores)
    kl = (np.exp(p) * (p - q)).sum(-1)
    winner, pick = truth.argmax(-1), scores.argmax(-1)
    order = np.partition(truth, -2, -1)
    clear = order[:, -1] - order[:, -2] > 0.5
    return np.column_stack((-q[np.arange(len(tokens)), tokens], kl, kl > FAR,
                            winner == pick, clear & (winner == rows.argmax(-1)) & (winner != pick),
                            pick == tokens))


def report(label, data):
    nll, kl = data[:, :2].mean(axis=0)
    high, same, lost, hits = data[:, 2:].sum(axis=0).astype(int)
    print(f"{label},{len(data)},{nll:.8f},{kl:.8f},{high},{same},{lost},{hits}")


def judge(saved, ours, exact):
    inputs = list(cases(np.load(saved)))
    if len(inputs) != len(SOURCES):
        raise ValueError("missing continuation")
    scores, truth = np.load(ours), np.load(exact)
    all_scores = {r: [] for r in ("fp32", "rows", "decode")}
    print("source,route,count,nll,kl,above_0.03,top1_fp32,clear_lost,top1_text")
    for i, ids, tokens in inputs:
        name, n = SOURCES[i]
        ref = truth[f"f32{i}"]
        if len(ids) != n or len(tokens) != LENGTH or len(ref) != LENGTH:
            raise ValueError(f"expected {n} input and {LENGTH} output IDs: {name}")
        if min(tokens) < 0 or max(tokens) >= ref.shape[1]:
            raise ValueError(f"invalid continuation ID: {name}")
        rows, decoded = (bf16(scores[f"{r}{i}"].tobytes()).reshape(ref.shape)
                         for r in ("rows", "decode"))
        if not np.array_equal(rows[0], decoded[0]):
            raise ValueError(f"prefill differed: {name}")
        for arm, x in (("fp32", ref), ("rows", rows), ("decode", decoded)):
            data = measures(ref, x, tokens, rows)
            report(f"{name},{arm}", data[1:])
            all_scores[arm].append(data)
    for arm, parts in all_scores.items():
        report(f"first,{arm}", np.stack(parts)[:, 0])
        report(f"all,{arm}", np.concatenate([a[1:] for a in parts]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("corpus")
    make.add_argument("model", type=Path)
    make.add_argument("revision")
    make.add_argument("out", type=Path)
    compare = modes.add_parser("judge")
    compare.add_argument("saved", type=Path)
    compare.add_argument("ours", type=Path)
    compare.add_argument("exact", type=Path)
    args = parser.parse_args()
    if args.mode == "corpus":
        corpus(args.model, args.revision, args.out)
    else:
        judge(args.saved, args.ours, args.exact)
