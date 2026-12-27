"""Compare single-token ARC-Challenge choices on Glimmer's text path.

Read a local validation parquet. The tool never downloads or executes model
or dataset code. Dry-run the tokenizer for every checkpoint before Metal.
Use the mode and sampling protocol in docs/evaluation.md for comparisons.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import struct
import subprocess
from tempfile import TemporaryDirectory

SHA256 = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"
IDS_SHA256 = "2ece44a2ce8ada3e5d7cf8521c88e470b8283f48c86d16bedcc7587d7c649b55"
LETTERS = "ABCDE"


def encode(binary, model, texts):
    data = "".join(json.dumps(dict(text=s, special=False)) + "\n" for s in texts)
    proc = subprocess.run([binary, model], input=data, text=True, check=True, stdout=subprocess.PIPE)
    return list(map(json.loads, proc.stdout.splitlines()))


def prepare(table, binary, model):
    import duckdb
    if hashlib.sha256(table.read_bytes()).hexdigest() != SHA256:
        raise ValueError("wrong ARC-Challenge validation split")
    with duckdb.connect(config={"threads": 1, "autoinstall_known_extensions": False}) as db:
        records = db.read_parquet(str(table)).fetchall()
    if len(records) != 299 or len({r[0] for r in records}) != len(records):
        raise ValueError("expected 299 distinct questions")
    labels = [" " + letter for letter in LETTERS]
    questions = []
    items = []
    for key, query, options, correct in records:
        choices = options["text"]
        n = len(choices)
        if not 3 <= n <= len(LETTERS) or len(options["label"]) != n:
            raise ValueError("unsupported options")
        # Normalize numeric labels. Leave the original order intact.
        parts = [query, *(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices)),
                 "The correct answer is"]
        questions.append("\n".join(parts))
        items.append(dict(key=key, n=n, correct=options["label"].index(correct)))
    ids = encode(binary, model, labels + questions + [questions[0] + s for s in labels])
    tokens = ids[:len(labels)]
    if (len(ids) != len(records) + 10 or any(len(x) != 1 for x in tokens)
            or len(set(x[0] for x in tokens)) != 5):
        raise ValueError("expected five one-token labels")
    for t, full in zip(tokens, ids[-5:], strict=True):
        if ids[5] + t != full:
            raise ValueError("label merges with preceding prompt")
    for q, seq in zip(items, ids[5:-5], strict=True):
        if not seq or min(seq) < 0 or max(seq) >= 200000:
            raise ValueError("unexpected special token in question")
        q["ids"] = [200000, *seq]
    data = dict(labels=[t[0] for t in tokens], items=items)
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != IDS_SHA256:
        raise ValueError("unexpected token IDs or question order")
    return data


def select(row, labels):
    """Read the label logits directly from one complete little-endian BF16 row."""
    if len(row) != 202048 * 2:
        raise ValueError("missing or partial Glimmer logit row")
    return [struct.unpack_from("<f", b"\0\0" + row[i * 2:i * 2 + 2])[0] for i in labels]


def engine(model, build, data):
    from competitive_bench import isolated
    from glimmer_replay import call
    isolated()
    config = dict(model=str(model), metallib=str(build / "stages.metallib"),
                  capacity=8192, chunk=512, park=0, park_bytes=0,
                  prefill="bf16", kv_cache="bf16", copy_gram=0, plain=True)
    rows = []
    with TemporaryDirectory(dir=build) as scratch, subprocess.Popen(
        [build / "stream_cli"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        opened = call(proc, {"open": config})
        if not opened.get("opened") or opened.get("prefill") != "bf16":
            raise ValueError("expected a Glimmer session with BF16 prefill")
        path = Path(scratch) / "logits.bf16"
        for item in data["items"]:
            q = dict(ids=item["ids"], max_tokens=1, row_file=str(path), reuse=False)
            r = call(proc, q)
            if r["generated"] != 1 or r["reused"] or r["proposed"] or r["accepted"]:
                raise ValueError("expected one fresh, plain draw per question")
            rows.append(select(path.read_bytes(), data["labels"]))
            path.unlink()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("stream_cli failed")
    isolated()
    return rows


def predict(questions, scores):
    choices, ties = [], []
    for item, row in zip(questions, scores, strict=True):
        if len(row) != 5 or any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
            raise ValueError("expected five finite scores")
        values = row[:item["n"]]
        best = max(values)
        choices.append(values.index(best))
        ties.append(values.count(best) > 1)
    return choices, ties


def summary(questions, scores, reference=None):
    answers, ties = predict(questions, scores)
    correct = [a == q["correct"] for a, q in zip(answers, questions, strict=True)]
    result = dict(questions=len(answers), correct=sum(correct), ties=sum(ties),
                  choices_sha256=hashlib.sha256(bytes(answers)).hexdigest())
    if reference is not None:
        base, _ = predict(questions, reference)
        won = lost = 0
        for ok, b, q in zip(correct, base, questions, strict=True):
            won += ok and b != q["correct"]
            lost += not ok and b == q["correct"]
        result.update(same=sum(a == b for a, b in zip(answers, base, strict=True)),
                      gained=won, lost=lost)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "cpu", "metal"))
    parser.add_argument("validation", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--save", type=Path, help="save scores to a new file")
    parser.add_argument("--against", type=Path, help="scores from a reference run")
    args = parser.parse_args()
    data = prepare(args.validation, args.build / "tokenizer_cli", args.model)
    questions = data["items"]
    reference = None
    if args.against:
        saved = json.loads(args.against.read_bytes())
        if saved["inputs"] != IDS_SHA256:
            raise ValueError("reference from another run")
        reference = saved["scores"]
        predict(questions, reference)
    if args.mode == "dry":
        print(len(questions), "questions,", sum(len(q["ids"]) for q in questions), "IDs", IDS_SHA256)
        return
    if args.mode == "cpu":
        from glimmer_batch import cpu_scores
        scores = cpu_scores(args.model, data)
    else:
        scores = engine(args.model, args.build, data)
    result = summary(questions, scores, reference)
    if args.save:
        with args.save.open("x") as f:
            json.dump(dict(inputs=IDS_SHA256, scores=scores), f)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
