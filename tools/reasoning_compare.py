"""Compare two reasoning_bench.py runs task by task.

    python3.15 tools/reasoning_compare.py BEFORE AFTER

Each file is a results JSON (OUTPUT.results.json) or the JSONL rows. Tasks pair
by (case, effort). The report lists tasks whose verdict flipped, an exact
two-sided McNemar (binomial) p-value on the discordant pairs, tasks whose
verdict held while the final reply changed, and tasks that cannot be paired
(missing, errored, generated from a different prompt, or sent with different
settings such as --strict-format, seed, temperature or output limit). Exit status is 0 for
a completed report, 2 for unreadable input.
"""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path


def load(path):
    text = Path(path).read_text()
    try:
        doc = json.loads(text)
    except ValueError:
        doc = None
    rows = doc["rows"] if isinstance(doc, dict) and "rows" in doc else \
        [json.loads(line) for line in text.splitlines() if line.strip()]
    out = {}
    for row in rows:
        effort = row.get("effort")
        if effort is None and row.get("turns"):  # rows written before efforts were recorded
            effort = row["turns"][0]["request"].get("reasoning_effort")
        out[(row["case"], effort)] = row
    return out


def mcnemar_exact(b, c):
    """Two-sided exact binomial test of b against c discordant pairs at p = 1/2."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def min_one_way(n, alpha=0.05):
    """Smallest majority among n discordant pairs that reaches p < alpha (None if none)."""
    for k in range(n // 2, -1, -1):
        if mcnemar_exact(k, n - k) < alpha:
            return n - k
    return None


def strip(v):
    """Drop transient fields before hashing a reply."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items()
                if k not in ("id", "tool_call_id", "created", "cached_tokens", "system_fingerprint")}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def request_diff(x, y):
    """Top-level fields that differ between the first requests of two rows, ignoring
    the model name. The first request holds the prompt and every run setting
    (system message, seed, temperature, top-p, top-k, effort, max_tokens, stop)."""
    def first(row):
        turns = row.get("turns") or []
        return strip(turns[0].get("request")) if turns and turns[0].get("request") else None
    a, b = first(x), first(y)
    if a is None or b is None:
        return []
    return sorted(k for k in set(a) | set(b) if k != "model" and a.get(k) != b.get(k))


def reply_hash(row):
    msgs = [strip(t["response"]["choices"][0]["message"]) for t in row.get("turns", [])]
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()


def compare(a, b):
    both = [k for k in a if k in b]
    report = dict(only_a=sorted(k for k in a if k not in b), only_b=sorted(k for k in b if k not in a),
                  prompt_changed=[], settings_changed=[], errors=[], regressed=[], improved=[],
                  same_verdict_changed=[],
                  pairs=0, passed_a=0, passed_b=0, categories={})
    for key in both:
        x, y = a[key], b[key]
        if x.get("fingerprint") and y.get("fingerprint") and x["fingerprint"] != y["fingerprint"]:
            report["prompt_changed"].append(key)
            continue
        if diff := request_diff(x, y):
            report["settings_changed"].append((key, diff))
            continue
        if "error" in x or "error" in y:
            report["errors"].append((key, x.get("error"), y.get("error")))
            continue
        report["pairs"] += 1
        report["passed_a"] += bool(x["passed"])
        report["passed_b"] += bool(y["passed"])
        cat = report["categories"].setdefault(x.get("category", "legacy"), [0, 0, 0])
        cat[0] += 1
        cat[1] += bool(x["passed"])
        cat[2] += bool(y["passed"])
        if x["passed"] and not y["passed"]:
            report["regressed"].append((key, y.get("reason", "")))
        elif y["passed"] and not x["passed"]:
            report["improved"].append((key, x.get("reason", "")))
        elif reply_hash(x) != reply_hash(y):
            report["same_verdict_changed"].append(key)
    report["p"] = mcnemar_exact(len(report["regressed"]), len(report["improved"]))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    args = p.parse_args(argv)
    try:
        a, b = load(args.before), load(args.after)
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot read input: {e}")
        return 2
    r = compare(a, b)
    if args.json:
        print(json.dumps(r, default=list))
        return 0
    name = lambda k: f"{k[0]} ({k[1]})"
    print(f"paired tasks {r['pairs']}: before passed {r['passed_a']}, after passed {r['passed_b']}")
    for cat, (n, x, y) in sorted(r["categories"].items()):
        print(f"  {cat:16} {x:3} -> {y:3} of {n}")
    print(f"pass -> fail: {len(r['regressed'])}")
    for k, why in r["regressed"]:
        print(f"  {name(k)}: {why}")
    print(f"fail -> pass: {len(r['improved'])}")
    for k, why in r["improved"]:
        print(f"  {name(k)} (was: {why})")
    n = len(r["regressed"]) + len(r["improved"])
    need = min_one_way(n)
    print(f"exact McNemar two-sided p = {r['p']:.4g} on {n} discordant pairs"
          + (f" (p < 0.05 needs a {need}-{n - need} split or wider)" if need else
             " (no split of so few pairs reaches p < 0.05; at least 6 one-way flips are needed)"))
    print(f"same verdict, different reply: {len(r['same_verdict_changed'])}")
    for k in r["same_verdict_changed"]:
        print(f"  {name(k)}")
    for label, keys in (("only in before", r["only_a"]), ("only in after", r["only_b"]),
                        ("prompt changed (excluded)", r["prompt_changed"])):
        if keys:
            print(f"{label}: " + ", ".join(name(k) for k in keys))
    for k, diff in r["settings_changed"]:
        print(f"request changed (excluded) {name(k)}: {', '.join(diff)}")
    for k, ea, eb in r["errors"]:
        print(f"error (excluded) {name(k)}: before {ea or 'ok'}; after {eb or 'ok'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
