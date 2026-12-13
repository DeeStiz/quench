"""Judge a run's accuracy against pinned oMLX by the noise BF16 itself produces.

Usage: python tools/check_accuracy.py REFERENCE CANDIDATE [--floor OTHER...] [--slack 2]

Each argument is a boundaries directory with its report: tools/forward_reference.py
writes reference.json inside it; save the tests/reference/reference_generate.py report as
report.json inside it or as DIR.json beside it. The runs must share the input
IDs; chunk schedules may differ.

A near-tie can make the runs pick different tokens, after which their histories
differ. Run the candidate and the noise run with --force-ids set to the
reference's generated IDs: each decode step is then fed the reference's token,
every position stays comparable, and each run still records its own greedy pick.

Summation order changes BF16 roundings, and one changed rounding spreads through
the layers that follow, so per-value tolerances fail on long runs that are
accurate. This check compares what matters instead, at every generated
position whose history the runs share:

- logits: KL divergence of the candidate's distribution from the reference's,
  the largest logit difference, and whether the greedy token agrees;
- one-row decode steps: each layer boundary's relative L2 error.

With --floor, each OTHER is another pinned oMLX run of the same request with a
different chunk size. A verdict requires complete, equal-length histories for
the candidate and every noise run. Without a floor, a shared prefix can
still be inspected. MLX picks different kernels for different row counts, so
REFERENCE against OTHER measures the rounding noise of an accurate BF16 engine.
The noise is the largest of each measure over the OTHER runs: a near-tie that
rounding pushes over moves KL by far more than any other position, and one run
may miss it where another does not. Give several (three or more). The candidate
passes when its KL, logit and layer errors stay within SLACK times that noise
and every greedy disagreement falls where the reference's top two logits are
closer than the noise's largest logit difference. Without --floor it reports
the measures only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LAYERS = [f"layer_{i}" for i in range(40)] + ["mixed"]


def as_float(array):
    if array.dtype != np.uint16:
        raise ValueError("expected BF16 bit patterns")
    return (array.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def load_report(folder):
    for path in (folder / "reference.json", folder / "report.json", folder.with_name(folder.name + ".json")):
        if path.exists():
            report = json.loads(path.read_bytes())
            if not isinstance(report, dict):
                raise ValueError(f"{path}: expected a trace report")
            if report.get("mtp_depth", 0):
                raise ValueError(f"{folder}: collect base-only traces")
            return report
    raise ValueError(f"no reference.json or report.json in {folder}, and no {folder.name}.json beside it")


def log_softmax(logits):
    shifted = logits - logits.max()
    return shifted - np.log(np.exp(shifted).sum())


def position_step(report, position):
    """Step whose last row produced generated ID `position`."""
    rows = report.get("prefill_rows")
    chunks = len(rows) if rows is not None else -(-len(report["input_ids"]) // report["chunk"])
    return chunks - 1 + position


def validate_schedule(report):
    for key in ("input_ids", "generated_ids", "forced_ids"):
        ids = report.get(key, [])
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError(f"invalid {key}")
    n = len(report["input_ids"])
    width = report["chunk"]
    if not n or type(width) is not int or width < 1:
        raise ValueError("expected a nonempty prompt and a positive chunk size")
    rows = report.get("prefill_rows")
    if rows is not None and (
        not isinstance(rows, list)
        or any(type(v) is not int or not 0 < v <= width for v in rows)
        or sum(rows) != n
    ):
        raise ValueError("invalid prefill row schedule")
    count = len(report["generated_ids"])
    if not count or ("forced_ids" in report and len(report["forced_ids"]) < count - 1):
        raise ValueError("expected a generated ID and enough forced IDs for every decode step")


def read_logits(trace, position):
    values = as_float(trace["logits"])
    if (values.ndim != 2 or values.shape[0] != 1 or values.shape[1] < 2
            or not np.isfinite(values).all()):
        raise ValueError(f"invalid logits at position {position}")
    return values[0]


def greedy_id(logits, token, position):
    if token >= len(logits) or logits[token] != logits.max():
        raise ValueError(f"reported greedy ID disagrees with logits at position {position}")
    return token


def compare(reference, candidate):
    ref, cand = load_report(reference), load_report(candidate)
    validate_schedule(ref)
    validate_schedule(cand)
    if ref["input_ids"] != cand["input_ids"]:
        raise ValueError("input IDs differ")
    a, b = ref["generated_ids"], cand["generated_ids"]
    # Decode step k is fed the forced ID k-1 when present, else the run's own pick.
    fed_a, fed_b = ref.get("forced_ids", a), cand.get("forced_ids", b)
    positions = []
    for k in range(min(len(a), len(b))):
        # Position k's logits follow the prompt and the IDs fed before it.
        if k and fed_a[k - 1] != fed_b[k - 1]:
            break
        with np.load(reference / f"step-{position_step(ref, k)}.npz") as x, \
                np.load(candidate / f"step-{position_step(cand, k)}.npz") as y:
            left, right = read_logits(x, k), read_logits(y, k)
            if left.shape != right.shape:
                raise ValueError(f"logit shapes differ at position {k}")
            lp, lq = log_softmax(left), log_softmax(right)
            runner_up, winner = np.partition(left, -2)[-2:]
            entry = dict(position=k, kl=float(np.sum(np.exp(lp) * (lp - lq))),
                         logit_diff=float(np.abs(left - right).max()),
                         agree=greedy_id(left, a[k], k) == greedy_id(right, b[k], k),
                         margin=float(winner - runner_up))
            # A one-row decode step compares like for like at every layer.
            if k:
                errors = {}
                for name in LAYERS:
                    u, v = as_float(x[name]), as_float(y[name])
                    if (u.shape != v.shape or u.shape[:2] != (1, 1) or u.ndim != 3 or not u.size
                            or not np.isfinite(u).all() or not np.isfinite(v).all()):
                        raise ValueError(f"invalid {name} at decode position {k}")
                    u, v = u.ravel(), v.ravel()
                    errors[name] = float(np.linalg.norm(u - v) / max(np.linalg.norm(u), 1e-30))
                worst = max(errors, key=errors.get)
                entry.update(layer_error=errors[worst], layer=worst)
        positions.append(entry)
    layer = [p for p in positions if "layer_error" in p]
    worst_layer = max(layer, key=lambda p: p["layer_error"]) if layer else None
    return dict(
        positions=len(positions), generated=[len(a), len(b)],
        ids_equal=a == b,
        first_divergence=next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None),
        greedy_flips=[dict(position=p["position"], margin=p["margin"]) for p in positions if not p["agree"]],
        max_kl=max(p["kl"] for p in positions), mean_kl=float(np.mean([p["kl"] for p in positions])),
        max_logit_diff=max(p["logit_diff"] for p in positions),
        max_layer_error=worst_layer and worst_layer["layer_error"],
        worst_layer=worst_layer and dict(position=worst_layer["position"], layer=worst_layer["layer"]),
    )


def check_coverage(run):
    if run["generated"] != [run["positions"]] * 2:
        raise ValueError("incomplete comparison. Match output lengths and "
                         "use --force-ids for a shared history.")


def noise_envelope(runs):
    """Largest of each measure over the noise runs (None where no run has one)."""
    for run in runs:
        check_coverage(run)

    def largest(key):
        values = [run[key] for run in runs if run[key] is not None]
        return max(values) if values else None
    return {key: largest(key) for key in ("max_kl", "mean_kl", "max_logit_diff", "max_layer_error")}


def judge(result, floor, slack):
    if not np.isfinite(slack) or slack < 0:
        raise ValueError("slack must be finite and nonnegative")
    check_coverage(result)
    if "generated" in floor:
        check_coverage(floor)
    failures = []
    for key in ("max_kl", "max_logit_diff", "max_layer_error"):
        if result[key] is not None and floor[key] is not None and result[key] > slack * floor[key]:
            failures.append(f"{key} {result[key]:.3g} exceeds {slack} x noise {floor[key]:.3g}")
    for flip in result["greedy_flips"]:
        if flip["margin"] > floor["max_logit_diff"]:
            failures.append(f"greedy token differs at position {flip['position']} with margin "
                            f"{flip['margin']:.3g} above the noise's largest logit difference")
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--floor", type=Path, nargs="+", metavar="OTHER",
                   help="pinned oMLX runs of the same request with other chunk sizes")
    p.add_argument("--slack", type=float, default=2.0)
    a = p.parse_args()
    try:
        result = compare(a.reference, a.candidate)
        if a.floor:
            check_coverage(result)
            runs = [compare(a.reference, other) for other in a.floor]
            noise = noise_envelope(runs)
            result["failures"] = judge(result, noise, a.slack)
            result["passed"] = not result["failures"]
            keys = ("positions", "max_kl", "mean_kl", "max_logit_diff",
                    "max_layer_error", "first_divergence")
            result["noise"] = dict(noise, runs=[{k: run[k] for k in keys} | {"run": str(other)}
                                                for run, other in zip(runs, a.floor)])
    except (ValueError, OSError, KeyError) as error:
        p.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
