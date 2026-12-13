"""Check every recorded native layer, final logits, and emitted ID on a fixed prompt."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_accuracy import LAYERS, greedy_id, validate_schedule
else:
    from check_accuracy import LAYERS, greedy_id, validate_schedule


def as_float(array):
    if array.dtype != np.uint16:
        raise ValueError("expected BF16 bit patterns")
    return (array.astype(np.uint32) << 16).view(np.float32)


def schedule(report):
    validate_schedule(report)
    if report.get("mtp_depth", 0):
        raise ValueError("collect base-only layer traces for comparison")
    if report.get("prefill_rows") is not None:
        return report["prefill_rows"]
    full, tail = divmod(len(report["input_ids"]), report["chunk"])
    return [report["chunk"]] * full + ([tail] if tail else [])


def compare(reference, candidate, native_report):
    ref = json.loads((reference / "reference.json").read_bytes())
    native = json.loads(native_report.read_bytes())
    rows = schedule(ref)
    if (rows != schedule(native) or ref["chunk"] != native["chunk"]
            or ref["input_ids"] != native["input_ids"]):
        raise ValueError("inputs or chunk schedule differ")
    outputs = len(ref["generated_ids"])
    if outputs != len(native["generated_ids"]):
        raise ValueError("output lengths differ")
    # The last generated ID is never fed back into the model.
    if (ref.get("forced_ids", ref["generated_ids"])[:outputs - 1]
            != native.get("forced_ids", native["generated_ids"])[:outputs - 1]):
        raise ValueError("different decode histories. Repeat with matching --force-ids")
    steps = rows + [1] * (outputs - 1)
    count = len(steps)
    names = LAYERS + ["logits"]
    expected_files = {f"step-{i}.npz" for i in range(count)}
    for folder in (reference, candidate):
        if {p.name for p in folder.glob("step-*.npz")} != expected_files:
            raise ValueError(f"incomplete step coverage in {folder}")
    outside = different = observed = 0
    first = None
    for step, size in enumerate(steps):
        name = f"step-{step}.npz"
        position = step - len(rows) + 1
        with np.load(reference / name) as a, np.load(candidate / name) as b:
            if set(a.files) != set(names) or set(b.files) != set(names):
                raise ValueError(f"incomplete layer coverage in {name}")
            for key in names:
                left, right = as_float(a[key]), as_float(b[key])
                expected = ((1, 248320) if key == "logits"
                            else (1, size, 2048 if key == "mixed" else 8192))
                if left.shape != expected or right.shape != expected:
                    raise ValueError(f"unexpected shape in {name} {key}, expected {expected}")
                if not np.isfinite(left).all() or not np.isfinite(right).all():
                    raise ValueError(f"nonfinite values in {name} {key}")
                if key == "logits" and position >= 0:
                    greedy_id(left[0], ref["generated_ids"][position], position)
                    greedy_id(right[0], native["generated_ids"][position], position)
                diff = np.abs(left - right)
                failed = diff > 2**-10 + 2**-7 * np.abs(left)
                n = int(np.count_nonzero(failed))
                different += int(np.count_nonzero(left != right))
                observed += left.size
                outside += n
                if n and first is None:
                    first = dict(step=step, tensor=key, outside=n)
    same_ids = native["generated_ids"] == ref["generated_ids"]
    return dict(passed=same_ids and outside == 0, steps=count, values=observed,
                outside=outside, different=different, first_mismatch=first, greedy_ids_equal=same_ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("native_boundaries", type=Path)
    p.add_argument("native_report", type=Path)
    a = p.parse_args()
    result = compare(a.reference, a.native_boundaries, a.native_report)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
