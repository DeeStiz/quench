"""Check every recorded native layer, final logits, and emitted ID on a fixed prompt."""
import argparse
import json
from pathlib import Path

import numpy as np


def as_float(array):
    if array.dtype != np.uint16:
        raise ValueError("expected BF16 bit patterns")
    return (array.astype(np.uint32) << 16).view(np.float32)


def compare(reference, candidate, native_report):
    ref = json.loads((reference / "reference.json").read_bytes())
    native = json.loads(native_report.read_bytes())
    if ref["input_ids"] != native["input_ids"] or ref["chunk"] != native["chunk"]:
        raise ValueError("inputs or chunk schedule differ")
    count = (len(ref["input_ids"]) + ref["chunk"] - 1) // ref["chunk"] + len(ref["generated_ids"]) - 1
    if native.get("mtp_depth", 0):
        raise ValueError("collect base-only layer traces for comparison")
    names = [f"layer_{i}" for i in range(40)] + ["mixed", "logits"]
    expected_files = {f"step-{i}.npz" for i in range(count)}
    for folder in (reference, candidate):
        if {p.name for p in folder.glob("step-*.npz")} != expected_files:
            raise ValueError(f"incomplete step coverage in {folder}")
    outside = different = observed = 0
    first = None
    for step in range(count):
        name = f"step-{step}.npz"
        with np.load(reference / name) as a, np.load(candidate / name) as b:
            if set(a.files) != set(names) or set(b.files) != set(names):
                raise ValueError(f"incomplete layer coverage in {name}")
            for key in names:
                left, right = as_float(a[key]), as_float(b[key])
                if left.shape != right.shape or not np.isfinite(left).all():
                    raise ValueError(f"invalid reference or incompatible shape in {name} {key}")
                diff = np.abs(left - right)
                failed = ~np.isfinite(right) | (diff > 2**-10 + 2**-7 * np.abs(left))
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
