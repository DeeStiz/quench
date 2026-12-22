"""The shortlisted DFlash2 proposal head against the whole head.

Usage: python tests/draft_shortlist_test.py [--host build/stage_device.dylib] [--metallib build/stages.metallib]

vocab_project_q6_nax_batch_r7 can score the first 98,304 rows and the last 288
of the 248,320-row head. Every score must equal the whole head's byte for byte.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
from hc_fusion_test import bf16  # noqa: E402
from native_stages import Device  # noqa: E402

VOCAB, SHORT, TAIL, ROWS = 248320, 98304, 288, 7


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    a = p.parse_args()
    d = Device(a.host, a.metallib)
    try:
        rng = np.random.default_rng(98)
        head = [d.upload(rng.integers(0, 2**32, size=(VOCAB, 384), dtype=np.uint32)),
                d.upload(bf16((VOCAB, 32), 0.01)), d.upload(bf16((VOCAB, 32), 0.01))]
        hidden = d.upload(bf16((8, 2048)))
        scored = SHORT + TAIL
        whole, short = d.alloc(ROWS * VOCAB * 2), d.alloc(ROWS * scored * 2)
        d.op("vocab_project_q6_nax_batch_r7", [hidden, *head, whole], [VOCAB, VOCAB, 0], (VOCAB // 32, 1, 1), 256)
        d.op("vocab_project_q6_nax_batch_r7", [hidden, *head, short], [scored, SHORT, VOCAB - scored],
             (scored // 32, 1, 1), 256)
        d.run()
        x, y = d.read(whole, (ROWS, VOCAB), np.uint16), d.read(short, (ROWS, scored), np.uint16)
        if not np.array_equal(np.concatenate([x[:, :SHORT], x[:, -TAIL:]], axis=1), y):
            raise AssertionError("shortlisted scores differ from the whole head's")
        if len(np.unique(y)) < 1000:
            raise AssertionError("the scores are degenerate")
    finally:
        d.close()
    print(f"shortlisted head matched the whole head: {ROWS} rows, {scored} IDs")


if __name__ == "__main__":
    main()
