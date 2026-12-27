"""Compare packed independent histories to a separate forward pass per prompt."""
from pathlib import Path
import sys
import tempfile

from muse_glimmer_reference_test import TC, build
import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from glimmer_batch import Batch, advance, choices, groups
from muse_glimmer_reference import ShardReader, forward


def check():
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(96 << 20)
    items = [dict(ids=[3, 320, 9, 123, 8]), dict(ids=[4, 88, 123, 8, 9, 22, 31, 4023]),
             dict(ids=[7, 6, 2]), dict(ids=[2]), dict(ids=[16447, 30, 3, 320, 9, 123, 8])]
    labels = [0, 4, 103, 16440, 13002]
    for fmt in ("dense", "packed", "affine"):
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), fmt)
            reader = ShardReader(tmp)
            scores = np.stack([forward(reader, dict(text_config=TC), item["ids"],
                                       dtype=mx.float32)[0][0, labels] for item in items])
            for size in (8, 17, 24):
                batches = [Batch(group, TC["sliding_window"]) for group in groups(items, size)]
                for batch in batches:
                    batch.embed(reader, TC)
                for i in range(TC["num_hidden_layers"]):
                    advance(batches, reader, TC, i)
                got = choices(batches, reader, TC, labels)
                np.testing.assert_allclose(got, scores, rtol=0, atol=2e-5)
            print(fmt, len(items), "independent histories")


if __name__ == "__main__":
    check()
