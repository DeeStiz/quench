"""Read-only weight views retain a shard mapping and its canonical file offsets."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from checkpoint_weights import Weights, file_extent


class WeightsTest(unittest.TestCase):
    def test_many_tensor_views_share_one_descriptor_and_preserve_slices(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            index, header = {}, {}
            count = 320
            expected = np.arange(count * 8, dtype="<u4").reshape(count, 2, 4)
            for i in range(count):
                name = f"layer.{i}.weight"
                index[name] = "shard"
                header[name] = dict(shape=[2, 4], dtype="U32", data_offsets=[32*i, 32*(i+1)])
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            metadata = json.dumps(header).encode()
            base = 8 + len(metadata)
            blob = model / "actual-blob"
            blob.write_bytes(len(metadata).to_bytes(8, "little") + metadata + expected.tobytes())
            (model / "shard").symlink_to(blob)

            weights = Weights(model)
            weights.share_views()
            before = len(os.listdir("/dev/fd"))
            for i, name in enumerate(index):
                tensor = weights.tensor(name)
                self.assertIs(tensor, weights.tensor(name))
                self.assertFalse(tensor.flags.writeable)
                np.testing.assert_array_equal(tensor, expected[i])
                begin = base + 32*i
                self.assertEqual(tensor.offset, begin)
                self.assertEqual(file_extent(tensor[1:]), (str(blob.resolve()), begin + 16, 16))
                self.assertEqual(tensor[1:].offset, begin)
            self.assertLessEqual(len(os.listdir("/dev/fd")) - before, 1)
            ref = weakref.ref(weights)
            del tensor, weights
            self.assertIsNone(ref())
            self.assertEqual(len(os.listdir("/dev/fd")), before)


if __name__ == "__main__":
    unittest.main()
