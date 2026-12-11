"""ACE decoder manifest checks (CPU only: JSON headers, no Metal, no payloads).

Usage: python tests/audio_ace_manifest_test.py build/audio.dylib WORK_DIR [REAL_DECODER_DIR]

WORK_DIR comes from tests/audio_ace_reference.py (synthetic decoders w4, w8).
ace_decoder_check accepts them and, when given, the real checkpoint's
decoder/ (config.json and the weights.safetensors header only), and rejects
a missing, extra, reshaped or non-F32 tensor and a bad config.
"""

import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    lib = ct.CDLL(sys.argv[1])
    lib.ace_decoder_check.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t]
    work = Path(sys.argv[2])
    error = ct.create_string_buffer(512)

    def check(path):
        status = lib.ace_decoder_check(str(path).encode(), error, len(error))
        return status, error.value.decode()

    for name in ("w4", "w8"):
        status, message = check(work / name)
        assert status == 0, (name, message)
    checked = ["synthetic w4", "synthetic w8"]
    if len(sys.argv) > 3:
        status, message = check(sys.argv[3])
        assert status == 0, message
        checked.append(f"real {sys.argv[3]}")

    base = load_file(str(work / "w4" / "weights.safetensors"))
    tmp = Path(tempfile.mkdtemp(prefix="ace-manifest-", dir=os.environ.get("TMPDIR")))
    shutil.copy(work / "w4" / "config.json", tmp / "config.json")
    broken = {
        "missing tensor decoder_stream.3.conv1.bias": lambda w: w.pop("decoder_stream.3.conv1.bias"),
        "unexpected tensor extra.weight": lambda w: w.__setitem__("extra.weight", np.zeros(3, np.float32)),
        "output_conv.weight: dimension 3 is 5, expected 4":
            lambda w: w.__setitem__("output_conv.weight", np.zeros((2, 7, 7, 5), np.float32)),
        "decoder_stream.4.transposed_conv.weight: dimension 2 is 4, expected 8":
            lambda w: w.__setitem__("decoder_stream.4.transposed_conv.weight", np.zeros((8, 3, 4, 8), np.float32)),
        "pre_split_block.act.alpha: expected F32":
            lambda w: w.__setitem__("pre_split_block.act.alpha", np.zeros(8, np.float16)),
    }
    for expect, damage in broken.items():
        weights = dict(base)
        damage(weights)
        save_file(weights, str(tmp / "weights.safetensors"))
        status, message = check(tmp)
        assert status != 0 and message.startswith(expect), (expect, message)
    save_file(base, str(tmp / "weights.safetensors"))
    assert check(tmp)[0] == 0
    config = json.loads((tmp / "config.json").read_text())
    for key, value, expect in (("fft_size", 2048, "config.json: fft_size"),
                               ("chunk_overlap", 128, "config.json: chunk_overlap"),
                               ("samples_per_latent", 1000, "config.json: samples_per_latent"),
                               ("width", 0, "config.json: width")):
        (tmp / "config.json").write_text(json.dumps({**config, key: value}))
        status, message = check(tmp)
        assert status != 0 and message.startswith(expect), (key, message)
    print(f"manifest: accepted {', '.join(checked)}; rejected {len(broken)} damaged tensor sets and 4 bad configs")


if __name__ == "__main__":
    main()
