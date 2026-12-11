import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

cli, model = sys.argv[1], Path(sys.argv[2]).resolve()
parts = {"lm": "model", "lm/loop": "weights", "drafter": "model", "dit": "weights",
         "decoder": "weights"}


def header(path):
    # Unbuffered: read only the prefix and the JSON, never read ahead into weights.
    with path.open("rb", buffering=0) as f:
        length, = struct.unpack("<Q", f.read(8))
        assert 0 < length < 100_000_000
        return json.loads(f.read(length)), path.stat().st_size - length - 8


def call(path):
    return subprocess.run([cli, str(path)], capture_output=True, text=True)


real = call(model)
assert real.returncode == 0, real.stderr
expected = {}
for part, file in parts.items():
    h, payload = header(model / part / (file + ".safetensors"))
    h.pop("__metadata__", None)
    expected[part] = {"tensors": len(h), "payload_bytes": payload}
actual = json.loads(real.stdout)
assert actual == expected, (actual, expected)

with tempfile.TemporaryDirectory(prefix="ace-manifest-") as tmp:
    root = Path(tmp)
    shutil.copyfile(model / "config.json", root / "config.json")
    for part, file in parts.items():
        d = root / part
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model / part / "config.json", d / "config.json")
        name = file + ".safetensors"
        if part != "dit":
            (d / name).symlink_to(model / part / name)
    dst = root / "dit/weights.safetensors"
    original, payload = header(model / "dit/weights.safetensors")
    key = "model.flow_head.weight"

    def write(doc, extra=0):
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        with dst.open("wb", buffering=0) as f:
            f.write(struct.pack("<Q", len(text)))
            f.write(text)
            f.truncate(8 + len(text) + payload + extra)  # sparse, never copy weights

    def reject(reason):
        result = call(root)
        assert result.returncode == 1 and reason in result.stderr, (reason, result)

    write(original)
    assert json.loads(call(root).stdout) == expected  # absence of payload content is intentional
    write({**original, key: {**original[key], "shape": [2048, 128]}})
    reject("shape")
    write({**original, key: {**original[key], "dtype": "F16"}})
    reject("dtype")
    start, end = original[key]["data_offsets"]
    write({**original, key: {**original[key], "data_offsets": [start + 1, end + 1]}})
    reject("gap or overlap")
    changed = original.copy()
    del changed[key]
    write(changed)
    reject("missing tensor")
    write({**original, "unrecognized.weight": original[key]})
    reject("unknown tensor")
    write(original, extra=1)
    reject("trailing")
    write(original)
    config = root / "dit/config.json"
    changed = json.loads(config.read_text())
    changed["tower"]["hidden_size"] += 1
    config.write_text(json.dumps(changed))
    reject("shape")
print(f"manifest: {sum(x['tensors'] for x in actual.values())} tensors across 5 components; 7 rejected mutations")
print(real.stdout.strip())
