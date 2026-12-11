"""Isolated GPU test with a pinned 65,536-ID tool prompt JSON array."""
import json
from pathlib import Path
import sys

from prefix_reuse_test import Engine

model, dflash, path = sys.argv[1:]
ids = json.loads(Path(path).read_bytes())
assert len(ids) == 65536
ids *= 2
e = Engine("build/stream_cli", model, "build/stages.metallib", 131200, 2048,
           dflash=dflash, kv_cache="nvfp4")
try:
    # Disable stops to exercise the full output budget at the new ceiling.
    request = dict(ids=ids, max_tokens=129, reuse=True, stops=[])
    first = e.send(request)
    assert first["generated"] == 129 and first["reused"] == 0, first
    retry = e.send(request)
    assert retry["source"] == 3 and retry["reused"] == len(ids), retry
    assert retry["out"] == first["out"], retry
    print("131072 prompt IDs, 129 outputs matched on exact retry", first["out"][:32])
finally:
    e.close()
