"""Offline integration contract for OpenCode model discovery."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sync_opencode_images import main, sync, sync_context

models = {
    "vision": {"limit": 42},
    "text": {"capabilities": {"input": ["text", "image"], "tools": True}},
    "elsewhere": {"capabilities": {"input": ["text", "image"]}},
}
config = {"providers": {"quench": {"models": models}, "other": {}}}
catalog = {"data": [
    {"id": "vision", "quench": {"capabilities": ["image_input"]}},
    {"id": "text", "quench": {"capabilities": ["chat"]}},
    {"id": "new", "quench": {"capabilities": ["image_input"]}},
]}
assert sync(config, catalog) == ["vision", "text"]
assert sync(config, catalog) == []
assert models["vision"] == {"limit": 42, "capabilities": {"input": ["text", "image"]}}
assert models["text"]["capabilities"] == {"input": ["text"], "tools": True}
assert models["elsewhere"]["capabilities"]["input"] == ["text", "image"]
assert "new" not in models and not config["providers"]["other"]
with TemporaryDirectory() as folder:
    path = Path(folder) / "opencode.json"
    models["vision"]["capabilities"]["input"] = ["text"]
    path.write_text(json.dumps(config))
    for apply in (False, True):
        args = ["sync", "--config", str(path)] + (["--apply"] if apply else [])
        with patch.object(sys, "argv", args), patch(
                "sync_opencode_images.urlopen", return_value=io.BytesIO(json.dumps(catalog).encode())):
            main()
        saved = json.loads(path.read_text())["providers"]["quench"]["models"]
        assert ("image" in saved["vision"]["capabilities"]["input"]) == apply
        assert saved["vision"]["limit"] == 42
print("OpenCode capability sync passed")

models["vision"]["limit"] = {"context": 65536, "input": 49152, "output": 16384}
catalog["data"][0]["quench"]["architecture"] = "qwen4"
catalog["data"][1]["quench"]["architecture"] = "inkling2"
for capacity in (131072, 65536):
    catalog["data"][0]["context_length"] = capacity
    assert sync_context(config, catalog) == ["vision"]
    assert sync_context(config, catalog) == []
    assert models["vision"]["limit"] == {
        "context": capacity, "input": capacity - 16384, "output": 16384}
catalog["data"][0]["context_length"] = 16384
try:
    sync_context(config, catalog)
except ValueError:
    pass
else:
    raise AssertionError("invalid input budget")
print("OpenCode context sync passed")
