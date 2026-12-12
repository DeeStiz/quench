"""Sync existing OpenCode Quench model inputs from the local server catalog."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def sync(config, catalog):
    supported = {entry["id"]: "image_input" in entry["quench"]["capabilities"]
                 for entry in catalog["data"]}
    if not supported:
        raise ValueError("Quench returned an empty model catalog")
    changed = []
    for name, model in config["providers"]["quench"]["models"].items():
        if name not in supported:
            continue
        caps = model.get("capabilities", {})
        inputs = caps.get("input", ["text"])
        if not isinstance(inputs, list):
            raise ValueError(f"Invalid input capabilities for {name}")
        if ("image" in inputs) != supported[name]:
            model.setdefault("capabilities", {})["input"] = (
                [*inputs, "image"] if supported[name] else
                [item for item in inputs if item != "image"] or ["text"])
            changed.append(name)
    return changed


def sync_context(config, catalog):
    """Use the server's per-model context, preserving the configured output budget."""
    models = config["providers"]["quench"]["models"]
    changed = []
    for entry in catalog["data"]:
        name = entry["id"]
        if name not in models or entry["quench"]["architecture"] != "qwen4":
            continue
        limit = models[name]["limit"]
        capacity, output = entry["context_length"], limit["output"]
        if type(capacity) is not int or type(output) is not int or not 0 < output < capacity:
            raise ValueError(f"Invalid context budget for {name}")
        if limit.get("context") != capacity or limit.get("input") != capacity - output:
            limit.update(context=capacity, input=capacity - output)
            changed.append(name)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path.home() / ".config/opencode/opencode.json")
    parser.add_argument("--apply", action="store_true", help="write changes atomically")
    parser.add_argument("--context", action="store_true",
                        help="sync Qwen4 context limits only, preserving output tokens")
    args = parser.parse_args()
    path = args.config.resolve(strict=True)
    original = path.read_bytes()
    config = json.loads(original)
    with urlopen("http://127.0.0.1:8090/v1/models", timeout=10) as response:
        changed = (sync_context if args.context else sync)(config, json.load(response))
    for name in changed:
        model = config["providers"]["quench"]["models"][name]
        print(name, model["limit"] if args.context else model["capabilities"]["input"])
    if changed and args.apply:
        with NamedTemporaryFile("w", dir=path.parent, delete_on_close=False) as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.close()
            if path.read_bytes() != original:
                raise RuntimeError("Config changed during sync")
            os.replace(f.name, path)


if __name__ == "__main__":
    main()
