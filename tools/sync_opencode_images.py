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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path.home() / ".config/opencode/opencode.json")
    parser.add_argument("--apply", action="store_true", help="write changes atomically")
    args = parser.parse_args()
    path = args.config.resolve(strict=True)
    original = path.read_bytes()
    config = json.loads(original)
    with urlopen("http://127.0.0.1:8090/v1/models", timeout=10) as response:
        changed = sync(config, json.load(response))
    for name in changed:
        print(name, config["providers"]["quench"]["models"][name]["capabilities"]["input"])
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
