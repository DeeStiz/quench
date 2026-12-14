"""Fetch only the official Klein 4B components used by quench-image."""
import argparse
import json
from pathlib import Path
import subprocess

from fish_voice_pack import CURL, fetch

REPO = "black-forest-labs/FLUX.2-klein-4B"
REV = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
FILES = ("LICENSE.md", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
         "text_encoder/config.json", "transformer/config.json", "vae/config.json",
         "vae/diffusion_pytorch_model.safetensors", "text_encoder/model-00001-of-00002.safetensors",
         "text_encoder/model-00002-of-00002.safetensors",
         "transformer/diffusion_pytorch_model.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    info = json.loads(subprocess.check_output(CURL + [
        f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"]))
    if info["sha"] != REV:
        raise ValueError("Unexpected model revision")
    meta = {item["rfilename"]: item for item in info["siblings"]}
    for key in FILES:
        target = (out / key).parent
        target.mkdir(exist_ok=True, parents=True)
        fetch(target, key, meta[key], REPO, REV)


if __name__ == "__main__":
    main()
