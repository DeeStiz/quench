"""Fetch local speech graphs. No model code is imported."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from fish_pack import CURL, ranges

REPO = "moonbox-dev/s2-pro-ONNX"
REV = "a7f9414bb417351a11a04b390b44b4dc6295fc27"
FILES = ("int4/tokenizer.json", "int4/embed.onnx", "int4/decoder.onnx",
         "int4/decoder.onnx.data", "int4/fast.onnx", "int4/head.onnx",
         "fp16/codec_dec.onnx", "LICENSE.md", "NOTICE.md")


FAST_REPO = "Supertone/supertonic-2"
FAST_REV = "75e6727618a02f323c720cba9478152d4bc16ca4"
FAST_FILES = ("onnx/duration_predictor.onnx", "onnx/text_encoder.onnx",
              "onnx/vector_estimator.onnx", "onnx/vocoder.onnx",
              "onnx/unicode_indexer.json", "onnx/tts.json",
              "voice_styles/F1.json", "LICENSE")


ASR_REPO = "rhasspy/qwen3-asr-0.6b-onnx-int4-merged"
ASR_REV = "ec5f412eea0d323cd598382c9396a7aaf67149a3"
ASR_FILES = ("config.json", "tokenizer.json", "encoder.int4.onnx", "encoder.int4.onnx.data",
             "decoder_merged.int4.onnx", "decoder_merged.int4.onnx.data", "embed_tokens.bin")


def checksum(meta):
    if "lfs" in meta:
        return hashlib.sha256(), meta["lfs"]["sha256"]
    return hashlib.sha1(f"blob {meta['size']}\0".encode()), meta["blobId"]


def fetch(out, key, meta, repo, rev):
    path = out / Path(key).name
    digest, expected = checksum(meta)
    if path.exists():
        with path.open("rb") as f:
            while chunk := f.read(8 << 20):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Existing file does not match {key}: {path}")
        return
    print("Downloading", key, flush=True)
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{key}"
    with tempfile.NamedTemporaryFile(dir=out, delete_on_close=False) as tmp:
        with ranges(url, meta["size"]) as src:
            while chunk := src.read(8 << 20):
                tmp.write(chunk)
                digest.update(chunk)
        tmp.close()
        if digest.hexdigest() != expected:
            raise ValueError(f"Bad checksum for {key}")
        path.hardlink_to(tmp.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--asr", action="store_true", help="Download Qwen3-ASR 0.6B for local transcription")
    mode.add_argument("--fast", action="store_true", help="Download Supertonic 2 for live English speech")
    args = parser.parse_args()
    out = args.out
    repo, rev, names = ((FAST_REPO, FAST_REV, FAST_FILES) if args.fast else
                        (REPO, REV, FILES))
    if args.asr:
        repo, rev, names = ASR_REPO, ASR_REV, ASR_FILES
    out.mkdir(exist_ok=True, parents=True)
    info = json.loads(subprocess.check_output(CURL + [
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"]))
    files = {entry["rfilename"]: entry for entry in info["siblings"]}
    needed = sum(files[k]["size"] for k in names if not (out / Path(k).name).exists())
    if shutil.disk_usage(out).free < needed + (1 << 30):
        raise OSError("Insufficient free space for voice")
    for key in names:
        fetch(out, key, files[key], repo, rev)


if __name__ == "__main__":
    main()
