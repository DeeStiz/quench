"""Run a counting continuation across a prefill boundary on published EXL3 models.

Pass one model directory per invocation under the exclusive GPU guard. With
--drafts, test the standard Qwen4 MTP settings or Qwen3.5 copied drafts.
--dry-run only checks the inputs.
"""
import argparse
import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--drafts", action="store_true")
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    assert config["quantization_config"]["quant_method"] == "exl3"
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    text = ", ".join(map(str, range(1, 20))) + ", "
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    full = tokenizer.encode(text + "20, 21, 22, 23", add_special_tokens=False).ids
    assert full[:len(prompt)] == prompt
    expected = full[len(prompt):]
    assert len(expected) > 8 and len(full) < 128
    options = dict(model=str(args.model), metallib="build/stages.metallib", capacity=2048,
                   chunk=128, kv_cache="bf16", prefill="bf16", plain=not args.drafts,
                   copy_gram=8 if args.drafts else 0)
    batch = dict(ids=prompt, max_tokens=len(expected), measure=True)
    # A single row between the two chunks exercises both saved n-gram IDs.
    split = dict(batch, splits=[32, 33])
    commands = [{"open": options}, batch, split, {"close": True}]
    assert Path("build/stream_cli").is_file() and Path(options["metallib"]).is_file()
    if args.dry_run:
        print(args.model.name, len(prompt), "prompt IDs, expected", expected)
        return
    lines = "".join(json.dumps(command) + "\n" for command in commands)
    result = subprocess.run(["build/stream_cli"], input=lines, text=True, stdout=subprocess.PIPE,
                            check=True)
    opened, whole, parts, closed = map(json.loads, result.stdout.splitlines())
    if not opened["opened"] or not closed["closed"]:
        raise SystemExit(result.stdout)
    for reply, chunks in ((whole, 1), (parts, 3)):
        if reply.get("chunks") != chunks or reply.get("out") != expected or reply["reused"]:
            raise SystemExit(f"expected {chunks} chunks and {expected}, got {reply}")
        if args.drafts and config["model_type"] == "qwen4_moe" and not reply["proposed"]:
            raise SystemExit(f"expected MTP proposals, got {reply}")
    print(args.model.name, "drafts" if args.drafts else "plain", expected,
          "matched both prefills, proposals", whole["proposed"], "accepted", whole["accepted"])


if __name__ == "__main__":
    main()
