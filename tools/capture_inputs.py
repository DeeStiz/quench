"""Capture offline reference inputs for the installed TokenAI oQ4 checkpoint."""

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

# These pins cover every checkpoint file used to construct the reference tokenizer.
PINS = {
    "config.json": "ceec6164f00a5817c3aa120c408bfbb42af26552eaeef853206939fb97d79766",
    "model.safetensors.index.json": "39da622cc8b059fd947c574cedde7a3c9b825eb5378ff15cc75e1cb7c976de14",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
}


def shard_identity(path):
    with path.open("rb", buffering=0) as stream:
        if sys.platform == "darwin":
            fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
    if (before.st_ino, before.st_dev, before.st_size, before.st_mtime_ns) != (
        after.st_ino, after.st_dev, after.st_size, after.st_mtime_ns
    ):
        raise ValueError(f"shard changed during capture: {path}")
    return {"bytes": before.st_size, "sha256": digest}


def prompt_fixtures(tokenizer):
    question = {"role": "user", "content": "Which city is the capital of Japan?"}
    multi = [question, {"role": "assistant", "content": "Tokyo."},
            {"role": "user", "content": "Write its name in Japanese."}]
    tool = {"type": "function", "function": {"name": "read_sensor",
            "description": "Read an aquarium sensor.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]}}}
    call = {"id": "call_1", "type": "function", "function": {
        "name": "read_sensor", "arguments": '{"name":"temperature"}'}}
    followup = [{"role": "user", "content": "Read the aquarium temperature."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "25 °C"}]
    plain = "Café 水槽\n"
    fixtures = {"plain": {"text": plain, "token_ids": tokenizer.encode(plain)}}
    for name, messages, tools, client_effort in (
        ("short_default", [question], None, None),
        ("short_disabled", [question], None, "none"),
        ("multi_turn", multi, None, None),
        ("tool_followup", followup, [tool], "none"),
    ):
        options = {"add_generation_prompt": True, "tools": tools}
        if client_effort == "none":
            options["reasoning_effort"] = "off"
        fixtures[name] = {
            "messages": messages, "client_reasoning_effort": client_effort,
            "encoder_options": options,
            "rendered": tokenizer.apply_chat_template(messages, tokenize=False, **options),
            "token_ids": tokenizer.apply_chat_template(messages, tokenize=True, **options),
        }
    return fixtures


def capture(model):
    # Import only copies of the verified publisher modules. No Hub code resolution.
    with TemporaryDirectory() as temp:
        package = Path(temp) / "qwen4_pinned_reference"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, expected in PINS.items():
            data = (model / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"checkpoint fingerprint mismatch: {name}")
            (package / name).write_bytes(data)
        sys.path.insert(0, temp)
        try:
            module = importlib.import_module("qwen4_pinned_reference.tokenization_qwen4")
            tokenizer = module.Qwen4Tokenizer.from_pretrained(package, local_files_only=True)
            fixtures = prompt_fixtures(tokenizer)
        finally:
            sys.path.remove(temp)
        index = json.loads((package / "model.safetensors.index.json").read_bytes())
    shards = {name: shard_identity(model / name) for name in sorted(set(index["weight_map"].values()))}
    return {"schema_version": 1, "checkpoint": "TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp",
            "reference_target": {"repository": "jundot/omlx", "tag": "v0.8.6rc1",
                                 "commit": "9f86abb63f5c23066933cc9a96e0f35e4b3c40c7"},
            "metadata_sha256": PINS, "shards": shards,
            "tokenizer_dependencies": {k: version(k) for k in ("transformers", "tiktoken", "tokenizers")},
            "python": sys.version.split()[0], "fixtures": fixtures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = args.checkpoint.resolve()
    output = args.output.resolve()
    if output == model or model in output.parents:
        parser.error("choose an output outside the source checkpoint")
    result = capture(model)
    with TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / "inputs.json"
        pending.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(pending, output)


if __name__ == "__main__":
    main()
