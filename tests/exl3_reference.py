"""Real ExLlamaV3 oracle, run separately on a CUDA or ROCm machine.

  python tests/exl3_reference.py MODEL request.json NEW_DIR [--dry-run]

Only this script, the request from exl3_compare.py and the identical checkpoint
are needed. Use ExLlamaV3 v1.7.6 (ae654789ee8e6d836c6f9ff9f9fec0200454c850),
a matching PyTorch build and one visible GPU. The dry run only reads inputs.
The cached loop follows upstream examples/generation_loop.py. One pass runs
freely, the other consumes Quench's IDs so even divergent logits have the
same history. Neither pass stops at EOS or samples.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

VERSION = "1.7.6"
# Upstream's rectangular cached mode. The ExLlamaV3 attention dispatcher
# selects its own Triton kernels or a fallback without the flash-attn package.
ATTN_MODE = "flash_attn"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(model):
    config = json.loads((model / "config.json").read_text())
    if config.get("quantization_config", {}).get("quant_method") != "exl3":
        raise ValueError(f"{model} needs an EXL3 checkpoint")
    vocab = config.get("text_config", config)["vocab_size"]
    index = model / "model.safetensors.index.json"
    shards = {p.name for p in model.glob("*.safetensors")}
    required = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {
        "model.safetensors"}
    if not required or not required <= shards:
        raise ValueError(f"missing weights in {model}: {sorted(required - shards)}")
    files = {model / name for name in shards} | {model / "config.json"}
    if index.exists():
        files.add(index)
    return vocab, {p.name: digest(p) for p in sorted(files)}


def generate(model, cache, request, output=None):
    import torch

    ids = torch.tensor([request["prompt"]], dtype=torch.long)
    common = dict(attn_mode=ATTN_MODE, cache=cache, batch_shape=(1, request["capacity"]))
    params = dict(common, past_len=0)
    model.prefill(input_ids=ids[:, :-1], params=params)
    states = params.get("recurrent_states")
    current = ids[:, -1:]
    choices = []
    try:
        for i, forced in enumerate(request["out"]):
            params = dict(common, past_len=ids.shape[1] - 1 + i, recurrent_states=states)
            logits = model.forward(input_ids=current, params=params)[0, -1].float().cpu()
            if logits.shape != (request["vocab"],) or not torch.isfinite(logits).all():
                raise ValueError(f"invalid ExLlamaV3 logits at step {i}, shape {logits.shape}")
            choices.append(logits.argmax().item())
            if output is not None:
                logits.numpy().astype("<f4", copy=False).tofile(output)
            current = torch.tensor([[forced if output is not None else choices[-1]]])
    finally:
        for state in states or ():
            state.free()
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = args.request.read_bytes()
    request = json.loads(data)
    vocab, files = checkpoint(args.model)
    if request["files"] != files or request["vocab"] != vocab:
        parser.error("checkpoint does not match the Quench request")
    prompt, out = request["prompt"], request["out"]
    if (request["capacity"] != 2048 or not 512 < len(prompt) <= 1024 or
            not 2 <= len(out) <= 128 or
            any(type(i) is not int or not 0 <= i < vocab for i in prompt + out)):
        parser.error("invalid input length, capacity or token ID")
    if args.output.exists():
        parser.error("choose a new output directory")
    if args.dry_run:
        print(f"Verified inputs for ExLlamaV3 {VERSION}, {len(out)} rows of {vocab} logits")
        return

    from exllamav3 import Cache, Config, Model
    from exllamav3.version import __version__
    import torch
    import triton

    if __version__ != VERSION or torch.cuda.device_count() != 1:
        parser.error(f"need ExLlamaV3 {VERSION} and one visible GPU")
    model = Model.from_config(Config.from_directory(str(args.model)))
    cache = Cache(model, max_num_tokens=request["capacity"])
    args.output.mkdir(parents=True)
    path = args.output / "reference.f32"
    model.load(device="cuda:0")
    try:
        with torch.inference_mode(), path.open("xb") as f:
            greedy = generate(model, cache, request)
            conditional = generate(model, cache, request, f)
    finally:
        model.unload()
    report = dict(exllamav3=__version__, torch=torch.__version__, cuda=torch.version.cuda,
                  attn_mode=ATTN_MODE, triton=triton.__version__,
                  hip=torch.version.hip, device=torch.cuda.get_device_name(0),
                  python=platform.python_version(), cache=cache.layer_type.__name__,
                  request_sha256=hashlib.sha256(data).hexdigest(), logits_sha256=digest(path),
                  greedy=greedy, conditional=conditional)
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
