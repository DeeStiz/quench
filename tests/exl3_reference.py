"""Real ExLlamaV3 oracle, run separately on a CUDA or ROCm machine.

  python tests/exl3_reference.py MODEL request.json NEW_DIR [--dry-run] [--stream | --resident]

Only this script, the request from exl3_compare.py and the identical checkpoint
are needed. Use ExLlamaV3 v1.7.6 (ae654789ee8e6d836c6f9ff9f9fec0200454c850),
a matching PyTorch build and one visible GPU. The dry run only reads inputs.
The cached loop follows upstream examples/generation_loop.py. One pass runs
freely, the other consumes Quench's IDs so even divergent logits have the
same history. Neither pass stops at EOS or samples. Above 12 GiB of weights
or with --stream, only the second pass runs, one module at a time. Use
--resident on a larger GPU to request both passes even for large weights.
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


def record_row(result, vocab, step, output):
    import torch

    logits = result[0, -1].float().cpu()
    if logits.shape != (vocab,) or not torch.isfinite(logits).all():
        raise ValueError(f"invalid ExLlamaV3 logits at step {step}, shape {logits.shape}")
    if output is not None:
        logits.numpy().astype("<f4", copy=False).tofile(output)
    return logits.argmax().item()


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
            result = model.forward(input_ids=current, params=params)
            choices.append(record_row(result, request["vocab"], i, output))
            current = torch.tensor([[forced if output is not None else choices[-1]]])
    finally:
        for state in states or ():
            state.free()
    return choices


def generate_streamed(model, cache, request, output):
    """Replay the same prefill and one-token steps through each upstream module."""
    import torch
    from exllamav3.cache.recurrent_util import advance_recurrent_states
    from exllamav3.modules.hyperconnections import hc_flush
    from exllamav3.util.memory import free_mem
    from exllamav3.util.tensor import g_tensor_cache

    # The last prompt token produces row zero. Later rows consume Quench's
    # previous choice, so no step needs a prediction from a later module.
    prompt, out = request["prompt"], request["out"]
    ids = torch.tensor([prompt + out[:-1]], dtype=torch.long)
    chunks = ids.split([len(prompt) - 1] + [1] * len(out), dim=1)
    hidden = list(chunks)
    common = dict(attn_mode=ATTN_MODE, cache=cache, batch_shape=(1, request["capacity"]))
    choices = []
    prefill_end = model.last_kv_end
    for i, (module, _, _) in enumerate(model.fwd_modules):
        # Use v1.7.6's loader for CPU placement, deferred reads and per-layer
        # cache allocation. Section boundaries also end residual fusion.
        print(f"Streaming {i + 1}/{len(model.fwd_modules)} {module.key}", flush=True)
        model._load_single(False, torch.device("cuda:0"), model.config, [module], False)
        states = None
        past = 0
        try:
            for j, raw in enumerate(chunks):
                params = dict(common, past_len=past, recurrent_states=states)
                inputs = model.prepare_inputs(raw, params)
                states = params.get("recurrent_states")
                params["input_ids"] = inputs  # PLE needs IDs alongside hidden states.
                # Advance the prompt position even for the norm and head,
                # which are beyond the last cache-writing prefill module.
                if j or i < prefill_end:
                    x = inputs if i == 0 else hidden[j]
                    y = model.run_section(x, params, i, i + 1, prefill=(j == 0))
                    hc_flush(params)
                    if j or i + 1 < prefill_end:
                        # Decode kernels may reuse their output on the next call.
                        hidden[j] = y.clone()
                advance_recurrent_states(raw, params, model)
                past += raw.shape[1]
        finally:
            torch.cuda.synchronize()
            for state in states or ():
                state.free()
            module.unload()
            model.config.stc.release_arena()
            g_tensor_cache.drop_all()
            free_mem()
    for step, result in enumerate(hidden[1:]):
        choices.append(record_row(result, request["vocab"], step, output))
    return choices


def text_config(folder):
    from exllamav3 import Config
    from exllamav3.architecture import qwen3_5 as q

    # The published Qwen3.5/3.8 text weights use the VL class and nested
    # text_config. Select its original language model and tensor prefix,
    # without opening the image preprocessor or loading an MTP component.
    architectures = json.loads((folder / "config.json").read_text())["architectures"]
    if architectures == [q.Qwen3_5VLConfig.arch_string]:
        base, model = q.Qwen3_5VLBaseConfig, q.Qwen3_5VLModel
    elif architectures == [q.Qwen3_5VLMoeConfig.arch_string]:
        base, model = q.Qwen3_5VLMoeBaseConfig, q.Qwen3_5VLMoeModel
    else:
        return Config.from_directory(str(folder))

    class TextOnly(base):
        arch_string = architectures[0]

    return TextOnly(str(folder), text_model=model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stream", action="store_true", help="force module-by-module replay")
    mode.add_argument("--resident", action="store_true", help="force both passes on one GPU")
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
    size = sum((args.model / name).stat().st_size for name in files if name.endswith(".safetensors"))
    streamed = args.stream or (not args.resident and size > 12 * 1024**3)
    if args.dry_run:
        print(f"Verified inputs for ExLlamaV3 {VERSION}, {len(out)} rows of {vocab} logits, "
              f"streamed={streamed}")
        return

    from exllamav3 import Cache, Model
    from exllamav3.version import __version__
    import torch
    import triton

    if __version__ != VERSION or torch.cuda.device_count() != 1:
        parser.error(f"need ExLlamaV3 {VERSION} and one visible GPU")
    config = text_config(args.model)
    if streamed:
        config.infer_params.embed_stream_from_disk = True
        config.infer_params.ngram_stream_from_disk = True
        config.infer_params.ngram_lock = False
        config.infer_params.ngram_cache_mb = 0
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=request["capacity"], max_batch_size=1 if streamed else 16)
    args.output.mkdir(parents=True)
    path = args.output / "reference.f32"
    if streamed:
        greedy = None
        with torch.inference_mode(), path.open("xb") as f:
            conditional = generate_streamed(model, cache, request, f)
    else:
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
                  streamed=streamed, greedy=greedy, conditional=conditional)
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
