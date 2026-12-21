"""Sabi-Noema 1.5 checkpoint and dispatch checks. --metal requires the GPU guard."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np

from qwen35_ops_test import Device, Graph, Op, U32, bf16_float, f32


class Router(ct.Structure):
    _fields_ = [("a", U32 * 9), ("b", U32 * 9), ("qn", U32), ("kn", U32),
                ("keys", U32), ("pseudo", U32), ("bias", U32)]


class Work(ct.Structure):
    _fields_ = [("bank", U32), ("inv", U32), ("low", U32), ("query", U32)]


def check_packer():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from sabi_pack import pack_shard, mx
    mx.set_default_device(mx.cpu)
    matrix = mx.arange(128).reshape(2, 64).astype(mx.bfloat16)
    weights = {"lm_head.weight": matrix, "model.visual.foo": matrix,
               "model.language_model.norm.weight": mx.zeros(64, mx.bfloat16),
               "layer.linear_attn.norm.weight": mx.zeros(64, mx.float32),
               "layer.linear_attn.conv1d.weight": mx.zeros((64, 1, 4), mx.bfloat16)}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = (Path(tmp) / f"{name}.safetensors" for name in ("src", "out"))
        mx.save_safetensors(str(src), weights)
        entries, size = pack_shard(src, dst, set(weights))
        with dst.open("rb") as f:
            assert int.from_bytes(f.read(8), "little") % 8 == 0
        result = mx.load(str(dst))
        assert entries.keys() == result.keys() and size == sum(x.nbytes for x in result.values())
        assert "model.visual.foo" not in result
        assert result["layer.linear_attn.conv1d.weight"].shape == (64, 4, 1)
        assert mx.all(result["model.language_model.norm.weight"] == 1).item()
        assert result["layer.linear_attn.norm.weight"].dtype == mx.bfloat16
        assert mx.all(result["layer.linear_attn.norm.weight"] == 0).item()
        for suffix, part in zip(("weight", "scales", "biases"), mx.quantize(matrix, 64, 4)):
            assert mx.array_equal(result["lm_head." + suffix], part).item()


def check_model(model):
    def manifest(path, *depth, error=None):
        run = subprocess.run(["build/qwen35_manifest_cli", path, *depth],
                             text=True, capture_output=True)
        if error:
            assert run.returncode == 1 and error in run.stderr, run
            return
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    data = manifest(model)
    loop = data["loop"]
    assert loop["injection"] == "loopres" and loop["logical_layers"] == 96
    assert loop["layout"] == [16, 32, 16] and loop["core_entries"] == [16, 48]
    assert data["bound"] == data["tensors"] and data["skipped"] == 0
    assert data["offset_norms"] is False
    assert manifest(model, "2") == data
    for depth in ("1", "3"):
        manifest(model, depth, error="LoopRes depth 2")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for file in model.iterdir():
            if file.is_file():
                (root / file.name).symlink_to(file.resolve())
        manifest(root, error="LoopRes depth 2")
        side = root / "loopres_adapter"
        side.mkdir()
        cfg = json.loads((model / side.name / "adapter_config.json").read_text())
        config = side / "adapter_config.json"
        config.write_text(json.dumps(dict(cfg, loopres_exit_attn=False)))
        manifest(root, error="LoopRes depth 2")
        config.write_text(json.dumps(cfg))
        manifest(root, error="adapter.safetensors")
        adapter = side / "adapter.safetensors"
        raw = (model / side.name / adapter.name).read_bytes()
        # Keep the byte count intact but swap the two axes of a projection.
        adapter.write_bytes(raw.replace(b'[128,5120]', b'[5120,128]', 1))
        manifest(root, error="loopres.A_q.")
    plan = json.loads(subprocess.check_output(
        ["build/quench", "check", model, "--capacity", "65536", "--memory-gib", "48", "--json"]))
    assert plan["kv_bytes"] == 6 * 1024**3 and plan["weight_copies"] == 0, plan
    print("96 visits, 24 attention caches, all tensors bound, invalid sidecars rejected")


def prompt(model):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    if not hasattr(tokenizer, "encode"):
        tokenizer = tokenizer.compile()
    question = "Reply with only the answer. What is 2 + 2?"
    request = dict(messages=[dict(role="user", content=question)], enable_thinking=False)
    result = json.loads(subprocess.check_output(["build/chat_cli", model],
                                               input=json.dumps(request) + "\n", text=True))
    text = (f"<|im_start|>user\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert result["text"] == text, result
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert ids == result["ids"]
    return tokenizer, ids


def check_generation(model, route):
    # Whole and split prefill share every bit on the row kernels. The
    # matrix-unit route rounds by chunk: same IDs and reply here, and its
    # logits are held to the row kernels by tests/qwen35_prefill_accuracy.py.
    tokenizer, ids = prompt(model)
    with tempfile.TemporaryDirectory() as tmp:
        commands = [{"open": dict(model=str(model), metallib="build/stages.metallib",
                                  capacity=128, chunk=64)}]
        for i, splits in enumerate(([], [1, len(ids) - 1])):
            commands.append(dict(ids=ids, splits=splits, max_tokens=4,
                                 dump=str(Path(tmp) / str(i))))
        text = "".join(json.dumps(c) + "\n" for c in commands)
        lines = subprocess.check_output(["build/qwen35_cli"], text=True, input=text,
                                        env=dict(os.environ, QUENCH_QWEN35_PREFILL=route))
        opened, whole, split = map(json.loads, lines.splitlines())
        assert opened["opened"] and whole["chunks"] == 1 and split["chunks"] == 3
        assert whole["out"] == split["out"] and len(whole["out"]) == 4, lines
        logits = [(Path(tmp) / f"{i}.logits").read_bytes() for i in range(2)]
        assert len(logits[0]) == 4 * 248320 * 2
        assert route == "matrix" or logits[0] == logits[1]
        reply = tokenizer.decode(whole["out"]).strip()
        print(f"Whole and split prefill matched ({route}):", whole["out"], repr(reply))
        assert reply.startswith("4"), reply


def load_router(model):
    path = model / "loopres_adapter/adapter.safetensors"
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = f.read()
    result = {}
    for name, t in header.items():
        if name != "__metadata__":
            start, end = t["data_offsets"]
            assert t["dtype"] == "BF16"
            result[name.removeprefix("loopres.")] = np.frombuffer(
                data[start:end], "<u2").reshape(t["shape"])
    return result


def reference(bank, weights, site):
    # One prelude, all first-pass blocks, then just the completed blocks of
    # pass two. Relative bias uses lag, while key embeddings use absolute IDs.
    value = bf16_float(np.stack(bank))
    norm = value / np.sqrt(np.mean(value**2, axis=-1, keepdims=True) + 1e-6)
    key = norm * (1 + weights["norm_key.weight"]) + weights["k_loop"][:len(bank), None]
    current = norm[-1] * (1 + weights["norm_query.weight"])
    low = current @ weights[f"A_q.{site}"].T
    token = (low / (1 + np.exp(-low))) @ weights[f"B_q.{site}"].T
    query = token + weights["w_pseudo"][0, site]
    rows = len(current)
    scores = np.einsum("rhd,srhd->rhs", query.reshape(rows, 8, 640),
                       key.reshape(-1, rows, 8, 640)) / np.sqrt(np.float32(640))
    scores += weights["rel_bias"][site][:, [0, *range(9, 17), *range(1, site + 1)]]
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    return np.einsum("rhs,srhd->rhd", prob, value.reshape(-1, rows, 8, 640)).reshape(rows, -1)


def check_ops(model, metal):
    path = "build/stage_device.dylib"
    device = Device(path, "build/stages.metallib") if metal else None
    lib = device.lib if metal else ct.CDLL(path)
    weights = load_router(model)
    w = {name: bf16_float(v) for name, v in weights.items()}
    handles = {name: device.buffer(v) if metal else i for i, (name, v)
               in enumerate(weights.items(), 1)}
    r = Router((U32 * 9)(*(handles[f"A_q.{i}"] for i in range(9))),
               (U32 * 9)(*(handles[f"B_q.{i}"] for i in range(9))),
               *(handles[k] for k in ("norm_query.weight", "norm_key.weight", "k_loop",
                                       "w_pseudo", "rel_bias")))
    lib.q35_op_loopres.argtypes = [ct.POINTER(Graph), ct.POINTER(Router), Work,
                                   U32, U32, U32, ct.c_float]
    lib.q35_op_loopres.restype = None
    rng = np.random.default_rng(15)
    for rows in (1, 3):
        work = (Work(*(device.buffer(nbytes=n * rows) for n in
                       (17 * 5120 * 2, 17 * 4, 128 * 4, 5120 * 4))) if metal
                else Work(24, 25, 26, 27))
        bank = []
        for slot in range(17):
            x = rng.standard_normal((rows, 5120), dtype=np.float32)
            bank.append((x.view(np.uint32) >> 16).astype(np.uint16))
            buf = device.buffer(bank[-1]) if metal else 28

            def emit(graph):
                lib.q35_op_loopres(graph, ct.byref(r), work, buf, slot, rows, f32(1e-6))

            ops = (Op * 4)()
            graph = Graph(ops, 0, 4, 0, None, 0)
            emit(ct.byref(graph))
            assert not graph.failed and graph.count == (1 if slot < 8 else 4)
            assert list(ops[0].params[:2]) == [slot, rows]
            if metal:
                device.run(emit)
            if slot < 8:
                continue
            site = slot - 8
            assert [op.kernel for op in ops] == [b"q35_lr_save", b"q35_lr_down",
                                                  b"q35_lr_up", b"q35_lr_mix"]
            assert ops[1].buffers[3] == r.a[site] and ops[2].buffers[1] == r.b[site]
            assert list(ops[3].params[:2]) == [site, rows] and ops[3].buffers[6] == buf
            expected = reference(bank, w, site)
            assert np.isfinite(expected).all()
            if metal:
                got = bf16_float(device.read(buf, np.uint16)).reshape(expected.shape)
                np.testing.assert_allclose(got, expected, rtol=0.004, atol=2e-5)
    if metal:
        lib.stage_close()
    print("All nine sites, 1 and 3 rows:", "Metal vs NumPy passed" if metal else
          "CPU dispatch and NumPy reference passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    if not args.metal:
        check_packer()
        check_model(args.model)
        prompt(args.model)
    check_ops(args.model, args.metal)
    if args.metal:
        for route in ("rows", "matrix"):
            check_generation(args.model, route)
