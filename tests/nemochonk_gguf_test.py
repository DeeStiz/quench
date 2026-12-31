"""Plan the Nano GSQ-RCO IQ2_S GGUF from a sparse file. No model, no GPU.

The 40-block layout and ggml type IDs are from ISTA-DASLab's
NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF at e91443894077.
Only the directory is written. No tokenizer or tensor values are needed.
"""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ATTENTION = {3, 7, 12, 17, 22, 27, 32, 36}
DENSE = {0, 1, 38, 39}
NO_FFN = {2, 6, 11, 16, 21, 26, 31, 35}
SETTINGS = {
    "block_count": 40, "context_length": 1048576, "embedding_length": 3072, "vocab_size": 262144,
    "feed_forward_length": [12288 if i in DENSE else 0 for i in range(40)],
    "attention.head_count": 16, "attention.head_count_kv": [int(i in ATTENTION) for i in range(40)],
    "attention.key_length": 256, "attention.value_length": 256,
    "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6,
    "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048, "rope.freq_base": 10000.0,
    "ssm.conv_kernel": 4, "ssm.group_count": 24, "ssm.state_size": 128, "ssm.time_step_rank": 24,
    "ssm.inner_size": 1536, "hyper_connection.count": 3,
    "expert_count": 512, "expert_used_count": 10, "expert_shared_count": 1,
    "expert_feed_forward_length": [0 if i in DENSE | NO_FFN else 4096 for i in range(40)],
    "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2,
    "moe_latent_size": 768, "router_bias_space": "score",
}

# One row per GDP layer, in order: gate, key, output, query, value.
GDP_TYPES = [
    (21, 21, 21, 21, 21), (18, 17, 18, 17, 18), (16, 22, 22, 29, 29), (16, 22, 21, 18, 18),
    (21, 22, 22, 21, 21), (18, 22, 23, 17, 21), (21, 18, 21, 21, 21), (18, 17, 21, 18, 21),
    (21, 21, 21, 22, 21), (18, 18, 23, 21, 21), (21, 18, 18, 22, 21), (21, 23, 23, 21, 21),
    (21, 21, 21, 23, 21), (21, 21, 23, 18, 21), (21, 21, 21, 23, 21), (21, 21, 21, 21, 23),
    (21, 21, 23, 21, 21), (18, 21, 23, 21, 23), (21, 21, 23, 18, 21), (21, 21, 12, 23, 21),
    (21, 21, 21, 21, 23), (21, 21, 23, 23, 21), (21, 18, 21, 21, 23), (21, 23, 23, 21, 21),
    (23, 21, 23, 23, 21), (21, 21, 23, 21, 21), (21, 21, 18, 21, 21), (21, 21, 21, 21, 23),
    (23, 21, 23, 21, 21), (21, 21, 23, 21, 21), (21, 18, 23, 21, 21), (21, 21, 21, 21, 23),
]
# Each MoE layer: down (routed, shared), up (routed, shared).
MOE_TYPES = [
    (18, 17, 18, 22), (16, 21, 29, 21), (17, 16, 16, 21), (16, 21, 22, 22),
    (16, 17, 17, 21), (17, 21, 17, 21), (18, 23, 18, 21), (21, 21, 18, 21),
    (22, 21, 22, 23), (18, 23, 18, 21), (18, 21, 21, 21), (16, 23, 18, 21),
    (17, 21, 22, 23), (22, 23, 18, 23), (22, 23, 18, 23), (22, 23, 22, 21),
    (17, 21, 18, 21), (22, 21, 18, 23), (22, 21, 21, 21), (22, 23, 18, 12),
    (22, 23, 22, 21), (17, 21, 22, 21), (17, 23, 18, 12), (22, 23, 22, 23),
    (16, 21, 22, 23), (16, 21, 22, 23), (17, 21, 21, 18), (17, 21, 21, 21),
]


def manifest():
    # ggml type followed by the dimensions, input width first.
    tensors = {"hc_head_read.weight": (0, 3), "output.weight": (23, 3072, 262144),
               "output_norm.weight": (0, 3072), "token_embd.weight": (30, 3072, 262144)}
    gdp, moe = iter(GDP_TYPES), iter(MOE_TYPES)
    for i in range(40):
        layer = {}
        for branch in (["attn"] if i in NO_FFN else ["attn", "ffn"]):
            layer[f"hc_{branch}_read.weight"] = (0, 3)
            layer[f"hc_{branch}_write.weight"] = (0, 3)
            layer[f"hc_{branch}_mix.weight"] = (0, 3, 3)
            layer[f"{branch}_norm.weight"] = (0, 3072)
        if i in ATTENTION:
            layer.update({
                "attn_q.weight": (8, 3072, 4096), "attn_k.weight": (30, 3072, 256),
                "attn_v.weight": (30, 3072, 256), "attn_output.weight": (8, 4096, 3072),
                "indexer.attn_k.weight": (30, 3072, 128), "indexer.attn_q_b.weight": (30, 3072, 512),
                "indexer.proj.weight": (0, 3072, 4), "indexer.k_norm.bias": (0, 128),
                "indexer.k_norm.weight": (0, 128), "indexer.q_norm.bias": (0, 3072),
                "indexer.q_norm.weight": (0, 3072),
            })
        else:
            gate, k, out, q, v = next(gdp)
            layer.update({
                "attn_q.weight": (q, 3072, 3072), "attn_k.weight": (k, 3072, 9216),
                "attn_v.weight": (v, 3072, 4608), "attn_output.weight": (out, 1536, 3072),
                "attn_gate.weight": (gate, 3072, 1536), "ssm_a.weight": (0, 24),
                "ssm_alpha.weight": (30, 3072, 24), "ssm_beta.weight": (30, 3072, 72),
                "ssm_conv1d.weight": (0, 4, 16896), "ssm_dt.bias": (0, 24),
                "ssm_norm.weight": (0, 1536),
            })
        if i in DENSE:
            layer.update({"ffn_up.weight": (8, 3072, 12288), "ffn_down.weight": (8, 12288, 3072)})
        elif i not in NO_FFN:
            down, shared_down, up, shared_up = next(moe)
            layer.update({
                "exp_probs_b.bias": (0, 512), "ffn_gate_inp.weight": (0, 3072, 512),
                "ffn_latent_down.weight": (8, 3072, 768), "ffn_latent_up.weight": (8, 768, 3072),
                "ffn_pre_exp_norm.weight": (0, 3072), "ffn_routed_norm.weight": (0, 768),
                "hc_moe_read.weight": (0, 3), "ffn_down_exps.weight": (down, 4096, 768, 512),
                "ffn_up_exps.weight": (up, 768, 4096, 512),
                "ffn_down_shexp.weight": (shared_down, 4096, 3072),
                "ffn_up_shexp.weight": (shared_up, 3072, 4096),
            })
        tensors.update({f"blk.{i}.{name}": spec for name, spec in layer.items()})
    assert len(tensors) == 1048
    return tensors


def text(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def value(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + text(v)
    if isinstance(v, list):
        return struct.pack(f"<IIQ{len(v)}i", 9, 5, len(v), *v)
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, v)


def write_sparse(path, settings, tensors):
    geometry = {0: (1, 4), 8: (32, 34), 12: (256, 144), 16: (256, 66), 17: (256, 74),
                18: (256, 98), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
                30: (1, 2), 39: (32, 17)}
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(settings) + 1))
    header += text("general.architecture") + value("nemochonk")
    for key, v in settings.items():
        header += text(f"nemochonk.{key}") + value(v)
    offset = 0
    for name, (kind, *shape) in tensors.items():
        header += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset)
        block, size = geometry[kind]
        assert shape[0] % block == 0
        offset += math.prod(shape) // block * size
        offset += -offset % 32
    header += bytes(-len(header) % 32)
    with path.open("wb") as f:
        f.write(header)
        f.truncate(len(header) + offset)
    return offset


def main():
    tensors = manifest()
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        path = Path(tmp).resolve() / "nano.gguf"

        def check(settings=SETTINGS, weights=tensors, *, memory="48", experts="auto",
                  reject=None, code=3, depth=0):
            payload = write_sparse(path, settings, weights)
            mtp = ["--mtp", str(depth)] if depth else []
            result = subprocess.run([sys.argv[1], "check", str(path.parent), "--memory-gib", memory,
                                     "--expert-memory", experts, "--capacity", "2048", "--chunk",
                                     "128", *mtp, "--json"],
                                    capture_output=True, text=True)
            if reject:
                assert result.returncode == code and reject in result.stderr, (
                    reject, result.returncode, result.stderr, result.stdout)
                return
            assert result.returncode == 0, (result.stderr, result.stdout)
            plan = json.loads(result.stdout)
            assert payload == 34_032_459_680, payload
            assert plan["supported"] and plan["family"] == "mistral_large5", plan
            assert plan["model_max_context"] == settings["context_length"], plan
            assert plan["capacity"] == 2048 and plan["kv"] == "bf16", plan
            assert "variants" not in plan and plan["disk_bytes"] == path.stat().st_size, plan
            return plan

        whole = check()
        # Packed experts stay packed. The 1.5 GiB embedding is staged by row.
        assert "experts" not in whole and (29 << 30) < whole["weights"] < (31 << 30), whole
        split = check(experts="8")
        assert split["experts"] == 8 << 30 and split["fit"] == "tight", split
        # Sum of the 56 routed tensors in the manifest, without slot padding.
        assert split["expert_total"] == 29_909_581_824, split
        assert abs(whole["weights"] - split["weights"] - split["expert_total"]) < 4 << 20, split
        auto = check(memory="16")
        assert 0 < auto["experts"] < auto["expert_total"] and auto["weights"] == split["weights"], auto
        assert "experts" not in check(experts="28")
        check(experts="0.5", reject="too little", code=2)
        check(SETTINGS | {"router_bias_space": "logit"}, reject="router_bias_space")
        check(SETTINGS | {"ssm.decay_min": -0.5}, reject="ssm.decay_min")
        check(SETTINGS | {"attention.head_count_kv": [0] * 39}, reject="per block")
        check(SETTINGS | {"expert_feed_forward_length": [4096] * 40}, reject="block 0")
        check(weights=tensors | {"blk.1.hc_attn_mix.weight": (0, 3, 2)}, reject="retention matrix")
        check(weights=tensors | {"blk.2.ssm_a.weight": (30, 24)}, reject="expected F32")
        # Preserve the two outer dimensions to exercise the packed byte count.
        check(weights=tensors | {"blk.4.ffn_up_exps.weight": (29, 512, 4096, 512)},
              reject="experts.w1.weight")
        missing = tensors.copy()
        del missing["blk.36.indexer.attn_k.weight"]
        check(weights=missing, reject="missing tensor")

        # The capacity search reuses one plan. Both the fixed and resident
        # cases must price the companion just once, at any draft depth.
        from nemochonk_mtp_test import write_companion
        write_companion(path.parent)
        first = check(experts="8", depth=1)
        assert 3_500_000_000 < first["draft_weights"] < 3_520_000_000, first
        assert first["per_position"] == split["per_position"] + 1156, first
        for layout, plain in (("8", split), ("all", whole)):
            deep = check(experts=layout, memory="64", depth=3)
            assert deep["drafts"] == "mtp" and deep["weights"] == plain["weights"], deep
            assert deep["draft_weights"] == first["draft_weights"], deep
            assert deep["per_position"] == first["per_position"], deep
            assert deep["max_capacity_tight"] >= deep["capacity"], deep
            assert deep["largest_buffer"] >= plain["largest_buffer"], deep
        assert check(experts="8")["draft_weights"] == 0
    print("NemoChonk GGUF tensor manifest and memory plan: ok")


if __name__ == "__main__":
    main()
