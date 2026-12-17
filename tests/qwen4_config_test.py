"""Reject declarations that contradict the fixed Qwen4 graph before loading weights."""
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    kinds *= 10
    base = dict(model_type="qwen4_moe_text", layer_types=kinds, ple_layer_ids=[2])
    cases = [
        ("layer_types", kinds[:3] + ["other"] + kinds[4:]),
        ("layer_types", [None] + kinds[1:]),
        ("num_hidden_layers", 48), ("hc_count", 2), ("num_attention_heads", 8),
        ("head_dim", 256.0), ("linear_conv_kernel_dim", 5), ("indexer_budget", 512),
        ("indexer_compress_ratio", 8), ("num_experts_per_tok", 4),
        ("shared_expert_intermediate_size", 256), ("hidden_act", "relu"),
        ("output_gate_type", "softmax"), ("rms_norm_eps", 1e-3),
        ("attention_bias", True), ("rope_scaling", {"type": "linear", "factor": 4}),
        ("rope_scaling", {"factor": 0.5}),
        ("partial_rotary_factor", 1.0), ("rope_theta", 10000),
        ("rope_parameters", {"rope_theta": 10000}),
        ("rope_parameters", {"rope_type": "linear"}), ("rope_parameters", []),
        # Sizes the check added with its per-field reasons, and the layer limits
        # (tests/qwen4_dims_test.c has the full matrix).
        ("num_experts", 512), ("vocab_size", 151936), ("ple_embed_dim", 1024),
        ("layer_types", kinds + kinds[:9]), ("layer_types", ["linear_attention"] * 40),
        ("layer_types", ["full_attention"] * 40), ("ple_layer_ids", [3]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for key, value in cases:
            text = dict(base, **{key: value})
            for config in (text, dict(model_type="qwen4_moe", text_config=text)):
                (path / "config.json").write_text(json.dumps(config))
                proc = subprocess.run(["build/quench-generate", tmp, "--ids", "279",
                                       "--tokens", "1", "--mtp", "0", "--no-autotune"],
                                      capture_output=True, text=True, timeout=15)
                assert proc.returncode and f"unsupported Qwen4 configuration: {key}" in proc.stderr, (
                    key, value, proc.returncode, proc.stderr)
        for version in (1, 3, None):
            config = dict(base, omlx_oqh=dict(version=version))
            (path / "config.json").write_text(json.dumps(config))
            proc = subprocess.run(["build/quench-generate", tmp, "--ids", "279",
                                   "--tokens", "1", "--mtp", "0", "--no-autotune"],
                                  capture_output=True, text=True, timeout=15)
            assert proc.returncode and "trellis version 2" in proc.stderr, proc
    print(f"{len(cases) * 2 + 3} unsupported Qwen4 configurations rejected")


if __name__ == "__main__":
    main()
