"""Model-free MTP GGUF fixtures. The layout matches the Nano MXFP4 companion."""
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemochonk_gguf_test import SETTINGS, write_sparse


def companion_tensors():
    layer = {
        "ffn_up_exps.weight": (39, 768, 4096, 512), "ffn_down_exps.weight": (39, 4096, 768, 512),
        "indexer.attn_q_b.weight": (8, 3072, 512), "attn_k.weight": (8, 3072, 256),
        "attn_output.weight": (8, 4096, 3072), "attn_q.weight": (8, 3072, 4096),
        "attn_v.weight": (8, 3072, 256), "exp_probs_b.bias": (0, 512),
        "ffn_up_shexp.weight": (8, 3072, 4096), "ffn_down_shexp.weight": (8, 4096, 3072),
        "nextn.eh_proj.weight": (8, 6144, 3072),
        "indexer.k_norm.bias": (0, 128), "indexer.k_norm.weight": (0, 128),
        "indexer.q_norm.bias": (0, 3072), "indexer.q_norm.weight": (0, 3072),
        "indexer.proj.weight": (0, 3072, 4), "indexer.attn_k.weight": (8, 3072, 128),
        "attn_norm.weight": (0, 3072), "ffn_norm.weight": (0, 3072),
        "ffn_gate_inp.weight": (0, 3072, 512), "ffn_latent_down.weight": (8, 3072, 768),
        "ffn_routed_norm.weight": (0, 768), "ffn_latent_up.weight": (8, 768, 3072),
        "ffn_pre_exp_norm.weight": (0, 3072), "nextn.shared_head_norm.weight": (0, 3072),
        "nextn.enorm.weight": (0, 3072), "nextn.hnorm.weight": (0, 3072),
    }
    return {**{f"blk.40.{k}": v for k, v in layer.items()},
            "token_embd.weight": (8, 3072, 262144), "output.weight": (8, 3072, 262144)}


def write_companion(directory, *, overrides=None, tensors=None):
    path = Path(directory) / "companions" / "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    path.parent.mkdir(exist_ok=True)
    fields = dict(SETTINGS, block_count=41, nextn_predict_layers=1)
    for name, last in [("feed_forward_length", 0), ("attention.head_count_kv", 1),
                       ("expert_feed_forward_length", 4096)]:
        fields[name] = [*fields[name], last]
    write_sparse(path, fields | (overrides or {}), tensors if tensors is not None else companion_tensors())
    return path


def main():
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        def inspect(reason=None):
            result = subprocess.run([sys.argv[1], tmp], capture_output=True, text=True)
            if reason:
                assert result.returncode == 1 and reason in result.stderr, result
            else:
                assert not result.returncode, result

        inspect("cannot stat")
        path = write_companion(tmp)
        inspect()
        with path.open("r+b") as f:
            f.truncate(path.stat().st_size - 1)
        inspect("past EOF")
        write_companion(tmp, overrides={"nextn_predict_layers": 0})
        inspect("MTP companion")
        write_companion(tmp, overrides={"expert_weights_norm": False})
        inspect("MTP companion")
        for name, wrong in [("output.weight", (8, 3072, 131072)),
                            ("blk.40.attn_v.weight", (0, 3072, 256)),
                            ("blk.40.ffn_down_exps.weight", (39, 768, 4096, 512))]:
            write_companion(tmp, tensors=companion_tensors() | {name: wrong})
            inspect(name)
        weights = companion_tensors()
        del weights["blk.40.nextn.eh_proj.weight"]
        write_companion(tmp, tensors=weights)
        inspect("MTP companion")
    print("NemoChonk MTP companion, MXFP4 and graph checks passed")


if __name__ == "__main__":
    main()
