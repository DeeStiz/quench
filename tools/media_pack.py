"""Download pinned public Quench media components after reviewing their terms."""
import argparse
from pathlib import Path
import shutil

from fish_voice_pack import fetch

# Hugging Face repository, revision, relative path, byte length, SHA-256.
PACKS = {
    "flux3-klein": (
        ("leejet/flux-3-image-klein-GGUF", "57dfa91df2284f4985a4107c399d05d12e0f9b63",
         "flux3-image-klein-Q8_0.gguf", 6151716032,
         "8b71ffd749bcacbd50cc0acca4f2d31a044c94412743e1e780db99bf13f89752"),
        ("Qwen/Qwen3-VL-4B-Instruct-GGUF", "1cd86afb9a95c410a6038ab3b40d8b578c892266",
         "Qwen3VL-4B-Instruct-Q8_0.gguf", 4280406144,
         "054721f478bc5fa6beffb7f38eae575d45298f88cbb8d2f83ef675a727863eb1"),
        ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965",
         "split_files/vae/flux2-vae.safetensors", 336211292,
         "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
    ),
    "ltx-2.5": (
        ("vantagewithai/LTX-2.5-GGUF", "9a5c1bed3ff27b5e5d055fc04e3ae884381c2343",
         "distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf", 15687639424,
         "8954332873a705cf1a980a188ace1e0fa015fc84422d2a4a4948df6a629977a7"),
        ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
         "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", 26263858182,
         "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1"),
        ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
         "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540,
         "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
        ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
         "vae/ltx-2.5-video-vae-conv-bf16.safetensors", 1452269922,
         "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
    ),
    "ltx-2.5-upscaler": (
        ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
         "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
         995778752,
         "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8"),
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PACKS)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    files = PACKS[args.model]
    needed = sum(size for _, _, name, size, _ in files if not (out / Path(name).name).exists())
    if shutil.disk_usage(out).free < needed + (1 << 30):
        raise OSError("Insufficient free space for media pack")
    for repo, rev, name, size, sha in files:
        fetch(out, name, {"size": size, "lfs": {"sha256": sha}}, repo, rev)


if __name__ == "__main__":
    main()
