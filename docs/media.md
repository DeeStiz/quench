# FLUX.3 Image Klein and LTX-2.5

Use `build/quench-media` to make a PNG or a short MP4 with generated audio on Apple Silicon. This standalone CLI has no chat server route. For the four-step FLUX.2 model, see [quench-image](image.md).

## Install

The optional [backend build](../tools/build_media_backend.sh) needs the Apple developer tools, Git and CMake. It installs a pinned [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3) header and dynamic library under `~/.local/share/quench/sd-bb5af6a8`. Quench calls its C API. The external library contains C++, ggml and embedded Metal kernels. The video writer needs FFmpeg with libx264 and AAC. Tests also use ffprobe. The downloader uses Python 3.15, NumPy and curl.

```sh
brew install cmake ffmpeg
tools/build_media_backend.sh
make build/quench-media
make media-test
```

Review the [FLUX.3 model terms](https://huggingface.co/black-forest-labs/flux-3-image-klein) and [LTX-2.5 model terms](https://huggingface.co/Lightricks/LTX-2.5) before use. Download only the packs you need. Each command verifies the [pinned SHA-256 digests](../tools/media_pack.py), skips matching files and refuses to overwrite mismatched files. Rerun the same command to verify local copies. The executable reads these local files and never downloads weights.

```sh
python3.15 tools/media_pack.py flux3-klein "$HOME/models/flux-3-image-klein"
python3.15 tools/media_pack.py ltx-2.5 "$HOME/models/LTX-2.5"
```

| Model | Files in one directory | Size |
| --- | --- | --- |
| `flux3-klein` | [Klein Q8_0](https://huggingface.co/leejet/flux-3-image-klein-GGUF), [Qwen3-VL 4B Instruct Q8_0](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) and [FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) matching FLUX.3's `ae.safetensors` digest | 10.77 GB |
| `ltx-2.5` | [Distilled 22B transformer Q4_K_M](https://huggingface.co/vantagewithai/LTX-2.5-GGUF), [projected Gemma 4 12B BF16, convolutional video VAE and audio VAE](https://huggingface.co/unsloth/LTX-2.5-GGUF) | 43.77 GB |

Use `--weights DIR` for another location with the same filenames. The MLX FLUX.2 directory uses a different layout. Chat Gemma lacks the LTX text projection. This provider uses the convolutional decoder and the [eight-step distilled first stage](https://github.com/dgrauet/ltx-2-mlx/blob/fb838fbdde30b8f93b6bdf27099528946181c524/packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/scheduler.py). It skips spatial upscaling and second-stage refinement. Disk-backed parameters let the provider stage the video weights as needed.

## Run

For a CPU check, replace `--output FILE` with `--dry-run` and omit the GPU wrapper. This builds the provider request and decodes any input images. It skips model loading and tokenization. For generation on the configured Mac, [obtain an exclusive window](../AGENTS.md), pause consumers and drain requests **before** using the commands below. Check service health before resuming consumers. On a standalone Mac without a running inference engine, invoke the executable directly.

```sh
quench-build gpu --consumers-paused -- build/quench-media --model flux3-klein \
  --prompt 'A cobalt blue porcelain teapot with an orange goldfish painted on its side, soft window light, pale maple table.' \
  --output teapot.png
quench-build gpu --consumers-paused -- build/quench-media --model flux3-klein \
  --image teapot.png --prompt 'Change the glaze to jade green and keep the orange fish.' \
  --output green.png
quench-build gpu --consumers-paused -- build/quench-media --model ltx-2.5 \
  --width 384 --height 256 --seconds 1 \
  --prompt 'Water pours into a white cup. The sound of flowing water fills the room.' \
  --output stream.mp4
quench-build gpu --consumers-paused -- build/quench-media --model ltx-2.5 \
  --image teapot.png --width 512 --height 512 --seconds 1 \
  --prompt 'Steam rises from the spout as the camera moves closer. A gentle hiss is audible.' \
  --output steam.mp4
```

- Use a new output path, a prompt up to 8,192 bytes and an optional nonnegative signed 64-bit `--seed` (default 42). Inputs must be single, upright PNG or JPEG files matching the output size.
- FLUX.3 accepts up to ten `--image` references. Each dimension must be a multiple of 16 from 256 through 1,024. Default 512 × 512. Supply a descriptive prompt directly. Sampling uses Euler, 16 steps and CFG 1.
- LTX accepts one optional initial frame. Each dimension must be a multiple of 32 from 256 through 768. Start with the default 384 × 256 for one second. Use `--seconds 1` through `4`. The model generates 24 frames per second plus one endpoint. The writer drops that endpoint, checks the audio duration and sample values, and muxes H.264 and AAC. Both channels share one gain, capped at 36 dB with peak headroom. The writer trims or pads at sample precision before encoding. It writes raw streams to a private temporary directory beside the output and publishes the MP4 only on success.
- [Request construction](../src/media_main.c), [output validation and encoding](../src/media_output.c) and [model-free tests](../tests/media_test.py) are separate from the chat and MLX C binaries.

Use `python3.15 tests/media_verify.py steam.mp4 1` to decode both tracks and check timing against the requested second count, frame variation and nonzero finite audio. Inspect motion and sound separately for prompt adherence.

## Local checks on December 14, 2026

48 GiB M5 Max, seed 42, fresh process per request. Times cover process startup through file publication, including model loads and compilation. They exclude service drain and restart. These are individual functional checks.

| Request | Wall time | Maximum resident set | Result |
| --- | ---: | ---: | --- |
| FLUX.3, 512 × 512, text | 23.74 s | 13.83 GiB | Blue porcelain teapot, orange goldfish, visible steam |
| FLUX.3, 512 × 512, one FLUX.2 reference | 15.59 s | 15.56 GiB | Green glaze, fish and handle placement preserved |
| LTX, 384 × 256, text, one second | 77.84 s | 30.06 GiB | Water pouring into a cup. 24 distinct frames and 48 kHz stereo |
| LTX, 512 × 512, FLUX.2 reference, one second | 167.25 s | 31.39 GiB | Teapot and fish recognizable, steam visible. 24 distinct frames and 48 kHz stereo |

**What changed after the first exports.** The LTX runs above supplied 25 frames and 50,400 samples per channel. Ending the mux at the shortest stream left 0.9813 s of quiet audio (−62.0 and −57.4 dBFS RMS, respectively) for one second of video. The final writer fits the PCM to the requested duration and adjusts the level before encoding. Repeating the 384 × 256 prompt on the final writer took 81.94 s (33.67 GiB maximum resident set). Both tracks started at zero and lasted 1.000 s. The decoded stereo track measured −26.1 dBFS RMS. The larger reference run predates the audio adjustment.

**Limits.** Machine-wide swap rose from about 6.7 GiB before the video checks to about 12.2 GiB during the larger run. A process sample during the long pause after sampling showed the convolutional VAE decoding on Metal. Allow for substantial time after step 8. Longer runs and the upper size bounds have no real-weight coverage. Two image references passed request construction only. Track checks do not establish sound quality or alignment of individual events.
