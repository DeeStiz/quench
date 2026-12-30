# FLUX.3 Image Klein and LTX-2.5

Use `build/quench-media` to make a PNG or a short MP4 with generated audio on Apple Silicon, or register LTX-2.5 on [`quench-server`](server.md) with `--video-model ltx-2.5="$HOME/models/LTX-2.5"` to serve `POST /v1/videos/generations` (including quality presets, `image_b64` I2V, and one-shot `init_image: "flux2-klein"` chaining). For the four-step FLUX.2 image model, see [quench-image](image.md).

## Install

The optional [backend build](../tools/build_media_backend.sh) needs the Apple developer tools, Git and CMake. It installs a pinned [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3) header and dynamic library under `~/.local/share/quench/sd-bb5af6a8`. Quench calls its C API. The external library contains C++, ggml and embedded Metal kernels. The video writer needs FFmpeg with libx264 and AAC. The media executable links MLX C and Jansson. Tests also use ffprobe. The downloader uses Python 3.15, NumPy and curl.

```sh
brew install cmake ffmpeg jansson mlx-c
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
| `ltx-2.5-upscaler` | Optional [2× spatial latent upscaler BF16](https://huggingface.co/unsloth/LTX-2.5-GGUF) for `--two-stage` | 1.00 GB (0.93 GiB) |

Use `--weights DIR` for another location with the same filenames. The MLX FLUX.2 directory uses a different layout. Chat Gemma lacks the LTX text projection. By default, when packed MLX transformer weights exist in the model directory (see [Native MLX LTX-2.5 backend](#native-mlx-ltx-25-backend)), `quench-media` runs the native MLX C image encoder, 22B transformer, audio VAE and video VAE; pass `--sampler sd` or `--reference-decoder` for the `stable-diffusion.cpp` provider path. Add `--two-stage` with the optional upscaler for half-resolution Stage 1 (8 steps) plus 2× latent upscaling and 3-step full-resolution refinement. See [LTX prompt encoding](#ltx-prompt-encoding) for optional local weight formats and cache behavior.

## Run

For a CPU check, replace `--output FILE` with `--dry-run` and omit the GPU wrapper. This builds the provider request and decodes any input images. It skips model loading and tokenization. If a background Quench service already holds the GPU, [obtain an exclusive window](../AGENTS.md), pause consumers and drain requests **before** using the commands below. Check service health before resuming consumers. On a standalone Mac without a running inference engine, invoke the executable directly.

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
- [Request construction](../src/media_main.c), [output validation and encoding](../src/media_output.c) and [model-free tests](../tests/media_test.py) are separate from `quench-server` and `quench-image` (and link MLX C inside `quench-media`).

Use `python3.15 tests/media_verify.py steam.mp4 1` to decode both tracks and check timing against the requested second count, frame variation and nonzero finite audio. Inspect motion and sound separately for prompt adherence.

## Native MLX LTX-2.5 backend

The `stable-diffusion.cpp` sampler dispatched over 120k Metal kernels per 1 s clip (mostly FP32 copies, casts and AdaLN broadcasts). Quench replaces the entire LTX-2.5 inference path after prompt conditioning with native MLX C modules:

- **Offline repacker ([ltx_mlx_pack.c](../tools/ltx_mlx_pack.c)).** Converts the pinned `Q4_K_M` GGUF transformer on CPU into MLX affine group-64 `U32` weights with `F16` scales and biases (`ltx-2.5-22b-distilled-mlx-q6.safetensors`, 16.01 GB, `ltx-2.5-22b-distilled-mlx-q4.safetensors`, 11.38 GB, or `ltx-2.5-22b-distilled-mlx-mixed.safetensors`).
- **1-frame video VAE encoder ([ltx_decode.c](../src/ltx_decode.c)).** Runs in FP32 MLX C (`5.46 → 0.21–0.74 s`, latent cosine `0.9999952`, frame-0 PSNR `41.60 dB`).
- **22B audio-video DiT ([ltx_dit.c](../src/ltx_dit.c)).** Hybrid FP32 residual/AdaLN/norm/RoPE with FP16 NAX `quantized_matmul`, SDPA and clamped GELU, using 1-block double-buffered pipelining and a 6 GiB MLX buffer cache limit.
- **Audio VAE + Vocoder + BWE ([ltx_audio.c](../src/ltx_audio.c)).** FP32 MLX C implementation verified against `sd.cpp` `audio_vae_decode` at Pearson correlation `0.999378` (1 s, `na=27`) and `0.999179` (4 s, `na=102`), cutting audio decode wall time 2.75–3.2× (`1.10 → 0.36 s` for 1 s, `2.83 → 1.00 s` for 4 s).
- **Optional 2× spatial latent upscaler ([ltx_upscale.c](../src/ltx_upscale.c)).** Enabled with `--two-stage` (requires width and height divisible by 64 and `ltx-2.5-upscaler`). Keeps the 22B transformer mapped across Stage 1 (8 distilled steps at half resolution), 2× latent upscaling (`0.19–0.38 s`, un-normalized with VAE `per_channel_statistics` and re-normalized for Stage 2), and Stage 2 (3 distilled refinement steps at full resolution with sigmas `[0.909375, 0.725, 0.421875, 0.0]`).

```sh
make build/quench-media build/quench-ltx-mlx-pack
dir="$HOME/models/LTX-2.5"
build/quench-ltx-mlx-pack q4 "$dir"
build/quench-ltx-mlx-pack q6 "$dir"
python3.15 tools/media_pack.py ltx-2.5-upscaler "$dir"

# After pausing clients and draining the service:
quench-build gpu --consumers-paused -- build/quench-media --model ltx-2.5 \
  --sampler mlx-q4 --image teapot.png --width 512 --height 512 --seconds 4 \
  --cache-image --prompt 'Steam rises from the spout...' --output steam-4s.mp4

quench-build gpu --consumers-paused -- build/quench-media --model ltx-2.5 \
  --sampler mlx-q4 --two-stage --image teapot.png --width 512 --height 512 \
  --seconds 4 --cache-image --prompt 'Steam rises from the spout...' \
  --output steam-4s-2stage.mp4
```

Use `--sampler auto` (default: prefers `mlx-q6`, then `mlx-q4`, else `sd`), `--sampler mlx-q6`, `--sampler mlx-q4`, `--sampler mlx-mixed`, or `--sampler sd` (exact `stable-diffusion.cpp` sampler and audio VAE). `--reference-decoder` remains unchanged for the original end-to-end provider baseline.

### Native MLX parity and benchmarks on December 15, 2026

All runs used a 48 GiB M5 Max (40-core GPU, 614 GB/s), fresh process per run, seed 42, 24 fps, 48 kHz stereo, prompt cache hits (`0.013–0.015 s`), and the `goldfish.png` teapot fixture (`--cache-image` unless text-only). Times are `/usr/bin/time -l` wall seconds from process launch through MP4 publication (excluding service isolation).

- **Weight packing parity (CPU vs direct GGUF dequantization):** `mlx-q6` cosine `0.99946–0.99974` (`rmse 0.00041–0.00089`), `mlx-q4` cosine `0.99058–0.99627` (`rmse 0.00154–0.00339`), zero NaNs across 6,779 packed entries.
- **1-step DiT velocity parity (`mlx-q6` vs `sd.cpp`):** text-only video cosine `0.997759`, audio cosine `0.999548`; image-key video cosine `0.980528` (frames 1–3 `0.9565` vs full FP32 `0.9613`), audio cosine `0.997106`.

| Case (`512 × 512`, `--image` unless noted) | Baseline `quench-media-m5` | Native MLX Q4 (1-stage) | Native MLX Q6 (1-stage) | Native MLX Q4 (`--two-stage`) | Native MLX Q6 (`--two-stage`) | Peak footprint (Q4 / Q6, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s (24 f) | 19.90 s (19.90 s/s) | **11.52 s** (11.52 s/s) | **13.34 s** (13.34 s/s) | **11.73 s** (11.73 s/s) | **13.13 s** (13.13 s/s) | 14.23 / 18.54 |
| 2 s (48 f) | 29.91 s (14.96 s/s) | **19.66 s (9.83 s/s)** | — | **18.60 s (9.30 s/s)** | — | 15.44 / — |
| 4 s (96 f) | 66.04 s (16.51 s/s) | **35.25 s (8.81 s/s)** | **45.62 s** (11.41 s/s) | **32.88 s (8.22 s/s)** | **34.56 s (8.64 s/s)** | 17.86 / 22.18 |
| 1 s text-only | 16.23 s (16.23 s/s) | **14.33 s** (14.33 s/s) | — | **12.00 s** (12.00 s/s) | — | 14.10 / — |

**Breakdown and health.** On 4 s `512 × 512` `mlx-q4`, single-stage spent 29.01 s in DiT (`3.39–3.69 s/step`), 1.00 s in native MLX audio decode and 4.99 s in native MLX video decode (1 GiB VAE cache); `--two-stage` spent 10.56 s in Stage 1 (`1.32 s/step`), 0.37 s in the 2× upscaler, 15.34 s in Stage 2 (`5.04–5.12 s/step`) and 5.97 s in combined audio+video decode. The 1 s single-stage `mlx-q4` run included a 0.23 s fresh image encode. All 13 MP4s in the final series (including a `--sampler sd` smoke check at 26.42 s) passed `tests/media_verify.py` with full distinct frame counts and 48 kHz stereo audio. System swap declined from 5,578.69 to 5,490.69 MiB across the full benchmark series with no thermal or performance warnings.

**Rejected `W4A8` Metal 4 NAX kernel and cache-cap tuning.** A Metal 4.0 MPP microbenchmark on the five dominant LTX video GEMM shapes (`[1024..3328] × [4096..16384]`) showed raw `int8 × int8 → int32` NAX reaches 90–107 TFLOPS (`1.74–1.90×` stock MLX `affine_q4` at `M=1024`), but stock MLX `affine_q4` already sustains 51–59 TFLOPS (matching raw FP16 NAX), while per-group-64 `W4A8` rescaling outside NAX drops throughput to 9–16 TFLOPS (`0.16–0.28×` MLX, cosine `0.99996`) due to register pressure and per-64 pipeline stalls. We kept MLX `affine_q4`/`q6`. Lowering the DiT cache cap from 6 to 2 GiB caused a 7–12.5 s regression from Metal allocator churn (`sys` time jumped from 7–15 s to 21–50 s); we kept 6 GiB with 1-block double-buffering.

### Server integration (`POST /v1/videos/generations`)

When started with `--video-model ltx-2.5="$HOME/models/LTX-2.5"`, [`quench-server`](server.md) validates the checkpoint at startup and runs `build/quench-media` as an isolated child process on `QL_LANE_VIDEO` (guaranteeing 100% GPU memory release on exit and prepending `/opt/homebrew/bin:/usr/local/bin` to `PATH` so `ffmpeg` muxing succeeds under macOS `launchd`).

- **Defaults & quality presets:** Defaults to `768×512`, `seconds: 2`, and `quality: "balanced"` (`mlx-q6` when packed; full-res single-stage at `<= 512×512`, two-stage above `512`). The presets use two stages only when the upscaler is installed, the width and height are multiples of 64 and the sampler is not `sd`; otherwise they run single-stage. If the preferred `mlx-q6` or `mlx-q4` file is missing, they use the other one, then `auto`. Use `"quality": "fast"` (`mlx-q4` two-stage) or `"quality": "high"` (`mlx-q6` single-stage full-res), or override `"sampler"` and `"two_stage"` directly.
- **Image-to-Video (`image_b64` & `init_image`):** `"image_b64"` accepts PNG/JPEG/HEIC (or `data:image/...;base64,...`) of up to 16,384 pixels a side and 50 megapixels and normalizes EXIF orientation, aspect-ratio center-crop, and resize to exact `W×H` via CoreGraphics/ImageIO before invoking `--image`. `"init_image": "flux2-klein"` (or `true`, with optional `"image_prompt"`, `"image_seed"`, `"return_first_frame": true`) renders frame 0 on `QL_LANE_IMAGE` and animates it on `QL_LANE_VIDEO` in a single request.
- **Verified on December 16, 2026 (`tests/video_i2v_test.py`, 48 GiB M5 Max):** One-shot `init_image: "flux2-klein"` → `ltx-2.5` (`768×512`, `2 s`, `quality: "high"`, `mlx-q6` single-stage) took `5.77 s` first frame + `41.03 s` video (`47.49 s` wall, verified `768×512` PNG + H.264 24 fps / 48 kHz stereo AAC MP4); explicit `512×512` data-URI `image_b64` → `768×512` crop (`balanced` preset, raw MP4) completed in `40.21 s`.

## Initial images and audio

With the default decoder, both media executables encode the starting image via native MLX `ltx_encode` (`src/ltx_decode.c`) once per invocation, including [batches](#resident-ltx-batches) (with `--two-stage`, the starting image is encoded at full resolution and at half resolution for Stage 1). The encoder extracts posterior means deterministically, while each clip still gets its own diffusion noise. Recheck this assumption before changing the model or provider.

To reuse the same image in later invocations, pass `--cache-image` on the first and subsequent runs. For example, after pausing clients and draining the service, run

```sh
quench-build gpu --consumers-paused -- build/quench-media-m5 --model ltx-2.5 \
  --image teapot.png --width 512 --height 512 --cache-image \
  --prompt 'Steam curls above the spout. We hear a gentle hiss.' \
  --seed 43 --output steam-43.mp4
```

**Privacy.** The optional [image cache](../src/ltx_cache.c) holds one normalized FP32 latent in `~/Library/Caches/com.deestiz.quench.ltx/image.bin`. It is private to the account (0600), unencrypted and can reveal the image. Delete the file to clear it. Omitting the flag leaves it untouched. The key includes decoded RGB bytes, dimensions, VAE file identity, graph and provider version. A miss or failed checksum triggers encoding. The prompt cache is independent. Dry runs bypass both caches.

**Timing.** On the `--sampler sd` path with mapped weights on a Mac with at least 48 GiB, the [runner](../src/ltx_generate.c) overlaps transformer loading with image encoding (retrying normal loading if preloading fails) and decodes audio on `sd.cpp` concurrently while MLX decodes video. On the default native MLX path (and on smaller Macs or with `--buffered-weights`), image encoding, sampling, audio VAE decoding and video VAE decoding run sequentially so MLX stages do not contend for Metal memory.

- `LTX image preparation` includes the wait for both the normalized frame and any concurrent preload. On a cache hit the transformer loads during sampling.
- `LTX sampling` ends when the video and audio latents are ready. Audio and video timings may overlap. Use `decode wall` for the elapsed time of the pair.
- Compare complete process times to include prompt work, frame preparation and MP4 writing. Overlap can increase peak memory.

### Image and audio measurements on December 15, 2026

The [M5 build](#m5-sampler) on a 48 GiB M5 Max ran the [two fixtures](#decoder-checks-on-december-14-2026) with mapped packed BF16, eight steps and 24 fps. We compared the installed binary from `cd41a003` against the updated runner. All timed exports used prompt hits and seed 42 unless noted. Each process ran from launch through MP4 publication, excluding Quench isolation and restoration. Peak RSS and physical footprint are the highest readings per row from macOS `time -l`. Both can miss mapped Metal allocations.

| Input | Previous | Updated | Peak RSS, GiB | Peak footprint, GiB |
| --- | ---: | ---: | ---: | ---: |
| Text 384 × 256, 1 s | 11.29, 8.07 s | 9.31, 7.72 s | 1.59 → 2.32 | 2.37 → 4.25 |
| Text 384 × 256, 2 s, seed 43 | 11.70 s | 10.89 s | 1.62 → 2.30 | 3.04 → 4.50 |
| Image 512 × 512, 1 s, disk reuse off | 25.44, 27.77 s | 23.52, 24.75 s | 3.81 → 3.81 | 3.40 → 4.38 |
| Same image, disk hits | Same baseline | 20.77, 20.10 s | 3.81 → 2.28 | 3.40 → 4.76 |
| Same image, three-clip batch, disk reuse off | [76.42 s earlier](#resident-ltx-batches) | 61.94 s | 4.36 → 3.58 | 4.07 → 4.60 |

**Text.** The one-second runs used previous, updated, updated, previous order. The first pair spent 5.15 and 3.71 s in step 1. In the closer second pair, step 1 took 2.07 s on the previous build and 2.11 s on the update. The export saved 0.35 s overall. Steps 2–8 took 4.41–4.43 s throughout. The two-second pair ran previous first. Combined decode on the new build took 0.95 s for one second and 1.60 s for two.

**Audio.** An instrumented run of the earlier one-second text graph spent 0.65 s decoding audio and 0.69 s decoding video. Splitting the graphs and running them serially took 1.56 s. Overlap reduced that to 0.96 s despite each decoder taking longer individually. Audio weight placement made little difference to elapsed time (0.94–0.95 s). Disk staging had the lowest observed footprint at 2.91 GiB versus 2.93–2.96 GiB with provider defaults and 3.75 GiB with CPU weights. We kept disk staging.

**Image.** After a prompt miss to prime the cache, the order was previous, updated, two disk hits, updated, previous. In two earlier instrumented runs the image encoder alone took 5.20 and 5.11 s. The updated preparation stage took 6.11 and 6.40 s including concurrent transformer loads of 2.06 and 2.46 s. Step 1 fell from 3.31–4.54 s to 1.86–1.90 s. The two disk hits needed 0.001 s each for preparation, then 5.01 and 3.51 s for step 1. Total time averaged 26.61 s previously, 24.14 s with overlap and 20.44 s with disk hits. Filesystem caching was uncontrolled. These short trials measure the combined changes.

**Batch.** Seeds 42, 43 and 42 shared one 6.45 s preparation with disk reuse off. The jobs took 18.50, 18.43 and 18.51 s after preparation. Footprint after each was 1383, 1091 and 1371 MiB. Including startup, the mean was 20.65 s per clip. The previous batch row comes from the earlier session below. It was not rerun in this comparison.

**Checks.** All 16 files including the priming run passed [stream checks](../tests/media_verify.py) with 24 distinct frames per second and 48 kHz stereo. Updated outputs matched the previous MP4s byte for byte, including the archived standalone seed 43 image run. [Frame and audio comparisons](../tests/ltx_compare.py) found identical RGB and audio in the single-export pairs. Swap declined from 9246 to 9222 MiB during the text series and from 9030 to 8717 MiB during the image series. Neither recorded thermal or performance warnings. Larger dimensions, longer clips and buffered performance remain unmeasured here.

## Resident LTX batches

Use `--batch` to render several clips in one exclusive GPU window. Both `quench-media` and `quench-media-m5` support it. Save this example as `clips.json` and use fresh output names on each run.

```json
[
  {"output": "pour-42.mp4", "seed": 42},
  {"output": "pour-43.mp4", "seed": 43},
  {"output": "steam.mp4", "prompt": "Steam curls above a cup of tea. A kettle whistles softly."}
]
```

```sh
build/quench-media-m5 --model ltx-2.5 --batch clips.json \
  --prompt 'Water pours into a white cup. We hear splashing.' --dry-run
# After pausing clients and draining the service
quench-build gpu --consumers-paused -- build/quench-media-m5 \
  --model ltx-2.5 --batch clips.json \
  --prompt 'Water pours into a white cup. We hear splashing.'
```

- Supply 1–16 objects in order. Each requires a new `.mp4` path. Paths are relative to the working directory and their parent directories must exist. The CLI checks all entries before inference. If a later render fails, the process stops and leaves completed files in place.
- Each job may override the command's prompt and seed. Every job needs a prompt from one of those sources. Seed defaults to 42. The dimensions, duration, optional initial image, weights, encoder and loading mode are shared. Omit `--output` and `--reference-decoder`. A dry run validates the manifest and graph inputs without loading weights.
- The [batch runner](../src/ltx_generate.c) encodes each distinct prompt once, closes the text context, then runs a fresh sampling graph and random sequence per clip. Duplicate prompts share immutable embeddings. With the current model each distinct pair costs 24 MiB, up to 384 MiB per batch. `--no-prompt-cache` disables disk reads and writes for embeddings. In-memory reuse still applies.
- With two or more jobs under `--sampler sd`, the provider reuses the diffusion model and the normalized starting frame, keeping the sampler open during intermediate MLX video decodes and closing it before the final decode. On the default native MLX path, the normalized starting frame is reused while each job opens and closes its DiT stage cleanly. Each MP4 is published independently. Separate invocations start fresh. Use single exports when memory is tight.
- `LTX job` measures each job from graph construction through MP4 publication, excluding the up-front prompt and image preparation phases. It reports process footprint at that point, which undercounts mapped weights. Use `/usr/bin/time -l` around the executable inside the wrapper for the entire batch.

### Resident batch checks on December 14–15, 2026

These earlier measurements predate the [image and audio changes](#initial-images-and-audio).

On a 48 GiB M5 Max with the [M5 backend](#m5-sampler), mapped packed BF16, eight steps, one second and 24 fps, both [fixtures](#decoder-checks-on-december-14-2026) ran once to prime the prompt cache. Each batch used seeds 42, 43, 42. Separate processes used 43 and 42 with prompt hits. For text the separate runs bracketed the batch. For the initial image both came after the batch. These are short trials with uncontrolled filesystem caches.

| Input | Separate processes | Three-clip batch | Mean per clip including startup, separate → batch | Peak footprint, separate → batch |
| --- | ---: | ---: | ---: | ---: |
| Text, 384 × 256 | 7.94, 8.24 s | 21.00 s | 8.09 → 7.00 s | 2.38 → 3.54 GiB |
| Initial image, 512 × 512 | 25.87, 25.27 s | 76.42 s | 25.57 → 25.47 s | 3.41 → 4.07 GiB |

Total times include process start through MP4 publication, excluding service isolation. The three in-process job times were 7.885, 6.458 and 6.618 s for text and 26.822, 26.004 and 23.546 s for the initial image. Step 1 fell from 1.92 to 0.66–0.67 s on text and from 3.23 to 1.80–1.98 s on the image. Other steps varied enough to erase most of the image gain. On that build, batching helped text variations. For this initial image, separate processes had a smaller peak footprint at similar speed.

With the same prompt, process footprint after jobs one and two was 782 and 724 MiB for text and 771 and 1906 MiB for the image. Peak RSS rose from 1.60 to 1.74 GiB and 3.81 to 4.36 GiB respectively. Separate-process peaks use the larger of the two runs. These macOS counters exclude some mapped Metal weights. System swap declined from 7132 to 6996 MiB with no thermal or performance warnings.

A third batch at 384 × 256 used the steam, water and steam prompts without an initial image, all at seed 42. The two distinct prompt misses took 10.42 and 1.36 s. The third job reused the first pair in memory. Total time was 36.23 s. Each of the nine batch outputs matched its corresponding standalone MP4 byte for byte, including after seed and prompt changes. All 16 files had 24 distinct frames and stereo 48 kHz audio. Longer clips, larger batches and other backends remain unmeasured.

## LTX prompt encoding

Start with the [pinned pack](#install). The four original files still work. For faster loading on a 48 GiB or larger Mac, prepare an aligned BF16 GGUF and a smaller file containing just the 258 audio and video connector tensors. This costs an additional 27.59 GB on disk. These offline steps keep the original files and refuse to replace an existing encoder. The connector tool checks both the input and output SHA-256 and reuses a verified result.

```sh
make build/quench-media build/quench-ltx-pack
dir="$HOME/models/LTX-2.5"
python3.15 tools/ltx_connector.py "$dir"
build/quench-ltx-pack bf16 "$dir"
```

- **Default** — use the packed BF16 pair when both files are readable and match the expected sizes. Otherwise use the original projected Gemma safetensors. The CLI reports the selected file, loading mode and prompt time. Keep each revision in a separate directory. Size checks at startup cannot detect same-size substitutions.
- **`--encoder packed`** requires the pair. **`--encoder bf16`** explicitly selects the original. To try Q8, run `build/quench-ltx-pack q8 "$dir"` once and select **`--encoder q8`**. The 15.04 GB Q8_0 GGUF uses the full transformer for its connectors. Quantization can change the picture and sound.
- **`--buffered-weights`** uses disk staging with a 16 GiB provider budget and defaults to the original BF16 file. On Macs below 48 GiB, weight loading always uses buffered reads. On larger Macs, Metal can read mapped GGUF parameters directly. The text and sampling graphs run in separate contexts, with respective budgets of 32 and 20 GiB for mapping. Safetensors text always uses buffered reads. The provider budgets exclude some allocations.
- **`--no-prompt-cache`** skips both reads and writes. Dry runs and the legacy `--reference-decoder` path bypass the cache. The legacy path always uses the original pack and rejects the new tuning flags.

### Prompt privacy and reuse

The [cache](../src/ltx_cache.c) stores the last eligible pair of FP32 connector outputs in `~/Library/Caches/com.deestiz.quench.ltx/prompt.bin`. It contains a digest and prompt-derived data that may reveal content. The file is private to the account (0600) and unencrypted. Delete it to clear the entry. Disabling reuse leaves any previous file intact.

Matching requires the same prompt bytes, dimensions, encoder graph, provider version tag and file identities for the encoder and projection weights. File identity includes device, inode, size and nanosecond modification and change times. A different seed, duration or initial image still runs the sampler and can reuse the prompt. Entries have fixed shapes of 4096 × 1024 and 2048 × 1024 (24 MiB combined). Other shapes bypass storage. A checksum failure or missing entry triggers fresh encoding. Writes publish atomically.

### Prompt and loading checks on December 14, 2026

On the 48 GiB M5 Max, each measurement started a fresh process with the [same two prompts](#decoder-checks-on-december-14-2026), seed 42, eight steps, 24 fps, one second and the same mux settings. A miss means the embedding cache missed. Filesystem caches were uncontrolled. The 384 × 256 baseline was rerun from `e5b0f6e`. The 512 × 512 baseline is the earlier measured clip from that build. Timings include process start through MP4 publication and exclude service isolation. Prompt time includes opening Gemma and its connectors or reading their cached output.

| Input and encoder | Prompt | Video decode | Total | Peak RSS | Peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text, previous MLX | included | 0.70 s | 55.94 s | 18.25 GiB | 20.18 GiB |
| Text, packed BF16 miss | 11.299 s | 0.70 s | 23.27 s | 1.88 GiB | 2.37 GiB |
| Text, packed BF16 hit | 0.013 s | 0.67 s | 9.19 s | 1.60 GiB | 2.39 GiB |
| Text, Q8 miss | 12.956 s | 0.70 s | 25.94 s | 1.93 GiB | 2.38 GiB |
| First frame, previous MLX | included | 1.53 s | 81.22 s | 17.76 GiB | 18.24 GiB |
| First frame, packed BF16 miss | 12.214 s | 1.48 s | 38.31 s | 3.88 GiB | 4.96 GiB |
| First frame, packed BF16 hit | 0.014 s | 1.52 s | 24.09 s | 3.75 GiB | 3.23 GiB |
| First frame, Q8 miss | 12.660 s | 1.47 s | 38.60 s | 3.74 GiB | 4.83 GiB |

**What worked.** The provider can bind the packed GGUF weights directly to Metal. Extracting the connectors keeps the full transformer out of the encoder context. The text graph releases its weights before sampling starts. Both packed BF16 misses and hits reproduced the complete earlier MP4s, including the stereo tracks. Compare with `cmp` and `tests/ltx_compare.py`. A repeat still samples all frames and audio.

**What failed.** Enabling mmap while keeping disk staging sped up a cached text run from 16.90 to 9.78 s but raised peak RSS from 15.82 to 27.98 GiB. Mapping the original safetensors directly left 246 tensors misaligned and weight preparation failed. Packing just the encoder still exceeded the recommended Metal working set when the full transformer was mapped for its connectors. With the separate connector file, the packed pair worked. A 16 GiB budget also failed the mapped Q8 workspace check. Buffered reads remain available for smaller machines.

**Quantization.** Q8 packing took 33.65 s and BF16 packing took 36.48 s, excluding connector extraction. Q8 changes the generated audio and video. Compared with the BF16 exports, RGB PSNR was 31.07 dB on text and 33.70 dB on the initial image (worst frames 30.59 and 26.71 dB). Pearson correlations of decoded stereo samples were 0.94 and 0.63. All six final clips had 24 distinct frames and stereo 48 kHz audio. Keep Q8 opt-in. These comparisons cover the two short fixtures only.

**Memory.** RSS and physical footprint are the process counters from macOS `/usr/bin/time -l`. Direct Metal mappings are not fully represented in those counters. The weights alone exceed the reported peaks. Do not treat these figures as total unified memory use or a minimum Mac configuration. Machine-wide swap declined from 8047 to 7807 MiB across the six final runs. No thermal or performance warnings were recorded.

## M5 sampler

To try the experimental Metal kernel, install the standard backend first, then build a second executable.

```sh
tools/build_media_backend.sh --m5
make build/quench-media-m5
```

Use `build/quench-media-m5` with the same LTX arguments and GPU isolation as above. The kernel is in the `stable-diffusion.cpp` library, so add `--sampler sd` when packed MLX weights are installed. Otherwise sampling runs in MLX and does not use it. Return to `build/quench-media` for the standard kernel. The installer patches an export of [ggml 5db9ef67](https://github.com/leejet/ggml/tree/5db9ef67837ac4595b7d1470ef8070bf6c69b0f3) and installs under `~/.local/share/quench/sd-bb5af6a8-m5`. For custom paths, set `SD_M5_PREFIX` for both commands and keep it separate from `SD_PREFIX`. The patch affects the library's tensor matrix multiplies, including those outside diffusion. Only LTX on M5 Max was measured. Keep using the standard build for FLUX.3 and other hardware.

The [Metal change](../tools/ggml-m5.patch) uses a 64 × 128 output tile for large matrices. Each group stages 64 K values per row instead of 32, writes four values together and synchronizes half as often for full tiles. Half-precision scratch space rises from 4 to 8 KiB per threadgroup on large tiles. Short projections use 2 KiB. The last tile skips reads past K and retains the original scalar path for partial dense inputs. All eight joint video and audio evaluations run.

Capture stderr from each executable in a separate log. With `--sampler sd`, the provider prints one timing per step. Step 1 can include bringing mapped weights into memory. Steps 2–8 help isolate repeated computation. Use the full command time to judge user-visible speed. Check each pair on CPU with

```sh
python3.15 tests/ltx_compare.py base.mp4 m5.mp4 --step-logs base.log m5.log
```

This mode requires byte-identical MP4s and eight ordered, positive step times in each log. Use a fresh process for each run. Check the uncached path too, since both binaries share the prompt cache.

### Short audio projections

The M5 build uses a 16 × 32 tile and two SIMD groups for Q4_K, Q5_K and Q6_K matrices with FP32 activations and up to 96 columns on the tensor path. At 24 fps the LTX audio stream has 27, 52, 77 or 102 latent ticks for one through four seconds. The first three fit the short path. The fourth uses the larger tile. The selection applies anywhere the provider sees those matrix types and shapes.

Both paths still stage 64 K values per row. One 256-value block always supplies four complete tiles for these three quantizations, so Metal can use a fixed reduction dimension. The general kernel still handles partial K tiles for other types. Large Q5_K projections now unpack two weights 32 lanes apart from the same low and high bit planes. The local Q4_K_M transformer stores 14.69 billion parameters as Q5_K.

**Isolated checks.** After building both providers, run the [matrix comparison](../tests/ltx_matmul_test.sh) in an approved GPU window with clients paused. The test uses the ggml headers from the pinned checkout created by the installer.

```sh
make build/ltx_matmul_test
quench-build gpu --consumers-paused -- sh tests/ltx_matmul_test.sh
```

The [test](../tests/ltx_matmul_test.c) compares all FP32 output bytes from the standard and M5 libraries for 66 synthetic products. It covers three quantizations, FP16 and FP32 activations, complete and partial tiles, both sides of the 96-column cutoff and repeated blocks. The previous M5 library also matched on this machine. The Metal pipeline log showed the short entry points for all three quantizations.

A separate timing probe multiplied a 2048 × 2048 Q5_K matrix by FP32 inputs on the M5 Max. We warmed each shape, timed four groups of six submissions with a synchronization after each group, then took the fastest group per process divided by six. In previous, updated, updated, previous order, mean times were 299 → 181 µs at 27 columns, 329 → 193 µs at 52 and 296 → 208 µs at 77. The 102-column result was mixed in early trials, so we kept the original tile there. These measurements include dispatch and synchronization.

**Rejected trials.** On the small text fixture, doubling the output tile width or height increased steps 2–8 to 9.58 or 7.41 s. Eight SIMD groups hurt large matrix throughput. Changing the order of tiles and doubling the reduction length gave no consistent improvement. Converting activations to FP16 cut steps 2–8 to 3.94 s but changed decoded audio, so the M5 patch retains the original activation types.

### Transformer checks on December 15, 2026

The comparison used the installed M5 build at `ca67d3fb` and the updated M5 patch with the same provider pins, mapped packed BF16, [fixtures](#decoder-checks-on-december-14-2026), seed 42, one second, 24 fps and eight steps. Each fixture ran once with the updated build and fresh conditioning, then four matched pairs in fresh processes with prompt hits and, for the teapot, image hits. A is the previous build and B is the update. Text ran ABBAABBA and image ran BAABBAAB. Filesystem caches were uncontrolled. Process times include loading and MP4 publication, excluding service isolation.

Means in seconds for the four cache hits per build. Step 1 includes bringing in mapped weights. Decode wall covers both audio and video.

| Input and M5 build | Prompt | Step 1 | Steps 2–8 | All eight | Video decode | Decode wall | Total | Individual totals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 384 × 256 text, previous | 0.013 | 2.355 | 4.477 | 6.831 | 0.897 | 0.953 | 8.08 | 7.50, 8.11, 7.80, 8.90 |
| 384 × 256 text, updated | 0.013 | 2.204 | 4.164 | 6.368 | 0.889 | 0.948 | 7.59 | 7.05, 7.17, 7.75, 8.39 |
| 512 × 512 image, previous | 0.012 | 3.314 | 13.783 | 17.097 | 1.659 | 1.659 | 19.08 | 18.25, 18.93, 19.60, 19.53 |
| 512 × 512 image, updated | 0.012 | 3.307 | 13.077 | 16.384 | 1.651 | 1.651 | 18.36 | 16.59, 18.68, 19.39, 18.78 |

All eight pairs finished sooner with the update. Steps 2–8 took 7.0% less time on text and 5.1% less with an image. Total times fell 6.0% and 3.8% respectively. All 18 MP4s matched the archived originals byte for byte. Each had 24 distinct frames and 48 kHz stereo. Decoded RGB and audio matched across all eight pairs. With fresh conditioning, the updated text and image exports took 20.72 and 30.13 s, including 10.59 and 10.52 s for the prompts. The image took 5.46 s to prepare.

Among the cache hits, maximum process footprint went from 3.46 to 3.70 GiB for text and 4.66 to 4.41 GiB for the image. Peak RSS went from 2.28 to 2.30 GiB and 2.25 to 2.29 GiB respectively. These macOS measurements undercount mapped GPU weights. Swap went from 7677.50 to 7678.69 MiB with no thermal or performance warnings. The single-seed comparisons cover one-second clips on the 48 GiB M5 Max. The short matrix tests cover longer audio lengths separately.

### Sampling checks on December 14, 2026

On the 48 GiB M5 Max, each [fixture](#decoder-checks-on-december-14-2026) ran for one second at 24 fps, seed 42, with mapped weights and packed BF16. After one M5 run with fresh prompt encoding per fixture, the order was standard, M5, M5, standard with prompt hits. Filesystem caches were uncontrolled. Total time includes process launch through MP4 publication.

Means of two prompt hits per build, in seconds. The two individual totals are in run order within each row.

| Input and build | Step 1 | Steps 2–8 | All eight | Video decode | Total | Both totals |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 512 × 512 initial image, standard | 4.072 | 12.613 | 16.685 | 1.465 | 24.490 | 24.09, 24.89 |
| 512 × 512 initial image, M5 | 3.655 | 11.572 | 15.227 | 1.461 | 22.950 | 23.10, 22.80 |
| 384 × 256 text, standard | 2.122 | 4.833 | 6.955 | 0.661 | 8.560 | 8.39, 8.73 |
| 384 × 256 text, M5 | 2.099 | 4.495 | 6.594 | 0.679 | 8.185 | 8.15, 8.22 |

All ten MP4s matched their archived packed BF16 originals byte for byte, including 24 distinct frames and 48 kHz stereo. Prompt hits took 11–17 ms. With fresh encoding, the M5 image run took 37.92 s (13.338 s prompt, cache off) and text took 21.63 s (10.677 s prompt, cache miss). These single runs are excluded from the averages. The two fixtures do not establish parity or speed for larger or longer videos.

The M5 kernel reduced mean eight-step time by 8.7% on the initial image and 5.2% on text. Full exports took 6.3% and 4.4% less time. Memory use was similar. Across the eight prompt hits, peak RSS and physical footprint ranged from 3.75–3.83 and 3.30–3.40 GiB on the image, and 1.59–1.60 and 2.37–2.38 GiB on text. These counters undercount mapped weights. Swap stayed at 5873 MiB with no thermal or performance warnings.

**Rejected variants.** A smaller output tile was competitive on text but inconsistent on the larger input. Double buffering used more shared memory with little benefit. Weight read-ahead and changing segmentation gave no clear win. Disabling Metal tensor operations roughly doubled the time for steps 2–8 on text and changed the output.

**Skipping steps changed the clip.** Conservative DBCache settings skipped nothing. Forcing three skips yielded 24.42 dB RGB PSNR and a decoded stereo sample correlation of 0.65 against the text reference. TaylorSeer prediction at step 4 yielded 25.34 dB and 0.70. Neither met the video threshold or preserved the soundtrack.

## LTX video decoder

With packed MLX weights (default), only prompt conditioning uses a `stable-diffusion.cpp` provider graph; first-frame encoding (`ltx_encode`), sampling (`ltx_dit.c`), audio decoding (`ltx_audio.c`) and video decoding (`ltx_decode.c`) all run in native MLX C. Under `--sampler sd`, separate provider graphs run text, eight joint sampling steps and audio while `ltx_encode` and `ltx_decode` handle the image/video VAE. Use `--reference-decoder` to reproduce the earlier end-to-end provider pipeline for comparison.

The new decoder uses the existing BF16 convolutional VAE file. It packs three neighboring frames into channels, rearranges the corresponding 3D filter taps, then runs MLX 2D convolutions. Batches share neighboring frames across their boundaries. Only the ends of the clip repeat an edge frame. Convolution operands are FP16. Residual additions, normalization and pixel conversion use FP32. Expect small rounding differences.

For a single clip the sampling context closes before MLX opens the VAE. [Batches](#resident-ltx-batches) retain the `--sampler sd` sampler between clips. The MLX cache limits are 1 GiB for video decoding (`ltx_decode`) and upscaling (`ltx_upscale`), 256 MiB for single-frame image encoding (`ltx_encode`), and 6 GiB for DiT sampling (`ltx_dit`). The provider memory budget controls placement and segmentation. It does not cap total process memory on a unified-memory Mac.

### Reproduce a comparison

Build with `make media-test`. In separate approved windows, run the same command twice with fresh filenames, adding `--reference-decoder` to the baseline. When packed MLX weights are installed, add `--sampler sd` to the candidate so that both runs use the same sampler and audio decoder. The two options cannot be combined in one command. Use a fresh process each time. Include `/usr/bin/time -l` **inside** the GPU wrapper to measure the command through MP4 publication. Compare the files on CPU.

```sh
python3.15 tests/media_verify.py candidate.mp4 1
python3.15 tests/ltx_compare.py reference.mp4 candidate.mp4
```

The second check uses NumPy and requires identical decoded audio, matching dimensions and frame counts, and RGB PSNR of at least 35 dB overall and 30 dB on the worst frame. These are regression thresholds for the paired exports. Compression differences contribute to the score.

### Decoder checks on December 14, 2026

48 GiB M5 Max, one fresh process per row, one second, 24 fps, seed 42, eight distilled steps. The same local model files and FFmpeg settings were used throughout. The small pair ran reference first. The larger pair reversed that order. Timings include load and MP4 writing, excluding service isolation and restoration. The reference decode interval is the provider's `vae_decode` operation. MLX timing includes opening the decoder weights, latent normalization, reconstruction and RGB packing. Peak RSS and peak physical footprint come from macOS `time -l` and cover the entire process.

| Input and pipeline | Video decode | Total | Peak RSS | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| 384 × 256 text, reference | 27.53 s | 98.50 s | 28.34 GiB | 32.34 GiB |
| 384 × 256 text, MLX | 1.28 s | 63.97 s | 17.87 GiB | 18.17 GiB |
| 512 × 512 first frame, MLX | 1.53 s | 81.22 s | 17.76 GiB | 18.24 GiB |
| 512 × 512 first frame, reference | 75.61 s | 141.17 s | 31.26 GiB | 32.66 GiB |

The larger export measured 40.95 dB RGB PSNR overall and 38.84 dB on its worst frame, with identical decoded audio. System swap increased by about 3.0 GiB and 1.4 GiB on the small and large reference runs respectively. It did not grow across either buffered run. No thermal or performance warnings were recorded.

The small reference matched the earlier corrected MP4 byte for byte. The new export had 40.73 dB RGB PSNR against that reference, with a worst frame of 39.73 dB and identical decoded audio. Memory mapping with the same 16 GiB weight budget produced the same MLX file in 53.15 s. Its physical footprint was similar (18.16 GiB) but peak RSS reached 31.30 GiB, so that build kept buffered reads. See [LTX prompt encoding](#ltx-prompt-encoding) for the subsequent direct mapping change. Both measures matter on this Mac because RSS includes resident file pages.

The baseline reached 27.53 GiB RSS during text loading alone. Before the prompt changes, the largest cost for the small clip was sampling and audio including weight loading (62.45 s). These are individual runs with uncontrolled filesystem cache state. They do not establish sustained throughput or memory bounds for longer videos.

The two prompts were

- “Close-up of a clear stream of water pouring from a cobalt blue teapot into a white cup. Ripples spread in the cup. Soft daylight, steady camera. We hear a distinct splash and continuous trickle of water.”
- “A locked-off close-up shot of a blue ceramic teapot with an orange goldfish painted on it. The camera slowly pushes in. A thin plume of white steam rises from the spout and curls in the sunlight. We hear a gentle hiss of steam and the quiet bubbling sound of boiling water.” The initial image was the archived Quench `goldfish.png` with SHA-256 `01dd51602a0c14f04e42cc5032f3b5d674e3834c34fb9ae9ff5873f5deb23143`.

## Local checks on December 14, 2026

The following initial runs used the original provider decoder before the MLX change.

48 GiB M5 Max, seed 42, fresh process per request. Times cover process startup through file publication, including model loads and compilation. They exclude service drain and restart. These are individual functional checks.

| Request | Wall time | Maximum resident set | Result |
| --- | ---: | ---: | --- |
| FLUX.3, 512 × 512, text | 23.74 s | 13.83 GiB | Blue porcelain teapot, orange goldfish, visible steam |
| FLUX.3, 512 × 512, one FLUX.2 reference | 15.59 s | 15.56 GiB | Green glaze, fish and handle placement preserved |
| LTX, 384 × 256, text, one second | 77.84 s | 30.06 GiB | Water pouring into a cup. 24 distinct frames and 48 kHz stereo |
| LTX, 512 × 512, FLUX.2 reference, one second | 167.25 s | 31.39 GiB | Teapot and fish recognizable, steam visible. 24 distinct frames and 48 kHz stereo |

**What changed after the first exports.** The LTX runs above supplied 25 frames and 50,400 samples per channel. Ending the mux at the shortest stream left 0.9813 s of quiet audio (−62.0 and −57.4 dBFS RMS, respectively) for one second of video. The final writer fits the PCM to the requested duration and adjusts the level before encoding. Repeating the 384 × 256 prompt on the final writer took 81.94 s (33.67 GiB maximum resident set). Both tracks started at zero and lasted 1.000 s. The decoded stereo track measured −26.1 dBFS RMS. The larger reference run predates the audio adjustment.

**Limits.** Machine-wide swap rose from about 6.7 GiB before the video checks to about 12.2 GiB during the larger run. The previous pipeline spent substantial time in the convolutional VAE after step 8. See the [new decoder results](#decoder-checks-on-december-14-2026) above. Longer runs and the upper size bounds have no real-weight coverage. Two image references passed request construction only. Track checks do not establish sound quality or alignment of individual events.
