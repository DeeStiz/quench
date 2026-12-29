# Generate or edit a still image

For FLUX.3 Image Klein and video generation with audio, use [quench-media](media.md).

`build/quench-image` and `build/quench_image_lane.dylib` run [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) on Apple Silicon. Run `quench-image` as a standalone CLI, or register the checkpoint on [`quench-server`](server.md) with `--image-model flux2-klein="$HOME/models/FLUX.2-klein-4B"` to serve `POST /v1/images/generations`, `POST /v1/images/edits`, and one-shot video first frames (`init_image: "flux2-klein"` on `/v1/videos/generations`). The server loads `quench_image_lane.dylib` dynamically so `libmlxc` stays out of `quench-server`'s link dependencies, keeps stages resident by default (or releases them per request with `--image-staged`), and runs all MLX calls on a dedicated worker thread to preserve MLX stream affinity across concurrent HTTP workers.

## Prepare once

Install Jansson and MLX C from Homebrew. The downloader uses Python 3.15, NumPy and curl. It downloads about 16 GB of unmodified BF16 weights and supporting files. It checks the pinned revision and each file digest, skips matching files, and refuses to replace a mismatch. The checkpoint is Apache-2.0 licensed. See its downloaded `LICENSE.md`.

```sh
brew install jansson mlx-c
KLEIN="$HOME/models/FLUX.2-klein-4B"
python3.15 tools/klein_pack.py "$KLEIN"
make build/quench-image build/quench_image_lane.dylib
build/quench-image --dry-run --prompt 'a blue teapot'
```

The default model name `flux2-klein` selects this directory. Use `--model DIR` for another copy of the same revision. The loader expects the original `tokenizer`, `text_encoder`, `transformer` and `vae` subdirectories. A dry run checks prompt tokenization, dimensions and any supplied image. It skips the neural networks.

## Generate and edit

If a background Quench service already holds the GPU, obtain an [exclusive GPU window](../AGENTS.md), pause clients and drain requests before using the wrapper below. It stops an idle managed Quench service and restores it after the command. Check health before resuming clients. On a standalone Mac with no running inference engine, run the binary directly.

```sh
quench-build gpu --consumers-paused -- build/quench-image \
  --prompt 'A studio photograph of a cobalt blue ceramic teapot with a hand-painted orange goldfish on its side, pale oak table, soft daylight' \
  --width 512 --height 512 --seed 42 --output teapot.png
quench-build gpu --consumers-paused -- build/quench-image \
  --image teapot.png --prompt 'Change the blue glaze to emerald green. Keep the orange goldfish and the background.' \
  --output green.png
curl -fsS http://127.0.0.1:8090/health
```

- Width and height default to 512. Each must be a multiple of 16 between 256 and 2048 (up to 2K). Above `1024×1024`, [`src/klein_vae.c`](../src/klein_vae.c) switches automatically to a `2×2` overlapping tiled VAE decode (`144×144` latent tiles with 256-pixel feathered blending), cutting `2048×2048` peak MLX memory from `67.71 GiB` to `31.67 GiB` (`46.0 s` total / `13.95 s` decode on M5 Max). The seed defaults to 42. Quench uses its own normal noise generator. Matching a seed across engines does not guarantee the same noise.
- Editing takes one upright, same-size JPEG or PNG. Flattened transparency uses a white background. Pass the same width and height again when editing a non-default size. The model can alter details outside the requested change.
- Output is an opaque sRGB PNG. Choose a fresh path in an existing directory on a filesystem supporting hard links. The CLI publishes only a fully written file.
- The prompt including the Qwen3 chat template must fit 512 tokens. The distilled model runs four evaluations without classifier-free guidance. This path has no negative prompt, LoRA, mask, multi-reference input or video support.

## Implementation

The CLI builds the graph in C. [MLX C](https://github.com/ml-explore/mlx-c) supplies tensor operations and Metal execution (linked by the image and `quench-media` targets, never by `quench-server`). [The array helpers](../src/klein_tensor.c) retain temporary handles until a block finishes. The program releases each stage's checkpoint before opening the next one.

1. [The Qwen3 encoder](../src/klein_text.c) uses Quench's BPE tokenizer, the no-thinking template and hidden states after layers 9, 18 and 27. Padded queries remain part of the context. Padding keys are masked.
2. [The autoencoder](../src/klein_vae.c) encodes a reference into the posterior mean, packs two-by-two patches and applies the checkpoint's normalization. Reference tokens carry time coordinate 10.
3. [Klein](../src/klein_dit.c) takes the resolution-dependent time shift and uses [Quench flow](../src/flow.c) for the initial noise and time grid. Each evaluation runs five paired blocks and twenty single-stream blocks. Only the generated tokens advance in the FP32 Euler update.
4. The autoencoder reverses normalization and packing, then decodes RGB. [ImageIO](../src/image_io.c) handles file conversion. The printed peak counts MLX memory only. The timing starts after tokenization and reference file reading.

The implementation follows the [Diffusers Klein pipeline](https://github.com/huggingface/diffusers/blob/53daeb594cfd53bc3ed709a1ef1ae8c8ac0d506d/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py) and [FLUX.2 transformer](https://github.com/huggingface/diffusers/blob/53daeb594cfd53bc3ed709a1ef1ae8c8ac0d506d/src/diffusers/models/transformers/transformer_flux2.py).

## MLX C compatibility

Klein and LTX share the attention adapter in [klein_tensor.c](../src/klein_tensor.c). Some Homebrew revisions of mlx-c 0.8.0 add a `window_size` parameter. The adapter selects the signature from the installed header and passes `-1` for full attention when that parameter exists. Keep the headers and runtime library from the same installation. Rebuild both targets after changing MLX C.

## Checks

```sh
KLEIN_MODEL="$HOME/models/FLUX.2-klein-4B" make image-test
make portable-test
make build/klein_probe
# Use the MLX-LM, NumPy and tokenizers test environment in an approved window.
quench-build gpu --consumers-paused -- \
  "$HOME/.local/share/omlx-python315/0.8.5/bin/python" tests/klein_parity.py "$KLEIN"
```

`image-test` checks the time grid, coordinate axes, masked and unrestricted attention, option validation and output protection on CPU. Setting `KLEIN_MODEL` adds tokenizer fixtures. The [encoder comparison](../tests/klein_parity.py) runs the native probe and MLX-LM sequentially and checks all three taps, scoring real and padded rows separately. It covers the text stage only.
