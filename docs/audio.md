# Audio modules and the ACE-Music audio decoder

The decoder is part of [quench-music](ace-music.md). Before [the merge](https://github.com/DeeStiz/quench/commit/a71bb64076e68f3dea99730d6704aed125cb391c), the CPU checks passed and so did eight synthetic GPU decoder cases at ≥108 dB SNR. The shared-session test also matched isolated PCM. The [integrated GPU tests](ace-music.md#validation-levels) now cover a synthetic comparison and a 12-second real checkpoint run.

On [three real latents](archive/adapter-qualification.md#full-music-pipeline), fast versus FP32 decoding measured 61.86–64.12 dB SNR. The drum peak reached 1.021 in FP32 and 1.022 with the fast decoder. Check peak amplitude as well as finiteness before playback.

## Files

| File | Role | ACE-specific |
| --- | --- | --- |
| `src/audio_dsp.metal` | `qa_conv2d_f32` (implicit-GEMM ordinary and transposed 2-D convolutions, 64x64 simdgroup-matrix tiles, one grid z per stride phase, bias plus a residual that can be nearest-upsampled), `qa_conv2d_fast` (mixed-precision M5 tensor kernel for `--fast-decoder`), `qa_conv2d_narrow_f32` (8 or fewer output channels), `qa_activation_f32` (Snake per channel or per bin, SiLU, GELU-tanh, tanh, leaky ReLU, ELU), `qa_swap_axes_f32` | no |
| `src/audio_dsp.{h,c}` | Op recorders over the shared stage runtime, the signature table (`qa_dsp_register`), `qa_submit`, and the CPU inverse STFT (vDSP DFT, `torch.istft(center=True)` overlap-add, any window, n = f * 2^k) | no |
| `src/audio_io.{h,c}` | RIFF WAV writer: PCM16, PCM24 or float32, any channel count and rate, streamed appends, header fixup on close (placeholders when the output is a pipe) | no |
| `src/ace_decoder.{h,c}` | Config and manifest check, weight loading, the decoder graph, and upstream's `iter_pcm` chunking with `start_sample` | yes |
| `src/decode_main.c` | `build/quench-decode` | yes |
| `mk/audio.mk` | AIR, binaries, test targets | |

Tensors are F32 and channels last (`[batch, height, width, channels]`). A 1-D signal uses
width 1. The audio sources are not in `ENGINE_SOURCES` because they link Accelerate. A binary
that hosts the decoder adds `$(AUDIO_OBJECTS)` and `$(AUDIO_LIBS)`.

The iSTFT runs on the CPU. Each chunk needs 1,024 inverse FFTs of 4,096 points plus a short
overlap-add, a few milliseconds with vDSP. A Metal FFT would add code and risk without a
measurable gain, because the convolutions are orders of magnitude more work. The spectrum is
read in place from the shared buffer.

## Decoder

The decoder ports upstream `acemusic/backend/mlx/audio_decoder.py` at 7a47038, its FP32
`mx.conv2d` path:

1. A Snake bottleneck: latent -> 64·width.
2. A swap of `[T, 8·width, 8]` to `[T, 8 bins, 8·width]`.
3. `pre_split_block`, then the channel halves become the left and right batch entries.
4. Seven `decoder_stream` blocks.
5. A 7x7 head producing (real, imaginary) for 2,048 bins.
6. An inverse FFT with a zero Nyquist bin, then a centred overlap-add with a periodic Hann
   window, FFT 4096, hop 480.

Each block computes `projection(x)` at the input resolution, then Snake (one alpha/inverse-beta
per bin, applied twice), conv1 3x3, and a transposed convolution (ConvTranspose2d semantics,
kernel `max(3, 2s)`, padding `(k - s) / 2`). The transposed convolution's bias and the
nearest-upsampled shortcut are added in its epilogue.

Chunking matches `iter_pcm` exactly:

- Starts are `range(0, total - chunk + 1, chunk - overlap)`, plus an end-aligned start when
  needed.
- Every chunk except the last stops `overlap / 2` frames early.
- Decoding begins at `start_sample`, and chunks that end at or before it are skipped.

Quench now limits each chunk to the latent frames that can affect the requested samples. It traces the interval back through the centred overlap-add, the 7×7 head, seven upsampling blocks and the pre-split block. Keeping whole frames preserves the FFT hop and convolution phases. Output chunk boundaries and zero padding are unchanged. [Decoder timings and exact replay](archive/adapter-qualification.md#decoder-work).

Quench defaults to the F32 path. With `--fast-decoder`, the M5 tensor kernel uses half-precision activation and weight operands for convolutions with input channels divisible by 16 and output channels divisible by 64. Accumulation, bias, residuals, tensor storage, the narrow spectral head and inverse STFT stay F32. Upstream defaults to FP16 and follows a different rounding schedule.

Use the default for reference comparisons. See [decoder timings](archive/adapter-qualification.md#mixed-precision-audio) and [sample differences on three real latents](archive/adapter-qualification.md#full-music-pipeline). The option affects neither the LM nor the DiT. In C, call `ace_decoder_fast(decoder, 1)` after opening the decoder and before decoding.

**Lifecycle.** The host calls `stage_open` once, then `ace_decoder_open`. The decoder copies its
weights into stage buffers (0.69 GiB real) and allocates scratch for one chunk (about 3 GiB at
width 128, chunk 128; 113 MiB at the test width 4). The runtime cannot free single buffers, so
this memory stays until `stage_close`. Each chunk is one synchronous submission that is
appended after the current op list and then truncated back. Do not run it while another module
has a pending submission.

```
build/quench-decode --model ~/models/ACE-Music-V1-Flash/decoder --check   # headers only, no GPU
build/quench-decode --model DIR --latent latent.npy -o|--output out.wav [--metallib PATH] [--pcm16|--pcm24] [--fast-decoder] [--start-sample N]
```

## Tests

- `make audio-test` (CPU only) checks:
  - the signature table against `audio_dsp.metal` (the repo's MSL parser) and the registry;
  - irfft and overlap-add against float64 NumPy (within 2.7e-7 of peak) over 5 sizes and
    windows, plus an STFT round trip (9.6e-7);
  - 36 WAV files parsed back exactly with an independent RIFF parser and `wave`;
  - the decoder graph replayed in float64 NumPy against upstream's MLX decoder (112.5 dB on
    the single-chunk cases);
  - the manifest against the synthetic headers and the real checkpoint headers (76 tensors,
    all shapes), plus rejection of damaged headers and configs.
- `make audio-gpu-test` runs on the GPU with MB-sized synthetic buffers:
  - Kernels against float64 NumPy: 10 convolution shapes within 3.1e-7 of peak (ordinary,
    1-D, narrow, strides (2,2), (1,2), (1,4) and (2,3)), activations within 9e-8, swap exact.
  - `audio_ace_parity_test.py`: `quench-decode` against upstream on 8 cases. The cases cover
    one chunk, three chunks with an end-aligned last chunk, starts inside and past chunk 0's
    stable range, a short window, an exact hop multiple, and a 24/6 chunk config. The gates
    are SNR >= 100 dB, max error <= 1e-4 of peak, and PCM16 within 1 LSB. All eight synthetic cases passed. See the [validation scope](ace-music.md#validation-levels).

The upstream oracle (`tests/audio_ace_reference.py`) runs MLX on the CPU device with
`dtype=float32`. Three upstream custom Metal kernels are replaced by the same math in array ops:
`snake_per_frequency`, `interleave_frequency_phases`, and the overlap-add (with the irfft moved
off `stream=mx.gpu`). The rest is upstream's code. The upstream code is never vendored or
imported by the engine.

The synthetic models keep the real tensor names and structure at width 4 (chunk 128/32) and
width 8 (chunk 24/6).
