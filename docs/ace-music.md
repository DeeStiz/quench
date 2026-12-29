# ACE-Music-V1-Flash in Quench

[Commit `a71bb64`](https://github.com/DeeStiz/quench/commit/a71bb64076e68f3dea99730d6704aed125cb391c) merged the experimental `build/quench-music` CLI. It connects a Qwen3.5 LM, [flow solver and timeline](ace-flow.md), [DiT](ace-dit.md) and [audio decoder](audio.md). The integrated CPU dry run passed. The [integrated GPU test](#validation-levels) passed and a short run exercised all three real checkpoints. ACE-Music runs from the command line only and has no server route.

For the latest real-weight evidence see [piano, drums and strings](archive/adapter-qualification.md#full-music-pipeline). Both speed options change samples and default to off. The drum render exceeded full scale even in FP32. Independent upstream comparison and listening on longer tracks are still open.

## CPU quick check

With the local Apple-silicon checkpoint layout below, these commands validate component headers and serialize the LM prompt without generating audio.

```sh
ACE="$HOME/models/ACE-Music-V1-Flash"
make build/quench-music build/quench-dit build/quench-decode
build/quench-dit --model "$ACE/dit" --check
build/quench-decode --model "$ACE/decoder" --check
build/quench-music --model "$ACE" --caption "Solo piano in 3/4" --dry-run --dump build/ace-dry
cat build/ace-dry/lm.json
```

Supply `--plan FILE` to exercise plan parsing, duration rewriting, the music prefix and DiT conditioning too. `--codes FILE` requires a plan. GPU runs also require `build/stages.metallib` and the [GPU procedure](../AGENTS.md).

Checkpoint: `ACE-Music/ACE-Music-V1-Flash@cbb0eeb497e34a60f384457fe0ba91754ed1bcf6` in
`~/models/ACE-Music-V1-Flash` (Apple-silicon set: `lm/`, `drafter/`, `dit/`, `decoder/`;
the vLLM-only `lm-int*`/`lm-fp8` folders are not fetched). Weights license: ACE Music v1 Flash
Community License (commercial use allowed under its section 4; converted weights are Model
Derivatives). Reference code: `github.com/ACE-Music/ACE-Music-V1-Flash@7a47038` (Apache-2.0),
used as a test oracle only, never on the inference path.

## Pipeline

The checkpoint provides the following components. Quench skips the ABC score and the ACE drafter. Its first DiT window is 256 frames. The subsequent full windows are 768 frames.

1. Looped language model (`lm/`, `lm/loop/`): prompt -> plan (`<think>` YAML) -> optional ABC
   score -> music tokens (25 per second, 32,768 codes `<|00000|>`..`<|32767|>`). Each stage
   restricts the output head (plan: block music codes; abc: block from `<|endoftext|>` up;
   music: allow codes + stop IDs only).
2. Upstream-only ACE DSpark drafter (`drafter/`): block-8 draft model reading 5 target hidden taps; taps depend on
   loop depth (`target_layer_ids_by_depth`).
3. DiT (`dit/`): music codes + caption + lyrics -> 128-channel latent at 25 frames/s, flow
   matching, one 768-frame (30.72 s) window at a time; later windows re-render 256 frames and add
   512.
4. Audio decoder (`decoder/`): latent -> spectrum (convolutional, F32 weights) -> iSTFT
   (FFT 4096, hop 480) -> 48 kHz stereo; 1,920 samples per latent frame, 128-frame chunks with
   32-frame overlap.

## Checkpoint layout (from the safetensors headers)

LM (`Qwen3_5ForConditionalGeneration`, text only, BF16, 320 tensors): hidden 2048, 24 layers,
`full_attention` every 4th (6 attention, 18 GatedDeltaNet), attention 8 q / 2 kv heads,
head_dim 256, gated output (`q_proj` 4096 = query + gate), partial rotary 0.25 (64 channels,
interleaved mrope [11, 11, 10], theta 1e7), offset RMSNorm (`1 + w`), GDN 16 key / 16 value
heads of 128, conv kernel 4, MLP 6144, vocab 280,845, tied embeddings.
Loop sidecar: layout 8/8/8, default depth 2 (1-3 allowed), `orthoinj`, eps 1e-6; tensors
`projection.weight` [2048, 2048], `dt_bias` [2048], `log_a` [2048]. No `initial_state` table
ships, so upstream draws `normal((24576, 2048), bf16, key 42) / sqrt(2048)`; Quench reads it from
`lm/loop/initial_state.safetensors`. [The sidecar tool](../tools/ace_loop_initial_state.py) writes this table. Its row count limits the looped LM context. CPU prompt dry runs do not need the table.

Loop boundary (upstream `acemusic/lm/flash_loop.py`), before the first core layer of each visit:

    step = softplus(dt_bias); scale = bf16(step); decay = bf16(exp(-step * exp(log_a)))
    first visit:  write = (h @ projection^T) * scale; state = initial[pos .. pos + rows]
    later visits: state = h
    retained = state * decay
    orthoinj:     retained -= (<retained, write> / (<write, write> + eps)) * write   (F32)
    h = retained + write

Logical layers: 0-7, then 8-15 `depth` times, then 16-23 (16 + 8 * depth visits). Each visit
keeps its own KV, convolution and recurrent state; weights exist once.

Drafter (`Qwen3DSparkModel`, BF16, 64 tensors): 5 full-attention layers (hidden 2048, 8/2
heads, head_dim 256), own `embed_tokens` and `lm_head` [280845, 2048], `fc` [2048, 10240]
(5 taps), Markov head `markov_w1`/`markov_w2` [280845, 256], confidence head [1, 2304],
mask token 248077.

DiT (BF16 + F32, 1,003 tensors): 24-layer bidirectional hybrid tower (hidden 2048, same
layer pattern as the LM), two 24-layer 1024-wide text encoders (`prompt_encoder`,
`lyrics_encoder`, vocab 248,320) with null embeddings, music-code embedding [32768, 512] ->
2048, time embedding, `proj_in` [2048, 8192, 1], `flow_head` [128, 2048], refiner constants on
layers 18-23, `silence_latents` [1, 10000, 128].

Decoder (F32, 76 tensors): bottleneck 128 -> 8192, `pre_split_block`, 7 `decoder_stream`
blocks (3x3 conv, 4x4 transposed conv, 1024 channels, snake activations), `output_conv`
[2, 7, 7, 128].

## Module boundaries

Reusable pieces live in their own files and register their kernels through
`qd_register_signatures` (`src/graph_ir.h`); each module adds a `mk/<module>.mk` fragment.
Existing kernels keep their entry points and numerics; new shapes get new, parameterized entry
points.

| Layer | Files | Reused by |
| --- | --- | --- |
| Qwen3.5 hybrid block ops: BF16 linear, offset RMSNorm, partial RoPE, gated GQA attention (causal + bidirectional), parameterized GatedDeltaNet | `src/layer_ops.metal`, `src/layer_ops.{h,c}` | LM, DiT tower and text encoders |
| Qwen3.5 LM adapter with optional loop sidecar (`QD_ARCH_QWEN35`), stage head restriction, hidden taps | `src/qwen35.{h,c}`, `src/qwen35_config.c`, `src/qwen35_forward.{h,c}` | plain Qwen3.5/Qwen3.8/MoE, Dust 9B, Sabi-Noema LoopRes, ACE LM |
| Stage session: one stage device that several components borrow (`qd_engine_open_in_session`) | `src/stage_session.{h,c}` | LM, DiT, decoder in one process |
| ACE stage heads as engine head restrictions (plan, abc, music) | `src/ace_head.{h,c}` | ACE LM stages |
| Flow matching: time schedules, Euler / AB3, APG and CFG guidance, seeded noise | `src/flow.{h,c}` | DiT, FLUX.2 Klein (`quench-image`, `quench_image_lane.dylib`) |
| Audio DSP: conv / transposed conv, snake, iSTFT, overlap-add; WAV/PCM output | `src/audio_dsp.{h,c,metal}`, `src/audio_io.{h,c}` | ACE decoder, `quench-speech`, `quench-tts`, `quench_voice_lane.dylib` |
| CPU sampling over an engine's last-row logits (windowed penalty, temperature, top-k, top-p) | `src/logit_sampler.{h,c}` | any pipeline that samples on the host |
| ACE components and pipeline: stage prompts and masks, plan YAML subset and DiT condition text (`ace_condition`), DiT, decoder, window schedule and PCM timeline (`ace_timeline`), `quench-music` CLI | `src/ace_*.{h,c}`, `src/music_main.c`, `mk/ace_music.mk` | ACE only |

The token-in/token-out adapter boundary (`qd_adapter_ops`) carries only the language model. The
DiT and the decoder are component APIs composed by the standalone music pipeline, separate from
the server's speech and media lanes.

## One process, one stage device

The stage device (`src/stage_device.m`) is process-wide. A host that runs the LM, the DiT
and the decoder together opens a `qd_stage_session` on a metallib with every component's
kernels and opens the components on it: `qd_engine_open_in_session` for engines (the Qwen3.5
adapter implements `open_in_session`), `qd_stage_session_borrow` / `_return` around modules
without an engine entry point (`ace_decoder_open` / `_close`). While a session is open,
`qd_engine_open` and a second session are refused, and the session will not close while
anything still borrows it. Each component records its ops after the device's current op
list, runs that range and truncates back, so it never runs or drops another component's
recorded ops; calls are single-threaded. The device cannot free single buffers, so every
component's weights and scratch stay resident until the session closes, including after the
component closes: size and order components for the whole session.

`make qwen35-session-test` (GPU, tiny fixtures) interleaves two Qwen3.5 engines (plain and
looped) and a small audio decoder on one session for three rounds, with another component's
op pending during two of them, and requires bit-identical IDs, logits, taps and PCM to each
component on a device of its own.

## build/quench-music

One process, one stage session: the Qwen3.5 engine (`qd_engine_open_in_session`), the DiT
(`ace_dit_open_in_session`) and the decoder (borrowed around `ace_decoder_open`), opened in that
order and resident until exit.

    build/quench-music --model ~/models/ACE-Music-V1-Flash --caption "..." --lyrics "..." -o song.wav
                 [--seed N] [--greedy] [--plan FILE] [--codes FILE] [--max-duration S]
                 [--steps N --sampler ab3 --cfg 1 --redo 16] [--fast-dit] [--fast-decoder] [--dump DIR] [--dry-run]

`--fast-dit` uses [tiled BF16 projections](ace-dit.md#numerics) during conditioning and denoising. It can change the song latent and the WAV even with the same seed and music codes. The [full pipeline comparison](archive/adapter-qualification.md#full-music-pipeline) holds decoder precision fixed.

`--fast-decoder` opts into [mixed-precision convolutions](audio.md#decoder) for audio reconstruction. It changes the WAV samples and leaves the plan, codes and latent computation alone. Omit it to retain the FP32 reference path.

1. Prompt: `ace_prepare_user_prompt` + "\n\n# Reference\nnone\nuse_abc: false" +
   `ace_build_chat_prompt`, encoded with the LM tokenizer (special tokens recognized).
2. Plan stage (plan head, stops `</think>`, EOS, `<|im_end|>`; at most 1,024 IDs): the text
   through `</think>` must parse (`ace_parse_plan`) and carry a numeric duration, else the
   stage is retried with seed + 1,000,003 per attempt, up to 5 (greedy: once). The DiT duration
   is upstream's automatic one (max(30, min(plan, 600))) capped at `--max-duration`; when it
   differs from the plan's, the plan's duration value is rewritten (`replace_cot_duration`).
3. Music stage: chat + plan + "\n\n" re-encoded; music head; stops EOS / `<|im_end|>`; budget
   floor(25 x max duration) codes (15,000 by default).
4. Condition: `format_condition` texts (plan caption or the user's, bpm, metre, key,
   ceil(duration), language line) encoded with the DiT tokenizer and truncated to 512 / 2,048.
5. Windows: `ace_song_next` with every code known (first 256 frames, then 512 new with a 256-frame
   overlap, redo 16), each rendered by `ace_dit_generate` with the song's noise (seeded
   SplitMix64 normals or `--noise`), decoded from the first unpublished sample, and accepted by
   `ace_song_accept` (upstream `Timeline.accept`: linear cross-fade of the pending tail,
   publication up to the window's stable boundary); `ace_song_finish` publishes the rest. Staged
   rendering publishes the same PCM as the streamed schedule: the window boundaries are the
   same and a final window publishes what a non-final one leaves pending.

Sampling: upstream's defaults per stage (plan T 1.0, top-k 30, top-p 0.9; music T 1.0, top-k 100,
top-p 0.95, penalty 1.2 over the last 50 IDs; `--plan-sampling` / `--music-sampling` override),
drawn on the CPU from the engine's BF16 logits restricted to the stage head
(`src/logit_sampler.h`); seeds: plan = seed (+ retries), music = seed + 1. `--greedy` uses the
engine's restricted argmax.

Differences from upstream, all deliberate and documented in the CLI: no ABC stage
(`use_abc: false`; upstream's default writes a score first), no DSpark drafter, no "given"
plan fields (bpm, key, metre, duration forced into the plan), a different random generator
(sampled IDs and the DiT noise never equal upstream's for a seed), the plan YAML subset of
`src/ace_condition.h` (block scalars, flow collections, anchors, tags and multi-line quoted
scalars are refused as an unusable plan), `--language` (default en) where upstream would run
py3langid on the lyrics, and staged rather than concurrent LM/audio execution.

## Validation status (quench-music)

CPU, passing: `make ace-music-test` (`quench-music --dry-run` on 7 cases: LM prompt IDs, music
prefix IDs, plan rewrite, DiT duration, caption/lyric texts and DiT IDs equal upstream's
contract + conditions + HF tokenizers, from the real checkpoint's tokenizer files),
`make ace-condition-test` (82 plans parsed as PyYAML does, 6 rejected as upstream rejects them, 6
outside the subset refused, 996 condition texts byte-exact), `make ace-timeline-test` (the PCM
timeline publishes upstream `Timeline`'s PCM bit for bit over 20 windows of 8 songs).

GPU, passing (`make ace-music-gpu-test`, tiny random fixtures: a looped LM with
the real 280,845-ID vocabulary, a DiT with the real 248,320-ID text vocabulary, a width-4
decoder): plan and music IDs against `qwen35_cli` under the same heads, the song latent bit for bit against
`quench-dit --request` with `"stream": true` in the request JSON, windows and WAV against upstream's `Timeline` and MLX decoder
(SNR >= 100 dB), `--codes` reproducing the WAV byte for byte, and sampling reproducibility.

## Synthetic Qwen3.5 parity gates

Quench's Qwen3.5 adapter and MLX's BF16 reference are two BF16 implementations, each a few
percent (relative max logit error) from float32 arithmetic on the same weights, and on the
random tiny fixture many greedy steps have top-2 gaps inside that error. Exact ID equality
with the BF16 reference is therefore not a gate. `make qwen35-parity-test` runs Quench (GPU,
under `tests/qwen35_gpu_guard.sh`), then measures it on its own trajectory against the
upstream model cast to float32 on the CPU (`tests/qwen35_oracle.py`), with MLX BF16's distance
from float32 on the same contexts as the yardstick: logit error (median within 1.25x and
largest within 1.5x of MLX BF16's), greedy IDs within twice MLX BF16's error of the float32
optimum, and taps within 1.5x per logical layer. Chunked prefill, restricted heads (plumbing),
taps (row and step invariance, last layer to logits) and `quench-generate` are exact checks of
Quench against itself. The ACE plan, abc and music heads (`src/ace_head.c`, from the pinned
tokenizer, every ID checked against `ace_head_allows`) run at the real 280,845-ID vocabulary on
a looped fixture with that vocabulary. A depth-swap control (depth 1 outputs against the
depth-2 oracle) must be rejected.

## Validation levels

The CPU and component checks passed before [the merge](https://github.com/DeeStiz/quench/commit/a71bb64076e68f3dea99730d6704aed125cb391c). The December 11 follow-up adds the DiT rerun, integrated test and real render.

| Check | Recorded result |
| --- | --- |
| CPU suites | `ace-test`, `ace-head-test`, `ace-dit-test`, `audio-test`, `ace-condition-test`, `ace-music-test` and `qwen35-signature-test` passed. Real files supplied tokenizers, configs and headers only. |
| Synthetic GPU components | Qwen3.5 passed 107/107 oracle gates. The decoder passed 8/8 cases at ≥108 dB SNR. Two LMs and a decoder sharing a session matched isolated execution bit for bit. |
| Synthetic DiT | [Revised gates and streaming](ace-dit.md#validation) passed, including the guided trace and all three continuation probes. |
| Integrated GPU | 12 plan and 400 music IDs matched `qwen35_cli`. The 400 × 128 latent matched `quench-dit` bit for bit. The two-window WAV scored 112.0 dB SNR against upstream and replayed byte for byte from codes. The fast decoder scored 53.5 dB against FP32. Tiled DiT replay matched the standalone tiled CLI exactly and reached 0.999352 latent cosine against the standard path. Seed tests passed in both the stream and the music pipeline. |
| Real weights | `ACE-Music-V1-Flash` produced 300 codes and 576,000 stereo frames at 48 kHz. The first plan was usable. All samples were finite, peak 0.681 and RMS 0.120. The [follow-up](archive/adapter-qualification.md#full-music-pipeline) covers three instrumental prompts. Independent upstream real-weight comparison and listening evaluation remain open. |

The short real run used seed 42, `--max-duration 12`, `--lyrics "[Instrumental]"` and the default 15-step AB3 sampler. The caption was “Solo felt piano in 3/4 at 84 BPM, a quiet descending melody in D minor over softly broken chords, intimate room sound, no vocals.” The float WAV SHA-256 was `a732930fd0376d32b9bdc9fdecdfef035037818c453239cd484b440282bf2df1`.

The first two windows start at zero. The second reuses decoded PCM only for full chunks inside its byte-identical locked latent prefix. With 128-frame chunks, 32-frame overlap and redo 16, the first two chunks end at 128 and 224. Excluding the half-overlap margin leaves 208 latent frames or 399,360 stereo PCM frames. The timeline still crossfades the full overlap. Later shifted windows decode normally.

| Real run | Plan s | Codes s | DiT s | Decoder s | Wall s | Peak process footprint GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1.71 | 3.04 | 9.57 | 31.57 | 48.24 | 4.26 |
| Reused PCM | 1.72 | 2.94 | 6.53 | 21.01 | 33.29 | 4.25 |

The same seed gave identical plan IDs, codes, conditions, window latents and WAV bytes before and after reuse. Standalone `quench-dit` with the saved noise produced the same 300 × 128 float32 payload. These are single observations from `time -l` and stage logs. Other stage timings changed too. The process footprint is separate from full device residency.

GPU work needs approval and isolation under the [working guide](../AGENTS.md). After pausing consumers and draining requests, use separate foreground windows. The [guard](../tests/qwen35_gpu_guard.sh) checks for a live build coordinator, an exclusive slot and no running server before and after each child. The router restores the service outside the guard. Verify health before resuming consumers.

```sh
quench-build gpu --consumers-paused -- make ace-dit-gpu-test
quench-build gpu --consumers-paused -- make ace-music-gpu-test
```

`sh tests/gpu_guard_test.sh` tests admission and cleanup without a GPU.
