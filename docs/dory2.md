# Dory2.0

NVIDIA's Nemotron-Labs-Dory2.0-4B is a looped text model: 24 of its 52 layers run four times for every token, on the same weights. Quench runs NVIDIA's NVFP4 files as published, at the loop count in the checkpoint's `config.json`.

| Checkpoint | Weights | In Quench |
| --- | --- | --- |
| [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) (`c742a9b`) | 3.26 GiB | Tested |
| [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | 7.67 GiB | The loader accepts BF16. Tested on small synthetic files, not on this checkpoint |

NVIDIA also publishes GGUF files, which Quench doesn't read. The licence is OpenMDW-1.1.

```sh
quench run NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4
```

## What the model is

Width 3,072, 131,072 tokens, separate embedding and head, 262,144 positions. Each layer is one residual step with one operator: 23 gated delta products (GDP), 6 attention layers and 23 squared-ReLU MLPs.

| Block | Layers | Runs |
| --- | ---: | ---: |
| Input | 14 | 1 |
| Recurrent | 24 | 4 |
| Output | 14 | 1 |

That makes 124 layer visits for a token.

- **The loop.** Each pass starts from the loop state plus the output of the input block, and ends by moving the state part of the way towards its own result. A learned gate for each channel sets how far.
- **Conditioning.** Recurrent and output layers scale and shift their input, scale their output and add a small adapter. The factors depend on the pass, not on the text, so Quench works them out once while loading.
- **GDP.** 96 value heads share 8 key heads. A convolution over 4 positions feeds three Householder steps for each token.
- **Attention.** 24 query and 8 key/value heads of 128, over the whole context, without position encoding.

## How Quench runs it

| Part | Own code | Reused |
| --- | --- | --- |
| Config | `src/dory2_config.c` | |
| Weights and conditioning | `src/dory2_weights.c`, `src/microscaled.c` | checkpoint index |
| Forward graph | `src/dory2_graph.c`, six kernels in `src/dory2.metal` | NemoChonk's convolution, Glimmer's attention, the shared projections, embedding and argmax; `scratch_pool.c`, `graph_ir.h` |
| Adapter | `src/dory2.c` | `row_engine.{h,c}` (prefill, one-row steps, pausing), the shared conversation store, copied drafts, sampler |
| Chat | | `src/chat_nemotron_h.c`; the template differs from Nemotron-H's in a few places |
| Memory plan | `src/plan_dory2.c` | the loader and the graph builder, on hosts that only count |

**State.** Every pass keeps its own cache: 15 sets of keys and values, which take 60 KiB for each position, and 56 GDP states, which don't grow with the context. The residual stream and the loop state are 32-bit floats, because a token adds more than a hundred updates to them. The rest is BF16.

**Copied drafts.** A block that checks copied tokens writes its GDP state to spare buffers and keeps each row's projections. Once Quench knows how many tokens were right, it moves the real state over those rows. Attention needs no undo: the next step overwrites what was rejected.

**Limits.** The KV cache is BF16 only. There is no disk prompt cache, no image input, and no option for the loop count. The model's own self-speculative drafting and its mode that caches only the last pass are [not implemented](current-status.md#next).

## Weight formats

The NVFP4 checkpoint mixes three formats. Quench converts them while loading, and nothing is written to disk:

| In the file | In memory | Change |
| --- | --- | --- |
| NVFP4: 4-bit floats, an 8-bit scale for 16 weights and one scale for the matrix | The same codes, with the two scales multiplied into one 16-bit float | None in the codes. 5 bits a weight |
| MXFP8: 8-bit floats and a power of two for 32 weights | Q8_0, 8-bit integers and a 16-bit scale for 32 weights | 0.57% median and 0.96% worst relative error of a matrix |
| BF16 | BF16 | None |

The shared projection kernels already read Q8_0, so MXFP8 needed no kernel of its own. It does cost some accuracy: it causes [more of the remaining error](experiments.md#dory20-on-nvidias-nvfp4-files) than BF16 rounding does.

We load NVIDIA's own 4-bit files because they need no second quantization and no larger download first. MLX has no published conversion of this model that we know of.

## Results

Measured December 29, 2026 on the 48 GiB M5 Max with the NVFP4 checkpoint, greedy, against the 32-bit CPU reference. The run is `make dory2-gpu-test`.

**Accuracy.** Seven replies of 8 to 160 tokens, to prompts of 5 to 864 tokens:

| Check | Result |
| --- | --- |
| Reply tokens that are also the reference's first choice | 357 of 361. The other four are at most 0.072 behind it in score |
| Error of the scores in a reply | 0.034 to 0.093 rms |
| KL divergence | 1.3 × 10⁻⁵ to 9.1 × 10⁻⁴ on average in a reply, 5.5 × 10⁻³ for the worst token |
| Residual stream at 120 layer visits | 0.91% median and 1.54% worst relative error |

One of those tokens is far more sensitive than the rest: its scores are off by 0.79 rms and 2.95 at most, against a median of 0.05 rms in the same reply. The first choice stays the same. The reference shows the same error (0.70 rms, correlation 0.98) once it gets Quench's Q8_0 weights and rounds to BF16, so it comes from [those two steps](experiments.md#dory20-on-nvidias-nvfp4-files).

**State.** Replies with copied drafts, with 61-token prompt chunks, cut at 40 to 47 tokens and continued, on a live or parked conversation, and paused and resumed gave the same tokens as plain ones in all 27 comparisons.

**Speed.** One run each, so these are only a first impression:

| | |
| --- | ---: |
| First token after 864 prompt tokens | 0.56 s |
| First token after 4,096 prompt tokens | 2.23 s |
| Writing, plain | 53 to 61 tokens/s |
| Repeating a file with one name changed, copied drafts | 120 tokens/s, against 58 plain |

**Server.** On the GPU, `quench-server` answered one short request and streamed one with thinking on. The second reply reached its limit of 1,024 tokens before its last line, with the right result already worked out. A tool call with its result, reuse of a conversation and a repeated seeded reply were checked with the real server and weights on a CPU stand-in for Metal, not yet on the GPU.

## Memory

`quench check` plans 7.455 GiB at 65,536 positions, and the engine allocated 7.454. With 8,192 positions and 512-token chunks both are 3.973 GiB.

| Part | GiB |
| --- | ---: |
| Weights | 3.37 |
| Keys and values | 3.75 |
| GDP state | 0.07 |
| Scratch, 2,048-token chunks | 0.27 |

Keys and values take 15 GiB at the full 262,144 positions, because each pass keeps its own.

## Chat

The model thinks before it answers unless a request turns that off (`reasoning_effort: "none"`). Its template also has a medium effort, which Quench doesn't offer. Sampling defaults come from the checkpoint: temperature 1.0 and top-p 0.95. Tools and structured replies work as on Nemotron-H.

## Tests

| Command | Checks |
| --- | --- |
| `make dory2-test` | Config, weight conversion, conditioning, graph, state sizes and refusals, on synthetic files (portable) |
| `make dory2-chat-test` | Tokenizer and prompts against the checkpoint's Hugging Face files |
| `make dory2-prepare`, `make dory2-gpu-test`, `make dory2-compare` | Replies, scores and the residual stream against the CPU reference. Only the second needs the GPU |

[`tests/dory2_reference.py`](../tests/dory2_reference.py) is an independent 32-bit implementation in NumPy. Set `DORY2_MODEL` for another folder.
