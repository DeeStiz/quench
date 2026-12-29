# EXL3 checkpoints

Quench runs EXL3 text checkpoints directly from the original safetensors.
No conversion, model-supplied code or ExLlama installation is needed.

| Adapter | Checkpoint | Layout |
| --- | --- | --- |
| [Shared decoder](runtime.md#shared-decoder) | [Qwen3 0.6B](https://huggingface.co/turboderp/Qwen3-0.6B-exl3/tree/c24eb896c739f9dea5801dea865866d940d139e6), [Llama 3.2 1B](https://huggingface.co/turboderp/Llama-3.2-1B-Instruct-exl3/tree/0d6cbb561e8a7b4786eeb56cd51a530389d77678) | Dense |
| [Qwen3.5](server-api.md#qwen35-weight-formats) | [Qwen3.5 0.8B](https://huggingface.co/UnstableLlama/Qwen3.5-0.8B-exl3-4.00bpw/tree/806331cb3d2d428865ceffb7c1dc989c88c788fb), [Qwen3.8 27B](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/387b844556856493893ed14f72bca8b2aee5b8b4) | Dense with recurrent layers |
| [Qwen3 MoE](runtime.md#qwen-experts) | [30B-A3B](https://huggingface.co/turboderp/Qwen3-30B-A3B-exl3/tree/0b83e92c6d3b5a868ecd5a5fbb3bcc1920e388ef) | 128 routed experts, eight selected per token |
| [Qwen3.5 MoE](runtime.md#qwen-experts) | [35B-A3B](https://huggingface.co/turboderp/Qwen3.5-35B-A3B-exl3/tree/8a68a1aca688b768853bad4d926c0136ff62286c) | 256 routed experts, eight selected per token plus one shared expert |
| [Qwen4](qwen4.md) | [35B-A3B 4.17 bpw](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/daa9b5fc34816312ed38e4e3602c59fc47a597d7) | 256 routed experts, eight selected per token, packed embeddings |

Check the folder before loading it.
The default branch of some model repositories has only the model card.
Choose a weight revision, for example the [4-bit Qwen3 0.6B export](https://huggingface.co/turboderp/Qwen3-0.6B-exl3/tree/c24eb896c739f9dea5801dea865866d940d139e6).

```sh
model="$HOME/models/Qwen3-0.6B-exl3-4.0bpw"
hf download turboderp/Qwen3-0.6B-exl3 --revision c24eb896c739f9dea5801dea865866d940d139e6 --local-dir "$model"
quench check "$model"
quench run "$model"
```

The same folder works with [`quench serve`](commands.md). For Qwen4 keep
`ngram_embedding.safetensors` beside the indexed shards, including
`mtp4.safetensors`. The index can omit the n-gram file. Quench reads its
rows on demand as the token history changes. Qwen3.5 and Qwen3.8 use the
text backbone and output head. They skip vision and auxiliary MTP weights.
EXL3 support does not cover image inputs, LoopRes, SSD expert paging or other MoE architectures. External DFlash2 drafting works on Qwen3.5/Qwen3.8 and Qwen4 EXL3 checkpoints.

## File layout

- Set by the exporter in `config.json`, `quantization_config.quant_method`
  must be `exl3`. Each projection carries its own bit rate. The average in the
  config cannot describe a mixed model or its output head.
- Dense models use F16 or BF16 embeddings. Plain matrices can use either type. A separate
  `lm_head` wins even with `tie_word_embeddings` set, as in the example above.
  Without a separate head a tied model uses its embedding.
- For K inputs and N outputs the I16 `.trellis` shape is
  `[K / 16, N / 16, 16 × bits per weight]`. K is a multiple of 128.
  For dense models N can be padded to the next multiple of 128 in the
  tiles and output factors. The supported codebooks are 3inst (no marker),
  MCG (`.mcg`) and mul1 (`.mul1`). All take whole widths from 1 through 8.
  Only mul1 also takes half steps from 1.5 through 7.5. The loader checks
  the I32 multiplier in each marker when it binds the weights.
- The input and output factors are F16 `.suh` and `.svh` vectors. Legacy
  `.su` and `.sv` store sixteen signs in each I16 word. The loader expands
  only these vectors. Routed projections require F16 factors and all experts
  for each field in one shard. The reader expects 3inst on Qwen3, MCG on
  Qwen3.5 and mul1 on Qwen4.

[The Metal kernels](../src/exl3.metal) scale and rotate each input in groups
of 128, read 16-bit windows from the circular stream of each 16 × 16 tile,
then rotate and scale the output. The two transforms share the normalization
factor 1/128. Single-row decode uses coalesced threadgroup tile staging
(`exl3_product`), 2–8-row verification reuses unpacked tiles in registers
(`exl3_product_r2`..`exl3_product_r8`, bit-exact with `exl3_product`), prompt
chunks (`rows >= 9`) run double-buffered 64 × 64 F16 NAX/portable/MMA tiles
(`exl3_product_nax`), and plain FP16 matrices run `decoder_f16_linear_nax`.
The decoder reuses two FP32 activation buffers across projections, keeps
weights packed, uses BF16 activations, and supports BF16 KV as well as the
adapter's quantized KV modes (`q8`/`k8v4` on Qwen3, Llama 3, Qwen3.5 and
Qwen4, plus `nvfp4` on Qwen3.5 and Qwen4). The
[upstream reference](https://github.com/turboderp-org/exllamav3/blob/a7c9ade2940f58281d77a556699ccb3c1bfe8454/tests/testlib/trellis.py)
describes the bit order and codebooks.

## Routed experts and Qwen4 embeddings

The [checkpoint reader](../src/exl3_banks.c) checks every expert and builds
a table of word offsets, bit rates and codebooks. It assembles each packed
projection in expert order using the shared weight reader. The Metal kernels
use the router's IDs to select factors and tiles for the gate, up and down
projections, and for prompt chunks (`rows >= 16`) group tokens by expert to
run 64 × 64 NAX tiles (`exl3_expert_{input,product,output}_grouped`) with
FP32 accumulation in `exl3_expert_combine_grouped` (Qwen3/Qwen3.5 MoE) or
`exl3_q4_combine_grouped` (Qwen4). Qwen3 and Qwen3.5 combine eight BF16
outputs per token with FP32 router weights. Qwen3.5 and Qwen4 also run a
shared expert.

[Embedding rings](https://github.com/turboderp-org/exllamav3/blob/a7c9ade2940f58281d77a556699ccb3c1bfe8454/exllamav3/modules/quant/exl3_lib/ngram_codec.py)
store an F16 scale and little-endian symbols. Token embeddings apply a
256-wide Hadamard transform followed by signs. Per-layer embeddings use
128-wide rings with a bias for each n-gram head. Both accept one through
eight bits per symbol.

## Verification

[Synthetic kernel benchmarks after the NAX/multi-row rewrite](experiments.md#exl3-coalescedmulti-row-decode-6464-nax-prefill-grouped-nax-moe-and-f16-nax-linear) cover `exl3_product_r2..r8`, `exl3_product_nax`, grouped NAX MoE and `decoder_f16_linear_nax` (`tests/exl3_gpu_test.py --bench`).

[Qwen3 and Qwen3.5 MoE results](experiments.md#exl3-on-qwen3-and-qwen35-moe) include copied drafts and plain decoding.

[Adapter checks and timing samples](experiments.md#december-25-2026--exl3-on-qwen35-qwen38-and-qwen4) cover the published text models.

[Results for Qwen3 0.6B and Llama 3.2 1B](experiments.md#december-25-2026--exl3-on-the-shared-decoder) cover the two published 4-bit files.

`make portable-test` covers the scalar projection reference, checkpoint
validation, graph dispatches and scratch planning. In an
[exclusive GPU window](../CONTRIBUTING.md), `make exl3-gpu-test` compares
Metal with the scalar reference and checks the F16 embedding and head.
`make exl3-model-test MODEL="$model"` checks the pinned example's complete
greedy continuation after single-row and batched prefill.
For a published Qwen3 MoE, Qwen3.5, Qwen3.8 or Qwen4 folder, run
`tests/exl3_text_test.py MODEL` with the test environment from
`mk/decoder.mk`. It checks all generated IDs across one and three prefill
chunks. Add `--drafts` to require MTP proposals on Qwen4 or accepted
prompt copies on Qwen3 and Qwen3.5 MoE. Use `--dry-run`
before reserving the GPU window.

### Measurements and the CUDA reference

The [full-vocabulary comparison](experiments.md#december-26-2026--exl3-scores-against-exllamav3) covers all seven checkpoints, including the tied pick on Qwen3 0.6B.

1. Build `build/stream_cli` and `build/stages.metallib`. Run
   `tests/exl3_compare.py measure OUT MODEL ... --short --dry-run` to check
   local files. Omit `--dry-run` in a benchmark window. Each model gets its
   own input IDs, complete BF16 logit rows and timed fresh-process runs.
2. On a CUDA machine with ExLlamaV3 1.7.6 and the same weights, run
   `tests/exl3_reference.py MODEL OUT/NAME/request.json REF`. For weights up to
   12 GiB this runs both greedy generation and a second pass replaying
   Quench's IDs. A different pick cannot change the history of the next
   compared row. Larger files, or an explicit `--stream`, replay only the
   supplied IDs. This loads one ExLlamaV3 module at a time, processing
   the prompt and every subsequent single-token step through that module
   before unloading it. This can change floating-point rounding where
   neighboring modules would otherwise fuse residual additions. Use
   `--resident` to run both passes if the larger model fits on the GPU.
   On hosts with the Quench build router, run
   `quench-build exl3-reference prepare` once, then
   `quench-build exl3-reference MODEL OUT/NAME/request.json REF`
   from a trusted worktree with a public model under `~/models`. Put both
   output folders under `build/`. The queue reserves the CUDA worker for each job.
3. Run `tests/exl3_compare.py compare OUT/NAME REF` in Quench's test
   environment. Add `--conditional-only` for a streamed run. This checks
   the full vocabulary after each supplied history and makes no independent
   generation claim. The report separates ID agreement from exact logit
   equality, absolute differences and KL divergence. A different greedy
   sequence or conditional pick fails the check. Add `--exact` to also
   require equal scores across the entire vocabulary.
