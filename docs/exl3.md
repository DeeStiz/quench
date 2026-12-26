# EXL3 checkpoints

Use an EXL3 export of a **dense Qwen3 or Llama 3** text model with the
[shared decoder](runtime.md#shared-decoder). Check the folder before loading it.
The default branch of some model repositories has only the model card.
Choose a weight revision, for example the [4-bit Qwen3 0.6B export](https://huggingface.co/turboderp/Qwen3-0.6B-exl3/tree/c24eb896c739f9dea5801dea865866d940d139e6).

```sh
model="$HOME/models/Qwen3-0.6B-exl3-4.0bpw"
hf download turboderp/Qwen3-0.6B-exl3 --revision c24eb896c739f9dea5801dea865866d940d139e6 --local-dir "$model"
quench check "$model"
quench run "$model"
```

Quench reads the original safetensors files. It needs no conversion, ExLlama
installation, or model-supplied code. The same folder works with
[`quench serve`](commands.md). Qwen3.5, Qwen3.8, Qwen4, and expert models
use different projection or routing code and cannot run EXL3 files here.

## File layout

- Set by the exporter in `config.json`, `quantization_config.quant_method`
  must be `exl3`. Each projection carries its own bit rate. The average in the
  config cannot describe a mixed model or its output head.
- The embedding is F16 or BF16. Plain matrices can use either type. A separate
  `lm_head` wins even with `tie_word_embeddings` set, as in the example above.
  Without a separate head a tied model uses its embedding.
- For K inputs and N outputs the I16 `.trellis` shape is
  `[K / 16, N / 16, 16 × bits per weight]`. Both dimensions must be multiples
  of 128 without padding. The supported codebooks are 3inst (no marker),
  MCG (`.mcg`) and mul1 (`.mul1`). All take whole widths from 1 through 8.
  Only mul1 also takes half steps from 1.5 through 7.5. The loader checks
  the I32 multiplier in each marker when it binds the weights.
- The input and output factors are F16 `.suh` and `.svh` vectors. Legacy
  `.su` and `.sv` store sixteen signs in each I16 word. The loader expands
  only these vectors. Learned biases, quantized embeddings and unknown
  tensors are refused.

[The Metal kernels](../src/exl3.metal) scale and rotate each input in groups
of 128, read 16-bit windows from the circular stream of each 16 × 16 tile,
then rotate and scale the output. The two transforms share the normalization
factor 1/128. The decoder reuses two FP32 activation buffers across projections,
keeps weights packed and uses BF16 activations and KV. The
[upstream reference](https://github.com/turboderp-org/exllamav3/blob/a7c9ade2940f58281d77a556699ccb3c1bfe8454/tests/testlib/trellis.py)
describes the bit order and codebooks.

## Verification

[Results for Qwen3 0.6B and Llama 3.2 1B](experiments.md#december-25-2026--exl3-on-the-shared-decoder) cover the two published 4-bit files.

`make portable-test` covers the scalar projection reference, checkpoint
validation, graph dispatches and scratch planning. In an
[exclusive GPU window](../CONTRIBUTING.md), `make exl3-gpu-test` compares
Metal with the scalar reference and checks the F16 embedding and head.
`make exl3-model-test MODEL="$model"` checks the pinned example's complete
greedy continuation after single-row and batched prefill. These checks do
not establish logit parity with ExLlamaV3 or speed on other models.
