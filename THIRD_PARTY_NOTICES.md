# Third-party notices

## MLX

The tiling and double-buffered weight staging in [staged.metal](src/staged.metal), and in the expert-grouped matrix kernel of [nemochonk_moe.metal](src/nemochonk_moe.metal), follow `qmm_t_nax_staged_impl` and the fragment layout in MLX 0.32.5 (`mlx/backend/metal/kernels/quantized_nax.h` and `steel/gemm/nax.h`), <https://github.com/ml-explore/mlx>. The tiling in [dense_attention.metal](src/dense_attention.metal) follows `attention_nax_dsplit` (`steel/attn/kernels/steel_attention_nax.h`). The short masked-attention reduction in [sparse.metal](src/sparse.metal) follows the partitioning and BF16 rounding in MLX’s `sdpa_vector_2pass` (`mlx/backend/metal/scaled_dot_product_attention.cpp` and `kernels/sdpa_vector.h`). The Q6 vocabulary projection in [vocabulary.metal](src/vocabulary.metal) follows the packed arithmetic in `quantized.h`. The short Q8 PLE projection in [ple.metal](src/ple.metal) follows `affine_qmv_nax` in `quantized_nax.h`. The fused multi-head indexed sparse attention tiling in [sparse_indexed_attn.h](src/sparse_indexed_attn.h) follows `mlx_lm/kernels/sparse_attention.py` in MLX-LM (Copyright © 2026 Apple Inc., <https://github.com/ml-explore/mlx-lm>). MLX and MLX-LM are distributed under the following license.

```
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## OpenAI Codex

[server_codex_text.c](src/server_codex_text.c) holds the default instructions of [Codex 0.179.0](https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/models-manager/prompt.md), unchanged. Quench sends them back to Codex in its model catalog. Copyright 2025 OpenAI, licensed under the Apache License 2.0, the same terms as Quench's own [LICENSE](LICENSE).

## Fish Audio Realtime1-Mini

Quench downloads no speech weights during the build. The optional converter
prepares [Fish Audio Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
under the [Fish Audio Community License 1.1](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/LICENSE)
and retains the model card and license. The native implementation uses
the published model configuration and tensor layout. The audio frontend
parameters also reference Fish Audio's Apache-2.0 [ATD preprocessing](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/86d58f08907d3c9f304eff936109f586516fb2d2/audio_mel.py).

## ggml

The optional [M5 build](tools/build_media_backend.sh) applies
[Quench's Metal changes](tools/ggml-m5.patch) to
[ggml at 5db9ef67](https://github.com/leejet/ggml/tree/5db9ef67837ac4595b7d1470ef8070bf6c69b0f3).

[src/ggml_grids.h](src/ggml_grids.h) has the numbers of ggml's codebooks for its IQ
types, repacked for Quench.

~~~
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## Jansson

Quench links [Jansson](https://github.com/akheron/jansson) for JSON parsing and serialization, including statically in release tarballs (`make release`). Jansson is distributed under the MIT License, with `src/dtoa.c` under the Lucent Technologies notice below.

```
MIT License

Copyright (c) 2009-2024 Petri Lehtinen <petri@digip.org>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

src/dtoa.c:
Copyright (c) 1991, 2000, 2001 by Lucent Technologies.

Permission to use, copy, modify, and distribute this software for any
purpose without fee is hereby granted, provided that this entire notice
is included in all copies of any software which is or includes a copy
or modification of this software and in all copies of the supporting
documentation for such software.

THIS SOFTWARE IS BEING PROVIDED "AS IS", WITHOUT ANY EXPRESS OR IMPLIED
WARRANTY.  IN PARTICULAR, NEITHER THE AUTHOR NOR LUCENT MAKES ANY
REPRESENTATION OR WARRANTY OF ANY KIND CONCERNING THE MERCHANTABILITY
OF THIS SOFTWARE OR ITS FITNESS FOR A PARTICULAR PURPOSE.
```
