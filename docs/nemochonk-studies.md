# Mistral 5 NemoChonk: Oracle, Requantisation Study and Converter Core

Companion to [nemochonk.md](nemochonk.md) and [nemochonk-kernels.md](nemochonk-kernels.md).

## Python oracle (`tools/nemochonk_reference.py`)

An independent PyTorch implementation on the CPU, written from `params.json`, the checkpoint and a reading of the vLLM fork's `vllm/models/mistral/mistral_large5/nvidia/` (`MistralLarge5ForCausalLM`). Nothing was copied. It is a test oracle only: text prefill and greedy decoding, per-block residual streams and final logits written with `--dump`.

```
build/venv/bin/python -I tools/nemochonk_reference.py --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
    --chat "How many primes are there below 100?" --reasoning-effort low --max-new 32 \
    --dump build/scratch/dump.safetensors --check-decode 3
```

### Design

- **Streaming.** Weights are read tensor by tensor with `pread` and `F_NOCACHE`, so the 59 GB checkpoint does not push the live server's pages out of the cache (an `mmap` would). One block's weights are resident at a time and the whole sequence passes through a block before the next is read. Neighbouring tensors within 1 MB are read in one call. MXFP4 experts are dequantised in chunks of 32, and only the experts some token routes to are read.
- **Arithmetic.** All in float32. Tensors the checkpoint pairs with a `qscale_weight` (the eight attention layers' `wq`, `wk`, `wv`, `wo`, indexer `wq_b`, shared experts, dense FFNs) are rounded to FP8 E4M3 with those 1 × 32 power-of-two scales, as the official loader does; `--no-fp8-weights` turns that off. GDP projections stay BF16. `--served` adds what vLLM's serving path does on top: dynamic MXFP8 activations, BF16 residual streams and FP8 KV. `--fp8-index-keys` (`Options.fp8_index_keys`) rounds the indexer keys to FP8 E4M3 with a power-of-two scale per position, the Metal cache format; `--served` does not include it.
- **Variants.** Several weight variants run through the model block by block in one pass, sharing the reads; the quant study uses this.
- **Left out.** The Pixtral vision encoder and the MTP head are not loaded.

### Architecture as read

- **Blocks.** The 72-sublayer pattern gives 40 blocks of a mixer and at most one FFN. An MoE block's weights, including its `ffn_connection` and `ffn_norm`, sit under the mixer's sublayer index; a dense FFN's under its own.
- **Three residual streams.** The embedding is copied into three streams. A branch reads `Σ sigmoid(read_s) · stream_s`, then RMSNorm. It writes `stream_s ← (1 − 0.1 · sigmoid(−retention_s)) · stream_s + 2 · sigmoid(write_s) · update`. The model ends with a readout over the streams, `norm`, then `output` with fp32 logits.
- **Block order.** The mixer reads through `attention_connection` and `attention_norm` and writes. An MoE block's shortcut input is read through `shortcut_moe_reader` and `shortcut_moe_pre_norm` from the block input, before the mixer's write. The shared expert or dense FFN reads through `ffn_connection` and `ffn_norm` after it. The MoE update is routed plus shared.
- **GDP mixer.**
  - Projections: q 3,072; k 9,216 (24 heads × 3 Householder steps × 128); v 4,608 (24 × 3 × 64); output gate 1,536; decay 24; beta 72.
  - A causal depthwise convolution of width 4 over `cat(q, k, v)` (last tap on the current token), then SiLU. Then L2 normalisation of q and of each k (eps 1e-6).
  - Gates: `g = −exp(A_log) · softplus(a + dt_bias)` and beta = sigmoid.
  - Per token: `S ← exp(g) S`, then for j = 0, 1, 2: `S ← S + β_j (v_j − S k_j) k_jᵀ`. The output is `S q / √128`.
  - Then a grouped RMSNorm (groups of 64) of `o · silu(gate)`, times `o_norm`, then `wo`.
- **Attention.**
  - MQA: 16 query heads of 256 and one KV head, scale 1/16, no RoPE, no q or k norm.
  - The DSA indexer, one per attention layer, keeps the top 2,048 keys. Its query is `wq_b(LayerNorm(x))` (4 heads × 128) and its keys `LayerNorm(wk(x))` with bias. Head weights are `weights_proj(x) · 128^−½ · 4^−½`, and the score is `Σ_h w_h · relu(q_h · k)`.
  - At up to 2,048 positions this is dense causal attention.
- **MoE.**
  - Router: sigmoid of fp32 gate logits. It picks the top 10 by score plus `router_biases`, and the weights are the chosen scores, normalised and times 3.16.
  - Routed path: `down_proj` 3,072 → 768, then each expert 768 → 4,096 → 768 with `relu(16 tanh(x/16))²`, then RMSNorm `routed_expert_norm` and `up_proj`.
  - The shared expert is 4,096 wide with the same activation.
- **MXFP4.** E2M1 codes, low nibble first, with a UE8M0 scale `2^(e−127)` per 32 values.

### Ambiguous readings

| Point | Reading chosen | Evidence |
| --- | --- | --- |
| Layout of the 9,216-wide k (and v, beta) | head-major: `[heads, householder, dim]` | NLL on 260 IDs of pydoc text: 0.870; Householder-major 13.60 |
| RMSNorm weight | plain `w` | 0.870; the `1 + w` (Gemma-style) reading gives 9.44 |
| Where an MoE block's weights live | under the mixer's sublayer index; the `E` indices are empty | the checkpoint has nothing at the `E` indices; the C checker agrees |
| DSA sharing `full` | each attention layer computes its own top-k | `params.json` and the fork; every attention layer has its own indexer weights |
| Indexer scoring | ReLU of the dot product, weighted per head, scales 128^−½ · 4^−½ | the fork's indexer; a top-16 prefill of 41 IDs keeps the prompt NLL (0.837 against 0.842 dense), a smoke test of the sparse path rather than a validation |
| FP8 `qscale` weights | rounded to FP8 E4M3 with the stored scales | the official loader quantises these tensors; the BF16 copies are not what vLLM multiplies |
| Router bias | used only to choose the experts, not in the weights | the fork's router; the weights are normalised scores |
| Serving rounding | not in the base oracle (`--served` adds it) | `--served` moves NLL from 0.870 to 0.881 on the 260 IDs |

The two A/B readings fail by orders of magnitude, so those choices are not close. The others follow the fork's code with no plausible alternative to test.

### Validation

- **Causal consistency.** Streams from a full prefill, a prefix prefill and decode steps agree to 1e-5–4e-4 absolute at stream magnitudes of 10–1,200 (about 1e-7 relative). `--check-decode 3` on a 41-ID prompt: the largest logit difference was 6.8e-5 at logit scale 12–19, with the same argmax. This check caught an expert row-indexing bug that diverged from block 3 on.
- **Tokenizer.** `mistral-common` 2.0.0rc1 drives the oracle. 29 of 29 encode-decode round trips matched: the 25 study texts below (144,273 IDs) and four strings with accents, CJK, emoji, tabs and literal `[THINK]`. The chat template renders `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]…[/INST]`.
- **Coherent greedy text.** "How many primes are there below 100?" at effort low gives `[THINK]` with probability 1.0, then "I need to respond with the count of primes below 100. Should be accurate: 25 primes. … There are **25 primes** below 100." The five study prompts reason correctly (25 primes, 17 × 23 = 391, a sensible French translation, Rayleigh scattering).
- **Per-position NLL.** 0.870 on the 260-ID pydoc text and 1.205 on the study's 3,072 eval IDs.

### Speed on this Mac (CPU, `nice -n 10`, 8 threads)

| Work | Time | Read |
| --- | --- | --- |
| Prefill of 24 IDs (chat prompt) | 29.6 s (0.81 IDs/s); experts 23.1 s | 17.0 GiB |
| Prefill of 41 IDs | 29.9 s (1.37 IDs/s) | 18.6 GiB |
| Prefill of 260 IDs | 58 s (4.49 IDs/s) | 30.6 GiB |
| Decode | 2.15–2.48 s per token (median) | the routed experts of each token |

The resident set peaked at 4.5 GB for one prompt and 11.5 GB (12.1 GB footprint) for a four-candidate study pass with chat rows (round 5); the larger rounds were not measured. The live server stayed healthy throughout.

### Limits

- No ground truth: there is no CUDA machine to run the official implementation, so agreement with vLLM's logits is not measured. The evidence is consistency, the readings' A/B results and coherent text.
- Sparse attention beyond 2,048 positions runs but has not been compared with an official run. Every study row is 512 IDs, so DSA selection never engaged there.
- The indexer's top-k breaks ties by the lower position (a stable descending sort). `torch.topk` left their order unspecified, and exact ties are common: a key whose four head products are all negative scores 0. This changes nothing below 2,048 positions, so no study number moves.
- The serving path's rounding (MXFP8 activations, BF16 streams, FP8 KV) is emulated, not bit-exact.
- MTP and vision are absent.

## Requantisation study (`tools/nemochonk_quant_study.py`)

The stored checkpoint [plans at 60.16 GiB](nemochonk.md#scratch-reuse). The study fake-quantises weights inside the oracle and measures each candidate against the unmodified model (base: MXFP4 experts, FP8-rounded qscale weights, BF16 rest).

### Method

- **Data.** Local, deterministic and licence-clear; each row's SHA-256 is recorded in the results.
  - Eval: 9 rows of 512 IDs, 4,608 positions in all. Prose: three rows (pydoc topics and `docs/memory-planning.md`). Code: `Lib/fractions.py` and `src/tokenizer.c`. Data: synthetic JSON, CSV and arithmetic. Held out by kind (`ood`): CPython's Japanese `cjkencodings` samples, `src/delta.metal` and three `mk/*.mk` files. No Japanese, Metal or Make text is in calibration.
  - Calibration: 16 other rows, 8,192 IDs. More pydoc and stdlib, Quench C and docs, Chinese and Korean samples, synthetic data and LaTeX-style maths.
  - Chat: 5 prompts at effort low with the base model's 48-token greedy continuations, scored teacher-forced. Rounds 1 and 2 used the first 6 eval rows and 4 calibration rows (2,048 IDs).
  - Chat calibration (rounds 6 and 7): `CHAT_CALIB`, 96 prompts unlike the five above (24 each of coding, maths, general and tool calls with one or two of six tool schemas), alternating effort low and high. The base model's greedy continuations, at most 64 IDs: 6,092 generated IDs after 5,170 prompt IDs, 11,262 in all. The generated IDs are committed in `tools/nemochonk_chat_calibration.json`. 80 of the 96 rows stop inside `[THINK]`; 16 reach the reply, and 5 end it (one code answer and four tool calls). So this is mostly reasoning openings.
  - Held-out chat (rounds 6 and 7): `CHAT_HELDOUT`, 12 more prompts (3 per kind, effort alternating), 48-token continuations, 576 IDs. The prompts are in neither calibration set, but the three tool prompts reuse the calibration's tool schemas.
- **Metrics.**
  - Mean KL(base ‖ candidate) per position, top-1 agreement and the change in NLL (dNLL).
  - Chat agreement: the share of the 240 continuation IDs whose argmax matches, and each prompt's first miss. From round 6 also the mean KL on those positions, and both numbers on the 576 held-out chat IDs.
  - The noise floor is the served-path emulation: KL 0.0074, top-1 97.2%. Gaps under about 0.01 KL do not rank.
- **Formats.** Quench's affine encoding (b-bit codes, a BF16 scale and bias per group, b + 32/g bits per weight) or OCP MXFP4 at 4.25. Name suffixes:
  - none: MLX's `mx.quantize` rule, which keeps zero exact.
  - `x`: that rule with a clip search.
  - `f`: a free min-max bias.
  - `c`: free, with a symmetric clip search (1.0 to 0.6).
  - `a`: free, with the low and high ends shrunk independently.

  A free bias is the same storage, so the kernels do not change. All suffixes are converter choices.
- **Rest of the model (R).** `q4` and `q4c`: GDP, attention, shared, dense, latent and indexer matrices and the embedding at q4g64; router, decay, beta and indexer weights at q8g64. `mx`: MXFP4 instead of q4. The head is q6g64. Sizes are text-only; the MTP head adds about 0.89 GiB and vision about 0.87 GiB, each at q4g64.
- **Router usage.** For every (layer, expert), the summed routing weight over the calibration rows. Rounds 6 and 7 add the chat rows' usage to the text's (`usage.json`), weighted and with or without the prompts; routing is causal, so the continuations' usage is the full rows' minus the prompts'. The KS candidates allocate expert bits by a greedy knapsack: upgrade the expert with the largest usage × weight-MSE drop per added bit, over the ladder q2g128a (2.25 bpw, relative MSE 0.122), q3g128c (3.25, 0.036), q4g128c (4.25, 0.0097). The MSEs come from 64 real experts of layer 17. `prune20` stops the router choosing the 20% least-used experts.
- **Subsampling.** Every candidate runs over all 40 blocks and all 512 experts. Only the text set is small: 4,608 eval IDs and 240 chat IDs.

### Results

Round 1 (MLX rounding; 6 eval rows):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| served (noise floor) | 4.25 | 53.93 | 0.0074 | 97.2% | +0.005 | 98.3% |
| E-mxfp4/R-q4 | 4.25 | 47.46 | 0.0565 | 91.8% | +0.020 | 92.1% |
| E-mxfp4/R-mx | 4.25 | 47.34 | 0.0863 | 89.7% | +0.075 | 91.2% |
| E-q3g64 | 3.50 | 39.58 | 0.2347 | 84.3% | +0.198 | 88.8% |
| E-q2g32 | 3.00 | 34.33 | 1.3303 | 58.7% | +1.212 | 62.9% |
| mix-use29-q3 (top 29% by usage at q3g64, rest q2g64) | 2.79 | 32.13 | 0.5917 | 73.5% | +0.505 | 74.6% |
| mix-use29-q3x | 2.79 | 32.13 | 0.5376 | 74.5% | +0.465 | 72.5% |
| mix-use14-q4 | 2.79 | 32.13 | 0.7549 | 69.0% | +0.648 | 73.3% |
| mix-layer8-q3 (first and last four MoE layers at q3) | 2.79 | 32.08 | 1.0286 | 63.7% | +0.922 | 70.0% |
| E-q2g64x | 2.50 | 29.08 | 1.2025 | 61.5% | +1.088 | 67.1% |
| E-q2g64 | 2.50 | 29.08 | 1.2094 | 60.7% | +1.086 | 65.0% |

Round 2 (free affine; same rows):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E-mxfp4/R-q4c-gdp8 | 4.25 | 48.37 | 0.0390 | 92.4% | +0.023 | 94.6% |
| E-mxfp4/R-q4c | 4.25 | 47.46 | 0.0590 | 91.7% | +0.037 | 93.8% |
| E-q3g64c | 3.50 | 39.58 | 0.1876 | 86.0% | +0.155 | 90.8% |
| E-q3g128c | 3.25 | 36.96 | 0.1842 | 85.5% | +0.146 | 90.4% |
| E-q2g128a | 2.25 | 26.46 | 0.6693 | 71.3% | +0.568 | 79.2% |

Rounds 3 to 5 (9 eval rows including `ood`, 8,192-ID calibration):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | KL ood | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E-mxfp4/R-q4 | 4.25 | 47.46 | 0.0513 | 92.2% | +0.024 | 0.041 | 92.1% |
| E-mxfp4/R-q4c | 4.25 | 47.46 | 0.0522 | 92.2% | +0.032 | 0.039 | 93.8% |
| E-q3g128c | 3.25 | 36.96 | 0.1574 | 86.9% | +0.120 | 0.104 | 90.4% |
| KS-33m | 2.87 | 33.00 | 0.1559 | 86.7% | +0.119 | 0.129 | 84.2% |
| **KS-33m/R-q4** | 2.87 | 33.00 | 0.1550 | 86.8% | +0.116 | 0.141 | 83.3% |
| KS-33 | 2.87 | 33.00 | 0.1577 | 86.5% | +0.122 | 0.137 | 84.6% |
| KS-33s | 2.87 | 33.00 | 0.1592 | 86.6% | +0.120 | 0.131 | 83.8% |
| KS-31 | 2.68 | 31.00 | 0.2258 | 84.0% | +0.179 | 0.209 | 83.8% |
| KS-30.2m | 2.61 | 30.20 | 0.2556 | 83.1% | +0.205 | 0.233 | 83.3% |
| KS-30.2 | 2.61 | 30.20 | 0.2599 | 82.7% | +0.205 | 0.236 | 83.8% |
| prune20/q3g128c | 2.60 | 30.13 | 0.1612 | 87.0% | +0.123 | 0.110 | 79.6% |
| E-q2g128a | 2.25 | 26.46 | 0.6128 | 73.0% | +0.511 | 0.500 | 79.2% |

`R-q4` is the rest at MLX-rule q4g64 and q8g64 (round 1's rest) instead of the clip-searched `q4c`. `m` adds each layer's mean usage to every expert's before allocating, and `s` uses the square root. Base NLL is 1.205 on the six original rows and 1.315 with the three `ood` rows. Unchanged candidates reproduce their round-2 numbers on the shared rows exactly. Per-category numbers are in `build/nemochonk-study/results_round*.json`, which is not committed.

Rounds 6 and 7 (chat-format calibration; same 9 eval rows and 5 chat prompts, plus 12 held-out chat prompts). All KS rows use the R-q4 rest. `E-q3g128c` carries the q4c rest, which made no measurable difference under KS-33m; `E-q3g128c/R-q4` was not run.

| Candidate | Usage | GiB | KL | Top-1 | dNLL | KL ood | Chat | Chat KL | Held-out chat | Held-out KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E-q3g128c | | 36.96 | 0.1574 | 86.9% | +0.120 | 0.104 | 90.4% | 0.089 | 88.0% | 0.100 |
| KS-33m/R-q4 | text | 33.00 | 0.1550 | 86.8% | +0.116 | 0.141 | 83.3% | 0.184 | 81.4% | 0.324 |
| KS-33mc/R-q4 | text + chat rows | 33.00 | 0.1888 | 85.6% | +0.147 | 0.161 | 90.8% | 0.133 | 84.7% | 0.207 |
| **KS-33mg/R-q4** | text + chat continuations | 33.00 | 0.1812 | 85.3% | +0.138 | 0.155 | 87.9% | 0.138 | 83.5% | 0.206 |
| KS-33mh/R-q4 | text + ½ chat rows | 33.00 | 0.1756 | 85.7% | +0.138 | 0.154 | 89.6% | 0.135 | 84.5% | 0.233 |
| KS-33mq/R-q4 | text + ¼ chat rows | 33.00 | 0.1693 | 86.1% | +0.131 | 0.148 | 87.5% | 0.140 | 83.5% | 0.246 |

The two unchanged rows reproduce round 5 and round 3 exactly. Held-out chat by effort and kind (round 7 only): every chat-calibrated candidate agrees on 88–89% at effort high (KL about 0.10) and 78–80% at effort low (KL 0.32–0.39); general prompts are the weakest kind (73–75%, KL 0.50–0.64) and maths the strongest (86–88%, KL 0.07). One held-out ID is 0.17 points.

Head precision, measured on E-q2g64 and KS-31: q4g64 adds 0.008–0.017 KL for 0.19 GiB, and q8g64 changes nothing measurable over q6g64. The head stays q6g64.

### Findings

- **Rounding matters most.** At 2 bits the converter's choice matters more than group size. A free bias with an asymmetric clip at g128 (2.25 bpw, KL 0.67) beats MLX's zero-exact rule at g64 (2.5 bpw, KL 1.21) and g32 (3.0 bpw, KL 1.33). At 3 bits the free clip drops KL from 0.235 to 0.188 at the same size.
- **Weight MSE mispredicts KL.** MLX q2g32 has lower weight MSE than q2g64 (0.148 against 0.174) yet higher KL. Treat the knapsack's cost model as a heuristic.
- **The rest costs about 0.05 KL.** Every candidate carries the 4-bit rest: about 0.05 KL and 8 points of top-1 even with MXFP4 experts. MXFP4 for the rest is worse than q4g64 (0.086 against 0.057). GDP projections at q8 cut it to 0.039 for 0.91 GiB more. The clip search on the rest does not help: 0.0522 against 0.0513 with MXFP4 experts and 0.1559 against 0.1550 under KS-33m, within noise. It does move single chat tokens: with plain q4 the misses at token 3 of prompts 1 and 5 move to tokens 21 and 23.
- **Usage-based bits help, but the hot set depends on the text.** At 33 GiB the knapsack reaches the KL of uniform q3g128c, which needs 37 GiB. The earlier hand rule (top 29% at q3) was much worse at 32 GiB (0.59). But the two calibration halves (even and odd rows) agree only loosely on each layer's top-29% set: median Jaccard 0.37 (0.28–0.43), so about 54% of one half's hot experts are hot in the other, against 29% by chance. Widening calibration from 2,048 to 8,192 IDs moved KS-31 from 0.263 to 0.234 on the same six rows. Smoothing the usage changes the allocation a lot (KS-33m puts 7,984 experts at q3 against KS-33's 5,546) but not the result (within 0.005 KL).
- **Chat agreement lags KL for calibrated formats.** At equal KL, uniform q3g128c agrees on 90.4% of the chat IDs and KS-33 on 84–85%. Calibration has no chat-format or reasoning text. Several first misses are near-ties in the base model (top-1/top-2 margins of 0.05–0.2 nats). Others are not: 0.85–1.03 nats at token 3 of prompts 1, 3 and 5, which even MXFP4 experts with a 4-bit rest miss, and 1.6 nats at token 21 of prompt 2.
- **Chat-format calibration trades text for chat.** The chat rows' hot set barely overlaps the text's: per-layer Jaccard of the top 29% is 0.29 median (0.18–0.40), against 0.17 by chance, while the chat rows' own halves agree at 0.71 (they are alike: reasoning openings over repeated templates). Adding them moves experts by one rung at nearly the same counts: 18% with the continuations alone (KS-33mg: 5,814 / 8,114 / 408) and 23% with the prompts too. On held-out chat, KL falls by about a third (0.324 to 0.206 for KS-33mg), half of the gap to uniform q3 (0.100). Agreement rises 2–3 points (81.4% to 83.5–84.7%), a third to a half of the gap to uniform q3 (88.0%). KL fell on all 12 held-out prompts under KS-33mg, and agreement rose on 7 and fell on 4. Without the prompt that carries the most KL ("Why is the ocean salty?" at effort low), KS-33m gives 84.5% and KL 0.219 and KS-33mg 86.6% and 0.126, so the gain is not one prompt (per-prompt KS-33m numbers from round 7b). Text KL rises by 0.014–0.034 at every weighting, ood included (0.141 to 0.148–0.161), so no weighting keeps text within 0.01 of KS-33m. The text eval rows come from the same kinds of source as the text calibration, which favours text-only calibration on that metric; the ood rise shows the loss is real but smaller. On the original 240 chat IDs the spread (87.5–90.8%) is within a few IDs and does not rank the weightings.
- **Pruning matched uniform q3 on text but lost chat agreement.** Pruning the 20% least-used experts and keeping the rest at q3g128c matched uniform q3g128c on text at 30.1 GiB, ood included (KL 0.161, ood 0.110). It had the lowest chat agreement (79.6%), so it changes behaviour the text set does not see.

### Recommendation

Requantise to **KS-33mg/R-q4**: 33.00 GiB text-only, with the experts' widths read from [`tools/nemochonk_alloc_ks33mg.json`](../tools/nemochonk_alloc_ks33mg.json) (SHA-256 `fef353421b5b993d14086fab9da11c34027cafe8cbfe7c5163e29c44e5ba9da8`).

| Part | Format | Count or bits per weight |
| --- | --- | --- |
| Routed experts, chosen per (layer, expert) by the mean-smoothed knapsack on 8,192 text IDs plus the 6,092 generated chat IDs | q2g128a | 5,814 |
| | q3g128c | 8,114 |
| | q4g128c | 408 |
| | average | 2.87 bpw |
| GDP, attention, shared, dense, latent and indexer matrices, and the embedding | q4g64, MLX's rule | |
| Router, decay, beta and indexer weights | q8g64 | |
| Head | q6g64 | |

The MTP head (q4g64) adds 0.89 GiB and the vision encoder 0.87 GiB.

The allocation file holds, for each of the 28 MoE layers, the oracle's block index, the checkpoint's `layers.N` index and 512 widths (2, 3 or 4) in expert order; that is the `U8 [512]` the [expert layout](nemochonk-kernels.md#what-the-adapter-and-converter-need) takes. It also records the rungs, the budget and the calibration (row hashes, ID counts and the SHA-256 of the usage it was allocated from). `export-allocation` rebuilds the usage from its parts and writes it.

Against the unmodified model in Quench's own oracle (not Mistral's implementation, which has not been run), it loses KL 0.181 and 15% in perplexity (dNLL +0.138) on text, with top-1 85.3%. On the 576 held-out chat IDs it agrees on 83.5% with KL 0.206.

**Owner's choice: chat or text calibration.** Chat-format calibration did not reach uniform q3's chat agreement (88.0% held out, 90.4% on the original five). It closed half of the held-out KL gap and a third of the agreement gap. No weighting kept text KL within 0.01 of text-only calibration, so this is a trade:

| Allocation | File | Text KL | KL ood | Held-out chat | Held-out KL |
| --- | --- | ---: | ---: | ---: | ---: |
| KS-33mg (recommended) | `tools/nemochonk_alloc_ks33mg.json` | 0.181 | 0.155 | 83.5% | 0.206 |
| KS-33m (text only, as before) | `tools/nemochonk_alloc_ks33m.json` (SHA-256 `9100af308dcb8da2dd14249cb8cdd1a623b04f857f4e81cbc3b8dbe3767280ba`) | 0.155 | 0.141 | 81.4% | 0.324 |

KS-33mg is recommended because the server is a chat server: held-out chat KL falls by a third while text KL rises by a sixth. Among the chat-calibrated weightings the choice is one of composition, not measurement: KS-33mg and KS-33mc are tied on held-out KL (0.206 against 0.207), their text KL differs by 0.008 (under the 0.01 floor), and KS-33mc agrees on 7 more held-out IDs. KS-33mg is kept because it leaves out the prompts, much of which is the same six tool schemas repeated. If text and code matter more than chat, convert KS-33m instead; the converter reads either file.

`quench check --expert-bits 2.87 --rest-bits 4.5` plans at 65,536 positions:

| Variant | Planned | Spare | Context that fits |
| --- | ---: | ---: | ---: |
| KS-33m with MTP | 35.56 GiB, tight | 1.9 GiB | 131,072 |
| KS-33m with MTP and vision | 36.43 GiB, tight | 1.0 GiB | 122,880 |
| KS-30.2m with MTP | 32.73 GiB, fits | 4.7 GiB | 66,560 with room, 131,072 at all |
| KS-30.2m with MTP and vision | 33.60 GiB, tight | 3.8 GiB | 131,072 |

The hinge is what must share the GPU. The Metal Qwen3-TTS lane loads beside the active LLM, outside `--gpu-budget-gib`, after a headroom check, and needs about 4.26 GiB.
- KS-33m leaves no room for it: TTS requests would get 503 while NemoChonk is loaded.
- KS-30.2m (30.20 GiB, KL 0.256, dNLL +0.205) leaves room for it without vision.

If NemoChonk must coexist with Qwen3-TTS, take KS-30.2m. Otherwise take KS-33mg; chat agreement did not separate KS-30.2m from KS-33m (84.2% against 83.3%, about 2 of 240 IDs), and text KL does. KS-30.2m was allocated from text only and has no file; `export-allocation --budget 30.2 --chat-weight 1 --no-prompts --recipe KS-30.2mg/R-q4 --export …` writes its chat-calibrated version, which has not been evaluated.

Confidence is moderate:
- The ranking by KL held across five rounds and the held-out `ood` rows.
- The absolute numbers rest on 4,608 eval and 240 chat IDs.
- The allocation depends on the calibration text. Chat calibration closed half of the held-out chat KL gap to uniform q3 and cost text KL. The rest of the gap is not explained.
- The chat calibration and held-out rows are mostly reasoning openings (the first 48–64 generated IDs). Final answers, code blocks and tool-call output in chat format are barely sampled and not scored.
- The held-out chat set is 576 IDs from 12 prompts; one ID is 0.17 points. Under KS-33mg one prompt ("Why is the ocean salty?" at effort low: 24 of 48, KL 1.09) carries over 40% of the held-out KL; the gain holds without it.

### Reproducing

With `S="build/venv/bin/python -I tools/nemochonk_quant_study.py"` and `--model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` on each command:
- **Setup.** `$S sizes`, `$S chat-baseline --max-new 48`, then `$S calibrate` (8,192 IDs, about 3 minutes; writes `usage.json` and `usage_halves.json`).
- **Round 1.** `$S eval --round 1`
- **Round 2.** `$S eval --round 2 --only "E-mxfp4/R-q4c,E-mxfp4/R-q4c-gdp8,E-q3g64c,E-q3g128c,E-q2g128a,KS-31,KS-33,prune20/q3g128c"`
- **Round 3.** `$S eval --results results_round3.json --only "E-mxfp4/R-q4c,E-q3g128c,E-q2g128a,KS-30.2,KS-31,KS-33,prune20/q3g128c"`
- **Round 4.** `--only "KS-30.2s,KS-30.2m,KS-33s,KS-33m"`
- **Round 5.** `--only "E-mxfp4/R-q4,KS-33m/R-q4,KS-33m"`
- **Chat rows.** `$S chat-generate` (all 108 prompts decoded together, one `Variant` each so block and expert reads are shared; 64 IDs per calibration prompt, `--max-new 48` for the held-out ones; 103 minutes, peak footprint 12.7 GB; resumable). `$S save-chat-rows` writes the committed `tools/nemochonk_chat_calibration.json`, which the later commands read when `chat_rows.json` is absent. Then `$S chat-calibrate` (12 minutes; `usage_chat.json`, its halves and `usage_combined.json`) and `$S chat-calibrate --prompts-only` (7.5 minutes; `usage_chat_prompts.json`). `$S mix-usage --chat-weight 1 --no-prompts --save usage_text_gen.json`, `--chat-weight 0.5 --save usage_text_chat50.json` and `--chat-weight 0.25 --save usage_text_chat25.json` write the mixes.
- **Round 6.** `$S eval --usage-new usage_combined.json --heldout --results results_round6.json --only "KS-33m/R-q4,KS-33mc/R-q4,E-q3g128c"` (22 minutes, peak footprint 14.1 GB).
- **Round 7.** `$S eval --usage-new "g=usage_text_gen.json,h=usage_text_chat50.json,q=usage_text_chat25.json" --heldout --results results_round7.json --only "KS-33mg/R-q4,KS-33mh/R-q4,KS-33mq/R-q4"` (19 minutes, 14.1 GB). Round 7b: `$S eval --heldout --rows 1 --results results_round7b.json --only "KS-33m/R-q4"` for KS-33m's per-prompt held-out numbers (its aggregate reproduces round 6; its text KL covers one row only).
- **Allocation files.** `$S export-allocation --chat-weight 1 --no-prompts --recipe KS-33mg/R-q4 --export tools/nemochonk_alloc_ks33mg.json`; `--chat-weight 0 --recipe KS-33m/R-q4 --export tools/nemochonk_alloc_ks33m.json`. Both are byte-identical on rerun, and the KS-33m file has round 5's counts. `--recipe` and `--chat-weight` are required, so a file cannot carry the wrong name for its mix.

Results go to `build/nemochonk-study/`, which is not committed.

Quench files are read with `git show` at a pinned commit, and the stdlib and pydoc texts come from CPython 3.15.3. The script warns when a text no longer has its recorded hash. The published runs used the text from before the repository's history was rewritten for release. One word in the `mk/` row's 512 IDs now differs, so `ood` numbers can move slightly on a rerun. Every other row has the same IDs.

Rounds 1 and 2 were calibrated on the first four calibration rows only, so rerunning their usage-based candidates (`mix-*`, round-2 KS and prune20) now gives different allocations. Their `src/tokenizer.c` row was read before [#239](https://github.com/DeeStiz/quench/commit/78552febd5d88c0bd43326a360924ea6f253b449) changed the file past its first 512 IDs; the identical round 2 and 3 numbers confirm that the row is unchanged.

Run `eval` with `--only`: the full default set (16 policies with the head ablations) has not been run in one pass, and its memory is unmeasured.

### Tried and dropped

| Idea | Size | Result | Verdict |
| --- | ---: | --- | --- |
| MLX zero-exact rounding at 2 bits (q2g64) | 29.08 GiB | KL 1.21 | far worse than a free bias |
| q2g32 | 34.33 GiB | KL 1.33 | worse than q2g64 despite lower weight MSE |
| Hand allocation: top 29% of experts at q3, the rest q2g64 | 32.1 GiB | KL 0.59 | |
| Hand allocation: top 14.5% at q4 | 32.1 GiB | KL 0.75 | |
| First and last four MoE layers at q3 | 32.1 GiB | KL 1.03 | |
| MXFP4 for the rest | | KL 0.086 against 0.057 | |
| Clip search on the rest | | no gain | |
| Square-root or mean smoothing of usage | | within 0.005 KL of raw | mean kept as a hedge |
| Clip search on the rest (`q4c`) | | 0.1559 against 0.1550 under KS-33m | plain MLX-rule q4 kept |
| Pruning the 20% least-used experts | 30.1 GiB | KL 0.161 | chat agreement 79.6%; not recommended without chat-format calibration |
| Head at q4g64 | −0.19 GiB | up to +0.017 KL | kept q6g64 |
| Chat calibration, prompts and continuations (KS-33mc) | 33.0 GiB | text KL 0.189, held-out chat 84.7% / KL 0.207 | KS-33mg matches its held-out KL with less text loss |
| Chat calibration at half weight (KS-33mh) | 33.0 GiB | text KL 0.176, held-out KL 0.233 | in between; no weighting kept text within 0.01 of KS-33m |
| Chat calibration at quarter weight (KS-33mq) | 33.0 GiB | text KL 0.169, held-out KL 0.246 | as above |
| Usage collected during greedy decoding | | | not used: a separate unpadded pass gives halves and the prompts' share; padding would have added pad-token routing |

### Still uncertain without CUDA

- There are no reference logits from vLLM. The oracle's absolute accuracy, and so the study's baseline, rests on consistency and A/B evidence, not on a comparison.
- The served path's own rounding (MXFP8 activations, FP8 KV) is emulated. Its KL of 0.0074 is small beside every candidate.
- Sparse attention selection past 2,048 positions is untested against the official implementation, and the study never engaged it.
- MTP acceptance and vision quality under requantisation are not measured. Their sizes are.


## Converter core (`tools/nemochonk_convert.py`)

Step 1 of [Next: Metal](nemochonk.md#next-metal). numpy and the standard library only (no torch), so `make portable-test` runs its tests on Linux. The [acceptance tests](../tests/nemochonk_convert_test.py) were written before the code and pin:

- `quantize(w, bits, group, mode)` and `dequantize`: mode `""` is MLX's rule (the study's `affine()` without clip; equal to it bit for bit), `"c"` and `"a"` the study's free-range searches (`affine_free()`). Scales and biases are BF16 bits; `dequantize` is `code · scale + bias` in F32 with two roundings, as the study computes it.
- `pack_codes` and `unpack_codes`: one LSB-first bit stream per row in little-endian `uint32` words, for any width from 1 to 8 bits (3- and 6-bit codes cross words). Codes that do not fit are refused.
- `mxfp4_dequant`: E2M1 codes, low nibble first, UE8M0 scale `2^(e − 127)` per 32 values.
- `allocate(usage, budget_bpw)`: the study's greedy knapsack with mean smoothing and ties to the lowest (layer, expert). The converter itself reads the widths from the allocation file and never reallocates; `allocate` is there so the rule that makes those files is tested.
- `write_safetensors` and the streaming `ShardWriter`: every tensor starts on a 16-byte file offset (the header is padded with spaces to 16 bytes), each gap before a boundary is indexed as a zero `U8 [gap]` tensor named `__pad__.<n>` so the byte buffer has no holes (the safetensors format forbids them), and data whose size disagrees with its shape is refused. Names starting `__pad__.` are reserved.

The searches are vectorised over groups in slices of 8,192 groups, so the temporaries stay in cache; nothing loops per weight. One expert's two matrices take 0.14 s at q2g128a (16 clip pairs) and 0.067 s at q3g128c or q4g128c (5 pairs) on one core of the M5 Max.

```
make nemochonk-convert-test                 # model-free; part of portable-test
make nemochonk-convert                      # the conversion (Mac, ~14 minutes)
make nemochonk-convert-verify               # headers, alignment, sizes, sampled round trip
```

