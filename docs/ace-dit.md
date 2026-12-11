# ACE-Music DiT in Quench

Status: on `feat/ace-music-dit`. Synthetic-weight parity only; nothing here has run on the real
checkpoint payloads. Design context: [ace-music.md](ace-music.md), flow solver:
[ace-flow.md](ace-flow.md).

Oracle: upstream `acemusic/backend/mlx/dit.py` at 7a47038 (`Tower`, `_gdn`,
`_attention_with_query`, `_apply_refiner`, `AceMusicFlashDiT._forward` / `generate`), cross-read
with the PyTorch backend (`dit.py`, `dit_model.py`, `dit_tower.py`) and `solver.py`. The notation
below is the MLX path; where the PyTorch path differs it is noted.

## Files

| File | Role |
| --- | --- |
| `src/ace_dit.{h,c}` | config + header manifest, weight binding, text encoders, DiT forward graph, window sampler |
| `src/qwen35_ops.{metal,c,h}` (additive entries) | `q35_bias_add`, `q35_silu`, `q35_conv_silu_dir`, `q35_gdn_scan`, `q35_refiner` |
| `src/dit_main.c` | `build/quench-dit` |
| `mk/ace_dit.mk` | binaries and test targets |
| `tests/ace_dit_reference.py` | synthetic checkpoint + upstream MLX oracle (CPU, bf16 and float32) |
| `tests/ace_dit_parity_test.py` | Quench vs oracle (GPU, through `tests/qwen35_gpu_guard.sh`) |
| `tests/ace_dit_manifest_test.py` | `quench-dit --check` on synthetic and real headers (CPU) |

## Checkpoint (`dit/`, 1,003 tensors)

`config.json` has `tower` (DiT backbone), `text_tower` (both text encoders) and `sampler`.
Neither tower config lists `full_attention_interval`; mlx_lm's `TextModelArgs` default (4)
applies, so layers 3, 7, ..., 23 are attention and the rest GatedDeltaNet (`text_tower` also
lists the same pattern as `layer_types`, which Quench checks). All tensors are BF16 except
`silence_latents` (F32 `[1, 10000, 128]`) and `refiner_scale` (F32 scalar). Three
`refiner_scale` payloads sit at offsets that are not 8-byte aligned (weights may sit anywhere).

| Prefix | Tensors |
| --- | --- |
| `prompt_encoder.`, `lyrics_encoder.` | `embed_tokens.weight [248320, 1024]`, `transformer.layers.{0..23}.*` (Qwen3.5 layers, hidden 1024, MLP 3584), `norm.weight` |
| (root) | `prompt_null_emb [1, 1024]`, `lyrics_null_emb [1, 1024]`, `silence_latents` |
| `model.transformer.layers.{0..23}.*` | Qwen3.5 layers, hidden 2048, MLP 6144; `refiner_key`, `refiner_value [16, 2048]`, `refiner_scale []` on layers 18-23 |
| `model.` | `final_norm.weight`, `target_proj`, `src_proj` (`[2048, 128]` + bias), `proj_in.weight [2048, 8192, 1]` + bias, `proj_out.weight [2048, 2048, 1]` (ConvTranspose1d `[in, out, k]`) + bias, `prompt_proj`, `lyric_proj` (`[2048, 1024]` + bias), `flow_head [128, 2048]` + bias, `t_embed.mlp.{0,2}` (`[2048, 256]`, `[2048, 2048]` + biases), `embeddings.mask_embed [2, 2048]`, `embeddings.time_embed [4096, 2048]`, `embeddings.ace_music_token_embed [32768, 512]`, `embeddings.ace_music_token_proj [2048, 512]` (no bias), `vocal_ref_encoder.null_token [1, 1, 2048]` |

## Forward math

`rms(x, w) = x * rsqrt(mean(x^2) + 1e-6) * (1 + w)` (offset RMSNorm; computed in F32, rounded
to BF16). All activations are BF16 between ops in upstream; Quench rounds at the same places
(see the numerics section for the exceptions).

### Qwen3.5 layer (shared by the three towers)

    n = rms(h, input_layernorm)
    u = attention(n) if (i + 1) % 4 == 0 else gdn(n, direction(i))
    [DiT layers 18-23: u = refiner(u, query)]
    h = h + u
    h = h + down(silu(gate(m)) * up(m)),  m = rms(h, post_attention_layernorm)
    final: rms(h, norm)

**Attention** (8 query / 2 KV heads of D = 256, output gate):

    [q | gate] per head = q_proj(n)             # [S, heads, 2D]
    q = rms(q, q_norm); k = rms(k_proj(n), k_norm); v = v_proj(n)
    q, k = rope(first 64 channels, half-split (traditional=False), theta 1e7, positions 0..S-1)
    o = softmax(q k^T / sqrt(D) + mask) v      # GQA
    u = o_proj(o * sigmoid(gate))

Text towers: causal mask. DiT: bidirectional over the valid rows. The text tower config's
interleaved mrope (`[11, 11, 10]`) degenerates to plain RoPE because all three position axes
carry the same index.

**GatedDeltaNet** (upstream `_gdn`, not mlx_lm's module path; 16 key / 16 value heads of 128):

    qkv = in_proj_qkv(n)                       # [S, 2*Hk*Dk + Hv*Dv]
    c = silu(depthwise_conv(qkv, conv1d.weight [C, 1, 4]))   # causal in scan order, zero pad
    q, k, v = split(c)                         # q_ref = q (refiner query, before L2 norm)
    q = q * rsqrt(sum(q^2) + 1e-6) * Dk^-0.5;  k = k * rsqrt(sum(k^2) + 1e-6)   # per head
    g = exp(-exp(A_log) * softplus(in_proj_a(n) + dt_bias));  beta = sigmoid(in_proj_b(n))
    S_0 = 0;  for t in scan order: S = g S;  d = (v - S k) beta;  S += d k^T;  y_t = S q
    u = out_proj( rms0(y) * norm.weight * silu(in_proj_z(n)) )   # rms0: plain RMSNorm per Dv head

`direction(i)`: in the DiT (bidirectional tower), **odd-indexed GDN layers (1, 5, 9, 13, 17,
21) scan in reverse**. Upstream applies the involution `reverse = where(p < valid_end,
valid_end - 1 - p, p)` to the whole packed sequence (text, time token and audio) before the
GDN and again after it (also to the refiner query). On the valid rows this is a full reversal,
so the convolution becomes anti-causal (`c_t = sum_k w_k x_{t + K - 1 - k}`, zero past the end)
and the recurrence runs from the last row to the first. Quench runs the reversed scan in place
(`q35_conv_silu_dir`, `q35_gdn_scan` with the reverse flag) instead of gathering rows. Even
GDN layers and the text towers scan forward.

**Refiner** (DiT layers 18-23, upstream `_apply_refiner`, applied to the mixer output before
the residual, audio rows only):

    heads = 8 (attention layers 19, 23) or 16 (GDN layers 18, 20, 21, 22); dq = 2048 / heads
    K, V = refiner_key, refiner_value reshaped [16, heads, dq] -> [heads, 16, dq]
    query: attention layers: q after q_norm and RoPE; GDN layers: q_ref (post conv+SiLU, pre L2)
    for audio rows r >= audio_start (valid rows only):
        u_r += refiner_scale * softmax(q_r K^T / sqrt(dq)) V

Upstream requires exactly 24 layers and width 2048 for the refiner. Quench requires the six
refiner layers to be the last six of the tower and `heads * dq == hidden` (the same identity
at any width), so the synthetic model can be narrow.

### Text conditions (once per caption / lyrics)

    prompt = rms(tower_prompt(prompt_encoder.embed_tokens[caption_ids]), prompt_encoder.norm)
    lyric  = rms(tower_lyric(lyrics_encoder.embed_tokens[lyric_ids]), lyrics_encoder.norm)

Caption IDs are truncated to 512 and lyric IDs to 2048 by the tokenizer call (the caller's
job; `quench-dit` enforces the limits). Formatting the caption/lyric text
(`acemusic.lm.conditions.format_condition`, including py3langid language detection) is a
pipeline concern and stays outside the DiT. **Precision note:** upstream's default
`ACEMUSIC_WEIGHT_BITS=4` (MLX) and `ACEMUSIC_ENCODER_BITS=4` (PyTorch) quantize every text
encoder Linear to 4 bits at load. Quench runs the checkpoint's BF16 weights, i.e. upstream's
`ACEMUSIC_WEIGHT_BITS=16`; the oracle runs that setting.

### DiT velocity `v(x, t)` for one window of F frames

Per window (constant over steps; `p` is the window-relative frame index):

    source = tile(silence_latents[0], ...)[:F]                         # F32 -> BF16
    static = [src_proj(source) | mask_embed[1] | time_embed[m_p]]       # [F, 3*2048]
    m_p = p / 5 + 1 if p % 5 == 0 else 0
    music = ace_music_token_proj(ace_music_token_embed[codes])          # [F, 2048]
    text  = [prompt_proj(prompt) ; lyric_proj(lyric) ; vocal_ref_encoder.null_token]  # P+L+1 rows

Per evaluation:

    target = target_proj(x)                                             # x: F32 -> BF16
    audio  = proj_in.weight[:, :, 0] . [target | static] + proj_in.bias + music
    e      = [cos(t f), sin(t f)],  f_i = exp(-ln(10000) i / 128), i < 128   # BF16, t in [0, 1]
    temb   = t_embed.mlp.2(silu(t_embed.mlp.0(e)))
    seq    = [text ; temb ; audio]          S = P + L + 2 + F, audio_start = P + L + 2
    h      = final_norm(tower(seq))         # bidirectional, refiner on audio rows
    v      = flow_head(h[audio_start:] . proj_out.weight[:, :, 0] + proj_out.bias)

The unconditional branch (guidance only) replaces `prompt` / `lyric` with `prompt_null_emb` /
`lyrics_null_emb` broadcast to P / L rows; the vocal token stays.

**Padding.** MLX's streaming path always builds 768 frames (`ids[-1]` repeated), masks keys
past `valid_end = P + L + 2 + F`, keeps padding rows in place under the reversal involution,
skips them in the refiner and multiplies the velocity by the valid mask. Every valid row is
therefore exactly the same function of the valid rows alone, which is what PyTorch's streaming
path computes (F rows). Quench computes only the F valid rows (`S = P + L + 2 + F`). In
whole-song mode (`full_context`) an odd F gets one extra row holding silence, mask id 0 and the
last code, which takes part in attention; Quench supports that as `full_context`.

## Window sampler (upstream `generate`, streaming mode)

Inputs: codes `[F]` (F <= 768), the previous window's latent overlap `reference [R, 128]` (R < F,
R = 0 for the first window), `redo <= R`, noise `[F, 128]` (or `[768, 128]`, first F rows used),
steps, sampler, guidance scale. `locked = R - redo`.

    grid_i = shift * u_i / (1 + (shift - 1) u_i),  u_i = fl32(fl32(-i) / steps + 1)   # MLX linspace(1, 0, steps + 1)
    v(x, t): if locked: x[:locked] = (1 - t) reference[:locked] + t noise[:locked]
             pred = DiT(x, t)
             if scale == 1 or not (interval_start <= step / steps < interval_end): return pred
             uncond = DiT_null(x, t); return CFG or APG (momentum -0.75, eta 0, norm threshold 2.5)
    x = AB3(noise, grid, v)        # midpoint start, AB2, AB3; steps + 1 evaluations; or Euler
    if redo: w = linspace(0, 1, redo);  out = [ref[:locked] ; ref[locked:] (1 - w) + x[locked:R] w ; x[R:F]]
    else:    out = [ref ; x[R:F]]

**What upstream actually uses at inference.** `config.json` `sampler.num_steps = 50` is not
read by either backend: the step count comes from the request, defaulting to
`solver.default_steps(sampler)` = 15 intervals for `ab3` (the default sampler, **16 DiT
evaluations per window**: the midpoint adds one), 50 for `euler50`, 16 otherwise.
`cfg_scale` defaults to 1.0 (`options.py`: "evaluated: no guidance"); at scale 1 the MLX path
returns the conditional prediction alone (`if scale == 1 ... return pred`) and never runs the
unconditional branch, and PyTorch rejects any other scale. So **guidance is inactive in the
evaluated recipe**; the APG settings only matter for a non-default `cfg_scale`. `shift` is 1.0
(a linear grid). Windows: the first is 256 frames (`CONTEXT`; 768 with `fixed_window`), later
ones re-render a 256-frame overlap (redo 16 by default: 240 locked frames, 16 blended) plus up to
512 new frames; every window reuses the song's seed.

## Quench implementation notes

- Weights are mapped read-only in up-to-1-GiB spans (tensor slices); tensors at offsets that
  are not 8-byte aligned are copied. `proj_out` is transposed once into `[out, in]` and the
  refiner constants into `[heads, 16, dq]` at load (CPU).
- Linear layers use `quant_bf16_linear_small` / `q35_linear_range` (the latter writes into a
  column range of a wider buffer: the `[target | static]` concatenation and the sequence rows);
  biases are added by `q35_bias_add`. These kernels are correct for any row count but were
  written for few rows; they are **not** tuned for the 800-3,300-row DiT sequence.
- The solver is `flow.h` (`qf_solve`, CPU float buffers, `qf_apg` / `qf_cfg` for guidance);
  the velocity callback uploads `bf16(x)` (after the locked-row interpolation in F32), records
  and submits one forward graph, and reads the BF16 velocity back.
- `flow.h` gaps (handled in `ace_dit.c`): `qf_times` computes `u` as `(steps - i) / steps`,
  which differs in the last bit from MLX's `linspace` for many step counts (9 of 16 nodes at
  15 steps), so `ace_dit.c` builds the MLX grid itself; `flow.h` should gain an
  `qf_times_mlx` (or a linspace flavor flag). `qf_apg` keeps its momentum in F32 while
  upstream rounds it to BF16 (only relevant for `cfg_scale != 1`).

## Numerics

Upstream rounds to BF16 wherever MLX materializes a BF16 array. Quench matches that, except:
linear layers with bias round twice (matmul, then bias add) where MLX's `addmm` rounds once;
`proj_in`'s music add is a separate BF16 add (as upstream). The GDN L2 norm follows upstream's
`rsqrt(sum(x^2) + 1e-6)` in BF16 steps. The gate is the float32 oracle (every parameter and
activation cast to F32 by running upstream's own code with `bfloat16` mapped to `float32`),
compared with how far MLX's own BF16 run sits from it.

## Validation

See `tests/ace_dit_reference.py` and `tests/ace_dit_parity_test.py`; results are recorded in
the branch's commit messages and the section below.
