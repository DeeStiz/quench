// The Klein prompt encoder consumes all 512 query rows. Padded rows attend
// to real keys only and remain present in the three hidden-state taps.
#include "klein.h"

static A rope(A x) {
  mlx_optional_float base = {1000000.f, true};
  return OP(fast_rope, x, HEAD, false, base, 1.f, 0, none);
}

A encode_prompt(const uint32_t *ids, int length) {
  int stage = used;
  open_stage("text_encoder/model-00001-of-00002.safetensors",
             "text_encoder/model-00002-of-00002.safetensors");
  float *bias = malloc(TEXT * TEXT * sizeof(float));
  if (!bias)
    fail("mask allocation");
  for (int i = 0; i < TEXT; i++)
    for (int j = 0; j < TEXT; j++)
      bias[i * TEXT + j] = (j <= i && j < length) ? 0.f : -INFINITY;
  A mask = cast(hold(mlx_array_new_data(bias, DIMS(TEXT, TEXT), MLX_FLOAT32)),
                MLX_BFLOAT16);
  free(bias);
  A indices = hold(mlx_array_new_data(ids, DIMS(TEXT), MLX_UINT32));
  int mark = used;
  A x = OP(take_axis, weight("model.", "embed_tokens.weight"), indices, 0);
  A taps[3];
  for (int i = 0; i < 27; i++) {
    char p[48];
    snprintf(p, sizeof p, "model.layers.%d.", i);
    A a = rms(x, weight(p, "input_layernorm.weight"));
    A q = heads(linear(a, p, "self_attn.q_proj.weight"), HEAD);
    A k = heads(linear(a, p, "self_attn.k_proj.weight"), HEAD);
    A v = heads(linear(a, p, "self_attn.v_proj.weight"), HEAD);
    q = rope(rms(q, weight(p, "self_attn.q_norm.weight")));
    k = rope(rms(k, weight(p, "self_attn.k_norm.weight")));
    x = add(x, linear(attend(q, k, v, mask), p, "self_attn.o_proj.weight"));
    a = rms(x, weight(p, "post_attention_layernorm.weight"));
    A ff = mul(silu(linear(a, p, "mlp.gate_proj.weight")),
               linear(a, p, "mlp.up_proj.weight"));
    x = finish(mark, add(x, linear(ff, p, "mlp.down_proj.weight")));
    if ((i + 1) % 9 == 0) {
      taps[i / 9] = x;
      mark = used;
    }
  }
  A out = finish(stage, cat(cat(taps[0], taps[1], 1), taps[2], 1));
  close_stage();
  return out;
}
