// Modular Gemma 4 MoE scratch allocation and Metal graph emission.
// See gemma4_moe.h and src/gemma4_moe.metal.
#include "gemma4_moe.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

int stage_buffer(size_t);

#define BIT(n) (1u << (n))

static const qd_signature moe_signatures[] = {
    {"gemma4_moe_router_norm", 3, BIT(2), 0},
    {"gemma4_moe_route", 4, BIT(2) | BIT(3), 0},
    {"gemma4_moe_geglu_q4", 9, BIT(8), 0},
    {"gemma4_moe_down_q4", 7, BIT(6), 0},
    {"gemma4_moe_plan", 4, BIT(1) | BIT(2) | BIT(3), 0},
    {"gemma4_moe_pack", 3, BIT(2), 0},
    {"gemma4_moe_combine", 4, BIT(3), 0},
    {"gemma4_moe_add", 3, BIT(2), 0},
};

static const char *const moe_kernel_names[] = {
    "gemma4_moe_router_norm", "gemma4_moe_route", "gemma4_moe_geglu_q4",
    "gemma4_moe_down_q4",     "gemma4_moe_plan",  "gemma4_moe_pack",
    "gemma4_moe_combine",     "gemma4_moe_add",   "affine_staged_q8",
};

int gemma4_moe_register(void) {
  return qd_register_signatures(
      moe_signatures, sizeof moe_signatures / sizeof *moe_signatures);
}

const char *const *gemma4_moe_kernels(uint32_t *count) {
  *count = sizeof moe_kernel_names / sizeof *moe_kernel_names;
  return moe_kernel_names;
}

static uint32_t grouped_cap(uint32_t slots, uint32_t experts) {
  uint32_t active = slots < experts ? slots : experts;
  return (slots + active * 31u + 31u) & ~31u;
}

static uint32_t grouped_bound(uint32_t cap, uint32_t slots, uint32_t experts) {
  uint32_t active = slots < experts ? slots : experts;
  return cap / 64u + active;
}

int gemma4_moe_alloc(const gemma4_config *c, uint32_t chunk,
                     gemma4_moe_scratch *s, uint64_t *scratch_bytes,
                     uint64_t limit, char *error, size_t error_size) {
  memset(s, 0, sizeof *s);
  uint32_t m = (chunk + 15u) & ~15u;
  uint32_t H = c->hidden, E = c->num_experts, K = c->top_k, MF = c->moe_ff;
  uint32_t max_slots = chunk * K;
  uint32_t small_slots = (chunk < 8u ? chunk : 8u) * K;

  s->max_cap = chunk > 8u ? grouped_cap(max_slots, E) : 0u;
  s->max_bound = chunk > 8u ? grouped_bound(s->max_cap, max_slots, E) : 0u;

  struct {
    uint32_t *handle;
    size_t bytes;
  } bufs[] = {
      {&s->r_in, (size_t)m * H * 2u},
      {&s->r_logits, (size_t)m * E * 2u},
      {&s->ids, (size_t)max_slots * 4u},
      {&s->wts, (size_t)max_slots * 4u},
      {&s->h2_in, (size_t)m * H * 2u},
      {&s->h2_out, (size_t)m * H * 2u},
      {&s->mid_small, (size_t)small_slots * MF * 2u},
      {&s->pos, chunk > 8u ? (size_t)max_slots * 4u : 0u},
      {&s->owner, chunk > 8u ? (size_t)(s->max_cap / 32u) * 4u : 0u},
      {&s->runs, chunk > 8u ? (size_t)(s->max_bound + 1u) * 4u : 0u},
      {&s->packed_in, chunk > 8u ? (size_t)s->max_cap * H * 2u : 0u},
      {&s->g_buf, chunk > 8u ? (size_t)s->max_cap * MF * 2u : 0u},
      {&s->u_buf, chunk > 8u ? (size_t)s->max_cap * MF * 2u : 0u},
      {&s->packed_out, chunk > 8u ? (size_t)s->max_cap * H * 2u : 0u},
  };
  for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) {
    if (!bufs[i].bytes)
      continue;
    *scratch_bytes += bufs[i].bytes;
    if (*scratch_bytes > limit) {
      if (error_size)
        snprintf(error, error_size, "Gemma MoE scratch limit exceeded");
      return -1;
    }
    int h = stage_buffer(bufs[i].bytes);
    if (h < 0) {
      if (error_size)
        snprintf(error, error_size, "Gemma MoE scratch allocation failed");
      return -1;
    }
    *bufs[i].handle = (uint32_t)h;
  }
  return 0;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define UP(n, d) (((n) + (d) - 1u) / (d))

void gemma4_moe_emit(q35_graph *g, const gemma4_config *c,
                     const gemma4_moe_layer *ml, const gemma4_moe_scratch *s,
                     uint32_t x_in, uint32_t h1_in, uint32_t work_buf,
                     uint32_t m, uint32_t pos) {
  uint32_t H = c->hidden, E = c->num_experts, K = c->top_k, MF = c->moe_ff;
  float inv_sqrt_h = q35_bf16_round(1.0f / sqrtf((float)H));

  // 1. Router: rms_norm(x, router.scale * H^-0.5) -> router.proj -> top-k softmax * per_expert_scale
  q35_emit(g, "gemma4_moe_router_norm", B(x_in, ml->router_scale, s->r_in), 3,
           B(H, q35_f32_bits(inv_sqrt_h), q35_f32_bits(c->rms_eps)), 3, 1, m,
           1, 256);
  if (m < 16u) {
    q35_matrix_linear(g, s->r_in, ml->router_proj, s->r_logits, H, E, m);
  } else {
    uint32_t rows = (m + 15u) & ~15u;
    const char *kname =
        ml->router_proj.bits == 8u ? "affine_staged_q8" : "affine_staged_q4";
    q35_emit(g, kname,
             B(s->r_in, ml->router_proj.weight, ml->router_proj.scales,
               ml->router_proj.biases, s->r_logits, s->r_in, s->r_in),
             7, B(H, E, rows, ml->router_proj.group, 0, 1), 6, E / 64u,
             (rows + 63u) / 64u, 1, 128);
  }
  q35_emit(g, "gemma4_moe_route",
           B(s->r_logits, ml->per_expert_scale, s->ids, s->wts), 4, B(E, K), 2,
           1, m, 1, 256);

  // 2. Expert input norm: h2_in = pre_feedforward_layernorm_2(x)
  q35_emit(g, "gemma_norm", B(x_in, ml->pre_ff2, s->h2_in), 3,
           B(H, 1, 0, 0, pos), 5, 1, m, 1, 256);

  // 3. Sparse SwitchGLU experts -> work_buf
  uint32_t slots = m * K;
  if (m <= 8u) {
    q35_emit(g, "gemma4_moe_geglu_q4",
             B(s->h2_in, s->ids, ml->gate.weight, ml->gate.scales,
               ml->gate.biases, ml->up.weight, ml->up.scales, ml->up.biases,
               s->mid_small),
             9, B(H, MF, K), 3, UP(MF, 4u), slots, 1, 128);
    q35_emit(g, "gemma4_moe_down_q4",
             B(s->mid_small, s->ids, s->wts, ml->down.weight, ml->down.scales,
               ml->down.biases, work_buf),
             7, B(H, MF, K), 3, UP(H, 4u), m, 1, 128);
  } else {
    uint32_t cap = grouped_cap(slots, E);
    uint32_t bound = grouped_bound(cap, slots, E);
    q35_emit(g, "gemma4_moe_plan", B(s->ids, s->pos, s->owner, s->runs), 4,
             B(slots, E), 2, 1, 1, 1, 256);
    q35_emit(g, "gemma4_moe_pack", B(s->h2_in, s->pos, s->packed_in), 3,
             B(H, K), 2, slots, 1, 1, 256);
    q35_emit(g, "affine_staged_q4",
             B(s->packed_in, ml->gate.weight, ml->gate.scales, ml->gate.biases,
               s->g_buf, s->owner, s->runs),
             7, B(H, MF, cap, 64, 1, 1), 6, MF / 64u, bound, 1, 128);
    q35_emit(g, "affine_staged_q4",
             B(s->packed_in, ml->up.weight, ml->up.scales, ml->up.biases,
               s->u_buf, s->owner, s->runs),
             7, B(H, MF, cap, 64, 1, 1), 6, MF / 64u, bound, 1, 128);
    q35_emit(g, "gemma_geglu", B(s->g_buf, s->u_buf), 2, B(cap * MF), 1,
             UP(cap * MF, 256u), 1, 1, 256);
    q35_emit(g, "affine_staged_q4",
             B(s->g_buf, ml->down.weight, ml->down.scales, ml->down.biases,
               s->packed_out, s->owner, s->runs),
             7, B(MF, H, cap, 64, 1, 1), 6, H / 64u, bound, 1, 128);
    q35_emit(g, "gemma4_moe_combine",
             B(s->packed_out, s->pos, s->wts, work_buf), 4, B(H, K, m), 3,
             UP(m * H, 256u), 1, 1, 256);
  }

  // 4. h2 = post_feedforward_layernorm_2(experts_out); work_buf = h1 + h2
  q35_emit(g, "gemma_norm", B(work_buf, ml->post_ff2, s->h2_out), 3,
           B(H, 1, 0, 0, pos), 5, 1, m, 1, 256);
  q35_emit(g, "gemma4_moe_add", B(h1_in, s->h2_out, work_buf), 3, B(m * H), 1,
           UP(m * H, 256u), 1, 1, 256);
}
#undef UP
#undef B
