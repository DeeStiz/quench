// Gemma 4 text adapter for MLX affine files (12B Unified, 26B-A4B MoE, 31B
// Dense, E2B, E4B). Config/role validation lives in gemma4_config.c, the kernels of each
// matrix format in gemma4_ops.c, decode steps in gemma4_step.c; MoE routing and
// SwitchGLU live in gemma4_moe.c + gemma4_moe.metal.
#include "adapter.h"
#include "verify_width.h"
#include "checkpoint.h"
#include "copy_draft.h"
#include "draft_costs.h"
#include "gemma4_config.h"
#include "gemma4_draft_run.h"
#include "gemma4_moe.h"
#include "gemma4_ops.h"
#include "gemma4_park.h"
#include "gemma4_scratch.h"
#include "gemma4_step.h"
#include "gemma4_table.h"
#include "graph_cache.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "logit_sampler.h"
#include "layer_ops.h"
#include "park_store.h"
#include "stage_device.h"
#include "turn_state.h"
#include "vision.h"
#include "weights_bind.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  MAX_OPS = 2048,
  GEMMA_VARIANTS = 64,
  PARTS = GEMMA4_PARTS,
  GLOBAL_RECORD = GEMMA4_GLOBAL_RECORD
};

static const qd_signature signatures[] = {
    {"gemma_embed_scale", 2, 1, 0},    {"gemma_residual", 3, 1, 0},
    {"gemma_post_norm_residual", 6, 48, 0},
    {"gemma_geglu", 2, 1, 0},          {"gemma_softcap", 1, 1, 0},
    {"gemma_norm", 3, 4, 0},           {"gemma_append", 4, 12, 0},
    {"gemma_global_prefill", 5, 8, 0}, {"gemma_local_prefill", 5, 8, 0},
    {"gemma_global_parts", 4, 8, 0},   {"gemma_global_gqa_parts", 4, 8, 0},
    {"gemma_global_merge", 2, 2, 0},   {"gemma_local_gqa_parts", 4, 8, 0},
    {"gemma_local_merge", 2, 2, 0},    {"gemma_attention", 5, 8, 0},
    {"gemma_pick", 2, 2, 0},           {"gemma_layer_inputs", 3, 1, 0},
    {"gemma_input_glu", 2, 1, 0},
    // E2B and E4B: a window of 512 positions
    {"gemma_attention_w512", 5, 8, 0}, {"gemma_local_gqa_parts_w512", 4, 8, 0},
    {"gemma_local_prefill_w512", 5, 8, 0}};

typedef struct {
  qd_checkpoint *ck; // holds the names in weights
  qd_weights *weights;
  qs_sampler *sampler;
  gemma4_park *park;
  gemma4_config cfg;
  gemma4_roles roles;
  gemma4_moe_scratch moe;
  gemma4_table table; // of the per-layer inputs, with buffers for a step's rows
  gemma4_input_buffers in;
  uint32_t cap, chunk, work_rows, ends, gpu_cores;
  gemma4_drafter *drafter; // the draft model, if any
  uint32_t verify;         // most tokens a step checks, copied or drafted
  uint32_t gram, limit, row, valid, written, saved_count, saved_token;
  qd_copier copier;
  uint32_t *history;
  uint16_t *saved;
  uint32_t ids, x, hidden, q, k, v, qr, kr, vr, context, update, gate, up, last,
      logits, pairs, token, partial, squares, update_squares;
  uint32_t i8_codes, i8_steps;
  int steps; // decode steps take the kernels of gemma4_step.c
  int int8_prefill; // opt-in 8-bit prompt projections (--prefill int8)
  uint64_t scratch;
  int opened, failed;
  double bind_s, prewarm_s, gpu_s, *times;
  qd_graph_cache cache;
  qd_op ops[MAX_OPS];
  char error[512];
} gemma;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static int fail(gemma *e, const char *fmt, ...) {
  va_list args;
  va_start(args, fmt);
  vsnprintf(e->error, sizeof e->error, fmt, args);
  va_end(args);
  return -1;
}

static uint32_t up_div(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static int state(gemma *e, uint64_t limit) {
  const gemma4_config *c = &e->cfg;
  uint32_t V = c->vocab, L = c->layers, WINDOW = c->window;
  e->times = calloc(e->cap, sizeof(double));
  e->history = calloc(e->cap, sizeof(uint32_t));
  e->saved = calloc(V, sizeof(uint16_t));
  if (!e->times || !e->history || !e->saved)
    return fail(e, "cannot allocate chunk timings");
  for (uint32_t i = 0; i < L; i++) {
    gemma4_layer *l = e->roles.layers + i;
    int is_full = c->layer_is_full[i];
    uint32_t d = is_full ? c->global_head_dim : c->head_dim;
    uint32_t kvh = is_full ? c->global_kv_heads : c->kv_heads;
    uint32_t ring = WINDOW + e->work_rows - 1u;
    l->slots = is_full || e->cap < ring ? e->cap : ring;
    if (!gemma4_owns_kv(c, i)) {
      const gemma4_layer *from = e->roles.layers + gemma4_kv_layer(c, i);
      l->kc = from->kc;
      l->vc = from->vc;
      continue;
    }
    size_t bytes = (size_t)l->slots * d * kvh * 2u;
    int k = stage_buffer(bytes), v = stage_buffer(bytes);
    if (k < 0 || v < 0)
      return fail(e, "Gemma KV allocation failed at layer %u", i);
    l->kc = (uint32_t)k;
    l->vc = (uint32_t)v;
  }
  // One buffer per size in gemma4_scratch_sizes, in its order.
  size_t bytes[GEMMA4_SCRATCH];
  gemma4_scratch_sizes_for(c, e->work_rows, e->cap, e->verify, e->gpu_cores, bytes);
  if (e->drafter && !e->steps)
    bytes[GEMMA4_PARTIAL] = gemma4_row_part_bytes_for(c, e->cap, e->verify + 1u, e->gpu_cores);
  uint32_t *const handle[GEMMA4_SCRATCH] = {
      &e->ids,    &e->ends, &e->x,      &e->hidden,  &e->update,
      &e->q,      &e->qr,   &e->context, &e->k,      &e->v,
      &e->kr,     &e->vr,   &e->gate,   &e->up,      &e->last,
      &e->partial, &e->logits, &e->pairs, &e->token, &e->squares,
      &e->update_squares, &e->in.rows, &e->in.table.weight, &e->in.table.scales,
      &e->in.table.biases, &e->in.inputs};
  for (size_t i = 0; i < GEMMA4_SCRATCH; i++) {
    if (!bytes[i])
      continue;
    e->scratch += bytes[i];
    if (e->scratch > limit)
      return fail(e, "Gemma scratch limit exceeded");
    int h = stage_buffer(bytes[i]);
    if (h < 0)
      return fail(e, "Gemma scratch allocation failed");
    *handle[i] = (uint32_t)h;
  }
  if (c->layer_inputs) {
    e->in.table.bits = c->input_table.bits;
    e->in.table.group = c->input_table.group;
    if (c->input_table.bits >= QD_TYPE_GGML)
      e->in.table.scales = e->in.table.biases = e->in.table.weight;
    uint32_t *rows = stage_data(e->in.rows);
    for (uint32_t i = 0; i < ((e->work_rows + 15u) & ~15u); i++)
      rows[i] = i;
  }
  if (c->enable_moe && gemma4_moe_alloc(c, e->work_rows, &e->moe, &e->scratch,
                                        limit, e->error, sizeof e->error))
    return -1;
  if (e->int8_prefill) {
    size_t i8_c = 0, i8_s = 0;
    gemma4_int8_scratch_sizes(c, e->work_rows, &i8_c, &i8_s);
    if (i8_c && i8_s) {
      e->scratch += i8_c + i8_s;
      if (e->scratch > limit)
        return fail(e, "Gemma scratch limit exceeded");
      int hc = stage_buffer(i8_c), hs = stage_buffer(i8_s);
      if (hc < 0 || hs < 0)
        return fail(e, "Gemma int8 scratch allocation failed");
      e->i8_codes = (uint32_t)hc;
      e->i8_steps = (uint32_t)hs;
    }
  }
  return 0;
}

// Fixed scratch handles across all layers. The planner fences each write
// after outstanding reads as well as reads after a producer.
#define B(...) ((uint32_t[]){__VA_ARGS__})
#define EMIT(kernel, b, p, x, y)                                               \
  qd_emit(&g, kernel, b, sizeof(b) / 4, p, sizeof(p) / 4, x, y, 1, 256)
#define NORM(in, w, out, d, h, rot, bare)                                      \
  EMIT("gemma_norm", B(in, w, out), B(d, h, rot, bare, pos), h, m)

// From 16 rows, fuse the gate and up projections and GeGLU in one
// 32-channel tiled pass (src/staged.metal). Each projection accumulates its
// inputs in the same order as affine_staged_q* of the same library and rounds
// to BF16 before gemma_geglu_value, so the result matches the three-step path
// bit for bit. Verification of 16 or more rows takes it too, as
// gemma4_project() does. All layers or none: the unfused path writes the up
// buffer the fused one reads its row map from.
static int fused_geglu(const gemma *e, uint32_t m) {
  return m >= 16 && !(e->int8_prefill && e->i8_codes && m >= 64u);
}

static int gemma4_i8_fits(const gemma *e, qd_matrix w, uint32_t k, uint32_t n,
                          uint32_t m) {
  return e->int8_prefill && e->i8_codes &&
         (w.bits == 4u || w.bits == 8u) && w.group == 64u &&
         qd_int8_fits_g64(k, n, m);
}

static void gemma4_project_i8(qd_graph *g, const gemma *e, uint32_t *coded,
                              uint32_t x, qd_matrix w, uint32_t y, uint32_t k,
                              uint32_t n, uint32_t m) {
  if (gemma4_i8_fits(e, w, k, n, m)) {
    qd_op op = {0};
    if (*coded != x) {
      qd_int8_pack_g64(k, m, &op);
      qd_emit(g, op.kernel, B(x, e->i8_codes, e->i8_steps), op.count, op.params,
              3, op.groups[0], op.groups[1], op.groups[2], op.width);
      *coded = x;
    }
    qd_int8_affine_g64(k, n, m, w.bits, 0, &op);
    qd_emit(g, op.kernel,
            B(e->i8_codes, w.weight, w.scales, w.biases, y, e->i8_steps),
            op.count, op.params, 3, op.groups[0], op.groups[1], op.groups[2],
            op.width);
    return;
  }
  gemma4_project(g, x, w, y, k, n, m);
}

// Every ID is below the vocabulary size (run checks them).
static void stage_inputs(gemma *e, const uint32_t *ids, uint32_t pos,
                         uint32_t m, const qv_prompt *vision) {
  if (pos + m > e->written)
    e->written = pos + m;
  uint32_t *local = stage_data(e->ids), *ends = stage_data(e->ends);
  memcpy(local, ids, m * sizeof *ids);
  memset(ends, 0, 4 * m);
  // The fused GeGLU reads activation rows through a row map. Its steps
  // leave the up buffer unused, so it holds the identity map, padded rows
  // included (unfused steps overwrite it).
  uint32_t rows = (m + 15u) & ~15u;
  if (fused_geglu(e, m)) {
    uint32_t *map = stage_data(e->up);
    for (uint32_t r = 0; r < rows; r++)
      map[r] = r;
  }
  if (vision) {
    qv_overlay(vision, pos, m, local, stage_data(e->x), 1);
    // E2B and E4B see an image's rows in order, as they see text.
    for (uint32_t i = 0; !e->cfg.layer_inputs && i < vision->count; i++) {
      const qv_image *im = vision->images + i;
      if (im->start < pos || im->start >= pos + m ||
          ids[im->start - pos] == GEM_AUDIO)
        continue;
      uint32_t end = im->start + im->width * im->height;
      for (uint32_t j = im->start; j < end; j++)
        ends[j - pos] = end;
    }
  }
  if (e->cfg.layer_inputs) // after the overlay, which marks the rows of images
    gemma4_table_copy(&e->table, local, m,
                      (uint8_t *const[]){stage_data(e->in.table.weight),
                                         stage_data(e->in.table.scales),
                                         stage_data(e->in.table.biases)});
}

// A decode step: one row, or a row and its copied drafts.
static int build_decode(gemma *e, uint32_t pos, uint32_t m,
                        uint32_t *out_count) {
  const gemma4_step_buffers b = {.ids = e->ids,
                                 .x = e->x,
                                 .scaled = e->hidden,
                                 .squares = e->squares,
                                 .update = e->update,
                                 .update_squares = e->update_squares,
                                 .q = e->q,
                                 .k = e->k,
                                 .v = e->v,
                                 .query = e->qr,
                                 .parts = e->partial,
                                 .context = e->context,
                                 .act = e->gate,
                                 .logits = e->logits,
                                 .pairs = e->pairs,
                                 .token = e->token,
                                 .in = e->in,
                                 .moe = e->cfg.enable_moe ? &e->moe : NULL,
                                 .gpu_cores = e->gpu_cores};
  qd_graph g = {.ops = e->ops,
                .max = MAX_OPS,
                .error = e->error,
                .error_size = sizeof e->error};
  gemma4_step_build(&g, &e->cfg, &e->roles, &b, pos, m, m > 1);
  *out_count = g.count;
  return g.failed ? -1 : 0;
}

// The runs of keys that build_rows splits the attention of a one-row step into:
// 0 for the kernel without runs.
static uint32_t global_runs(const gemma *e, uint32_t pos) {
  uint32_t max_parts = gemma4_row_global_parts(e->gpu_cores);
  uint32_t runs = (pos + 63u) / 64u;
  return pos < 512u ? 0 : runs < max_parts ? runs : max_parts;
}
static uint32_t local_runs(const gemma *e, uint32_t pos) {
  uint32_t max_parts = gemma4_row_local_parts(e->gpu_cores);
  uint32_t seen = pos + 1u < e->cfg.window ? pos + 1u : e->cfg.window, runs = (seen + 63u) / 64u;
  return pos < 128u ? 0 : runs < max_parts ? runs : max_parts;
}

// How many of the rows from pos have the runs of the first one. Checked rows
// must, to have the bits of one-row steps. The kernels of gemma4_step.c see to it
// themselves.
static uint32_t even_rows(const gemma *e, uint32_t pos, uint32_t rows) {
  uint32_t n = 1;
  while (n < rows && (e->steps || (global_runs(e, pos + n) == global_runs(e, pos) &&
                                   local_runs(e, pos + n) == local_runs(e, pos))))
    ++n;
  return n;
}

// The rows of a prompt chunk, or of a decode step without kernels of its own.
static int build_rows(gemma *e, uint32_t pos, uint32_t m, uint32_t head,
                      const qv_prompt *vision, uint32_t *out_count) {
  const gemma4_config *c = &e->cfg;
  uint32_t H = c->hidden, V = c->vocab, L = c->layers, HEADS = c->heads,
           P = c->layer_inputs;
  int fuse = fused_geglu(e, m);
  uint32_t coded = 0;
  // With a draft model, checked rows get the runs of a row on its own.
  uint32_t sharing = e->drafter && head > 1u ? 1u : m;
  qd_graph g = {.ops = e->ops,
                .max = MAX_OPS,
                .error = e->error,
                .error_size = sizeof e->error};
  gemma4_embed(&g, e->ids, e->roles.table, e->x, H, m);
  EMIT("gemma_embed_scale", B(e->x, e->ids),
       B(m * H, H, qd_f32_bits(c->embed_scale)), up_div(m * H, 256u), 1);
  if (P) {
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->x, e->roles.input_proj, e->in.inputs, H,
                      L * P, m);
    gemma4_layer_inputs(&g, c, &e->roles, &e->in, e->gate, m);
  }
  uint32_t eps_bits = qd_f32_bits(c->rms_eps);
  NORM(e->x, e->roles.layers[0].input, e->hidden, H, 1, 0, 0);
  for (uint32_t i = 0; i < L; ++i) {
    gemma4_layer *l = e->roles.layers + i;
    int is_full = c->layer_is_full[i], values = gemma4_has_values(c, i);
    uint32_t d = is_full ? c->global_head_dim : c->head_dim;
    uint32_t heads = is_full ? c->global_kv_heads : c->kv_heads;
    uint32_t FF = gemma4_ff(c, i);
    uint32_t kv = d * heads;
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->hidden, l->q, e->q, H, HEADS * d, m);
    if (gemma4_owns_kv(c, i)) {
      gemma4_project_i8(&g, e, &coded, e->hidden, l->k, e->k, H, kv, m);
      if (values)
        gemma4_project_i8(&g, e, &coded, e->hidden, l->v, e->v, H, kv, m);
    }
    NORM(e->q, l->qn, e->qr, d, HEADS, 1, 0);
    if (gemma4_owns_kv(c, i)) {
      NORM(e->k, l->kn, e->kr, d, heads, 1, 0);
      // Without values of their own, full layers take the keys before their
      // normalization and RoPE.
      NORM(values ? e->v : e->k, l->kn, e->vr, d, heads, 0, 1);
      EMIT("gemma_append", B(e->kr, e->vr, l->kc, l->vc), B(kv, m, pos, l->slots),
           up_div(m * kv, 256u), 1);
    }
    if (is_full && m < 16 && pos >= 512) {
      // Group all query heads sharing each global KV head in one threadgroup
      // so each K/V row is read once per partition with vectorized loads.
      uint32_t parts = gemma4_row_global_parts(e->gpu_cores) / sharing;
      if (parts > (pos + 63u) / 64u)
        parts = (pos + 63u) / 64u;
      if (!parts)
        parts = 1u;
      uint32_t group = HEADS / heads;
      qd_emit(&g, "gemma_global_gqa_parts", B(e->qr, l->kc, l->vc, e->partial),
              4, B(pos, parts, HEADS, heads), 4, heads, parts, m, group * 32u);
      EMIT("gemma_global_merge", B(e->partial, e->context), B(parts, HEADS),
           HEADS, m);
    } else if (!is_full && !vision && m < 16 && pos >= 128) {
      uint32_t win = pos + 1u < c->window ? pos + 1u : c->window;
      uint32_t local_cap = gemma4_row_local_parts(e->gpu_cores);
      uint32_t parts = (local_cap * 2u) / sharing;
      if (parts > local_cap)
        parts = local_cap;
      if (parts > (win + 63u) / 64u)
        parts = (win + 63u) / 64u;
      if (!parts)
        parts = 1u;
      uint32_t group = HEADS / heads;
      qd_emit(&g, gemma4_local_kernel(c, "gemma_local_gqa_parts"), B(e->qr, l->kc, l->vc, e->partial),
              4, B(pos, parts, l->slots, HEADS, heads), 5, heads, parts, m,
              group * 32u);
      qd_emit(&g, "gemma_local_merge", B(e->partial, e->context), 2,
              B(parts, HEADS), 2, HEADS, m, 1, 128);
    } else if (m < 16) {
      EMIT(gemma4_local_kernel(c, "gemma_attention"), B(e->qr, l->kc, l->vc, e->context, e->ends),
           B(d, heads, pos, l->slots, HEADS), HEADS, m);
    } else {
      qd_emit(&g,
              is_full ? "gemma_global_prefill"
                       : gemma4_local_kernel(c, "gemma_local_prefill"),
              B(e->qr, l->kc, l->vc, e->context, e->ends), 5,
              B(pos, m, l->slots, HEADS, heads), 5, HEADS, (m + 15) / 16, 1,
              d / 4);
    }
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->context, l->o, e->update, HEADS * d, H, m);
    EMIT("gemma_post_norm_residual",
         B(e->update, l->post, l->scalar, l->pre_ff, e->x, e->hidden),
         B(H, eps_bits, 0u, 1u), 1, m);
    if (fuse) {
      gemma4_geglu(&g, e->hidden, l->gate, l->up, e->gate, e->up, H, FF, m);
    } else {
      coded = 0;
      gemma4_project_i8(&g, e, &coded, e->hidden, l->gate, e->gate, H, FF, m);
      gemma4_project_i8(&g, e, &coded, e->hidden, l->up, e->up, H, FF, m);
      EMIT("gemma_geglu", B(e->gate, e->up), B(m * FF), up_div(m * FF, 256u),
           1);
    }
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->gate, l->down, e->update, FF, H, m);
    if (c->enable_moe) {
      NORM(e->update, l->moe.post_ff1, e->hidden, H, 1, 0, 0);
      gemma4_moe_emit(&g, c, &l->moe, &e->moe, e->x, e->hidden, e->update, m,
                      pos);
    }
    uint32_t next_w = i + 1u < L ? e->roles.layers[i + 1u].input : e->roles.norm;
    uint32_t do_next = (i + 1u < L || head > 1u) ? 1u : 0u;
    if (!P) {
      EMIT("gemma_post_norm_residual",
           B(e->update, l->post_ff, l->scalar, next_w, e->x, e->hidden),
           B(H, eps_bits, 1u, do_next), 1, m);
      continue;
    }
    EMIT("gemma_post_norm_residual",
         B(e->update, l->post_ff, l->scalar, l->post_ff, e->x, e->hidden),
         B(H, eps_bits, 0u, 0u), 1, m);
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->x, l->input_gate, e->gate, H, P, m);
    gemma4_input_glu(&g, c, e->gate, e->in.inputs, i, m);
    coded = 0;
    gemma4_project_i8(&g, e, &coded, e->gate, l->input_proj, e->update, P, H, m);
    EMIT("gemma_post_norm_residual",
         B(e->update, l->post_input, l->scalar, next_w, e->x, e->hidden),
         B(H, eps_bits, 1u, do_next), 1, m);
  }
  if (head > 1) {
    gemma4_project(&g, e->hidden, e->roles.table, e->logits, H, V, m);
    EMIT("gemma_softcap", B(e->logits), B(m * V), up_div(m * V, 256u), 1);
    EMIT("gemma_pick", B(e->logits, e->token), B(V), m, 1);
  } else if (head) {
    qd_op_copy(&g, e->x, e->last, H, (m - 1) * H, 0);
    EMIT("gemma_norm", B(e->last, e->roles.norm, e->hidden),
         B(H, 1, 0, 0, pos), 1, 1);
    gemma4_project(&g, e->hidden, e->roles.table, e->logits, H, V, 1);
    EMIT("gemma_softcap", B(e->logits), B(V), up_div(V, 256u), 1);
    qd_op_argmax(&g, e->logits, 0, e->pairs, e->token, e->ids, V, 1, 258882,
                 258883);
  }
  if (g.failed)
    return -1;
  *out_count = g.count;
  return 0;
}

static int build_step(gemma *e, uint32_t pos, uint32_t m, uint32_t *count) {
  return e->steps ? build_decode(e, pos, m, count)
                  : build_rows(e, pos, m, m, NULL, count);
}

static int build_one(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  (void)ops; // always e->ops
  return build_step(engine, pos, 1u, count);
}

// decode: a decode step, which scores every row. Otherwise a prompt chunk,
// which scores its last row if head is set.
static int forward(gemma *e, const uint32_t *ids, uint32_t pos, uint32_t m,
                   int decode, uint32_t head, const qv_prompt *vision) {
  stage_inputs(e, ids, pos, m, vision);
  uint32_t count = 0;
  if (decode ? build_step(e, pos, m, &count)
             : build_rows(e, pos, m, head, vision, &count))
    return -1;
  return qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_s, e->error,
                            sizeof e->error);
}
#undef NORM
#undef EMIT
#undef B

// Only a committed prefix can be reused. A speculative write past a
// rejection still advances the oldest resident key in each sliding ring.
static uint32_t gemma_ring_slots(const gemma *e) {
  uint32_t ring_slots = e->cap;
  for (uint32_t i = 0; i < e->cfg.layers; i++)
    if (!e->cfg.layer_is_full[i] && e->roles.layers[i].slots < ring_slots)
      ring_slots = e->roles.layers[i].slots;
  return ring_slots;
}

static uint32_t prefix(gemma *e, const qd_engine_request *q,
                       qd_engine_result *r) {
  if (!q->reuse || q->vision) {
    if (e->park && e->valid) {
      double t0 = now();
      gemma4_park_save(e->park, &e->cfg, &e->roles, stage_data, e->history,
                       e->valid, e->written, e->saved_count, e->saved_token,
                       e->saved, 256u);
      r->park_s += now() - t0;
      r->parked = gemma4_park_count(e->park);
      r->parked_bytes = gemma4_park_bytes(e->park);
    }
    return 0;
  }
  uint32_t ring_slots = gemma_ring_slots(e);

  uint32_t live_shared = 0, live_n = 0;
  int live_exact = 0;
  if (e->valid) {
    while (live_shared < q->count && live_shared < e->valid &&
           e->history[live_shared] == q->ids[live_shared])
      ++live_shared;
    live_exact = live_shared == q->count && e->saved_count == q->count;
    uint32_t n = live_shared - (uint32_t)(live_shared == q->count && !live_exact);
    uint32_t earliest = n >= e->cfg.window ? n - e->cfg.window + 1u : 0u;
    if (n && earliest + ring_slots >= e->written)
      live_n = n;
  }
  r->shared = live_shared;

  if (e->park) {
    uint32_t park_idx = 0;
    int park_exact = 0;
    uint32_t park_n = gemma4_park_match(e->park, &e->cfg, q->ids, q->count,
                                        &park_idx, &park_exact);
    if ((park_exact && !live_exact && park_n >= live_n && park_n > 0) ||
        (park_n >= 64u && park_n > live_n + 16u)) {
      double t0 = now();
      uint32_t slide_start = 0;
      uint32_t restored = gemma4_park_swap(
          e->park, &e->cfg, &e->roles, stage_data, park_idx, e->history,
          e->valid, e->written, &e->saved_count, &e->saved_token, e->saved,
          256u, &slide_start);
      r->park_s += now() - t0;
      r->parked = gemma4_park_count(e->park);
      r->parked_bytes = gemma4_park_bytes(e->park);
      if (restored) {
        e->valid = restored;
        uint32_t floor_written = slide_start ? slide_start + ring_slots : restored;
        e->written = restored > floor_written ? restored : floor_written;
        r->shared = park_exact ? q->count : park_n;
        if (park_exact) {
          memcpy(stage_data(e->logits), e->saved, (size_t)e->cfg.vocab * 2u);
          *(uint32_t *)stage_data(e->token) = e->saved_token;
        }
        r->reuse_source = park_exact ? QD_REUSE_EXACT : QD_REUSE_PARKED;
        r->reused = park_n;
        return park_n;
      }
    }
    uint32_t anchor = e->saved_count ? e->saved_count : e->valid;
    if (!live_exact && e->valid >= 256u && anchor > live_n + 16u) {
      double t0 = now();
      gemma4_park_save(e->park, &e->cfg, &e->roles, stage_data, e->history,
                       e->valid, e->written, e->saved_count, e->saved_token,
                       e->saved, 256u);
      r->park_s += now() - t0;
    }
    r->parked = gemma4_park_count(e->park);
    r->parked_bytes = gemma4_park_bytes(e->park);
  }

  if (!live_n)
    return 0;
  if (live_exact) {
    memcpy(stage_data(e->logits), e->saved, (size_t)e->cfg.vocab * 2u);
    *(uint32_t *)stage_data(e->token) = e->saved_token;
  }
  r->reuse_source = live_exact ? QD_REUSE_EXACT : QD_REUSE_LIVE;
  r->reused = live_n;
  return live_n;
}

static gemma4_draft_runner draft_runner(gemma *e) {
  return (gemma4_draft_runner){.cache = &e->cache, .ops = e->ops, .max_ops = MAX_OPS,
                               .parts = e->partial, .gpu_seconds = &e->gpu_s,
                               .error = e->error, .error_size = sizeof e->error};
}

// Copy the continuation of the latest matching suffix in O(1) via qd_copier.
// The model scores the actual token and all proposals in one causal forward.
static uint32_t propose(gemma *e, uint32_t n, uint32_t *block, uint32_t room) {
  if (!e->gram || n <= e->gram || room < 2u)
    return 0;
  uint32_t max_room = room < e->work_rows ? room : e->work_rows;
  uint32_t drafts =
      qd_copy_propose(&e->copier, e->history, n, max_room, block + 1);
  // A copy that ends with the history is one period of text that repeats. Go
  // on with it: the decode kernels take as long for a shorter block.
  if (e->steps)
    for (uint32_t period = drafts;
         drafts && drafts < e->limit && drafts + 1u < max_room; ++drafts)
      block[drafts + 1u] = block[drafts + 1u - period];
  return drafts;
}

static int media_valid(const qd_engine_request *q, uint32_t hidden,
                       uint32_t chunk) {
  const qv_prompt *v = q->vision;
  if (!v)
    return 1;
  if (!v->count || v->count > QV_MEDIA || v->dim != hidden)
    return 0;
  uint32_t end = 0;
  for (uint32_t i = 0; i < v->count; i++) {
    const qv_image *im = v->images + i;
    if (!im->features || !im->height || !im->width || im->height > 750 ||
        im->width > 750 || im->start < end || im->start >= q->count)
      return 0;
    uint32_t count = im->height * im->width, id = q->ids[im->start];
    if (count > q->count - im->start || count > 750 ||
        (id != GEM_AUDIO && (count > chunk || count > 280 ||
                             (id != GEM_IMAGE && id != GEM_VIDEO))))
      return 0;
    end = im->start + count;
    for (uint32_t j = im->start; j < end; j++)
      if (q->ids[j] != id)
        return 0;
  }
  return 1;
}

static int pause_gemma_turn(gemma *e, const qd_engine_request *q,
                            uint32_t prompt_count, uint32_t gen_count,
                            uint32_t kv_valid, uint32_t max_tokens,
                            const uint32_t *stops, uint32_t stop_count,
                            int sample, const qd_engine_sampling *samp,
                            double first_id_s, double decode_gpu_s,
                            const qd_engine_result *r) {
  if (!q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  uint32_t slide_start =
      kv_valid >= e->cfg.window ? kv_valid - e->cfg.window : 0u;
  uint64_t dev_bytes =
      gemma4_park_turn_bytes(&e->cfg, kv_valid, slide_start);
  if (!qd_turn_fits(q->turn_max_bytes, prompt_count, gen_count, dev_bytes, 0))
    return 0;
  const qd_turn_source source = {
      .arch = QD_ARCH_GEMMA4, .capacity = e->cap, .pos = kv_valid,
      .prompt = e->history, .prompt_count = prompt_count,
      .generated = e->history + prompt_count, .gen_count = gen_count,
      .max_tokens = max_tokens, .stops = stops, .stop_count = stop_count,
      .sampling = sample ? samp : NULL, .sampler_rng = sample ? qs_rng(e->sampler) : 0,
      .reuse = (uint32_t)q->reuse, .mtp = r->mtp, .copy = r->copy,
      .first_id_s = first_id_s, .decode_gpu_s = decode_gpu_s,
  };
  qd_turn_state *ts = qd_turn_capture(&source, dev_bytes);
  if (!ts)
    return -1;
  if (dev_bytes)
    gemma4_park_turn_transfer(&e->cfg, &e->roles, stage_data, ts->device_state, kv_valid,
                              slide_start, 1);
  ts->extra_written = e->written;
  if (!slide_start)
    qd_turn_save_logits(ts, q->turn_max_bytes, e->saved_count, e->saved_token,
                        e->saved, e->cfg.vocab);
  e->valid = e->saved_count = 0;
  *q->turn_out = ts;
  return 1;
}

static int run(gemma *e, const qd_engine_request *q, uint32_t *out,
               qd_engine_result *r) {
  uint32_t V = e->cfg.vocab;
  memset(r, 0, sizeof *r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (e->failed)
    return fail(e, "reopen Gemma after a failed dispatch");
  const qd_turn_state *ts = q->resume_turn;
  uint32_t pos = 0, prompt_count = 0, max_tokens = 0, stop_count = 0;
  const uint32_t *stops = NULL;
  const qd_engine_sampling *samp = NULL;
  int sample = 0;
  double start = now(), first = 0, gpu = 0, gpu_base = 0;
  uint32_t block[QD_ENGINE_COPY_LIMIT + 1] = {0}, drafts = 0, i = 0, id = 0;
  int copied = 0;    // the drafts come from the text, not from the draft model
  uint32_t tap = 0; // has the last row of the last forward in row e->row, or 0
  e->copier.gram = e->gram;
  e->copier.limit = e->limit;
  e->copier.misses = e->copier.pause = 0;
  int overlap = !stage_profiling();
  if (e->drafter)
    gemma4_drafter_begin(e->drafter);
  qd_step_pipeline pipe = {0};
  if (ts) {
    if (qd_turn_state_validate(ts, QD_ARCH_GEMMA4, e->cap, V))
      return fail(e, "invalid Gemma turn state");
    uint32_t slide_start =
        ts->pos >= e->cfg.window ? ts->pos - e->cfg.window : 0u;
    uint64_t need_dev = gemma4_park_turn_bytes(&e->cfg, ts->pos, slide_start);
    if (ts->device_bytes != need_dev)
      return fail(e, "Gemma turn state size mismatch");
    sample = ts->has_sampling;
    samp = &ts->sampling;
    if (sample && qs_restore(&e->sampler, V, samp, ts->sampler_rng,
                             ts->ids, ts->prompt_count, ts->generated))
      return fail(e, "cannot restore Gemma sampler");
    r->bind_s = e->bind_s;
    r->prewarm_s = e->prewarm_s;
    r->chunk_seconds = e->times;
    r->scratch_bytes = e->scratch;
    r->first_id_s = ts->first_id_s;
    r->generated = ts->generated;
    memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
    memcpy(r->copy, ts->stats_copy, sizeof r->copy);
    e->failed = 1;
    e->valid = e->saved_count = 0;
    e->row = 0;
    // Ring rows below slide_start are not restored, so none may be reused.
    e->written = slide_start ? slide_start + gemma_ring_slots(e) : 0;
    if (ts->extra_written > e->written)
      e->written = ts->extra_written;
    gemma4_park_turn_transfer(&e->cfg, &e->roles, stage_data, ts->device_state,
                              ts->pos, slide_start, 0);
    if (q->reuse && ts->reuse && !slide_start)
      e->saved_count = qd_turn_restore_logits(ts, &e->saved_token, e->saved, V);
    prompt_count = ts->prompt_count;
    max_tokens = ts->max_tokens;
    stop_count = ts->stop_count;
    stops = ts->stops;
    memcpy(e->history, ts->ids,
           ((size_t)prompt_count + ts->generated) * sizeof(uint32_t));
    pos = ts->pos + 1u;
    i = ts->generated - 1u;
    id = ts->pending_id;
    first = start;
    gpu = e->gpu_s;
    gpu_base = ts->decode_gpu_s;
    goto next_block;
  }
  if (!q->ids || !qd_request_fits(e->cap, q->count, q->max_tokens) ||
      (q->split_count && !q->splits) || (q->stop_count && !q->stops))
    return fail(e, "invalid Gemma request or context exceeded");
  if (!media_valid(q, e->cfg.hidden, e->chunk))
    return fail(e, "invalid Gemma media layout");
  for (uint32_t k = 0; k < q->count; k++)
    if (q->ids[k] >= V)
      return fail(e, "Gemma ID outside vocabulary");
  sample = q->sampling && q->sampling->temperature > 0;
  samp = q->sampling;
  if (sample && qs_begin(&e->sampler, V, samp, q->ids, q->count))
    return fail(e, "invalid sampling options");
  prompt_count = q->count;
  max_tokens = q->max_tokens;
  stop_count = q->stop_count;
  stops = q->stops;
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->chunk_seconds = e->times;
  r->scratch_bytes = e->scratch;
  start = now();
  pos = prefix(e, q, r);
  uint32_t disk_mark = 0;
  int use_disk = 0;
  if (q->reuse && !q->vision && !pos && q->early_mark && !q->split_count &&
      gemma4_park_disk_enabled(e->park) && q->count > e->chunk) {
    uint32_t limit = q->count - 1u < 12288u ? q->count - 1u : 12288u;
    disk_mark = (limit / e->chunk) * e->chunk;
    use_disk = disk_mark > 0;
    if (use_disk) {
      double tp = now();
      uint32_t slide_start = 0;
      uint32_t got = gemma4_park_disk_resume(e->park, &e->cfg, &e->roles,
                                             stage_data, q->ids, disk_mark,
                                             e->chunk, &slide_start);
      if (got) {
        uint32_t ring_slots = gemma_ring_slots(e);
        uint32_t floor_written = slide_start ? slide_start + ring_slots : got;
        pos = got;
        e->written = got > floor_written ? got : floor_written;
        r->reused = got;
        if (got > r->shared)
          r->shared = got;
        r->reuse_source = QD_REUSE_PREFIX_DISK;
      }
      r->park_s += now() - tp;
    }
  }
  if (!pos)
    e->written = 0;
  e->failed = 1;
  e->valid = e->saved_count = 0;
  e->row = 0;
  memcpy(e->history, q->ids, q->count * 4);
  while (pos < q->count) {
    uint32_t end = pos + e->chunk;
    if (end > q->count)
      end = q->count;
    for (uint32_t k = 0; k < q->split_count; k++)
      if (q->splits[k] > pos && q->splits[k] < end)
        end = q->splits[k];
    // Keep an entire visual block together for local bidirectional attention.
    if (q->vision)
      for (uint32_t k = 0; k < q->vision->count; k++) {
        const qv_image *im = q->vision->images + k;
        uint32_t last = im->start + im->width * im->height;
        if (q->ids[im->start] != GEM_AUDIO && im->start < end && last > end)
          end = im->start == pos ? last : im->start;
      }
    double t = now();
    if (forward(e, q->ids + pos, pos, end - pos, 0, end == q->count,
                q->vision))
      return -1;
    tap = e->last;
    e->times[r->chunks++] = now() - t;
    pos = end;
    int cancelled = pos < q->count && q->prefill_progress &&
                    q->prefill_progress(q->context, pos, q->count);
    if (!cancelled && use_disk && pos == disk_mark) {
      double tp = now();
      gemma4_park_disk_save(e->park, &e->cfg, &e->roles, stage_data, q->ids,
                            pos, e->chunk);
      r->park_s += now() - tp;
    }
    if (cancelled) {
      e->failed = 0;
      return 0; // A cancelled request leaves no valid prefix or logits.
    }
  }
  if (q->reuse && !q->vision) {
    memcpy(e->saved, stage_data(e->logits), (size_t)V * 2u);
    e->saved_token = *(uint32_t *)stage_data(e->token);
    e->saved_count = q->count;
  }
  gpu = e->gpu_s;
  for (; i < max_tokens; i++) {
    id = ((uint32_t *)stage_data(e->token))[e->row];
    uint16_t *logits = (uint16_t *)stage_data(e->logits) + (size_t)e->row * V;
    if (sample || q->constraint)
      logits[258882] = logits[258883] = 0xff80;
    if (sample) {
      int64_t pick = qs_draw(e->sampler, logits, NULL);
      if (pick < 0) {
        qd_step_discard(&pipe);
        return fail(e, "no finite sampling candidates");
      }
      id = (uint32_t)pick;
    }
    id = qs_hold(q->constraint, id, logits, V, sample ? e->sampler : NULL);
    if (id >= V) {
      qd_step_discard(&pipe);
      return fail(e, "invalid Gemma prediction");
    }
    if (!i) {
      first = now();
      r->first_id_s = first - start;
    }
    if (out)
      out[i] = id;
    int stop = 0;
    for (uint32_t j = 0; j < stop_count; j++)
      if (id == stops[j])
        stop = 1;
    r->generated++;
    if (q->emit && q->emit(q->context, &id, 1))
      stop = 1;
    if (id >= V) {
      qd_step_discard(&pipe);
      return fail(e, "replacement ID outside vocabulary");
    }
    int accepted = e->row < drafts && id == block[e->row + 1];
    if (accepted) {
      r->mtp[1]++;
      r->copy[2] += (uint32_t)copied;
    }
    if (stop || i + 1 == max_tokens) {
      qd_step_discard(&pipe);
      break;
    }
    if (sample)
      qs_record(e->sampler, id);
    e->history[pos++] = id;
    if (accepted) {
      ++e->row;
      continue;
    }
    if (drafts && copied)
      qd_copy_observe(&e->copier, drafts, e->row);
    else if (drafts)
      gemma4_drafter_observe(e->drafter, drafts, e->row);
    if (!q->vision && q->preempt_check && q->turn_out &&
        q->preempt_check(q->context, i + 1)) {
      qd_step_discard(&pipe);
      int ps = pause_gemma_turn(e, q, prompt_count, i + 1, pos - 1u, max_tokens,
                                stops, stop_count, sample, samp, r->first_id_s,
                                gpu_base + (e->gpu_s - gpu), r);
      if (ps < 0)
        return -1;
      if (ps > 0) {
        r->decode_wall_s = now() - first;
        r->decode_gpu_s = gpu_base + (e->gpu_s - gpu);
        r->variants = qd_graph_cache_count(&e->cache);
        r->evictions = (uint32_t)e->cache.evictions;
        e->failed = 0;
        return 0;
      }
    }
  next_block:
    block[0] = id;
    drafts = propose(e, pos, block, max_tokens - i - 1);
    copied = drafts > 0;
    // The draft model writes only where the text has nothing to copy.
    if (e->drafter) {
      uint32_t left = max_tokens - i - 1u;
      uint32_t rows = left < e->verify + 1u ? left : e->verify + 1u;
      uint32_t room = even_rows(e, pos - 1u, rows ? rows : 1u) - 1u;
      if (drafts > room)
        drafts = room;
      uint32_t steps = copied || !tap ? 0 : gemma4_drafter_steps(e->drafter, room);
      copied = drafts > 0;
      if (steps) {
        // The next step's graph may be the one that a draft evicts or patches.
        qd_step_discard(&pipe);
        gemma4_draft_runner runner = draft_runner(e);
        int n = gemma4_drafter_propose(e->drafter, &runner, tap, e->row, pos - 1u, id, steps,
                                       block + 1);
        if (n < 0)
          return -1;
        drafts = (uint32_t)n;
      }
    }
    if (drafts) {
      r->copy[0] += (uint32_t)copied;
      r->copy[1] += copied ? drafts : 0;
      r->mtp[0] += drafts;
      r->mtp[3]++;
    }
    e->row = 0;
    ++r->mtp[2];
    if (!drafts && overlap) {
      stage_inputs(e, block, pos - 1u, 1u, NULL);
      if (qd_step_run(&e->cache, &pipe, pos - 1u, i + 2u < max_tokens, build_one, e, e->ops,
                      &e->gpu_s, e->error, sizeof e->error))
        return -1;
    } else {
      qd_step_discard(&pipe);
      if (forward(e, block, pos - 1, drafts + 1, 1, drafts + 1, NULL))
        return -1;
    }
    tap = e->x;
  }
  qd_step_discard(&pipe);
  if (q->reuse && !q->vision)
    e->valid = pos;
  r->decode_wall_s = now() - first;
  r->decode_gpu_s = gpu_base + (e->gpu_s - gpu);
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  e->failed = 0;
  return 0;
}

static int generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                    uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  qd_engine_request req = {.ids = ids, .count = count, .max_tokens = tokens};
  return run((gemma *)a, &req, out, r);
}

static int stream(qd_adapter *a, const qd_engine_request *q,
                  qd_engine_result *r) {
  return run((gemma *)a, q, NULL, r);
}

static void close_model(qd_adapter *a) {
  gemma *e = (gemma *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  gemma4_park_close(e->park);
  gemma4_drafter_close(e->drafter);
  gemma4_table_close(&e->table);
  qd_copy_free(&e->copier);
  free(e->times);
  free(e->history);
  free(e->saved);
  qd_weights_free(e->weights);
  qd_checkpoint_close(e->ck);
  if (e->opened)
    stage_close();
  qd_graph_cache_free(&e->cache);
  free(e);
}

static int bind_weights(gemma *e) {
  uint32_t n = qd_weights_count(e->weights);
  gemma4_tensor_ref *refs = malloc((size_t)(n ? n : 1u) * sizeof *refs);
  if (!refs)
    return fail(e, "out of memory");
  for (uint32_t i = 0; i < n; i++) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    refs[i] = (gemma4_tensor_ref){b->name, b->rows,   b->columns,   b->bytes,
                                  b->rank, b->handle, b->remainder, b->dtype};
  }
  int rc = gemma4_bind_refs(&e->cfg, refs, n, 1, &e->roles, e->error,
                            sizeof e->error);
  free(refs);
  return rc;
}

// Compile the kernels of every kind of step before the first request.
static int prewarm(gemma *e) {
  // The kernels change with the rows of a step and, up to 15 rows, with its
  // position.
  static const uint32_t rows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17};
  const uint32_t kinds = 2 * sizeof rows / sizeof *rows;
  const char *names[512]; // GGUF files mix many types
  uint32_t count = 0;
  // First width of each Q4 decode/verify kernel. The draft model comes last.
  static const uint32_t decode[] = {1, 2, 3, 5};
  uint32_t steps = kinds;
  while (e->steps && steps - kinds < sizeof decode / sizeof *decode &&
         decode[steps - kinds] <= e->verify + 1u)
    ++steps;
  for (uint32_t i = 0; i < steps + (e->drafter != NULL); i++) {
    uint32_t m = i < kinds ? rows[i / 2] : i < steps ? decode[i - kinds] : 2u, ops = 0;
    if (m > e->work_rows)
      continue;
    uint32_t head = m <= e->verify + 1u ? m : 1u;
    if (i == steps) {
      gemma4_draft_runner runner = draft_runner(e);
      int n = gemma4_drafter_ops(e->drafter, &runner, 2u);
      if (n < 0)
        return -1;
      ops = (uint32_t)n;
    } else if (i < kinds ? build_rows(e, i % 2 ? 512u : 0u, m, head, NULL, &ops)
                         : build_decode(e, 0, m, &ops)) {
      return -1;
    }
    for (uint32_t j = 0; j < ops; j++) {
      uint32_t k = 0;
      while (k < count && strcmp(names[k], e->ops[j].kernel))
        ++k;
      if (k == sizeof names / sizeof *names)
        return fail(e, "too many Gemma kernels");
      names[k] = e->ops[j].kernel;
      count += k == count;
    }
  }
  if (e->int8_prefill) {
    uint32_t ni = 0;
    const char *const *int8_k = qd_int8_kernels(&ni);
    if (stage_compile_pipelines(int8_k, ni))
      return fail(e, "cannot prewarm Gemma int8 pipelines");
  }
  if (stage_compile_pipelines(names, count) || stage_warm_residency() < 0)
    return fail(e, "cannot prewarm Gemma pipelines");
  return 0;
}

// QUENCH_GEMMA4_DECODE=rows keeps decode steps on the kernels of a short prompt
// chunk, the reference tests/qwen35_decode_accuracy.py measures the others
// against.
static int step_kernels(const gemma *e) {
  const char *route = getenv("QUENCH_GEMMA4_DECODE");
  return !(route && !strcmp(route, "rows")) &&
         gemma4_step_formats(&e->cfg, &e->roles);
}

#ifndef GEMMA4_DRAFT_BENCH
static int g4_costs_path(const gemma *e, const char *dir, const char *draft_dir, const char *lib,
                         int create, char *path, size_t size, char key[QD_COST_KEY]) {
  char cache_dir[1024], tiles[96];
  uint8_t ns[32];
  if (qd_tuning_cache_dir(cache_dir, sizeof cache_dir, create) || !lib || !draft_dir ||
      stage_live_tile_identity(lib, tiles, sizeof tiles) ||
      qp_model_namespace_hash("gemma4-draft", e->steps ? "step" : "row", 1, dir, draft_dir, lib,
                              e->verify + 1u, e->gpu_cores, ns))
    return -1;
  for (size_t i = 0; i < sizeof ns; ++i)
    snprintf(key + 2 * i, 3, "%02x", ns[i]);
  snprintf(key + 64, QD_COST_KEY - 64, "-%s", tiles);
  int n = snprintf(path, size, "%s/gemma4-draft-v1-%s-c%u.json", cache_dir, key, e->gpu_cores);
  return n > 0 && (size_t)n < size ? 0 : -1;
}

static int g4_read_cached_costs(const gemma *e, const char *dir, const char *draft_dir,
                                const char *lib, gemma4_draft_costs *out) {
  char path[1536], data[2048], key[QD_COST_KEY];
  if (g4_costs_path(e, dir, draft_dir, lib, 0, path, sizeof path, key))
    return 0;
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0)
    return 0;
  struct stat st;
  int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
           st.st_size < (off_t)sizeof data && read(fd, data, sizeof data) == st.st_size;
  close(fd);
  if (!ok)
    return 0;
  json_t *root = json_loadb(data, (size_t)st.st_size, JSON_REJECT_DUPLICATES, NULL);
  const char *id = NULL;
  json_int_t ver = 0;
  double dv = 0, rv = 0, fv = 0;
  ok = root && !json_unpack(root, "{s:I,s:s,s:F,s:F,s:F,!}", "version", &ver, "key", &id, "draft",
                            &dv, "row", &rv, "fixed", &fv) &&
       ver == 1 && id && !strcmp(id, key) && isfinite(dv) && dv > 0.0 && dv < 10.0 &&
       isfinite(rv) && rv > 0.0 && rv < 10.0 && isfinite(fv) && fv >= 0.0 && fv < 10.0;
  json_decref(root);
  if (ok)
    *out = (gemma4_draft_costs){(float)dv, (float)rv, (float)fv};
  return ok;
}

static void g4_save_cached_costs(const gemma *e, const char *dir, const char *draft_dir,
                                 const char *lib, gemma4_draft_costs c) {
  char path[1536], tmp[2048], key[QD_COST_KEY];
  if (g4_costs_path(e, dir, draft_dir, lib, 1, path, sizeof path, key))
    return;
  int n = snprintf(tmp, sizeof tmp, "%s.XXXXXX", path);
  if (n <= 0 || (size_t)n >= sizeof tmp)
    return;
  json_t *record = json_pack("{s:i,s:s,s:f,s:f,s:f}", "version", 1, "key", key, "draft",
                             (double)c.draft, "row", (double)c.row, "fixed", (double)c.fixed);
  if (!record)
    return;
  int fd = mkstemp(tmp);
  int ok = fd >= 0 && !json_dumpfd(record, fd, JSON_COMPACT) && !fsync(fd);
  json_decref(record);
  if (fd < 0)
    return;
  if (close(fd) || !ok || rename(tmp, path))
    unlink(tmp);
}

static int g4_calibrate_draft_costs(gemma *e, const char *dir, const char *draft_dir,
                                    const char *lib, uint32_t draft_steps) {
  if (!e->drafter || !draft_steps || e->cap < 16u)
    return 0;
  gemma4_draft_costs cached;
  if (g4_read_cached_costs(e, dir, draft_dir, lib, &cached)) {
    gemma4_drafter_set_costs(e->drafter, cached);
    return 0;
  }
  uint32_t ids[GEMMA4_STEP_ROWS];
  for (uint32_t i = 0; i < GEMMA4_STEP_ROWS; ++i)
    ids[i] = i < e->cfg.vocab ? i : 0u;
  if (forward(e, ids, 0, 1, 1, 1, NULL))
    return -1;
  gemma4_draft_runner run = {.cache = &e->cache, .ops = e->ops, .max_ops = MAX_OPS,
                             .parts = e->partial, .gpu_seconds = &e->gpu_s,
                             .error = e->error, .error_size = sizeof e->error};
  uint32_t k = draft_steps < 4u ? draft_steps : 4u;
  uint32_t wide = draft_steps + 1u < 5u ? draft_steps + 1u : 5u;
  double t_plain = INFINITY, t_draft = INFINITY, t_v2 = INFINITY, t_vw = INFINITY;
  for (int r = -1; r < 3; ++r) {
    double t = now();
    if (forward(e, ids, 1, 1, 1, 1, NULL))
      return -1;
    if (r >= 0)
      t_plain = fmin(t_plain, now() - t);
  }
  for (int r = -1; r < 3; ++r) {
    double t = now();
    if (gemma4_drafter_time(e->drafter, &run, e->x, 0, 1, ids[0], k))
      return -1;
    if (r >= 0)
      t_draft = fmin(t_draft, now() - t);
  }
  for (int r = -1; r < 3; ++r) {
    double t = now();
    if (forward(e, ids, 1, 2, 1, 2, NULL))
      return -1;
    if (r >= 0)
      t_v2 = fmin(t_v2, now() - t);
  }
  if (wide >= 3u) {
    for (int r = -1; r < 3; ++r) {
      double t = now();
      if (forward(e, ids, 1, wide, 1, wide, NULL))
        return -1;
      if (r >= 0)
        t_vw = fmin(t_vw, now() - t);
    }
  }
  e->valid = e->written = e->saved_count = 0;
  e->gpu_s = 0.0;
  gemma4_drafter_begin(e->drafter);
  if (t_plain > 0.0 && isfinite(t_plain) && isfinite(t_draft) && isfinite(t_v2)) {
    double dr = (t_draft / (double)k) / t_plain;
    double rw = wide >= 3u && isfinite(t_vw)
                    ? fmax(0.005, (t_vw - t_v2) / ((double)(wide - 2u) * t_plain))
                    : fmax(0.005, (t_v2 - t_plain) / t_plain);
    double fx = fmax(0.0, t_v2 / t_plain - 1.0 - rw);
    if (dr > 0.0 && dr < 10.0 && rw > 0.0 && rw < 10.0 && fx < 10.0) {
      gemma4_draft_costs c = {(float)dr, (float)rw, (float)fx};
      gemma4_drafter_set_costs(e->drafter, c);
      if (stage_thermal() < 2)
        g4_save_cached_costs(e, dir, draft_dir, lib, c);
    }
  }
  return 0;
}
#endif

static qd_adapter *open_model(const char *dir, const char *lib,
                              const qd_engine_options *o, char *error,
                              size_t size) {
  gemma *e = calloc(1, sizeof *e);
  if (!e) {
    if (size)
      snprintf(error, size, "out of memory");
    return NULL;
  }
  qd_hardware hw = {0};
  int probed = !qd_hardware_probe(&hw);
  (void)probed;
  e->gpu_cores = hw.gpu_cores;
  e->cap = o->capacity ? o->capacity : 65536;
  e->chunk = o->chunk ? o->chunk : 512;
  if (e->cap > QD_ENGINE_MAX_CAPACITY || e->chunk > QD_MAX_CHUNK || o->depth ||
      (!o->dflash_dir && !!o->batch_verify != !!o->copy_gram) || o->copy_gram > 64 ||
      o->copy_limit > QD_ENGINE_COPY_LIMIT ||
      (!o->copy_gram && o->copy_limit) || o->vocab_limit ||
      (o->dflash_dir && (o->dflash_max_rows == 1u || o->dflash_max_rows > GEMMA4_STEP_ROWS)) ||
      o->kv_cache_q4 || o->masked_attention || o->reserve_last ||
      o->no_dspark) {
    fail(e, "Gemma 4 requires plain, copy or draft model decoding, BF16 KV and a supported "
            "capacity and chunk");
    goto bad;
  }
  if (e->chunk > e->cap)
    e->chunk = e->cap;
  if (qd_graph_cache_init(&e->cache, o->variant_limit ? o->variant_limit : GEMMA_VARIANTS)) {
    fail(e, "out of memory");
    goto bad;
  }
  e->gram = o->copy_gram;
  e->limit =
      e->gram ? (o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT) : 0;
  uint32_t draft_steps =
      !o->dflash_dir ? 0 : (o->dflash_max_rows ? o->dflash_max_rows : GEMMA4_STEP_ROWS) - 1u;
  e->verify = e->limit > draft_steps ? e->limit : draft_steps;
  e->work_rows = qd_work_rows(e->chunk, e->verify + 1u, e->cap);
  uint32_t key_rows = qd_prefix_rows_key(e->chunk, e->work_rows);
  int disk = o->prefix_dir && *o->prefix_dir;
  if (disk != !!o->prefix_bytes ||
      (disk && (!o->park_count || !o->park_bytes))) {
    fail(e, "Gemma 4 disk prefix reuse requires a directory, a disk budget and host parking");
    goto bad;
  }
  qd_hardware hw = {0};
  qd_hardware_probe(&hw);
  e->int8_prefill = qd_int8_prefill((qd_prefill)o->prefill, &hw, NULL, 0);
  uint8_t disk_key[32] = {0};
  if (disk &&
      gemma4_park_disk_key_mode(dir, lib, e->int8_prefill, e->cap, key_rows,
                                disk_key)) {
    fail(e, "cannot identify files for Gemma 4 disk prefix reuse");
    goto bad;
  }
  if (gemma4_parse_config(dir, &e->cfg, e->error, sizeof e->error))
    goto bad;
  if (e->cap > e->cfg.max_position) {
    snprintf(e->error, sizeof e->error, "capacity %u exceeds the model's %u positions", e->cap,
             e->cfg.max_position);
    goto bad;
  }
  e->ck = qd_checkpoint_open(dir, e->error, sizeof e->error);
  if (!e->ck || gemma4_table_format(&e->cfg, e->ck, e->error, sizeof e->error) ||
      gemma4_validate_checkpoint(&e->cfg, e->ck, e->error, sizeof e->error))
    goto bad;
  if (gemma4_ops_register() || gemma4_step_register() || qd_int8_register() ||
      qd_register_signatures(signatures,
                             sizeof signatures / sizeof *signatures) ||
      (e->cfg.enable_moe && gemma4_moe_register())) {
    fail(e, "cannot initialize Gemma Metal kernels");
    goto bad;
  }
  if (stage_open(lib)) {
    fail(e, "%s", stage_open_error());
    goto bad;
  }
  e->opened = 1;
  double t = now();
  e->weights = qd_weights_bind_selected(e->ck, QD_BACKBONE, gemma4_loads,
                                        e->error, sizeof e->error);
  if (!e->weights || bind_weights(e))
    goto bad;
  e->steps = step_kernels(e);
  if (o->dflash_dir && !gemma4_step_shapes(&e->cfg)) {
    fail(e, "this Gemma 4 model's sizes have no kernels for checking drafts");
    goto bad;
  }
  if ((o->dflash_dir &&
       !(e->drafter = gemma4_drafter_open(o->dflash_dir, &e->cfg, &e->roles, draft_steps, e->steps,
                                          e->error, sizeof e->error))) ||
      (e->cfg.layer_inputs &&
       gemma4_table_open(&e->table, &e->cfg, e->ck, e->error, sizeof e->error)) ||
      state(e, o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT))
    goto bad;
  if (e->drafter)
    gemma4_drafter_set_gpu_cores(e->drafter, e->gpu_cores);
  if (o->park_count && o->park_bytes)
    e->park = gemma4_park_open(o->park_count, o->park_bytes);
  if (disk) {
    uint8_t check[32];
    if (!e->park ||
        gemma4_park_disk_key_mode(dir, lib, e->int8_prefill, e->cap, key_rows,
                                  check) ||
        memcmp(check, disk_key, sizeof check)) {
      fail(e, "cannot establish a stable Gemma 4 prefix cache");
      goto bad;
    }
    if (gemma4_park_disk_open(e->park, o->prefix_dir, o->prefix_bytes, disk_key,
                              e->error, sizeof e->error))
      goto bad;
  }
  e->bind_s = now() - t;
  if (o->prewarm) {
    t = now();
    if (prewarm(e))
      goto bad;
    e->prewarm_s = now() - t;
  }
#ifndef GEMMA4_DRAFT_BENCH
  if (e->drafter && (stage_routes() || (probed && !qd_hardware_is_reference_m5_max(&hw))) &&
      g4_calibrate_draft_costs(e, dir, o->dflash_dir, lib, draft_steps))
    goto bad;
#endif
  return (qd_adapter *)e;
bad:
  if (size)
    snprintf(error, size, "%s", e->error[0] ? e->error : "Gemma load failed");
  close_model((qd_adapter *)e);
  return NULL;
}

static double warm(qd_adapter *a) { return a ? stage_warm_residency() : -1; }
static uint32_t capacity(const qd_adapter *a) {
  return ((const gemma *)a)->cap;
}
static const char *message(const qd_adapter *a) {
  return ((const gemma *)a)->error;
}
static const uint16_t *logits(const qd_adapter *a, uint32_t *count) {
  const gemma *e = (const gemma *)a;
  *count = e->cfg.vocab;
  return (const uint16_t *)stage_data(e->logits) + (size_t)e->row * e->cfg.vocab;
}
static const char *draft_mode(const qd_adapter *a) {
  const gemma *e = (const gemma *)a;
  return e->drafter ? "mtp" : e->gram ? "copy" : "none";
}
static const char *prefill_mode(const qd_adapter *a) {
  return ((const gemma *)a)->int8_prefill ? "int8" : "bf16";
}

static uint32_t shed_parked(qd_adapter *a, int level, uint64_t *freed) {
  return gemma4_park_shed(((gemma *)a)->park, level, freed);
}

const qd_adapter_ops qd_gemma4_adapter_ops = {
    .draft_mode = draft_mode,
    .prefill = prefill_mode,
    .arch = QD_ARCH_GEMMA4,
    .name = "gemma4",
    .open = open_model,
    .close = close_model,
    .generate = generate,
    .stream = stream,
    .capacity = capacity,
    .warm = warm,
    .error = message,
    .logits = logits,
    .shed_parked = shed_parked};
