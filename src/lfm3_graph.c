// LFM3 forward graph builder. See lfm3_graph.h.
#include "lfm3_draft.h"
#include "muse_glimmer_graph.h"

#include <stdio.h>
#include <string.h>

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  q35_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
           sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"lfm3_conv", 4, BIT(3), 0},
    {"lfm3_conv_keep", 2, BIT(1), 0},
    {"lfm3_residual_norm", 5, BIT(0) | BIT(4), 0},
};

// The LFM3 kernels, and the 128-wide ring attention it shares with Glimmer.
static const char *const k_kernels[] = {
    "lfm3_conv",            "lfm3_conv_keep",       "mg15_norm_rope",
    "mg15_kv_append",       "mg15_local_gqa_parts", "mg15_local_gqa_quad",
    "mg15_global_gqa_parts", "mg15_global_gqa_pair", "mg15_global_gqa_quad",
    "mg15_attn_merge",      "mg15_prefill_local",   "mg15_prefill_global",
    "vocab_argmax_rows_p1", "vocab_argmax_rows_p2", "lfm3_residual_norm",
};

int lfm3_ops_register(void) {
  return q35_ops_register() || mg15_ops_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

const char *const *lfm3_ops_kernels(uint32_t *count) {
  *count = sizeof k_kernels / sizeof *k_kernels;
  return k_kernels;
}

// The fewest rows a matrix-unit tile is faster for than the row kernels.
enum { LFM3_TILE_ROWS = 9 };

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t lfm3_sliding_slots(const lfm3_config *c, uint32_t capacity, uint32_t chunk) {
  uint64_t slots = ((uint64_t)c->window + chunk + 63u) / 64u * 64u;
  return slots < capacity ? (uint32_t)slots : capacity;
}

void lfm3_state_bytes(const lfm3_config *c, uint32_t layer, uint32_t capacity, uint32_t chunk,
                      uint64_t *a, uint64_t *b) {
  if (c->kind[layer] == LFM3_CONV) {
    *a = (uint64_t)LFM3_CONV_SLOTS * c->hidden * 2u;
    *b = 0;
    return;
  }
  uint32_t slots =
      c->kind[layer] == LFM3_SLIDING ? lfm3_sliding_slots(c, capacity, chunk) : capacity;
  *a = *b = (uint64_t)slots * lfm3_kv_dim(c) * 2u;
}

static uint32_t take(lfm3_graph *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

static void project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t M) {
  if (M >= LFM3_TILE_ROWS && !q35_matrix_tile(g, x, w, y, K, N, M, N, 0))
    return;
  // The narrow BF16 kernel is slower than eight rows of the wide one from five.
  if (!w.bits && M >= 5u && M <= 16u && !q35_matrix_rows(g, x, w, y, K, N, M, 0, N, 0))
    return;
  if (!w.bits && M > 16u && N % 64u == 0)
    EMIT(g, "dflash_bf16_linear_large", B(x, w.weight, y), B(K, N, M), N / 64u, up(M, 64u), 1,
         128);
  else
    q35_matrix_project(g, x, w, y, K, N, M, 0, N, 0);
}

static void norm(q35_graph *g, uint32_t x, uint32_t w, uint32_t y, uint32_t H, float eps,
                 uint32_t rows) {
  q35_op_rmsnorm(g, x, w, y, H, eps, 0, rows, 1, H, 0, H, 0);
}

// x += norm(update, post); n = norm(x, next).
static void residual(q35_graph *g, uint32_t x, uint32_t update, uint32_t post, uint32_t next,
                     uint32_t n, uint32_t H, float eps, uint32_t rows) {
  EMIT(g, "lfm3_residual_norm", B(x, update, post, next, n), B(H, q35_f32_bits(eps)), 1, rows, 1,
       256);
}

// Per-head norm and rotary embedding of q or k. Both attention kinds step
// their frequencies over the whole head; a full layer rotates only a prefix.
static void head_norm(q35_graph *g, const lfm3_config *c, int sliding, uint32_t x, uint32_t w,
                      uint32_t y, uint32_t heads, uint32_t pos, uint32_t rows) {
  uint32_t D = c->head_dim, rot = sliding ? c->sliding_rot : c->full_rot;
  float theta = sliding ? c->sliding_theta : c->full_theta;
  uint32_t flags = rot == D ? MG15_NORM_ROPE : 0u;
  EMIT(g, "mg15_norm_rope", B(x, w, y),
       B(D, heads, q35_f32_bits(c->eps), flags, 0, q35_f32_bits(theta), pos), heads, rows, 1, 128);
  if (!flags)
    q35_op_rope_prefix(g, y, heads, D, heads * D, rot, D, pos, theta, rows);
}

// Threadgroups that split one row's keys, a power of two: every other count
// would need its own saved graphs, for each verify width, every 64 positions.
static uint32_t split_keys(const lfm3_config *c, uint32_t span, uint32_t rows, int sliding) {
  uint32_t parts = mg15_decode_parts(span, rows, sliding, c->window), n = 1;
  while (n < parts)
    n *= 2u;
  return n;
}

static void attention(lfm3_graph *f, q35_graph *g, const lfm3_state *s, int sliding, uint32_t q,
                      uint32_t out, uint32_t partial, uint32_t pos, uint32_t rows, int verify) {
  const lfm3_config *c = &f->c;
  uint32_t heads = c->heads, kv = c->kv_heads, group = heads / kv;
  if (rows >= 16u) {
    uint32_t pack = sliding ? 2u : 4u;
    if (group % pack)
      pack = 1u;
    EMIT(g, sliding ? "mg15_prefill_local" : "mg15_prefill_global", B(q, s->a, s->b, out),
         B(pos, rows, s->slots, heads, kv, c->window), heads / pack, up(rows, 16u), 1, pack * 32u);
    return;
  }
  // A verify row is split as a single-row step would split it.
  uint32_t parts = split_keys(c, pos + rows, verify ? 1u : rows, sliding);
  uint32_t pack = rows >= 5u && group % 4u == 0 ? 4u : !sliding && group % 2u == 0 ? 2u : 1u;
  uint32_t simds = group / pack % 2u ? 1u : 2u;
  uint32_t gx = heads / (pack * simds), width = simds * 32u;
  if (sliding)
    EMIT(g, pack == 4u ? "mg15_local_gqa_quad" : "mg15_local_gqa_parts",
         B(q, s->a, s->b, partial), B(pos, parts, s->slots, heads, kv, c->window), gx, parts, rows,
         width);
  else
    EMIT(g,
         pack == 4u   ? "mg15_global_gqa_quad"
         : pack == 2u ? "mg15_global_gqa_pair"
                      : "mg15_global_gqa_parts",
         B(q, s->a, s->b, partial), B(pos, parts, heads, kv), gx, parts, rows, width);
  EMIT(g, "mg15_attn_merge", B(partial, out), B(parts, heads), heads, rows, 1, c->head_dim);
}

int lfm3_graph_build(lfm3_graph *f, uint32_t start, uint32_t rows, int logits, qd_op *ops,
                     uint32_t max_ops, uint32_t *count) {
  const lfm3_config *c = &f->c;
  int verify = logits == LFM3_VERIFY;
  *count = 0;
  f->error[0] = 0;
  if (!rows || start > f->capacity || rows > f->capacity - start ||
      (verify && rows > LFM3_VERIFY_ROWS)) {
    snprintf(f->error, sizeof f->error, "cannot run %u LFM3 rows at position %u of %u", rows, start,
             f->capacity);
    return -1;
  }
  q35_graph g = {.ops = ops, .max = max_ops, .error = f->error, .error_size = sizeof f->error};
  uint32_t H = c->hidden, F = c->inter, V = c->vocab, D = c->head_dim;
  uint32_t Q = lfm3_q_dim(c), KV = lfm3_kv_dim(c);
  uint64_t m = rows;
  qd_scratch_reset(&f->scratch);
  uint32_t x = take(f, m * H * 2u), n = take(f, m * H * 2u), r = take(f, m * H * 2u);
  uint32_t wide = take(f, m * 3u * H * 2u), mixed = take(f, m * H * 2u);
  uint32_t q = take(f, m * Q * 2u), qr = take(f, m * Q * 2u), ctx = take(f, m * Q * 2u);
  uint32_t k = take(f, m * KV * 2u), kr = take(f, m * KV * 2u), v = take(f, m * KV * 2u);
  uint32_t hg = take(f, m * c->heads * 2u);
  // Layers whose gate and up projection cannot share a tile need both.
  uint32_t ff = take(f, m * F * 2u), fu = take(f, m * F * 2u), partial = 0;
  if (rows < 16u) {
    uint32_t split = verify ? 1u : rows;
    uint32_t parts = split_keys(c, start + rows, split, 0);
    uint32_t local = split_keys(c, start + rows, split, 1);
    partial = take(f, m * c->heads * (parts > local ? parts : local) * (D + 2u) * 4u);
  }
  uint32_t taps = f->draft ? take(f, m * LFM3_DRAFT_TAPS * H * 2u) : 0, tapped = 0;
  if (f->error[0] || (f->vision && f->overlay(f, x, start, rows)))
    return -1;
  q35_matrix_embed(&g, f->io_ids, f->embed, x, H, rows);
  norm(&g, x, f->layer[0].op_norm, n, H, c->eps, rows);
  for (uint32_t i = 0; i < c->layers && !g.failed; ++i) {
    const lfm3_layer *l = &f->layer[i];
    const lfm3_state *s = &f->state[i];
    // Without logits nothing reads the last layer's output, only its state.
    int state_only = !logits && i + 1u == c->layers;
    if (c->kind[i] == LFM3_CONV) {
      project(&g, n, l->in, wide, H, 3u * H, rows);
      if (!state_only)
        EMIT(&g, "lfm3_conv", B(wide, s->a, l->conv, mixed),
             B(H, start, LFM3_CONV_SLOTS, c->conv_kernel), up(H, 256u), rows, 1, 256);
      uint32_t kept = rows < LFM3_CONV_SLOTS ? rows : LFM3_CONV_SLOTS;
      EMIT(&g, "lfm3_conv_keep", B(wide, s->a), B(H, start, LFM3_CONV_SLOTS, rows - kept),
           up(H, 256u), kept, 1, 256);
      if (!state_only)
        project(&g, mixed, l->out, r, H, H, rows);
    } else {
      int sliding = c->kind[i] == LFM3_SLIDING;
      project(&g, n, l->k, k, H, KV, rows);
      project(&g, n, l->v, v, H, KV, rows);
      if (!state_only) {
        project(&g, n, l->q, q, H, Q, rows);
        project(&g, n, l->head_gate, hg, H, c->heads, rows);
        head_norm(&g, c, sliding, q, l->q_norm, qr, c->heads, start, rows);
      }
      head_norm(&g, c, sliding, k, l->k_norm, kr, c->kv_heads, start, rows);
      EMIT(&g, "mg15_kv_append", B(kr, v, s->a, s->b), B(KV, rows, start, s->slots),
           up(rows * KV, 256u), 1, 1, 256);
      if (!state_only) {
        attention(f, &g, s, sliding, qr, ctx, partial, start, rows, verify);
        q35_op_head_gate(&g, ctx, hg, qr, c->heads, D, rows);
        project(&g, qr, l->o, r, Q, H, rows);
      }
    }
    if (state_only)
      break;
    residual(&g, x, r, l->post_op_norm, l->ffn_norm, n, H, c->eps, rows);
    if (rows < LFM3_TILE_ROWS || q35_glu_tile(&g, n, l->gate, l->up, ff, H, F, rows)) {
      project(&g, n, l->gate, ff, H, F, rows);
      project(&g, n, l->up, fu, H, F, rows);
      q35_op_swiglu(&g, ff, fu, ff, rows * F);
    }
    project(&g, ff, l->down, r, F, H, rows);
    residual(&g, x, r, l->post_ffn_norm, i + 1u < c->layers ? f->layer[i + 1u].op_norm : f->norm, n,
             H, c->eps, rows);
    if (taps && tapped < LFM3_DRAFT_TAPS && f->draft->tap[tapped] == i)
      EMIT(&g, "mg15_draft_tap", B(x, taps), B(H, LFM3_DRAFT_TAPS, tapped++), up(H, 256u), rows, 1,
           256);
  }
  if (taps)
    lfm3_draft_append(f, &g, taps, start, rows);
  if (verify) {
    q35_matrix_project(&g, n, f->embed, f->logits, H, V, rows, 0, V, 0);
    EMIT(&g, "vocab_argmax_rows_p1", B(f->logits, f->row_vals, f->row_ids), B(V, 64), 64, rows, 1,
         256);
    EMIT(&g, "vocab_argmax_rows_p2", B(f->row_vals, f->row_ids, f->row_tokens), B(64), 1, rows, 1,
         64);
  } else if (logits) {
    uint32_t last = n;
    if (rows > 1u)
      q35_op_copy(&g, n, last = mixed, H, (rows - 1u) * H, 0);
    q35_matrix_project(&g, last, f->embed, f->logits, H, V, 1, 0, V, 0);
    q35_op_argmax(&g, f->logits, 0, f->pairs, f->token, f->dummy, V, 0, 0, 0);
  }
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      snprintf(f->error, sizeof f->error, "cannot build the LFM3 graph");
    return -1;
  }
  *count = g.count;
  return 0;
}

int lfm3_graph_prime(lfm3_graph *f, uint32_t chunk, uint32_t verify_rows, qd_op *ops,
                     uint32_t max_ops) {
  const qv_prompt *vision = f->vision;
  f->vision = NULL;
  uint32_t rows = chunk < f->capacity ? chunk : f->capacity, count;
  int st = lfm3_graph_build(f, 0, rows, 1, ops, max_ops, &count);
  // Short batches also hold attention partials, which grow with the context.
  for (uint32_t m = rows < 15u ? rows : 15u; m && !st; --m)
    st = lfm3_graph_build(f, f->capacity - m, m, 1, ops, max_ops, &count);
  if (verify_rows > f->capacity)
    verify_rows = f->capacity;
  for (uint32_t m = verify_rows; m && !st; --m)
    st = lfm3_graph_build(f, f->capacity - m, m, LFM3_VERIFY, ops, max_ops, &count);
  if (f->draft && !st)
    st = lfm3_draft_graph(f, f->capacity - 1u, LFM3_DRAFT_SLOTS, ops, max_ops, &count);
  f->vision = vision;
  return st;
}
