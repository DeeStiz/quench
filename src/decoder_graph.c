// Forward graph of the shared decoder. See decoder_graph.h.
#include "decoder_graph.h"
#include "exl3.h"
#include "int8_prefill.h"
#include "muse_glimmer_graph.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"decoder_biased_heads", 10, BIT(7) | BIT(8) | BIT(9), 0},
    {"decoder_kv_heads", 6, BIT(4) | BIT(5), 0},
    {"decoder_lastkv", 8, BIT(6) | BIT(7), 0},
    {"decoder_heads", 4, BIT(3), 0},
    {"decoder_residual_norm", 4, BIT(0) | BIT(3), 0},
    {"decoder_spans_64", 4, BIT(3), 0},
    {"decoder_spans_64_quad", 4, BIT(3), 0},
    {"decoder_spans_64_sinks", 5, BIT(4), 0},
    {"decoder_merge_64", 2, BIT(1), 0},
    {"decoder_prefill_64", 4, BIT(3), 0},
    {"decoder_prefill_64_sinks", 5, BIT(4), 0},
    {"kv_append_q8_d128", 4, BIT(2) | BIT(3), 0},
    {"kv_append_k8v4_d128", 4, BIT(2) | BIT(3), 0},
    {"kv_flash_prefill_d128_q8", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_k8v4", 8, BIT(7), 0},
    {"kv_decode_stream_d128_q8", 4, BIT(3), 0},
    {"kv_decode_stream_d128_k8v4", 4, BIT(3), 0},
    {"kv_decode_reduce_d128", 3, BIT(2), 0},
};

// Its own kernels, with the attention for 64-wide heads, and the attention for
// 128-wide ones that it shares with Glimmer and LFM3.
static const char *const k_kernels[] = {
    "decoder_kv_heads",     "decoder_heads",        "decoder_residual_norm", "mg15_kv_append",
    "mg15_global_gqa_parts", "mg15_global_gqa_pair",  "mg15_global_gqa_quad",
    "mg15_attn_merge",      "mg15_prefill_global",   "vocab_argmax_rows_p1",
    "vocab_argmax_rows_p2", "affine_embed",          "decoder_spans_64",
    "decoder_spans_64_quad", "decoder_merge_64",     "decoder_prefill_64",
    "kv_append_q8_d128",    "kv_append_k8v4_d128",   "kv_flash_prefill_d128_q8",
    "kv_flash_prefill_d128_k8v4", "kv_decode_stream_d128_q8",
    "kv_decode_stream_d128_k8v4", "kv_decode_reduce_d128",
};

// From this many rows attention runs as a prompt chunk.
enum { CHUNK_ROWS = 16 };

int qd_decoder_register(void) {
  return qd_ops_register() || qd_step_register() || mg15_ops_register() || qd_affine_register() ||
         qd_latent_register() || qd_expert_register() || qd_int8_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

const char *const *qd_decoder_kernels(uint32_t *count) {
  *count = sizeof k_kernels / sizeof *k_kernels;
  return k_kernels;
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t qd_decoder_cache_row(const qd_decoder_config *c) {
  return c->latent ? qd_latent_row_dim(c->latent_dim) * 2u : c->kv_heads * c->head_dim * 2u;
}

uint64_t qd_decoder_cache_bytes(const qd_decoder_config *c, uint32_t capacity) {
  return (uint64_t)capacity * qd_decoder_cache_row(c);
}

static uint32_t take(qd_decoder_graph *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

// op, which src/affine_format.c filled, with x, w and y for its buffers.
static void emit_affine(qd_graph *g, const qd_op *op, uint32_t x, const qd_decoder_matrix *w,
                        uint32_t y) {
  qd_emit(g, op->kernel, B(x, w->weight, w->scales, w->biases, y), op->count, op->params, 6,
          op->groups[0], op->groups[1], op->groups[2], op->width);
}

typedef struct {
  uint32_t codes, steps, coded;
} dec_i8;

static void dec_i8_emit(qd_graph *g, const qd_op *op, const uint32_t *bufs) {
  qd_emit(g, op->kernel, bufs, op->count, op->params, 3, op->groups[0], op->groups[1],
          op->groups[2], op->width);
}

static void dec_i8_pack(qd_graph *g, dec_i8 *i8, uint32_t x, uint32_t K, uint32_t rows) {
  if (i8->coded == x)
    return;
  qd_op op = {0};
  qd_int8_pack_g64(K, rows, &op);
  dec_i8_emit(g, &op, B(x, i8->codes, i8->steps));
  i8->coded = x;
}

static int dec_i8_ok(const dec_i8 *i8, qd_decoder_matrix w, uint32_t K, uint32_t N,
                     uint32_t rows) {
  return i8 && i8->codes && (w.format.bits == 4u || w.format.bits == 8u) &&
         w.format.group == 64u &&
         (w.format.table == QD_TYPE_BF16 || w.format.table == QD_TYPE_F16) &&
         qd_int8_fits_g64(K, N, rows);
}

static void project(const qd_decoder_graph *f, qd_graph *g, dec_i8 *i8, uint32_t x,
                    qd_decoder_matrix w, uint32_t y, uint32_t K, uint32_t N, uint32_t rows) {
  qd_op op = {0};
  if (dec_i8_ok(i8, w, K, N, rows)) {
    dec_i8_pack(g, i8, x, K, rows);
    qd_int8_affine_g64(K, N, rows, w.format.bits, w.format.table == QD_TYPE_F16, &op);
    dec_i8_emit(g, &op, B(i8->codes, w.weight, w.scales, w.biases, y, i8->steps));
    return;
  }
  if (!w.format.bits) {
    qd_matrix m = {w.weight, w.scales, w.biases,
                   w.exl3_bits2 ? QD_EXL3_PACKED + w.exl3_bits2 : w.half_weight ? QD_EXL3_F16 : 0,
                   w.exl3_book};
    qd_exl3_project(g, m, x, y, K, N, rows, f->exl3_input, f->exl3_product);
  } else if (f->c.sliding_window && rows <= QD_DECODER_VERIFY_ROWS) {
    // The Q8 row kernels take 8 inputs per lane, including a partial final
    // SIMD group at K=2880. Keep the one-row arithmetic through verification.
    if (qd_affine_rows(w.format, K, N, rows, &op))
      g->failed = 1;
    else
      emit_affine(g, &op, x, &w, y);
  } else if (K % 512u)
    g->failed |= qd_matrix_tile(g, x, qd_decoder_shared_matrix(w), y, K, N, rows, N, 0) != 0;
  else if (qd_affine_project(w.format, K, N, rows, &op))
    g->failed = 1;
  else
    emit_affine(g, &op, x, &w, y);
}

static void embed(const qd_decoder_graph *f, qd_graph *g, uint32_t x, uint32_t rows) {
  const qd_decoder_matrix *w = &f->embed;
  qd_op op = {0};
  if (!w->format.bits)
    qd_exl3_embed(g, (qd_matrix){.weight = w->weight, .bits = w->half_weight ? QD_EXL3_F16 : 0},
                  f->io_ids, x, f->c.hidden, rows);
  else if (qd_affine_embed(w->format, f->c.hidden, rows, 0.0f, &op))
    g->failed = 1;
  else
    emit_affine(g, &op, f->io_ids, w, x);
}

// silu(gate) * up of the normed rows n, F channels. A prompt chunk computes
// both in one pass if they share a format.
static void swiglu(const qd_decoder_graph *f, qd_graph *g, dec_i8 *i8, const qd_decoder_layer *l,
                   uint32_t n, uint32_t gate, uint32_t wide, uint32_t F, uint32_t rows) {
  uint32_t H = f->c.hidden;
  qd_op op = {0};
  if (dec_i8_ok(i8, l->gate, H, F, rows) && dec_i8_ok(i8, l->up, H, F, rows) &&
      l->gate.format.bits == 4u && l->up.format.bits == 4u) {
    dec_i8_pack(g, i8, n, H, rows);
    qd_int8_affine_g64(H, F, rows, 4u, l->gate.format.table == QD_TYPE_F16, &op);
    dec_i8_emit(g, &op,
                B(i8->codes, l->gate.weight, l->gate.scales, l->gate.biases, gate, i8->steps));
    qd_int8_affine_g64_swiglu(H, F, rows, l->up.format.table == QD_TYPE_F16, &op);
    dec_i8_emit(g, &op,
                B(i8->codes, l->up.weight, l->up.scales, l->up.biases, gate, i8->steps));
    return;
  }
  if (!dec_i8_ok(i8, l->gate, H, F, rows) && !dec_i8_ok(i8, l->up, H, F, rows) &&
      rows > CHUNK_ROWS && l->gate.format.bits &&
      qd_affine_equal(l->gate.format, l->up.format) &&
      !qd_affine_swiglu(l->gate.format, H, F, rows, &op)) {
    qd_emit(g, op.kernel,
            B(n, l->gate.weight, l->gate.scales, l->gate.biases, gate, l->up.weight, l->up.scales,
              l->up.biases),
            op.count, op.params, 6, op.groups[0], op.groups[1], op.groups[2], op.width);
    return;
  }
  project(f, g, i8, n, l->gate, gate, H, F, rows);
  project(f, g, i8, n, l->up, wide, H, F, rows);
  qd_op_swiglu(g, gate, wide, gate, rows * F);
}

// Norm, if the model has one, and rotary embedding of the query or key heads.
static void rotate(const qd_decoder_graph *f, qd_graph *g, uint32_t x, uint32_t w, uint32_t y,
                   uint32_t heads, uint32_t start, uint32_t rows) {
  const qd_decoder_config *c = &f->c;
  float scale = c->rope.type == QD_ROPE_YARN ? c->rope.attention_factor : 1.0f;
  EMIT(g, "decoder_heads", B(x, w ? w : f->dummy, f->frequencies, y),
       B(c->head_dim, heads, qd_f32_bits(c->eps), c->lastkv ? 2u : w != 0, start, qd_f32_bits(scale)), heads, rows,
       1, c->head_dim);
}

// Threadgroups that split one row's keys, a power of two: every other count
// would need its own saved graphs, for each verify width, every 64 positions.
static uint32_t split_keys(uint32_t span, uint32_t rows, uint32_t gpu_cores) {
  uint32_t parts = mg15_decode_parts_for(span, rows, 0, 0, gpu_cores), n = 1;
  while (n < parts)
    n *= 2u;
  return n;
}

// A verify block shares its key partition count. Stop before the first
// row that would use a different reduction order when decoded alone.
uint32_t qd_decoder_exl3_drafts_for(uint32_t start, uint32_t drafts, uint32_t gpu_cores) {
  uint32_t parts = split_keys(start + 1, 1, gpu_cores);
  while (drafts && split_keys(start + 1 + drafts, 1, gpu_cores) != parts)
    --drafts;
  return drafts;
}

uint32_t qd_decoder_exl3_drafts(uint32_t start, uint32_t drafts) {
  return qd_decoder_exl3_drafts_for(start, drafts, 0);
}

static void append(const qd_decoder_graph *f, qd_graph *g, const qd_decoder_layer *l, uint32_t k,
                   uint32_t v, uint32_t start, uint32_t rows) {
  uint32_t KV = f->c.kv_heads * f->c.head_dim;
  if (f->c.lastkv) {
    // The two-chunk ring survives arbitrary splits. Older rows come from the
    // final layer. Materialize one layer at a time for shared GQA kernels.
    EMIT(g, "mg15_kv_append", B(k, v, l->ring_k, l->ring_v), B(KV, rows, start, 2048),
         up(rows * KV, 256u), 1, 1, 256);
    EMIT(g, "decoder_lastkv",
         B(f->deep_k, f->deep_v, l->ring_k, l->ring_v, l->alpha, l->scale, l->k_cache, l->v_cache),
         B(start / 1024u * 1024u), 4, start + rows, 1, 256);
    if (l == &f->layer[f->c.layers - 1])
      EMIT(g, "mg15_kv_append", B(k, v, f->deep_k, f->deep_v), B(KV, rows, start, f->capacity),
           up(rows * KV, 256u), 1, 1, 256);
    return;
  }
  if (f->kv_mode == QD_KV_Q8 || f->kv_mode == QD_KV_K8V4) {
    EMIT(g, f->kv_mode == QD_KV_Q8 ? "kv_append_q8_d128" : "kv_append_k8v4_d128",
         B(k, v, l->k_cache, l->v_cache), B(start, f->capacity, 0u, f->c.kv_heads),
         2u * f->c.kv_heads, rows, 1, 32);
    return;
  }
  EMIT(g, "mg15_kv_append", B(k, v, l->k_cache, l->v_cache), B(KV, rows, start, f->capacity),
       up(rows * KV, 256u), 1, 1, 256);
}

// The last cache-only layer skips the queries. Both kinds of layer keep a
// full cache, so rejected drafts and parked prefixes use the ordinary layout.
static void biased_heads(const qd_decoder_graph *f, qd_graph *g, const qd_decoder_layer *l,
                         uint32_t q, uint32_t k, uint32_t v, uint32_t qr, uint32_t start,
                         uint32_t rows, bool cache_only) {
  uint32_t heads = cache_only ? 0 : f->c.heads, kv = f->c.kv_heads;
  EMIT(g, "decoder_biased_heads",
       B(q, k, v, l->q_bias, l->k_bias, l->v_bias, f->frequencies, qr, l->k_cache, l->v_cache),
       B(start, heads, kv, qd_f32_bits(f->c.rope.attention_factor)), heads + kv, rows, 1, 32);
}

static void attention(const qd_decoder_graph *f, qd_graph *g, uint32_t layer,
                      uint32_t q, uint32_t out, uint32_t partial, uint32_t start, uint32_t rows,
                      uint32_t parts) {
  const qd_decoder_layer *l = &f->layer[layer];
  uint32_t heads = f->c.heads, kv = f->c.kv_heads, group = heads / kv;
  bool narrow = f->c.head_dim == 64u;
  if (f->c.sliding_window) {
    uint32_t window = layer % 2 ? 0 : f->c.sliding_window;
    if (rows >= CHUNK_ROWS) {
      EMIT(g, "decoder_prefill_64_sinks", B(q, l->k_cache, l->v_cache, l->sinks, out),
           B(start, rows, heads, kv, window), heads / 4, up(rows, 16u), 1, 128);
    } else {
      if (window)
        parts = 1; // always at most 128 visible keys
      EMIT(g, "decoder_spans_64_sinks", B(q, l->k_cache, l->v_cache, l->sinks, partial),
           B(start, parts, heads, kv, window), heads / 8, parts, rows, 64);
      EMIT(g, "decoder_merge_64", B(partial, out), B(parts, heads), heads, rows, 1, 64);
    }
    return;
  }
  if (f->kv_mode == QD_KV_Q8 || f->kv_mode == QD_KV_K8V4) {
    uint32_t scale = qd_f32_bits(1.0f / sqrtf((float)f->c.head_dim));
    if (rows >= CHUNK_ROWS) {
      EMIT(g,
           f->kv_mode == QD_KV_Q8 ? "kv_flash_prefill_d128_q8" : "kv_flash_prefill_d128_k8v4",
           B(q, l->k_cache, l->v_cache, f->dummy, f->dummy, f->dummy, f->dummy, out),
           B(start, rows, f->capacity, heads, kv, 0u, 0u, scale), heads, up(rows, 64u), 1, 128);
    } else {
      EMIT(g,
           f->kv_mode == QD_KV_Q8 ? "kv_decode_stream_d128_q8" : "kv_decode_stream_d128_k8v4",
           B(q, l->k_cache, l->v_cache, partial),
           B(start, f->capacity, parts, heads, kv, scale), kv, rows, parts, 32u * group);
      EMIT(g, "kv_decode_reduce_d128", B(partial, f->dummy, out), B(parts, heads), heads, rows, 1,
           128);
    }
    return;
  }
  if (rows >= CHUNK_ROWS) {
    uint32_t pack = heads % 4u ? 1u : 4u;
    if (narrow) {
      EMIT(g, "decoder_prefill_64", B(q, l->k_cache, l->v_cache, out), B(start, rows, heads, kv),
           heads / pack, up(rows, 16u), 1, pack * 32u);
      return;
    }
    pack = group % 4u ? 1u : 4u;
    EMIT(g, "mg15_prefill_global", B(q, l->k_cache, l->v_cache, out),
         B(start, rows, f->capacity, heads, kv, 0), heads / pack, up(rows, 16u), 1, pack * 32u);
    return;
  }
  if (narrow) {
    uint32_t pack = group % 4u ? 1u : 4u, simds = heads / pack % 2u ? 1u : 2u;
    EMIT(g, pack == 4u ? "decoder_spans_64_quad" : "decoder_spans_64",
         B(q, l->k_cache, l->v_cache, partial), B(start, parts, heads, kv), heads / (pack * simds),
         parts, rows, simds * 32u);
    EMIT(g, "decoder_merge_64", B(partial, out), B(parts, heads), heads, rows, 1, 64);
    return;
  }
  uint32_t pack = rows >= 5u && group % 4u == 0 ? 4u : group % 2u == 0 ? 2u : 1u;
  uint32_t simds = group / pack % 2u ? 1u : 2u;
  EMIT(g,
       pack == 4u   ? "mg15_global_gqa_quad"
       : pack == 2u ? "mg15_global_gqa_pair"
                    : "mg15_global_gqa_parts",
       B(q, l->k_cache, l->v_cache, partial), B(start, parts, heads, kv), heads / (pack * simds),
       parts, rows, simds * 32u);
  EMIT(g, "mg15_attn_merge", B(partial, out), B(parts, heads), heads, rows, 1, f->c.head_dim);
}

static qd_latent_shape latent_shape(const qd_decoder_graph *f) {
  const qd_decoder_config *c = &f->c;
  uint32_t L = c->latent_dim ? c->latent_dim : QD_LATENT;
  uint32_t P = c->latent_plain ? c->latent_plain : QD_LATENT_PLAIN;
  uint32_t V = c->latent_value ? c->latent_value : QD_LATENT_VALUE;
  float scale = 1.0f / sqrtf((float)(P + QD_LATENT_ROTARY));
  if (c->rope.type == QD_ROPE_YARN && c->rope.mscale_all_dim > 0.0f && c->rope.factor > 1.0f) {
    float ms = 0.1f * c->rope.mscale_all_dim * logf(c->rope.factor) + 1.0f;
    scale *= ms * ms;
  }
  return (qd_latent_shape){.hidden = c->hidden, .heads = c->heads, .q_rank = c->q_rank,
                           .frequencies = f->frequencies, .eps = c->eps,
                           .latent = L, .plain = P, .value = V, .scale = scale,
                           .llama4_beta = c->rope.llama4_beta,
                           .llama4_orig = c->rope.original_positions,
                           .gpu_cores = f->gpu_cores};
}

static qd_expert_shape expert_shape(const qd_decoder_config *c) {
  return (qd_expert_shape){.hidden = c->hidden, .inter = c->expert_inter, .experts = c->experts,
                           .top_k = c->top_k, .scale = c->expert_scale,
                           .softmax = c->softmax, .exl3 = c->exl3,
                           .mxfp4 = c->mxfp4};
}

// Channels of a layer's MLP, 0 for experts alone, and the most of any layer's.
static uint32_t mlp_width(const qd_decoder_config *c, uint32_t layer) {
  return qd_decoder_has_experts(c, layer) ? c->shared_inter : c->inter;
}
static uint32_t widest_mlp(const qd_decoder_config *c) {
  uint32_t first = mlp_width(c, 0), last = mlp_width(c, c->layers - 1u);
  return first > last ? first : last;
}

// The layers and logits of one row, or of a verify block. The norms, the
// residual and the gate run inside the projections (src/step_ops.metal),
// which give each row of a block the bits it would get alone.
static void build_step(qd_decoder_graph *f, qd_graph *g, uint32_t start, uint32_t rows,
                       bool verify) {
  const qd_decoder_config *c = &f->c;
  uint32_t H = c->hidden, Q = c->heads * c->head_dim, KV = c->kv_heads * c->head_dim;
  uint32_t parts = split_keys(start + rows, 1, f->gpu_cores);
  uint64_t m = rows;
  const char *mode = getenv("QUENCH_FUSE_KV");
  bool fused = mode ? !strcmp(mode, "1") : f->paired_step;
  qd_step s = {.H = H, .rows = rows, .eps = c->eps, .verify = verify, .f16 = c->f16};
  s.x = take(f, m * H * 2u);
  s.scaled = take(f, m * H * 2u);
  s.squares = take(f, m * (H / QD_STEP_SPAN) * 4u);
  uint32_t q = 0, qr = 0, k = 0, kr = 0, v = 0, partial = 0;
  uint32_t widest = widest_mlp(c), act = widest ? take(f, m * widest * 2u) : 0;
  qd_latent_shape latent = latent_shape(f);
  qd_expert_shape experts = expert_shape(c);
  qd_latent_work lw = {0};
  qd_expert_work ew = {0};
  if (c->latent) {
    qd_latent_take_step(&lw, &latent, &f->scratch, rows, start + rows, f->error, sizeof f->error);
    q = lw.context;
  } else {
    q = take(f, m * Q * 2u), qr = take(f, m * Q * 2u);
    // Keep the planner and runtime scratch layouts identical across tuning choices.
    k = take(f, m * KV * 2u), kr = take(f, m * KV * 2u), v = take(f, m * KV * 2u);
    partial = take(f, m * c->heads * parts * (c->head_dim + 2u) * 4u);
  }
  if (c->experts) {
    qd_expert_take_step(&ew, &experts, &f->scratch, rows, f->error, sizeof f->error);
    f->expert_ids = ew.ids;
  }
  f->step_mode = true;
  if (f->error[0])
    return;
  embed(f, g, s.x, rows);
  qd_step_norm(g, &s, f->layer[0].attention_norm);
  uint32_t moe_idx = 0;
  for (uint32_t i = 0; i < c->layers && !g->failed; ++i) {
    const qd_decoder_layer *l = &f->layer[i];
    uint32_t next = i + 1u < c->layers ? f->layer[i + 1u].attention_norm : f->norm;
    uint32_t F = mlp_width(c, i);
    if (c->latent) {
      qd_latent_step(g, &latent, &l->latent, &lw, &s, start);
    } else {
      qd_step_project(g, &s, qd_decoder_shared_matrix(l->q), q, Q);
      qd_step_project(g, &s, qd_decoder_shared_matrix(l->k), k, KV);
      qd_step_project(g, &s, qd_decoder_shared_matrix(l->v), v, KV);
      if (c->sliding_window)
        biased_heads(f, g, l, q, k, v, qr, start, rows, false);
      else
        rotate(f, g, q, l->q_norm, qr, c->heads, start, rows);
      if (fused && !c->sliding_window && !f->kv_mode) {
        float scale = c->rope.type == QD_ROPE_YARN ? c->rope.attention_factor : 1.0f;
        EMIT(g, "decoder_kv_heads",
             B(k, l->k_norm ? l->k_norm : f->dummy, f->frequencies, v, l->k_cache, l->v_cache),
             B(c->head_dim, c->kv_heads, qd_f32_bits(c->eps), l->k_norm != 0, start,
               qd_f32_bits(scale)), c->kv_heads, rows, 1, c->head_dim);
      } else if (!c->sliding_window) {
        rotate(f, g, k, l->k_norm, kr, c->kv_heads, start, rows);
        append(f, g, l, kr, v, start, rows);
      }
      attention(f, g, i, qr, q, partial, start, rows, parts);
    }
    if (c->sliding_window) {
      // Bias rounds before the residual. The old scaled input can hold both.
      project(f, g, NULL, q, l->o, s.scaled, Q, H, rows);
      qd_op_bias_add(g, s.scaled, l->o_bias, s.x, f->dummy, H, H, 0, H, rows);
      uint32_t old = s.x;
      s.x = s.scaled, s.scaled = old;
      qd_step_norm(g, &s, l->mlp_norm);
    } else {
      qd_step_residual(g, &s, q, qd_decoder_shared_matrix(l->o), Q, 1, l->mlp_norm);
    }
    if (qd_decoder_has_experts(c, i)) {
      if (f->split) {
        qd_expert_step_route(g, &experts, &l->experts, &ew, &s);
        f->cuts[f->cut_count] = g->count;
        f->cut_layer[f->cut_count++] = moe_idx;
        qd_expert_step_run(g, &experts, &l->experts, &ew, &s);
      } else {
        qd_expert_step(g, &experts, &l->experts, &ew, &s);
      }
      s.has_norm = 0; // expert down has already updated x, shared GLU needs the old row
      ++moe_idx;
    }
    if (F) {
      qd_step_glu(g, &s, qd_decoder_shared_matrix(l->gate), qd_decoder_shared_matrix(l->up), act, F);
      qd_step_residual(g, &s, act, qd_decoder_shared_matrix(l->down), F, 1, next);
    } else {
      qd_step_norm(g, &s, next);
    }
  }
  qd_step_head(g, &s, qd_decoder_shared_matrix(f->head), f->logits, c->vocab, f->paired_step);
}

static void verify_argmax(const qd_decoder_graph *f, qd_graph *g, uint32_t rows) {
  EMIT(g, "vocab_argmax_rows_p1", B(f->logits, f->row_values, f->row_ids), B(f->c.vocab, 64), 64,
       rows, 1, 256);
  EMIT(g, "vocab_argmax_rows_p2", B(f->row_values, f->row_ids, f->row_tokens), B(64), 1, rows, 1,
       64);
}

static int finish(qd_decoder_graph *f, const qd_graph *g, uint32_t *count) {
  if (g->failed || f->error[0]) {
    if (!f->error[0])
      snprintf(f->error, sizeof f->error, "cannot build the decoder graph");
    return -1;
  }
  *count = g->count;
  return 0;
}

int qd_decoder_graph_build(qd_decoder_graph *f, uint32_t start, uint32_t rows,
                           qd_decoder_output output, qd_op *ops, uint32_t max_ops,
                           uint32_t *count) {
  const qd_decoder_config *c = &f->c;
  bool verify = output == QD_DECODER_VERIFY;
  *count = 0;
  f->cut_count = 0;
  f->step_mode = false;
  f->expert_ids = f->expert_owner = f->expert_runs = 0;
  f->error[0] = 0;
  if (!rows || start > f->capacity || rows > f->capacity - start ||
      (c->lastkv && (verify || rows > 1024u - start % 1024u)) ||
      (verify && rows > QD_DECODER_VERIFY_ROWS)) {
    snprintf(f->error, sizeof f->error, "cannot run %u rows at position %u of %u", rows, start,
             f->capacity);
    return -1;
  }
  qd_graph g = {.ops = ops, .max = max_ops, .error = f->error, .error_size = sizeof f->error};
  uint32_t H = c->hidden, V = c->vocab;
  uint32_t Q = c->heads * c->head_dim, KV = c->kv_heads * c->head_dim;
  uint64_t m = rows;
  qd_scratch_reset(&f->scratch);
  if (c->steps && (verify || (rows == 1u && output == QD_DECODER_LAST))) {
    build_step(f, &g, start, rows, verify);
    if (verify)
      verify_argmax(f, &g, rows);
    else
      qd_op_argmax(&g, f->logits, 0, f->pairs, f->token, f->dummy, V, 0, 0, 0);
    return finish(f, &g, count);
  }
  uint32_t x = take(f, m * H * 2u), n = take(f, m * H * 2u), r = take(f, m * H * 2u);
  uint32_t sum = c->shared_inter ? take(f, m * H * 2u) : 0;
  uint32_t q = 0, qr = 0, k = 0, kr = 0, v = 0, partial = 0, parts = 0;
  qd_latent_shape latent = latent_shape(f);
  qd_expert_shape experts = expert_shape(c);
  qd_latent_work lw = {0};
  qd_expert_work ew = {0};
  if (c->latent) {
    qd_latent_take_chunk(&lw, &latent, &f->scratch, rows, f->capacity, f->error, sizeof f->error);
    q = lw.context;
  } else {
    q = take(f, m * Q * 2u), qr = take(f, m * Q * 2u);
    k = take(f, m * KV * 2u), kr = take(f, m * KV * 2u), v = take(f, m * KV * 2u);
    // A verify row is split as a single-row step would split it.
    parts = split_keys(start + rows, verify ? 1u : rows, f->gpu_cores);
    if (rows < CHUNK_ROWS)
      partial = take(f, m * c->heads * parts * (c->head_dim + 2u) * 4u);
  }
  if (c->experts) {
    qd_expert_take_chunk(&ew, &experts, &f->scratch, rows, f->error, sizeof f->error);
    f->expert_owner = ew.owner;
    f->expert_runs = ew.runs;
  }
  // Short batches, and layers that mix two formats, need both. Latent
  // attention comes with one format (qd_decoder_check_tensors).
  uint64_t widest = widest_mlp(c);
  // The counting pool has only the config, not the individual matrix handles.
  // Reserve the same two buffers there and here. Only verify needs all logits.
  if (c->exl3) {
    uint64_t width = H > Q ? H : Q;
    if (widest > width)
      width = widest;
    width = (width + 127u) & ~127ull;
    uint64_t logits = (verify ? m : 1) * ((V + 127ull) & ~127ull);
    f->exl3_input = take(f, m * width * sizeof(float));
    f->exl3_product = take(f, (m * width > logits ? m * width : logits) * sizeof(float));
  }
  uint32_t gate = widest ? take(f, m * widest * 2u) : 0;
  uint32_t wide = widest && (!c->latent || rows <= CHUNK_ROWS) ? take(f, m * widest * 2u) : 0;
  dec_i8 i8 = {0};
  if (f->int8_prefill && !c->exl3 && !verify && rows >= 64u) {
    uint32_t max_k = H > Q ? H : Q;
    if ((uint32_t)widest > max_k)
      max_k = (uint32_t)widest;
    i8.codes = take(f, qd_int8_code_bytes(max_k, rows));
    i8.steps = take(f, qd_int8_step_bytes_g64(max_k, rows));
  }
  dec_i8 *i8p = i8.codes ? &i8 : NULL;
  if (f->error[0])
    return -1;
  if (c->latent)
    qd_latent_begin(&g, &latent, &lw, rows);
  embed(f, &g, x, rows);
  qd_op_rmsnorm(&g, x, f->layer[0].attention_norm, n, H, c->eps, 0, rows, 1, H, 0, H, 0);
  uint32_t moe_idx = 0;
  for (uint32_t i = 0; i < c->layers && !g.failed; ++i) {
    const qd_decoder_layer *l = &f->layer[i];
    bool cache_only = output == QD_DECODER_STATE && i + 1u == c->layers;
    uint32_t next = i + 1u < c->layers ? f->layer[i + 1u].attention_norm : f->norm;
    uint32_t F = mlp_width(c, i);
    if (i8p)
      i8p->coded = 0;
    if (c->latent) {
      qd_latent_append(&g, &latent, &l->latent, &lw, n, start, rows);
    } else {
      project(f, &g, i8p, n, l->k, k, H, KV, rows);
      project(f, &g, i8p, n, l->v, v, H, KV, rows);
      if (c->sliding_window) {
        if (!cache_only)
          project(f, &g, i8p, n, l->q, q, H, Q, rows);
        biased_heads(f, &g, l, q, k, v, qr, start, rows, cache_only);
      } else {
        rotate(f, &g, k, l->k_norm, kr, c->kv_heads, start, rows);
        append(f, &g, l, kr, v, start, rows);
      }
    }
    // Without logits nothing reads the last layer's output.
    if (cache_only)
      break;
    if (c->latent) {
      qd_latent_attend(&g, &latent, &l->latent, &lw, n, start, rows);
    } else {
      if (!c->sliding_window) {
        project(f, &g, i8p, n, l->q, q, H, Q, rows);
        rotate(f, &g, q, l->q_norm, qr, c->heads, start, rows);
      }
      attention(f, &g, i, qr, q, partial, start, rows, parts);
    }
    if (i8p)
      i8p->coded = 0;
    project(f, &g, i8p, q, l->o, r, Q, H, rows);
    if (c->sliding_window)
      qd_op_bias_add(&g, r, l->o_bias, 0, f->dummy, H, H, 0, H, rows);
    EMIT(&g, "decoder_residual_norm", B(x, r, l->mlp_norm, n), B(H, qd_f32_bits(c->eps)), 1, rows,
         1, 256);
    if (qd_decoder_has_experts(c, i)) {
      if (f->split) {
        qd_expert_chunk_route(&g, &experts, &l->experts, &ew, n, rows);
        f->cuts[f->cut_count] = g.count;
        f->cut_layer[f->cut_count++] = moe_idx;
        qd_expert_chunk_run(&g, &experts, &l->experts, &ew, n, rows);
      } else {
        qd_expert_chunk(&g, &experts, &l->experts, &ew, n, rows);
      }
      ++moe_idx;
    }
    if (F) {
      if (i8p)
        i8p->coded = 0;
      swiglu(f, &g, i8p, l, n, gate, wide, F, rows);
      if (i8p)
        i8p->coded = 0;
      project(f, &g, i8p, gate, l->down, r, F, H, rows);
    }
    if (F && qd_decoder_has_experts(c, i)) {
      qd_op_add_rmsnorm(&g, x, r, ew.out, next, sum, n, f->dummy, H, c->eps, 0, rows);
      uint32_t old = x;
      x = sum, sum = old;
    } else {
      EMIT(&g, "decoder_residual_norm", B(x, F ? r : ew.out, next, n), B(H, qd_f32_bits(c->eps)),
           1, rows, 1, 256);
    }
  }
  if (verify) {
    project(f, &g, NULL, n, f->head, f->logits, H, V, rows);
    verify_argmax(f, &g, rows);
  } else if (output == QD_DECODER_LAST) {
    uint32_t last = n;
    if (rows > 1u)
      qd_op_copy(&g, n, last = r, H, (rows - 1u) * H, 0);
    project(f, &g, NULL, last, f->head, f->logits, H, V, 1);
    qd_op_argmax(&g, f->logits, 0, f->pairs, f->token, f->dummy, V, 0, 0, 0);
  }
  return finish(f, &g, count);
}

int qd_decoder_graph_prime(qd_decoder_graph *f, uint32_t chunk, uint32_t verify_rows, qd_op *ops,
                           uint32_t max_ops) {
  uint32_t rows = chunk < f->capacity ? chunk : f->capacity, count;
  int st = qd_decoder_graph_build(f, 0, rows, QD_DECODER_LAST, ops, max_ops, &count);
  // A nonfinal single row uses chunk scratch, including padded expert tiles.
  // With larger chunks the two-row LAST graph below already covers it.
  if (!st && f->c.steps && rows == 1u && f->capacity > 1u)
    st = qd_decoder_graph_build(f, f->capacity - 1u, 1, QD_DECODER_STATE, ops, max_ops, &count);
  // Shorter chunks have scratch of their own under latent attention.
  if (f->c.latent && rows >= QD_LATENT_EXPAND_ROWS && !st)
    st = qd_decoder_graph_build(f, 0, QD_LATENT_EXPAND_ROWS - 1u, QD_DECODER_LAST, ops, max_ops,
                                &count);
  // Short batches also hold attention partials, which grow with the context.
  for (uint32_t m = rows < CHUNK_ROWS ? rows : CHUNK_ROWS - 1u; m && !st; --m)
    st = qd_decoder_graph_build(f, f->capacity - m, m, QD_DECODER_LAST, ops, max_ops, &count);
  for (uint32_t m = verify_rows < f->capacity ? verify_rows : f->capacity; m && !st; --m)
    st = qd_decoder_graph_build(f, f->capacity - m, m, QD_DECODER_VERIFY, ops, max_ops, &count);
  return st;
}
