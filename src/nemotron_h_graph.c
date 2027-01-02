// Nemotron-H forward graph (src/nemotron_h_graph.h). Forward equations follow
// mlx_lm/models/nemotron_h.py: every block is x + mixer(rmsnorm(x)), and
// attention has no RoPE.
#include "nemotron_h_graph.h"

#include "checkpoint.h"
#include "ggml_types.h"
#include "hardware.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

int nh_moe_map(const nh_config *c, const qd_checkpoint *ck, const char *prefix,
               qd_moe_map *m, char *error, size_t size) {
  memset(m, 0, sizeof *m);
  if (!c->n_moe)
    return 0;
  uint32_t layer_id[NH_MAX_LAYERS], layer_e[NH_MAX_LAYERS], layer_i[NH_MAX_LAYERS], n = 0;
  for (uint32_t l = 0; l < c->layers; ++l)
    if (c->kind[l] == 'E') {
      layer_id[n] = l;
      layer_e[n] = nh_layer_experts(c, l);
      layer_i[n] = nh_layer_moe_inter(c, l);
      ++n;
    }
  const char *p = prefix;
  if (!p) {
    p = "backbone.layers.";
    for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
      if (!strncmp(qd_checkpoint_tensor(ck, i)->name, "language_model.backbone.", 24)) {
        p = "language_model.backbone.layers.";
        break;
      }
  }
  qd_moe_spec spec = {
      .kind = c->gguf ? QD_MOE_GGML_2 : QD_MOE_MLX_2,
      .layers = n,
      .experts = c->n_experts,
      .prefix = p,
      .bank = "mixer.switch_mlp",
      .layer_id = layer_id,
      .layer_experts = layer_e,
      .layer_inter = layer_i,
  };
  return qd_moe_map_open(ck, &spec, m, error, size);
}

static void shape_q4(nh_q4 *p, uint32_t in, uint32_t out, const nh_config *c) {
  p->k = in;
  p->n = out;
  if (!p->w && !p->bits && !c->gguf) {
    p->bits = c->bits ? c->bits : 4u;
    p->group = c->group_size ? c->group_size : 64u;
  }
}

void nh_graph_shape(nh_graph *g) {
  const nh_config *c = &g->c;
  uint32_t H = c->hidden, V = c->vocab, di = nh_d_inner(c), ip = nh_in_proj(c);
  uint32_t Q = c->n_heads * c->head_dim, KV = c->n_kv * c->head_dim;
  uint32_t mi = nh_moe_in(c);
#define SHAPE(p, in, out) shape_q4(&(p), (in), (out), c)
  SHAPE(g->embed, H, V);
  SHAPE(g->head, H, V);
  for (uint32_t l = 0; l < c->layers; ++l) {
    nh_layer *L = &g->layer[l];
    if (c->kind[l] == 'M') {
      SHAPE(L->in_proj, H, ip);
      SHAPE(L->out_proj, di, H);
    } else if (c->kind[l] == '*') {
      SHAPE(L->q, H, Q);
      SHAPE(L->k, H, KV);
      SHAPE(L->v, H, KV);
      SHAPE(L->o, Q, H);
    } else {
      uint32_t fl = nh_layer_moe_inter(c, l);
      if (c->moe_latent) {
        SHAPE(L->latent_down, H, c->moe_latent);
        SHAPE(L->latent_up, c->moe_latent, H);
      }
      SHAPE(L->fc1, mi, fl);
      SHAPE(L->fc2, fl, mi);
      SHAPE(L->sh_up, H, c->shared_inter);
      SHAPE(L->sh_down, c->shared_inter, H);
    }
  }
#undef SHAPE
}

uint32_t nh_graph_parts(const nh_graph *g, uint32_t start, uint32_t rows) {
  const nh_config *c = &g->c;
  if (rows > 8 || g->kv_cache_q4 == QD_KV_NVFP4 || c->n_heads / c->n_kv > 16)
    return 0;
  uint32_t span = start + rows;
  uint32_t base = span < 1024u ? 4u : span < 4096u ? 8u : span < 16384u ? 32u : 64u;
  return qd_hardware_scale_parts_pow2(base, 2u, 128u, g->gpu_cores);
}

static uint32_t scratch_alloc(nh_graph *g, uint64_t bytes) {
  return qd_scratch_alloc(&g->scratch, bytes, g->error, sizeof g->error);
}

// ---- Graph recording -------------------------------------------------------

typedef struct {
  nh_graph *g;
  qd_op *ops;
  uint32_t count, max;
  int failed;
} builder;

static void emit_op(builder *b, const char *kernel, const uint32_t *bufs,
                    uint8_t nbuf, const uint32_t *params, uint32_t nparam,
                    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (b->failed)
    return;
  if (b->g->error[0]) { // a scratch allocation failed and set the error
    b->failed = 1;
    return;
  }
  if (b->count >= b->max) {
    fail(b->g->error, sizeof b->g->error, "Nemotron-H graph exceeded %u ops",
         b->max);
    b->failed = 1;
    return;
  }
  qd_op *o = &b->ops[b->count++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = nbuf;
  memcpy(o->buffers, bufs, nbuf * sizeof(uint32_t));
  memcpy(o->params, params, nparam * sizeof(uint32_t));
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define P(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(b, k, bufs, params, gx, gy, gz, w)                                \
  emit_op((b), (k), bufs, (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params,  \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static uint32_t tile_rows(uint32_t rows) {
  return rows <= 8 ? rows : ((rows + 31u) & ~31u);
}

static qd_matrix as_matrix(const nh_q4 *w) {
  return (qd_matrix){.weight = w->w,
                     .scales = w->s ? w->s : w->w,
                     .biases = w->b ? w->b : w->w,
                     .bits = w->bits,
                     .group = w->group};
}

static void emit_embed(builder *b, uint32_t ids, const nh_q4 *w, uint32_t out,
                       uint32_t H, uint32_t rows) {
  if (w->bits == 4u && (!w->group || w->group == 64u)) {
    EMIT(b, "nh_embed_q4", B(ids, w->w, w->s, w->b, out), P(H), 1, rows, 1, 256);
    return;
  }
  if (b->failed)
    return;
  qd_graph lg = {.ops = b->ops, .count = b->count, .max = b->max,
                 .error = b->g->error, .error_size = sizeof b->g->error};
  qd_matrix_embed(&lg, ids, as_matrix(w), out, H, rows);
  b->count = lg.count;
  if (lg.failed)
    b->failed = 1;
}

// y[rows, n] = x[rows, k] . W^T for 4/5/6/8-bit MLX affine, BF16 or packed GGML.
// When relu2 is set on 4-bit g64 small batches (rows <= 8), ink_affine_q4_r*
// fuses bit-exact relu2(B(v)) via negative p[2], avoiding a separate nh_relu2.
static uint32_t emit_q4_act(builder *b, uint32_t x, const nh_q4 *w, uint32_t rows,
                            uint32_t dst, int relu2) {
  nh_graph *g = b->g;
  uint32_t padded = tile_rows(rows);
  uint32_t y = dst ? dst : scratch_alloc(g, (uint64_t)padded * w->n * 2);
  if (w->bits == 4u && (!w->group || w->group == 64u)) {
    if (rows <= 8) {
      static const char *const small[9] = {
          [1] = "ink_affine_q4_r1", [2] = "ink_affine_q4_r2",
          [3] = "ink_affine_q4_r3", [4] = "ink_affine_q4_r4",
          [5] = "ink_affine_q4_r5", [6] = "ink_affine_q4_r6",
          [7] = "ink_affine_q4_r7", [8] = "ink_affine_q4_r8"};
      EMIT(b, small[rows], B(x, w->w, w->s, w->b, y),
           P(w->k, w->n, relu2 ? f32_bits(-1.0f) : 0u),
           (w->n + 3u) / 4u, 1, 1, 128);
    } else {
      EMIT(b, "affine_staged_q4", B(x, w->w, w->s, w->b, y, g->dummy, g->dummy),
           P(w->k, w->n, padded, 64, 0, 1), w->n / 64u, (padded + 63u) / 64u, 1,
           128);
    }
    return y;
  }
  if (b->failed)
    return y;
  qd_graph lg = {.ops = b->ops, .count = b->count, .max = b->max,
                 .error = g->error, .error_size = sizeof g->error};
  qd_matrix m = as_matrix(w);
  if (qd_matrix_staged(&lg, x, m, y, w->k, w->n, rows, w->n, 0))
    qd_matrix_project(&lg, x, m, y, w->k, w->n, rows, 0, w->n, 0);
  b->count = lg.count;
  if (lg.failed)
    b->failed = 1;
  return y;
}

static uint32_t emit_q4(builder *b, uint32_t x, const nh_q4 *w, uint32_t rows,
                        uint32_t dst) {
  return emit_q4_act(b, x, w, rows, dst, 0);
}

static const char *moe_staged_kernel(uint32_t bits) {
  switch (bits) {
  case 4: return "affine_staged_q4";
  case 5: return "affine_staged_q5";
  case 6: return "affine_staged_q6";
  case 8: return "affine_staged_q8";
#define X(TYPE, NAME) case QD_TYPE_GGML + TYPE: return "affine_staged_" #NAME;
  QD_GGML_TYPES(X)
#undef X
  default: return NULL;
  }
}

static const char *moe_fc_kernel(uint32_t bits, int second) {
  switch (bits) {
  case 4: return second ? "nh_moe_fc2" : "nh_moe_fc1";
  case 5: return second ? "nh_moe_fc2_q5" : "nh_moe_fc1_q5";
  case 6: return second ? "nh_moe_fc2_q6" : "nh_moe_fc1_q6";
  case 8: return second ? "nh_moe_fc2_q8" : "nh_moe_fc1_q8";
#define X(TYPE, NAME)                                                          \
  case QD_TYPE_GGML + TYPE:                                                    \
    return second ? "nh_moe_fc2_" #NAME : "nh_moe_fc1_" #NAME;
  QD_GGML_TYPES(X)
#undef X
  default: return NULL;
  }
}

static uint32_t elementwise_groups(uint32_t count) { return (count + 255u) / 256u; }

// Copy count BF16 elements (ink_copy_bf16 as one row of count).
static void emit_copy(builder *b, uint32_t src, uint32_t dst, uint32_t count) {
  EMIT(b, "ink_copy_bf16", B(src, dst), P(count, 1, 0, 0), elementwise_groups(count), 1, 1,
       256);
}

static uint32_t conv_elements(const nh_config *c) {
  return (c->conv_kernel - 1u) * nh_conv_dim(c);
}
static uint32_t ssm_elements(const nh_config *c) {
  return c->m_heads * c->m_head_dim * c->m_state * 2u;
}

static void emit_conv(builder *b, const nh_layer *L, uint32_t proj, uint32_t conv,
                      uint32_t rows) {
  const nh_config *c = &b->g->c;
  uint32_t di = nh_d_inner(c), cd = nh_conv_dim(c), ip = nh_in_proj(c);
  EMIT(b, "nh_conv", B(proj, L->conv_w, L->conv_b, L->conv_state, conv),
       P(rows, ip, di, cd), (cd + 255u) / 256u, 1, 1, 256);
}

static void emit_ssm(builder *b, const nh_layer *L, uint32_t conv, uint32_t proj, uint32_t y,
                     uint32_t rows) {
  const nh_config *c = &b->g->c;
  uint32_t di = nh_d_inner(c), cd = nh_conv_dim(c), ip = nh_in_proj(c);
  EMIT(b, "nh_ssm", B(conv, proj, L->a_log, L->d, L->dt_bias, L->ssm_state, y),
       P(rows, ip, di + cd, cd, di, c->m_heads / c->m_groups, f32_bits(c->dt_lo),
         f32_bits(c->dt_hi)),
       c->m_heads, c->m_head_dim / 4u, 1, 128);
}

int nh_graph_forward(nh_graph *g, uint32_t start, uint32_t rows, int logits,
                     qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  g->error[0] = 0;
  g->cut_count = 0;
  builder b = {.g = g, .ops = ops, .max = max_ops};
  const nh_config *c = &g->c;
  uint32_t H = c->hidden, padded = tile_rows(rows);
  uint32_t di = nh_d_inner(c), cd = nh_conv_dim(c), ip = nh_in_proj(c);
  uint32_t Q = c->n_heads * c->head_dim, mi = nh_moe_in(c);
  uint32_t SI = c->shared_inter, eps = f32_bits(c->eps);
  uint32_t scale = f32_bits(1.0f / sqrtf((float)c->head_dim));
  int q4kv = g->kv_cache_q4;
  int verify = logits == NH_VERIFY;
  if (verify && (rows > NH_VERIFY_ROWS || q4kv))
    return fail(g->error, sizeof g->error,
                "a Nemotron-H verify block takes at most %u rows with BF16 KV",
                (unsigned)NH_VERIFY_ROWS);

  qd_scratch_reset(&g->scratch);
  uint32_t xa = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t xb = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t ha = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t hb = scratch_alloc(g, (uint64_t)padded * H * 2);
  if (g->split && c->n_moe) {
    uint32_t max_s = rows * c->top_k, max_e = c->n_experts;
    uint32_t max_act = max_s < max_e ? max_s : max_e;
    uint32_t max_cap = (max_s + max_act * 31u + 31u) & ~31u;
    uint32_t max_bound = max_cap / 64u + max_act;
    g->expert_ids = scratch_alloc(g, (uint64_t)max_s * 4u);
    g->expert_owner = scratch_alloc(g, (uint64_t)(max_cap / 32u) * 4u);
    g->expert_runs = scratch_alloc(g, (uint64_t)(max_bound + 1u) * 4u);
  }
  qd_scratch_save(&g->scratch);
  if (g->embed.bits == 4u && (!g->embed.group || g->embed.group == 64u) &&
      H <= 4096u) {
    EMIT(&b, "nh_embed_q4_norm",
         B(g->io_ids, g->embed.w, g->embed.s, g->embed.b, g->layer[0].norm, xa,
           ha),
         P(H, eps), 1, rows, 1, 256);
  } else {
    emit_embed(&b, g->io_ids, &g->embed, xa, H, rows);
    EMIT(&b, "nh_rmsnorm", B(xa, g->layer[0].norm, ha), P(H, eps, 0, 0), 1,
         rows, 1, 256);
  }
  uint32_t x = xa, h = ha;
  uint32_t moe_idx = 0;

  for (uint32_t l = 0; l < c->layers && !b.failed; ++l) {
    qd_scratch_restore(&g->scratch);
    const nh_layer *L = &g->layer[l];
    uint32_t mix = 0, extra = g->dummy, has_extra = 0;
    if (c->kind[l] == 'M') {
      if (verify) {
        // Keep the state before the block; the block's inputs stay in the
        // layer's save buffers instead of scratch.
        emit_copy(&b, L->conv_state, L->conv_save, conv_elements(c));
        emit_copy(&b, L->ssm_state, L->ssm_save, ssm_elements(c));
      }
      uint32_t proj = emit_q4(&b, h, &L->in_proj, rows, verify ? L->proj_save : 0);
      uint32_t conv = verify ? L->conv_out_save : scratch_alloc(g, (uint64_t)rows * cd * 2);
      emit_conv(&b, L, proj, conv, rows);
      uint32_t y = scratch_alloc(g, (uint64_t)rows * di * 2);
      emit_ssm(&b, L, conv, proj, y, rows);
      uint32_t gn = scratch_alloc(g, (uint64_t)padded * di * 2);
      EMIT(&b, "nh_gated_norm", B(y, proj, L->gnorm, gn),
           P(di, di / c->m_groups, ip, eps), c->m_groups, rows, 1, 256);
      mix = emit_q4(&b, gn, &L->out_proj, rows, 0);
    } else if (c->kind[l] == '*') {
      uint32_t q = emit_q4(&b, h, &L->q, rows, 0);
      uint32_t k = emit_q4(&b, h, &L->k, rows, 0);
      uint32_t v = emit_q4(&b, h, &L->v, rows, 0);
      uint32_t cap = g->capacity;
      if (q4kv) {
        const char *ak = q4kv == QD_KV_Q8     ? "kv_append_q8_d128"
                         : q4kv == QD_KV_K8V4 ? "kv_append_k8v4_d128"
                                              : "kv_append_q4_d128";
        EMIT(&b, ak, B(k, v, L->k_cache, L->v_cache),
             P(start, cap, 0, c->n_kv), 2u * c->n_kv, rows, 1, 32);
      } else {
        EMIT(&b, "nh_kv_append", B(k, v, L->k_cache, L->v_cache),
             P(start, cap, c->n_kv), 2u * c->n_kv, rows, 1, 128);
      }
      uint32_t att = scratch_alloc(g, (uint64_t)padded * Q * 2);
      uint32_t gqa = c->n_heads / c->n_kv;
      uint32_t parts = nh_graph_parts(g, start, rows);
      if (parts) {
        // Split-K decode: the gqa query heads of a KV head share each K/V tile.
        const char *dk = q4kv == QD_KV_Q8     ? "kv_decode_stream_d128_q8"
                         : q4kv == QD_KV_K8V4 ? "kv_decode_stream_d128_k8v4"
                                              : "nh_attn_decode";
        uint32_t part = scratch_alloc(g, (uint64_t)rows * c->n_heads * parts * 130u * 4u);
        EMIT(&b, dk, B(q, L->k_cache, L->v_cache, part),
             P(start, cap, parts, c->n_heads, c->n_kv, scale), c->n_kv, rows,
             parts, 32u * gqa);
        EMIT(&b, "kv_decode_reduce_d128", B(part, g->dummy, att),
             P(parts, c->n_heads), c->n_heads, rows, 1, 128);
      } else {
        const char *pk = q4kv == QD_KV_Q8      ? "kv_flash_prefill_d128_q8"
                         : q4kv == QD_KV_K8V4  ? "kv_flash_prefill_d128_k8v4"
                         : q4kv == QD_KV_NVFP4 ? "kv_flash_prefill_d128_q4"
                                               : "kv_flash_prefill_d128_bf16";
        EMIT(&b, pk,
             B(q, L->k_cache, L->v_cache, g->dummy, g->dummy, g->dummy, g->dummy,
               att),
             P(start, rows, cap, c->n_heads, c->n_kv, 0, 0, scale), c->n_heads,
             (rows + 63u) / 64u, 1, 128);
      }
      mix = emit_q4(&b, att, &L->o, rows, 0);
    } else {
      uint32_t E = nh_layer_experts(c, l), K = nh_layer_top_k(c, l);
      uint32_t I = nh_layer_moe_inter(c, l), S = rows * K;
      uint32_t ids = g->split ? g->expert_ids : scratch_alloc(g, (uint64_t)S * 4);
      uint32_t wts = scratch_alloc(g, (uint64_t)S * 4);
      EMIT(&b, "nh_moe_route", B(h, L->gate_w, L->gate_bias, ids, wts),
           P(H, E, K, f32_bits(c->route_scale), (uint32_t)c->norm_topk),
           1, rows, 1, 256);
      uint32_t xin = c->moe_latent ? emit_q4(&b, h, &L->latent_down, rows, 0) : h;
      uint32_t routed_in = scratch_alloc(g, (uint64_t)(c->moe_latent ? padded : rows) * mi * 2);
      const char *st1 = moe_staged_kernel(L->fc1.bits);
      const char *st2 = moe_staged_kernel(L->fc2.bits);
      int grouped = rows > 8 && mi % 64u == 0 && I % 64u == 0 && st1 && st2 &&
                    (!g->split || I == c->moe_inter) &&
                    (uint64_t)E * I * mi < (1ULL << 32);
      uint32_t fc1_s = L->fc1.s ? L->fc1.s : L->fc1.w;
      uint32_t fc1_b = L->fc1.b ? L->fc1.b : L->fc1.w;
      uint32_t fc2_s = L->fc2.s ? L->fc2.s : L->fc2.w;
      uint32_t fc2_b = L->fc2.b ? L->fc2.b : L->fc2.w;
      if (grouped) {
        // Expert-grouped: each expert's slots fill 32-row tiles of packed
        // rows (cap bounds the padding), runs of up to two tiles each.
        uint32_t active = S < E ? S : E;
        uint32_t cap = (S + active * 31u + 31u) & ~31u;
        uint32_t bound = cap / 64u + active;
        uint32_t pos = scratch_alloc(g, (uint64_t)S * 4);
        uint32_t owner = g->split ? g->expert_owner : scratch_alloc(g, (uint64_t)(cap / 32u) * 4);
        uint32_t runs = g->split ? g->expert_runs : scratch_alloc(g, (uint64_t)(bound + 1u) * 4);
        EMIT(&b, "nh_moe_plan", B(ids, pos, owner, runs), P(S, E), 1, 1, 1,
             256);
        if (g->split) {
          g->cuts[g->cut_count] = b.count;
          g->cut_layer[g->cut_count] = moe_idx;
          g->cut_slots[g->cut_count] = bound;
          g->cut_experts[g->cut_count] = E;
          g->cut_is_step[g->cut_count] = 0;
          ++g->cut_count;
        }
        uint32_t packed = scratch_alloc(g, (uint64_t)cap * mi * 2);
        EMIT(&b, "nh_moe_pack", B(xin, pos, packed), P(mi, K), S, 1, 1, 256);
        uint32_t f1 = scratch_alloc(g, (uint64_t)cap * I * 2);
        EMIT(&b, st1,
             B(packed, L->fc1.w, fc1_s, fc1_b, f1, owner, runs),
             P(mi, I, cap, L->fc1.group ? L->fc1.group : 64u, 1, 1), I / 64u, bound, 1, 128);
        uint32_t mid = scratch_alloc(g, (uint64_t)cap * I * 2);
        EMIT(&b, "nh_relu2", B(f1, mid), P(cap * I),
             elementwise_groups(cap * I), 1, 1, 256);
        uint32_t y = scratch_alloc(g, (uint64_t)cap * mi * 2);
        EMIT(&b, st2,
             B(mid, L->fc2.w, fc2_s, fc2_b, y, owner, runs),
             P(I, mi, cap, L->fc2.group ? L->fc2.group : 64u, 1, 1), mi / 64u, bound, 1, 128);
        EMIT(&b, "nh_moe_combine", B(y, pos, wts, routed_in), P(mi, K, rows),
             elementwise_groups(rows * mi), 1, 1, 256);
      } else {
        const char *k1 = moe_fc_kernel(L->fc1.bits, 0);
        const char *k2 = moe_fc_kernel(L->fc2.bits, 1);
        if (!k1 || !k2) {
          fail(g->error, sizeof g->error, "unsupported Nemotron-H MoE format (%u/%u)",
               L->fc1.bits, L->fc2.bits);
          b.failed = 1;
          break;
        }
        if (g->split) {
          g->cuts[g->cut_count] = b.count;
          g->cut_layer[g->cut_count] = moe_idx;
          g->cut_slots[g->cut_count] = S;
          g->cut_experts[g->cut_count] = E;
          g->cut_is_step[g->cut_count] = 1;
          ++g->cut_count;
        }
        uint32_t slot_elems = (g->split && I != c->moe_inter) ? c->moe_inter * mi : 0u;
        uint32_t mid = scratch_alloc(g, (uint64_t)S * I * 2);
        EMIT(&b, k1, B(xin, ids, L->fc1.w, fc1_s, fc1_b, mid),
             P(mi, I, K, slot_elems), I / 4u, S, 1, 128);
        EMIT(&b, k2,
             B(mid, ids, wts, L->fc2.w, fc2_s, fc2_b, routed_in),
             P(mi, I, K, slot_elems), mi / 4u, rows, 1, 128);
      }
      uint32_t routed = c->moe_latent ? emit_q4(&b, routed_in, &L->latent_up, rows, 0) : routed_in;
      int fuse_sh = rows <= 8u && L->sh_up.bits == 4u &&
                    (!L->sh_up.group || L->sh_up.group == 64u);
      uint32_t act;
      if (fuse_sh) {
        act = emit_q4_act(&b, h, &L->sh_up, rows, 0, 1);
      } else {
        uint32_t up = emit_q4(&b, h, &L->sh_up, rows, 0);
        act = scratch_alloc(g, (uint64_t)padded * SI * 2);
        EMIT(&b, "nh_relu2", B(up, act), P(rows * SI),
             elementwise_groups(rows * SI), 1, 1, 256);
      }
      mix = routed;
      extra = emit_q4(&b, act, &L->sh_down, rows, 0);
      has_extra = 1;
      ++moe_idx;
    }
    // Residual add fused with the next block's norm (or final norm for decode/verify).
    uint32_t next = x == xa ? xb : xa, hn = h == ha ? hb : ha;
    int last = l + 1 == c->layers;
    int do_norm = !last || (logits && (verify || rows == 1u));
    EMIT(&b, "nh_add_norm",
         B(x, mix, extra, last ? g->norm_f : g->layer[l + 1].norm, next, hn),
         P(H, eps, has_extra, (uint32_t)do_norm), 1, rows, 1, 256);
    x = next;
    h = hn;
  }

  if (verify && !b.failed) {
    // Final norm was fused into the last layer's nh_add_norm (in h).
    qd_scratch_restore(&g->scratch);
    emit_q4(&b, h, &g->head, rows, g->logits);
    uint32_t V = c->vocab;
    EMIT(&b, "vocab_argmax_rows_p1", B(g->logits, g->row_vals, g->row_ids), P(V, 64), 64,
         rows, 1, 256);
    EMIT(&b, "vocab_argmax_rows_p2", B(g->row_vals, g->row_ids, g->row_tokens), P(64), 1,
         rows, 1, 64);
  } else if (logits && !b.failed) {
    qd_scratch_restore(&g->scratch);
    uint32_t normed = h;
    if (rows > 1u) {
      normed = scratch_alloc(g, (uint64_t)H * 2);
      EMIT(&b, "nh_rmsnorm", B(x, g->norm_f, normed), P(H, eps, rows - 1u, 0), 1,
           1, 1, 256);
    }
    emit_q4(&b, normed, &g->head, 1, g->logits);
    uint32_t V = c->vocab, blocks = (V + 255u) / 256u;
    EMIT(&b, "vocab_argmax", B(g->logits, g->dummy, g->winners), P(V, blocks, 0),
         blocks, 1, 1, 256);
    EMIT(&b, "vocab_argmax", B(g->logits, g->winners, g->token), P(blocks, 1, 1),
         1, 1, 1, 256);
  }
  if (b.failed) {
    if (!g->error[0])
      fail(g->error, sizeof g->error, "cannot build the Nemotron-H graph");
    return -1;
  }
  *out_count = b.count;
  return 0;
}

int nh_graph_rollback(nh_graph *g, uint32_t keep, qd_op *ops, uint32_t max_ops,
                      uint32_t *out_count) {
  *out_count = 0;
  g->error[0] = 0;
  g->cut_count = 0;
  const nh_config *c = &g->c;
  if (!keep || keep > NH_VERIFY_ROWS)
    return fail(g->error, sizeof g->error, "cannot roll back to %u rows", keep);
  builder b = {.g = g, .ops = ops, .max = max_ops};
  qd_scratch_reset(&g->scratch);
  uint32_t conv = scratch_alloc(g, (uint64_t)keep * nh_conv_dim(c) * 2);
  uint32_t y = scratch_alloc(g, (uint64_t)keep * nh_d_inner(c) * 2);
  for (uint32_t l = 0; l < c->layers && !b.failed; ++l) {
    const nh_layer *L = &g->layer[l];
    if (c->kind[l] != 'M')
      continue;
    emit_copy(&b, L->conv_save, L->conv_state, conv_elements(c));
    emit_copy(&b, L->ssm_save, L->ssm_state, ssm_elements(c));
    // The verify block's kernels over its first keep rows: the conv output
    // equals conv_out_save, which the selective update reads.
    emit_conv(&b, L, L->proj_save, conv, keep);
    emit_ssm(&b, L, L->conv_out_save, L->proj_save, y, keep);
  }
  if (b.failed) {
    if (!g->error[0])
      fail(g->error, sizeof g->error, "cannot build the Nemotron-H rollback");
    return -1;
  }
  *out_count = b.count;
  return 0;
}

int nh_graph_prime(nh_graph *g, uint32_t chunk, int copies, qd_op *ops, uint32_t max_ops) {
  uint32_t count, rows = chunk < g->capacity ? chunk : g->capacity;
  int st = nh_graph_forward(g, 0, rows, 1, ops, max_ops, &count);
  if (!st && copies) {
    // At the end of the context, where attention splits into the most parts.
    uint32_t width = g->capacity < NH_VERIFY_ROWS ? g->capacity : NH_VERIFY_ROWS;
    st = nh_graph_forward(g, g->capacity - width, width, NH_VERIFY, ops, max_ops, &count);
  }
  return st;
}
