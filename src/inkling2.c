// Inkling-2-Loop architecture adapter (Inkling2LoopForConditionalGeneration).
// Implements qd_inkling2_adapter_ops over the shared Metal 4 runtime
// (stage_device.m), hazard barrier planner (decode_graph.c), and safetensors
// loader (checkpoint.c / checkpoint_bind.c).
#include "inkling2.h"

#include "checkpoint.h"
#include "decode_graph.h"
#include "dspark.h"
#include "verify_width.h"

#include <dispatch/dispatch.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_open(const char *path);
void stage_close(void);
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t count);
uint32_t stage_op_count(void);
int stage_save_range(uint32_t begin, uint32_t end);
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end);
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value);
int stage_replay_saved(uint32_t index);
int stage_encode_slot(uint32_t slot, uint32_t begin, uint32_t end,
                      const uint8_t *barrier);
void stage_discard_slot(uint32_t slot);
int stage_commit_slot(uint32_t slot);
double stage_wait_slot(uint32_t slot);
int stage_slots_busy(void);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);
double stage_warm_residency(void);
int stage_profiling(void);

enum {
  INK_MAX_LAYERS = 32,
  INK_MAX_VISITS = 64,
  INK_MAX_OPS = 4096,
  INK_VARIANTS = 256,
  INK_RING_PAD = 8, // extra slots in sliding ring buffer so R<=8 rollback never overwrites live window
  INK_COPY_TABLE = 1 << 18,
  INK_COPY_LIMIT = 7,
  INK_COPY_MISSES = 2,
  INK_COPY_PAUSE = 8,
  INK_SNAPSHOTS = 4,
  INK_MAX_PARKED = 16,
  INK_PARK_MIN = 1024,
  INK_CANDIDATES = 8192,
};

typedef struct {
  uint32_t w, s, b;
  uint32_t k, n;
} q4_proj;

typedef struct {
  uint32_t down, forget, gain; // BF16 [64, 2*H], [H, 64], [H, 64]
} msg_ctrl;

typedef struct {
  int is_sliding, is_loop, is_boundary, is_mxfp8;
  uint32_t attn_query;  // F32 [H] or [3, H] (0 for layer 0)
  uint32_t mlp_query;   // F32 [H]
  uint32_t input_norm;  // BF16 [H] (sliding)
  uint32_t q_norm, k_norm, v_norm; // BF16 [H] (full)
  uint32_t post_norm;   // BF16 [H]
  q4_proj q_proj, k_proj, v_proj, r_proj, gate_proj, o_proj, sink_proj;
  uint32_t q_scale, rel_scale, rel_proj; // BF16
  // Convolutions:
  uint32_t k_sconv_w, v_sconv_w; // static: [1024,4,1] BF16; dynamic: static_weight [4,1024] BF16
  q4_proj k_sconv_proj, v_sconv_proj; // dynamic weight_proj [32, H]
  uint32_t attn_sconv_w, mlp_sconv_w; // [H, 4, 1] BF16
  // Loop controllers (when is_loop):
  msg_ctrl ctrl[4]; // 0=attn(q), 1=k, 2=v, 3=mlp
  // MoE:
  uint32_t router_w;    // BF16 [E, H]
  uint32_t router_bias; // F32 [E]
  uint32_t gw, gs, gs2; // gate_proj (NVFP4: gs2!=0; MXFP8: gs2==0)
  uint32_t uw, us, us2; // up_proj
  uint32_t dw, ds, ds2; // down_proj
} ink_layer;

typedef struct {
  uint32_t k_cache, v_cache; // sliding: [8, ring_cap, 128] BF16; global: [8, capacity, 128] BF16
  uint32_t conv_k, conv_v, conv_attn, conv_mlp; // FP32 [3, C]
  uint32_t snap_k, snap_v, snap_attn, snap_mlp; // FP32 [8, 3, C] (when batch)
} visit_state;

typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, cap, cursor, saved_cursor;
} scratch_pool;

typedef struct {
  uint64_t key;
  int saved, reuse;
  uint64_t used;
  uint32_t count;
  qd_op *ops;
  uint8_t *plan;
} ink_variant;

typedef struct {
  uint32_t gram, limit, count, cap, misses, pause;
  uint32_t *ids;
  int32_t *latest;
  uint32_t blocks, proposed, accepted;
} ink_copier;

typedef struct {
  uint32_t *ids, len, first;
  uint8_t *conv_data;    // all 48 visits' 4 conv states (3.66 MiB)
  uint8_t *sliding_data; // all sliding visits' KV ring buffers (up to ~161 MiB)
  uint8_t *dspark_local; // optional DSpark local ring KV + last_taps (~8.4 MiB)
  uint16_t *logits;      // last row logits (unpadded_vocab * 2 B)
  int has_logits, valid;
  uint64_t tick;
} ink_snapshot;

typedef struct {
  uint32_t *ids, len;
  uint8_t *conv_data;
  uint8_t *sliding_data;
  uint8_t *global_data;   // 8 global visits' K+V for [0..len)
  uint8_t *dspark_local;  // optional DSpark local ring KV + last_taps
  uint8_t *dspark_global; // optional DSpark global KV for [0..len)
  uint64_t bytes, tick;
  int valid;
} ink_parked;

typedef struct {
  float logit;
  uint32_t id;
} ink_cand;

typedef struct {
  qd_engine_options options;
  qd_weights *backbone;
  int opened, used, failed;
  double bind_s, prewarm_s;
  uint32_t prewarm_variants;

  // Architecture config from config.json:
  uint32_t hidden, layers, vocab_size, unpadded_vocab;
  uint32_t n_heads, n_kv, head_dim, d_rel, rel_extent, window, ring_cap;
  uint32_t n_experts, top_k, inter_size, attn_res_block;
  uint32_t core_start, core_end, num_passes, gate_rank;
  uint32_t log_floor;
  float eps, qk_clip, rel_clip, route_scale, logit_cap;

  // Visit schedule (48 visits):
  uint32_t num_visits;
  uint32_t visit_phys[INK_MAX_VISITS];
  uint32_t visit_pass[INK_MAX_VISITS]; // 0 for pre/pass0/post, 1..num_passes-1 for looped passes

  // Model weights:
  q4_proj embed, lm_head;
  uint32_t embed_norm, final_query, final_norm, message_queries;
  ink_layer layer[INK_MAX_LAYERS];

  // Runtime state & I/O buffers:
  visit_state state[INK_MAX_VISITS];
  uint32_t io_ids, dummy, logits_buf, vocab_token, vocab_winners;
  uint32_t vocab_seen, topk_p1_vals, topk_p1_ids, topk_p1_bad;
  uint32_t topk_vals, topk_ids, topk_meta;
  uint32_t pos;

  // Scratch arena:
  scratch_pool *pools;
  uint32_t pool_count, pool_cap;
  uint64_t scratch_bytes, scratch_limit;

  // Graph ops & variant cache:
  qd_op *ops;
  uint8_t plan[INK_MAX_OPS];
  ink_variant variants[INK_VARIANTS];
  ink_variant *in_flight; // variant currently executing in slot 0 (never evict/patch)
  uint32_t variant_limit, evictions, overlapped;
  uint64_t tick;
  double gpu_seconds;

  // Optional reusable DSpark block-8 speculative drafter:
  qd_dspark *dspark;
  qd_dspark_lm dspark_lm;
  uint32_t ds_max_drafts;
  uint32_t ds_anchor_embed; // [H] BF16 anchor token embedding for DSpark
  uint64_t ds_local_bytes;

  // Copy drafts & sampling:
  ink_copier copy;
  int sampling;
  qd_engine_sampling sample;
  uint8_t *seen;
  ink_cand *cands;
  double *probs;

  // Prefix reuse & parking:
  uint32_t *live, live_len;
  uint64_t conv_bytes, sliding_bytes;
  ink_snapshot snaps[INK_SNAPSHOTS];
  ink_parked parks[INK_MAX_PARKED];
  uint64_t reuse_tick;
  uint32_t *chunks;
  double *chunk_s;

  char error[512];
} ink_engine;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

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

static inline float bf16_to_f32(uint16_t v) {
  union { uint32_t u; float f; } x = {(uint32_t)v << 16};
  return x.f;
}

static uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static inline double sample_u(uint64_t seed, uint32_t idx, uint32_t tag) {
  return (double)(mix64(seed ^ mix64(((uint64_t)idx << 3) | tag)) >> 11) *
         0x1.0p-53;
}

// ---- Weight lookup ---------------------------------------------------------

typedef struct {
  const char *name;
  uint32_t handle;
  uint64_t bytes;
} w_entry;

static int cmp_w(const void *a, const void *b) {
  return strcmp(((const w_entry *)a)->name, ((const w_entry *)b)->name);
}

static int find_w(const w_entry *tbl, uint32_t n, const char *name,
                  uint32_t *handle) {
  w_entry key = {.name = name};
  const w_entry *f = bsearch(&key, tbl, n, sizeof *tbl, cmp_w);
  if (!f)
    return -1;
  *handle = f->handle;
  return 0;
}

static int need_w(ink_engine *e, const w_entry *tbl, uint32_t n,
                  uint32_t *out, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (find_w(tbl, n, name, out))
    return fail(e->error, sizeof e->error, "missing Inkling2 tensor %s", name);
  return 0;
}

static int need_q4(ink_engine *e, const w_entry *tbl, uint32_t n, q4_proj *p,
                   uint32_t k, uint32_t out_n, const char *stem_fmt, ...) {
  char stem[224];
  va_list ap;
  va_start(ap, stem_fmt);
  vsnprintf(stem, sizeof stem, stem_fmt, ap);
  va_end(ap);
  p->k = k;
  p->n = out_n;
  return need_w(e, tbl, n, &p->w, "%s.weight", stem) ||
         need_w(e, tbl, n, &p->s, "%s.scales", stem) ||
         need_w(e, tbl, n, &p->b, "%s.biases", stem);
}

// ---- Scratch pool ----------------------------------------------------------

static void scratch_reset_cursors(ink_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].cursor = e->pools[i].saved_cursor = 0;
}

static uint32_t scratch_alloc(ink_engine *e, uint64_t bytes) {
  if (bytes < 64)
    bytes = 64;
  bytes = (bytes + 63u) & ~63ull;
  for (uint32_t i = 0; i < e->pool_count; ++i) {
    if (e->pools[i].size == bytes) {
      scratch_pool *p = &e->pools[i];
      if (p->cursor < p->count)
        return p->handles[p->cursor++];
      if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
        fail(e->error, sizeof e->error, "scratch limit exceeded");
        return 0;
      }
      int h = stage_buffer(bytes);
      if (h < 0) {
        fail(e->error, sizeof e->error, "cannot allocate scratch buffer");
        return 0;
      }
      if (p->count == p->cap) {
        uint32_t nc = p->cap ? p->cap * 2 : 4;
        uint32_t *nh = realloc(p->handles, nc * sizeof *nh);
        if (!nh) {
          fail(e->error, sizeof e->error, "out of memory");
          return 0;
        }
        p->handles = nh;
        p->cap = nc;
      }
      p->handles[p->count++] = (uint32_t)h;
      p->cursor = p->count;
      e->scratch_bytes += bytes;
      return (uint32_t)h;
    }
  }
  if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
    fail(e->error, sizeof e->error, "scratch limit exceeded");
    return 0;
  }
  if (e->pool_count == e->pool_cap) {
    uint32_t nc = e->pool_cap ? e->pool_cap * 2 : 32;
    scratch_pool *np = realloc(e->pools, nc * sizeof *np);
    if (!np) {
      fail(e->error, sizeof e->error, "out of memory");
      return 0;
    }
    e->pools = np;
    e->pool_cap = nc;
  }
  int h = stage_buffer(bytes);
  if (h < 0) {
    fail(e->error, sizeof e->error, "cannot allocate scratch buffer");
    return 0;
  }
  uint32_t *handles = malloc(4 * sizeof *handles);
  if (!handles) {
    fail(e->error, sizeof e->error, "out of memory");
    return 0;
  }
  handles[0] = (uint32_t)h;
  e->pools[e->pool_count++] =
      (scratch_pool){.size = bytes, .handles = handles, .count = 1, .cap = 4, .cursor = 1};
  e->scratch_bytes += bytes;
  return (uint32_t)h;
}

static uint32_t alloc_zero_buf(ink_engine *e, size_t bytes) {
  int h = stage_buffer(bytes);
  if (h < 0) {
    fail(e->error, sizeof e->error, "cannot allocate Metal state buffer (%zu B)", bytes);
    return 0;
  }
  void *p = stage_data((unsigned)h);
  if (p)
    memset(p, 0, bytes);
  return (uint32_t)h;
}

// ---- Graph op recording helpers --------------------------------------------

typedef struct {
  ink_engine *e;
  qd_op *ops;
  uint32_t count, max;
  int failed;
} builder;

static void emit_op(builder *b, const char *kernel, const uint32_t *bufs,
                    uint8_t nbuf, const uint32_t *params, uint32_t nparam,
                    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (b->failed)
    return;
  if (b->count >= b->max) {
    fail(b->e->error, sizeof b->e->error, "Inkling2 graph exceeded %u ops", b->max);
    b->failed = 1;
    return;
  }
  qd_op *o = &b->ops[b->count++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = nbuf;
  memcpy(o->buffers, bufs, nbuf * sizeof(uint32_t));
  if (params && nparam)
    memcpy(o->params, params, nparam * sizeof(uint32_t));
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define P(...) ((const uint32_t[]){__VA_ARGS__})
#define NB(...) ((uint8_t)(sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t)))
#define NP(...) ((uint32_t)(sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t)))
#define EMIT(b, k, bufs, params, gx, gy, gz, w)                                \
  emit_op((b), (k), bufs, (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params,  \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static inline uint32_t kv_row_bytes(const ink_engine *e) {
  return e->options.kv_cache_q4 ? ((e->head_dim >> 1) + (e->head_dim >> 3))
                                : (e->head_dim * 2u);
}

static uint32_t tile_rows(uint32_t rows) {
  return rows <= 8 ? rows : ((rows + 31u) & ~31u);
}

static uint32_t emit_q4(builder *b, uint32_t x, const q4_proj *pr,
                        uint32_t rows, float softcap, uint32_t dst) {
  ink_engine *e = b->e;
  uint32_t padded = tile_rows(rows);
  uint32_t y = dst ? dst : scratch_alloc(e, (uint64_t)padded * pr->n * 2);
  if (!y) {
    b->failed = 1;
    return 0;
  }
  if (rows <= 8) {
    if (pr->n > 8192u && pr->k % 64u == 0) {
      // Coalesced 4-SG exact-code NAX Q4 GEMM for wide vocab projections
      // (lm_head: 6251 TGs, identical reduction across R=1..8 -> bit-exact + 10x faster!).
      EMIT(b, "quant_affine_q4_nax", B(x, pr->w, pr->s, pr->b, y),
           P(pr->k, pr->n, rows, f32_bits(softcap)), (pr->n + 31u) / 32u, 1, 1,
           128);
    } else {
      static const char *const ksmall[9] = {
          [1] = "quant_affine_q4_r1", [2] = "quant_affine_q4_r2",
          [3] = "quant_affine_q4_r3", [4] = "quant_affine_q4_r4",
          [5] = "quant_affine_q4_r5", [6] = "quant_affine_q4_r6",
          [7] = "quant_affine_q4_r7", [8] = "quant_affine_q4_r8"};
      EMIT(b, ksmall[rows], B(x, pr->w, pr->s, pr->b, y),
           P(pr->k, pr->n, f32_bits(softcap)), (pr->n + 3u) / 4u, 1, 1, 64);
    }
  } else if (softcap == 0.0f && pr->n % 64 == 0 && pr->k % 64 == 0) {
    // M5 Max NAX 64x64 tensor-core Q4 GEMM reused from src/staged.metal!
    EMIT(b, "affine_staged_q4",
         B(x, pr->w, pr->s, pr->b, y, e->dummy, e->dummy),
         P(pr->k, pr->n, padded, 64, 0, 1), pr->n / 64u, (padded + 63u) / 64u, 1,
         128);
  } else {
    // Small-N projections (sink_proj N=24, weight_proj N=32) reused from stages.metal!
    EMIT(b, "affine_short_batch", B(x, pr->w, pr->s, pr->b, y),
         P(pr->k, pr->n, 4, 64, rows), (pr->n + 3u) / 4u, (rows + 3u) / 4u, 1,
         32);
  }
  return y;
}

// dspark_flags: bit0=capture taps, bit1=commit immediately (prefill), bit2=skip local layers.
static int build_forward(ink_engine *e, uint32_t start_pos, uint32_t rows,
                         int logits_mode, int capture_snap, int dspark_flags,
                         qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  e->error[0] = 0;
  builder b = {.e = e, .ops = ops, .max = max_ops};
  uint32_t H = e->hidden, padded = tile_rows(rows);
  uint32_t eps_u = f32_bits(e->eps);
  uint32_t qk_u = f32_bits(e->qk_clip);
  uint32_t rel_u = f32_bits(e->rel_clip);
  uint32_t rscale_u = f32_bits(e->route_scale);
  int cap_ds = e->dspark && (dspark_flags & 1);
  uint32_t ds_ntaps = cap_ds ? qd_dspark_num_taps(e->dspark) : 0;
  const uint32_t *ds_taps = cap_ds ? qd_dspark_tap_ids(e->dspark) : NULL;

  // Persistent across the 48 visits (allocated first, before per-visit scratch reset).
  scratch_reset_cursors(e);
  uint32_t x_a = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t x_b = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t blocks = scratch_alloc(e, (uint64_t)4u * padded * H * 2);
  uint32_t prelude = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t prev_blk = scratch_alloc(e, (uint64_t)padded * H * 2); // h_12^(prev)
  uint32_t prev_hid = scratch_alloc(e, (uint64_t)padded * H * 2); // h_18^(prev)
  // Remember pool cursors after persistent buffers so per-visit scratch is reused!
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].saved_cursor = e->pools[i].cursor;

  if (!x_a || !x_b || !blocks || !prelude || !prev_blk || !prev_hid)
    return -1;

  // 1. Embedding + embed_norm -> x_a
  uint32_t cur_x = x_a;
  EMIT(&b, "ink_embed_q4_norm",
       B(e->io_ids, e->embed.w, e->embed.s, e->embed.b, e->embed_norm, cur_x),
       P(H, 64, eps_u), 1, rows, 1, 256);

  uint32_t n_blocks = 0;
  int has_prev = 0;

  for (uint32_t v = 0; v < e->num_visits && !b.failed; ++v) {
    // Reclaim per-visit scratch.
    for (uint32_t i = 0; i < e->pool_count; ++i)
      e->pools[i].cursor = e->pools[i].saved_cursor;

    uint32_t lidx = e->visit_phys[v];
    uint32_t pass = e->visit_pass[v];
    const ink_layer *l = &e->layer[lidx];
    const visit_state *st = &e->state[v];

    // Loop boundary bookkeeping at core_start (layer 6):
    if (lidx == e->core_start) {
      if (pass == 0) {
        // Save prelude hidden_states (h_6) for pass 1 & 2 resets.
        EMIT(&b, "ink_copy_bf16", B(cur_x, prelude), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
      } else {
        // Save [h_12^(prev), h_18^(prev)] for message attention, reset to prelude!
        EMIT(&b, "ink_copy_bf16", B(blocks, prev_blk),
             P(H, rows, 0, 2u * padded), (rows * H + 255u) / 256u, 1, 1, 256);
        EMIT(&b, "ink_copy_bf16", B(cur_x, prev_hid), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
        EMIT(&b, "ink_copy_bf16", B(prelude, cur_x), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
        n_blocks = 1; // blocks[0] = h_0 is untouched
        has_prev = 1;
      }
    }

    // DSpark taps the partial block entering visit `v` (after loop reset).
    if (cap_ds) {
      for (uint32_t t = 0; t < ds_ntaps && !b.failed; ++t) {
        if (ds_taps[t] == v &&
            qd_dspark_emit_capture(e->dspark, cur_x, rows, t, b.ops, &b.count,
                                   b.max)) {
          fail(e->error, sizeof e->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
    }

    int use_msg = has_prev && l->is_loop;
    uint32_t messages = 0;
    if (use_msg) {
      messages = scratch_alloc(e, (uint64_t)4u * rows * H * 4);
      uint32_t q_off = (lidx - e->core_start) * 4u * H;
      // prev_blk (1 block, stride=padded) + prev_hid (BF16 partial) -> 4 FP32 messages
      EMIT(&b, "ink_attn_res",
           B(prev_blk, prev_hid, e->message_queries, messages),
           P(H, 1, 4, rows, padded, q_off, 0, 0), 1, rows, 1, 256);
    }

    // --- Attention input (BlockAttentionResidual + optional MessageGate + RMSNorm) ---
    uint32_t q_in, k_in, v_in;
    if (lidx == 0) {
      q_in = scratch_alloc(e, (uint64_t)padded * H * 2);
      EMIT(&b, "ink_rmsnorm", B(cur_x, l->input_norm, q_in), P(H, eps_u, 0, 0),
           1, rows, 1, 256);
      k_in = v_in = q_in;
    } else if (l->is_sliding && !use_msg) {
      q_in = scratch_alloc(e, (uint64_t)padded * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, l->attn_query, l->input_norm, q_in),
           P(H, n_blocks, rows, padded, 0, eps_u, 0), 1, rows, 1, 256);
      k_in = v_in = q_in;
    } else {
      uint32_t n_q = l->is_sliding ? 1u : 3u;
      uint32_t mixed = scratch_alloc(e, (uint64_t)n_q * rows * H * 4);
      EMIT(&b, "ink_attn_res", B(blocks, cur_x, l->attn_query, mixed),
           P(H, n_blocks, n_q, rows, padded, 0, 0, 0), 1, rows, 1, 256);
      q_in = scratch_alloc(e, (uint64_t)padded * H * 2);
      k_in = scratch_alloc(e, (uint64_t)padded * H * 2);
      v_in = scratch_alloc(e, (uint64_t)padded * H * 2);
      uint32_t norms[3] = {
          l->is_sliding ? l->input_norm : l->q_norm,
          l->is_sliding ? l->input_norm : l->k_norm,
          l->is_sliding ? l->input_norm : l->v_norm,
      };
      uint32_t outs[3] = {q_in, k_in, v_in};
      if (use_msg) {
        uint32_t msg_h[3], msg_y[3];
        for (uint32_t s = 0; s < 3; ++s) {
          msg_h[s] = scratch_alloc(e, (uint64_t)rows * e->gate_rank * 4);
          msg_y[s] = scratch_alloc(e, (uint64_t)rows * H * 4);
        }
        // Emit all 3 down projections together (parallel across 48 TGs!),
        // then all 3 apply projections together (54 TGs!), then all 3 norms!
        for (uint32_t s = 0; s < 3; ++s) {
          uint32_t x_off = l->is_sliding ? 0u : s * rows;
          EMIT(&b, "ink_msg_down",
               B(mixed, messages, l->ctrl[s].down, msg_h[s]),
               P(H, e->gate_rank, x_off, s * rows, eps_u), e->gate_rank / 4u,
               rows, 1, 128);
        }
        for (uint32_t s = 0; s < 3; ++s) {
          uint32_t x_off = l->is_sliding ? 0u : s * rows;
          EMIT(&b, "ink_msg_apply_norm",
               B(mixed, messages, msg_h[s], l->ctrl[s].forget, l->ctrl[s].gain,
                 msg_y[s]),
               P(H, e->gate_rank, x_off, s * rows), (H + 127u) / 128u, rows, 1,
               128);
        }
        for (uint32_t s = 0; s < 3; ++s)
          EMIT(&b, "ink_rmsnorm", B(msg_y[s], norms[s], outs[s]),
               P(H, eps_u, 1, 0), 1, rows, 1, 256);
      } else {
        for (uint32_t s = 0; s < 3; ++s)
          EMIT(&b, "ink_rmsnorm", B(mixed, norms[s], outs[s]),
               P(H, eps_u, 1, s * rows), 1, rows, 1, 256);
      }
    }

    // --- Self-Attention projections + k/v sconv + head prep + attention + o_proj ---
    uint32_t q_buf = emit_q4(&b, q_in, &l->q_proj, rows, 0.0f, 0);
    uint32_t k_raw = emit_q4(&b, k_in, &l->k_proj, rows, 0.0f, 0);
    uint32_t v_raw = emit_q4(&b, v_in, &l->v_proj, rows, 0.0f, 0);
    uint32_t r_buf = emit_q4(&b, q_in, &l->r_proj, rows, 0.0f, 0);
    uint32_t gate_buf = emit_q4(&b, q_in, &l->gate_proj, rows, 0.0f, 0);
    uint32_t sink_buf = emit_q4(&b, q_in, &l->sink_proj, rows, 0.0f, 0);

    uint32_t kv_c = e->n_kv * e->head_dim; // 1024
    uint32_t k_conv = scratch_alloc(e, (uint64_t)padded * kv_c * 2);
    uint32_t v_conv = scratch_alloc(e, (uint64_t)padded * kv_c * 2);
    uint32_t snap_k = capture_snap ? st->snap_k : e->dummy;
    uint32_t snap_v = capture_snap ? st->snap_v : e->dummy;

    if (l->is_sliding) {
      uint32_t fl = capture_snap ? 8u : 0u;
      EMIT(&b, "ink_sconv_static",
           B(k_raw, l->k_sconv_w, st->conv_k, k_conv, e->dummy, snap_k),
           P(kv_c, rows, fl), (kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_static",
           B(v_raw, l->v_sconv_w, st->conv_v, v_conv, e->dummy, snap_v),
           P(kv_c, rows, fl), (kv_c + 255u) / 256u, 1, 1, 256);
    } else {
      uint32_t kd_w = emit_q4(&b, k_in, &l->k_sconv_proj, rows, 0.0f, 0);
      uint32_t vd_w = emit_q4(&b, v_in, &l->v_sconv_proj, rows, 0.0f, 0);
      EMIT(&b, "ink_sconv_dynamic",
           B(k_raw, l->k_sconv_w, kd_w, st->conv_k, k_conv, snap_k),
           P(kv_c, e->n_kv, rows, (uint32_t)capture_snap), (kv_c + 255u) / 256u,
           1, 1, 256);
      EMIT(&b, "ink_sconv_dynamic",
           B(v_raw, l->v_sconv_w, vd_w, st->conv_v, v_conv, snap_v),
           P(kv_c, e->n_kv, rows, (uint32_t)capture_snap), (kv_c + 255u) / 256u,
           1, 1, 256);
    }

    uint32_t kv_cap = l->is_sliding ? e->ring_cap : e->options.capacity;
    uint32_t log_sc = (!l->is_sliding && e->log_floor > 0) ? 1u : 0u;
    EMIT(&b,
         e->options.kv_cache_q4 ? "ink_prepare_heads_append_q4"
                                : "ink_prepare_heads_append",
         B(q_buf, k_conv, v_conv, r_buf, l->q_scale, l->rel_scale, st->k_cache,
           st->v_cache),
         P(start_pos, kv_cap, (uint32_t)l->is_sliding, log_sc, qk_u, rel_u,
           eps_u, e->log_floor),
         64, rows, 1, 32);

    uint32_t attn_out = scratch_alloc(e, (uint64_t)padded * (e->n_heads * e->head_dim) * 2);
    uint32_t scale_u = f32_bits(1.0f / sqrtf((float)e->head_dim));
    uint32_t window = l->is_sliding ? e->window : 0u;
    if (rows > 8) {
      // Shared M5 Max NAX FlashAttention-2 prefill (global & sliding, BF16 & NVFP4).
      EMIT(&b,
           e->options.kv_cache_q4 ? "kv_flash_prefill_d128_rel_sink_gate_q4"
                                  : "kv_flash_prefill_d128_rel_sink_gate_bf16",
           B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
             gate_buf, attn_out),
           P(start_pos, rows, kv_cap, e->n_heads, e->n_kv, window,
             e->rel_extent, scale_u),
           e->n_heads, (rows + 63u) / 64u, 1, 128);
    } else {
      // Short context (<= 256 keys) uses fused single-part multirow gate-output
      // kernel (24 TGs even for R=1, eliminating 48 reduce dispatches & barriers).
      uint32_t tot = start_pos + rows;
      uint32_t row_tiles = (rows + 3u) / 4u;
      if (tot <= 256u) {
        EMIT(&b,
             e->options.kv_cache_q4
                 ? "kv_decode_multirow_d128_rel_sink_gate_q4"
                 : "kv_decode_multirow_d128_rel_sink_gate_bf16",
             B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
               gate_buf, attn_out),
             P(start_pos, kv_cap, 1u, e->n_heads | (rows << 16), e->n_kv,
               window, e->rel_extent, scale_u),
             e->n_heads, row_tiles, 1, 128);
      } else {
        // GQA-fused split-K decode (0 stack spills, 3x GQA register reuse, L2
        // sharing across rows via grid=(n_kv, rows, parts), AND bit-exact
        // per-row reduction order across R=1..8!).
        uint32_t parts = l->is_sliding ? 8u
                         : (tot < 512u    ? 8u
                            : tot < 4096u ? 16u
                            : tot < 16384u ? 32u
                                           : 64u);
        uint32_t part_buf =
            scratch_alloc(e, (uint64_t)rows * e->n_heads * parts * 130u * 4u);
        EMIT(&b,
             e->options.kv_cache_q4 ? "kv_decode_gqa3_d128_rel_sink_q4"
                                    : "kv_decode_gqa3_d128_rel_sink_bf16",
             B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
               part_buf),
             P(start_pos, kv_cap, parts, e->n_heads, e->n_kv, window,
               e->rel_extent, scale_u),
             e->n_kv, rows, parts, 128);
        EMIT(&b, "kv_decode_reduce_gate_d128",
             B(part_buf, gate_buf, attn_out), P(parts, e->n_heads), e->n_heads,
             rows, 1, 128);
      }
    }

    uint32_t o_out = emit_q4(&b, attn_out, &l->o_proj, rows, 0.0f, 0);

    // Post-attention sconv -> FP32 residual!
    // If is_block_boundary: residual = attn_sconv(o_out) (no add of cur_x), and cur_x -> blocks[n_blocks++].
    // Else: residual = attn_sconv(o_out) + cur_x.
    uint32_t residual = scratch_alloc(e, (uint64_t)rows * H * 4);
    uint32_t attn_fl = 2u | (capture_snap ? 8u : 0u) | (l->is_boundary ? 0u : 1u);
    uint32_t snap_a = capture_snap ? st->snap_attn : e->dummy;
    EMIT(&b, "ink_sconv_static",
         B(o_out, l->attn_sconv_w, st->conv_attn, residual, cur_x, snap_a),
         P(H, rows, attn_fl), (H + 255u) / 256u, 1, 1, 256);

    if (l->is_boundary) {
      EMIT(&b, "ink_copy_bf16", B(cur_x, blocks),
           P(H, rows, n_blocks * padded, 0), (rows * H + 255u) / 256u, 1, 1,
           256);
      ++n_blocks;
    }

    // --- MLP input (BlockAttentionResidual + optional MessageGate + RMSNorm) ---
    uint32_t mlp_in = scratch_alloc(e, (uint64_t)padded * H * 2);
    if (use_msg) {
      uint32_t mlp_mix = scratch_alloc(e, (uint64_t)rows * H * 4);
      EMIT(&b, "ink_attn_res", B(blocks, residual, l->mlp_query, mlp_mix),
           P(H, n_blocks, 1, rows, padded, 0, 0, 1u), 1, rows, 1, 256);
      uint32_t msg_h = scratch_alloc(e, (uint64_t)rows * e->gate_rank * 4);
      uint32_t msg_y = scratch_alloc(e, (uint64_t)rows * H * 4);
      EMIT(&b, "ink_msg_down",
           B(mlp_mix, messages, l->ctrl[3].down, msg_h),
           P(H, e->gate_rank, 0, 3u * rows, eps_u), e->gate_rank / 4u, rows, 1,
           128);
      EMIT(&b, "ink_msg_apply_norm",
           B(mlp_mix, messages, msg_h, l->ctrl[3].forget, l->ctrl[3].gain,
             msg_y),
           P(H, e->gate_rank, 0, 3u * rows), (H + 127u) / 128u, rows, 1, 128);
      EMIT(&b, "ink_rmsnorm", B(msg_y, l->post_norm, mlp_in),
           P(H, eps_u, 1, 0), 1, rows, 1, 256);
    } else {
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, residual, l->mlp_query, l->post_norm, mlp_in),
           P(H, n_blocks, rows, padded, 1u, eps_u, 0), 1, rows, 1, 256);
    }

    // --- Sparse MoE (FP32 sigmoid+bias top-8 router + NVFP4 / MXFP8 experts) ---
    uint32_t r_logits = scratch_alloc(e, (uint64_t)rows * e->n_experts * 4);
    uint32_t tk_ids = scratch_alloc(e, (uint64_t)rows * e->top_k * 4);
    uint32_t tk_wts = scratch_alloc(e, (uint64_t)rows * e->top_k * 4);
    EMIT(&b, "ink_moe_route_logits", B(mlp_in, l->router_w, r_logits),
         P(H, e->n_experts), e->n_experts / 4u, rows, 1, 128);
    EMIT(&b, "ink_moe_route_topk", B(r_logits, l->router_bias, tk_ids, tk_wts),
         P(e->n_experts, e->top_k, rscale_u), 1, rows, 1, 128);

    uint32_t mid = scratch_alloc(e, (uint64_t)rows * e->top_k * e->inter_size * 2);
    uint32_t moe_out = scratch_alloc(e, (uint64_t)padded * H * 2);
    if (rows == 1u) {
      // Shared parallel 8-expert 0%-idle-lane single-token MoE (16-lane NVFP4
      // GLU, 8-lane NVFP4 down & MXFP8; 36 KiB slot_out stays L2-resident!).
      uint32_t slot_out = scratch_alloc(e, (uint64_t)e->top_k * H * 2u);
      if (!l->is_mxfp8) {
        EMIT(&b, "quant_moe_nvfp4_glu_r1",
             B(mlp_in, tk_ids, l->gw, l->gs, l->gs2, l->uw, l->us, l->us2, mid),
             P(H, e->inter_size, e->top_k, 1u), (e->inter_size + 7u) / 8u,
             e->top_k, 1, 128);
        EMIT(&b, "quant_moe_nvfp4_down_r1",
             B(mid, tk_ids, l->dw, l->ds, l->ds2, slot_out),
             P(H, e->inter_size, e->top_k), (H + 15u) / 16u, e->top_k, 1, 128);
      } else {
        EMIT(&b, "quant_moe_mxfp8_glu_r1",
             B(mlp_in, tk_ids, l->gw, l->gs, l->uw, l->us, mid),
             P(H, e->inter_size, e->top_k, 1u), (e->inter_size + 15u) / 16u,
             e->top_k, 1, 128);
        EMIT(&b, "quant_moe_mxfp8_down_r1",
             B(mid, tk_ids, l->dw, l->ds, slot_out),
             P(H, e->inter_size, e->top_k), (H + 15u) / 16u, e->top_k, 1, 128);
      }
      EMIT(&b, "ink_moe_combine_slots", B(slot_out, tk_wts, moe_out),
           P(H, 1u, e->top_k), ((H >> 2) + 255u) / 256u, 1, 1, 256);
    } else if (rows <= 8u) {
      // Compact active-expert 0%-idle-lane small-batch (R=2..8 verify) MoE:
      // grid.y = min(E, rows*top_k) eliminates 50-85% empty expert TGs!
      uint32_t total_slots = rows * e->top_k;
      uint32_t cap_act = total_slots < e->n_experts ? total_slots : e->n_experts;
      uint32_t offsets = scratch_alloc(e, (e->n_experts + 1u) * 4u);
      uint32_t sorted = scratch_alloc(e, (uint64_t)total_slots * 4u);
      uint32_t active = scratch_alloc(e, (uint64_t)cap_act * 4u);
      uint32_t slot_out = scratch_alloc(e, (uint64_t)total_slots * H * 2u);
      EMIT(&b, "ink_moe_group_sort", B(tk_ids, offsets, sorted, active),
           P(total_slots, e->n_experts, cap_act), 1, 1, 1, 128);
      if (!l->is_mxfp8) {
        EMIT(&b, "quant_moe_nvfp4_glu_grouped_small",
             B(mlp_in, offsets, sorted, active, l->gw, l->gs, l->gs2, l->uw,
               l->us, l->us2, mid),
             P(H, e->inter_size, e->top_k, 1u, e->n_experts),
             (e->inter_size + 7u) / 8u, cap_act, 1, 128);
        EMIT(&b, "quant_moe_nvfp4_down_grouped_small",
             B(mid, offsets, sorted, active, l->dw, l->ds, l->ds2, slot_out),
             P(H, e->inter_size, e->n_experts), (H + 15u) / 16u, cap_act, 1,
             128);
      } else {
        EMIT(&b, "quant_moe_mxfp8_glu_grouped_small",
             B(mlp_in, offsets, sorted, active, l->gw, l->gs, l->uw, l->us, mid),
             P(H, e->inter_size, e->top_k, 1u, e->n_experts),
             (e->inter_size + 15u) / 16u, cap_act, 1, 128);
        EMIT(&b, "quant_moe_mxfp8_down_grouped_small",
             B(mid, offsets, sorted, active, l->dw, l->ds, slot_out),
             P(H, e->inter_size, e->n_experts), (H + 15u) / 16u, cap_act, 1,
             128);
      }
      EMIT(&b, "ink_moe_combine_slots", B(slot_out, tk_wts, moe_out),
           P(H, rows, e->top_k), (rows * (H >> 2) + 255u) / 256u, 1, 1, 256);
    } else {
      // Grouped expert prefill (bucket-sort by expert, NAX 16x32x16!).
      uint32_t offsets = scratch_alloc(e, (e->n_experts + 1u) * 4u);
      uint32_t sorted = scratch_alloc(e, (uint64_t)rows * e->top_k * 4u);
      uint32_t slot_out = scratch_alloc(e, (uint64_t)rows * e->top_k * H * 2u);
      EMIT(&b, "ink_moe_group_sort", B(tk_ids, offsets, sorted, e->dummy),
           P(rows * e->top_k, e->n_experts, 0), 1, 1, 1, 128);
      if (!l->is_mxfp8) {
        EMIT(&b, "ink_moe_nvfp4_glu_grouped",
             B(mlp_in, offsets, sorted, l->gw, l->gs, l->gs2, l->uw, l->us,
               l->us2, mid),
             P(H, e->inter_size, e->top_k), e->inter_size / 32u, e->n_experts, 1,
             128);
        EMIT(&b, "ink_moe_nvfp4_down_grouped",
             B(mid, offsets, sorted, l->dw, l->ds, l->ds2, slot_out),
             P(H, e->inter_size), H / 32u, e->n_experts, 1, 128);
      } else {
        EMIT(&b, "ink_moe_mxfp8_glu_grouped",
             B(mlp_in, offsets, sorted, l->gw, l->gs, l->uw, l->us, mid),
             P(H, e->inter_size, e->top_k), e->inter_size / 32u, e->n_experts, 1,
             128);
        EMIT(&b, "ink_moe_mxfp8_down_grouped",
             B(mid, offsets, sorted, l->dw, l->ds, slot_out),
             P(H, e->inter_size), H / 32u, e->n_experts, 1, 128);
      }
      EMIT(&b, "ink_moe_combine_slots", B(slot_out, tk_wts, moe_out),
           P(H, rows, e->top_k), (rows * (H >> 2) + 255u) / 256u, 1, 1, 256);
    }

    // Post-MLP sconv + add FP32 residual -> BF16 next_x!
    uint32_t next_x = (cur_x == x_a) ? x_b : x_a;
    uint32_t mlp_fl = 1u | 4u | (capture_snap ? 8u : 0u); // add FP32 residual, BF16 out
    uint32_t snap_m = capture_snap ? st->snap_mlp : e->dummy;
    EMIT(&b, "ink_sconv_static",
         B(moe_out, l->mlp_sconv_w, st->conv_mlp, next_x, residual, snap_m),
         P(H, rows, mlp_fl), (H + 255u) / 256u, 1, 1, 256);
    cur_x = next_x;
  }

  // Final BlockAttentionResidual + final RMSNorm (fused!) + optional DSpark tap 48 & commit + LM head
  if ((logits_mode || cap_ds) && !b.failed) {
    for (uint32_t i = 0; i < e->pool_count; ++i)
      e->pools[i].cursor = e->pools[i].saved_cursor;

    uint32_t lm_in = 0;
    uint32_t lrows = logits_mode == 1 ? 1u : rows;
    if (cap_ds) {
      uint32_t normed_all = scratch_alloc(e, (uint64_t)rows * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, e->final_query, e->final_norm, normed_all),
           P(H, n_blocks, rows, padded, 0, eps_u, 0), 1, rows, 1, 256);
      for (uint32_t t = 0; t < ds_ntaps && !b.failed; ++t) {
        if (ds_taps[t] == e->num_visits &&
            qd_dspark_emit_capture(e->dspark, normed_all, rows, t, b.ops,
                                   &b.count, b.max)) {
          fail(e->error, sizeof e->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
      if (!b.failed && (dspark_flags & 2)) {
        if (qd_dspark_emit_commit(e->dspark, start_pos, rows, 0,
                                  (dspark_flags & 4) != 0, b.ops, &b.count,
                                  b.max)) {
          fail(e->error, sizeof e->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
      if (logits_mode == 1) {
        if (rows == 1u) {
          lm_in = normed_all;
        } else {
          lm_in = scratch_alloc(e, (uint64_t)H * 2);
          EMIT(&b, "ink_copy_bf16", B(normed_all, lm_in),
               P(H, 1, 0, rows - 1u), (H + 255u) / 256u, 1, 1, 256);
        }
      } else if (logits_mode == 2) {
        lm_in = normed_all;
      }
    } else if (logits_mode) {
      uint32_t row_off = logits_mode == 1 ? rows - 1u : 0u;
      lm_in = scratch_alloc(e, (uint64_t)lrows * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, e->final_query, e->final_norm, lm_in),
           P(H, n_blocks, rows, padded, 0, eps_u, row_off), 1, lrows, 1, 256);
    }

    if (logits_mode && !b.failed) {
      emit_q4(&b, lm_in, &e->lm_head, lrows, e->logit_cap, e->logits_buf);

      uint32_t V = e->unpadded_vocab;
      if (logits_mode == 1) {
        uint32_t blk = (V + 255u) / 256u;
        EMIT(&b, "vocab_argmax", B(e->logits_buf, e->dummy, e->vocab_winners),
             P(V, blk, 0), blk, 1, 1, 256);
        EMIT(&b, "vocab_argmax",
             B(e->logits_buf, e->vocab_winners, e->vocab_token), P(blk, 1, 1),
             1, 1, 1, 256);
      } else if (e->sampling) {
        uint32_t apply_seen = e->sample.presence > 0.f ? 1u : 0u;
        uint32_t pres_bits = apply_seen ? f32_bits(e->sample.presence) : 0u;
        EMIT(&b, "vocab_topk_pass1",
             B(e->logits_buf, e->vocab_seen, e->topk_p1_vals, e->topk_p1_ids,
               e->topk_p1_bad),
             P(V, 64, pres_bits, apply_seen), 64, lrows, 1, 256);
        EMIT(&b, "vocab_topk_pass2",
             B(e->topk_p1_vals, e->topk_p1_ids, e->topk_p1_bad, e->topk_vals,
               e->topk_ids, e->topk_meta),
             P(64, apply_seen), 1, lrows, 1, 256);
      } else {
        EMIT(&b, "vocab_argmax_rows_p1",
             B(e->logits_buf, e->topk_p1_vals, e->topk_p1_ids), P(V, 64), 64,
             lrows, 1, 256);
        EMIT(&b, "vocab_argmax_rows_p2",
             B(e->topk_p1_vals, e->topk_p1_ids, e->topk_meta), P(64), 1, lrows,
             1, 64);
      }
    }
  }

  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

static int build_restore(ink_engine *e, uint32_t keep, qd_op *ops,
                         uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  builder b = {.e = e, .ops = ops, .max = max_ops};
  uint32_t kv_c = e->n_kv * e->head_dim, H = e->hidden;
  for (uint32_t v = 0; v < e->num_visits && !b.failed; ++v) {
    const visit_state *st = &e->state[v];
    EMIT(&b, "ink_sconv_restore", B(st->snap_k, st->conv_k), P(kv_c, keep),
         (3u * kv_c + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_v, st->conv_v), P(kv_c, keep),
         (3u * kv_c + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_attn, st->conv_attn), P(H, keep),
         (3u * H + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_mlp, st->conv_mlp), P(H, keep),
         (3u * H + 255u) / 256u, 1, 1, 256);
  }
  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

typedef struct {
  uint32_t restore_keep; // >0 if target conv state needs restore from snap[restore_keep - 1]
  uint32_t commit_pos;   // start position of accepted rows to commit into DSpark KV
  uint32_t commit_rows;  // number of accepted rows (keep + 1) to commit into DSpark KV
} ds_owed;

static int build_dspark_block(ink_engine *e, const ds_owed *owed,
                              uint32_t prefix_len, uint32_t draft_count,
                              const qd_dspark_sample *samp, qd_op *ops,
                              uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  builder b = {.e = e, .ops = ops, .max = max_ops};
  uint32_t kv_c = e->n_kv * e->head_dim, H = e->hidden;
  if (owed->restore_keep) {
    for (uint32_t v = 0; v < e->num_visits && !b.failed; ++v) {
      const visit_state *st = &e->state[v];
      EMIT(&b, "ink_sconv_restore", B(st->snap_k, st->conv_k),
           P(kv_c, owed->restore_keep), (3u * kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_v, st->conv_v),
           P(kv_c, owed->restore_keep), (3u * kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_attn, st->conv_attn),
           P(H, owed->restore_keep), (3u * H + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_mlp, st->conv_mlp),
           P(H, owed->restore_keep), (3u * H + 255u) / 256u, 1, 1, 256);
    }
  }
  if (!b.failed && owed->commit_rows) {
    if (qd_dspark_emit_commit(e->dspark, owed->commit_pos, owed->commit_rows, 0,
                              0, b.ops, &b.count, b.max)) {
      fail(e->error, sizeof e->error, "Inkling2 DSpark commit exceeded %u ops",
           b.max);
      b.failed = 1;
    }
  }
  if (!b.failed && draft_count) {
    uint32_t eps_u = f32_bits(e->eps);
    // Embed anchor token draft_ids[0] with target embed_tokens + embed_norm.
    EMIT(&b, "ink_embed_q4_norm",
         B(qd_dspark_draft_ids_buf(e->dspark), e->embed.w, e->embed.s,
           e->embed.b, e->embed_norm, e->ds_anchor_embed),
         P(H, 64, eps_u), 1, 1, 1, 256);
    if (!b.failed &&
        qd_dspark_emit_draft(e->dspark, e->ds_anchor_embed, prefix_len,
                             draft_count, &e->dspark_lm, samp, b.ops, &b.count,
                             b.max)) {
      fail(e->error, sizeof e->error, "Inkling2 DSpark draft exceeded %u ops",
           b.max);
      b.failed = 1;
    }
  }
  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

// ---- Variant cache & Metal submission --------------------------------------

static uint64_t hash_ops(const qd_op *ops, uint32_t count) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    h = (h ^ (uintptr_t)o->kernel) * 1099511628211ull;
    h = (h ^ o->count ^ ((uint64_t)o->width << 8)) * 1099511628211ull;
    for (uint32_t j = 0; j < 3; ++j)
      h = (h ^ o->groups[j]) * 1099511628211ull;
    for (uint32_t j = 0; j < o->count; ++j)
      h = (h ^ o->buffers[j]) * 1099511628211ull;
  }
  return h;
}

static int same_shape(const ink_variant *v, const qd_op *ops, uint32_t count) {
  if (v->count != count)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *a = &v->ops[i], *b = &ops[i];
    if (a->kernel != b->kernel || a->count != b->count || a->width != b->width ||
        memcmp(a->groups, b->groups, sizeof a->groups) ||
        memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers))
      return 0;
  }
  return 1;
}

static int prepare_variant(ink_engine *e, ink_variant *v, const qd_op *ops,
                           uint32_t count) {
  if (v->saved >= 0) {
    for (uint32_t i = 0; i < count; ++i)
      for (uint32_t s = 0; s < 8; ++s)
        if (v->ops[i].params[s] != ops[i].params[s]) {
          if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
            return fail(e->error, sizeof e->error, "cannot patch saved op");
          v->ops[i].params[s] = ops[i].params[s];
        }
    return 0;
  }
  uint32_t begin = stage_op_count();
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    const qd_signature *sig = qd_lookup(o->kernel);
    if (!sig || sig->count != o->count) {
      stage_truncate_ops(begin);
      return fail(e->error, sizeof e->error, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(e->error, sizeof e->error, "cannot encode %s", o->kernel);
    }
  }
  int saved = v->reuse >= 0
                  ? (stage_resave_range((uint32_t)v->reuse, begin,
                                        begin + count)
                         ? -1
                         : v->reuse)
                  : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return fail(e->error, sizeof e->error, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return fail(e->error, sizeof e->error, "cannot plan barriers");
  }
  memcpy(v->ops, ops, count * sizeof *v->ops);
  v->count = count;
  v->saved = saved;
  v->reuse = -1;
  return 0;
}

static ink_variant *find_variant(ink_engine *e, const qd_op *ops,
                                 uint32_t count, int *need_wait) {
  if (need_wait)
    *need_wait = 0;
  uint64_t key = hash_ops(ops, count);
  ink_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < e->variant_limit; ++i) {
    ink_variant *v = &e->variants[i];
    if (v->saved >= 0) {
      if (v->key == key && same_shape(v, ops, count)) {
        if (e->in_flight && v == e->in_flight) {
          if (need_wait)
            *need_wait = 1;
          return NULL;
        }
        v->used = ++e->tick;
        return v;
      }
      if (v != e->in_flight && (!victim || v->used < victim->used))
        victim = v;
    } else if (!slot) {
      slot = v;
    }
  }
  if (e->in_flight) {
    // Do not create or evict a variant while slot 0 is executing on the GPU.
    if (need_wait)
      *need_wait = 1;
    return NULL;
  }
  if (!slot) {
    if (stage_slots_busy()) {
      fail(e->error, sizeof e->error, "cannot evict variant while slot busy");
      return NULL;
    }
    slot = victim;
    free(slot->ops);
    free(slot->plan);
    slot->ops = NULL;
    slot->plan = NULL;
    slot->reuse = slot->saved;
    slot->saved = -1;
    ++e->evictions;
  }
  slot->key = key;
  slot->used = ++e->tick;
  return slot;
}

static int submit_ops(ink_engine *e, const qd_op *ops, uint32_t count) {
  ink_variant *v = find_variant(e, ops, count, NULL);
  if (!v || prepare_variant(e, v, ops, count))
    return -1;
  stage_truncate_ops(0);
  if (stage_replay_saved((uint32_t)v->saved))
    return fail(e->error, sizeof e->error, "cannot replay saved ops");
  double w = stage_run_mask(0, count, v->plan);
  stage_truncate_ops(0);
  if (w < 0)
    return fail(e->error, sizeof e->error, "Metal dispatch failed");
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

// Encode ops into command buffer slot (0 or 1). When e->in_flight != NULL (slot 0
// pending), returns 1 if encoding would need to create/evict/patch an active
// variant (caller then skips overlap and runs synchronously after slot 0 finishes).
static int encode_slot_ops(ink_engine *e, uint32_t slot, const qd_op *ops,
                           uint32_t count, ink_variant **out_var) {
  int wait = 0;
  ink_variant *v = find_variant(e, ops, count, &wait);
  if (!v)
    return wait ? 1 : -1;
  if (e->in_flight && v->saved < 0)
    return 1;
  if (prepare_variant(e, v, ops, count))
    return -1;
  stage_truncate_ops(0);
  if (stage_replay_saved((uint32_t)v->saved)) {
    stage_truncate_ops(0);
    return fail(e->error, sizeof e->error, "cannot replay saved ops");
  }
  int rc = stage_encode_slot(slot, 0, count, v->plan);
  stage_truncate_ops(0);
  if (rc)
    return fail(e->error, sizeof e->error, "cannot encode Metal slot %u", slot);
  if (out_var)
    *out_var = v;
  return 0;
}

static int wait_slot_ops(ink_engine *e, uint32_t slot) {
  double w = stage_wait_slot(slot);
  if (slot == 0)
    e->in_flight = NULL;
  if (w < 0)
    return fail(e->error, sizeof e->error, "Metal slot %u failed", slot);
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

static uint32_t variants_count(const ink_engine *e) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < e->variant_limit; ++i)
    n += e->variants[i].saved >= 0;
  return n;
}

// ---- Copy drafts -----------------------------------------------------------

static uint32_t copy_slot(const ink_copier *c, uint32_t end) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = end + 1 - c->gram; i <= end; ++i)
    h = (h ^ c->ids[i]) * 1099511628211ull;
  return (uint32_t)(h ^ (h >> 32)) & (INK_COPY_TABLE - 1);
}

static void copy_add(ink_copier *c, uint32_t id) {
  if (!c->gram || c->count == c->cap)
    return;
  c->ids[c->count++] = id;
  if (c->count > c->gram) {
    uint32_t end = c->count - 2;
    c->latest[copy_slot(c, end)] = (int32_t)end;
  }
}

static uint32_t copy_propose(const ink_copier *c, uint32_t *out, uint32_t lim) {
  if (!c->gram || c->count <= c->gram || !lim)
    return 0;
  uint32_t end = c->count - 1;
  int32_t found = c->latest[copy_slot(c, end)];
  if (found < 0 || (uint32_t)found + 1 < c->gram)
    return 0;
  uint32_t j = (uint32_t)found;
  if (memcmp(c->ids + j + 1 - c->gram, c->ids + end + 1 - c->gram,
             c->gram * sizeof *c->ids))
    return 0;
  uint32_t n = 0;
  while (n < lim && j + 1 + n <= end)
    out[n] = c->ids[j + 1 + n], ++n;
  return n;
}

static int copy_init(ink_engine *e, uint32_t gram, uint32_t limit,
                     const uint32_t *ids, uint32_t count, uint32_t cap) {
  ink_copier *c = &e->copy;
  c->gram = 0;
  c->count = c->misses = c->pause = 0;
  c->blocks = c->proposed = c->accepted = 0;
  if (!gram)
    return 0;
  c->limit = limit ? limit : INK_COPY_LIMIT;
  if (c->limit > INK_COPY_LIMIT)
    c->limit = INK_COPY_LIMIT;
  if (cap > c->cap) {
    uint32_t *g = realloc(c->ids, (size_t)cap * sizeof *g);
    if (!g)
      return fail(e->error, sizeof e->error, "out of memory");
    c->ids = g;
    c->cap = cap;
  }
  if (!c->latest && !(c->latest = malloc(INK_COPY_TABLE * sizeof *c->latest)))
    return fail(e->error, sizeof e->error, "out of memory");
  memset(c->latest, 0xff, INK_COPY_TABLE * sizeof *c->latest);
  c->gram = gram;
  for (uint32_t i = 0; i < count; ++i)
    copy_add(c, ids[i]);
  return 0;
}

// ---- Exact Sampling --------------------------------------------------------

static int cmp_cand(const void *a, const void *b) {
  const ink_cand *x = a, *y = b;
  if (x->logit != y->logit)
    return x->logit < y->logit ? 1 : -1;
  return x->id < y->id ? -1 : x->id > y->id;
}

static void mark_seen(ink_engine *e, uint32_t id) {
  if (id >= e->unpadded_vocab)
    return;
  if (e->seen)
    e->seen[id >> 3] |= (uint8_t)(1u << (id & 7));
  uint32_t *g = stage_data(e->vocab_seen);
  if (g)
    g[id >> 5] |= 1u << (id & 31);
}

static void reset_seen(ink_engine *e) {
  if (e->seen)
    memset(e->seen, 0, e->unpadded_vocab / 8 + 1);
  void *g = stage_data(e->vocab_seen);
  if (g)
    memset(g, 0, ((size_t)e->unpadded_vocab / 32 + 1) * 4);
}

static uint32_t draw_from_logits(ink_engine *e, const uint16_t *logits,
                                 const uint32_t *intra, uint32_t intra_n,
                                 uint32_t index) {
  uint32_t V = e->unpadded_vocab;
  uint32_t best = 0;
  float top = -INFINITY;
  for (uint32_t i = 0; i < V; ++i) {
    float v = bf16_to_f32(logits[i]);
    if (v > top)
      top = v, best = i;
  }
  if (!e->sampling || !isfinite(top))
    return best;
  const qd_engine_sampling *s = &e->sample;
  float t = s->temperature, pres = s->presence > 0.f ? s->presence : 0.f;
  uint32_t n = 0;
  for (float margin = 24.0f; margin >= 3.0f; margin *= 0.5f) {
    float floor = top - pres - margin * t;
    n = 0;
    for (uint32_t i = 0; i < V && n <= INK_CANDIDATES; ++i) {
      float v = bf16_to_f32(logits[i]);
      if (v >= floor) {
        if (n == INK_CANDIDATES) {
          ++n;
          break;
        }
        e->cands[n++] = (ink_cand){v, i};
      }
    }
    if (n <= INK_CANDIDATES)
      break;
  }
  if (n > INK_CANDIDATES)
    n = INK_CANDIDATES;
  if (pres > 0.f) {
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t id = e->cands[i].id;
      int seen = (e->seen[id >> 3] & (1u << (id & 7))) != 0;
      for (uint32_t k = 0; !seen && k < intra_n; ++k)
        if (intra[k] == id)
          seen = 1;
      if (seen)
        e->cands[i].logit -= pres;
    }
  }
  qsort(e->cands, n, sizeof *e->cands, cmp_cand);
  if (s->top_k && n > s->top_k)
    n = s->top_k;
  double total = 0.0;
  for (uint32_t i = 0; i < n; ++i)
    total += e->probs[i] = exp((double)(e->cands[i].logit - e->cands[0].logit) / t);
  if (s->top_p > 0.f && s->top_p < 1.f) {
    double run = 0.0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += e->probs[i]) >= (double)s->top_p * total) {
        n = i + 1;
        total = run;
        break;
      }
  }
  if (s->min_p > 0.f) {
    uint32_t k = 1;
    while (k < n && e->probs[k] >= (double)s->min_p * e->probs[0])
      ++k;
    for (uint32_t i = k; i < n; ++i)
      total -= e->probs[i];
    n = k;
  }
  double u = sample_u(s->seed, index, 0) * total;
  for (uint32_t i = 0; i < n; ++i)
    if ((u -= e->probs[i]) < 0.0)
      return e->cands[i].id;
  return e->cands[n - 1].id;
}

// Build exact normalized target distribution probs[0..*out_n-1] over
// cands[0..*out_n-1] for verify row `row` (uses GPU top-64 fast path with
// exact full-logit fallback for flat distributions).
static int build_target_dist(ink_engine *e, uint32_t row, const uint32_t *intra,
                             uint32_t intra_n, uint32_t *out_n) {
  const qd_engine_sampling *s = &e->sample;
  float t = s->temperature, pres = s->presence > 0.f ? s->presence : 0.f;
  const float *gvals = (const float *)stage_data(e->topk_vals) + (size_t)row * 64;
  const uint32_t *gids = (const uint32_t *)stage_data(e->topk_ids) + (size_t)row * 64;
  uint32_t m = 0;
  for (uint32_t i = 0; i < 64; ++i) {
    if (gids[i] >= e->unpadded_vocab || !isfinite(gvals[i]))
      break;
    e->cands[m++] = (ink_cand){gvals[i], gids[i]};
  }
  if (!m)
    return fail(e->error, sizeof e->error, "empty top-k candidates");
  if (pres > 0.f && intra_n > 0) {
    int dirty = 0;
    for (uint32_t i = 0; i < m; ++i)
      for (uint32_t k = 0; k < intra_n; ++k)
        if (e->cands[i].id == intra[k]) {
          e->cands[i].logit -= pres;
          dirty = 1;
          break;
        }
    if (dirty)
      qsort(e->cands, m, sizeof *e->cands, cmp_cand);
  }
  uint32_t n = m;
  if ((s->top_k == 0 || s->top_k > 56) && m == 64) {
    double tail = exp((double)(e->cands[63].logit - e->cands[0].logit) / t);
    if (!(s->min_p > 0.f && tail < (double)s->min_p) &&
        (e->cands[0].logit - e->cands[63].logit) / t < 12.0f) {
      uint32_t V = e->unpadded_vocab;
      const uint16_t *logits = (const uint16_t *)stage_data(e->logits_buf) +
                               (size_t)row * V;
      float top = -INFINITY;
      for (uint32_t i = 0; i < V; ++i) {
        float v = bf16_to_f32(logits[i]);
        if (v > top)
          top = v;
      }
      n = 0;
      for (float margin = 24.0f; margin >= 3.0f; margin *= 0.5f) {
        float floor = top - pres - margin * t;
        n = 0;
        for (uint32_t i = 0; i < V && n <= INK_CANDIDATES; ++i) {
          float v = bf16_to_f32(logits[i]);
          if (v >= floor) {
            if (n == INK_CANDIDATES) {
              ++n;
              break;
            }
            e->cands[n++] = (ink_cand){v, i};
          }
        }
        if (n <= INK_CANDIDATES)
          break;
      }
      if (n > INK_CANDIDATES)
        n = INK_CANDIDATES;
      if (pres > 0.f) {
        for (uint32_t i = 0; i < n; ++i) {
          uint32_t id = e->cands[i].id;
          int seen = (e->seen[id >> 3] & (1u << (id & 7))) != 0;
          for (uint32_t k = 0; !seen && k < intra_n; ++k)
            if (intra[k] == id)
              seen = 1;
          if (seen)
            e->cands[i].logit -= pres;
        }
      }
      qsort(e->cands, n, sizeof *e->cands, cmp_cand);
    }
  }
  if (s->top_k && n > s->top_k)
    n = s->top_k;
  double total = 0.0;
  for (uint32_t i = 0; i < n; ++i)
    total += e->probs[i] = exp((double)(e->cands[i].logit - e->cands[0].logit) / t);
  if (s->top_p > 0.f && s->top_p < 1.f) {
    double run = 0.0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += e->probs[i]) >= (double)s->top_p * total) {
        n = i + 1;
        total = run;
        break;
      }
  }
  if (s->min_p > 0.f) {
    uint32_t k = 1;
    while (k < n && e->probs[k] >= (double)s->min_p * e->probs[0])
      ++k;
    for (uint32_t i = k; i < n; ++i)
      total -= e->probs[i];
    n = k;
  }
  double inv = 1.0 / total;
  for (uint32_t i = 0; i < n; ++i)
    e->probs[i] *= inv;
  *out_n = n;
  return 0;
}

// ---- State reset, snapshots & parking --------------------------------------

static void reset_conv_state(ink_engine *e) {
  size_t kv_sz = (size_t)3u * e->n_kv * e->head_dim * 4u;
  size_t h_sz = (size_t)3u * e->hidden * 4u;
  for (uint32_t v = 0; v < e->num_visits; ++v) {
    memset(stage_data(e->state[v].conv_k), 0, kv_sz);
    memset(stage_data(e->state[v].conv_v), 0, kv_sz);
    memset(stage_data(e->state[v].conv_attn), 0, h_sz);
    memset(stage_data(e->state[v].conv_mlp), 0, h_sz);
  }
  e->pos = 0;
  qd_dspark_reset(e->dspark);
}

static void copy_conv_all(ink_engine *e, uint8_t *buf, int save) {
  size_t kv_sz = (size_t)3u * e->n_kv * e->head_dim * 4u;
  size_t h_sz = (size_t)3u * e->hidden * 4u;
  uint8_t *p = buf;
  for (uint32_t v = 0; v < e->num_visits; ++v) {
    void *a = stage_data(e->state[v].conv_k);
    void *b = stage_data(e->state[v].conv_v);
    void *c = stage_data(e->state[v].conv_attn);
    void *d = stage_data(e->state[v].conv_mlp);
    if (save) {
      memcpy(p, a, kv_sz); p += kv_sz;
      memcpy(p, b, kv_sz); p += kv_sz;
      memcpy(p, c, h_sz);  p += h_sz;
      memcpy(p, d, h_sz);  p += h_sz;
    } else {
      memcpy(a, p, kv_sz); p += kv_sz;
      memcpy(b, p, kv_sz); p += kv_sz;
      memcpy(c, p, h_sz);  p += h_sz;
      memcpy(d, p, h_sz);  p += h_sz;
    }
  }
}

static void copy_sliding_all(ink_engine *e, uint8_t *buf, int save) {
  size_t one = (size_t)e->n_kv * e->ring_cap * kv_row_bytes(e);
  uint8_t *p = buf;
  for (uint32_t v = 0; v < e->num_visits; ++v) {
    if (!e->layer[e->visit_phys[v]].is_sliding)
      continue;
    void *k = stage_data(e->state[v].k_cache);
    void *val = stage_data(e->state[v].v_cache);
    if (save) {
      memcpy(p, k, one);   p += one;
      memcpy(p, val, one); p += one;
    } else {
      memcpy(k, p, one);   p += one;
      memcpy(val, p, one); p += one;
    }
  }
}

static uint64_t global_kv_bytes(const ink_engine *e, uint32_t len) {
  uint32_t gcount = 0;
  for (uint32_t v = 0; v < e->num_visits; ++v)
    if (!e->layer[e->visit_phys[v]].is_sliding)
      ++gcount;
  return (uint64_t)gcount * 2u * e->n_kv * len * kv_row_bytes(e);
}

static void copy_global_kv(ink_engine *e, uint8_t *buf, uint32_t len, int save) {
  uint32_t rb = kv_row_bytes(e);
  size_t head_stride = (size_t)e->options.capacity * rb;
  size_t copy_bytes = (size_t)len * rb;
  uint8_t *p = buf;
  for (uint32_t v = 0; v < e->num_visits; ++v) {
    if (e->layer[e->visit_phys[v]].is_sliding)
      continue;
    uint8_t *kb = stage_data(e->state[v].k_cache);
    uint8_t *vb = stage_data(e->state[v].v_cache);
    for (uint32_t h = 0; h < e->n_kv; ++h) {
      if (save) {
        memcpy(p, kb + h * head_stride, copy_bytes); p += copy_bytes;
        memcpy(p, vb + h * head_stride, copy_bytes); p += copy_bytes;
      } else {
        memcpy(kb + h * head_stride, p, copy_bytes); p += copy_bytes;
        memcpy(vb + h * head_stride, p, copy_bytes); p += copy_bytes;
      }
    }
  }
}

static void forget_reuse(ink_engine *e) {
  e->live_len = 0;
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i)
    e->snaps[i].valid = 0;
}

static void drop_park(ink_parked *p) {
  free(p->ids);
  free(p->conv_data);
  free(p->sliding_data);
  free(p->global_data);
  free(p->dspark_local);
  free(p->dspark_global);
  memset(p, 0, sizeof *p);
}

static uint64_t parked_total(const ink_engine *e, uint32_t *count) {
  uint64_t bytes = 0;
  uint32_t n = 0;
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    if (e->parks[i].valid)
      bytes += e->parks[i].bytes, ++n;
  if (count)
    *count = n;
  return bytes;
}

static void take_snapshot(ink_engine *e, const uint32_t *ids, uint32_t len,
                          uint32_t first, const uint16_t *logits) {
  ink_snapshot *slot = &e->snaps[0];
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
    if (!e->snaps[i].valid) {
      slot = &e->snaps[i];
      break;
    }
    if (e->snaps[i].tick < slot->tick)
      slot = &e->snaps[i];
  }
  free(slot->ids);
  slot->ids = malloc((size_t)len * sizeof(uint32_t));
  if (!slot->conv_data)
    slot->conv_data = malloc(e->conv_bytes);
  if (!slot->sliding_data)
    slot->sliding_data = malloc(e->sliding_bytes);
  if (!slot->logits)
    slot->logits = malloc((size_t)e->unpadded_vocab * 2u);
  if (e->dspark && !slot->dspark_local)
    slot->dspark_local = malloc(e->ds_local_bytes);
  if (!slot->ids || !slot->conv_data || !slot->sliding_data || !slot->logits ||
      (e->dspark && !slot->dspark_local)) {
    slot->valid = 0;
    return;
  }
  memcpy(slot->ids, ids, (size_t)len * sizeof(uint32_t));
  copy_conv_all(e, slot->conv_data, 1);
  copy_sliding_all(e, slot->sliding_data, 1);
  if (e->dspark)
    qd_dspark_copy_local(e->dspark, slot->dspark_local, 1);
  if (logits) {
    memcpy(slot->logits, logits, (size_t)e->unpadded_vocab * 2u);
    slot->has_logits = 1;
  } else {
    slot->has_logits = 0;
  }
  slot->len = len;
  slot->first = first;
  slot->tick = ++e->reuse_tick;
  slot->valid = 1;
}

static void park_live(ink_engine *e) {
  if (!e->options.park_count || !e->options.park_bytes ||
      e->live_len < INK_PARK_MIN)
    return;
  uint64_t gbytes = global_kv_bytes(e, e->live_len);
  uint64_t ds_gbytes = qd_dspark_global_bytes(e->dspark, e->live_len);
  uint64_t need =
      e->conv_bytes + e->sliding_bytes + gbytes + e->ds_local_bytes + ds_gbytes +
      (uint64_t)e->live_len * sizeof(uint32_t);
  if (need > e->options.park_bytes)
    return;
  uint32_t limit = e->options.park_count < INK_MAX_PARKED
                       ? e->options.park_count
                       : INK_MAX_PARKED;
  for (;;) {
    uint32_t cnt = 0;
    uint64_t used = parked_total(e, &cnt);
    if (cnt < limit && used + need <= e->options.park_bytes)
      break;
    int oldest = -1;
    for (uint32_t i = 0; i < limit; ++i)
      if (e->parks[i].valid &&
          (oldest < 0 || e->parks[i].tick < e->parks[oldest].tick))
        oldest = (int)i;
    if (oldest < 0)
      return;
    drop_park(&e->parks[oldest]);
  }
  int slot = -1;
  for (uint32_t i = 0; i < limit; ++i)
    if (!e->parks[i].valid) {
      slot = (int)i;
      break;
    }
  if (slot < 0)
    return;
  ink_parked *p = &e->parks[slot];
  p->ids = malloc((size_t)e->live_len * sizeof(uint32_t));
  p->conv_data = malloc(e->conv_bytes);
  p->sliding_data = malloc(e->sliding_bytes);
  p->global_data = malloc(gbytes);
  if (e->dspark) {
    p->dspark_local = malloc(e->ds_local_bytes);
    p->dspark_global = ds_gbytes ? malloc(ds_gbytes) : NULL;
  }
  if (!p->ids || !p->conv_data || !p->sliding_data || !p->global_data ||
      (e->dspark && (!p->dspark_local || (ds_gbytes && !p->dspark_global)))) {
    drop_park(p);
    return;
  }
  memcpy(p->ids, e->live, (size_t)e->live_len * sizeof(uint32_t));
  copy_conv_all(e, p->conv_data, 1);
  copy_sliding_all(e, p->sliding_data, 1);
  copy_global_kv(e, p->global_data, e->live_len, 1);
  if (e->dspark) {
    qd_dspark_copy_local(e->dspark, p->dspark_local, 1);
    if (ds_gbytes)
      qd_dspark_copy_global(e->dspark, p->dspark_global, e->live_len, 1);
  }
  p->len = e->live_len;
  p->bytes = need;
  p->tick = ++e->reuse_tick;
  p->valid = 1;
}

// ---- Forward runners (prefill + decode/verify loop) ------------------------

static int run_prefill_chunk(ink_engine *e, const uint32_t *ids, uint32_t rows,
                             int want_logits, uint32_t remaining_after,
                             uint32_t *first_out) {
  uint32_t *dev_ids = stage_data(e->io_ids);
  if (!dev_ids)
    return fail(e->error, sizeof e->error, "unmapped io.ids");
  memcpy(dev_ids, ids, (size_t)rows * sizeof(uint32_t));
  int ds_flags = 0;
  if (e->dspark) {
    int skip_local = remaining_after >= qd_dspark_window(e->dspark);
    ds_flags = 1 | 2 | (skip_local ? 4 : 0);
  }
  uint32_t op_count = 0;
  if (build_forward(e, e->pos, rows, want_logits ? 1 : 0, 0, ds_flags, e->ops,
                    INK_MAX_OPS, &op_count) ||
      submit_ops(e, e->ops, op_count))
    return -1;
  e->pos += rows;
  if (want_logits && first_out) {
    uint32_t tok = *(const uint32_t *)stage_data(e->vocab_token);
    if (tok >= e->unpadded_vocab)
      return fail(e->error, sizeof e->error, "nonfinite vocabulary logits");
    *first_out = tok;
  }
  return 0;
}

static int run_verify_rows(ink_engine *e, const uint32_t *inputs, uint32_t rows,
                           uint32_t *next_out, int capture_snap, int ds_cap) {
  uint32_t *dev_ids = stage_data(e->io_ids);
  if (!dev_ids)
    return fail(e->error, sizeof e->error, "unmapped io.ids");
  memcpy(dev_ids, inputs, (size_t)rows * sizeof(uint32_t));
  uint32_t op_count = 0;
  if (build_forward(e, e->pos, rows, 2, capture_snap, ds_cap ? 1 : 0, e->ops,
                    INK_MAX_OPS, &op_count) ||
      submit_ops(e, e->ops, op_count))
    return -1;
  e->pos += rows;
  const uint32_t *meta = stage_data(e->topk_meta);
  if (!meta)
    return fail(e->error, sizeof e->error, "unmapped topk_meta");
  for (uint32_t r = 0; r < rows; ++r) {
    next_out[r] = meta[r];
    if (next_out[r] >= e->unpadded_vocab)
      return fail(e->error, sizeof e->error, "nonfinite vocabulary logits");
  }
  return 0;
}

static int run_restore(ink_engine *e, uint32_t block_start, uint32_t keep) {
  uint32_t op_count = 0;
  if (build_restore(e, keep, e->ops, INK_MAX_OPS, &op_count) ||
      submit_ops(e, e->ops, op_count))
    return -1;
  e->pos = block_start + keep;
  return 0;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
  return 0;
}

// Verify sampled rows [0..count] using exact Leviathan/Chen rejection sampling
// against DSpark's q distribution (when use_q is true and r < count), and direct
// target distribution draws for bonus or copied rows.
static int sample_verify_rows(ink_engine *e, uint32_t count, int use_q,
                              const uint32_t *guesses, uint32_t *verified,
                              uint32_t n_cursor, const uint32_t *stops,
                              uint32_t stop_count) {
  uint32_t intra[INK_COPY_LIMIT], intra_n = 0;
  const uint32_t *qids_all =
      use_q ? (const uint32_t *)stage_data(qd_dspark_q_ids_buf(e->dspark)) : NULL;
  const float *qprobs_all =
      use_q ? (const float *)stage_data(qd_dspark_q_probs_buf(e->dspark)) : NULL;

  for (uint32_t r = 0; r <= count; ++r) {
    uint32_t np = 0;
    if (build_target_dist(e, r, intra, intra_n, &np))
      return -1;
    if (use_q && r < count && qids_all && qprobs_all) {
      const uint32_t *qids = qids_all + (size_t)r * QD_DSPARK_TOPK;
      const float *qprobs_f = qprobs_all + (size_t)r * QD_DSPARK_TOPK;
      double qprobs[QD_DSPARK_TOPK], qsum = 0.0;
      uint32_t nq = 0;
      for (uint32_t j = 0; j < QD_DSPARK_TOPK; ++j) {
        if (qids[j] >= e->unpadded_vocab)
          break;
        qprobs[nq] = (double)qprobs_f[j];
        qsum += qprobs[nq];
        ++nq;
      }
      if (qsum > 0.0) {
        double inv_q = 1.0 / qsum;
        for (uint32_t j = 0; j < nq; ++j)
          qprobs[j] *= inv_q;
      }
      uint32_t x = guesses[r];
      double qx = 0.0, px = 0.0;
      for (uint32_t j = 0; j < nq; ++j)
        if (qids[j] == x) {
          qx = qprobs[j];
          break;
        }
      for (uint32_t i = 0; i < np; ++i)
        if (e->cands[i].id == x) {
          px = e->probs[i];
          break;
        }
      double u_acc = sample_u(e->sample.seed, n_cursor + r, 1);
      if (qx > 0.0 && (px >= qx || u_acc * qx < px)) {
        verified[r] = x;
        if (is_stop(stops, stop_count, x))
          break;
        if (!(e->seen[x >> 3] & (1u << (x & 7)))) {
          int dup = 0;
          for (uint32_t k = 0; k < intra_n; ++k)
            if (intra[k] == x)
              dup = 1;
          if (!dup && intra_n < INK_COPY_LIMIT)
            intra[intra_n++] = x;
        }
        continue;
      }
      // Rejected: draw from residual norm(max(0, p - q)).
      double rtotal = 0.0;
      for (uint32_t i = 0; i < np; ++i) {
        double qi = 0.0;
        for (uint32_t j = 0; j < nq; ++j)
          if (qids[j] == e->cands[i].id) {
            qi = qprobs[j];
            break;
          }
        double diff = e->probs[i] - qi;
        e->probs[i] = diff > 0.0 ? diff : 0.0;
        rtotal += e->probs[i];
      }
      if (rtotal > 0.0) {
        double u = sample_u(e->sample.seed, n_cursor + r, 2) * rtotal;
        uint32_t pick = e->cands[np - 1].id;
        for (uint32_t i = 0; i < np; ++i)
          if (e->probs[i] > 0.0) {
            pick = e->cands[i].id;
            if ((u -= e->probs[i]) < 0.0)
              break;
          }
        verified[r] = pick;
        break;
      }
      // Numerically p == q: accept x and continue.
      verified[r] = x;
      if (is_stop(stops, stop_count, x))
        break;
      if (!(e->seen[x >> 3] & (1u << (x & 7)))) {
        int dup = 0;
        for (uint32_t k = 0; k < intra_n; ++k)
          if (intra[k] == x)
            dup = 1;
        if (!dup && intra_n < INK_COPY_LIMIT)
          intra[intra_n++] = x;
      }
      continue;
    } else {
      double u = sample_u(e->sample.seed, n_cursor + r, 0);
      uint32_t pick = e->cands[np - 1].id;
      for (uint32_t i = 0; i < np; ++i)
        if ((u -= e->probs[i]) < 0.0) {
          pick = e->cands[i].id;
          break;
        }
      verified[r] = pick;
      if (r == count || verified[r] != guesses[r] ||
          is_stop(stops, stop_count, guesses[r]))
        break;
      if (!(e->seen[pick >> 3] & (1u << (pick & 7)))) {
        int dup = 0;
        for (uint32_t k = 0; k < intra_n; ++k)
          if (intra[k] == pick)
            dup = 1;
        if (!dup && intra_n < INK_COPY_LIMIT)
          intra[intra_n++] = pick;
      }
    }
  }
  return 0;
}

static int decode_loop(ink_engine *e, uint32_t first, uint32_t max_tokens,
                       uint32_t *out, int (*emit)(void *, uint32_t *, uint32_t),
                       void *ctx, const uint32_t *stops, uint32_t stop_count,
                       uint32_t *out_n, uint32_t mtp_stats[4]) {
  uint32_t n = 0, proposed = 0, accepted = 0, calls = 0, blocks = 0;
  int stopped = 0;
  ink_copier *c = &e->copy;
  int use_dspark = e->dspark != NULL && e->options.batch_verify;
  // Back off proposals only. Committing target rows keeps resumed drafting
  // and parked state exact. Explicit depths and sampling are unaffected.
  int adaptive = use_dspark && !e->options.depth && !e->sampling;
  qd_dspark_feedback window = {0};
  ds_owed owed = {0};
  uint32_t last_ds_rows = e->ds_max_drafts + 1u;

  if (max_tokens) {
    out[n++] = first;
    if (emit && emit(ctx, &out[0], 1))
      stopped = 1;
    if (is_stop(stops, stop_count, out[0]))
      stopped = 1;
    if (e->sampling)
      mark_seen(e, out[0]);
    copy_add(c, out[0]);
  }

  while (!stopped && n < max_tokens) {
    uint32_t remaining = max_tokens - n;
    uint32_t pending = out[n - 1];
    uint32_t guesses[INK_COPY_LIMIT];
    uint32_t copied = 0;
    if (c->gram && e->options.batch_verify && remaining > 1) {
      if (c->pause) {
        --c->pause;
      } else {
        uint32_t room = remaining - 1 < c->limit ? remaining - 1 : c->limit;
        copied = copy_propose(c, guesses, room);
        if (copied < 2 && copied < room)
          copied = 0;
      }
    }

    uint32_t count = copied;
    int slot1_encoded = 0;

    if (use_dspark) {
      uint32_t max_drafts =
          (!copied && remaining > 1 && n >= window.resume)
              ? (remaining - 1 < e->ds_max_drafts ? remaining - 1
                                                  : e->ds_max_drafts)
              : 0u;
      qd_dspark_sample ds_samp;
      const qd_dspark_sample *samp_ptr = NULL;
      if (max_drafts) {
        uint32_t *d_ids = stage_data(qd_dspark_draft_ids_buf(e->dspark));
        if (!d_ids)
          return fail(e->error, sizeof e->error, "unmapped DSpark draft_ids");
        d_ids[0] = pending;
        if (e->sampling) {
          ds_samp.temperature = e->sample.temperature;
          ds_samp.top_p = e->sample.top_p;
          ds_samp.min_p = e->sample.min_p;
          ds_samp.top_k = e->sample.top_k;
          for (uint32_t s = 0; s < max_drafts; ++s) {
            // Width hysteresis carries information about unused proposals.
            // Give each block a disjoint range even after early rejection.
            float u = (float)sample_u(e->sample.seed, n * QD_DSPARK_MAX_BLOCK + s, 3);
            if (u >= 1.0f)
              u = 0x1.fffffep-1f;
            ds_samp.uniforms[s] = u;
          }
          samp_ptr = &ds_samp;
        }
      }

      uint32_t ds_ops = 0;
      if (owed.restore_keep || owed.commit_rows || max_drafts) {
        if (build_dspark_block(e, &owed, e->pos, max_drafts, samp_ptr, e->ops,
                               INK_MAX_OPS, &ds_ops))
          return -1;
        int can_overlap = e->options.overlap && !stage_profiling();
        uint32_t pre_rows =
            copied ? (copied + 1u)
                   : (max_drafts
                          ? (max_drafts + 1u < last_ds_rows ? max_drafts + 1u
                                                            : last_ds_rows)
                          : 1u);
        if (can_overlap) {
          ink_variant *v0 = NULL;
          if (encode_slot_ops(e, 0, e->ops, ds_ops, &v0) ||
              stage_commit_slot(0))
            return fail(e->error, sizeof e->error, "cannot submit DSpark slot 0");
          e->in_flight = v0;
          // Overlap: pre-encode target verify graph into slot 1 while GPU runs slot 0!
          uint32_t v_ops = 0;
          if (!build_forward(e, e->pos, pre_rows, 2, pre_rows > 1, 1, e->ops,
                             INK_MAX_OPS, &v_ops)) {
            int enc = encode_slot_ops(e, 1, e->ops, v_ops, NULL);
            if (enc < 0) {
              wait_slot_ops(e, 0);
              return -1;
            }
            slot1_encoded = (enc == 0);
          }
          if (wait_slot_ops(e, 0)) {
            if (slot1_encoded)
              stage_discard_slot(1);
            return -1;
          }
        } else {
          if (submit_ops(e, e->ops, ds_ops))
            return -1;
        }
        memset(&owed, 0, sizeof owed);

        if (max_drafts) {
          const uint32_t *d_ids = stage_data(qd_dspark_draft_ids_buf(e->dspark));
          const float *sconf = stage_data(qd_dspark_slot_conf_buf(e->dspark));
          if (!d_ids || !sconf) {
            if (slot1_encoded)
              stage_discard_slot(1);
            return fail(e->error, sizeof e->error, "unmapped DSpark output");
          }
          for (uint32_t i = 0; i < max_drafts; ++i) {
            if (d_ids[1u + i] >= e->unpadded_vocab) {
              if (slot1_encoded)
                stage_discard_slot(1);
              return fail(e->error, sizeof e->error,
                          "nonfinite DSpark draft logits");
            }
            guesses[i] = d_ids[1u + i];
          }
          if (!e->options.depth && max_drafts >= 2u) {
            uint32_t opt_rows = qd_dspark_choose_rows(sconf, max_drafts + 1u,
                                                      pre_rows, e->sampling);
            last_ds_rows = opt_rows;
            count = opt_rows - 1u;
          } else {
            count = max_drafts;
          }
          if (slot1_encoded && count + 1u != pre_rows) {
            stage_discard_slot(1);
            slot1_encoded = 0;
          }
        }
      }
    }

    uint32_t rows = count + 1u;
    uint32_t inputs[INK_COPY_LIMIT + 1] = {pending};
    if (count)
      memcpy(inputs + 1, guesses, count * sizeof(uint32_t));
    uint32_t verified[INK_COPY_LIMIT + 1];
    uint32_t block_start = e->pos;

    if (slot1_encoded) {
      uint32_t *dev_ids = stage_data(e->io_ids);
      if (!dev_ids) {
        stage_discard_slot(1);
        return fail(e->error, sizeof e->error, "unmapped io.ids");
      }
      memcpy(dev_ids, inputs, (size_t)rows * sizeof(uint32_t));
      if (stage_commit_slot(1) || wait_slot_ops(e, 1))
        return -1;
      ++e->overlapped;
      e->pos += rows;
      const uint32_t *meta = stage_data(e->topk_meta);
      if (!meta)
        return fail(e->error, sizeof e->error, "unmapped topk_meta");
      for (uint32_t r = 0; r < rows; ++r) {
        verified[r] = meta[r];
        if (verified[r] >= e->unpadded_vocab)
          return fail(e->error, sizeof e->error, "nonfinite vocabulary logits");
      }
    } else {
      if (run_verify_rows(e, inputs, rows, verified, count > 0, use_dspark))
        return -1;
    }
    ++calls;
    ++blocks;

    if (e->sampling) {
      int use_q = use_dspark && !copied && count > 0;
      if (sample_verify_rows(e, count, use_q, guesses, verified, n, stops,
                             stop_count))
        return -1;
    }

    uint32_t keep = 0;
    while (keep < count && verified[keep] == guesses[keep] &&
           !is_stop(stops, stop_count, guesses[keep]))
      ++keep;

    if (use_dspark) {
      e->pos = block_start + keep + 1u;
      if (keep < count)
        owed.restore_keep = keep + 1u;
      owed.commit_pos = block_start;
      owed.commit_rows = keep + 1u;
    } else if (keep < count && run_restore(e, block_start, keep + 1u)) {
      return -1;
    }

    if (adaptive && !copied && count && remaining > e->ds_max_drafts)
      qd_dspark_observe(&window, count, keep, n + keep + 1u);
    uint32_t emitted = keep + 1u;
    for (uint32_t i = 0; i < keep; ++i)
      out[n++] = guesses[i];
    out[n++] = verified[keep];

    proposed += count;
    accepted += keep;
    if (copied) {
      ++c->blocks;
      c->proposed += copied;
      c->accepted += keep;
      c->misses = keep ? 0 : c->misses + 1;
      if (c->misses >= INK_COPY_MISSES)
        c->misses = 0, c->pause = INK_COPY_PAUSE;
    }

    uint32_t *base = out + n - emitted;
    if (emit && emit(ctx, base, emitted))
      stopped = 1;
    for (uint32_t i = 0; i < emitted; ++i) {
      if (is_stop(stops, stop_count, base[i]))
        stopped = 1;
      if (e->sampling)
        mark_seen(e, base[i]);
      copy_add(c, base[i]);
    }
  }

  // Flush any deferred rollback & DSpark context commit so resident state
  // (for prefix reuse, snapshots, and parking) stays 100% synced at e->pos!
  if (use_dspark && (owed.restore_keep || owed.commit_rows)) {
    uint32_t ds_ops = 0;
    if (build_dspark_block(e, &owed, e->pos, 0, NULL, e->ops, INK_MAX_OPS,
                           &ds_ops) ||
        submit_ops(e, e->ops, ds_ops))
      return -1;
  }

  *out_n = n;
  mtp_stats[0] = proposed;
  mtp_stats[1] = accepted;
  mtp_stats[2] = calls;
  mtp_stats[3] = blocks;
  return 0;
}

// ---- Adapter lifecycle: open / close / generate / stream -------------------

static int load_config(ink_engine *e, const char *directory) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  json_t *tc = root ? json_object_get(root, "text_config") : NULL;
  if (!json_is_object(tc)) {
    json_decref(root);
    return fail(e->error, sizeof e->error, "missing text_config in %s", path);
  }
  e->hidden = (uint32_t)json_integer_value(json_object_get(tc, "hidden_size"));
  e->layers = (uint32_t)json_integer_value(json_object_get(tc, "num_hidden_layers"));
  e->vocab_size = (uint32_t)json_integer_value(json_object_get(tc, "vocab_size"));
  json_t *uv = json_object_get(tc, "unpadded_vocab_size");
  e->unpadded_vocab = uv ? (uint32_t)json_integer_value(uv) : e->vocab_size;
  e->n_heads = (uint32_t)json_integer_value(json_object_get(tc, "num_attention_heads"));
  e->n_kv = (uint32_t)json_integer_value(json_object_get(tc, "num_key_value_heads"));
  e->head_dim = (uint32_t)json_integer_value(json_object_get(tc, "head_dim"));
  e->d_rel = (uint32_t)json_integer_value(json_object_get(tc, "d_rel"));
  e->rel_extent = (uint32_t)json_integer_value(json_object_get(tc, "rel_extent"));
  e->window = (uint32_t)json_integer_value(json_object_get(tc, "sliding_window_size"));
  // Ring buffer must hold the entire live sliding window PLUS every new row
  // written in a single prefill chunk (or R<=8 speculative verify block) so
  // ink_prepare_heads_append never overwrites live keys before attention reads
  // them or collides modulo ring_cap within a chunk.
  uint32_t ring_pad =
      e->options.chunk > INK_RING_PAD ? e->options.chunk : INK_RING_PAD;
  e->ring_cap = e->window + ring_pad;
  e->n_experts = (uint32_t)json_integer_value(json_object_get(tc, "n_routed_experts"));
  e->top_k = (uint32_t)json_integer_value(json_object_get(tc, "num_experts_per_tok"));
  e->inter_size = (uint32_t)json_integer_value(json_object_get(tc, "intermediate_size"));
  e->attn_res_block =
      (uint32_t)json_integer_value(json_object_get(tc, "n_layers_per_attn_res_block"));
  e->log_floor = (uint32_t)json_integer_value(json_object_get(tc, "log_scaling_n_floor"));
  e->eps = (float)json_number_value(json_object_get(tc, "rms_norm_eps"));
  e->qk_clip = (float)json_number_value(json_object_get(tc, "qk_l2_clip_threshold"));
  e->rel_clip = (float)json_number_value(json_object_get(tc, "rel_l2_clip_threshold"));
  e->route_scale = (float)json_number_value(json_object_get(tc, "route_scale"));
  e->logit_cap = (float)json_number_value(json_object_get(tc, "final_logit_softcapping"));

  json_t *lc = json_object_get(tc, "loop_config");
  if (json_is_object(lc)) {
    e->core_start = (uint32_t)json_integer_value(json_object_get(lc, "core_start"));
    e->core_end = (uint32_t)json_integer_value(json_object_get(lc, "core_end"));
    e->num_passes = (uint32_t)json_integer_value(json_object_get(lc, "num_passes"));
    e->gate_rank = (uint32_t)json_integer_value(json_object_get(lc, "gate_rank"));
  } else {
    e->core_start = e->core_end = e->layers;
    e->num_passes = 1;
    e->gate_rank = 64;
  }

  if (e->layers == 0 || e->layers > INK_MAX_LAYERS || e->hidden != 2304 ||
      e->n_heads != 24 || e->n_kv != 8 || e->head_dim != 128 || e->d_rel != 16 ||
      e->n_experts != 128 || e->top_k != 8) {
    json_decref(root);
    return fail(e->error, sizeof e->error, "unsupported Inkling2 dimensions");
  }

  // Mark sliding layers from local_layer_ids (default: (i+1)%6 != 0).
  json_t *local_ids = json_object_get(tc, "local_layer_ids");
  if (json_is_array(local_ids)) {
    for (size_t i = 0; i < json_array_size(local_ids); ++i) {
      uint32_t lid = (uint32_t)json_integer_value(json_array_get(local_ids, i));
      if (lid < e->layers)
        e->layer[lid].is_sliding = 1;
    }
  } else {
    for (uint32_t i = 0; i < e->layers; ++i)
      e->layer[i].is_sliding = ((i + 1) % 6 != 0);
  }
  json_decref(root);

  for (uint32_t i = 0; i < e->layers; ++i) {
    e->layer[i].is_loop = (i >= e->core_start && i < e->core_end);
    e->layer[i].is_boundary = (i % e->attn_res_block == 0);
  }

  // Build 48-visit schedule: [0..core_start-1], [core_start..core_end-1] x num_passes, [core_end..layers-1].
  uint32_t v = 0;
  for (uint32_t l = 0; l < e->core_start; ++l)
    e->visit_phys[v] = l, e->visit_pass[v++] = 0;
  for (uint32_t p = 0; p < e->num_passes; ++p)
    for (uint32_t l = e->core_start; l < e->core_end; ++l)
      e->visit_phys[v] = l, e->visit_pass[v++] = p;
  for (uint32_t l = e->core_end; l < e->layers; ++l)
    e->visit_phys[v] = l, e->visit_pass[v++] = 0;
  if (v > INK_MAX_VISITS)
    return fail(e->error, sizeof e->error, "too many Inkling2 visits (%u)", v);
  e->num_visits = v;
  return 0;
}

static int bind_weights(ink_engine *e) {
  uint32_t n = qd_weights_count(e->backbone);
  w_entry *tbl = malloc((size_t)n * sizeof *tbl);
  if (!tbl)
    return fail(e->error, sizeof e->error, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->backbone, i);
    tbl[i] = (w_entry){t->name, t->handle, t->bytes};
  }
  qsort(tbl, n, sizeof *tbl, cmp_w);

  int err = 0;
  err |= need_q4(e, tbl, n, &e->embed, e->hidden, e->vocab_size,
                 "language_model.model.embed_tokens");
  err |= need_q4(e, tbl, n, &e->lm_head, e->hidden, e->unpadded_vocab,
                 "language_model.lm_head");
  err |= need_w(e, tbl, n, &e->embed_norm, "language_model.model.embed_norm.weight");
  err |= need_w(e, tbl, n, &e->final_query, "language_model.model.final_input.query");
  err |= need_w(e, tbl, n, &e->final_norm, "language_model.model.norm.weight");
  if (e->num_passes > 1)
    err |= need_w(e, tbl, n, &e->message_queries,
                  "language_model.model.message_queries");

  uint32_t H = e->hidden, Q = e->n_heads * e->head_dim, KV = e->n_kv * e->head_dim;
  for (uint32_t i = 0; i < e->layers && !err; ++i) {
    ink_layer *l = &e->layer[i];
    if (i > 0)
      err |= need_w(e, tbl, n, &l->attn_query,
                    "language_model.model.layers.%u.attention_input.query", i);
    err |= need_w(e, tbl, n, &l->mlp_query,
                  "language_model.model.layers.%u.mlp_input.query", i);
    if (l->is_sliding) {
      err |= need_w(e, tbl, n, &l->input_norm,
                    "language_model.model.layers.%u.input_layernorm.weight", i);
    } else {
      err |= need_w(e, tbl, n, &l->q_norm,
                    "language_model.model.layers.%u.q_input_layernorm.weight", i);
      err |= need_w(e, tbl, n, &l->k_norm,
                    "language_model.model.layers.%u.k_input_layernorm.weight", i);
      err |= need_w(e, tbl, n, &l->v_norm,
                    "language_model.model.layers.%u.v_input_layernorm.weight", i);
    }
    err |= need_w(e, tbl, n, &l->post_norm,
                  "language_model.model.layers.%u.post_attention_layernorm.weight", i);

    err |= need_q4(e, tbl, n, &l->q_proj, H, Q,
                   "language_model.model.layers.%u.self_attn.q_proj", i);
    err |= need_q4(e, tbl, n, &l->k_proj, H, KV,
                   "language_model.model.layers.%u.self_attn.k_proj", i);
    err |= need_q4(e, tbl, n, &l->v_proj, H, KV,
                   "language_model.model.layers.%u.self_attn.v_proj", i);
    err |= need_q4(e, tbl, n, &l->r_proj, H, e->n_heads * e->d_rel,
                   "language_model.model.layers.%u.self_attn.r_proj", i);
    err |= need_q4(e, tbl, n, &l->gate_proj, H, Q,
                   "language_model.model.layers.%u.self_attn.gate_proj", i);
    err |= need_q4(e, tbl, n, &l->o_proj, Q, H,
                   "language_model.model.layers.%u.self_attn.o_proj", i);
    err |= need_q4(e, tbl, n, &l->sink_proj, H, e->n_heads,
                   "language_model.model.layers.%u.self_attn.sink_proj", i);

    err |= need_w(e, tbl, n, &l->q_scale,
                  "language_model.model.layers.%u.self_attn.q_scale", i);
    err |= need_w(e, tbl, n, &l->rel_scale,
                  "language_model.model.layers.%u.self_attn.rel_scale", i);
    err |= need_w(e, tbl, n, &l->rel_proj,
                  "language_model.model.layers.%u.self_attn.rel_proj", i);

    if (l->is_sliding) {
      err |= need_w(e, tbl, n, &l->k_sconv_w,
                    "language_model.model.layers.%u.self_attn.k_sconv.conv.weight", i);
      err |= need_w(e, tbl, n, &l->v_sconv_w,
                    "language_model.model.layers.%u.self_attn.v_sconv.conv.weight", i);
    } else {
      err |= need_w(e, tbl, n, &l->k_sconv_w,
                    "language_model.model.layers.%u.self_attn.k_sconv.static_weight", i);
      err |= need_w(e, tbl, n, &l->v_sconv_w,
                    "language_model.model.layers.%u.self_attn.v_sconv.static_weight", i);
      err |= need_q4(e, tbl, n, &l->k_sconv_proj, H, e->n_kv * 4u,
                     "language_model.model.layers.%u.self_attn.k_sconv.weight_proj", i);
      err |= need_q4(e, tbl, n, &l->v_sconv_proj, H, e->n_kv * 4u,
                     "language_model.model.layers.%u.self_attn.v_sconv.weight_proj", i);
    }
    err |= need_w(e, tbl, n, &l->attn_sconv_w,
                  "language_model.model.layers.%u.attn_sconv.conv.weight", i);
    err |= need_w(e, tbl, n, &l->mlp_sconv_w,
                  "language_model.model.layers.%u.mlp_sconv.conv.weight", i);

    if (l->is_loop) {
      static const char *const cnames[4] = {"attn", "k", "v", "mlp"};
      for (uint32_t c = 0; c < 4 && !err; ++c) {
        err |= need_w(e, tbl, n, &l->ctrl[c].down,
                      "language_model.model.layers.%u.controllers.%s.down_weight",
                      i, cnames[c]);
        err |= need_w(e, tbl, n, &l->ctrl[c].forget,
                      "language_model.model.layers.%u.controllers.%s.forget_weight",
                      i, cnames[c]);
        err |= need_w(e, tbl, n, &l->ctrl[c].gain,
                      "language_model.model.layers.%u.controllers.%s.gain_weight",
                      i, cnames[c]);
      }
    }

    err |= need_w(e, tbl, n, &l->router_w,
                  "language_model.model.layers.%u.mlp.gate_weight", i);
    err |= need_w(e, tbl, n, &l->router_bias,
                  "language_model.model.layers.%u.mlp.e_score_correction_bias", i);
    err |= need_w(e, tbl, n, &l->gw,
                  "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.weight", i);
    err |= need_w(e, tbl, n, &l->gs,
                  "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.scales", i);
    err |= need_w(e, tbl, n, &l->uw,
                  "language_model.model.layers.%u.mlp.switch_mlp.up_proj.weight", i);
    err |= need_w(e, tbl, n, &l->us,
                  "language_model.model.layers.%u.mlp.switch_mlp.up_proj.scales", i);
    err |= need_w(e, tbl, n, &l->dw,
                  "language_model.model.layers.%u.mlp.switch_mlp.down_proj.weight", i);
    err |= need_w(e, tbl, n, &l->ds,
                  "language_model.model.layers.%u.mlp.switch_mlp.down_proj.scales", i);
    char s2name[256];
    snprintf(s2name, sizeof s2name,
             "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.weight_scale_2", i);
    if (!find_w(tbl, n, s2name, &l->gs2)) {
      l->is_mxfp8 = 0;
      err |= need_w(e, tbl, n, &l->us2,
                    "language_model.model.layers.%u.mlp.switch_mlp.up_proj.weight_scale_2", i);
      err |= need_w(e, tbl, n, &l->ds2,
                    "language_model.model.layers.%u.mlp.switch_mlp.down_proj.weight_scale_2", i);
    } else {
      l->is_mxfp8 = 1;
    }
  }
  free(tbl);
  return err ? -1 : 0;
}

static int alloc_state(ink_engine *e) {
  uint32_t max_rows = e->options.chunk > 8 ? e->options.chunk : 8;
  uint32_t kv_c = e->n_kv * e->head_dim;
  size_t kv_conv_sz = (size_t)3u * kv_c * 4u;
  size_t h_conv_sz = (size_t)3u * e->hidden * 4u;
  uint32_t rb = kv_row_bytes(e);
  size_t slide_sz = (size_t)e->n_kv * e->ring_cap * rb;
  size_t glob_sz = (size_t)e->n_kv * e->options.capacity * rb;

  e->conv_bytes = 0;
  e->sliding_bytes = 0;
  for (uint32_t v = 0; v < e->num_visits; ++v) {
    visit_state *st = &e->state[v];
    int sliding = e->layer[e->visit_phys[v]].is_sliding;
    size_t kv_sz = sliding ? slide_sz : glob_sz;
    st->k_cache = alloc_zero_buf(e, kv_sz);
    st->v_cache = alloc_zero_buf(e, kv_sz);
    st->conv_k = alloc_zero_buf(e, kv_conv_sz);
    st->conv_v = alloc_zero_buf(e, kv_conv_sz);
    st->conv_attn = alloc_zero_buf(e, h_conv_sz);
    st->conv_mlp = alloc_zero_buf(e, h_conv_sz);
    if (!st->k_cache || !st->v_cache || !st->conv_k || !st->conv_v ||
        !st->conv_attn || !st->conv_mlp)
      return -1;
    e->conv_bytes += 2u * kv_conv_sz + 2u * h_conv_sz;
    if (sliding)
      e->sliding_bytes += 2u * slide_sz;
    if (e->options.batch_verify) {
      st->snap_k = alloc_zero_buf(e, 8u * kv_conv_sz);
      st->snap_v = alloc_zero_buf(e, 8u * kv_conv_sz);
      st->snap_attn = alloc_zero_buf(e, 8u * h_conv_sz);
      st->snap_mlp = alloc_zero_buf(e, 8u * h_conv_sz);
      if (!st->snap_k || !st->snap_v || !st->snap_attn || !st->snap_mlp)
        return -1;
    }
  }

  e->io_ids = alloc_zero_buf(e, (size_t)max_rows * 4u);
  e->dummy = alloc_zero_buf(e, 256);
  uint32_t max_lrows = e->options.batch_verify ? 8u : 1u;
  e->logits_buf = alloc_zero_buf(e, (size_t)max_lrows * e->unpadded_vocab * 2u);
  e->vocab_token = alloc_zero_buf(e, 64);
  e->vocab_winners = alloc_zero_buf(e, ((e->unpadded_vocab + 255u) / 256u) * 4u);
  e->vocab_seen = alloc_zero_buf(e, ((size_t)e->unpadded_vocab / 32u + 1u) * 4u);
  e->topk_p1_vals = alloc_zero_buf(e, (size_t)max_lrows * 64u * 64u * 4u);
  e->topk_p1_ids = alloc_zero_buf(e, (size_t)max_lrows * 64u * 64u * 4u);
  e->topk_p1_bad = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->topk_vals = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->topk_ids = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->topk_meta = alloc_zero_buf(e, (size_t)max_lrows * 4u);
  if (!e->io_ids || !e->dummy || !e->logits_buf || !e->vocab_token ||
      !e->vocab_winners || !e->vocab_seen || !e->topk_p1_vals ||
      !e->topk_p1_ids || !e->topk_p1_bad || !e->topk_vals || !e->topk_ids ||
      !e->topk_meta)
    return -1;

  e->seen = calloc(e->unpadded_vocab / 8u + 1u, 1);
  e->cands = malloc(INK_CANDIDATES * sizeof *e->cands);
  e->probs = malloc(INK_CANDIDATES * sizeof *e->probs);
  e->live = malloc((size_t)e->options.capacity * sizeof(uint32_t));
  e->ops = calloc(INK_MAX_OPS, sizeof *e->ops);
  e->chunks = malloc((QD_POSITION_LIMIT + 1u) * sizeof(uint32_t));
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof(double));
  if (!e->seen || !e->cands || !e->probs || !e->live || !e->ops || !e->chunks ||
      !e->chunk_s)
    return fail(e->error, sizeof e->error, "out of memory");
  return 0;
}

static int prewarm_inkling(ink_engine *e) {
  static const char *const kernels[] = {
      "clear_counts",
      "ink_embed_q4_norm", "ink_rmsnorm", "ink_copy_bf16", "ink_attn_res",
      "ink_attn_res_norm",
      "ink_msg_down", "ink_msg_apply_norm",
      "quant_affine_q4_r1", "quant_affine_q4_r2", "quant_affine_q4_r3",
      "quant_affine_q4_r4", "quant_affine_q4_r5", "quant_affine_q4_r6",
      "quant_affine_q4_r7", "quant_affine_q4_r8", "quant_affine_q4_nax",
      "affine_staged_q4", "affine_short_batch",
      "ink_sconv_static", "ink_sconv_dynamic", "ink_sconv_restore",
      "ink_prepare_heads_append", "ink_prepare_heads_append_q4",
      "kv_flash_prefill_d128_rel_sink_gate_bf16",
      "kv_flash_prefill_d128_rel_sink_gate_q4",
      "kv_decode_gqa3_d128_rel_sink_bf16",
      "kv_decode_gqa3_d128_rel_sink_q4",
      "kv_decode_gqa3_d128_rel_sink_gate_bf16",
      "kv_decode_gqa3_d128_rel_sink_gate_q4",
      "kv_decode_multirow_d128_rel_sink_bf16",
      "kv_decode_multirow_d128_rel_sink_q4",
      "kv_decode_multirow_d128_rel_sink_gate_bf16",
      "kv_decode_multirow_d128_rel_sink_gate_q4",
      "kv_decode_reduce_gate_d128",
      "ink_moe_route_logits", "ink_moe_route_topk",
      "quant_moe_nvfp4_glu_r1", "quant_moe_nvfp4_down_r1",
      "quant_moe_mxfp8_glu_r1", "quant_moe_mxfp8_down_r1",
      "ink_moe_group_sort",
      "quant_moe_nvfp4_glu_grouped_small", "quant_moe_nvfp4_down_grouped_small",
      "quant_moe_mxfp8_glu_grouped_small", "quant_moe_mxfp8_down_grouped_small",
      "ink_moe_nvfp4_glu_grouped", "ink_moe_nvfp4_down_grouped",
      "ink_moe_mxfp8_glu_grouped", "ink_moe_mxfp8_down_grouped",
      "ink_moe_combine_slots",
      "vocab_argmax", "vocab_argmax_rows_p1", "vocab_argmax_rows_p2",
      "vocab_topk_pass1", "vocab_topk_pass2",
  };
  if (stage_compile_pipelines(kernels, (uint32_t)(sizeof kernels / sizeof *kernels)))
    return fail(e->error, sizeof e->error, "cannot compile Inkling2 pipelines");
  if (e->dspark) {
    uint32_t dkn = 0;
    const char *const *dk = qd_dspark_kernels(&dkn);
    if (stage_compile_pipelines(dk, dkn))
      return fail(e->error, sizeof e->error, "cannot compile DSpark pipelines");
  }
  if (stage_warm_residency() < 0)
    return fail(e->error, sizeof e->error, "cannot warm Inkling2 residency");

  // Warm greedy R=1..8 verify variants (and restore / DSpark variants).
  uint32_t max_r = e->options.batch_verify ? 8u : 1u;
  int cap_ds = e->dspark ? 1 : 0;
  uint32_t cnt = 0;
  for (uint32_t r = 1; r <= max_r; ++r) {
    if (build_forward(e, 0, r, 2, r > 1, cap_ds, e->ops, INK_MAX_OPS, &cnt))
      return -1;
    ink_variant *v = find_variant(e, e->ops, cnt, NULL);
    if (!v || prepare_variant(e, v, e->ops, cnt))
      return -1;
  }
  if (e->options.batch_verify && !e->dspark) {
    if (build_restore(e, 1, e->ops, INK_MAX_OPS, &cnt))
      return -1;
    ink_variant *v = find_variant(e, e->ops, cnt, NULL);
    if (!v || prepare_variant(e, v, e->ops, cnt))
      return -1;
  }
  if (e->dspark && e->options.batch_verify) {
    // Prewarm initial draft (commit=0) + common commit+draft variants so
    // slot-0/slot-1 overlap engages from the very first speculative block!
    for (uint32_t rest = 0; rest <= 1u; ++rest) {
      for (uint32_t cr = 0; cr <= e->ds_max_drafts + 1u; ++cr) {
        if (rest && !cr)
          continue;
        ds_owed o = {.restore_keep = rest ? 1u : 0u, .commit_pos = 0, .commit_rows = cr};
        if (build_dspark_block(e, &o, 64, e->ds_max_drafts, NULL, e->ops,
                               INK_MAX_OPS, &cnt))
          return -1;
        ink_variant *v = find_variant(e, e->ops, cnt, NULL);
        if (!v || prepare_variant(e, v, e->ops, cnt))
          return -1;
      }
    }
  }
  return 0;
}

static void inkling2_close(qd_adapter *a) {
  ink_engine *e = (ink_engine *)a;
  if (!e)
    return;
  qd_dspark_free(e->dspark);
  qd_weights_free(e->backbone);
  if (e->opened)
    stage_close();
  for (uint32_t i = 0; i < e->pool_count; ++i)
    free(e->pools[i].handles);
  free(e->pools);
  for (uint32_t i = 0; i < INK_VARIANTS; ++i) {
    free(e->variants[i].ops);
    free(e->variants[i].plan);
  }
  free(e->copy.ids);
  free(e->copy.latest);
  free(e->seen);
  free(e->cands);
  free(e->probs);
  free(e->live);
  free(e->ops);
  free(e->chunks);
  free(e->chunk_s);
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
    free(e->snaps[i].ids);
    free(e->snaps[i].conv_data);
    free(e->snaps[i].sliding_data);
    free(e->snaps[i].dspark_local);
    free(e->snaps[i].logits);
  }
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    drop_park(&e->parks[i]);
  free(e);
}

static qd_adapter *inkling2_open(const char *directory, const char *metallib,
                                 const qd_engine_options *options, char *error,
                                 size_t error_size) {
  if (options->dflash_dir) {
    fail(error, error_size, "DFlash2 is not supported with Inkling2");
    return NULL;
  }
  if (options->depth > QD_DSPARK_MAX_SLOTS) {
    fail(error, error_size, "Inkling2 DSpark supports --mtp 1..%u",
         QD_DSPARK_MAX_SLOTS);
    return NULL;
  }
  ink_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (e->options.depth > 0)
    e->options.batch_verify = 1;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 512;
  if (!e->options.capacity || e->options.capacity > QD_POSITION_LIMIT)
    e->options.capacity = 32768;
  e->scratch_limit =
      e->options.scratch_limit ? e->options.scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->variant_limit =
      (e->options.variant_limit >= 8 && e->options.variant_limit <= INK_VARIANTS)
          ? e->options.variant_limit
          : INK_VARIANTS;
  for (uint32_t i = 0; i < INK_VARIANTS; ++i)
    e->variants[i].saved = e->variants[i].reuse = -1;

  if (load_config(e, directory)) {
    fail(error, error_size, "%s", e->error);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }
  if (stage_open(metallib)) {
    fail(error, error_size, "cannot open Metal library %s", metallib);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }
  e->opened = 1;

  double t0 = now();
  if (!(e->backbone = qd_weights_bind(directory, QD_BACKBONE, e->error,
                                      sizeof e->error)) ||
      bind_weights(e) || alloc_state(e)) {
    fail(error, error_size, "%s", e->error);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }

  // Load standalone DSpark sidecar (mtp.safetensors) when batch_verify or --mtp N.
  if (e->options.depth || (e->options.batch_verify && !e->options.no_dspark)) {
    e->dspark_lm = (qd_dspark_lm){
        .w = e->lm_head.w,
        .s = e->lm_head.s,
        .b = e->lm_head.b,
        .k = e->hidden,
        .vocab = e->unpadded_vocab,
        .logit_cap = e->logit_cap,
    };
    qd_dspark_init ds_init = {
        .max_rows = e->options.chunk > 8 ? e->options.chunk : 8,
        .capacity = e->options.capacity,
        .kv_cache_q4 = e->options.kv_cache_q4,
        .dummy = e->dummy,
        .vocab_seen = e->vocab_seen,
    };
    char ds_err[512] = {0};
    e->dspark = qd_dspark_open(directory, &e->dspark_lm, &ds_init, ds_err,
                               sizeof ds_err);
    if (!e->dspark && (ds_err[0] || e->options.depth > 0)) {
      fail(error, error_size, "%s",
           ds_err[0] ? ds_err
                     : "Inkling2 --mtp requires mtp.safetensors in model folder");
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
    if (e->dspark) {
      uint32_t trained = qd_dspark_block_size(e->dspark) - 1u;
      e->ds_max_drafts =
          (e->options.depth > 0 && e->options.depth < trained) ? e->options.depth
                                                               : trained;
      e->ds_anchor_embed = alloc_zero_buf(e, (size_t)e->hidden * 2u);
      if (!e->ds_anchor_embed) {
        fail(error, error_size, "%s", e->error);
        inkling2_close((qd_adapter *)e);
        return NULL;
      }
      e->ds_local_bytes = qd_dspark_local_bytes(e->dspark);
      if (e->options.depth > 0)
        e->options.batch_verify = 1;
    }
  }
  e->bind_s = now() - t0;

  if (e->options.prewarm) {
    double tp = now();
    if (prewarm_inkling(e)) {
      fail(error, error_size, "%s", e->error);
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
    e->prewarm_variants = variants_count(e);
  }
  return (qd_adapter *)e;
}

static int inkling2_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                             uint32_t tokens, uint32_t *out,
                             qd_engine_result *r) {
  ink_engine *e = (ink_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!count || !tokens || count + tokens - 1 > e->options.capacity)
    return fail(e->error, sizeof e->error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->vocab_size)
      return fail(e->error, sizeof e->error, "token ID outside vocabulary");

  e->failed = 1;
  forget_reuse(e);
  e->sampling = 0;
  if (e->used) {
    double tr = now();
    reset_conv_state(e);
    r->reset_s = now() - tr;
  }
  e->used = 1;

  uint32_t n_chunks = 0;
  uint32_t chunk_sz = e->options.chunk;
  for (uint32_t i = 0; i < count; i += chunk_sz)
    e->chunks[n_chunks++] = count - i < chunk_sz ? count - i : chunk_sz;
  r->chunks = n_chunks;

  double start = now();
  uint32_t done = 0;
  for (uint32_t c = 0; c < n_chunks; ++c) {
    double tc0 = now();
    int last = (c + 1 == n_chunks);
    uint32_t rem_after = count - (done + e->chunks[c]);
    if (run_prefill_chunk(e, ids + done, e->chunks[c], last, rem_after,
                          last ? &out[0] : NULL))
      return -1;
    e->chunk_s[c] = now() - tc0;
    done += e->chunks[c];
  }
  double first_at = now();
  r->first_id_s = first_at - start;

  double gpu0 = e->gpu_seconds;
  uint32_t ov0 = e->overlapped;
  if (copy_init(e, e->options.copy_gram, e->options.copy_limit, ids, count,
                count + tokens))
    return -1;
  uint32_t gen = 0;
  if (decode_loop(e, out[0], tokens, out, NULL, NULL, NULL, 0, &gen, r->mtp))
    return -1;
  r->generated = gen;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  r->overlapped = e->overlapped - ov0;
  r->copy[0] = e->copy.blocks;
  r->copy[1] = e->copy.proposed;
  r->copy[2] = e->copy.accepted;
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->scratch_bytes;
  r->chunk_seconds = e->chunk_s;
  e->failed = 0;
  return 0;
}

static int inkling2_stream(qd_adapter *a, const qd_engine_request *q,
                           qd_engine_result *r) {
  ink_engine *e = (ink_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  uint32_t count = q->count, tokens = q->max_tokens;
  if (!count || !tokens || count + tokens - 1 > e->options.capacity)
    return fail(e->error, sizeof e->error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (q->ids[i] >= e->vocab_size)
      return fail(e->error, sizeof e->error, "token ID outside vocabulary");

  e->sampling = q->sampling && q->sampling->temperature > 0.f;
  if (e->sampling) {
    e->sample = *q->sampling;
    reset_seen(e);
  }

  double begin = now();
  uint32_t from = 0, first = 0;
  int have_first = 0;
  r->reuse_source = QD_REUSE_NONE;

  if (q->reuse && e->used) {
    // 1. Check live resident state first (strict prefix or exact repeat).
    if (e->live_len > 0 && e->live_len < count &&
        !memcmp(e->live, q->ids, (size_t)e->live_len * sizeof(uint32_t))) {
      from = e->live_len;
      r->reused = from;
      r->reuse_source = QD_REUSE_LIVE;
    } else {
      // 2. Check exact or prefix snapshots in memory.
      int best_s = -1;
      for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
        if (!e->snaps[i].valid || e->snaps[i].len > count)
          continue;
        if (!memcmp(e->snaps[i].ids, q->ids,
                    (size_t)e->snaps[i].len * sizeof(uint32_t))) {
          if (best_s < 0 || e->snaps[i].len > e->snaps[best_s].len)
            best_s = (int)i;
        }
      }
      if (best_s >= 0 && e->snaps[best_s].len == count) {
        ink_snapshot *s = &e->snaps[best_s];
        copy_conv_all(e, s->conv_data, 0);
        copy_sliding_all(e, s->sliding_data, 0);
        if (e->dspark && s->dspark_local)
          qd_dspark_copy_local(e->dspark, s->dspark_local, 0);
        e->pos = s->len;
        from = s->len;
        first = e->sampling && s->has_logits
                    ? draw_from_logits(e, s->logits, NULL, 0, 0)
                    : s->first;
        have_first = 1;
        r->reused = from;
        r->reuse_source = QD_REUSE_EXACT;
      } else if (best_s >= 0) {
        ink_snapshot *s = &e->snaps[best_s];
        copy_conv_all(e, s->conv_data, 0);
        copy_sliding_all(e, s->sliding_data, 0);
        if (e->dspark && s->dspark_local)
          qd_dspark_copy_local(e->dspark, s->dspark_local, 0);
        e->pos = s->len;
        from = s->len;
        r->reused = from;
        r->reuse_source = QD_REUSE_SNAPSHOT;
      } else if (e->options.park_count) {
        // 3. Check parked conversations.
        int best_p = -1;
        for (uint32_t i = 0; i < INK_MAX_PARKED; ++i) {
          if (!e->parks[i].valid || e->parks[i].len >= count)
            continue;
          if (!memcmp(e->parks[i].ids, q->ids,
                      (size_t)e->parks[i].len * sizeof(uint32_t))) {
            if (best_p < 0 || e->parks[i].len > e->parks[best_p].len)
              best_p = (int)i;
          }
        }
        double tp0 = now();
        // The selected entry can also be the eviction victim. Detach it
        // before parking the outgoing conversation, even with one slot.
        ink_parked selected = {0};
        if (best_p >= 0) {
          selected = e->parks[best_p];
          e->parks[best_p] = (ink_parked){0};
        }
        if (e->live_len >= INK_PARK_MIN)
          park_live(e);
        forget_reuse(e);
        if (best_p >= 0) {
          ink_parked *p = &selected;
          copy_conv_all(e, p->conv_data, 0);
          copy_sliding_all(e, p->sliding_data, 0);
          copy_global_kv(e, p->global_data, p->len, 0);
          if (e->dspark) {
            if (p->dspark_local)
              qd_dspark_copy_local(e->dspark, p->dspark_local, 0);
            if (p->dspark_global)
              qd_dspark_copy_global(e->dspark, p->dspark_global, p->len, 0);
          }
          e->pos = p->len;
          from = p->len;
          r->reused = from;
          r->reuse_source = QD_REUSE_PARKED;
          drop_park(p);
        }
        r->park_s = now() - tp0;
      }
    }
  }

  e->failed = 1;
  if (from == 0) {
    forget_reuse(e);
    double tr = now();
    reset_conv_state(e);
    r->reset_s = now() - tr;
  }
  e->used = 1;

  if (!have_first) {
    uint32_t rem = count - from;
    uint32_t n_chunks = 0, chunk_sz = e->options.chunk;
    for (uint32_t i = 0; i < rem; i += chunk_sz)
      e->chunks[n_chunks++] = rem - i < chunk_sz ? rem - i : chunk_sz;
    r->chunks = n_chunks;
    uint32_t done = from;
    for (uint32_t c = 0; c < n_chunks; ++c) {
      double tc0 = now();
      int last = (c + 1 == n_chunks);
      uint32_t rem_after = count - (done + e->chunks[c]);
      if (run_prefill_chunk(e, q->ids + done, e->chunks[c], last, rem_after,
                            last ? &first : NULL))
        return -1;
      e->chunk_s[c] = now() - tc0;
      done += e->chunks[c];
    }
    r->chunk_seconds = e->chunk_s;
    const uint16_t *logits = stage_data(e->logits_buf);
    if (q->reuse)
      take_snapshot(e, q->ids, count, first, logits);
    if (e->sampling && logits)
      first = draw_from_logits(e, logits, NULL, 0, 0);
  }

  double first_at = now();
  r->first_id_s = first_at - begin;
  double gpu0 = e->gpu_seconds;
  uint32_t ov0 = e->overlapped;

  uint32_t *out = malloc((size_t)tokens * sizeof(uint32_t));
  if (!out)
    return fail(e->error, sizeof e->error, "out of memory");
  if (copy_init(e, e->options.copy_gram, e->options.copy_limit, q->ids, count,
                count + tokens)) {
    free(out);
    return -1;
  }

  uint32_t gen = 0;
  int st = decode_loop(e, first, tokens, out, q->emit, q->context, q->stops,
                       q->stop_count, &gen, r->mtp);
  if (st) {
    free(out);
    forget_reuse(e);
    return -1;
  }

  r->generated = gen;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  r->overlapped = e->overlapped - ov0;
  r->copy[0] = e->copy.blocks;
  r->copy[1] = e->copy.proposed;
  r->copy[2] = e->copy.accepted;
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->scratch_bytes;
  if (gen > 0 && e->pos == count + gen - 1) {
    memcpy(e->live, q->ids, (size_t)count * sizeof(uint32_t));
    memcpy(e->live + count, out, (size_t)(gen - 1) * sizeof(uint32_t));
    e->live_len = e->pos;
  } else {
    e->live_len = 0;
  }
  free(out);
  r->parked_bytes = parked_total(e, &r->parked);
  e->failed = 0;
  return 0;
}

static uint32_t inkling2_capacity(const qd_adapter *a) {
  return ((const ink_engine *)a)->options.capacity;
}

static double inkling2_warm(qd_adapter *a) {
  return a ? stage_warm_residency() : -1.0;
}

static const char *inkling2_error(const qd_adapter *a) {
  return ((const ink_engine *)a)->error;
}

static const char *inkling2_draft_mode(const qd_adapter *a) {
  const ink_engine *e = (const ink_engine *)a;
  if (e->dspark && e->options.batch_verify)
    return e->options.copy_gram ? "dspark+copy" : "dspark";
  return (e->options.copy_gram && e->options.batch_verify) ? "copy" : "plain";
}

const qd_adapter_ops qd_inkling2_adapter_ops = {
    .arch = QD_ARCH_INKLING2,
    .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_NVFP4 | QD_CAP_COPIES | QD_CAP_DSPARK,
    .name = "inkling2_loop",
    .open = inkling2_open,
    .close = inkling2_close,
    .generate = inkling2_generate,
    .stream = inkling2_stream,
    .capacity = inkling2_capacity,
    .warm = inkling2_warm,
    .error = inkling2_error,
    .draft_mode = inkling2_draft_mode,
};
