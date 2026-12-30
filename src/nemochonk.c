// Mistral 5 NemoChonk adapter (QD_ARCH_MISTRAL5) over a converted checkpoint,
// an MLX export or Nano GGUF (docs/nemochonk.md): the
// embedding, 40 blocks of GDP or sparse attention with a dense or latent-MoE
// FFN on three residual streams, the readout and the output head, on the
// shared Metal 4 runtime (stage_device.m), the barrier planner
// (decode_graph.c) and the merged kernel emitters (src/nemochonk_*.c), wired
// by the Metal-free graph builder (src/nemochonk_graph.c) the planner shares.
//
// Text streams without MTP can resume at the prompt checkpoint, never
// at state a decode step wrote, and replay the rest as prefill, so a reused
// reply equals a cold one. The attention KV and FP8 indexer rows below the
// prompt remain in place.
// With park_count, a conversation another request would overwrite moves to
// host memory and comes back when its IDs return (src/nemochonk_park.c).
// Fixed-ID requests reset. GGUF companions add MTP and image input.
#include "adapter.h"
#include "affine_format.h"
#include "verify_width.h"
#include "checkpoint.h"
#include "copy_draft.h"
#include "docs_url.h"
#include "graph_cache.h"
#include "growing_kv.h"
#include "logit_sampler.h"
#include "mistral5_config.h"
#include "nemochonk_embedding.h"
#include "nemochonk_graph.h"
#include "nemochonk_mtp.h"
#include "vision.h"
#include "nemochonk_park.h"
#include "nemochonk_experts.h"
#include "nemochonk_prefix.h"
#include "stage_device.h"
#include "turn_state.h"
#include "weights_bind.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
  NK_VARIANTS = 64,
  NK_AHEAD = 8, // uses per expert from which a prompt chunk needs most of them
  NK_SPLIT_VARIANTS = 512, // every step is some 60 graphs
  NK_DEFAULT_CAPACITY = 32768,
  NK_DEFAULT_CHUNK = 512,
};

typedef struct {
  qd_engine_options options;
  qs_sampler *sampler;
  nk_forward f;
  m5_config c;
  m5_converted conv;
  qd_checkpoint *ck;
  qd_weights *weights, *head; // head: a converted or MLX checkpoint's own, with MTP
  const qd_bound_tensor **by_name; // of both
  uint32_t bound;
  nk_input input;
  int opened, failed;
  double bind_s, prewarm_s;
  uint64_t state_bytes, conv_bytes;
  uint32_t tap_buffer;
  uint32_t pos;
  nk_prefix prefix;
  nk_park_store park;
  qd_growing_kv kv; // target keys, values and FP8 index keys

  // Some experts stay on the SSD (options.expert_bytes, docs/ssd-experts.md).
  nk_expert_map experts;
  qd_expert_store *store;
  qd_expert_stats seen; // at the end of the last request
  uint32_t *table[M5_MAX_BLOCKS]; // each expert layer's records, of a converted checkpoint

  // Copied drafts (options.copy_gram): the proposer and the prompt and
  // consumed IDs it searches.
  nk_mtp *mtp;
  qd_copier copier;
  uint32_t *history;

  qd_op *ops;
  qd_graph_cache cache;
  double gpu_seconds;

  double *chunk_s;
} nk_engine;

static int drafting(const nk_engine *e) {
  return e->options.depth || e->copier.gram;
}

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

#define EFAIL(e, ...) fail((e)->f.error, sizeof (e)->f.error, __VA_ARGS__)

// ---- Weights ---------------------------------------------------------------

static int by_tensor_name(const void *a, const void *b) {
  const qd_bound_tensor *const *p = a, *const *q = b;
  return strcmp((*p)->name, (*q)->name);
}

static int bind_weights(nk_engine *e, int own_head) {
  e->weights = qd_weights_bind_selected(e->ck, QD_BACKBONE,
                                        e->options.expert_bytes ? nk_resident_split : nk_resident,
                                        e->f.error, sizeof e->f.error);
  if (!e->weights)
    return -1;
  // The head stays in memory when the target's experts do not.
  if (own_head &&
      !(e->head = qd_weights_bind_selected(e->ck, e->conv.mlx ? QD_BACKBONE : QD_MTP, nk_own_head,
                                           e->f.error, sizeof e->f.error)))
    return -1;
  uint32_t trunk = qd_weights_count(e->weights);
  uint32_t n = e->bound = trunk + (own_head ? qd_weights_count(e->head) : 0);
  e->by_name = calloc(n, sizeof *e->by_name);
  if (!e->by_name)
    return EFAIL(e, "out of memory");
  for (uint32_t i = 0; i < n; ++i)
    e->by_name[i] = i < trunk ? qd_weights_tensor(e->weights, i)
                              : qd_weights_tensor(e->head, i - trunk);
  qsort(e->by_name, n, sizeof *e->by_name, by_tensor_name);
  return 0;
}

static int bind_input(nk_engine *e) {
  const m5_quant bf16 = {0};
  const m5_quant *q = e->c.gguf ? &bf16 : m5_converted_matrix(&e->conv, "tok_embeddings");
  if (!q)
    return EFAIL(e, "missing token embedding layout");
  e->input.vocab = e->f.vocab;
  e->input.capacity = qd_work_rows(e->options.chunk, drafting(e) ? NCR_DECODE_ROWS : 1u,
                                   e->f.capacity);
  uint32_t h[NK_TABLES] = {0};
  for (uint32_t i = 0; i < qd_checkpoint_count(e->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(e->ck, i);
    int part = nk_input_table(t->name);
    if (part < 0)
      continue;
    const char *name = qd_checkpoint_shard(e->ck, t->shard);
    int fd = openat(qd_checkpoint_directory(e->ck), name, O_RDONLY);
    if (fd < 0)
      return EFAIL(e, "%s: %s", name, strerror(errno));
    nk_input_view *v = &e->input.view[part];
    int st = nk_input_map(v, fd, t, e->input.vocab);
    close(fd);
    if (st)
      return EFAIL(e, "cannot map %s", t->name);
    int buffer = stage_buffer(v->stride * e->input.capacity);
    if (buffer <= 0 || !(v->chunk = stage_data((unsigned)buffer)))
      return EFAIL(e, "cannot allocate input rows for %s", t->name);
    h[part] = (uint32_t)buffer;
  }
  if (e->c.gguf)
    h[NK_SCALES] = h[NK_BIASES] = h[NK_CODES]; // one BF16 table
  if (!h[NK_CODES] || !h[NK_SCALES] || !h[NK_BIASES])
    return EFAIL(e, "incomplete token embedding table");
  e->f.embed = (qd_matrix){.weight = h[NK_CODES], .scales = h[NK_SCALES],
                             .biases = h[NK_BIASES], .bits = q->bits, .group = q->group};
  return 0;
}

static const qd_bound_tensor *lookup(nk_engine *e, const char *name) {
  qd_bound_tensor key = {.name = name};
  const qd_bound_tensor *needle = &key;
  const qd_bound_tensor *const *t = bsearch(&needle, e->by_name, e->bound, sizeof *e->by_name,
                                            by_tensor_name);
  return t ? *t : NULL;
}

static int need(nk_engine *e, uint32_t *out, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  m5_place at;
  if (e->conv.mlx && m5_mlx_name(&e->c, name, &at))
    return EFAIL(e, "no MLX name for %s", name);
  const qd_bound_tensor *t = lookup(e, e->conv.mlx ? at.name : name);
  if (!t)
    return EFAIL(e, "missing NemoChonk tensor %s", name);
  *out = t->handle;
  return 0;
}

// A matrix STEM: STEM.weight, .scales and .biases at the quant map's bits and
// group, or STEM.weight alone in BF16 (bits 0).
static int need_matrix(nk_engine *e, qd_matrix *m, const char *fmt, ...) {
  char stem[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(stem, sizeof stem, fmt, ap);
  va_end(ap);
  if (e->c.gguf) {
    char name[272];
    snprintf(name, sizeof name, "%s.weight", stem);
    const qd_bound_tensor *t = lookup(e, name);
    if (!t)
      return EFAIL(e, "missing NemoChonk tensor %s", name);
    *m = (qd_matrix){.weight = t->handle, .scales = t->handle, .biases = t->handle,
                     .bits = t->dtype == QD_TYPE_BF16 ? 0 : t->dtype, .group = 64};
    return 0;
  }
  const m5_quant *q = m5_converted_matrix(&e->conv, stem);
  if (!q)
    return EFAIL(e, "no format for the matrix %s", stem);
  *m = (qd_matrix){.bits = q->bits, .group = q->group};
  return need(e, &m->weight, "%s.weight", stem) ||
         (q->bits &&
          (need(e, &m->scales, "%s.scales", stem) || need(e, &m->biases, "%s.biases", stem)));
}

// ---- Saved graph variants (src/graph_cache.c) -------------------------------

static int submit_ops(nk_engine *e, const qd_op *ops, uint32_t count) {
  return qd_graph_cache_run(&e->cache, ops, count, &e->gpu_seconds, e->f.error,
                            sizeof e->f.error);
}

// The first row of STEM in the matrix that holds it.
static uint32_t first_row(const nk_engine *e, const char *layer, const char *stem) {
  char name[256];
  m5_place at = {0};
  snprintf(name, sizeof name, "%s.%s", layer, stem);
  if (e->conv.mlx)
    m5_mlx_name(&e->c, name, &at);
  return at.row;
}

static int bind_connection(nk_engine *e, ncr_connection *c, uint32_t layer,
                           const char *branch) {
  return need(e, &c->read, "layers.%u.%s_connection.reader.read_logit", layer, branch) ||
         need(e, &c->norm, "layers.%u.%s_norm.weight", layer, branch) ||
         need(e, &c->write, "layers.%u.%s_connection.writer.write_logit", layer, branch) ||
         need(e, &c->keep, "layers.%u.%s_connection.writer.discount.retention_logit", layer,
              branch);
}

// ---- Experts on the SSD ------------------------------------------------------

static int expert_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  (void)context;
  int h = stage_buffer(bytes);
  *data = h > 0 ? stage_data((unsigned)h) : NULL;
  *handle = h > 0 ? (uint32_t)h : 0;
  return *data ? 0 : -1;
}

// The kernels find a packed expert through its record.
static void expert_placed(void *context, uint32_t layer, uint32_t expert, const uint64_t *at) {
  nk_engine *e = context;
  if (!e->table[layer])
    return;
  const qd_expert_files *f = &e->experts.files;
  uint32_t *r = e->table[layer] + (size_t)expert * NCM_RECORD;
  uint32_t size = f->size[(size_t)layer * f->experts + expert];
  memset(r, 0, NCM_RECORD * sizeof *r);
  if (!at)
    return;
  r[NCM_REC_BITS] = size + 2u;
  r[NCM_REC_UP] = (uint32_t)(at[0] / 4);
  r[NCM_REC_UP_SB] = (uint32_t)(at[1] / 2);
  r[NCM_REC_DOWN] = (uint32_t)((at[0] + f->bytes[size][0] / 2) / 4);
  r[NCM_REC_DOWN_SB] = (uint32_t)((at[1] + f->bytes[size][1] / 2) / 2);
}

static int open_store(nk_engine *e) {
  if (nk_expert_map_open(&e->c, &e->conv, e->ck, &e->experts, e->f.error, sizeof e->f.error))
    return -1;
  uint32_t E = e->experts.files.experts;
  for (uint32_t l = 0; l < e->experts.files.layers && !e->conv.mlx && !e->c.gguf; ++l) {
    int h = stage_buffer((size_t)E * NCM_RECORD * 4u);
    if (h <= 0)
      return EFAIL(e, "cannot allocate an expert table");
    e->f.block[e->experts.block[l]].moe.table = (uint32_t)h;
    e->table[l] = stage_data((unsigned)h);
    memset(e->table[l], 0, (size_t)E * NCM_RECORD * 4u);
  }
  qd_expert_host host = {e, expert_buffer, expert_placed};
  e->store = qd_expert_store_open(&e->experts.files, e->options.expert_bytes, &host, e->f.error,
                                  sizeof e->f.error);
  return e->store ? 0 : -1;
}

static void bind_split_experts(nk_engine *e, ncm_weights *w, uint32_t layer) {
  if (e->c.gguf) {
    w->up_codes = qd_expert_store_buffer(e->store, layer, 0);
    w->down_codes = qd_expert_store_buffer(e->store, layer, 1);
    w->up_ggml = e->experts.ggml[layer][0];
    w->down_ggml = e->experts.ggml[layer][1];
    w->up_stride = (uint32_t)e->experts.files.bytes[0][0];
    w->down_stride = (uint32_t)e->experts.files.bytes[0][1];
    return;
  }
  uint32_t *codes[] = {&w->codes, &w->scales};
  uint32_t *mxfp4[] = {&w->up_codes, &w->up_scales, &w->down_codes, &w->down_scales};
  for (uint32_t p = 0; p < e->experts.files.parts; ++p)
    *(e->conv.mlx ? mxfp4 : codes)[p] = qd_expert_store_buffer(e->store, layer, p);
}

// MXFP4 and GGUF kernels index slots directly. Replace each expert ID in
// the decode list or grouped prompt runs with its slot in the pool.
static int load_experts(nk_engine *e, uint32_t layer, uint32_t rows, uint32_t mode) {
  uint32_t *picked = stage_data(e->f.picked), *ids = picked, step = 1;
  uint32_t count = rows * e->f.d.moe.topk;
  if (!(mode & NCR_DECODE)) { // runs: their count, then pairs that end in the expert
    count = picked[0];
    ids = picked + 2;
    step = 2;
    if (count > ncm_grouped_runs(&e->f.d.moe, rows))
      return EFAIL(e, "invalid expert plan");
  }
  uint32_t few[NCM_DECODE_ROWS * NCM_MAX_TOPK], *list = few;
  if (count > sizeof few / sizeof *few && !(list = malloc(count * sizeof *list)))
    return EFAIL(e, "out of memory");
  for (uint32_t i = 0; i < count; ++i)
    list[i] = ids[i * step];
  int st = qd_expert_store_load(e->store, layer, list, count, !(mode & NCR_DECODE));
  for (uint32_t i = 0; !st && (e->conv.mlx || e->c.gguf) && i < count; ++i)
    ids[i * step] = (uint32_t)(qd_expert_store_at(e->store, layer, list[i], 0) /
                               e->experts.files.bytes[0][0]);
  if (list != few)
    free(list);
  if (st || qd_expert_store_wait(e->store))
    return EFAIL(e, "cannot read experts of block %u: %s", e->experts.block[layer],
                 strerror(errno));
  return 0;
}

// A graph with cuts: [routing of layer 0][its mixer][its experts .. routing of
// layer 1][its mixer] .. The GPU runs a layer's mixer while the CPU looks at the
// routing and reads what is missing. Nothing on the GPU ever waits for the SSD.
static int run_split(nk_engine *e, const qd_op *ops, uint32_t count, uint32_t rows,
                     uint32_t mode) {
  const nk_forward *f = &e->f;
  uint32_t parts = f->cut_count + 1u;
  int busy[2] = {0, 0}, st = 0, sync = stage_profiling();
#define PART(i) ((i) ? f->cuts[(i)-1u] : 0u)
#define SIZE(i) (((i) < f->cut_count ? f->cuts[i] : count) - PART(i))
  // New graphs can only be recorded while the GPU is idle.
  for (uint32_t i = 0; i < parts && !sync && !st; ++i)
    st = qd_graph_cache_prepare(&e->cache, ops + PART(i), SIZE(i), e->f.error, sizeof e->f.error);
  stage_order_slots(1);
  for (uint32_t i = 0; i < parts && !st; ++i) {
    uint32_t slot = i & 1u; // mixers in slot 1
    if (sync) {
      st = submit_ops(e, ops + PART(i), SIZE(i));
    } else {
      if (busy[slot]) {
        busy[slot] = 0;
        st = qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->f.error,
                                      sizeof e->f.error);
      }
      qd_graph_variant *v = NULL;
      if (!st && (qd_graph_cache_encode_slot(&e->cache, slot, ops + PART(i), SIZE(i), &v,
                                             e->f.error, sizeof e->f.error) ||
                  stage_commit_slot(slot)))
        st = e->f.error[0] ? -1 : EFAIL(e, "cannot submit part %u of a step", i);
      if (!st) {
        qd_graph_cache_set_slot_in_flight(&e->cache, slot, v);
        busy[slot] = 1;
      }
    }
    // A long chunk needs most of the next layer's experts. Read them while the GPU
    // is busy with this layer's.
    if (!st && !slot && i < f->cut_count && !(mode & NCR_DECODE) &&
        rows * f->d.moe.topk >= NK_AHEAD * f->d.moe.experts &&
        qd_expert_store_ahead(e->store, i / 2u))
      st = EFAIL(e, "cannot read experts ahead: %s", strerror(errno));
    if (!st && slot) { // the mixer runs; its layer's routing came before it
      if (busy[0]) {
        busy[0] = 0;
        st = qd_graph_cache_wait_slot(&e->cache, 0, &e->gpu_seconds, e->f.error,
                                      sizeof e->f.error);
      }
      st = st || load_experts(e, i / 2u, rows, mode) ? -1 : 0;
    }
  }
#undef PART
#undef SIZE
  for (uint32_t slot = 0; slot < 2; ++slot)
    if (busy[slot] && qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->f.error,
                                               sizeof e->f.error))
      st = -1;
  if (st) // no read may still be under way when the next request reuses its slot
    (void)qd_expert_store_wait(e->store);
  stage_order_slots(0);
  return st;
}

#define M(dst, suffix) need_matrix(e, &(dst), "%s." suffix, layer)
#define V(dst, suffix) need(e, &(dst), "%s." suffix, layer)

// layer is layers.N, or mtp_layers.0 for the draft head.
static int bind_attention(nk_engine *e, nca_weights *w, const char *layer) {
  w->wk_row = first_row(e, layer, "attention.wk");
  w->wv_row = first_row(e, layer, "attention.wv");
  return M(w->wq, "attention.wq") || M(w->wk, "attention.wk") || M(w->wv, "attention.wv") ||
         M(w->wo, "attention.wo") || M(w->iq, "attention.indexer.wq_b") ||
         M(w->ik, "attention.indexer.wk") || M(w->iw, "attention.indexer.weights_proj") ||
         V(w->q_norm_w, "attention.indexer.q_input_norm.weight") ||
         V(w->q_norm_b, "attention.indexer.q_input_norm.bias") ||
         V(w->k_norm_w, "attention.indexer.k_norm.weight") ||
         V(w->k_norm_b, "attention.indexer.k_norm.bias");
}

// All but the experts and the readers of the residual streams.
static int bind_moe(nk_engine *e, ncm_weights *w, const char *layer) {
  return M(w->gate, "gate") || V(w->router_bias, "router_biases") ||
         M(w->down, "routed_expert_down_proj") || M(w->up, "routed_expert_up_proj") ||
         M(w->shared_w1, "shared_experts.w1") || M(w->shared_w2, "shared_experts.w2") ||
         V(w->latent_norm, "routed_expert_norm.weight") ||
         V(w->sc_norm, "shortcut_moe_pre_norm.weight");
}

// A layer's experts, all in memory, as a converted checkpoint or an export has them.
static int bind_experts(nk_engine *e, ncm_weights *w, const char *layer) {
  return e->conv.mlx ? V(w->up_codes, "experts.w1.weight") || V(w->up_scales, "experts.w1.scales") ||
                           V(w->down_codes, "experts.w2.weight") ||
                           V(w->down_scales, "experts.w2.scales")
                     : V(w->table, "experts.table") || V(w->codes, "experts.codes") ||
                           V(w->scales, "experts.scales");
}

static int bind_head(nk_engine *e, nk_mtp_weights *w) {
  const char *layer = "mtp_layers.0";
  w->embed = e->f.embed;
  w->head = e->f.head;
  return need_matrix(e, &w->join, "mtp_linear") || need(e, &w->embed_norm, "mtp_norm_e.weight") ||
         need(e, &w->hidden_norm, "mtp_norm_h.weight") || need(e, &w->norm, "mtp_norm.weight") ||
         V(w->attn_norm, "attention_norm.weight") || bind_attention(e, &w->attn, layer) ||
         V(w->moe.ffn_norm, "ffn_norm.weight") || bind_moe(e, &w->moe, layer) ||
         bind_experts(e, &w->moe, layer);
}
#undef M
#undef V

static int bind_roles(nk_engine *e) {
  nk_forward *f = &e->f;
  if (bind_input(e) || need_matrix(e, &f->head, "output") ||
      need(e, &f->readout, "wide_residual_readout.read_logit") ||
      need(e, &f->norm_f, "norm.weight"))
    return -1;
  for (uint32_t b = 0; b < e->c.blocks; ++b) {
    const m5_block *k = &e->c.block[b];
    nk_block *B = &f->block[b];
    uint32_t N = e->c.gguf ? b : k->mixer_sublayer;
    // An MoE block's weights sit under its mixer's sublayer, a dense FFN's
    // under its own.
    uint32_t F = e->c.gguf || k->ffn == M5_FFN_MOE ? N : k->ffn_sublayer;
    B->mixer = k->mixer == M5_MIXER_GDP ? NCR_MIX_GDP : NCR_MIX_ATTN;
    B->ffn = k->ffn == M5_FFN_MOE ? NCR_FFN_MOE : k->ffn == M5_FFN_DENSE ? NCR_FFN_DENSE
                                                                          : NCR_FFN_NONE;
    char layer[32];
    snprintf(layer, sizeof layer, "layers.%u", N); // an MoE block's FFN is there too
    if (bind_connection(e, &B->mix, N, "attention"))
      return -1;
#define M(dst, suffix) need_matrix(e, &(dst), "layers.%u." suffix, N)
#define V(dst, suffix) need(e, &(dst), "layers.%u." suffix, N)
    if (B->mixer == NCR_MIX_GDP) {
      ncg_weights *w = &B->gdp;
      if (M(w->wq, "attention.wq") || M(w->wk, "attention.wk") || M(w->wv, "attention.wv") ||
          M(w->wo_gate, "attention.wo_gate") || M(w->w_decay, "attention.w_decay") ||
          M(w->w_beta, "attention.w_beta") || M(w->wo, "attention.wo") ||
          V(w->conv_w, "attention.conv_w") || V(w->a_log, "attention.decay.A_log") ||
          V(w->dt_bias, "attention.decay.dt_bias") || V(w->o_norm, "attention.o_norm.weight"))
        return -1;
      w->row.wk = first_row(e, layer, "attention.wk");
      w->row.wv = first_row(e, layer, "attention.wv");
      w->row.wo_gate = first_row(e, layer, "attention.wo_gate");
      w->row.w_beta = first_row(e, layer, "attention.w_beta");
    } else if (bind_attention(e, &B->attn, layer)) {
      return -1;
    }
#undef M
#undef V
    if (B->ffn == NCR_FFN_NONE)
      continue;
    if (bind_connection(e, &B->ffn_conn, F, "ffn"))
      return -1;
#define M(dst, suffix) need_matrix(e, &(dst), "layers.%u." suffix, F)
#define V(dst, suffix) need(e, &(dst), "layers.%u." suffix, F)
    if (B->ffn == NCR_FFN_DENSE) {
      if (M(B->dense.w1, "ffn.ffn.w1") || M(B->dense.w2, "ffn.ffn.w2"))
        return -1;
      continue;
    }
    ncm_weights *w = &B->moe;
    if (bind_moe(e, w, layer) || V(w->sc_read, "shortcut_moe_reader.read_logit"))
      return -1;
    if (e->options.expert_bytes) {
      bind_split_experts(e, w, (uint32_t)e->experts.layer[b]);
    } else if (e->c.gguf) {
      qd_matrix up, down;
      if (M(up, "experts.w1") || M(down, "experts.w2"))
        return -1;
      w->up_codes = up.weight;
      w->down_codes = down.weight;
      w->up_ggml = up.bits - QD_TYPE_GGML;
      w->down_ggml = down.bits - QD_TYPE_GGML;
    } else if (bind_experts(e, w, layer)) {
      return -1;
    }
    // ncr_emit_block passes the FFN connection's reader in their place.
    w->ffn_read = w->ffn_norm = 0;
#undef M
#undef V
  }
  return 0;
}

static uint32_t zero_buf(nk_engine *e, size_t bytes) {
  int h = stage_buffer(bytes ? bytes : 16);
  if (h <= 0) {
    EFAIL(e, "cannot allocate %zu-byte buffer", bytes);
    return 0;
  }
  memset(stage_data((unsigned)h), 0, bytes ? bytes : 16);
  return (uint32_t)h;
}

static int alloc_state(nk_engine *e) {
  nk_forward *f = &e->f;
  const ncr_model_dims *d = &f->d;
  uint32_t cap = e->options.capacity;
  e->state_bytes = ncg_state_bytes(&d->gdp);
  e->conv_bytes = ncg_conv_bytes(&d->gdp);
  size_t row = (size_t)d->attn.head_dim * d->attn.kv_heads * 2;
  uint32_t layers = 0;
  for (uint32_t b = 0; b < f->blocks; ++b)
    layers += f->block[b].mixer != NCR_MIX_GDP;
  int kv = 0, index = 0;
  if (layers && cap > QD_KV_START) {
    e->kv = (qd_growing_kv){.name = "NemoChonk", .capacity = cap};
    kv = qd_kv_add(&e->kv, row, 1, 2u * layers);
    index = qd_kv_add(&e->kv, d->attn.index_dim, 1, layers);
    if (kv <= 0 || index <= 0 || qd_kv_reserve(&e->kv, QD_KV_START))
      return EFAIL(e, "cannot allocate NemoChonk conversation memory");
  }
  if (!(f->dummy = zero_buf(e, 256)))
    return -1;
  for (uint32_t b = 0; b < f->blocks; ++b) {
    nk_block *B = &f->block[b];
    if (B->mixer == NCR_MIX_GDP) {
      // Copy-draft verify blocks capture the state and conv window after
      // every row (NCR_CAPTURE); without copies the checkpoints are the dummy.
      uint32_t rows = drafting(e) ? NCR_DECODE_ROWS : 0u;
      B->gdp_cache = (ncg_cache){.state = zero_buf(e, e->state_bytes),
                                 .conv = zero_buf(e, e->conv_bytes),
                                 .state_ckpt = rows ? zero_buf(e, rows * e->state_bytes) : f->dummy,
                                 .conv_ckpt = rows ? zero_buf(e, rows * e->conv_bytes) : f->dummy,
                                 .dummy = f->dummy};
      if (!B->gdp_cache.state || !B->gdp_cache.conv || !B->gdp_cache.state_ckpt ||
          !B->gdp_cache.conv_ckpt)
        return -1;
    } else {
      // Position-major buffers. Only the four-byte scales stay fully backed.
      B->attn_cache = (nca_cache){
          .k = kv ? (uint32_t)kv : zero_buf(e, cap * row),
          .v = kv ? (uint32_t)kv + 1u : zero_buf(e, cap * row),
          .ik = index ? (uint32_t)index : zero_buf(e, (size_t)cap * d->attn.index_dim),
          .iks = zero_buf(e, (size_t)cap * 4), .cap = cap};
      if (kv) {
        kv += 2;
        ++index;
      }
      if (!B->attn_cache.k || !B->attn_cache.v || !B->attn_cache.ik || !B->attn_cache.iks)
        return -1;
    }
  }
  uint32_t V = f->vocab, blocks = (V + QD_ARGMAX_SPAN - 1) / QD_ARGMAX_SPAN;
  uint32_t vrows = drafting(e) ? NCR_DECODE_ROWS : 1u;
  if (drafting(e)) {
    if (!(f->row_vals = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(f->row_ids = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(f->row_tokens = zero_buf(e, (size_t)vrows * 4u)))
      return -1;
    if (!(e->history = malloc((size_t)cap * sizeof *e->history)))
      return EFAIL(e, "out of memory");
  }
  if (!(f->io_ids = zero_buf(e, (size_t)e->input.capacity * 4u)) ||
      !(f->logits = zero_buf(e, (size_t)vrows * V * 2u)) ||
      !(f->pairs = zero_buf(e, (size_t)blocks * 8u)) || !(f->token = zero_buf(e, 256)))
    return -1;
  // ncr_embed indexes the packed chunk in request order. Retain token IDs
  // in the caller for sampling, streaming, and prefix comparisons.
  uint32_t *indices = stage_data(f->io_ids);
  for (uint32_t i = 0; i < e->input.capacity; ++i)
    indices[i] = i;
  e->ops = calloc(NK_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc((QD_ENGINE_MAX_CAPACITY + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunk_s)
    return EFAIL(e, "out of memory");
  return 0;
}

// Zero the GDP state and conv windows; the attention caches are written at a
// position before any row reads it.
static void reset_state(nk_engine *e) {
  for (uint32_t b = 0; b < e->f.blocks; ++b)
    if (e->f.block[b].mixer == NCR_MIX_GDP) {
      memset(stage_data(e->f.block[b].gdp_cache.state), 0, e->state_bytes);
      memset(stage_data(e->f.block[b].gdp_cache.conv), 0, e->conv_bytes);
    }
  e->pos = 0;
}

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer(bytes);
}

// ---- Running ---------------------------------------------------------------

static int reserve_kv(nk_engine *e, uint32_t end) {
  return qd_kv_reserve(&e->kv, end)
             ? EFAIL(e, "cannot back NemoChonk conversation memory for %u positions", end)
             : 0;
}

static int run_rows(nk_engine *e, const uint32_t *ids, uint32_t rows, uint32_t mode, int want,
                    uint32_t *next, const qv_prompt *vision) {
  if (reserve_kv(e, e->pos + rows))
    return -1;
  if (nk_input_stage(&e->input, ids, rows))
    return EFAIL(e, "invalid input embedding rows");
  if (vision)
    nk_images_stage(&e->input, vision, e->pos, rows);
  uint32_t count = 0;
  if (nk_forward_build(&e->f, e->pos, rows, mode, want, e->ops, NK_MAX_OPS, &count) ||
      (e->store ? run_split(e, e->ops, count, rows, mode) : submit_ops(e, e->ops, count)))
    return -1;
  e->pos += rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->f.token);
    if (tok >= e->f.vocab)
      return EFAIL(e, "no finite logit");
    *next = tok;
  }
  return 0;
}

static int build_step(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  nk_engine *e = engine;
  return nk_forward_build(&e->f, pos, 1, NCR_DECODE, 1, ops, NK_MAX_OPS, count);
}

static int run_row_pipelined(nk_engine *e, uint32_t id, int has_next,
                             qd_step_pipeline *p, uint32_t *next) {
  if (stage_profiling() || e->store || e->mtp) {
    qd_step_discard(p);
    return run_rows(e, &id, 1, NCR_DECODE, 1, next, NULL);
  }
  // qd_step_run may encode the following row while this row runs.
  if (reserve_kv(e, e->pos + 1u + (has_next ? 1u : 0u))) {
    qd_step_discard(p);
    return -1;
  }
  if (nk_input_stage(&e->input, &id, 1)) {
    qd_step_discard(p);
    return EFAIL(e, "invalid input embedding rows");
  }
  if (qd_step_run(&e->cache, p, e->pos, has_next, build_step, e, e->ops, &e->gpu_seconds,
                  e->f.error, sizeof e->f.error))
    return -1;
  e->pos += 1u;
  uint32_t tok = *(const uint32_t *)stage_data(e->f.token);
  if (tok >= e->f.vocab) {
    qd_step_discard(p);
    return EFAIL(e, "no finite logit");
  }
  *next = tok;
  return 0;
}

static int check_request(nk_engine *e, const uint32_t *ids, uint32_t count, uint32_t tokens) {
  if (e->failed)
    return EFAIL(e, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return EFAIL(e, "request exceeds capacity %u", e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->f.vocab)
      return EFAIL(e, "token ID outside vocabulary");
  return 0;
}

// The head pairs the last position's normalized row with the next token.
static void keep_tail(nk_engine *e, uint32_t row) {
  size_t bytes = nk_tail_bytes(&e->f);
  memcpy(stage_data(e->f.tail), (const char *)stage_data(e->f.hidden) + row * bytes, bytes);
}

// Returns 1 when q->prefill_progress cancels at a chunk boundary. The GDP
// state has moved past the saved prefix, which is dropped.
static int prefill(nk_engine *e, const uint32_t *ids, uint32_t count,
                   const qd_engine_request *q, uint32_t *first, qd_engine_result *r) {
  // A debug tap describes the most recent forward. A checkpoint cannot
  // reproduce it without replaying the prompt.
  // Image features are not stored in a prefix.
  int reuse = q && q->reuse && !q->vision && !e->f.tap;
  uint32_t disk_mark = 0;
  int use_disk = 0;
  double t = now();
  if (reuse) {
    // A restored host or disk prefix can span several previously trimmed steps.
    if ((e->park.count || e->park.disk.store) && reserve_kv(e, count))
      return -1;
    int parked = nk_park_select(&e->park, &e->prefix, &e->f, stage_data, ids, count, r);
    if (parked < 0)
      return EFAIL(e, "cannot restore a parked NemoChonk conversation");
    uint32_t shared = r->shared;
    nk_prefix_resume(&e->prefix, &e->f, stage_data, ids, count, r);
    if (r->shared < shared)
      r->shared = shared;
    if (parked)
      r->reuse_source = QD_REUSE_PARKED;
    if (!r->reused && q->early_mark && !q->split_count && e->park.disk.store &&
        count > e->options.chunk) {
      uint32_t limit = count - 1u < 12288u ? count - 1u : 12288u;
      disk_mark = (limit / e->options.chunk) * e->options.chunk;
      use_disk = disk_mark > 0;
      if (use_disk) {
        double tp = now();
        uint32_t got = nk_park_disk_resume(&e->park, &e->f, stage_data, ids,
                                           disk_mark, e->options.chunk);
        if (got) {
          r->reused = got;
          if (got > r->shared)
            r->shared = got;
          r->reuse_source = QD_REUSE_PREFIX_DISK;
        }
        r->park_s += now() - tp;
      }
    }
  } else {
    nk_prefix_clear(&e->prefix);
  }
  // Only now has the outgoing prompt been copied to the host, if needed.
  if (qd_kv_trim(&e->kv, count, 0))
    return EFAIL(e, "cannot release NemoChonk conversation memory");
  if (r->reused)
    e->pos = r->reused;
  else
    reset_state(e);
  r->reset_s = now() - t;
  if (e->pos == count)
    *first = *(const uint32_t *)stage_data(e->f.token);
  if (e->mtp && r->reused) {
    // The head's rows below the kept prompt stayed or came back with it. Its
    // last target row waited for the token that now follows.
    nk_mtp_resume(e->mtp, e->pos);
    if (e->pos < count && nk_mtp_feed(e->mtp, e->pos - 1, e->f.tail, 0, ids + e->pos, 1, NULL,
                                      &e->gpu_seconds, e->f.error, sizeof e->f.error))
      return -1;
  } else if (e->mtp && nk_mtp_begin(e->mtp, ids[0], q ? q->vision : NULL, &e->gpu_seconds,
                                    e->f.error, sizeof e->f.error)) {
    return -1;
  }
  while (e->pos < count) {
    uint32_t end = e->pos + e->options.chunk;
    if (end > count)
      end = count;
    for (uint32_t i = 0; q && i < q->split_count; ++i)
      if (q->splits[i] > e->pos && q->splits[i] < end)
        end = q->splits[i];
    double tc = now();
    uint32_t start = e->pos, rows = end - start;
    if (run_rows(e, ids + start, rows, NCR_PREFILL, end == count, first, q ? q->vision : NULL))
      return -1;
    if (e->mtp) {
      // Each normalized target row pairs with the following token. The last
      // prompt row waits for the first sampled ID, including across chunks.
      keep_tail(e, rows - 1);
      uint32_t pairs = rows - (end == count);
      if (pairs && nk_mtp_feed(e->mtp, start, e->f.hidden, 0, ids + start + 1, pairs,
                               q ? q->vision : NULL, &e->gpu_seconds, e->f.error, sizeof e->f.error))
        return -1;
    }
    e->chunk_s[r->chunks++] = now() - tc;
    int cancelled = e->pos < count && q && q->prefill_progress &&
                    q->prefill_progress(q->context, e->pos, count);
    if (!cancelled && use_disk && e->pos == disk_mark) {
      double tp = now();
      nk_park_disk_save(&e->park, &e->f, stage_data, ids, e->pos,
                        e->options.chunk);
      r->park_s += now() - tp;
    }
    if (cancelled) {
      r->chunk_seconds = e->chunk_s;
      nk_prefix_clear(&e->prefix);
      return 1;
    }
  }
  r->chunk_seconds = e->chunk_s;
  if (reuse)
    nk_prefix_save(&e->prefix, &e->f, stage_data, ids, count, r->reused);
  return 0;
}

static void finish_result(nk_engine *e, qd_engine_result *r) {
  if (e->store) { // since the last request
    qd_expert_stats now;
    qd_expert_store_stats(e->store, &now);
#define SINCE(field, i)                                                                            \
  r->field.used = now.use[i].used - e->seen.use[i].used;                                           \
  r->field.read = now.use[i].read - e->seen.use[i].read;                                           \
  r->field.wait_s = now.use[i].wait_s - e->seen.use[i].wait_s
    SINCE(reply_experts, 0);
    SINCE(prompt_experts, 1);
#undef SINCE
    e->seen = now;
  }
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->f.scratch.bytes;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
  return 0;
}

// ---- Copied drafts -----------------------------------------------------------

// rows IDs from e->pos in one captured decode with every row's logits and ID.
static int run_verify(nk_engine *e, const uint32_t *ids, uint32_t rows) {
  if (reserve_kv(e, e->pos + rows))
    return -1;
  if (nk_input_stage(&e->input, ids, rows))
    return EFAIL(e, "invalid input embedding rows");
  uint32_t count = 0;
  if (nk_forward_build(&e->f, e->pos, rows, NCR_DECODE | NCR_CAPTURE, NK_VERIFY, e->ops,
                       NK_MAX_OPS, &count) ||
      (e->store ? run_split(e, e->ops, count, rows, NCR_DECODE) : submit_ops(e, e->ops, count)))
    return -1;
  e->pos += rows;
  return 0;
}

// Keep the first keep rows of the verify block that started at start.
static int run_rollback(nk_engine *e, uint32_t start, uint32_t keep) {
  uint32_t count = 0;
  if (nk_forward_rollback(&e->f, keep, e->ops, NK_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos = start + keep;
  return 0;
}

// Drafts the block at start can verify exactly: attention takes the dense or
// the sparse path from the block's last position, so the block must not span
// the indexer's top-k, where a one-row step switches.
static uint32_t exact_drafts(const nk_engine *e, uint32_t start, uint32_t drafts) {
  const nca_dims *d = &e->f.d.attn;
  while (drafts && nca_sparse(d, start, drafts + 1u) != nca_sparse(d, start, 1))
    --drafts;
  return drafts;
}

// Verify the last emitted token and its proposed successors together.
// Row r's logits are those a one-row step
// would see after the block's first r + 1 IDs, so greedy picks and seeded
// draws (one per emitted ID, in order) equal plain decoding's. A rejected
// row restores the GDP checkpoints of the accepted rows (run_rollback). out,
// when set, receives the emitted IDs; q->emit may replace an ID, which then
// ends the block like a rejection. In a stream every consumed ID joins the
// resident prefix, as in plain decoding.
static int pause_turn(nk_engine *e, const qd_engine_request *q,
                      const uint32_t *prompt_ids, uint32_t prompt_count,
                      const uint32_t *gen_ids, uint32_t gen_count,
                      uint32_t max_tokens, const uint32_t *stops,
                      uint32_t stop_count, int sample,
                      const qd_engine_sampling *samp, double first_id_s,
                      double decode_gpu_s, const qd_engine_result *r) {
  if (!q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t dev_bytes = nk_park_turn_bytes(&e->f, e->pos);
  uint64_t est = (uint64_t)sizeof(qd_turn_state) +
                 ((uint64_t)prompt_count + gen_count) * sizeof(uint32_t) +
                 dev_bytes;
  if (q->turn_max_bytes && est > q->turn_max_bytes)
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  if (!ts)
    return -1;
  uint8_t *dev = dev_bytes ? malloc(dev_bytes) : NULL;
  if ((dev_bytes && !dev) ||
      qd_turn_state_set_ids(ts, prompt_ids, prompt_count, gen_ids, gen_count) ||
      (dev_bytes && nk_park_turn_transfer(&e->f, stage_data, dev, e->pos, 0))) {
    free(dev);
    qd_turn_state_free(ts);
    return EFAIL(e, "cannot save NemoChonk turn state");
  }
  ts->arch = QD_ARCH_MISTRAL5;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = gen_ids[gen_count - 1u];
  ts->max_tokens = max_tokens;
  ts->stop_count = stop_count;
  if (stop_count)
    memcpy(ts->stops, stops, (size_t)stop_count * sizeof *stops);
  ts->has_sampling = sample;
  if (sample && samp)
    ts->sampling = *samp;
  ts->sampler_rng = sample ? qs_rng(e->sampler) : 0;
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->reuse = (uint32_t)q->reuse;
  memcpy(ts->stats_mtp, r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, r->copy, sizeof ts->stats_copy);
  ts->first_id_s = first_id_s;
  ts->decode_gpu_s = decode_gpu_s;
  ts->device_state = dev;
  ts->device_bytes = dev_bytes;
  nk_prefix *p = &e->prefix;
  if (p->prompt == prompt_count && p->length >= prompt_count &&
      !memcmp(p->ids, ts->ids, (size_t)prompt_count * sizeof *ts->ids))
    qd_turn_state_mark(ts, q->turn_max_bytes, prompt_count,
                       nk_park_state_bytes(&e->f, 0), &p->snapshot);
  nk_prefix_clear(&e->prefix);
  *q->turn_out = ts;
  return 1;
}

static int draft_decode(nk_engine *e, const qd_engine_request *q, uint32_t first,
                       uint32_t *out, int sample, double start,
                       const qd_turn_state *resume, qd_engine_result *r) {
  uint32_t V = e->f.vocab, *h = e->history;
  uint32_t prompt_count = resume ? resume->prompt_count : q->count;
  uint32_t max_tokens = resume ? resume->max_tokens : q->max_tokens;
  uint32_t stop_count = resume ? resume->stop_count : q->stop_count;
  const uint32_t *stops = resume ? resume->stops : q->stops;
  const qd_engine_sampling *samp = resume ? &resume->sampling : q->sampling;
  uint32_t n = prompt_count;
  uint32_t block[NCR_DECODE_ROWS] = {0}, drafts = 0, row = 0, block_start = 0;
  uint32_t limit = e->input.capacity - 1u;
  int verified = 0;
  uint32_t i = 0, id = first;
  double first_at = now(), gpu0 = e->gpu_seconds, gpu_base = 0;
  qd_step_pipeline pipe = {0};
  if (resume) {
    memcpy(h, resume->ids,
           ((size_t)prompt_count + resume->generated) * sizeof *h);
    n = prompt_count + resume->generated;
    e->pos = resume->pos;
    if (e->mtp)
      nk_mtp_resume(e->mtp, e->pos);
    e->copier.misses = resume->copy_misses;
    e->copier.pause = resume->copy_pause;
    memcpy(r->mtp, resume->stats_mtp, sizeof r->mtp);
    memcpy(r->copy, resume->stats_copy, sizeof r->copy);
    r->first_id_s = resume->first_id_s;
    r->generated = resume->generated;
    gpu_base = resume->decode_gpu_s;
    i = resume->generated - 1u;
    id = resume->pending_id;
    nk_prefix_push(&e->prefix, id); // the block below consumes the pending ID
    goto next_block;
  }
  memcpy(h, q->ids, (size_t)prompt_count * sizeof *h);
  e->copier.misses = e->copier.pause = 0;
  for (; i < max_tokens; ++i) {
    const uint16_t *logits = (const uint16_t *)stage_data(e->f.logits) +
                             (size_t)(verified ? row : 0) * V;
    if (sample) {
      int64_t choice = qs_draw(e->sampler, logits, NULL);
      if (choice < 0) {
        qd_step_discard(&pipe);
        return EFAIL(e, "no finite sampling candidates");
      }
      id = (uint32_t)choice;
    } else {
      id = !i ? first
              : verified ? ((const uint32_t *)stage_data(e->f.row_tokens))[row]
                         : *(const uint32_t *)stage_data(e->f.token);
    }
    id = qs_hold(q->constraint, id, logits, V, sample ? e->sampler : NULL);
    if (id >= V) {
      qd_step_discard(&pipe);
      return EFAIL(e, "no finite logit");
    }
    if (!i) {
      first_at = now();
      r->first_id_s = first_at - start;
    }
    if (out)
      out[i] = id;
    uint32_t emitted = id;
    int stop = is_stop(stops, stop_count, id);
    if (q->emit && q->emit(q->context, &emitted, 1))
      stop = 1;
    id = emitted; // emit may replace the last ID
    r->generated = i + 1;
    int accepted = verified && row < drafts && id == block[row + 1];
    if (accepted) {
      ++r->mtp[1];
      if (e->copier.gram)
        ++r->copy[2];
    }
    if (stop || i + 1 == max_tokens) {
      qd_step_discard(&pipe);
      // Leave the state after the consumed IDs and the last ID's logits and
      // greedy ID in row 0 (what the prefix keeps), as plain decoding does.
      if (verified && drafts > row && run_rollback(e, block_start, row + 1))
        return -1;
      if (verified) {
        uint16_t *all = stage_data(e->f.logits);
        memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
        *(uint32_t *)stage_data(e->f.token) =
            ((const uint32_t *)stage_data(e->f.row_tokens))[row];
      }
      break;
    }
    if (id >= V) {
      qd_step_discard(&pipe);
      return EFAIL(e, "replacement token outside vocabulary");
    }
    if (sample)
      qs_record(e->sampler, id);
    if (!out) // streams keep the resident prefix; fixed runs do not
      nk_prefix_push(&e->prefix, id);
    h[n++] = id;
    if (accepted) {
      ++row; // this ID was the block's row + 1 input: already consumed
      continue;
    }
    if (verified) {
      qd_step_discard(&pipe);
      if (e->copier.gram)
        qd_copy_observe(&e->copier, drafts, row);
      if (drafts > row && run_rollback(e, block_start, row + 1))
        return -1;
      // Overwrite speculative KV with the verified target rows. Rejected
      // suffixes are outside the next attention range.
      if (e->mtp && row &&
          nk_mtp_feed(e->mtp, block_start, e->f.hidden, 0, block + 1, row, NULL, &e->gpu_seconds,
                      e->f.error, sizeof e->f.error))
        return -1;
    }
    if (e->mtp && i) // after the first ID, the prompt's
      keep_tail(e, verified ? row : 0);
    if (q->preempt_check && q->turn_out && q->preempt_check(q->context, i + 1)) {
      qd_step_discard(&pipe);
      int ps = pause_turn(e, q, h, prompt_count, h + prompt_count, i + 1,
                          max_tokens, stops, stop_count, sample, samp,
                          r->first_id_s, gpu_base + (e->gpu_seconds - gpu0), r);
      if (ps < 0)
        return -1;
      if (ps > 0)
        break;
    }
  next_block:
    drafts = e->mtp ? e->options.depth
                    : qd_copy_propose(&e->copier, h, n, max_tokens - i - 1, block + 1);
    if (drafts > max_tokens - i - 2)
      drafts = max_tokens - i - 2;
    if (drafts > limit)
      drafts = limit;
    if (drafts > NCR_DECODE_ROWS - 1u)
      drafts = NCR_DECODE_ROWS - 1u;
    drafts = exact_drafts(e, e->pos, drafts);
    if (e->mtp) {
      if (drafts) {
        if (nk_mtp_propose(e->mtp, e->pos - 1, e->f.tail, 0, id, drafts, block + 1,
                           &e->gpu_seconds, e->f.error, sizeof e->f.error))
          return -1;
      } else if (nk_mtp_feed(e->mtp, e->pos - 1, e->f.tail, 0, &id, 1, NULL, &e->gpu_seconds,
                             e->f.error, sizeof e->f.error)) {
        return -1;
      }
    }
    block[0] = id;
    block_start = e->pos;
    row = 0;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&pipe);
      if (e->copier.gram) {
        ++r->copy[0];
        r->copy[1] += drafts;
      }
      r->mtp[0] += drafts;
      ++r->mtp[3];
      if (run_verify(e, block, drafts + 1))
        return -1;
      verified = 1;
    } else {
      uint32_t next;
      if (run_row_pipelined(e, block[0], i + 2u < max_tokens, &pipe, &next))
        return -1;
      verified = 0;
    }
  }
  qd_step_discard(&pipe);
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = gpu_base + (e->gpu_seconds - gpu0);
  return 0;
}

static int nk_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                       uint32_t *out, qd_engine_result *r) {
  nk_engine *e = (nk_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  if (check_request(e, ids, count, tokens))
    return -1;
  e->failed = 1;
  double start = now();
  if (prefill(e, ids, count, NULL, &out[0], r))
    return -1;
  if (drafting(e) && !e->f.tap) {
    qd_engine_request req = {.ids = ids, .count = count, .max_tokens = tokens};
    if (draft_decode(e, &req, out[0], out, 0, start, NULL, r))
      return -1;
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  double first_at = now();
  r->first_id_s = first_at - start;
  double gpu0 = e->gpu_seconds;
  qd_step_pipeline pipe = {0};
  for (uint32_t n = 1; n < tokens; ++n)
    if (run_row_pipelined(e, out[n - 1], n + 1u < tokens, &pipe, &out[n]))
      return -1;
  qd_step_discard(&pipe);
  r->generated = tokens;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

// Streamed greedy or host-sampled draws; emit may replace the last ID (the
// next step then decodes the replacement: teacher forcing in tests).
static int nk_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  nk_engine *e = (nk_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
  if (q->turn_out)
    *q->turn_out = NULL;
  const qd_turn_state *ts = q->resume_turn;
  if (ts) {
    if (e->failed ||
        qd_turn_state_validate(ts, QD_ARCH_MISTRAL5, e->options.capacity,
                               e->f.vocab))
      return EFAIL(e, "invalid NemoChonk turn state");
    size_t need_dev = nk_park_turn_bytes(&e->f, ts->pos);
    if (ts->device_bytes != need_dev)
      return EFAIL(e, "NemoChonk turn state size mismatch");
    int sample = ts->has_sampling;
    if (sample && qs_restore(&e->sampler, e->f.vocab, &ts->sampling,
                             ts->sampler_rng, ts->ids, ts->prompt_count,
                             ts->generated))
      return EFAIL(e, "cannot restore NemoChonk sampler");
    e->failed = 1;
    nk_prefix_clear(&e->prefix);
    if (reserve_kv(e, ts->pos))
      return -1;
    if (nk_park_turn_transfer(&e->f, stage_data, ts->device_state, ts->pos, 1))
      return EFAIL(e, "cannot restore NemoChonk turn state");
    // Retain the prompt's GDP checkpoint for the *next* request. The current
    // one must keep decoding from the later state just installed above.
    nk_prefix *p = &e->prefix;
    if (q->reuse && ts->reuse && !e->f.tap && ts->prompt.data) {
      p->prompt = qd_turn_mark_restore(&q->resume_turn->prompt, &p->snapshot,
                                       nk_park_state_bytes(&e->f, 0));
      p->capacity = e->f.capacity;
      if (!p->prompt || !(p->ids = malloc((size_t)p->capacity * sizeof *p->ids))) {
        nk_prefix_clear(p);
      } else {
        memcpy(p->ids, ts->ids, (size_t)ts->pos * sizeof *p->ids);
        p->length = ts->pos;
      }
    }
    e->pos = ts->pos;
    if (drafting(e) && !e->f.tap) {
      if (draft_decode(e, q, ts->pending_id, NULL, sample, now(), ts, r))
        return -1;
      finish_result(e, r);
      e->failed = 0;
      return 0;
    }
    uint32_t id = ts->pending_id, n = ts->generated;
    double first_at = now(), gpu0 = e->gpu_seconds, gpu_base = ts->decode_gpu_s;
    r->first_id_s = ts->first_id_s;
    uint32_t *hist = NULL;
    size_t hlen = (size_t)ts->prompt_count + ts->generated;
    if (q->preempt_check && q->turn_out && !e->f.tap) {
      hist = malloc((size_t)(ts->prompt_count + ts->max_tokens) * sizeof *hist);
      if (!hist)
        return EFAIL(e, "out of memory");
      memcpy(hist, ts->ids, hlen * sizeof *hist);
    }
    for (;;) {
      uint32_t consumed = id;
      if (run_rows(e, &consumed, 1, NCR_DECODE, 1, &id, NULL)) {
        free(hist);
        return -1;
      }
      nk_prefix_push(&e->prefix, consumed);
      if (sample) {
        int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), NULL);
        if (choice < 0) {
          free(hist);
          return EFAIL(e, "no finite sampling candidates");
        }
        id = (uint32_t)choice;
      }
      id = qs_hold(q->constraint, id, stage_data(e->f.logits), e->f.vocab,
                   sample ? e->sampler : NULL);
      if (id >= e->f.vocab) {
        free(hist);
        return EFAIL(e, "no ID may come next");
      }
      ++n;
      uint32_t emitted = id;
      int stop = is_stop(ts->stops, ts->stop_count, id);
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted;
      if (stop || n >= ts->max_tokens)
        break;
      if (id >= e->f.vocab) {
        free(hist);
        return EFAIL(e, "replacement token outside vocabulary");
      }
      if (sample)
        qs_record(e->sampler, id);
      if (hist)
        hist[hlen++] = id;
      if (hist && q->preempt_check(q->context, n)) {
        int ps = pause_turn(e, q, hist, ts->prompt_count,
                            hist + ts->prompt_count, n, ts->max_tokens,
                            ts->stops, ts->stop_count, sample, &ts->sampling,
                            r->first_id_s, gpu_base + (e->gpu_seconds - gpu0), r);
        if (ps < 0) {
          free(hist);
          return -1;
        }
        if (ps > 0)
          break;
      }
    }
    free(hist);
    r->generated = n;
    r->decode_wall_s = now() - first_at;
    r->decode_gpu_s = gpu_base + (e->gpu_seconds - gpu0);
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  if (q->vision && (!e->c.gguf || !nk_images_valid(q->vision, q->ids, q->count, e->c.dim) ||
                    e->input.view[NK_CODES].stride != e->c.dim * sizeof(uint16_t)))
    return EFAIL(e, "invalid NemoChonk GGUF image features or prompt");
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->f.vocab, q->sampling, q->ids, q->count))
    return EFAIL(e, "invalid sampling parameters or allocation failure");
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  double start = now();
  uint32_t id = 0, n = 0;
  int status = prefill(e, q->ids, q->count, q, &id, r);
  if (status < 0)
    return -1;
  if (status) {
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  // Taps describe the last forward's last row, which a verify block moves.
  if (drafting(e) && !e->f.tap) {
    if (draft_decode(e, q, id, NULL, sample, start, NULL, r))
      return -1;
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  uint32_t *hist = NULL;
  if (q->preempt_check && q->turn_out && !e->f.tap) {
    hist = malloc((size_t)(q->count + q->max_tokens) * sizeof *hist);
    if (!hist)
      return EFAIL(e, "out of memory");
    memcpy(hist, q->ids, (size_t)q->count * sizeof *hist);
  }
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  qd_step_pipeline pipe = {0};
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), NULL);
      if (choice < 0) {
        qd_step_discard(&pipe);
        free(hist);
        return EFAIL(e, "no finite sampling candidates");
      }
      id = (uint32_t)choice;
    }
    id = qs_hold(q->constraint, id, stage_data(e->f.logits), e->f.vocab,
                 sample ? e->sampler : NULL);
    if (id >= e->f.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return EFAIL(e, "no ID may come next");
    }
    if (!n) {
      first_at = now();
      r->first_id_s = first_at - start;
    }
    ++n;
    uint32_t emitted = id;
    int stop = is_stop(q->stops, q->stop_count, id);
    if (q->emit && q->emit(q->context, &emitted, 1))
      stop = 1;
    if (emitted != id)
      id = emitted;
    if (stop || n >= q->max_tokens) {
      qd_step_discard(&pipe);
      break;
    }
    if (id >= e->f.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return EFAIL(e, "replacement token outside vocabulary");
    }
    if (sample)
      qs_record(e->sampler, id);
    if (hist)
      hist[q->count + n - 1u] = id;
    if (hist && q->preempt_check(q->context, n)) {
      qd_step_discard(&pipe);
      int ps = pause_turn(e, q, hist, q->count, hist + q->count, n,
                          q->max_tokens, q->stops, q->stop_count, sample,
                          q->sampling, r->first_id_s, e->gpu_seconds - gpu0, r);
      if (ps < 0) {
        free(hist);
        return -1;
      }
      if (ps > 0)
        break;
    }
    uint32_t consumed = id;
    if (run_row_pipelined(e, consumed, n + 1u < q->max_tokens, &pipe, &id)) {
      qd_step_discard(&pipe);
      free(hist);
      return -1;
    }
    nk_prefix_push(&e->prefix, consumed);
  }
  qd_step_discard(&pipe);
  free(hist);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

static const uint16_t *nk_logits(const qd_adapter *a, uint32_t *count) {
  const nk_engine *e = (const nk_engine *)a;
  if (count)
    *count = e->f.vocab;
  return stage_data(e->f.logits);
}

// Debug taps: any nonempty layer list taps every block (nk_forward.tap); an
// empty one turns them off. Off records no ops.
static int nk_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  nk_engine *e = (nk_engine *)a;
  (void)layers;
  if (!count) {
    e->f.tap = 0;
    return 0;
  }
  if (e->store)
    return EFAIL(e, "taps need every expert in memory");
  if (!e->tap_buffer &&
      !(e->tap_buffer = zero_buf(e, (size_t)e->f.blocks * nk_tap_width(&e->f.d) * 4u)))
    return -1;
  e->f.tap = e->tap_buffer;
  return 0;
}

// One tap: F32 rows [blocks, nk_tap_width] seen as uint16 pairs.
static const uint16_t *nk_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                              uint32_t *width) {
  const nk_engine *e = (const nk_engine *)a;
  if (i || !e->f.tap)
    return NULL;
  *rows = e->f.blocks;
  *width = 2u * nk_tap_width(&e->f.d);
  return stage_data(e->f.tap);
}

static uint32_t nk_logical_layers(const qd_adapter *a) {
  return ((const nk_engine *)a)->f.blocks;
}

// ---- Lifecycle -------------------------------------------------------------

static void nk_close(qd_adapter *a) {
  nk_engine *e = (nk_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  nk_mtp_close(e->mtp);
  qd_copy_free(&e->copier);
  free(e->history);
  qd_expert_store_close(e->store); // its threads write into Metal buffers
  if (e->opened)
    stage_close();
  nk_expert_map_free(&e->experts);
  nk_input_close(&e->input);
  qd_weights_free(e->weights);
  qd_weights_free(e->head);
  qd_checkpoint_close(e->ck);
  m5_converted_free(&e->conv);
  free(e->by_name);
  qd_scratch_free(&e->f.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->ops);
  nk_prefix_clear(&e->prefix);
  nk_park_free(&e->park);
  free(e->chunk_s);
  free(e);
}

// Every kernel the graphs can record, for pipeline precompilation.
static int compile_pipelines(const nk_engine *e) {
  if (e->mtp) {
    // A checkpoint's own head otherwise runs the target's kernels.
    static const char *const draft[] = {"nkt_join", "nkt_residual", "nkt_finish", "q35_rmsnorm",
                                        "q35_linear_rows", "q35_linear_range",
                                        "affine_embed_q8_0"};
    if (stage_compile_pipelines(draft, sizeof draft / sizeof *draft - (e->head != NULL)))
      return -1;
  }
  if (e->c.gguf) {
    uint8_t seen[256] = {0};
    for (uint32_t i = 0; i < e->bound; ++i) {
      const qd_bound_tensor *t = e->by_name[i];
      if (t->rank != 2 || t->dtype < QD_TYPE_GGML || seen[t->dtype])
        continue;
      seen[t->dtype] = 1;
      const char *const *names = qd_affine_kernels(qd_affine_packed(t->dtype));
      if (!names || stage_compile_pipelines(names, QD_AFFINE_KERNELS))
        return -1;
    }
  }
  uint32_t n;
  const char *const *k = ncr_ops_kernels(&n);
  if (stage_compile_pipelines(k, n))
    return -1;
  k = ncg_ops_kernels(&n);
  if (stage_compile_pipelines(k, n))
    return -1;
  k = nca_ops_kernels(&n);
  if (stage_compile_pipelines(k, n))
    return -1;
  k = ncm_ops_kernels(&n);
  if (stage_compile_pipelines(k, n))
    return -1;
  static const char *const head[] = {"q35_copy", "q35_argmax", "q35_affine_linear",
                                     "vocab_argmax_rows_p1", "vocab_argmax_rows_p2"};
  return stage_compile_pipelines(head, sizeof head / sizeof *head);
}

static qd_adapter *nk_open(const char *directory, const char *metallib,
                           const qd_engine_options *options, char *error, size_t error_size) {
  if (options->depth > 3 || (options->depth && options->copy_gram) ||
      options->dflash_dir || options->vocab_limit || options->kv_cache_q4 ||
      (!options->depth && !!options->batch_verify != !!options->copy_gram) || options->copy_gram > 64 ||
      options->copy_limit > QD_ENGINE_COPY_LIMIT || (!options->copy_gram && options->copy_limit)) {
    fail(error, error_size,
         "NemoChonk requires BF16 KV and either --mtp 0..3 or batched copied drafts");
    return NULL;
  }
  if (!m5_is_packed(directory)) {
    fail(error, error_size,
         "%s: the NemoChonk engine does not run Mistral's consolidated files; convert them with "
         "tools/nemochonk_convert.py (" QD_DOCS "nemochonk.md#converted-checkpoint) or use the oQ4e "
         "MLX file",
         directory);
    return NULL;
  }
  int disk = options->prefix_dir && *options->prefix_dir;
  if (disk != !!options->prefix_bytes ||
      (disk && (!options->park_count || !options->park_bytes))) {
    fail(error, error_size,
         "NemoChonk disk prefix reuse requires a directory, a disk budget and host parking");
    return NULL;
  }
  nk_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = NK_DEFAULT_CHUNK;
  e->copier.gram = options->copy_gram;
  e->copier.limit = options->copy_limit ? options->copy_limit : QD_ENGINE_COPY_LIMIT;
  nk_park_init(&e->park, options->park_count, options->park_bytes);
  e->f.scratch.create = scratch_buffer;
  e->f.scratch.lowest_handle = 1;
  e->f.scratch.limit =
      e->options.scratch_limit ? e->options.scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  if (qd_graph_cache_init(&e->cache, options->expert_bytes    ? NK_SPLIT_VARIANTS
                                     : options->variant_limit ? options->variant_limit
                                                              : NK_VARIANTS)) {
    fail(error, error_size, "out of memory");
    nk_close((qd_adapter *)e);
    return NULL;
  }

  // Configuration, metadata and every tensor from the headers, before Metal.
  m5_manifest manifest;
  int st = m5_config_load(directory, &e->c, e->f.error, sizeof e->f.error);
  if (!st && !(e->ck = qd_checkpoint_open(directory, e->f.error, sizeof e->f.error)))
    st = -1;
  if (!st)
    st = m5_converted_load(directory, &e->c, e->ck, &e->conv, e->f.error, sizeof e->f.error);
  if (!st)
    st = m5_check_converted(&e->c, &e->conv, e->ck, &manifest, e->f.error, sizeof e->f.error);
  if (!st) {
    nk_dims(&e->c, &e->f.d);
    st = nk_dims_check(&e->f.d, e->f.error, sizeof e->f.error);
  }
  uint32_t limit = (uint32_t)(e->c.max_positions < QD_ENGINE_MAX_CAPACITY ? e->c.max_positions
                                                                    : QD_ENGINE_MAX_CAPACITY);
  if (!e->options.capacity)
    e->options.capacity = limit < NK_DEFAULT_CAPACITY ? limit : NK_DEFAULT_CAPACITY;
  if (!st && e->options.capacity > limit)
    st = EFAIL(e, "capacity %u exceeds %u positions", e->options.capacity, limit);
  if (!st && e->c.blocks > M5_MAX_BLOCKS)
    st = EFAIL(e, "too many blocks");
  e->f.capacity = e->options.capacity;
  e->f.vocab = e->c.vocab;
  e->f.blocks = e->c.blocks;
  e->f.mtp = options->depth != 0;
  int own_head = e->f.mtp && !e->c.gguf;
  if (!st && own_head)
    st = nk_mtp_check(&e->c, &e->conv, e->f.error, sizeof e->f.error);
  e->f.split = e->options.expert_bytes != 0;
  // A cache holds rows of the head it was drafted with, so its key covers that file.
  char companions[4096];
  const char *heads = !e->f.mtp ? NULL : own_head ? directory : companions;
  if (!st && heads == companions &&
      snprintf(companions, sizeof companions, "%s/companions", directory) >= (int)sizeof companions)
    st = EFAIL(e, "the model path is too long");
  uint8_t disk_key[32] = {0};
  if (!st && disk &&
      nk_park_disk_key(directory, heads, metallib, e->options.capacity,
                       e->options.chunk, disk_key))
    st = EFAIL(e, "cannot identify files for NemoChonk disk prefix reuse");
  if (!st && (qd_ops_register() || ncr_ops_register()))
    st = EFAIL(e, "cannot register the NemoChonk kernels");
  if (!st && stage_open(metallib))
    st = EFAIL(e, "%s", stage_open_error());
  else if (!st)
    e->opened = 1;
  double t0 = now();
  // Take buffer 0 first (unused), so a bound tensor's handle is never 0: 0
  // marks an unbound input table or a failed zero_buf.
  if (!st && stage_buffer(16) < 0)
    st = EFAIL(e, "cannot allocate");
  if (!st)
    st = (e->options.expert_bytes && open_store(e)) || bind_weights(e, own_head) ||
         bind_roles(e) || alloc_state(e);
  if (!st && e->f.mtp) {
    nk_mtp_weights head = {0};
    if ((own_head && bind_head(e, &head)) ||
        !(e->mtp = nk_mtp_open(directory, own_head ? &head : NULL, &e->input, e->f.capacity,
                               e->f.error, sizeof e->f.error)) ||
        !(e->f.tail = zero_buf(e, (size_t)e->c.dim * 2u)))
      st = -1;
    else
      e->f.draft = nk_mtp_cache(e->mtp);
  }
  if (st) {
    fail(error, error_size, "%s", e->f.error);
    nk_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  if (disk) {
    uint8_t check[32];
    if (nk_park_disk_key(directory, heads, metallib, e->options.capacity,
                         e->options.chunk, check) ||
        memcmp(check, disk_key, sizeof check)) {
      fail(error, error_size, "cannot establish a stable NemoChonk prefix cache");
      nk_close((qd_adapter *)e);
      return NULL;
    }
    if (nk_park_disk_open(&e->park, options->prefix_dir, options->prefix_bytes,
                          disk_key, error, error_size)) {
      nk_close((qd_adapter *)e);
      return NULL;
    }
  }
  // The largest graph, built and not run, takes the scratch every later graph
  // runs in (src/scratch_pool.h; the planner counts the same requests).
  if (nk_forward_prime(&e->f, e->input.capacity, e->ops, NK_MAX_OPS)) {
    fail(error, error_size, "%s", e->f.error);
    nk_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    if (compile_pipelines(e) || stage_warm_residency() < 0) {
      fail(error, error_size, "cannot compile the NemoChonk pipelines");
      nk_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
  }
  return (qd_adapter *)e;
}

static uint32_t nk_capacity(const qd_adapter *a) {
  return ((const nk_engine *)a)->options.capacity;
}
static double nk_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *nk_error(const qd_adapter *a) { return ((const nk_engine *)a)->f.error; }
static const char *nk_draft_mode(const qd_adapter *a) {
  const nk_engine *e = (const nk_engine *)a;
  return e->mtp ? "mtp" : e->copier.gram ? "copy" : "plain";
}

static uint32_t nk_shed(qd_adapter *a, int level, uint64_t *freed) {
  return nk_park_shed(&((nk_engine *)a)->park, level, freed);
}

const qd_adapter_ops qd_mistral5_adapter_ops = {
    .arch = QD_ARCH_MISTRAL5,
    .name = "mistral_large5",
    .open = nk_open,
    .close = nk_close,
    .generate = nk_generate,
    .stream = nk_stream,
    .capacity = nk_capacity,
    .warm = nk_warm,
    .error = nk_error,
    .draft_mode = nk_draft_mode,
    .logits = nk_logits,
    .set_taps = nk_set_taps,
    .tap = nk_tap,
    .logical_layers = nk_logical_layers,
    .shed_parked = nk_shed,
};
