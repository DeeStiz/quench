// Mistral 5 NemoChonk adapter (QD_ARCH_MISTRAL5) over a converted checkpoint
// (tools/nemochonk_convert.py, docs/nemochonk.md#converted-checkpoint): the
// embedding, 40 blocks of GDP or sparse attention with a dense or latent-MoE
// FFN on three residual streams, the readout and the q8g64 head, on the
// shared Metal 4 runtime (stage_device.m), the barrier planner
// (decode_graph.c) and the merged kernel emitters (src/nemochonk_*.c), wired
// by the Metal-free graph builder (src/nemochonk_graph.c) the planner shares.
//
// Text only. Streamed requests can reuse the resident GDP state or its
// prompt checkpoint. The attention KV and FP8 indexer rows remain in place.
// Fixed-ID requests reset. No parking, MTP drafts or vision.
#include "adapter.h"
#include "checkpoint.h"
#include "decode_graph.h"
#include "logit_sampler.h"
#include "mistral5_config.h"
#include "nemochonk_graph.h"
#include "nemochonk_prefix.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_open(const char *path);
const char *stage_open_error(void);
void stage_close(void);
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_seal_buffer(unsigned index);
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
int stage_compile_pipelines(const char *const *kernels, uint32_t count);
double stage_warm_residency(void);

enum {
  NK_VARIANTS = 64,
  NK_SPAN_LIMIT = 1u << 30,
  NK_DEFAULT_CAPACITY = 32768,
  NK_DEFAULT_CHUNK = 512,
};

typedef struct {
  uint64_t key, used;
  int saved, reuse;
  uint32_t count;
  qd_op *ops;
  uint8_t *plan;
} nk_variant;

typedef struct {
  qd_engine_options options;
  qs_sampler *sampler;
  nk_forward f;
  m5_config c;
  m5_converted conv;
  qd_checkpoint *ck;
  uint32_t *handles; // per checkpoint tensor; 0 when not bound
  uint32_t *by_name; // tensor indices sorted by name
  uint32_t count;
  int opened, failed;
  double bind_s, prewarm_s;
  uint64_t state_bytes, conv_bytes;
  uint32_t tap_buffer;
  uint32_t pos;
  nk_prefix prefix;

  qd_op *ops;
  nk_variant variants[NK_VARIANTS];
  uint32_t evictions;
  uint64_t tick;
  double gpu_seconds;

  double *chunk_s;
} nk_engine;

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

typedef struct {
  uint32_t index;
  uint64_t offset, bytes;
} span_entry;

static int by_offset(const void *a, const void *b) {
  const span_entry *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

static const qd_checkpoint *g_sort_ck; // qsort context (open is single-threaded)
static int by_tensor_name(const void *a, const void *b) {
  return strcmp(qd_checkpoint_tensor(g_sort_ck, *(const uint32_t *)a)->name,
                qd_checkpoint_tensor(g_sort_ck, *(const uint32_t *)b)->name);
}

// An aligned, sealed copy of a tensor whose file offset is not 16-byte
// aligned (a converted checkpoint has none; kept for safety).
static int copy_tensor(int fd, uint64_t offset, uint64_t bytes) {
  int h = stage_buffer(bytes);
  uint8_t *data = h < 0 ? NULL : stage_data((unsigned)h);
  if (!data)
    return -1;
  for (uint64_t done = 0; done < bytes;) {
    ssize_t n = pread(fd, data + done, bytes - done, (off_t)(offset + done));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    done += (uint64_t)n;
  }
  return stage_seal_buffer((unsigned)h) ? -1 : h;
}

// Map every trunk tensor (QD_BACKBONE; the MTP head is not bound): spans of
// adjacent payloads (at most 1 GiB from the span start unless one tensor is
// larger) as read-only file mappings, each tensor a slice.
static int bind_weights(nk_engine *e) {
  uint32_t n_all = qd_checkpoint_count(e->ck);
  e->count = n_all;
  e->handles = calloc(n_all ? n_all : 1, sizeof *e->handles);
  e->by_name = calloc(n_all ? n_all : 1, sizeof *e->by_name);
  span_entry *list = calloc(n_all ? n_all : 1, sizeof *list);
  if (!e->handles || !e->by_name || !list) {
    free(list);
    return EFAIL(e, "out of memory");
  }
  for (uint32_t i = 0; i < n_all; ++i)
    e->by_name[i] = i;
  g_sort_ck = e->ck;
  qsort(e->by_name, n_all, sizeof *e->by_name, by_tensor_name);
  int st = 0;
  int dir = qd_checkpoint_directory(e->ck);
  for (uint32_t s = 0; s < qd_checkpoint_shards(e->ck) && !st; ++s) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_all; ++i) {
      const qd_tensor *t = qd_checkpoint_tensor(e->ck, i);
      if (t->shard == s && t->component == QD_BACKBONE)
        list[n++] = (span_entry){i, t->offset, t->bytes};
    }
    if (!n)
      continue;
    qsort(list, n, sizeof *list, by_offset);
    const char *name = qd_checkpoint_shard(e->ck, s);
    int fd = openat(dir, name, O_RDONLY);
    if (fd < 0) {
      st = EFAIL(e, "%s: %s", name, strerror(errno));
      break;
    }
    for (uint32_t i = 0; i < n && !st;) {
      uint32_t first = i;
      uint64_t start = list[i].offset, end = start + list[i].bytes;
      for (++i; i < n && list[i].offset + list[i].bytes - start <= NK_SPAN_LIMIT; ++i)
        end = list[i].offset + list[i].bytes;
      int backing = -1;
      for (uint32_t j = first; j < i && !st; ++j) {
        const span_entry *t = &list[j];
        int h;
        if (t->offset % 16) {
          h = copy_tensor(fd, t->offset, t->bytes);
        } else {
          if (backing < 0 && (backing = stage_map_file(fd, start, end - start)) < 0) {
            st = EFAIL(e, "cannot map %s: %s", name, strerror(errno));
            break;
          }
          h = stage_mapped_slice((unsigned)backing, t->offset - start, t->bytes);
        }
        if (h <= 0)
          st = EFAIL(e, "cannot bind %s", qd_checkpoint_tensor(e->ck, t->index)->name);
        else
          e->handles[t->index] = (uint32_t)h;
      }
    }
    close(fd);
  }
  free(list);
  return st;
}

static const qd_tensor *find(nk_engine *e, const char *name, uint32_t *handle) {
  uint32_t lo = 0, hi = e->count;
  while (lo < hi) {
    uint32_t mid = (lo + hi) / 2;
    const qd_tensor *t = qd_checkpoint_tensor(e->ck, e->by_name[mid]);
    int k = strcmp(t->name, name);
    if (!k) {
      *handle = e->handles[e->by_name[mid]];
      return *handle ? t : NULL;
    }
    if (k < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return NULL;
}

static int need(nk_engine *e, uint32_t *out, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (!find(e, name, out))
    return EFAIL(e, "missing NemoChonk tensor %s", name);
  return 0;
}

// A packed matrix STEM: STEM.weight, .scales and .biases at the quant map's
// bits and group.
static int need_matrix(nk_engine *e, q35_matrix *m, const char *fmt, ...) {
  char stem[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(stem, sizeof stem, fmt, ap);
  va_end(ap);
  const m5_quant *q = m5_converted_matrix(&e->conv, stem);
  if (!q)
    return EFAIL(e, "%s is not a packed matrix of quench_nemochonk.json", stem);
  *m = (q35_matrix){.bits = q->bits, .group = q->group};
  return need(e, &m->weight, "%s.weight", stem) || need(e, &m->scales, "%s.scales", stem) ||
         need(e, &m->biases, "%s.biases", stem);
}

static int bind_connection(nk_engine *e, ncr_connection *c, uint32_t layer,
                           const char *branch) {
  return need(e, &c->read, "layers.%u.%s_connection.reader.read_logit", layer, branch) ||
         need(e, &c->norm, "layers.%u.%s_norm.weight", layer, branch) ||
         need(e, &c->write, "layers.%u.%s_connection.writer.write_logit", layer, branch) ||
         need(e, &c->keep, "layers.%u.%s_connection.writer.discount.retention_logit", layer,
              branch);
}

static int bind_roles(nk_engine *e) {
  nk_forward *f = &e->f;
  if (need_matrix(e, &f->embed, "tok_embeddings") || need_matrix(e, &f->head, "output") ||
      need(e, &f->readout, "wide_residual_readout.read_logit") ||
      need(e, &f->norm_f, "norm.weight"))
    return -1;
  for (uint32_t b = 0; b < e->c.blocks; ++b) {
    const m5_block *k = &e->c.block[b];
    nk_block *B = &f->block[b];
    uint32_t N = k->mixer_sublayer;
    // An MoE block's weights sit under its mixer's sublayer, a dense FFN's
    // under its own.
    uint32_t F = k->ffn == M5_FFN_MOE ? N : k->ffn_sublayer;
    B->mixer = k->mixer == M5_MIXER_GDP ? NCR_MIX_GDP : NCR_MIX_ATTN;
    B->ffn = k->ffn == M5_FFN_MOE ? NCR_FFN_MOE : k->ffn == M5_FFN_DENSE ? NCR_FFN_DENSE
                                                                          : NCR_FFN_NONE;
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
    } else {
      nca_weights *w = &B->attn;
      if (M(w->wq, "attention.wq") || M(w->wk, "attention.wk") || M(w->wv, "attention.wv") ||
          M(w->wo, "attention.wo") || M(w->iq, "attention.indexer.wq_b") ||
          M(w->ik, "attention.indexer.wk") || M(w->iw, "attention.indexer.weights_proj") ||
          V(w->q_norm_w, "attention.indexer.q_input_norm.weight") ||
          V(w->q_norm_b, "attention.indexer.q_input_norm.bias") ||
          V(w->k_norm_w, "attention.indexer.k_norm.weight") ||
          V(w->k_norm_b, "attention.indexer.k_norm.bias"))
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
    if (M(w->gate, "gate") || V(w->router_bias, "router_biases") ||
        M(w->down, "routed_expert_down_proj") || M(w->up, "routed_expert_up_proj") ||
        M(w->shared_w1, "shared_experts.w1") || M(w->shared_w2, "shared_experts.w2") ||
        V(w->latent_norm, "routed_expert_norm.weight") ||
        V(w->sc_read, "shortcut_moe_reader.read_logit") ||
        V(w->sc_norm, "shortcut_moe_pre_norm.weight") || V(w->table, "experts.table") ||
        V(w->codes, "experts.codes") || V(w->scales, "experts.scales"))
      return -1;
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
  uint64_t kv = (uint64_t)cap * d->attn.head_dim * d->attn.kv_heads * 2;
  if (!(f->dummy = zero_buf(e, 256)))
    return -1;
  for (uint32_t b = 0; b < f->blocks; ++b) {
    nk_block *B = &f->block[b];
    if (B->mixer == NCR_MIX_GDP) {
      // No MTP verify yet: the checkpoints are the dummy (NCR_CAPTURE unused).
      B->gdp_cache = (ncg_cache){.state = zero_buf(e, e->state_bytes),
                                 .conv = zero_buf(e, e->conv_bytes),
                                 .state_ckpt = f->dummy, .conv_ckpt = f->dummy,
                                 .dummy = f->dummy};
      if (!B->gdp_cache.state || !B->gdp_cache.conv)
        return -1;
    } else {
      B->attn_cache = (nca_cache){.k = zero_buf(e, kv), .v = zero_buf(e, kv),
                                  .ik = zero_buf(e, (uint64_t)cap * d->attn.index_dim),
                                  .iks = zero_buf(e, (uint64_t)cap * 4), .cap = cap};
      if (!B->attn_cache.k || !B->attn_cache.v || !B->attn_cache.ik || !B->attn_cache.iks)
        return -1;
    }
  }
  uint32_t V = f->vocab, blocks = (V + Q35_ARGMAX_SPAN - 1) / Q35_ARGMAX_SPAN;
  if (!(f->io_ids = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(f->logits = zero_buf(e, (size_t)V * 2u)) ||
      !(f->pairs = zero_buf(e, (size_t)blocks * 8u)) || !(f->token = zero_buf(e, 256)))
    return -1;
  e->ops = calloc(NK_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunk_s);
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

// ---- Saved graph variants (the Qwen3.5 adapter's scheme) ------------------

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

static int same_shape(const nk_variant *v, const qd_op *ops, uint32_t count) {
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

static int prepare_variant(nk_engine *e, nk_variant *v, const qd_op *ops, uint32_t count) {
  if (v->saved >= 0) {
    for (uint32_t i = 0; i < count; ++i)
      for (uint32_t s = 0; s < 8; ++s)
        if (v->ops[i].params[s] != ops[i].params[s]) {
          if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
            return EFAIL(e, "cannot patch saved op");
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
      return EFAIL(e, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params, o->groups[0],
                                o->groups[1], o->groups[2], o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return EFAIL(e, "cannot encode %s", o->kernel);
    }
  }
  int saved = v->reuse >= 0
                  ? (stage_resave_range((uint32_t)v->reuse, begin, begin + count) ? -1
                                                                                    : v->reuse)
                  : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return EFAIL(e, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return EFAIL(e, "cannot plan barriers");
  }
  memcpy(v->ops, ops, count * sizeof *v->ops);
  v->count = count;
  v->saved = saved;
  v->reuse = -1;
  return 0;
}

static nk_variant *find_variant(nk_engine *e, const qd_op *ops, uint32_t count) {
  uint64_t key = hash_ops(ops, count);
  nk_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < NK_VARIANTS; ++i) {
    nk_variant *v = &e->variants[i];
    if (v->saved >= 0) {
      if (v->key == key && same_shape(v, ops, count)) {
        v->used = ++e->tick;
        return v;
      }
      if (!victim || v->used < victim->used)
        victim = v;
    } else if (!slot) {
      slot = v;
    }
  }
  if (!slot) {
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

static int submit_ops(nk_engine *e, const qd_op *ops, uint32_t count) {
  nk_variant *v = find_variant(e, ops, count);
  if (prepare_variant(e, v, ops, count))
    return -1;
  uint32_t base = stage_op_count();
  if (stage_replay_saved((uint32_t)v->saved)) {
    stage_truncate_ops(base);
    return EFAIL(e, "cannot replay saved ops");
  }
  double w = stage_op_count() == base + count ? stage_run_mask(base, base + count, v->plan)
                                              : -1.0;
  stage_truncate_ops(base);
  if (w < 0)
    return EFAIL(e, "Metal dispatch failed");
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

static uint32_t variants_count(const nk_engine *e) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < NK_VARIANTS; ++i)
    n += e->variants[i].saved >= 0;
  return n;
}

// ---- Running ---------------------------------------------------------------

static int run_rows(nk_engine *e, const uint32_t *ids, uint32_t rows, uint32_t mode, int want,
                    uint32_t *next) {
  uint32_t *dev = stage_data(e->f.io_ids);
  if (!dev)
    return EFAIL(e, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (nk_forward_build(&e->f, e->pos, rows, mode, want, e->ops, NK_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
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

static int prefill(nk_engine *e, const uint32_t *ids, uint32_t count,
                   const qd_engine_request *q, uint32_t *first, qd_engine_result *r) {
  // A debug tap describes the most recent forward. A checkpoint cannot
  // reproduce it without replaying the prompt.
  int reuse = q && q->reuse && !e->f.tap;
  double t = now();
  if (reuse)
    nk_prefix_resume(&e->prefix, &e->f, stage_data, ids, count, r);
  else
    nk_prefix_clear(&e->prefix);
  if (r->reused)
    e->pos = r->reused;
  else
    reset_state(e);
  r->reset_s = now() - t;
  if (e->pos == count)
    *first = *(const uint32_t *)stage_data(e->f.token);
  while (e->pos < count) {
    uint32_t end = e->pos + e->options.chunk;
    if (end > count)
      end = count;
    for (uint32_t i = 0; q && i < q->split_count; ++i)
      if (q->splits[i] > e->pos && q->splits[i] < end)
        end = q->splits[i];
    double tc = now();
    if (run_rows(e, ids + e->pos, end - e->pos, NCR_PREFILL, end == count, first))
      return -1;
    e->chunk_s[r->chunks++] = now() - tc;
  }
  r->chunk_seconds = e->chunk_s;
  if (reuse)
    nk_prefix_save(&e->prefix, &e->f, stage_data, ids, count, r->reused);
  return 0;
}

static void finish_result(const nk_engine *e, qd_engine_result *r) {
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->f.scratch.bytes;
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
  double first_at = now();
  r->first_id_s = first_at - start;
  double gpu0 = e->gpu_seconds;
  for (uint32_t n = 1; n < tokens; ++n)
    if (run_rows(e, &out[n - 1], 1, NCR_DECODE, 1, &out[n]))
      return -1;
  r->generated = tokens;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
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
  if (q->vision)
    return EFAIL(e, "NemoChonk: image input is not supported");
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->f.vocab, q->sampling))
    return EFAIL(e, "invalid sampling parameters or allocation failure");
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  double start = now();
  uint32_t id = 0, n = 0;
  if (prefill(e, q->ids, q->count, q, &id, r))
    return -1;
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), NULL);
      if (choice < 0)
        return EFAIL(e, "no finite sampling candidates");
      id = (uint32_t)choice;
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
    if (stop || n >= q->max_tokens)
      break;
    if (id >= e->f.vocab)
      return EFAIL(e, "replacement token outside vocabulary");
    if (sample)
      qs_record(e->sampler, id);
    uint32_t consumed = id;
    if (run_rows(e, &consumed, 1, NCR_DECODE, 1, &id))
      return -1;
    nk_prefix_push(&e->prefix, consumed);
  }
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
  if (e->opened)
    stage_close();
  qd_checkpoint_close(e->ck);
  m5_converted_free(&e->conv);
  free(e->handles);
  free(e->by_name);
  qd_scratch_free(&e->f.scratch);
  for (uint32_t i = 0; i < NK_VARIANTS; ++i) {
    free(e->variants[i].ops);
    free(e->variants[i].plan);
  }
  free(e->ops);
  nk_prefix_clear(&e->prefix);
  free(e->chunk_s);
  free(e);
}

// Every kernel the graphs can record, for pipeline precompilation.
static int compile_pipelines(void) {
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
  static const char *const head[] = {"q35_copy", "q35_argmax", "q35_affine_linear"};
  return stage_compile_pipelines(head, sizeof head / sizeof *head);
}

static qd_adapter *nk_open(const char *directory, const char *metallib,
                           const qd_engine_options *options, char *error, size_t error_size) {
  if (options->depth || options->dflash_dir || options->batch_verify || options->copy_gram ||
      options->vocab_limit || options->kv_cache_q4) {
    fail(error, error_size,
         "NemoChonk: MTP drafts, copies, batched verification and quantized KV caches are not "
         "implemented (use --mtp 0)");
    return NULL;
  }
  if (!m5_is_converted(directory)) {
    fail(error, error_size,
         "%s: the NemoChonk engine runs converted checkpoints only; convert it with "
         "tools/nemochonk_convert.py (docs/nemochonk.md#converted-checkpoint)",
         directory);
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
  e->f.scratch.create = scratch_buffer;
  e->f.scratch.lowest_handle = 1;
  e->f.scratch.limit =
      e->options.scratch_limit ? e->options.scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  for (uint32_t i = 0; i < NK_VARIANTS; ++i)
    e->variants[i].saved = e->variants[i].reuse = -1;

  // Configuration, metadata and every tensor from the headers, before Metal.
  m5_manifest manifest;
  int st = m5_config_load(directory, &e->c, e->f.error, sizeof e->f.error) ||
           m5_converted_load(directory, &e->c, &e->conv, e->f.error, sizeof e->f.error);
  if (!st && !(e->ck = qd_checkpoint_open(directory, e->f.error, sizeof e->f.error)))
    st = -1;
  if (!st)
    st = m5_check_converted(&e->c, &e->conv, e->ck, &manifest, e->f.error, sizeof e->f.error);
  if (!st) {
    nk_dims(&e->c, &e->f.d);
    st = nk_dims_check(&e->f.d, e->f.error, sizeof e->f.error);
  }
  uint32_t limit = (uint32_t)(e->c.max_positions < QD_POSITION_LIMIT ? e->c.max_positions
                                                                    : QD_POSITION_LIMIT);
  if (!e->options.capacity)
    e->options.capacity = limit < NK_DEFAULT_CAPACITY ? limit : NK_DEFAULT_CAPACITY;
  if (!st && e->options.capacity > limit)
    st = EFAIL(e, "capacity %u exceeds %u positions", e->options.capacity, limit);
  if (!st && e->c.blocks > M5_MAX_BLOCKS)
    st = EFAIL(e, "too many blocks");
  e->f.capacity = e->options.capacity;
  e->f.vocab = e->c.vocab;
  e->f.blocks = e->c.blocks;
  if (!st && (q35_ops_register() || ncr_ops_register()))
    st = EFAIL(e, "cannot register the NemoChonk kernels");
  if (!st && stage_open(metallib))
    st = EFAIL(e, "%s", stage_open_error());
  else if (!st)
    e->opened = 1;
  double t0 = now();
  // Take buffer 0 first (unused), so a bound tensor's handle is never 0: 0
  // marks an unbound tensor in handles[] and a failed zero_buf.
  if (!st && stage_buffer(16) < 0)
    st = EFAIL(e, "cannot allocate");
  if (!st)
    st = bind_weights(e) || bind_roles(e) || alloc_state(e);
  if (st) {
    fail(error, error_size, "%s", e->f.error);
    nk_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  // The largest graph, built and not run, takes the scratch every later graph
  // runs in (src/scratch_pool.h; the planner counts the same requests).
  if (nk_forward_prime(&e->f, e->options.chunk, e->ops, NK_MAX_OPS)) {
    fail(error, error_size, "%s", e->f.error);
    nk_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    if (compile_pipelines() || stage_warm_residency() < 0) {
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
  (void)a;
  return "plain";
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
};
