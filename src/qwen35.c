// Qwen3.5 architecture adapter (QD_ARCH_QWEN35): GatedDeltaNet + gated GQA
// attention hybrid with a dense SiLU-GLU MLP and BF16, affine or EXL3 weights, plus the
// optional ACE-Music or Sabi LoopRes sidecar (src/qwen35.h). Implements
// qd_qwen35_adapter_ops over the shared Metal 4 runtime (stage_device.m),
// the barrier planner (decode_graph.c) and the op helpers in layer_ops.c.
//
// Fixed-ID requests start from zeroed state. Streamed requests can reuse the
// live conversation or its prompt snapshot and restore a byte-budgeted
// parked conversation (src/conversation_park.c); image requests, head
// restrictions and taps run without reuse.
// The adapter either owns the stage device (open: stage_open ... stage_close)
// or borrows a stage session another host opened (open_in_session,
// stage_session.h): then each submission runs only the ops it appended after
// the device's current op list and truncates back to it.
// The output head can be restricted (allowed ID ranges / blocked ranges) and
// hidden rows tapped after chosen logical layers (adapter.h).
//
// Forward equations follow mlx_lm/models/qwen3_5.py (with qwen3_next.py's
// attention, MLP and gated norm) and, with a loop, acemusic/lm/flash_loop.py:
// logical layer v runs physical layer visits[v] with its own state; the loop
// boundary runs in front of the core's first layer on every visit.
#include "qwen35.h"
#include "draft_costs.h"
#include "vision.h"

#include "adapter.h"
#include "affine_format.h"
#include "block_draft_run.h"
#include "copy_draft.h"
#include "exl3.h"
#include "expert_store.h"
#include "graph_cache.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "logit_sampler.h"
#include "model_plan.h"
#include "moe_experts.h"
#include "muse_glimmer_graph.h"
#include "qwen35_forward.h"
#include "conversation_park.h"
#include "stage_device.h"
#include "turn_state.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
  Q35_VARIANTS = 192,
  Q35_SPAN_LIMIT = 1u << 30,
};

typedef struct {
  qd_engine_options options;
  qs_sampler *sampler;
  // Config, loop, bound handles, head restriction, taps, scratch pool and
  // error: what the forward graph is built from (src/qwen35_forward.h).
  q35_forward f;
  q35_manifest m;
  uint32_t *handles; // per manifest tensor
  qd_weights *weights; // GGUF or EXL3
  int opened, failed;          // opened: owns the stage device
  qd_stage_session *session;   // borrowed stage device, or NULL
  double bind_s, prewarm_s;
  uint64_t conv_bytes, rec_bytes;
  uint32_t pos;
  uint32_t tap_rows; // rows the taps hold
  qd_park_store park;
  int reusing; // the current request tracks the live conversation

  // The draft model (options.dflash_dir), in use while f.draft is set.
  qd_checkpoint *draft_ck;
  qd_weights *draft_weights;
  block_draft draft;
  uint32_t max_drafts; // most of its proposals to verify at once
  qd_draft_costs costs;

  // Copied drafts (options.copy_gram): the proposer, the prompt and
  // consumed IDs it searches, and the logits row the last step left current.
  qd_copier copier;
  uint32_t *history;

  qd_op *ops;
  qd_graph_cache cache;
  double gpu_seconds;
  qd_moe_map experts;
  qd_expert_store *store;

  uint32_t *chunks;
  double *chunk_s;
} q35_engine;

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

// ---- Weights ---------------------------------------------------------------

typedef struct {
  uint32_t index;
  uint64_t offset, bytes;
} span_entry;

static int by_offset(const void *a, const void *b) {
  const span_entry *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

// Aligned, sealed copies of the tensors whose file offset is not 8-byte aligned
// (the BF16 linear kernels load 8 bytes at a time), all in one read.
static int copy_tensors(q35_engine *e, int fd, const span_entry *list, uint32_t n) {
  qd_weight_piece *pieces = malloc(n * sizeof *pieces);
  uint32_t count = 0;
  int st = pieces ? 0 : -1;
  for (uint32_t i = 0; i < n && !st; ++i) {
    if (!(list[i].offset % 8))
      continue;
    int h = stage_buffer(list[i].bytes);
    void *data = h < 0 ? NULL : stage_data((unsigned)h);
    if (!data)
      st = -1;
    else {
      pieces[count++] = (qd_weight_piece){data, list[i].offset, list[i].bytes};
      e->handles[list[i].index] = (uint32_t)h;
    }
  }
  if (!st && count)
    stage_pin_buffers();
  st = st || qd_weight_read(fd, pieces, count) ? -1 : 0;
  for (uint32_t i = 0; i < n && !st; ++i)
    if (list[i].offset % 8)
      st = stage_seal_buffer(e->handles[list[i].index]);
  free(pieces);
  return st;
}

static int keep_non_paged_expert(const char *name) {
  return !strstr(name, ".mtp.") && !strstr(name, ".mlp.switch_mlp.");
}

static int expert_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  (void)context;
  int h = stage_buffer(bytes);
  if (h < 0)
    return -1;
  void *p = stage_data((unsigned)h);
  if (!p)
    return -1;
  *handle = (uint32_t)h;
  *data = p;
  return 0;
}

static int open_experts(q35_engine *e, const char *directory) {
  qd_checkpoint *owned = NULL;
  const qd_checkpoint *ck = e->m.checkpoint;
  if (!ck && !(owned = qd_checkpoint_open(directory, e->f.error, sizeof e->f.error)))
    return -1;
  int st = q35_moe_map(&e->f.c, ck ? ck : owned, e->m.prefix, &e->experts, e->f.error,
                       sizeof e->f.error);
  if (!st && !e->experts.files.layers)
    st = fail(e->f.error, sizeof e->f.error, "Qwen3.5 checkpoint has no paged experts");
  if (!st) {
    qd_expert_host host = {.context = e, .buffer = expert_buffer};
    e->store = qd_expert_store_open(&e->experts.files, e->options.expert_bytes, &host, e->f.error,
                                    sizeof e->f.error);
    if (!e->store)
      st = -1;
  }
  qd_checkpoint_close(owned);
  return st;
}

// The shared binder reads packed GGUF and EXL3 arrays in their file layout.
static int bind_checkpoint(q35_engine *e) {
  const q35_manifest *m = &e->m;
  e->weights = e->f.c.exl3
                   ? qd_weights_bind_selected(m->checkpoint, QD_BACKBONE, q35_exl3_keep,
                                              e->f.error, sizeof e->f.error)
                   : e->store
                         ? qd_weights_bind_selected(m->checkpoint, QD_BACKBONE,
                                                    keep_non_paged_expert, e->f.error,
                                                    sizeof e->f.error)
                         : qd_weights_bind_packed(m->checkpoint, QD_BACKBONE, e->f.error,
                                                  sizeof e->f.error);
  if (!e->weights)
    return -1;
  for (uint32_t i = 0; i < qd_weights_count(e->weights); ++i) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    const q35_tensor *t = q35_manifest_find(m, b->name);
    if (!t)
      continue;
    uint32_t *handle = &e->handles[t - m->tensors];
    *handle = b->handle;
    if (e->f.c.exl3 && q35_exl3_convert(b->name, b->rank, b->dtype) &&
        qd_exl3_bf16(b, handle, e->f.error, sizeof e->f.error))
      return -1;
  }
  return 0;
}

// Map every bound tensor: spans of adjacent payloads (at most 1 GiB from the
// span start unless one tensor is larger) as read-only file mappings, each
// tensor a slice; unaligned tensors are copied.
static int bind_weights(q35_engine *e, const char *directory) {
  const q35_manifest *m = &e->m;
  e->handles = calloc(m->count ? m->count : 1, sizeof *e->handles);
  span_entry *list = calloc(m->count ? m->count : 1, sizeof *list);
  if (!e->handles || !list) {
    free(list);
    return fail(e->f.error, sizeof e->f.error, "out of memory");
  }
  if (m->checkpoint) {
    free(list);
    return bind_checkpoint(e);
  }
  int st = 0;
  for (uint32_t f = 0; f < m->file_count && !st; ++f) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->count; ++i)
      if (m->tensors[i].file == f && m->tensors[i].role &&
          (!e->store || !strstr(m->tensors[i].name, ".mlp.switch_mlp.")))
        list[n++] = (span_entry){i, m->tensors[i].offset, m->tensors[i].bytes};
    if (!n)
      continue;
    qsort(list, n, sizeof *list, by_offset);
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", directory, m->files[f]);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
      st = fail(e->f.error, sizeof e->f.error, "%s: %s", path, strerror(errno));
      break;
    }
    if (copy_tensors(e, fd, list, n))
      st = fail(e->f.error, sizeof e->f.error, "cannot copy the weights of %s", path);
    for (uint32_t i = 0; i < n && !st;) {
      uint32_t first = i;
      uint64_t start = list[i].offset, end = start + list[i].bytes;
      for (++i; i < n && list[i].offset + list[i].bytes - start <= Q35_SPAN_LIMIT;
           ++i)
        end = list[i].offset + list[i].bytes;
      int backing = -1;
      for (uint32_t j = first; j < i && !st; ++j) {
        const span_entry *t = &list[j];
        if (t->offset % 8)
          continue; // copied above
        if (backing < 0 && (backing = stage_map_file(fd, start, end - start)) < 0) {
          st = fail(e->f.error, sizeof e->f.error, "cannot map %s: %s", path, strerror(errno));
          break;
        }
        int h = stage_mapped_slice((unsigned)backing, t->offset - start, t->bytes);
        if (h < 0)
          st = fail(e->f.error, sizeof e->f.error, "cannot bind %s",
                    m->tensors[t->index].name);
        else
          e->handles[t->index] = (uint32_t)h;
      }
    }
    close(fd);
  }
  free(list);
  return st;
}

static int bind_tensor(q35_engine *e, uint32_t *out, qd_matrix *matrix,
                       const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (matrix && e->f.c.exl3) {
    char *suffix = strrchr(name, '.');
    if (!suffix || strcmp(suffix, ".weight"))
      return fail(e->f.error, sizeof e->f.error, "invalid EXL3 module %s", name);
    *suffix = 0;
    return qd_exl3_bind_matrix(e->weights, name, matrix, e->f.error, sizeof e->f.error);
  }
  const q35_tensor *t = q35_manifest_find(&e->m, name);
  if (!t || !t->role)
    return fail(e->f.error, sizeof e->f.error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (matrix) {
    *matrix = (qd_matrix){.weight = h, .bits = t->bits,
                          .group = t->bits ? (t->group ? t->group : e->f.c.quant_group) : 0};
    if (t->bits) {
      matrix->scales = e->handles[t->scale_index];
      matrix->biases = e->handles[t->bias_index];
    }
  } else if (t->bits) {
    return fail(e->f.error, sizeof e->f.error, "unexpected packed tensor %s", name);
  } else {
    *out = h;
  }
  return 0;
}

// Keep exported F32 rates intact. Widen only the tiny per-head vector on
// BF16 checkpoints, so the recurrence always reads F32 without a branch.
static int bind_decay(q35_engine *e, uint32_t *out, uint32_t layer) {
  char name[256];
  snprintf(name, sizeof name, "%slayers.%u.linear_attn.A_log", e->m.prefix, layer);
  const q35_tensor *t = q35_manifest_find(&e->m, name);
  if (!t || !t->role)
    return fail(e->f.error, sizeof e->f.error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (!strcmp(t->dtype, "F32")) {
    *out = h;
    return 0;
  }
  int wide = stage_buffer(e->f.c.v_heads * sizeof(float));
  uint32_t *dst = wide > 0 ? stage_data((unsigned)wide) : NULL;
  const uint16_t *src = stage_mapped_data(h);
  if (!src)
    src = stage_data(h);
  if (!src || !dst)
    return fail(e->f.error, sizeof e->f.error, "cannot widen %s", name);
  for (uint32_t i = 0; i < e->f.c.v_heads; ++i)
    dst[i] = (uint32_t)src[i] << 16;
  *out = (uint32_t)wide;
  return 0;
}

#define need(e, out, ...) bind_tensor(e, out, NULL, __VA_ARGS__)
#define need_matrix(e, out, ...) bind_tensor(e, NULL, out, __VA_ARGS__)

static int bind_roles(q35_engine *e) {
  const q35_config *c = &e->f.c;
  const char *P = e->m.prefix;
  int err = need_matrix(e, &e->f.embed, "%sembed_tokens.weight", P) ||
            need(e, &e->f.norm_f, "%snorm.weight", P);
  e->f.head = e->f.embed;
  if (!err && e->m.head[0])
    err = need_matrix(e, &e->f.head, "%s", e->m.head);
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    q35_layer *L = &e->f.layer[l];
#define M(field, suffix) need_matrix(e, &L->field, "%slayers.%u." suffix, P, l)
#define W(field, suffix) need(e, &L->field, "%slayers.%u." suffix, P, l)
    if (W(in_norm, "input_layernorm.weight") || W(post_norm, "post_attention_layernorm.weight"))
      return -1;
    if (c->experts) {
      if (c->exl3) {
        char stem[160];
        snprintf(stem, sizeof stem, "%slayers.%u.", P, l);
        err = qd_expert_bind_exl3(e->weights, stem, &L->experts, e->f.error, sizeof e->f.error);
      } else if (e->store) {
        err = M(experts.router, "mlp.gate.weight");
        if (!err) {
          static const char *const parts[] = {"gate_proj", "up_proj", "down_proj"};
          qd_matrix *banks[] = {&L->experts.gate, &L->experts.up, &L->experts.down};
          for (int p = 0; p < 3 && !err; ++p) {
            char name[256];
            snprintf(name, sizeof name, "%slayers.%u.mlp.switch_mlp.%s.weight", P, l, parts[p]);
            const q35_tensor *t = q35_manifest_find(&e->m, name);
            if (!t || !t->role)
              err = fail(e->f.error, sizeof e->f.error, "missing Qwen3.5 tensor %s", name);
            else
              *banks[p] = (qd_matrix){.bits = t->bits,
                                      .group = t->bits ? (t->group ? t->group : c->quant_group) : 0};
          }
          if (!err)
            qd_moe_bind_layer(e->store, &e->experts, l, &L->experts);
        }
      } else
        err = M(experts.router, "mlp.gate.weight") ||
              M(experts.gate, "mlp.switch_mlp.gate_proj.weight") ||
              M(experts.up, "mlp.switch_mlp.up_proj.weight") ||
              M(experts.down, "mlp.switch_mlp.down_proj.weight");
      err = err || M(shared_gate, "mlp.shared_expert_gate.weight") ||
            M(gate, "mlp.shared_expert.gate_proj.weight") ||
            M(up, "mlp.shared_expert.up_proj.weight") ||
            M(down, "mlp.shared_expert.down_proj.weight");
    } else
      err = M(gate, "mlp.gate_proj.weight") || M(up, "mlp.up_proj.weight") ||
            M(down, "mlp.down_proj.weight");
    if (err)
      break;
    if (c->kind[l] == 'L')
      err = (e->m.fused_qkvz ? M(qkvz, "linear_attn.in_proj_qkvz.weight")
                             : (M(qkv, "linear_attn.in_proj_qkv.weight") ||
                                M(z, "linear_attn.in_proj_z.weight"))) ||
            (e->m.fused_ba ? M(ba, "linear_attn.in_proj_ba.weight")
                           : (M(a, "linear_attn.in_proj_a.weight") ||
                              M(b, "linear_attn.in_proj_b.weight"))) ||
            bind_decay(e, &L->a_log, l) || W(dt_bias, "linear_attn.dt_bias") ||
            W(conv_w, "linear_attn.conv1d.weight") ||
            W(gnorm, "linear_attn.norm.weight") ||
            M(out, "linear_attn.out_proj.weight");
    else
      err = M(q, "self_attn.q_proj.weight") || M(k, "self_attn.k_proj.weight") ||
            M(v, "self_attn.v_proj.weight") || M(o, "self_attn.o_proj.weight") ||
            W(q_norm, "self_attn.q_norm.weight") ||
            W(k_norm, "self_attn.k_norm.weight");
#undef W
#undef M
  }
  if (!err && e->f.loop.loopres) {
    qd_router *r = &e->f.router;
    err = need(e, &r->query_norm, "loopres.norm_query.weight") ||
          need(e, &r->key_norm, "loopres.norm_key.weight") ||
          need(e, &r->keys, "loopres.k_loop") ||
          need(e, &r->bias, "loopres.rel_bias") ||
          need(e, &r->pseudo, "loopres.w_pseudo");
    for (uint32_t i = 0; !err && i < 9; ++i)
      err = need(e, &r->a[i], "loopres.A_q.%u", i) ||
            need(e, &r->b[i], "loopres.B_q.%u", i);
  } else if (!err && e->f.loop.present)
    err = need_matrix(e, &e->f.loop_proj, "projection.weight") ||
          need(e, &e->f.loop_initial, "initial_state");
  return err ? -1 : 0;
}

#undef need_matrix

static uint32_t zero_buf(q35_engine *e, size_t bytes) {
  int h = stage_buffer(bytes ? bytes : 16);
  if (h <= 0) {
    fail(e->f.error, sizeof e->f.error, "cannot allocate %zu-byte buffer", bytes);
    return 0;
  }
  return (uint32_t)h;
}

static float bf16_value(const uint8_t *p) {
  uint32_t u = (uint32_t)(p[0] | p[1] << 8) << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// flash_loop._Loop: step = softplus(f32(dt_bias)); scale = bf16(step);
// decay = bf16(exp(-step * exp(f32(log_a)))). MLX softplus is
// logaddexp(x, 0) in F32.
static int loop_constants(q35_engine *e) {
  uint32_t H = e->f.c.hidden, dt, la;
  if (need(e, &dt, "dt_bias") || need(e, &la, "log_a"))
    return -1;
  const uint8_t *pd = stage_mapped_data(dt), *pl = stage_mapped_data(la);
  if (!(e->f.loop_scale = zero_buf(e, H * 2u)) ||
      !(e->f.loop_decay = zero_buf(e, H * 2u)))
    return -1;
  uint16_t *scale = stage_data(e->f.loop_scale), *decay = stage_data(e->f.loop_decay);
  if (!pd || !pl || !scale || !decay)
    return fail(e->f.error, sizeof e->f.error, "cannot read the loop weights");
  for (uint32_t i = 0; i < H; ++i) {
    float x = bf16_value(pd + 2 * i);
    float step = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    scale[i] = qd_bf16_nearest(step);
    decay[i] = qd_bf16_nearest(expf(-step * expf(bf16_value(pl + 2 * i))));
  }
  return 0;
}

#undef need

static int bind_draft(q35_engine *e) {
  block_draft_size(&e->draft, e->options.capacity, e->options.chunk);
  if (block_draft_load(&e->draft, e->draft_ck, &e->draft_weights, e->f.error, sizeof e->f.error))
    return -1;
  e->draft.embed = e->f.embed;
  e->draft.head = e->f.head;
  e->draft.exl3 = e->f.c.exl3;
  e->f.draft = &e->draft;
  return 0;
}

// Whether verify blocks run, for copied drafts or a draft model.
static int verifies(const q35_engine *e) { return e->copier.gram || e->draft_ck; }

static int alloc_state(q35_engine *e) {
  const q35_config *c = &e->f.c;
  uint32_t cap = e->options.capacity, H = c->hidden;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * q35_conv_dim(c) * 2u;
  e->rec_bytes = (uint64_t)c->v_heads * c->v_dim * c->k_dim * 4u;
  uint32_t k_row = qd_kv_k_row_bytes(e->f.kv_q4, c->head_dim);
  uint32_t v_row = qd_kv_v_row_bytes(e->f.kv_q4, c->head_dim);
  size_t kv_k = (size_t)c->n_kv * cap * k_row;
  size_t kv_v = (size_t)c->n_kv * cap * v_row;
  for (uint32_t v = 0; v < e->f.visit_count; ++v) {
    q35_state *S = &e->f.state[v];
    if (c->kind[e->f.visits[v]] == 'L') {
      if (!(S->conv = zero_buf(e, e->conv_bytes)) ||
          !(S->rec = zero_buf(e, e->rec_bytes)))
        return -1;
    } else if (!(S->k_cache = zero_buf(e, kv_k)) ||
               !(S->v_cache = zero_buf(e, kv_v))) {
      return -1;
    }
  }
  uint32_t blocks = (c->vocab + QD_ARGMAX_SPAN - 1) / QD_ARGMAX_SPAN;
  // Drafts keep each GatedDeltaNet visit's state and inputs across a verify
  // block, and one logits row per verified ID.
  uint32_t vrows = verifies(e) ? Q35_VERIFY_ROWS : 1u;
  if (verifies(e)) {
    uint32_t cd = q35_conv_dim(c);
    for (uint32_t v = 0; v < e->f.visit_count; ++v) {
      q35_state *S = &e->f.state[v];
      if (c->kind[e->f.visits[v]] != 'L')
        continue;
      if (!(S->conv_save = zero_buf(e, e->conv_bytes)) ||
          !(S->rec_save = zero_buf(e, e->rec_bytes)) ||
          !(S->in_qkv = zero_buf(e, (size_t)vrows * cd * 2u)) ||
          !(S->in_conv = zero_buf(e, (size_t)vrows * cd * 2u)) ||
          !(S->in_a = zero_buf(e, (size_t)vrows * c->v_heads * 2u)) ||
          !(S->in_b = zero_buf(e, (size_t)vrows * c->v_heads * 2u)))
        return -1;
    }
    if (!(e->f.row_vals = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(e->f.row_ids = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(e->f.row_tokens = zero_buf(e, (size_t)vrows * 4u)))
      return -1;
    if (!(e->history = malloc((size_t)cap * sizeof *e->history)))
      return fail(e->f.error, sizeof e->f.error, "out of memory");
  }
  uint32_t work = qd_work_rows(e->options.chunk, vrows, e->options.capacity);
  if (!(e->f.image_positions = zero_buf(e, (size_t)work * 4u)) ||
      !(e->f.io_ids = zero_buf(e, (size_t)work * 4u)) ||
      !(e->f.dummy = zero_buf(e, 256)) ||
      !(e->f.logits = zero_buf(e, (size_t)vrows * c->vocab * 2u)) ||
      !(e->f.pairs = zero_buf(e, (size_t)blocks * 8u)) ||
      !(e->f.token = zero_buf(e, 64)) ||
      !(e->f.allow = zero_buf(e, (size_t)(c->vocab + 31) / 32 * 4u)))
    return -1;
  (void)H;
  e->draft.dummy = e->f.dummy;
  qd_park_layout layout = {.visits = e->f.visit_count, .logits = e->f.logits,
                             .token = e->f.token, .vocab = c->vocab,
                             .kv_heads = c->n_kv, .kv_row_bytes = k_row,
                             .kv_v_row_bytes = v_row,
                             .capacity = cap, .conv_bytes = e->conv_bytes,
                             .rec_bytes = e->rec_bytes};
  for (uint32_t v = 0; v < e->f.visit_count; ++v) {
    const q35_state *S = &e->f.state[v];
    layout.state[v] = c->kind[e->f.visits[v]] == 'L'
                          ? (qd_park_state){.kind = 'L', .a = S->conv, .b = S->rec}
                          : (qd_park_state){.kind = 'A', .a = S->k_cache, .b = S->v_cache};
  }
  // The draft's rings hold its last positions only, so they are rolling state.
  uint64_t ring = block_draft_kv_bytes(&e->draft);
  for (uint32_t i = 0; e->f.draft && i < BLOCK_DRAFT_LAYERS; ++i)
    layout.state[layout.visits++] = (qd_park_state){
        .kind = 'R', .a = e->draft.layer[i].kc, .b = e->draft.layer[i].vc,
        .a_bytes = ring, .b_bytes = ring};
  qd_park_init(&e->park, &layout, e->options.park_count, e->options.park_bytes);
  e->ops = calloc(Q35_MAX_OPS, sizeof *e->ops);
  e->chunks = malloc((e->options.capacity + 1u) * sizeof *e->chunks);
  e->chunk_s = malloc((e->options.capacity + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunks || !e->chunk_s)
    return fail(e->f.error, sizeof e->f.error, "out of memory");
  return 0;
}

// Zero the rolling state; attention caches are written before they are read.
static void reset_state(q35_engine *e) {
  for (uint32_t v = 0; v < e->f.visit_count; ++v)
    if (e->f.c.kind[e->f.visits[v]] == 'L') {
      memset(stage_data(e->f.state[v].conv), 0, e->conv_bytes);
      memset(stage_data(e->f.state[v].rec), 0, e->rec_bytes);
    }
  e->pos = 0;
}

// Image rows for the forward graph (q35_forward.overlay).
static int overlay(q35_forward *f, uint32_t xa, uint32_t start, uint32_t rows) {
  uint32_t *positions = stage_data(f->image_positions);
  uint16_t *embeddings = xa ? stage_data(xa) : NULL;
  if (!positions || !embeddings)
    return fail(f->error, sizeof f->error, "missing visual buffers");
  for (uint32_t i = 0; i < rows; ++i)
    positions[i] = qv_position(f->vision, start + i);
  qv_overlay(f->vision, start, rows, stage_data(f->io_ids), embeddings, 1);
  return 0;
}

// ---- Saved graph variants (src/graph_cache.c) -------------------------------

static int run_split_ops(q35_engine *e, const qd_op *ops, uint32_t count) {
  const q35_forward *f = &e->f;
  uint32_t rows = f->last_rows;
  for (uint32_t c = 0; c <= f->cut_count; ++c) {
    uint32_t start = c ? f->cuts[c - 1u] : 0u;
    uint32_t end = c < f->cut_count ? f->cuts[c] : count;
    if (qd_graph_cache_run(&e->cache, ops + start, end - start, &e->gpu_seconds, e->f.error,
                           sizeof e->f.error))
      return -1;
    if (c == f->cut_count)
      break;
    uint32_t layer = f->cut_layer[c];
    if (f->step_mode) {
      uint32_t *ids = stage_data(f->expert_ids);
      if (!ids || qd_moe_load_step(e->store, &e->experts, layer, ids, rows * f->c.top_k,
                                   e->f.error, sizeof e->f.error))
        return -1;
    } else {
      uint32_t *owner = stage_data(f->expert_owner);
      const uint32_t *runs = stage_data(f->expert_runs);
      uint32_t max_runs = qd_expert_runs(rows * f->c.top_k, f->c.experts);
      if (!owner || !runs ||
          qd_moe_load_chunk(e->store, &e->experts, layer, owner, runs, max_runs, e->f.error,
                            sizeof e->f.error))
        return -1;
      if (c + 1u < f->cut_count && rows * f->c.top_k >= f->c.experts)
        (void)qd_expert_store_ahead(e->store, f->cut_layer[c + 1u]);
    }
  }
  return 0;
}

static int submit_ops(q35_engine *e, const qd_op *ops, uint32_t count) {
  if (e->store && e->f.cut_count)
    return run_split_ops(e, ops, count);
  return qd_graph_cache_run(&e->cache, ops, count, &e->gpu_seconds, e->f.error,
                            sizeof e->f.error);
}

// ---- Running ---------------------------------------------------------------

static int run_rows(q35_engine *e, const uint32_t *ids, uint32_t rows, int want,
                    uint32_t *next) {
  uint32_t *dev = stage_data(e->f.io_ids);
  if (!dev)
    return fail(e->f.error, sizeof e->f.error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (q35_forward_build(&e->f, e->pos, rows, want, e->ops, Q35_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  e->tap_rows = rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->f.token);
    if (tok >= e->f.c.vocab)
      return fail(e->f.error, sizeof e->f.error,
                  "no allowed finite logit (head restriction or nonfinite)");
    *next = tok;
  }
  return 0;
}

static int build_step(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  q35_engine *e = engine;
  return q35_forward_build(&e->f, pos, 1, Q35_STEP, ops, Q35_MAX_OPS, count);
}

// Execute a 1-row decode step while overlapping host encoding of pos + 1 into
// the alternate command-buffer slot.
static int run_row_pipelined(q35_engine *e, uint32_t id, int has_next,
                             qd_step_pipeline *p, uint32_t *next) {
  if (e->f.vision || e->store || stage_profiling()) {
    qd_step_discard(p);
    return run_rows(e, &id, 1, Q35_STEP, next);
  }
  uint32_t *dev = stage_data(e->f.io_ids);
  if (!dev) {
    qd_step_discard(p);
    return fail(e->f.error, sizeof e->f.error, "unmapped io.ids");
  }
  dev[0] = id;
  if (qd_step_run(&e->cache, p, e->pos, has_next, build_step, e, e->ops, &e->gpu_seconds,
                  e->f.error, sizeof e->f.error))
    return -1;
  e->pos += 1u;
  e->tap_rows = 1u;
  uint32_t tok = *(const uint32_t *)stage_data(e->f.token);
  if (tok >= e->f.c.vocab) {
    qd_step_discard(p);
    return fail(e->f.error, sizeof e->f.error,
                "no allowed finite logit (head restriction or nonfinite)");
  }
  *next = tok;
  return 0;
}

static int check_request(q35_engine *e, const uint32_t *ids, uint32_t count,
                         uint32_t tokens) {
  if (e->failed)
    return fail(e->f.error, sizeof e->f.error, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return fail(e->f.error, sizeof e->f.error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->f.c.vocab)
      return fail(e->f.error, sizeof e->f.error, "token ID outside vocabulary");
  return 0;
}

// Only prefill the unmatched suffix (qd_park_resume). Forced boundaries
// let tests compare against a fresh request with exactly the same prefill
// arithmetic. Returns 1 when q->prefill_progress cancels at a chunk
// boundary: the live conversation no longer matches the advanced rolling
// state and is dropped. Parked conversations are independent copies.
static int prefill(q35_engine *e, const uint32_t *ids, uint32_t count,
                   const uint32_t *splits, uint32_t split_count, uint32_t *first,
                   const qd_engine_request *q, qd_engine_result *r) {
  // Image rows are not ID addressable; a head restriction changes the saved
  // top ID and taps describe the last forward.
  e->reusing = q && q->reuse && !q->vision && !e->f.restricted && !e->f.tap_count;
  uint32_t disk_mark = 0;
  int use_disk = 0;
  if (e->reusing) {
    if (qd_park_resume(&e->park, stage_data, ids, count, r))
      return fail(e->f.error, sizeof e->f.error, "cannot allocate Qwen3.5 prompt snapshot");
    if (!r->reused && q->early_mark && !split_count && e->park.disk.store &&
        count > e->options.chunk) {
      uint32_t limit = count - 1u < 12288u ? count - 1u : 12288u;
      disk_mark = (limit / e->options.chunk) * e->options.chunk;
      if (disk_mark && (!q->turn_mark || q->turn_mark >= disk_mark)) {
        use_disk = 1;
        double tp = now();
        uint32_t got = qd_park_disk_resume(&e->park, stage_data, ids,
                                           disk_mark, e->options.chunk);
        if (got) {
          r->reused = got;
          if (got > r->shared)
            r->shared = got;
          r->reuse_source = QD_REUSE_PREFIX_DISK;
        } else if (r->shared >= e->options.chunk && r->shared < disk_mark) {
          // On a fork, checkpoint the last full chunk common to both
          // branches. Do not shorten the lookup or split a prefill chunk.
          disk_mark = (r->shared / e->options.chunk) * e->options.chunk;
        }
        r->park_s += now() - tp;
      }
    }
    e->pos = r->reused;
  } else {
    qd_park_clear_live(&e->park);
  }
  if (!r->reused) {
    double t = now();
    reset_state(e);
    r->reset_s = now() - t;
  }
  // Checkpoint where the final assistant turn starts (q->turn_mark). Qwen3.5
  // prefill gives the same IDs for any chunk boundaries.
  uint32_t turn = e->reusing && q->turn_mark > e->pos && q->turn_mark < count ? q->turn_mark : 0;
  uint32_t n = 0, chunk = e->options.chunk;
  for (uint32_t i = e->pos; i < count;) {
    uint32_t end = i + chunk < count ? i + chunk : count;
    for (uint32_t s = 0; s < split_count; ++s)
      if (splits[s] > i && splits[s] < end)
        end = splits[s];
    if (turn > i && turn < end)
      end = turn;
    e->chunks[n++] = end - i;
    i = end;
  }
  r->chunks = n;
  if (!n)
    *first = *(const uint32_t *)stage_data(e->f.token);
  for (uint32_t i = 0, done = e->pos; i < n; ++i) {
    double tc = now();
    if (run_rows(e, ids + done, e->chunks[i], i + 1 == n, first))
      return -1;
    e->chunk_s[i] = now() - tc;
    done += e->chunks[i];
    if (turn && done == turn)
      qd_park_save_turn(&e->park, stage_data, turn);
    int cancelled = i + 1 < n && q && q->prefill_progress &&
                    q->prefill_progress(q->context, done, count);
    if (!cancelled && use_disk && done == disk_mark) {
      double tp = now();
      qd_park_disk_save(&e->park, stage_data, ids, done, e->options.chunk);
      r->park_s += now() - tp;
    }
    if (cancelled) {
      r->chunks = i + 1;
      r->chunk_seconds = e->chunk_s;
      qd_park_clear_live(&e->park);
      e->reusing = 0;
      return 1;
    }
  }
  r->chunk_seconds = e->chunk_s;
  if (e->reusing)
    qd_park_save_prompt(&e->park, stage_data, ids, count, r->reused);
  return 0;
}

static void finish_result(const q35_engine *e, qd_engine_result *r) {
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

// ---- Drafts ------------------------------------------------------------------

// Drafts run only where a verify block is an exact stand-in for one-row
// steps: an unrestricted head, no taps and no image rows. Other requests
// leave the draft model's K and V behind, and none of them can be resumed.
static int drafts_on(q35_engine *e, const qv_prompt *vision) {
  int on = verifies(e) && !e->f.restricted && !e->f.allow_count && !e->f.tap_count && !vision;
  e->f.draft = on && e->draft_ck ? &e->draft : NULL;
  return on;
}

// rows IDs from e->pos in one forward with every row's logits and ID.
static int run_verify(q35_engine *e, const uint32_t *ids, uint32_t rows) {
  uint32_t *dev = stage_data(e->f.io_ids);
  if (!dev)
    return fail(e->f.error, sizeof e->f.error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (q35_forward_build(&e->f, e->pos, rows, Q35_VERIFY, e->ops, Q35_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  e->tap_rows = rows;
  return 0;
}

// Keep the first keep rows of the verify block that started at start.
static int run_rollback(q35_engine *e, uint32_t start, uint32_t keep) {
  uint32_t count = 0;
  if (q35_forward_rollback(&e->f, keep, e->ops, Q35_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos = start + keep;
  return 0;
}

static int pause_turn(q35_engine *e, const qd_engine_request *q,
                      const uint32_t *prompt_ids, uint32_t prompt_count,
                      const uint32_t *gen_ids, uint32_t gen_count,
                      uint32_t max_tokens, const uint32_t *stops,
                      uint32_t stop_count, int sample,
                      const qd_engine_sampling *samp, double first_id_s,
                      double decode_gpu_s, const qd_engine_result *r) {
  if (!q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t dev_bytes = qd_park_turn_bytes(&e->park, e->pos);
  if (!qd_turn_fits(q->turn_max_bytes, prompt_count, gen_count, dev_bytes, 0))
    return 0;
  const qd_turn_source source = {
      .arch = QD_ARCH_QWEN35, .capacity = e->options.capacity, .pos = e->pos,
      .prompt = prompt_ids, .prompt_count = prompt_count,
      .generated = gen_ids, .gen_count = gen_count,
      .max_tokens = max_tokens, .stops = stops, .stop_count = stop_count,
      .sampling = sample ? samp : NULL, .sampler_rng = sample ? qs_rng(e->sampler) : 0,
      .copy_misses = e->copier.misses, .copy_pause = e->copier.pause,
      .reuse = (uint32_t)e->reusing, .mtp = r->mtp, .copy = r->copy,
      .first_id_s = first_id_s, .decode_gpu_s = decode_gpu_s,
  };
  qd_turn_state *ts = qd_turn_capture(&source, dev_bytes);
  if (!ts)
    return -1;
  if (dev_bytes)
    qd_park_turn_transfer(&e->park, stage_data, ts->device_state, e->pos, 0);
  qd_park_pause_marks(&e->park, ts, q->turn_max_bytes);
  *q->turn_out = ts;
  return 1;
}

// A pass that verifies r rows costs 1 + k_row_slope (r - 3) passes of three,
// and a one-row step k_plain_cost of them. On the 27B a one-row step takes
// 31.0 ms and a block 51.3 at two rows, 55.4 at eight (docs/experiments.md).
#ifndef Q35_DRAFT_BENCH // tests/qwen35_draft_bench.c measures them
const
#endif
static double k_row_slope = 0.014, k_plain_cost = 0.6;

// Draft after the unconsumed ID anchor at e->pos. Returns how many of the
// proposals are worth verifying (0: a one-row step writes IDs faster), or -1.
static int propose(q35_engine *e, uint32_t anchor, uint32_t most, uint32_t *out, int sample) {
  float confidence[BLOCK_DRAFT_ROWS];
  if (most > e->max_drafts)
    most = e->max_drafts;
  const block_draft_runner run = {&e->f.scratch, &e->cache, e->ops, Q35_MAX_OPS,
                                  &e->gpu_seconds, e->f.error, sizeof e->f.error};
  if (block_draft_propose(e->f.draft, &run, e->pos, anchor, most, out, confidence))
    return -1;
  if (!sample && e->costs.cap)
    return (int)qd_measured_rows(&e->costs, confidence, most + 1u) - 1;
  uint32_t rows = qd_verify_width(confidence, 2, most + 1u, 0, 0, 0.0, k_row_slope, 0.0);
  double reach = 1, expected = 1; // as qd_verify_width counts them
  for (uint32_t i = 0; i + 1u < rows; ++i)
    expected += reach *= 0.95 * (double)confidence[i];
  return expected * k_plain_cost > 1 + k_row_slope * ((double)rows - 3) ? (int)rows - 1 : 0;
}

// Decode after the prefill (first: its greedy ID) with drafts. Each step
// forwards the last ID plus the IDs that followed the latest earlier match of
// the last copy_gram IDs, or else the draft model's proposals; row r's logits
// are those a one-row step would see after the block's first r + 1 IDs, so
// greedy picks and seeded draws (one per emitted ID, in order) equal plain
// decoding's. A rejected row restores the recurrent state to the accepted rows
// (run_rollback). out, when set, receives the emitted IDs; q->emit may replace
// an ID, which then ends the block like a rejection.
static int draft_decode(q35_engine *e, const qd_engine_request *q, uint32_t first,
                        uint32_t *out, int sample, double start,
                        const qd_turn_state *resume, qd_engine_result *r) {
  uint32_t V = e->f.c.vocab, *h = e->history;
  uint32_t prompt_count = resume ? resume->prompt_count : q->count;
  uint32_t max_tokens = resume ? resume->max_tokens : q->max_tokens;
  uint32_t stop_count = resume ? resume->stop_count : q->stop_count;
  const uint32_t *stops = resume ? resume->stops : q->stops;
  const qd_engine_sampling *samp = resume ? &resume->sampling : q->sampling;
  uint32_t n = prompt_count;
  uint32_t block[Q35_VERIFY_ROWS] = {0}, drafts = 0, row = 0, block_start = 0;
  // IDs a block copies after the last one, which the ID buffer holds too.
  uint32_t limit = Q35_VERIFY_ROWS - 1u;
  if (limit > e->copier.limit)
    limit = e->copier.limit;
  int verified = 0, copied = 0;
  uint32_t i = 0, id = first;
  double first_at = now(), gpu0 = e->gpu_seconds, gpu_base = 0;
  qd_step_pipeline pipe = {0};
  if (resume) {
    memcpy(h, resume->ids,
           ((size_t)prompt_count + resume->generated) * sizeof *h);
    n = prompt_count + resume->generated;
    e->pos = resume->pos;
    e->copier.misses = resume->copy_misses;
    e->copier.pause = resume->copy_pause;
    memcpy(r->mtp, resume->stats_mtp, sizeof r->mtp);
    memcpy(r->copy, resume->stats_copy, sizeof r->copy);
    r->first_id_s = resume->first_id_s;
    r->generated = resume->generated;
    gpu_base = resume->decode_gpu_s;
    i = resume->generated - 1u;
    id = resume->pending_id;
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
        return fail(e->f.error, sizeof e->f.error, "no finite sampling candidates");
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
      return fail(e->f.error, sizeof e->f.error,
                  "no allowed finite logit (head restriction or nonfinite)");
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
      r->copy[2] += copied;
    }
    if (stop || i + 1 == max_tokens) {
      qd_step_discard(&pipe);
      // Leave the state after the consumed IDs and the last ID's logits and
      // greedy ID in row 0, as plain decoding does.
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
      return fail(e->f.error, sizeof e->f.error, "replacement token outside vocabulary");
    }
    if (sample)
      qs_record(e->sampler, id);
    if (e->reusing) // the state consumes id below (accepted row or next block)
      qd_park_push_live(&e->park, id);
    h[n++] = id;
    if (accepted) {
      ++row; // this ID was the block's row + 1 input: already consumed
      continue;
    }
    if (verified) {
      qd_step_discard(&pipe);
      if (copied)
        qd_copy_observe(&e->copier, drafts, row);
      if (drafts > row && run_rollback(e, block_start, row + 1))
        return -1;
    }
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
    block[0] = id;
    uint32_t room = max_tokens - i - 1u; // IDs still to write
    drafts = qd_copy_propose(&e->copier, h, n, room, block + 1);
    if (drafts > limit)
      drafts = limit;
    // A copy that ends with the history is one period of text that repeats.
    // Go on with it: the decode kernels take as long for a shorter block.
    for (uint32_t period = drafts; drafts && drafts < limit && drafts + 1u < room; ++drafts)
      block[drafts + 1u] = block[drafts + 1u - period];
    copied = drafts != 0;
    // The last ID of a reply is never consumed, so it needs no row.
    if (!drafts && e->f.draft && room > 1u) {
      int proposed = propose(e, id, room - 1u, block + 1, sample);
      if (proposed < 0)
        return -1;
      drafts = (uint32_t)proposed;
    }
    block_start = e->pos;
    row = 0;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&pipe);
      r->copy[0] += copied;
      r->copy[1] += copied ? drafts : 0u;
      r->mtp[0] += drafts;
      ++r->mtp[3];
      if (run_verify(e, block, drafts + 1))
        return -1;
      verified = 1;
    } else {
      uint32_t next;
      if (run_row_pipelined(e, block[0], !e->f.draft && i + 2u < max_tokens, &pipe, &next))
        return -1;
      verified = 0;
    }
  }
  qd_step_discard(&pipe);
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = gpu_base + (e->gpu_seconds - gpu0);
  return 0;
}

static int q35_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                        uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  q35_engine *e = (q35_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  e->f.vision = NULL;
  if (check_request(e, ids, count, tokens))
    return -1;
  e->failed = 1;
  int drafting = drafts_on(e, NULL);
  double start = now();
  if (prefill(e, ids, count, NULL, 0, &out[0], NULL, r))
    return -1;
  if (drafting) {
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
  e->f.vision = NULL;
  e->failed = 0;
  return 0;
}

// Streamed greedy or seeded draws. splits force prefill
// chunk boundaries (tests).
static int q35_stream(qd_adapter *a, const qd_engine_request *q,
                      qd_engine_result *r) {
  q35_engine *e = (q35_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
  if (q->turn_out)
    *q->turn_out = NULL;
  if (e->f.c.exl3 && q->vision)
    return fail(e->f.error, sizeof e->f.error, "Qwen3.5 EXL3 accepts text only");
  const qd_turn_state *ts = q->resume_turn;
  if (ts) {
    if (e->failed ||
        qd_turn_state_validate(ts, QD_ARCH_QWEN35, e->options.capacity,
                               e->f.c.vocab))
      return fail(e->f.error, sizeof e->f.error, "invalid Qwen3.5 turn state");
    size_t need_dev = qd_park_turn_bytes(&e->park, ts->pos);
    if (ts->device_bytes != need_dev)
      return fail(e->f.error, sizeof e->f.error, "Qwen3.5 turn state size mismatch");
    int sample = ts->has_sampling;
    if (sample && qs_restore(&e->sampler, e->f.c.vocab, &ts->sampling,
                             ts->sampler_rng, ts->ids, ts->prompt_count,
                             ts->generated))
      return fail(e->f.error, sizeof e->f.error, "cannot restore Qwen3.5 sampler");
    e->f.vision = NULL;
    e->reusing = q->reuse && ts->reuse && !e->f.restricted && !e->f.tap_count;
    e->failed = 1;
    qd_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
    if (e->reusing)
      qd_park_resume_marks(&e->park, q->resume_turn);
    e->pos = ts->pos;
    if (drafts_on(e, q->vision)) {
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
    if (q->preempt_check && q->turn_out) {
      hist = malloc((size_t)(ts->prompt_count + ts->max_tokens) * sizeof *hist);
      if (!hist)
        return fail(e->f.error, sizeof e->f.error, "out of memory");
      memcpy(hist, ts->ids, hlen * sizeof *hist);
    }
    for (;;) {
      if (run_rows(e, &id, 1, Q35_STEP, &id)) {
        free(hist);
        return -1;
      }
      if (sample) {
        int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), e->f.restricted ? stage_data(e->f.allow) : NULL);
        if (choice < 0) {
          free(hist);
          return fail(e->f.error, sizeof e->f.error, "no finite sampling candidates");
        }
        id = (uint32_t)choice;
      }
      id = qs_hold(q->constraint, id, stage_data(e->f.logits), e->f.c.vocab,
                   sample ? e->sampler : NULL);
      if (id >= e->f.c.vocab) {
        free(hist);
        return fail(e->f.error, sizeof e->f.error, "no ID may come next");
      }
      ++n;
      uint32_t emitted = id;
      int stop = is_stop(ts->stops, ts->stop_count, id);
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted;
      if (stop || n >= ts->max_tokens)
        break;
      if (id >= e->f.c.vocab) {
        free(hist);
        return fail(e->f.error, sizeof e->f.error, "replacement token outside vocabulary");
      }
      if (sample)
        qs_record(e->sampler, id);
      if (e->reusing)
        qd_park_push_live(&e->park, id);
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
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->f.c.vocab, q->sampling, q->ids, q->count))
    return fail(e->f.error, sizeof e->f.error, "invalid sampling parameters or allocation failure");
  if (q->vision && (e->f.loop.present || e->f.c.rot_dims != 64 ||
                    !qv_valid(q->vision, q->ids, q->count, e->f.c.hidden)))
    return fail(e->f.error, sizeof e->f.error, "invalid image request");
  e->f.vision = q->vision;
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  int drafting = drafts_on(e, q->vision);
  double start = now();
  uint32_t id = 0, n = 0;
  int status = prefill(e, q->ids, q->count, q->splits, q->split_count, &id, q, r);
  if (status < 0)
    return -1;
  if (status) {
    finish_result(e, r);
    e->f.vision = NULL;
    e->failed = 0;
    return 0;
  }
  if (drafting) {
    if (draft_decode(e, q, id, NULL, sample, start, NULL, r))
      return -1;
    finish_result(e, r);
    e->f.vision = NULL;
    e->failed = 0;
    return 0;
  }
  uint32_t *hist = NULL;
  if (q->preempt_check && q->turn_out && !q->vision && !e->f.restricted &&
      !e->f.tap_count) {
    hist = malloc((size_t)(q->count + q->max_tokens) * sizeof *hist);
    if (!hist)
      return fail(e->f.error, sizeof e->f.error, "out of memory");
    memcpy(hist, q->ids, (size_t)q->count * sizeof *hist);
  }
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  qd_step_pipeline pipe = {0};
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), e->f.restricted ? stage_data(e->f.allow) : NULL);
      if (choice < 0) {
        qd_step_discard(&pipe);
        free(hist);
        return fail(e->f.error, sizeof e->f.error, "no finite sampling candidates");
      }
      id = (uint32_t)choice;
    }
    id = qs_hold(q->constraint, id, stage_data(e->f.logits), e->f.c.vocab,
                 sample ? e->sampler : NULL);
    if (id >= e->f.c.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return fail(e->f.error, sizeof e->f.error, "no ID may come next");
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
    if (emitted != id) // emit may replace the last ID
      id = emitted;
    if (stop || n >= q->max_tokens) {
      qd_step_discard(&pipe);
      break;
    }
    if (id >= e->f.c.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return fail(e->f.error, sizeof e->f.error, "replacement token outside vocabulary");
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
    if (e->reusing)
      qd_park_push_live(&e->park, id);
    if (run_row_pipelined(e, id, n + 1u < q->max_tokens, &pipe, &id)) {
      qd_step_discard(&pipe);
      free(hist);
      return -1;
    }
  }
  qd_step_discard(&pipe);
  free(hist);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->f.vision = NULL;
  e->failed = 0;
  return 0;
}

// ---- Head restriction and taps ------------------------------------------------

static int q35_set_head(qd_adapter *a, const qd_head_restriction *h) {
  q35_engine *e = (q35_engine *)a;
  uint32_t V = e->f.c.vocab;
  uint32_t allow_count = h ? h->allow_count : 0;
  uint32_t block_count = h ? h->block_count : 0;
  if (allow_count > Q35_MAX_RANGES)
    return fail(e->f.error, sizeof e->f.error, "more than %d allowed ranges",
                Q35_MAX_RANGES);
  for (uint32_t i = 0; i < allow_count; ++i)
    if (h->allow[i].first > h->allow[i].last || h->allow[i].last >= V)
      return fail(e->f.error, sizeof e->f.error, "invalid allowed range %u-%u",
                  h->allow[i].first, h->allow[i].last);
  for (uint32_t i = 0; i < block_count; ++i)
    if (h->block[i].first > h->block[i].last)
      return fail(e->f.error, sizeof e->f.error, "invalid blocked range %u-%u",
                  h->block[i].first, h->block[i].last);
  uint32_t *bits = stage_data(e->f.allow);
  uint32_t words = (V + 31) / 32;
  if (!bits)
    return fail(e->f.error, sizeof e->f.error, "unmapped allow bitmap");
  // Allowed: inside some allow range (or anywhere without allow ranges) and
  // outside every block range.
  for (uint32_t w = 0; w < words; ++w)
    bits[w] = allow_count ? 0u : 0xffffffffu;
  for (uint32_t i = 0; i < allow_count; ++i)
    for (uint32_t id = h->allow[i].first; id <= h->allow[i].last; ++id)
      bits[id >> 5] |= 1u << (id & 31);
  for (uint32_t i = 0; i < block_count; ++i)
    for (uint32_t id = h->block[i].first; id <= h->block[i].last && id < V; ++id)
      bits[id >> 5] &= ~(1u << (id & 31));
  e->f.allow_count = allow_count;
  for (uint32_t i = 0; i < allow_count; ++i)
    e->f.allow_ranges[i] = h->allow[i];
  e->f.restricted = allow_count || block_count;
  return 0;
}

static int q35_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  q35_engine *e = (q35_engine *)a;
  if (count > Q35_MAX_TAPS)
    return fail(e->f.error, sizeof e->f.error, "more than %d taps", Q35_MAX_TAPS);
  for (uint32_t i = 0; i < count; ++i)
    if (layers[i] >= e->f.visit_count)
      return fail(e->f.error, sizeof e->f.error,
                  "tap layer %u outside %u logical layers", layers[i],
                  e->f.visit_count);
  for (uint32_t i = 0; i < count; ++i) {
    e->f.taps[i] = layers[i];
    if (!e->f.tap_buf[i] &&
        !(e->f.tap_buf[i] = zero_buf(e, (size_t)e->options.chunk * e->f.c.hidden *
                                          2u)))
      return -1;
  }
  e->f.tap_count = count;
  e->tap_rows = 0;
  return 0;
}

static const uint16_t *q35_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                               uint32_t *width) {
  const q35_engine *e = (const q35_engine *)a;
  if (i >= e->f.tap_count)
    return NULL;
  if (rows)
    *rows = e->tap_rows;
  if (width)
    *width = e->f.c.hidden;
  return stage_data(e->f.tap_buf[i]);
}

static const uint16_t *q35_logits(const qd_adapter *a, uint32_t *count) {
  const q35_engine *e = (const q35_engine *)a;
  if (count)
    *count = e->f.c.vocab;
  return stage_data(e->f.logits);
}

static uint32_t q35_logical_layers(const qd_adapter *a) {
  return ((const q35_engine *)a)->f.visit_count;
}

// ---- Lifecycle -------------------------------------------------------------

static void q35_close(qd_adapter *a) {
  q35_engine *e = (q35_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  qd_copy_free(&e->copier);
  free(e->history);
  qd_park_free(&e->park);
  qd_expert_store_close(e->store);
  qd_moe_map_free(&e->experts);
  if (e->session)
    qd_stage_session_return(e->session);
  else if (e->opened)
    stage_close();
  qd_weights_free(e->weights);
  q35_manifest_free(&e->m);
  free(e->handles);
  qd_weights_free(e->draft_weights);
  qd_checkpoint_close(e->draft_ck);
  qd_scratch_free(&e->f.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->ops);
  free(e->chunks);
  free(e->chunk_s);
  free(e);
}

static int q35_cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static int q35_prefill_cache_path(const char *tiles, uint32_t gpu_cores, int create, char *path,
                                  size_t size) {
  char dir[1024];
  if (!tiles || !*tiles || qd_tuning_cache_dir(dir, sizeof dir, create))
    return -1;
  int n = snprintf(path, size, "%s/q35-prefill-v1-%s-c%u", dir, tiles, gpu_cores);
  return n > 0 && (size_t)n < size ? 0 : -1;
}

static int q35_read_prefill_cache(const char *metallib, uint32_t gpu_cores, int *out) {
  char tiles[96], path[1536], buf[32];
  if (!metallib || stage_tile_identity(metallib, tiles, sizeof tiles) < 0 ||
      q35_prefill_cache_path(tiles, gpu_cores, 0, path, sizeof path))
    return 0;
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0)
    return 0;
  ssize_t n = read(fd, buf, sizeof buf - 1);
  close(fd);
  if (n <= 0)
    return 0;
  buf[n] = 0;
  if (!strncmp(buf, "matrix", 6)) {
    *out = 1;
    return 1;
  }
  if (!strncmp(buf, "rows", 4)) {
    *out = 0;
    return 1;
  }
  return 0;
}

static void q35_write_prefill_cache(const char *tiles, uint32_t gpu_cores, int use_matrix) {
  char path[1536], tmp[2048];
  if (q35_prefill_cache_path(tiles, gpu_cores, 1, path, sizeof path))
    return;
  int n = snprintf(tmp, sizeof tmp, "%s.XXXXXX", path);
  if (n <= 0 || (size_t)n >= sizeof tmp)
    return;
  const char *val = use_matrix ? "matrix\n" : "rows\n";
  size_t len = strlen(val);
  int fd = mkstemp(tmp);
  if (fd < 0)
    return;
  int ok = write(fd, val, len) == (ssize_t)len && !fsync(fd);
  if (close(fd) || !ok || rename(tmp, path))
    unlink(tmp);
}

static float q35_bf16_to_f32(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// Synthetic 512x2048x2048 Q4 g64 race between q35_affine_rows_q4 and
// affine_staged_rows_q4 for pre-M5 GPUs (family < 10). Runs in its own
// stage_open/stage_close once per GPU+metallib so zero probe buffers persist.
static int probe_matrix_prefill(const char *metallib, uint32_t gpu_cores) {
  int cached = 0;
  if (q35_read_prefill_cache(metallib, gpu_cores, &cached))
    return cached;
  if (stage_open(metallib))
    return 0;
  enum { M = 512u, K = 2048u, N = 2048u, G = 64u, REPS = 7 };
  int bx = stage_buffer((size_t)M * K * 2u);
  int bw = stage_buffer((size_t)N * (K / 8u) * 4u);
  int bs = stage_buffer((size_t)N * (K / G) * 2u);
  int bb = stage_buffer((size_t)N * (K / G) * 2u);
  int by_rows = stage_buffer((size_t)M * N * 2u);
  int by_mat = stage_buffer((size_t)M * N * 2u);
  int winner = 0, save_ok = 0;
  char tiles[96] = "";
  if (bx >= 0 && bw >= 0 && bs >= 0 && bb >= 0 && by_rows >= 0 && by_mat >= 0) {
    uint16_t *x = stage_data((unsigned)bx);
    uint32_t *w = stage_data((unsigned)bw);
    uint16_t *s = stage_data((unsigned)bs);
    uint16_t *b = stage_data((unsigned)bb);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < (size_t)M * K; ++i) {
      rng = rng * 1664525u + 1013904223u;
      x[i] = (uint16_t)(((rng >> 16) & 0x807fu) | 0x3c00u);
    }
    for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) {
      rng = rng * 1664525u + 1013904223u;
      w[i] = rng;
    }
    for (size_t i = 0; i < (size_t)N * (K / G); ++i) {
      s[i] = 0x3a80u; // ~0.001
      b[i] = 0xba00u; // ~-0.0005
    }
    uint32_t row_ids[5] = {(uint32_t)bx, (uint32_t)bw, (uint32_t)bs, (uint32_t)bb,
                           (uint32_t)by_rows};
    uint32_t mat_ids[5] = {(uint32_t)bx, (uint32_t)bw, (uint32_t)bs, (uint32_t)bb,
                           (uint32_t)by_mat};
    uint32_t row_p[8] = {K, N, M, 0u, N, 0u, 4u, G};
    uint32_t mat_p[8] = {K, N, M, G, N, 0u, 0u, 0u};
    double t_rows[REPS], t_mat[REPS];
    int ok = 1;
    for (int r = -2; ok && r < REPS; ++r) {
      for (int pass = 0; ok && pass < 2; ++pass) {
        int is_mat = (pass + (r & 1)) & 1;
        stage_truncate_ops(0);
        int rc = is_mat ? stage_op("affine_staged_rows_q4", mat_ids, 5, mat_p, N / 64u, M / 64u,
                                   1u, 128u)
                        : stage_op("q35_affine_rows_q4", row_ids, 5, row_p, N / 16u, M / 8u, 1u,
                                   128u);
        if (rc || stage_run() < 0) {
          ok = 0;
          break;
        }
        double dt = stage_gpu_seconds();
        if (!isfinite(dt) || dt <= 0.0) {
          ok = 0;
          break;
        }
        if (r >= 0) {
          if (is_mat)
            t_mat[r] = dt;
          else
            t_rows[r] = dt;
        }
      }
    }
    if (ok) {
      const uint16_t *yr = stage_data((unsigned)by_rows);
      const uint16_t *ym = stage_data((unsigned)by_mat);
      int match = 1, nonzero = 0;
      for (size_t i = 0; match && i < (size_t)M * N; i += 17u) {
        float a = q35_bf16_to_f32(yr[i]), c = q35_bf16_to_f32(ym[i]);
        if (!isfinite(a) || !isfinite(c) || fabsf(a - c) > 0.25f)
          match = 0;
        if (fabsf(a) > 1e-4f)
          nonzero = 1;
      }
      if (match && nonzero) {
        qsort(t_rows, REPS, sizeof *t_rows, q35_cmp_double);
        qsort(t_mat, REPS, sizeof *t_mat, q35_cmp_double);
        winner = t_mat[REPS / 2] < t_rows[REPS / 2] * 0.98;
        save_ok = stage_thermal() < 2 &&
                  !stage_live_tile_identity(metallib, tiles, sizeof tiles);
      }
    }
  }
  stage_close();
  if (save_ok)
    q35_write_prefill_cache(tiles, gpu_cores, winner);
  return winner;
}

// Owned (session NULL: opens metallib) or borrowed (session: metallib unused).
// Whether prefill takes the matrix-unit kernels: from the first GPU family
// they were measured on (src/hardware.h), or auto-selected via a cached
// microbenchmark on older Apple Silicon GPUs (family < 10), except for
// ACE-Music, whose acceptance runs are pinned to the row kernels.
// QUENCH_QWEN35_PREFILL=rows keeps prompts on the row kernels, so their logits
// do not depend on where the chunks end; =matrix asks for the matrix units on
// any GPU.
static int matrix_prefill(int ace, const qd_hardware *hw, int probed, qd_stage_session *session,
                          const char *metallib) {
  const char *route = getenv("QUENCH_QWEN35_PREFILL");
  if (route && !strcmp(route, "rows"))
    return 0;
  if (route && !strcmp(route, "matrix"))
    return 1;
  if (ace || !probed)
    return 0;
  qd_gpu_support support;
  qd_hardware_support(hw, &support);
  if (support.tuned)
    return 1;
  if (support.status == QD_GPU_UNSUPPORTED || !metallib)
    return 0;
  if (session) {
    int cached = 0;
    return q35_read_prefill_cache(metallib, hw->gpu_cores, &cached) ? cached : 0;
  }
  return probe_matrix_prefill(metallib, hw->gpu_cores);
}

// Compile the prompt kernels of the types that a GGUF model's matrices have.
static int compile_packed(const q35_engine *e) {
  uint8_t seen[256] = {0};
  for (uint32_t i = 0; i < e->m.count; ++i) {
    const q35_tensor *t = &e->m.tensors[i];
    if (!t->role || t->bits < QD_TYPE_GGML || seen[t->bits]++)
      continue;
    if (stage_compile_pipelines(qd_affine_kernels(qd_affine_packed(t->bits)), QD_AFFINE_KERNELS))
      return -1;
  }
  return 0;
}

// Compile the kernels of decode steps and, with drafts, of verify blocks,
// rollbacks and the draft model: the graphs name them.
static int compile_steps(q35_engine *e) {
  const char *names[Q35_MAX_OPS];
  for (int kind = 0; kind < (verifies(e) ? 3 : 1); ++kind) {
    uint32_t count = 0;
    if (kind < 2 ? q35_forward_build(&e->f, 0, kind ? q35_verify_rows(&e->f) : 1,
                                     kind ? Q35_VERIFY : Q35_STEP, e->ops, Q35_MAX_OPS, &count)
                 : q35_forward_rollback(&e->f, 1, e->ops, Q35_MAX_OPS, &count))
      return -1;
    for (uint32_t i = 0; i < count; ++i)
      names[i] = e->ops[i].kernel;
    if (stage_compile_pipelines(names, count))
      return -1;
  }
  // The widest graph can use matrix tiles. Include the row kernels below
  // that boundary and the two shorter Q4 block shapes when available.
  const uint32_t widths[] = {2, 4, QD_AFFINE_ROWS};
  for (size_t k = 0; verifies(e) && k < sizeof widths / sizeof *widths; ++k) {
    uint32_t rows = widths[k], count = 0;
    if (rows >= q35_verify_rows(&e->f) ||
        (rows == QD_AFFINE_ROWS ? !(e->f.draft && e->f.matrix_prefill) : !e->f.step))
      continue;
    if (q35_forward_build(&e->f, 0, rows, Q35_VERIFY, e->ops, Q35_MAX_OPS, &count))
      return -1;
    for (uint32_t i = 0; i < count; ++i)
      names[i] = e->ops[i].kernel;
    if (stage_compile_pipelines(names, count))
      return -1;
  }
  // A step never visits the expert grouping or tiled GatedDeltaNet kernels.
  // Compile these from the prompt graph so other adapters skip them.
  if (e->f.c.experts || e->f.matrix_prefill) {
    uint32_t count = 0;
    uint32_t rows = qd_work_rows(e->options.chunk, 1, e->f.capacity);
    if (q35_forward_build(&e->f, 0, rows, 1, e->ops, Q35_MAX_OPS, &count))
      return -1;
    for (uint32_t i = 0; i < count; ++i)
      names[i] = e->ops[i].kernel;
    if (stage_compile_pipelines(names, count))
      return -1;
  }
  uint32_t n;
  const char *const *draft = block_draft_kernels(&n);
  return e->draft_ck && stage_compile_pipelines(draft, n) ? -1 : 0;
}

static qd_cost_model q35_cost_model(const q35_engine *e, const char *model, const char *library) {
  return (qd_cost_model){"qwen35", model, e->options.dflash_dir, library, e->max_drafts + 1u,
                         (uint32_t)e->f.step | ((uint32_t)e->f.matrix_prefill << 1)};
}

#ifndef Q35_DRAFT_BENCH
static int q35_calibrate_draft_costs(q35_engine *e, const char *directory, const char *metallib,
                                     uint32_t gpu_cores) {
  qd_cost_model model = q35_cost_model(e, directory, metallib);
  if (model.cap < 2u || model.cap > QD_COST_ROWS || e->options.capacity < model.cap + 2u)
    return 0;
  if (qd_read_cached_draft_costs(model, gpu_cores, &e->costs))
    return 0;
  static const uint32_t sample_widths[] = {2u, 3u, 4u, 5u, 8u};
  uint32_t widths[8], nw = 0;
  for (size_t i = 0; i < sizeof sample_widths / sizeof *sample_widths; ++i)
    if (sample_widths[i] <= model.cap)
      widths[nw++] = sample_widths[i];
  if (!nw || widths[nw - 1u] != model.cap)
    widths[nw++] = model.cap;

  qd_draft_costs costs = {.cap = model.cap};
  uint32_t ids[Q35_VERIFY_ROWS], proposal[BLOCK_DRAFT_ROWS], tok = 0;
  float conf[BLOCK_DRAFT_ROWS];
  for (uint32_t i = 0; i < Q35_VERIFY_ROWS; ++i)
    ids[i] = i < e->f.c.vocab ? i : 0u;
  e->f.draft = &e->draft;
  const block_draft_runner run = {&e->f.scratch, &e->cache, e->ops, Q35_MAX_OPS,
                                  &e->gpu_seconds, e->f.error, sizeof e->f.error};
  double best = INFINITY;
  int st = 0;
  for (int r = -1; !st && r < 3; ++r) {
    e->pos = 0;
    double t = now();
    st = block_draft_propose(e->f.draft, &run, 0, ids[0], e->max_drafts, proposal, conf);
    if (!st && r >= 0)
      best = fmin(best, (now() - t) * 1e3);
  }
  costs.ms[0] = best;
  best = INFINITY;
  for (int r = -1; !st && r < 3; ++r) {
    e->pos = 0;
    double t = now();
    st = run_rows(e, ids, 1u, Q35_STEP, &tok);
    if (!st && r >= 0)
      best = fmin(best, (now() - t) * 1e3);
  }
  costs.ms[1] = best;
  uint32_t prev_w = 0;
  for (uint32_t wi = 0; !st && wi < nw; ++wi) {
    uint32_t w = widths[wi];
    best = INFINITY;
    for (int r = -1; !st && r < 3; ++r) {
      e->pos = 0;
      double t = now();
      st = run_verify(e, ids, w);
      if (!st && r >= 0)
        best = fmin(best, (now() - t) * 1e3);
    }
    costs.ms[w] = best;
    if (!st && prev_w && w > prev_w + 1u) {
      double lo = costs.ms[prev_w], hi = costs.ms[w], span = (double)(w - prev_w);
      for (uint32_t m = prev_w + 1u; m < w; ++m)
        costs.ms[m] = lo + (hi - lo) * ((double)(m - prev_w) / span);
    }
    prev_w = w;
  }
  e->f.draft = NULL;
  e->tap_rows = 0;
  e->gpu_seconds = 0.0;
  reset_state(e);
  if (!st && qd_cost_valid(&costs)) {
    e->costs = costs;
    if (stage_thermal() < 2)
      (void)qd_write_cached_draft_costs(model, gpu_cores, 0, &costs);
  }
  return st;
}
#endif

static qd_adapter *q35_open_with(qd_stage_session *session,
                                 const char *directory, const char *metallib,
                                 const qd_engine_options *options, char *error,
                                 size_t error_size) {
  // Copied drafts and a DFlash2 model need batched verification.
  int drafting = options->dflash_dir && *options->dflash_dir;
  if (options->depth || options->vocab_limit ||
      !!options->batch_verify != (options->copy_gram || drafting) || options->copy_gram > 64 ||
      options->copy_limit > QD_ENGINE_COPY_LIMIT || (!options->copy_gram && options->copy_limit) ||
      (options->dflash_max_rows && (!drafting || options->dflash_max_rows < 2u ||
                                    options->dflash_max_rows > Q35_VERIFY_ROWS))) {
    fail(error, error_size,
         "Qwen3.5 drafts with --dflash or --copy-drafts only, which need "
         "batched verification (use --mtp 0)");
    return NULL;
  }
  if (drafting && options->kv_cache_q4) {
    fail(error, error_size, "Qwen3.5 drafts with --dflash require --kv-cache bf16");
    return NULL;
  }
  int disk = options->prefix_dir && *options->prefix_dir;
  if (disk != !!options->prefix_bytes ||
      (disk && (!options->park_count || !options->park_bytes || session || !metallib))) {
    fail(error, error_size,
         "Qwen3.5 disk prefix reuse requires a standalone engine, directory, "
         "disk budget and host parking");
    return NULL;
  }
  q35_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 512;
  // Copied drafts verify with BF16 caches only; NVFP4 KV decodes plainly
  // (as Nemotron-H does).
  e->copier.gram = options->kv_cache_q4 ? 0 : options->copy_gram;
  e->copier.limit = options->copy_limit ? options->copy_limit : QD_ENGINE_COPY_LIMIT;
  e->f.overlay = overlay;
  e->f.scratch.create = stage_scratch_buffer;
  e->f.scratch.lowest_handle = 1;
  e->f.scratch.limit = e->options.scratch_limit ? e->options.scratch_limit
                                              : QD_ENGINE_SCRATCH_LIMIT;
  if (qd_graph_cache_init(&e->cache, options->variant_limit ? options->variant_limit : Q35_VARIANTS)) {
    fail(error, error_size, "out of memory");
    q35_close((qd_adapter *)e);
    return NULL;
  }

  // Config, loop and every tensor role, from the headers, before Metal opens.
  uint32_t depth = 0;
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  if (env && *env) {
    char *end;
    unsigned long d = strtoul(env, &end, 10);
    if (*end || d < 1 || d > 3) {
      fail(error, error_size, "QUENCH_LOOP_DEPTH must be 1, 2 or 3");
      free(e);
      return NULL;
    }
    depth = (uint32_t)d;
  }
  int st = q35_config_load(directory, &e->f.c, e->f.error, sizeof e->f.error) ||
           q35_loop_load(directory, depth, &e->f.loop, e->f.error,
                         sizeof e->f.error) ||
           q35_manifest_check(directory, &e->f.c, &e->f.loop, &e->m, e->f.error,
                              sizeof e->f.error);
  int ace = e->f.loop.present && !e->f.loop.loopres;
  if (!st && ace && !e->f.loop.initial_rows)
    st = fail(e->f.error, sizeof e->f.error,
              "%s/loop/initial_state.safetensors is missing (write it with "
              "tools/ace_loop_initial_state.py)",
              directory);
  if (!st && drafting && e->f.loop.present)
    st = fail(e->f.error, sizeof e->f.error, "Qwen3.5 models with a loop take no DFlash2 draft");
  if (!st && drafting && e->f.c.experts)
    st = fail(e->f.error, sizeof e->f.error, "Qwen3.5 MoE takes no DFlash2 draft");
  const block_draft_target target = q35_draft_target(&e->f.c);
  if (!st && drafting &&
      !(e->draft_ck = block_draft_open(options->dflash_dir, &target, &e->draft, e->f.error,
                                       sizeof e->f.error)))
    st = -1;
  e->max_drafts = (options->dflash_max_rows ? options->dflash_max_rows : Q35_VERIFY_ROWS) - 1u;
  uint32_t limit = ace ? e->f.loop.initial_rows : QD_ENGINE_MAX_CAPACITY;
  if (limit > QD_ENGINE_MAX_CAPACITY)
    limit = QD_ENGINE_MAX_CAPACITY;
  if (!e->options.capacity)
    e->options.capacity = limit < 32768 ? limit : 32768;
  if (!st && e->options.capacity > limit)
    st = fail(e->f.error, sizeof e->f.error, "capacity %u exceeds %u positions",
              e->options.capacity, limit);
  e->f.capacity = e->options.capacity;
  // Quantized attention caches (opt-in): one code word per lane needs D == 256.
  e->f.kv_q4 = options->kv_cache_q4;
  if (!st && e->f.kv_q4 && e->f.c.head_dim != 256)
    st = fail(e->f.error, sizeof e->f.error,
              "%s KV needs head_dim 256 (this checkpoint has %u); use --kv-cache bf16",
              qd_kv_display(e->f.kv_q4), e->f.c.head_dim);
  qd_hardware hw = {0};
  int probed = !qd_hardware_probe(&hw);
  e->f.gpu_cores = hw.gpu_cores;
  e->f.matrix_prefill = matrix_prefill(ace, &hw, probed, session, metallib);
  e->f.int8_prefill =
      !e->f.c.exl3 && qd_int8_prefill((qd_prefill)options->prefill, &hw, NULL, 0);
  e->f.step = q35_forward_steps(&e->f);
  e->f.fused_qkvz = e->m.fused_qkvz;
  e->f.fused_ba = e->m.fused_ba;
  e->f.split = options->expert_bytes && options->expert_bytes != QD_EXPERTS_ALL &&
               e->f.c.experts && !e->f.c.exl3;
  // EXL3 uses the same slot-order projections for a single token and a verify block.
  if (!st && e->f.c.experts && !e->f.c.exl3 && e->copier.gram && !e->f.step)
    st = fail(e->f.error, sizeof e->f.error, "Qwen3.5 MoE copied drafts require decode kernels");
  if (!st) {
    e->f.norm_flags = e->m.offset_norms ? QD_NORM_OFFSET : 0;
    e->f.visit_count = q35_visits(&e->f.c, &e->f.loop, e->f.visits);
    if (e->f.visit_count > QD_MAX_VISITS)
      st = fail(e->f.error, sizeof e->f.error, "too many logical layers");
  }
  uint8_t disk_key[32] = {0};
  char aux_buf[4096];
  const char *aux_dir = drafting ? options->dflash_dir : NULL; // its K and V are saved too
  if (e->f.loop.present) {
    if (snprintf(aux_buf, sizeof aux_buf, "%s/%s", directory,
                 ace ? "loop" : "loopres_adapter") >= (int)sizeof aux_buf)
      st = fail(e->f.error, sizeof e->f.error, "sidecar path too long");
    else
      aux_dir = aux_buf;
  }
  if (!st && disk &&
      qd_park_disk_key(directory, aux_dir, metallib, e->f.kv_q4, depth,
                       e->f.loop.present, e->f.loop.loopres, e->f.norm_flags,
                       e->f.matrix_prefill | (e->f.int8_prefill << 1),
                       e->options.capacity, e->options.chunk, disk_key))
    st = fail(e->f.error, sizeof e->f.error,
              "cannot identify files for Qwen3.5 disk prefix reuse");
  if (!st && (qd_ops_register() || qd_step_register() || qd_int8_register() ||
              (e->f.c.experts && qd_expert_register()) || (drafting && mg15_ops_register())))
    st = fail(e->f.error, sizeof e->f.error, "cannot register Qwen3.5 kernels");
  if (!st && session) {
    if (qd_stage_session_borrow(session))
      st = fail(e->f.error, sizeof e->f.error, "the stage session is not open");
    else
      e->session = session;
  } else if (!st && stage_open(metallib)) {
    st = fail(e->f.error, sizeof e->f.error, "%s", stage_open_error());
  } else if (!st) {
    e->opened = 1;
  }
  if (!st && drafting &&
      qd_load_draft_costs(q35_cost_model(e, directory, metallib), &e->costs))
    st = fail(e->f.error, sizeof e->f.error, "invalid or mismatched QUENCH_DRAFT_COSTS for Qwen3.5");
  double t0 = now();
  if (!st)
    st = (e->f.split && open_experts(e, directory)) || bind_weights(e, directory) ||
         bind_roles(e) || (ace && loop_constants(e)) || (drafting && bind_draft(e)) ||
         alloc_state(e);
  if (st) {
    fail(error, error_size, "%s", e->f.error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  if (disk) {
    uint8_t check[32];
    if (qd_park_disk_key(directory, aux_dir, metallib, e->f.kv_q4, depth,
                         e->f.loop.present, e->f.loop.loopres, e->f.norm_flags,
                         e->f.matrix_prefill | (e->f.int8_prefill << 1),
                         e->options.capacity, e->options.chunk, check) ||
        memcmp(check, disk_key, sizeof check)) {
      fail(error, error_size, "cannot establish a stable Qwen3.5 prefix cache");
      q35_close((qd_adapter *)e);
      return NULL;
    }
    if (qd_park_disk_open(&e->park, options->prefix_dir, options->prefix_bytes,
                          disk_key, error, error_size)) {
      q35_close((qd_adapter *)e);
      return NULL;
    }
  }
  // Built and not run, these graphs take the scratch every later graph runs in
  // (src/scratch_pool.h).
  if (q35_forward_prime(&e->f, e->options.chunk, verifies(e), e->ops, Q35_MAX_OPS)) {
    fail(error, error_size, "%s", e->f.error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    uint32_t n;
    const char *const *kernels = qd_ops_kernels(&n);
    uint32_t np;
    const char *const *prefill = qd_prefill_kernels(&np);
    uint32_t ni = 0;
    const char *const *int8_k = qd_int8_kernels(&ni);
    if (stage_compile_pipelines(kernels, n) ||
        (e->f.matrix_prefill && stage_compile_pipelines(prefill, np)) ||
        (e->f.int8_prefill && stage_compile_pipelines(int8_k, ni)) || compile_packed(e) ||
        compile_steps(e) || stage_warm_residency() < 0) {
      fail(error, error_size, "cannot compile Qwen3.5 pipelines");
      q35_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
  }
#ifndef Q35_DRAFT_BENCH
  if (drafting && !e->costs.cap && !session && metallib &&
      (stage_routes() || (probed && !qd_hardware_is_reference_m5_max(&hw))) &&
      q35_calibrate_draft_costs(e, directory, metallib, hw.gpu_cores)) {
    fail(error, error_size, "%s", e->f.error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
#endif
  return (qd_adapter *)e;
}

static qd_adapter *q35_open(const char *directory, const char *metallib,
                            const qd_engine_options *options, char *error,
                            size_t error_size) {
  return q35_open_with(NULL, directory, metallib, options, error, error_size);
}

static qd_adapter *q35_open_in_session(qd_stage_session *s,
                                       const char *directory,
                                       const qd_engine_options *options,
                                       char *error, size_t error_size) {
  if (!s) {
    fail(error, error_size, "no stage session");
    return NULL;
  }
  return q35_open_with(s, directory, NULL, options, error, error_size);
}

static uint32_t q35_capacity(const qd_adapter *a) {
  return ((const q35_engine *)a)->options.capacity;
}
static double q35_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *q35_error(const qd_adapter *a) {
  return ((const q35_engine *)a)->f.error;
}
static const char *q35_draft_mode(const qd_adapter *a) {
  const q35_engine *e = (const q35_engine *)a;
  return e->draft_ck ? "dflash2" : e->copier.gram ? "copy" : "plain";
}

static const char *q35_prefill(const qd_adapter *a) {
  return ((const q35_engine *)a)->f.int8_prefill ? "int8" : "bf16";
}

static uint32_t q35_shed(qd_adapter *a, int level, uint64_t *freed) {
  return qd_park_shed(&((q35_engine *)a)->park, level, freed);
}

const qd_adapter_ops qd_qwen35_adapter_ops = {
    .arch = QD_ARCH_QWEN35,
    .name = "qwen3_5",
    .open = q35_open,
    .close = q35_close,
    .generate = q35_generate,
    .stream = q35_stream,
    .capacity = q35_capacity,
    .warm = q35_warm,
    .error = q35_error,
    .draft_mode = q35_draft_mode,
    .prefill = q35_prefill,
    .set_head = q35_set_head,
    .set_taps = q35_set_taps,
    .tap = q35_tap,
    .logits = q35_logits,
    .logical_layers = q35_logical_layers,
    .open_in_session = q35_open_in_session,
    .shed_parked = q35_shed,
};
