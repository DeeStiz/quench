// Qwen4-Exp adapter (QD_ARCH_QWEN4_EXP, Qwen3.8-Flash-Next): 4-stream
// hyper-connections, 16-head PLE, GatedDeltaNet + QSA sparse/dense GQA
// (BF16 or NVFP4 KV), and 512-expert SwiGLU MoE with SSD expert paging.
// Built on row_engine, conversation_park, layer_ops, step_ops, expert_layer,
// moe_experts, and qwen4_ple without altering Qwen4-35B's benchmarked engine.
#include "qwen4_exp_graph.h"

#include "adapter.h"
#include "affine_format.h"
#include "checkpoint.h"
#include "model_plan.h"
#include "ple_layout.h"
#include "row_engine.h"
#include "stage_device.h"
#include "weights_bind.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { Q4X_VARIANTS = 128 };

typedef struct {
  qd_rows run;
  q4x_graph g;
  qd_checkpoint *checkpoint;
  qd_weights *weights;
  qd_moe_map experts;
  qd_expert_store *store;
  qd_ple_tables ple;
  uint64_t ple_stops[QD_PLE_MAX_SHARDS];
  int32_t *ple_fds;
  uint64_t *ple_offs, *ple_targets;
  uint32_t *ple_sizes;
  uint32_t ple_cap;
  int has_ple_tables;
  int opened;
  uint64_t conv_bytes, rec_bytes, ple_conv_bytes;
} q4x_engine;

#define EFAIL(e, ...) qd_rows_fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

// ---- Weight binding --------------------------------------------------------

typedef struct {
  const char *name;
  uint32_t handle;
  uint8_t dtype;
  uint64_t rows, columns, bytes;
} w_item;

static int cmp_w(const void *a, const void *b) {
  return strcmp(((const w_item *)a)->name, ((const w_item *)b)->name);
}

static const w_item *find_w(const w_item *t, uint32_t n, const char *name) {
  w_item key = {.name = name};
  return bsearch(&key, t, n, sizeof *t, cmp_w);
}

static const qd_tensor *find_ck(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

static int need_vec(q4x_engine *e, const w_item *t, uint32_t n, uint32_t *out,
                    const char *name) {
  const w_item *f = find_w(t, n, name);
  if (!f)
    return EFAIL(e, "missing Qwen4-Exp tensor %s", name);
  *out = f->handle;
  return 0;
}

static int infer_mat(q4x_engine *e, const qd_tensor *w, const qd_tensor *s, uint32_t experts,
                     uint64_t rows, uint64_t cols, uint32_t *bits, uint32_t *group) {
  if (w->dtype >= QD_TYPE_GGML) {
    *bits = w->dtype;
    *group = 0;
    return 0;
  }
  if (w->dtype == QD_TYPE_BF16) {
    *bits = 0;
    *group = 0;
    return 0;
  }
  uint64_t elems = (experts ? (uint64_t)experts : 1ull) * rows * cols;
  if (w->dtype == QD_TYPE_U32 && s && elems && (w->bytes * 8ull) % elems == 0 && s->bytes) {
    uint64_t b = (w->bytes * 8ull) / elems;
    uint64_t g = (elems * 2ull) / s->bytes;
    if ((b == 4 || b == 5 || b == 6 || b == 8) && (g == 32 || g == 64 || g == 128)) {
      *bits = (uint32_t)b;
      *group = (uint32_t)g;
      return 0;
    }
  }
  return EFAIL(e, "%s: unsupported Qwen4-Exp matrix format", w->name);
}

static int need_mat(q4x_engine *e, const w_item *t, uint32_t n, qd_matrix *out, uint32_t experts,
                    uint64_t rows, uint64_t cols, const char *stem) {
  char wname[256], sname[256], bname[256];
  snprintf(wname, sizeof wname, "%s.weight", stem);
  snprintf(sname, sizeof sname, "%s.scales", stem);
  snprintf(bname, sizeof bname, "%s.biases", stem);
  const qd_tensor *wt = find_ck(e->checkpoint, wname);
  const qd_tensor *st = find_ck(e->checkpoint, sname);
  if (!wt)
    return EFAIL(e, "missing Qwen4-Exp tensor %s", wname);
  if (infer_mat(e, wt, st, experts, rows, cols, &out->bits, &out->group))
    return -1;
  const w_item *fw = find_w(t, n, wname);
  if (!fw)
    return EFAIL(e, "missing bound Qwen4-Exp tensor %s", wname);
  out->weight = fw->handle;
  if (!out->bits || out->bits >= QD_TYPE_GGML) {
    out->scales = out->biases = out->weight;
    return 0;
  }
  const w_item *fs = find_w(t, n, sname), *fb = find_w(t, n, bname);
  if (!fs || !fb)
    return EFAIL(e, "missing scales/biases for %s", stem);
  out->scales = fs->handle;
  out->biases = fb->handle;
  return 0;
}

static int bind_a_log_f32(q4x_engine *e, const w_item *t, uint32_t n, uint32_t *out,
                          const char *name) {
  const w_item *f = find_w(t, n, name);
  if (!f)
    return EFAIL(e, "missing Qwen4-Exp tensor %s", name);
  if (f->dtype == QD_TYPE_F32) {
    *out = f->handle;
    return 0;
  }
  uint32_t hv = e->g.c.lin_val_heads;
  if (f->dtype != QD_TYPE_BF16 || f->bytes != (uint64_t)hv * 2u)
    return EFAIL(e, "%s: expected BF16 or F32 A_log", name);
  const uint16_t *src = stage_data(f->handle);
  int h = stage_buffer((size_t)hv * 4u);
  if (!src || h <= 0)
    return EFAIL(e, "cannot convert %s to F32", name);
  float *dst = stage_data((uint32_t)h);
  for (uint32_t i = 0; i < hv; ++i) {
    uint32_t bits = (uint32_t)src[i] << 16;
    memcpy(&dst[i], &bits, sizeof dst[i]);
  }
  *out = (uint32_t)h;
  return 0;
}

static int bind_hyper(q4x_engine *e, const w_item *t, uint32_t n, q4x_hyper *h,
                      const char *stem, int has_inject) {
  const q4x_config *c = &e->g.c;
  uint32_t S = q4x_streams(c), L = c->hc_lowrank, C = c->hc_count;
  char buf[256];
  snprintf(buf, sizeof buf, "%s.hc_norm.weight", stem);
  if (need_vec(e, t, n, &h->norm, buf))
    return -1;
  snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight", stem);
  const qd_tensor *down_t = find_ck(e->checkpoint, buf);
  if (!down_t)
    return EFAIL(e, "missing Qwen4-Exp tensor %s", buf);
  int fused = has_inject && down_t->rows == (uint64_t)L + C;
  snprintf(buf, sizeof buf, "%s.input_mix_weight_down", stem);
  if (need_mat(e, t, n, &h->down, 0, fused ? L + C : L, S, buf))
    return -1;
  snprintf(buf, sizeof buf, "%s.input_mix_weight_up", stem);
  if (need_mat(e, t, n, &h->up, 0, S, L, buf))
    return -1;
  h->has_inject = (uint8_t)has_inject;
  h->inject_w_row = 0;
  if (has_inject) {
    if (fused) {
      h->inject = h->down;
      h->inject_w_row = L;
    } else {
      snprintf(buf, sizeof buf, "%s.block_inject_weight", stem);
      if (need_mat(e, t, n, &h->inject, 0, C, S, buf))
        return -1;
    }
  }
  return 0;
}

static int bind_roles(q4x_engine *e) {
  uint32_t n = qd_weights_count(e->weights);
  w_item *t = malloc((size_t)(n ? n : 1) * sizeof *t);
  if (!t)
    return EFAIL(e, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    t[i] = (w_item){b->name, b->handle, b->dtype, b->rows, b->columns, b->bytes};
  }
  qsort(t, n, sizeof *t, cmp_w);
  const q4x_config *c = &e->g.c;
  const char *P = find_w(t, n, "language_model.model.embed_tokens.weight") ? "language_model." : "";
  e->g.norm_offset = P[0] != 0;
  uint32_t H = c->hidden, V = c->vocab, S = q4x_streams(c);
  uint32_t Cqkv = q4x_delta_qkv(c), Dv_all = q4x_delta_val(c);
  uint32_t Qw = c->heads * c->head_dim, KVw = c->kv_heads * c->head_dim;

  char stem[256];
  int err = need_mat(e, t, n, &e->g.embed, 0, V, H,
                     (snprintf(stem, sizeof stem, "%smodel.embed_tokens", P), stem)) ||
            need_mat(e, t, n, &e->g.head, 0, V, H,
                     (snprintf(stem, sizeof stem, "%slm_head", P), stem)) ||
            bind_hyper(e, t, n, &e->g.final_hc,
                       (snprintf(stem, sizeof stem, "%smodel.hyper_connection_mixer", P), stem), 0);

  if (!err && c->has_ple) {
    q4x_ple *p = &e->g.ple;
    uint32_t dim = c->ple_embed_dim;
    snprintf(stem, sizeof stem, "%smodel.layers.%u.ple", P, c->ple_layer);
    char kname[288];
    err = need_mat(e, t, n, &p->key, 0, S, dim, (snprintf(kname, sizeof kname, "%s.key_proj", stem), kname)) ||
          need_mat(e, t, n, &p->value, 0, H, dim, (snprintf(kname, sizeof kname, "%s.value_proj", stem), kname)) ||
          need_vec(e, t, n, &p->norm_key, (snprintf(kname, sizeof kname, "%s.norm_key.weight", stem), kname)) ||
          need_vec(e, t, n, &p->norm_query, (snprintf(kname, sizeof kname, "%s.norm_query.weight", stem), kname)) ||
          need_vec(e, t, n, &p->norm_conv, (snprintf(kname, sizeof kname, "%s.norm_conv.weight", stem), kname)) ||
          need_vec(e, t, n, &p->conv1d, (snprintf(kname, sizeof kname, "%s.conv1d.weight", stem), kname));
    if (!err && p->format == 0) {
      snprintf(kname, sizeof kname, "%s.ple_embedding.ngram_embedding.weight_scale", stem);
      const w_item *ws = find_w(t, n, kname);
      if (ws) {
        p->scale = ws->handle;
      } else {
        int hs = stage_buffer(4);
        if (hs <= 0)
          err = EFAIL(e, "cannot allocate PLE weight scale");
        else {
          *(uint16_t *)stage_data((uint32_t)hs) = qd_bf16_nearest(1.0f);
          p->scale = (uint32_t)hs;
        }
      }
    }
  }

  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    q4x_layer *L = &e->g.layer[l];
    char base[192], name[288];
    snprintf(base, sizeof base, "%smodel.layers.%u", P, l);
    err = bind_hyper(e, t, n, &L->attn_hc, (snprintf(name, sizeof name, "%s.attn_hyper_connection", base), name), 1) ||
          bind_hyper(e, t, n, &L->mlp_hc, (snprintf(name, sizeof name, "%s.mlp_hyper_connection", base), name), 1);
    if (err)
      break;
    if (c->kinds[l] == QD_LINEAR) {
      err = need_mat(e, t, n, &L->qkv, 0, Cqkv, H, (snprintf(name, sizeof name, "%s.linear_attn.in_proj_qkv", base), name)) ||
            need_mat(e, t, n, &L->z, 0, Dv_all, H, (snprintf(name, sizeof name, "%s.linear_attn.in_proj_z", base), name)) ||
            need_mat(e, t, n, &L->a, 0, c->lin_val_heads, H, (snprintf(name, sizeof name, "%s.linear_attn.in_proj_a", base), name)) ||
            need_mat(e, t, n, &L->b, 0, c->lin_val_heads, H, (snprintf(name, sizeof name, "%s.linear_attn.in_proj_b", base), name)) ||
            need_mat(e, t, n, &L->lin_out, 0, H, Dv_all, (snprintf(name, sizeof name, "%s.linear_attn.out_proj", base), name)) ||
            need_vec(e, t, n, &L->conv_w, (snprintf(name, sizeof name, "%s.linear_attn.conv1d.weight", base), name)) ||
            bind_a_log_f32(e, t, n, &L->a_log, (snprintf(name, sizeof name, "%s.linear_attn.A_log", base), name)) ||
            need_vec(e, t, n, &L->dt_bias, (snprintf(name, sizeof name, "%s.linear_attn.dt_bias", base), name)) ||
            need_vec(e, t, n, &L->lin_norm, (snprintf(name, sizeof name, "%s.linear_attn.norm.weight", base), name));
    } else {
      err = need_mat(e, t, n, &L->q, 0, 2u * Qw, H, (snprintf(name, sizeof name, "%s.self_attn.q_proj", base), name)) ||
            need_mat(e, t, n, &L->k, 0, KVw, H, (snprintf(name, sizeof name, "%s.self_attn.k_proj", base), name)) ||
            need_mat(e, t, n, &L->v, 0, KVw, H, (snprintf(name, sizeof name, "%s.self_attn.v_proj", base), name)) ||
            need_mat(e, t, n, &L->o, 0, H, Qw, (snprintf(name, sizeof name, "%s.self_attn.o_proj", base), name)) ||
            need_vec(e, t, n, &L->q_norm, (snprintf(name, sizeof name, "%s.self_attn.q_norm.weight", base), name)) ||
            need_vec(e, t, n, &L->k_norm, (snprintf(name, sizeof name, "%s.self_attn.k_norm.weight", base), name));
      if (!err && c->has_indexer) {
        err = need_mat(e, t, n, &L->index_qk, 0, 640u, H,
                       (snprintf(name, sizeof name, "%s.self_attn.indexer.index_qk_proj", base), name)) ||
              need_vec(e, t, n, &L->idx_q_norm,
                       (snprintf(name, sizeof name, "%s.self_attn.indexer.q_layernorm.weight", base), name)) ||
              need_vec(e, t, n, &L->idx_k_norm,
                       (snprintf(name, sizeof name, "%s.self_attn.indexer.k_layernorm.weight", base), name));
      }
    }
    if (err)
      break;
    // MoE: router + shared expert + routed experts (resident or SSD-paged).
    err = need_mat(e, t, n, &L->moe.router, 0, c->experts, H, (snprintf(name, sizeof name, "%s.mlp.gate", base), name)) ||
          need_mat(e, t, n, &L->sh_gate_w, 0, 1u, H, (snprintf(name, sizeof name, "%s.mlp.shared_expert_gate", base), name)) ||
          need_mat(e, t, n, &L->sh_gate, 0, c->shared_inter, H, (snprintf(name, sizeof name, "%s.mlp.shared_expert.gate_proj", base), name)) ||
          need_mat(e, t, n, &L->sh_up, 0, c->shared_inter, H, (snprintf(name, sizeof name, "%s.mlp.shared_expert.up_proj", base), name)) ||
          need_mat(e, t, n, &L->sh_down, 0, H, c->shared_inter, (snprintf(name, sizeof name, "%s.mlp.shared_expert.down_proj", base), name));
    if (!err && e->store) {
      static const char *const parts[3] = {"gate_proj", "up_proj", "down_proj"};
      qd_matrix *mats[3] = {&L->moe.gate, &L->moe.up, &L->moe.down};
      uint64_t rdim[3] = {c->moe_inter, c->moe_inter, H}, cdim[3] = {H, H, c->moe_inter};
      for (uint32_t j = 0; j < 3 && !err; ++j) {
        char wn[288], sn[288];
        snprintf(wn, sizeof wn, "%s.mlp.switch_mlp.%s.weight", base, parts[j]);
        snprintf(sn, sizeof sn, "%s.mlp.switch_mlp.%s.scales", base, parts[j]);
        const qd_tensor *wt = find_ck(e->checkpoint, wn), *st = find_ck(e->checkpoint, sn);
        if (!wt)
          err = EFAIL(e, "missing Qwen4-Exp expert tensor %s", wn);
        else
          err = infer_mat(e, wt, st, c->experts, rdim[j], cdim[j], &mats[j]->bits, &mats[j]->group);
      }
      if (!err)
        qd_moe_bind_layer(e->store, &e->experts, l, &L->moe);
    } else if (!err) {
      err = need_mat(e, t, n, &L->moe.gate, c->experts, c->moe_inter, H,
                     (snprintf(name, sizeof name, "%s.mlp.switch_mlp.gate_proj", base), name)) ||
            need_mat(e, t, n, &L->moe.up, c->experts, c->moe_inter, H,
                     (snprintf(name, sizeof name, "%s.mlp.switch_mlp.up_proj", base), name)) ||
            need_mat(e, t, n, &L->moe.down, c->experts, H, c->moe_inter,
                     (snprintf(name, sizeof name, "%s.mlp.switch_mlp.down_proj", base), name));
    }
  }
  free(t);
  return err ? -1 : 0;
}

// ---- State & PLE row gathering ---------------------------------------------

static uint32_t alloc_buf(q4x_engine *e, size_t bytes) {
  int h = stage_buffer(bytes);
  if (h <= 0) {
    EFAIL(e, "cannot allocate %zu-byte Qwen4-Exp buffer", bytes);
    return 0;
  }
  return (uint32_t)h;
}

static void reset_rolling_state(q4x_engine *e) {
  const q4x_config *c = &e->g.c;
  for (uint32_t l = 0; l < c->layers; ++l) {
    if (c->kinds[l] == QD_LINEAR) {
      memset(stage_data(e->g.layer[l].conv_state), 0, (size_t)e->conv_bytes);
      memset(stage_data(e->g.layer[l].rec_state), 0, (size_t)e->rec_bytes);
    }
  }
  if (c->has_ple && e->g.ple.conv_state)
    memset(stage_data(e->g.ple.conv_state), 0, (size_t)e->ple_conv_bytes);
}

static int gather_ple(q4x_engine *e, const uint32_t *ids, uint32_t start, uint32_t rows) {
  if (!e->has_ple_tables)
    return 0;
  uint8_t *packed = stage_data(e->g.ple.packed);
  if (!packed)
    return EFAIL(e, "unmapped PLE buffer");
  const qd_ple_tables *pt = &e->ple;
  uint32_t hd = q4x_ple_head_dim(&e->g.c);
  uint32_t field_off[3] = {0, hd / 2u, hd / 2u + (hd / 32u) * 2u};
  uint32_t fields = pt->strides[1] ? 3u : 1u;
  uint32_t pieces = 0;
  uint64_t older = start >= 2u ? e->run.history[start - 2u] : pt->eos;
  uint64_t last = start >= 1u ? e->run.history[start - 1u] : pt->eos;
  for (uint32_t r = 0; r < rows; ++r) {
    uint64_t token = ids[r];
    if (last == pt->eos)
      older = pt->eos;
    uint64_t mixed = (token * pt->multipliers[0]) ^ (last * pt->multipliers[1]);
    uint64_t triple = mixed ^ (older * pt->multipliers[2]);
    for (uint32_t h = 0; h < QD_PLE_HEADS; ++h) {
      uint64_t index = pt->offsets[h] + (h < 8u ? mixed : triple) % pt->sizes[h];
      uint32_t shard = 0;
      while (shard < pt->shards && index >= e->ple_stops[shard])
        ++shard;
      if (shard == pt->shards)
        return EFAIL(e, "invalid Qwen4-Exp PLE row");
      uint64_t row = index - (shard ? e->ple_stops[shard - 1u] : 0);
      uint64_t at = (uint64_t)(r * QD_PLE_HEADS + h) * pt->row;
      for (uint32_t j = 0; j < fields; ++j) {
        if (pieces >= e->ple_cap)
          return EFAIL(e, "PLE gather buffer overflow");
        uint32_t k = pieces++;
        e->ple_fds[k] = pt->fds[3u * shard + j];
        e->ple_offs[k] = pt->starts[3u * shard + j] + row * pt->strides[3u * shard + j];
        e->ple_sizes[k] = pt->strides[3u * shard + j];
        e->ple_targets[k] = at + field_off[j];
      }
    }
    older = last;
    last = token;
  }
  if (pieces && stage_pread_gather(e->ple_fds, e->ple_offs, e->ple_sizes, e->ple_targets, pieces,
                                   packed))
    return EFAIL(e, "cannot read Qwen4-Exp PLE rows");
  return 0;
}

static int alloc_state(q4x_engine *e) {
  const q4x_config *c = &e->g.c;
  uint32_t cap = e->run.options.capacity, chunk = e->run.options.chunk;
  uint32_t kv_row = e->run.options.kv_cache_q4 ? 160u : c->head_dim * 2u;
  size_t kv_bytes = (size_t)c->kv_heads * cap * kv_row;
  e->conv_bytes = (uint64_t)(c->lin_conv_kernel - 1u) * q4x_delta_qkv(c) * 2u;
  e->rec_bytes = (uint64_t)c->lin_val_heads * c->lin_key_dim * c->lin_val_dim * 4u;
  e->ple_conv_bytes = 9ull * q4x_streams(c) * 2u;

  qd_park_layout pl = {.vocab = c->vocab,
                       .kv_heads = c->kv_heads,
                       .kv_row_bytes = kv_row,
                       .capacity = cap,
                       .conv_bytes = e->conv_bytes,
                       .rec_bytes = e->rec_bytes};
  for (uint32_t l = 0; l < c->layers; ++l) {
    q4x_layer *L = &e->g.layer[l];
    if (c->kinds[l] == QD_LINEAR) {
      if (!(L->conv_state = alloc_buf(e, (size_t)e->conv_bytes)) ||
          !(L->rec_state = alloc_buf(e, (size_t)e->rec_bytes)))
        return -1;
      pl.state[pl.visits++] = (qd_park_state){.kind = 'L', .a = L->conv_state, .b = L->rec_state};
    } else {
      if (!(L->k_cache = alloc_buf(e, kv_bytes)) || !(L->v_cache = alloc_buf(e, kv_bytes)))
        return -1;
      pl.state[pl.visits++] = (qd_park_state){.kind = 'A', .a = L->k_cache, .b = L->v_cache};
      if (c->has_indexer) {
        size_t idx_bytes = (size_t)cap * 128u * 2u, pos_bytes = (size_t)cap * 4u, bank_bytes = 0;
        if (!(L->index_cache = alloc_buf(e, idx_bytes)) || !(L->positions = alloc_buf(e, pos_bytes)))
          return -1;
        if (cap / 4u > 512u) {
          size_t bwidth = ((size_t)cap + 3u) / 4u;
          bwidth = (bwidth + 31u) & ~(size_t)31u;
          bank_bytes = bwidth * 128u * 2u;
          if (!(L->bank = alloc_buf(e, bank_bytes)))
            return -1;
        }
        if (pl.visits + (L->bank ? 2u : 1u) > QD_MAX_VISITS)
          return EFAIL(e, "too many Qwen4-Exp park states");
        pl.state[pl.visits++] = (qd_park_state){.kind = 'R', .a = L->index_cache, .b = L->positions,
                                                .a_bytes = idx_bytes, .b_bytes = pos_bytes};
        if (L->bank)
          pl.state[pl.visits++] = (qd_park_state){.kind = 'R', .a = L->bank, .a_bytes = bank_bytes};
      }
    }
  }
  if (c->has_ple) {
    if (!(e->g.ple.conv_state = alloc_buf(e, (size_t)e->ple_conv_bytes)) ||
        !(e->g.ple.packed = alloc_buf(e, (size_t)chunk * QD_PLE_HEADS * e->g.ple.row_bytes)))
      return -1;
    e->ple_cap = chunk * QD_PLE_HEADS * 3u;
    e->ple_fds = malloc((size_t)e->ple_cap * sizeof *e->ple_fds);
    e->ple_offs = malloc((size_t)e->ple_cap * sizeof *e->ple_offs);
    e->ple_sizes = malloc((size_t)e->ple_cap * sizeof *e->ple_sizes);
    e->ple_targets = malloc((size_t)e->ple_cap * sizeof *e->ple_targets);
    if (!e->ple_fds || !e->ple_offs || !e->ple_sizes || !e->ple_targets)
      return EFAIL(e, "out of memory");
    if (pl.visits >= QD_MAX_VISITS)
      return EFAIL(e, "too many Qwen4-Exp park states");
    pl.state[pl.visits++] = (qd_park_state){.kind = 'R', .a = e->g.ple.conv_state,
                                            .a_bytes = e->ple_conv_bytes};
  }
  uint32_t pairs = (c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN;
  if (!(e->g.io_ids = alloc_buf(e, (size_t)chunk * 4u)) ||
      !(e->g.dummy = alloc_buf(e, 256)) ||
      !(e->g.logits = alloc_buf(e, (size_t)c->vocab * 2u)) ||
      !(e->g.pairs = alloc_buf(e, (size_t)pairs * 8u)) ||
      !(e->g.token = alloc_buf(e, 64)))
    return -1;
  pl.logits = e->g.logits;
  pl.token = e->g.token;
  qd_park_init(&e->run.park, &pl, e->run.options.park_count, e->run.options.park_bytes);
  e->run.io_ids = e->g.io_ids;
  e->run.logits = e->g.logits;
  e->run.token = e->g.token;
  e->run.ops = calloc(Q4X_MAX_OPS, sizeof *e->run.ops);
  e->run.history = malloc((size_t)cap * sizeof *e->run.history);
  e->run.chunk_s = malloc((size_t)(cap + 1u) * sizeof *e->run.chunk_s);
  if (!e->run.ops || !e->run.history || !e->run.chunk_s)
    return EFAIL(e, "out of memory");
  return 0;
}

// ---- Running ---------------------------------------------------------------

static int q4x_build_cb(void *graph, uint32_t start, uint32_t rows, int output,
                        qd_op *ops, uint32_t *count) {
  return q4x_graph_build(graph, start, rows, output, ops, Q4X_MAX_OPS, count);
}

static int q4x_submit_ops(void *context, const qd_op *ops, uint32_t count, uint32_t rows) {
  q4x_engine *e = context;
  q4x_graph *g = &e->g;
  if (e->run.pos == 0)
    reset_rolling_state(e);
  const uint32_t *ids = stage_data(g->io_ids);
  if (!ids)
    return EFAIL(e, "unmapped io_ids");
  if (gather_ple(e, ids, e->run.pos, rows))
    return -1;
  if (!e->store || !g->cut_count)
    return qd_graph_cache_run(&e->run.cache, ops, count, &e->run.gpu_seconds,
                              g->error, sizeof g->error);
  uint32_t at = 0;
  uint32_t max_runs = qd_expert_runs(rows * g->c.top_k, g->c.experts);
  for (uint32_t c = 0; c < g->cut_count; ++c) {
    uint32_t end = g->cuts[c];
    if (qd_graph_cache_run(&e->run.cache, ops + at, end - at, &e->run.gpu_seconds,
                           g->error, sizeof g->error))
      return -1;
    uint32_t layer = g->cut_layer[c];
    uint32_t *owner = stage_data(g->expert_owner);
    const uint32_t *runs = stage_data(g->expert_runs);
    if (!owner || !runs || qd_moe_load_chunk(e->store, &e->experts, layer, owner, runs, max_runs,
                                             g->error, sizeof g->error))
      return -1;
    at = end;
  }
  return qd_graph_cache_run(&e->run.cache, ops + at, count - at, &e->run.gpu_seconds,
                            g->error, sizeof g->error);
}

static int decode(q4x_engine *e, const qd_rows_job *j, const qd_turn_state *ts) {
  const qd_engine_request *q = j->q;
  qd_engine_result *r = j->r;
  uint32_t *h = e->run.history, V = e->g.c.vocab, n = ts ? ts->generated : 0;
  uint32_t id = ts ? ts->pending_id : 0;
  int pending = ts != NULL;
  double first_at = qd_rows_now(), gpu0 = e->run.gpu_seconds;
  for (;;) {
    if (!pending) {
      int64_t choice = qd_rows_pick(&e->run, j, 0, 0);
      if (choice < 0)
        return EFAIL(e, "no finite logits, or no ID may come next");
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = qd_rows_now()) - j->start;
      if (j->out)
        j->out[n] = id;
      uint32_t emitted = id;
      ++n;
      int stop = 0;
      for (uint32_t s = 0; s < j->stop_count; ++s)
        stop |= j->stops[s] == id;
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted;
      if (stop || n >= j->max_tokens)
        break;
      if (id >= V)
        return EFAIL(e, "replacement token outside vocabulary");
      if (j->sampling)
        qs_record(e->run.sampler, id);
      if (e->run.reusing)
        qd_park_push_live(&e->run.park, id);
      h[j->prompt + n - 1u] = id;
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        int st = qd_rows_pause(&e->run, j, n, j->gpu_base + e->run.gpu_seconds - gpu0);
        if (st < 0)
          return -1;
        if (st)
          break;
      }
    }
    pending = 0;
    if (qd_rows_run(&e->run, &id, 1u, QD_ROWS_LAST))
      return -1;
  }
  r->generated = n;
  r->decode_wall_s = qd_rows_now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->run.gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->run.cache);
  r->evictions = (uint32_t)e->run.cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  return 0;
}

static int run_request(q4x_engine *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  if (qd_rows_check(&e->run, q))
    return -1;
  if (q->vision)
    return EFAIL(e, "Qwen4-Exp takes no images");
  qd_rows_job j;
  if (qd_rows_start(&e->run, q, out, r, &j))
    return -1;
  int st = qd_rows_prefill(&e->run, q, r);
  if (st < 0 || (!st && decode(e, &j, NULL)))
    return -1;
  e->run.failed = 0;
  return 0;
}

static int q4x_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                        uint32_t *out, qd_engine_result *r) {
  q4x_engine *e = (q4x_engine *)a;
  qd_rows_begin(&e->run, r);
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request(e, &q, out, r);
}

static int q4x_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  q4x_engine *e = (q4x_engine *)a;
  qd_rows_begin(&e->run, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (!q->resume_turn)
    return run_request(e, q, NULL, r);
  qd_rows_job j;
  if (qd_rows_resume(&e->run, q, r, &j) || decode(e, &j, q->resume_turn))
    return -1;
  e->run.failed = 0;
  return 0;
}

// ---- Lifecycle -------------------------------------------------------------

static int keep_resident(const char *name) { return !qd_moe_is_expert_tensor(name); }

static int scratch_buffer(void *ctx, uint64_t bytes) {
  (void)ctx;
  return stage_buffer((size_t)bytes);
}

static int expert_buffer(void *ctx, uint64_t bytes, uint32_t *handle, void **data) {
  (void)ctx;
  int h = stage_buffer((size_t)bytes);
  if (h < 0)
    return -1;
  void *p = stage_data((uint32_t)h);
  if (!p)
    return -1;
  *handle = (uint32_t)h;
  *data = p;
  return 0;
}

static void q4x_close(qd_adapter *a) {
  q4x_engine *e = (q4x_engine *)a;
  if (!e)
    return;
  qd_expert_store_close(e->store);
  qd_moe_map_free(&e->experts);
  if (e->has_ple_tables)
    qd_ple_tables_free(&e->ple);
  free(e->ple_fds);
  free(e->ple_offs);
  free(e->ple_sizes);
  free(e->ple_targets);
  qs_close(e->run.sampler);
  qd_park_free(&e->run.park);
  qd_weights_free(e->weights);
  qd_checkpoint_close(e->checkpoint);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->run.cache);
  free(e->run.history);
  free(e->run.ops);
  free(e->run.chunk_s);
  free(e);
}

static qd_adapter *q4x_open(const char *directory, const char *metallib,
                            const qd_engine_options *options, char *error, size_t error_size) {
  if (options->depth || options->dflash_dir || options->vocab_limit || options->copy_gram) {
    qd_rows_fail(error, error_size, "Qwen4-Exp currently runs plain decoding (use --mtp 0)");
    return NULL;
  }
  if (options->kv_cache_q4 != QD_KV_BF16 && options->kv_cache_q4 != QD_KV_NVFP4) {
    qd_rows_fail(error, error_size, "Qwen4-Exp does not support --kv-cache %s",
                 qd_kv_name(options->kv_cache_q4));
    return NULL;
  }
  q4x_engine *e = calloc(1, sizeof *e);
  if (!e) {
    qd_rows_fail(error, error_size, "out of memory");
    return NULL;
  }
  e->run.options = *options;
  e->run.graph = &e->g;
  e->run.build = q4x_build_cb;
  e->run.run_ops = q4x_submit_ops;
  e->run.run_context = e;
  e->run.error = e->g.error;
  e->run.error_size = sizeof e->g.error;
  e->run.arch = QD_ARCH_QWEN4_EXP;

  if (q4x_config_load(directory, &e->g.c, e->g.error, sizeof e->g.error))
    goto fail;
  e->run.vocab = e->g.c.vocab;
  uint32_t limit = e->g.c.max_positions < QD_ENGINE_MAX_CAPACITY ? e->g.c.max_positions
                                                                 : QD_ENGINE_MAX_CAPACITY;
  if (!e->run.options.capacity)
    e->run.options.capacity = limit < 32768u ? limit : 32768u;
  if (e->run.options.capacity > limit) {
    EFAIL(e, "capacity %u exceeds %u positions", e->run.options.capacity, limit);
    goto fail;
  }
  if (!e->run.options.chunk || e->run.options.chunk > QD_MAX_CHUNK)
    e->run.options.chunk = 512;
  if (e->run.options.chunk > e->run.options.capacity)
    e->run.options.chunk = e->run.options.capacity;
  e->g.capacity = e->run.options.capacity;
  e->g.kv_cache_q4 = options->kv_cache_q4;
  e->g.scratch.create = scratch_buffer;
  e->g.scratch.lowest_handle = 1;
  e->g.scratch.limit = options->scratch_limit ? options->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;

  if (e->g.c.has_ple) {
    if (qd_ple_tables_read(directory, &e->ple, e->g.error, sizeof e->g.error))
      goto fail;
    e->has_ple_tables = 1;
    uint64_t stop = 0;
    for (uint32_t s = 0; s < e->ple.shards; ++s)
      e->ple_stops[s] = (stop += e->ple.rows[s]);
    uint32_t hd = q4x_ple_head_dim(&e->g.c);
    e->g.ple.row_bytes = e->ple.row;
    e->g.ple.format = e->ple.row == hd * 2u ? 1 : e->ple.row == (hd / 32u) * 34u ? 2 : 0;
  }

  int split = options->expert_bytes && options->expert_bytes != QD_EXPERTS_ALL && e->g.c.experts;
  e->g.split = split;
  uint32_t variants = options->variant_limit ? options->variant_limit
                      : split                ? e->g.c.layers * 4u + Q4X_VARIANTS
                                             : Q4X_VARIANTS;
  if (q4x_ops_register() || qd_graph_cache_init(&e->run.cache, variants)) {
    EFAIL(e, "out of memory");
    goto fail;
  }
  if (!(e->checkpoint = qd_checkpoint_open(directory, e->g.error, sizeof e->g.error)))
    goto fail;
  if (stage_open(metallib)) {
    EFAIL(e, "%s", stage_open_error());
    goto fail;
  }
  e->opened = 1;

  double t0 = qd_rows_now();
  if (split) {
    if (q4x_moe_map(&e->g.c, e->checkpoint, NULL, &e->experts, e->g.error, sizeof e->g.error))
      goto fail;
    qd_expert_host host = {.context = e, .buffer = expert_buffer};
    if (!(e->store = qd_expert_store_open(&e->experts.files, options->expert_bytes, &host,
                                          e->g.error, sizeof e->g.error)))
      goto fail;
    e->weights = qd_weights_bind_selected(e->checkpoint, QD_BACKBONE, keep_resident,
                                          e->g.error, sizeof e->g.error);
  } else {
    e->weights = qd_weights_bind_packed(e->checkpoint, QD_BACKBONE, e->g.error, sizeof e->g.error);
  }
  if (!e->weights || bind_roles(e) || alloc_state(e))
    goto fail;
  e->run.bind_s = qd_rows_now() - t0;

  if (q4x_graph_prime(&e->g, e->run.options.chunk, e->run.ops, Q4X_MAX_OPS))
    goto fail;
  if (options->prewarm) {
    double tp = qd_rows_now();
    uint32_t kn = 0, sc = 0;
    const char *const *base = q4x_kernels(&kn);
    if (stage_compile_pipelines(base, kn))
      goto fail_prewarm;
    if (!q4x_graph_build(&e->g, 0, 1u, 1, e->run.ops, Q4X_MAX_OPS, &sc)) {
      const char *names[Q4X_MAX_OPS];
      for (uint32_t i = 0; i < sc; ++i)
        names[i] = e->run.ops[i].kernel;
      if (stage_compile_pipelines(names, sc))
        goto fail_prewarm;
    }
    if (stage_warm_residency() < 0)
      goto fail_prewarm;
    e->run.prewarm_s = qd_rows_now() - tp;
  }
  return (qd_adapter *)e;

fail_prewarm:
  EFAIL(e, "cannot compile Qwen4-Exp pipelines");
fail:
  qd_rows_fail(error, error_size, "%s", e->g.error[0] ? e->g.error : "cannot open Qwen4-Exp");
  q4x_close((qd_adapter *)e);
  return NULL;
}

static uint32_t q4x_capacity(const qd_adapter *a) {
  return ((const q4x_engine *)a)->run.options.capacity;
}
static double q4x_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *q4x_error(const qd_adapter *a) { return ((const q4x_engine *)a)->g.error; }
static const char *q4x_draft_mode(const qd_adapter *a) {
  (void)a;
  return "plain";
}
static const uint16_t *q4x_logits(const qd_adapter *a, uint32_t *count) {
  const q4x_engine *e = (const q4x_engine *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t q4x_shed(qd_adapter *a, int level, uint64_t *freed) {
  return qd_park_shed(&((q4x_engine *)a)->run.park, level, freed);
}

const qd_adapter_ops qd_qwen4_exp_adapter_ops = {
    .arch = QD_ARCH_QWEN4_EXP,
    .name = "qwen4_exp",
    .open = q4x_open,
    .close = q4x_close,
    .generate = q4x_generate,
    .stream = q4x_stream,
    .capacity = q4x_capacity,
    .warm = q4x_warm,
    .error = q4x_error,
    .logits = q4x_logits,
    .draft_mode = q4x_draft_mode,
    .shed_parked = q4x_shed,
};
