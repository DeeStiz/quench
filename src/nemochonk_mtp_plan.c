// The Nano draft layer's dimensions, graph and companion file. Both 'check' and
// the adapter validate a head before allocating any of the expert matrices.
#include "nemochonk_mtp_internal.h"
#include "checkpoint.h"

#include <stdio.h>
#include <string.h>

static const nca_dims attention = {
    .heads = 16, .head_dim = 256, .kv_heads = 1, .index_heads = 4,
    .index_dim = 128, .topk = 2048, .dim = NKT_DIM, .eps = 1e-6f,
};
static const ncm_dims moe = {
    .dim = NKT_DIM, .latent = 768, .hidden = 4096, .shared_hidden = 4096,
    .experts = 512, .topk = 10, .streams = 1, .routed_scale = 3.16f,
    .clamp = 16.0f, .eps = 1e-5f,
};

typedef struct {
  const char *name;
  uint32_t type;
  uint64_t shape[3];
} descriptor;

#define F(name, ...) {"blk.40." name, QG_TYPE_F32, {__VA_ARGS__}}
#define Q(name, ...) {"blk.40." name ".weight", QG_TYPE_Q8_0, {__VA_ARGS__}}
static const descriptor layout[NKT_TENSORS] = {
    [NKT_EMBED] = {"token_embd.weight", QG_TYPE_Q8_0, {NKT_DIM, NKT_VOCAB}},
    [NKT_HEAD] = {"output.weight", QG_TYPE_Q8_0, {NKT_DIM, NKT_VOCAB}},
    [NKT_ENORM] = F("nextn.enorm.weight", NKT_DIM),
    [NKT_HNORM] = F("nextn.hnorm.weight", NKT_DIM),
    [NKT_EH] = Q("nextn.eh_proj", 2 * NKT_DIM, NKT_DIM),
    [NKT_FINAL] = F("nextn.shared_head_norm.weight", NKT_DIM),
    [NKT_ATTN_NORM] = F("attn_norm.weight", NKT_DIM),
    [NKT_Q] = Q("attn_q", NKT_DIM, 4096),
    [NKT_K] = Q("attn_k", NKT_DIM, 256),
    [NKT_V] = Q("attn_v", NKT_DIM, 256),
    [NKT_O] = Q("attn_output", 4096, NKT_DIM),
    [NKT_IQ] = Q("indexer.attn_q_b", NKT_DIM, 512),
    [NKT_IK] = Q("indexer.attn_k", NKT_DIM, 128),
    [NKT_IW] = F("indexer.proj.weight", NKT_DIM, 4),
    [NKT_QN] = F("indexer.q_norm.weight", NKT_DIM),
    [NKT_QB] = F("indexer.q_norm.bias", NKT_DIM),
    [NKT_KN] = F("indexer.k_norm.weight", 128),
    [NKT_KB] = F("indexer.k_norm.bias", 128),
    [NKT_FFN_NORM] = F("ffn_norm.weight", NKT_DIM),
    [NKT_SC_NORM] = F("ffn_pre_exp_norm.weight", NKT_DIM),
    [NKT_GATE] = F("ffn_gate_inp.weight", NKT_DIM, 512),
    [NKT_BIAS] = F("exp_probs_b.bias", 512),
    [NKT_DOWN] = Q("ffn_latent_down", NKT_DIM, 768),
    [NKT_UP] = Q("ffn_latent_up", 768, NKT_DIM),
    [NKT_LAT_NORM] = F("ffn_routed_norm.weight", 768),
    [NKT_SHARED_UP] = Q("ffn_up_shexp", NKT_DIM, 4096),
    [NKT_SHARED_DOWN] = Q("ffn_down_shexp", 4096, NKT_DIM),
    [NKT_EXP_UP] = {"blk.40.ffn_up_exps.weight", QG_TYPE_MXFP4, {768, 4096, 512}},
    [NKT_EXP_DOWN] = {"blk.40.ffn_down_exps.weight", QG_TYPE_MXFP4, {4096, 768, 512}},
};
#undef F
#undef Q

static int metadata(const qg_file *g) {
  static const struct {
    const char *key;
    uint32_t value;
  } dims[] = {
      {"nemochonk.nextn_predict_layers", 1}, {"nemochonk.block_count", 41},
      {"nemochonk.embedding_length", NKT_DIM}, {"nemochonk.vocab_size", NKT_VOCAB},
      {"nemochonk.attention.head_count", 16}, {"nemochonk.attention.key_length", 256},
      {"nemochonk.attention.value_length", 256}, {"nemochonk.attention.indexer.head_count", 4},
      {"nemochonk.attention.indexer.key_length", 128}, {"nemochonk.attention.indexer.top_k", 2048},
      {"nemochonk.expert_count", 512}, {"nemochonk.expert_used_count", 10},
      {"nemochonk.expert_shared_count", 1}, {"nemochonk.expert_gating_func", 2},
      {"nemochonk.moe_latent_size", 768},
  };
  if (!qg_architecture(g) || strcmp(qg_architecture(g), "nemochonk") ||
      qg_tensor_count(g) != NKT_TENSORS || qg_alignment(g) < 16)
    return -1;
  for (size_t i = 0; i < sizeof dims / sizeof *dims; ++i) {
    const qg_kv *v = qg_find_kv(g, dims[i].key);
    if (!v || v->type != QG_META_UINT32 || v->val.u64 != dims[i].value)
      return -1;
  }
  const qg_kv *space = qg_find_kv(g, "nemochonk.router_bias_space");
  const qg_kv *norm = qg_find_kv(g, "nemochonk.expert_weights_norm");
  const qg_kv *scale = qg_find_kv(g, "nemochonk.expert_weights_scale");
  const qg_kv *eps = qg_find_kv(g, "nemochonk.attention.layer_norm_rms_epsilon");
  const qg_kv *idx = qg_find_kv(g, "nemochonk.attention.layer_norm_epsilon");
  return space && space->type == QG_META_STRING && !strcmp(space->val.str, "score") &&
         norm && norm->type == QG_META_BOOL && norm->val.u64 &&
         scale && scale->type == QG_META_FLOAT32 && scale->val.f64 == moe.routed_scale &&
         eps && eps->type == QG_META_FLOAT32 && eps->val.f64 == moe.eps &&
         idx && idx->type == QG_META_FLOAT32 && idx->val.f64 == attention.eps ? 0 : -1;
}

enum { PAGE_BYTES = 16384 };

static uint64_t pages(uint64_t bytes) {
  return (bytes + PAGE_BYTES - 1) / PAGE_BYTES * PAGE_BYTES;
}

qg_file *nkt_inspect(const char *directory, nkt_file *file, char *error, size_t size) {
  char path[4096];
  int n = directory ? snprintf(path, sizeof path, "%s/companions/"
      "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", directory) : -1;
  if (n < 0 || n >= (int)sizeof path || !*directory) {
    if (size)
      snprintf(error, size, "invalid NemoChonk MTP model directory");
    return NULL;
  }
  qg_file *g = qg_open(path, error, size);
  if (!g)
    return NULL;
  if (metadata(g)) {
    if (size)
      snprintf(error, size, "expected the NemoChonk Nano MXFP4 MTP companion in %s", path);
    qg_close(g);
    return NULL;
  }
  *file = (nkt_file){0};
  for (uint32_t i = 0; i < NKT_TENSORS; ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    uint32_t j = 0;
    while (j < NKT_TENSORS && strcmp(layout[j].name, t->name))
      ++j;
    const descriptor *spec = j < NKT_TENSORS ? &layout[j] : NULL;
    if (!spec || file->tensor[j] || spec->type != t->type ||
        t->dims != (spec->shape[2] ? 3u : spec->shape[1] ? 2u : 1u) ||
        memcmp(spec->shape, t->shape, t->dims * sizeof *t->shape)) {
      if (size)
        snprintf(error, size, "unexpected NemoChonk MTP tensor %s", t->name);
      qg_close(g);
      return NULL;
    }
    file->tensor[j] = t;
    uint64_t bytes = t->bytes, extra = 0;
    if (t->type == QG_TYPE_MXFP4) {
      bytes = t->elements / 2;
      extra = pages(t->elements / 32);
    } else if ((t->type == QG_TYPE_F32 && j != NKT_BIAS) || j == NKT_K || j == NKT_V) {
      // The BF16 K/V projections can write directly into an arbitrary cache row.
      bytes = t->elements * 2;
    } else {
      extra = (qg_data_offset(g) + t->offset) % PAGE_BYTES;
    }
    file->bytes[j] = bytes;
    file->weights += pages(bytes + extra);
  }
  return g;
}

// GGML block b has a shared E8M0 exponent and byte i packs i and i+16.
// ncm_expert_*_mxfp4 read separate exponent bytes and adjacent pairs.
void nkt_split_mxfp4(const uint8_t *src, uint8_t *codes, uint8_t *exponents, size_t blocks) {
  for (size_t b = 0; b < blocks; ++b, src += 17, codes += 16) {
    exponents[b] = src[0];
    for (size_t i = 0; i < 8; ++i) {
      uint8_t lo = src[1 + i * 2], hi = src[2 + i * 2];
      codes[i] = (uint8_t)((lo & 15) | (hi << 4));
      codes[i + 8] = (uint8_t)((lo >> 4) | (hi & 0xf0));
    }
  }
}

uint64_t nkt_buffers(nkt_graph *d, uint32_t capacity, int (*make)(size_t)) {
  nca_scratch_bytes a = nca_scratch_size(&attention, QD_ENGINE_MAX_CAPACITY - 1, 1);
  ncm_scratch_bytes m = ncm_scratch_size(&moe, 1, NCM_DECODE);
  uint64_t total = 0;
#define TAKE(field, bytes)                                                      \
  do {                                                                          \
    uint64_t len = (bytes);                                                     \
    int h = make ? make(len) : 1;                                               \
    if (h <= 0)                                                                 \
      return 0;                                                                 \
    d->field = (uint32_t)h;                                                     \
    total += pages(len);                                                        \
  } while (0)
  TAKE(ids, NKT_CHUNK * 4);
  TAKE(e, NKT_CHUNK * NKT_DIM * 2);
  TAKE(eh, NKT_CHUNK * NKT_DIM * 4);
  TAKE(x, NKT_CHUNK * NKT_DIM * 2);
  TAKE(normed, NKT_CHUNK * NKT_DIM * 2);
  TAKE(attention, NKT_DIM * 2);
  TAKE(shortcut, NKT_DIM * 4);
  TAKE(residual, NKT_DIM * 4);
  TAKE(update, NKT_DIM * 4);
  TAKE(unit, 4);
  TAKE(next, NKT_DIM * 2);
  TAKE(logits, NKT_VOCAB * 2);
  TAKE(pairs, (NKT_VOCAB + QD_ARGMAX_SPAN - 1) / QD_ARGMAX_SPAN * 8);
  TAKE(token, 4);
  a.ik *= NKT_CHUNK;
#define FIELD(f) TAKE(f, f)
  FIELD(a.q); FIELD(a.ik); FIELD(a.xn); FIELD(a.iq); FIELD(a.iw);
  FIELD(a.scores); FIELD(a.sel); FIELD(a.attn);
  FIELD(m.sc); FIELD(m.xf); FIELD(m.logits); FIELD(m.ids); FIELD(m.wts);
  FIELD(m.lat); FIELD(m.mid); FIELD(m.y); FIELD(m.normed); FIELD(m.routed);
  FIELD(m.sh_mid); FIELD(m.shared);
#undef FIELD
  if (!make)
    return total; // the planner rounds each cache separately
  d->cache.cap = capacity;
  TAKE(cache.k, capacity * attention.head_dim * 2ull);
  TAKE(cache.v, capacity * attention.head_dim * 2ull);
  TAKE(cache.ik, capacity * attention.index_dim);
  TAKE(cache.iks, capacity * 4ull);
#undef TAKE
  return total;
}

int nk_mtp_companion(const char *directory, uint64_t *weights, char *error, size_t size) {
  nkt_file file;
  qg_file *g = nkt_inspect(directory, &file, error, size);
  if (!g)
    return -1;
  qg_close(g);
  *weights = file.weights;
  return 0;
}

int nk_mtp_check(const m5_config *c, const m5_converted *v, char *error, size_t size) {
  if (!v->mtp) {
    if (size)
      snprintf(error, size, "%s",
               v->mtp_problem[0] ? v->mtp_problem : "this NemoChonk checkpoint has no MTP head");
    return -1;
  }
  const nca_dims *a = &attention;
  const ncm_dims *m = &moe;
  if (c->dim == NKT_DIM && c->vocab == NKT_VOCAB && c->heads == a->heads &&
      c->head_dim == a->head_dim && c->kv_heads == a->kv_heads &&
      c->mtp_index_heads == a->index_heads && c->mtp_index_head_dim == a->index_dim &&
      c->mtp_index_topk == a->topk && (float)c->index_norm_eps == a->eps &&
      c->experts == m->experts && c->experts_per_token == m->topk &&
      c->expert_latent == m->latent && c->expert_hidden == m->hidden &&
      c->expert_hidden * c->shared_experts == m->shared_hidden &&
      (float)c->routed_scale == m->routed_scale && (float)c->tanh_clamp == m->clamp &&
      (float)c->norm_eps == m->eps)
    return 0;
  if (size)
    snprintf(error, size, "the MTP head does not have NemoChonk Nano's dimensions");
  return -1;
}

void nk_mtp_state(uint64_t *state, uint64_t *per_position) {
  nkt_graph d = {0};
  *state = nkt_buffers(&d, 0, NULL);
  *per_position = nca_cache_bytes_per_position(&attention);
}

int nkt_register(void) {
  static const qd_signature signatures[] = {
      {"nkt_join", 5, 1u << 4, 0},
      {"nkt_residual", 4, (1u << 2) | (1u << 3), 0},
      {"nkt_finish", 4, 1u << 3, 0},
  };
  if (nca_ops_register() || ncm_ops_register())
    return -1;
  return qd_register_signatures(signatures, sizeof signatures / sizeof *signatures);
}

static qd_matrix packed(uint32_t handle) {
  return (qd_matrix){handle, handle, handle, QD_TYPE_GGML + QG_TYPE_Q8_0, 64};
}

nk_mtp_weights nkt_companion(const uint32_t w[NKT_TENSORS], uint32_t up_scales,
                             uint32_t down_scales) {
  return (nk_mtp_weights){
      .embed = packed(w[NKT_EMBED]), .join = packed(w[NKT_EH]), .head = packed(w[NKT_HEAD]),
      .embed_norm = w[NKT_ENORM], .hidden_norm = w[NKT_HNORM], .attn_norm = w[NKT_ATTN_NORM],
      .norm = w[NKT_FINAL],
      .attn = {.wq = packed(w[NKT_Q]), .wk = {.weight = w[NKT_K]}, .wv = {.weight = w[NKT_V]},
               .wo = packed(w[NKT_O]), .iq = packed(w[NKT_IQ]), .ik = packed(w[NKT_IK]),
               .iw = {.weight = w[NKT_IW]}, .q_norm_w = w[NKT_QN], .q_norm_b = w[NKT_QB],
               .k_norm_w = w[NKT_KN], .k_norm_b = w[NKT_KB]},
      .moe = {.gate = {.weight = w[NKT_GATE]}, .router_bias = w[NKT_BIAS],
              .down = packed(w[NKT_DOWN]), .up = packed(w[NKT_UP]),
              .shared_w1 = packed(w[NKT_SHARED_UP]), .shared_w2 = packed(w[NKT_SHARED_DOWN]),
              .latent_norm = w[NKT_LAT_NORM], .sc_norm = w[NKT_SC_NORM],
              .ffn_norm = w[NKT_FFN_NORM], .up_codes = w[NKT_EXP_UP], .up_scales = up_scales,
              .down_codes = w[NKT_EXP_DOWN], .down_scales = down_scales},
  };
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})

// Prompt and corrected pairs only populate the caches. These are the key
// and value projections and index key from nca_emit_block, with no queries.
static void cache_pairs(qd_graph *g, const nkt_graph *d, const nca_weights *w,
                        uint32_t pos, uint32_t rows) {
  uint32_t D = attention.head_dim, I = attention.index_dim;
  qd_matrix_project(g, d->normed, w->wk, d->cache.k, NKT_DIM, D, rows, w->wk_row, D, pos * D);
  qd_matrix_project(g, d->normed, w->wv, d->cache.v, NKT_DIM, D, rows, w->wv_row, D, pos * D);
  qd_matrix_project(g, d->normed, w->ik, d->a.ik, NKT_DIM, I, rows, 0, I, 0);
  qd_emit(g, "nca_index_key", B(d->a.ik, w->k_norm_w, w->k_norm_b, d->cache.ik, d->cache.iks),
          5, B(rows, pos, qd_f32_bits(attention.eps)), 3, rows, 1, 1, 32);
}

int nkt_build(qd_graph *g, const nkt_graph *d, uint32_t pos, uint32_t hidden,
              uint32_t first, uint32_t rows, int mode) {
  int propose = mode == NKT_PROPOSE;
  if (!rows || rows > NKT_CHUNK || (propose && rows != 1) || !hidden ||
      (uint64_t)pos + rows > d->cache.cap || (uint64_t)first + rows > QD_ENGINE_MAX_CAPACITY)
    return -1;
  const nk_mtp_weights *w = &d->w;
  if (mode != NKT_IMAGE_FEED)
    qd_matrix_embed(g, d->ids, w->embed, d->e, NKT_DIM, rows);
  qd_emit(g, "nkt_join", B(d->e, hidden, w->embed_norm, w->hidden_norm, d->eh),
          5, B(first, qd_f32_bits(moe.eps)), 2, 2, rows, 1, 256);
  qd_matrix_linear(g, d->eh, w->join, d->x, 2 * NKT_DIM, NKT_DIM, rows);
  qd_op_rmsnorm(g, d->x, w->attn_norm, d->normed, NKT_DIM, moe.eps, 0, rows, 1,
                NKT_DIM, NKT_DIM, NKT_DIM, NKT_DIM);
  if (!propose) {
    cache_pairs(g, d, &w->attn, pos, rows);
    return g->failed ? -1 : 0;
  }
  if (nca_emit_block(g, &attention, &w->attn, &d->a, &d->cache, d->normed, d->attention, pos, 1))
    return -1;
  // The routed shortcut sees x, the shared expert sees x + attention.
  // One residual stream with a unit read gate implements each plain RMSNorm.
  ncm_weights mw = w->moe;
  mw.sc_read = mw.ffn_read = d->unit;
  qd_emit(g, "nkt_residual", B(d->x, d->attention, d->shortcut, d->residual),
          4, B(NKT_DIM), 1, NKT_DIM / 256, 1, 1, 256);
  if (ncm_emit_block(g, &moe, &mw, &d->m, d->shortcut, d->residual, d->update, 1, NCM_DECODE))
    return -1;
  qd_emit(g, "nkt_finish", B(d->residual, d->update, w->norm, d->next),
          4, B(qd_f32_bits(moe.eps)), 1, 1, 1, 1, 256);
  qd_matrix_linear(g, d->next, w->head, d->logits, NKT_DIM, NKT_VOCAB, 1);
  qd_op_argmax(g, d->logits, 0, d->pairs, d->token, d->unit, NKT_VOCAB, 0, 0, 0);
  return g->failed ? -1 : 0;
}
