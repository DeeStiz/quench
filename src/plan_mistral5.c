// Memory plan for Mistral 5 NemoChonk (src/mistral5_config.c). Weights come
// from the shared binder over the checkpoint as stored (the converted
// checkpoint the engine runs, or the consolidated preview), or from the
// requantised variant's tensor-by-tensor estimate; state and KV from the
// buffers the engine allocates (src/nemochonk.c); graph scratch from the
// engine's own requests for its largest graph (nk_take_scratch in
// src/nemochonk_graph.c) on a pool that only counts (docs/nemochonk.md,
// "Memory plan").
#include "model_plan_internal.h"
#include "verify_width.h"

#include "engine.h"
#include "mistral5_config.h"
#include "nemochonk_embedding.h"
#include "nemochonk_experts.h"
#include "nemochonk_graph.h"
#include "nemochonk_mtp.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

static int config(const qd_plan_source *s, m5_config *c, char *error, size_t size) {
  return m5_config_parse(s->config, c, error, size);
}

// Opening a GGUF to identify its layout can walk the entire vocabulary.
// All capacity and SSD budget probes on one plan use the same checkpoint.
enum { LAYOUT, HEAD_BYTES, HEAD_LARGEST, MEMO_WORDS };
static_assert(MEMO_WORDS * sizeof(uint64_t) <= QD_PLAN_MEMO);

static int packed(const qd_plan_source *s) {
  uint64_t *memo = s->memo;
  if (!memo[LAYOUT])
    memo[LAYOUT] = m5_is_packed(s->directory) ? 2 : 1;
  return memo[LAYOUT] == 2;
}

static int stored(const qd_plan_settings *o) {
  return !o->requant.expert_bits && !o->requant.rest_bits;
}

static int bind(const qd_plan_source *s, uint32_t component, qd_memory_plan *p, uint64_t *field,
                int (*keep)(const char *), char *error, size_t size) {
  qd_bind_bytes b;
  if (qd_plan_bind_selected(s->checkpoint, component, keep, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  *field += b.total;
  if (field == &p->weights) {
    p->weight_copies += b.copies;
    p->weight_duplicates += b.duplicates;
    p->weight_buffers += b.buffers;
  }
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  return 0;
}

static int m5_weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                      char *error, size_t size) {
  m5_config c;
  if (config(s, &c, error, size))
    return -1;
  const qd_plan_requant *q = &o->requant;
  if (packed(s)) {
    // The checkpoint as the engine binds it: the text trunk only.
    // The MTP head is priced at runtime for the chosen depth.
    if (!stored(o)) {
      snprintf(error, size, "this checkpoint is planned as stored; --expert-bits and "
                            "--rest-bits plan the consolidated preview");
      return -1;
    }
    return bind(s, QD_BACKBONE, p, &p->weights, o->expert_bytes ? nk_resident_split : nk_resident,
                error, size);
  }
  if (stored(o)) {
    // As the shared binder maps the stored tensors (MXFP4 experts, BF16 rest
    // with its fp8 qscales); the MTP head counts as a draft.
    if (bind(s, QD_BACKBONE, p, &p->weights, NULL, error, size) ||
        (!q->no_vision && bind(s, QD_VISION, p, &p->weights, NULL, error, size)) ||
        (!q->no_mtp && bind(s, QD_MTP, p, &p->draft_weights, NULL, error, size)))
      return -1;
    return 0;
  }
  m5_requant r = {q->expert_bits, q->rest_bits, !q->no_vision, !q->no_mtp};
  m5_requant_bytes b;
  if (m5_requant_plan(&c, s->checkpoint, &r, &b, error, size))
    return -1;
  p->weights = b.total - b.mtp;
  p->draft_weights = b.mtp;
  // An engine would pack each layer's experts into one buffer (the stored
  // checkpoint has one tensor per expert matrix), so the largest buffer is
  // one layer's routed experts or the unembedding.
  uint64_t layer_experts = c.moe_blocks ? b.experts / (c.moe_blocks + (q->no_mtp ? 0 : c.mtp_layers)) : 0;
  // The converter writes the head at q8g64 (8.5 bits with scales and biases).
  uint64_t head = (uint64_t)((double)c.vocab * c.dim * (q->rest_bits ? 8.5 : 16) / 8);
  p->largest_buffer = qd_pg(qd_max64(layer_experts, head));
  return 0;
}

// The weights of the MTP head a packed checkpoint drafts with: a GGUF's
// companion, or the head in the checkpoint's own files.
static int head_weights(const qd_plan_source *s, const m5_config *c, qd_memory_plan *p,
                        char *error, size_t size) {
  p->draft_weights = 0;
  if (c->gguf) {
    // The two Q8_0 vocabulary matrices are mapped separately. Each can
    // start midway through a page.
    p->largest_buffer =
        qd_max64(p->largest_buffer, qd_pg((uint64_t)c->vocab * c->dim / 32 * 34 + 1));
    return nk_mtp_companion(s->directory, &p->draft_weights, error, size);
  }
  m5_converted v;
  if (m5_converted_load(s->directory, c, s->checkpoint, &v, error, size))
    return -1;
  int st = nk_mtp_check(c, &v, error, size);
  uint32_t component = v.mlx ? QD_BACKBONE : QD_MTP;
  m5_converted_free(&v);
  return st ? -1 : bind(s, component, p, &p->draft_weights, nk_own_head, error, size);
}

int nk_mtp_head(const char *directory, char *error, size_t size) {
  uint64_t weights;
  if (qd_nemochonk_gguf(directory))
    return nk_mtp_companion(directory, &weights, error, size);
  m5_config c;
  m5_converted v;
  if (!m5_is_packed(directory)) {
    snprintf(error, size, "MTP needs a converted, MLX or GGUF NemoChonk");
    return -1;
  }
  if (m5_config_load(directory, &c, error, size))
    return -1;
  qd_checkpoint *checkpoint = qd_checkpoint_open(directory, error, size);
  if (!checkpoint)
    return -1;
  int st = m5_converted_load(directory, &c, checkpoint, &v, error, size);
  if (!st) {
    st = nk_mtp_check(&c, &v, error, size);
    m5_converted_free(&v);
  }
  qd_checkpoint_close(checkpoint);
  return st;
}

static int m5_runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                      char *error, size_t size) {
  m5_config c;
  if (config(s, &c, error, size))
    return -1;
  if (o->nvfp4) {
    snprintf(error, size, "Mistral 5 NemoChonk requires --kv-cache bf16");
    return -1;
  }
  m5_state_sizes st;
  m5_state(&c, 1, &st);
  int mtp = p->draft_weights > 0;
  uint64_t per_position = st.kv_per_position + st.index_per_position +
                          (mtp ? st.mtp_kv_per_position + st.mtp_index_per_position : 0);
  p->max_capacity = (uint32_t)qd_min64(c.max_positions, p->max_capacity);
  uint64_t capacity = o->capacity;
  // The engine's buffers, each rounded to the page: per attention layer BF16
  // K and V, FP8 indexer keys and their F32 scales; per GDP layer the F32
  // state and the BF16 conv window (src/nemochonk.c alloc_state).
  uint32_t attention = c.attention_blocks + (mtp ? c.mtp_layers : 0);
  uint64_t kv_row = (uint64_t)c.kv_heads * c.head_dim * 2;
  uint64_t k_bytes = qd_pg(capacity * kv_row), ik_bytes = qd_pg(capacity * c.index_head_dim),
           iks_bytes = qd_pg(capacity * 4);
  p->kv = attention * (2 * k_bytes + ik_bytes + iks_bytes);
  p->per_position = per_position;
  if (o->depth) {
    uint64_t state, kv;
    if (!packed(s) || o->requant.no_mtp) {
      snprintf(error, size, "NemoChonk MTP needs a converted, MLX or GGUF checkpoint with its head");
      return -1;
    }
    // Keep the head separate from the trunk and the current expert budget.
    // Its weights are independent of depth. State and KV are priced below.
    uint64_t *memo = s->memo;
    if (!memo[HEAD_BYTES]) {
      qd_memory_plan head = {0};
      if (head_weights(s, &c, &head, error, size))
        return -1;
      memo[HEAD_BYTES] = head.draft_weights;
      memo[HEAD_LARGEST] = head.largest_buffer;
    }
    p->draft_weights = memo[HEAD_BYTES];
    p->largest_buffer = qd_max64(p->largest_buffer, memo[HEAD_LARGEST]);
    nk_mtp_state(&state, &kv);
    p->state += state + qd_pg((uint64_t)c.dim * 2); // and the last row the head reads
    p->per_position += kv;
    // K and V, index keys, and index scales are four separate allocations.
    p->kv += 2 * k_bytes + ik_bytes + iks_bytes;
  }
  p->largest_buffer = qd_max64(p->largest_buffer, k_bytes);
  uint64_t h = c.gdp_heads, hh = c.gdp_householder;
  uint64_t channels = h * c.gdp_qk_dim * (1 + hh) + hh * h * c.gdp_v_dim;
  uint64_t gdp_state = h * c.gdp_v_dim * c.gdp_qk_dim * 4, gdp_conv = (c.gdp_conv - 1) * channels * 2;
  p->state += c.gdp_blocks * (qd_pg(gdp_state) + qd_pg(gdp_conv));
  // MTP verify: per GDP layer the state and conv window after each of the
  // 1 + depth verify rows (ncg_decode and ncg_conv with capture), when the
  // stored preview's head is planned. The engine does not run that checkpoint.
  if (mtp)
    p->state += c.gdp_blocks * (qd_pg((1 + c.mtp_depth) * gdp_state) +
                                qd_pg((1 + c.mtp_depth) * gdp_conv));
  // Both draft modes share captures over eight verify rows, eight logits
  // rows and the per-row argmax (src/nemochonk.c alloc_state).
  if (o->depth || (o->copy_gram && o->batch_verify))
    p->state += c.gdp_blocks * (qd_pg(8 * gdp_state) + qd_pg(8 * gdp_conv)) +
                qd_pg(8ull * c.vocab * 2) - qd_pg((uint64_t)c.vocab * 2) +
                2 * qd_pg(8 * 64 * 4) + qd_pg(8 * 4);
  // Input IDs, BF16 logits, the argmax's pairs and token, a dummy. The
  // engine sizes the IDs and primes its scratch with the whole chunk it was
  // opened with (nk_open, nk_forward_prime), whatever the prompt; a shorter
  // request's graphs then run in those buffers.
  uint32_t verify = o->depth || (o->copy_gram && o->batch_verify) ? NCR_DECODE_ROWS : 1u;
  uint32_t prime = qd_work_rows(o->chunk, verify, (uint32_t)capacity);
  p->state += qd_pg(prime * 4u) + qd_pg((uint64_t)c.vocab * 2) +
              qd_pg((c.vocab + QD_ARGMAX_SPAN - 1) / QD_ARGMAX_SPAN * 8) + 2 * qd_pg(256);
  // Keep the weight plan independent of capacity and chunk length.
  // Charge the three input buffers to state for the selected settings.
  if (packed(s)) {
    for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i) {
      const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
      if (nk_input_table(t->name) < 0)
        continue;
      size_t stride = nk_row_bytes(t, c.vocab);
      if (!stride) {
        snprintf(error, size, "invalid token embedding table %s", t->name);
        return -1;
      }
      uint64_t bytes = qd_pg(stride * prime);
      p->state += bytes;
      p->largest_buffer = qd_max64(p->largest_buffer, bytes);
    }
  }
  // Scratch: the requests of the engine's largest graph, a chunk ending at
  // the capacity (nk_forward_prime), on a counting pool.
  nk_forward *f = calloc(1, sizeof *f);
  if (!f) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  nk_dims(&c, &f->d);
  f->capacity = (uint32_t)capacity;
  qd_plan_counter counter = {0};
  f->scratch = qd_plan_pool(&counter, 0);
  f->split = o->expert_bytes != 0;
  if (f->split && !c.gguf) // where each layer's experts are (src/nemochonk.c open_store)
    p->state += c.moe_blocks * qd_pg((uint64_t)c.experts * M5_EXPERT_RECORD * 4);
  nk_work w;
  int st_take = nk_take_scratch(f, (uint32_t)capacity - prime, prime, NCR_PREFILL, &w);
  if (st_take)
    snprintf(error, size, "%s", f->error);
  else
    qd_plan_take_scratch(p, &f->scratch, &counter);
  qd_scratch_free(&f->scratch);
  free(f);
  return st_take;
}

static int m5_experts(const qd_plan_source *s, uint64_t *least, uint64_t *all, char *error,
                      size_t size) {
  m5_config c;
  m5_converted v;
  nk_expert_map map;
  *least = *all = 0;
  if (!packed(s))
    return 0;
  if (config(s, &c, error, size))
    return -1;
  if (m5_converted_load(s->directory, &c, s->checkpoint, &v, error, size))
    return -1;
  int st = nk_expert_map_open(&c, &v, s->checkpoint, &map, error, size);
  if (!st) {
    *least = qd_expert_store_least(&map.files);
    *all = qd_expert_store_all(&map.files);
    nk_expert_map_free(&map);
  }
  m5_converted_free(&v);
  return st;
}

// The checks an engine would make before opening the checkpoint: every
// params.json field and every tensor's name, dtype and shape.
static int m5_validate(const char *directory, char *error, size_t size) {
  m5_config c;
  if (m5_config_load(directory, &c, error, size))
    return -1;
  qd_checkpoint *checkpoint = qd_checkpoint_open(directory, error, size);
  if (!checkpoint)
    return -1;
  m5_manifest m;
  int st, mlx = 0;
  if (m5_is_packed(directory)) {
    m5_converted v;
    st = m5_converted_load(directory, &c, checkpoint, &v, error, size);
    if (!st) {
      st = m5_check_converted(&c, &v, checkpoint, &m, error, size);
      mlx = v.mlx;
      m5_converted_free(&v);
    }
    // The sizes the kernels take, as nk_open checks them. The converter writes
    // no others.
    if (!st && (mlx || c.gguf)) {
      ncr_model_dims d;
      nk_dims(&c, &d);
      st = nk_dims_check(&d, error, size);
    }
  } else {
    st = m5_check_tensors(&c, checkpoint, &m, error, size);
  }
  qd_checkpoint_close(checkpoint);
  return st;
}

const qd_family_planner qd_plan_mistral5 = {
    .weights = m5_weights, .runtime = m5_runtime, .validate = m5_validate,
    .experts = m5_experts};
