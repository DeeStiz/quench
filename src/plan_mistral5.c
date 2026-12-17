// Memory plan for Mistral 5 NemoChonk (src/mistral5_config.c). There is no
// engine yet, so unlike the other planners this one cannot run the adapter's
// graph builder: weights come from the shared binder over the checkpoint as
// stored, or from the requantised variant's tensor-by-tensor estimate; state
// and KV from the configuration; graph scratch from a per-row estimate of the
// largest step (docs/nemochonk.md, "C reader, tokenizer and memory plan").
// None of it is calibrated against measured allocations.
#include "model_plan_internal.h"

#include "engine.h"
#include "mistral5_config.h"

#include <stdio.h>
#include <string.h>

static int config(const qd_plan_source *s, m5_config *c, char *error, size_t size) {
  return m5_config_parse(s->config, c, error, size);
}

static int stored(const qd_plan_settings *o) {
  return !o->requant.expert_bits && !o->requant.rest_bits;
}

static int bind(const qd_plan_source *s, uint32_t component, qd_memory_plan *p, uint64_t *field,
                char *error, size_t size) {
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, component, 1, &b)) {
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
  if (stored(o)) {
    // As the shared binder maps the stored tensors (MXFP4 experts, BF16 rest
    // with its fp8 qscales); the MTP head counts as a draft.
    if (bind(s, QD_BACKBONE, p, &p->weights, error, size) ||
        (!q->no_vision && bind(s, QD_VISION, p, &p->weights, error, size)) ||
        (!q->no_mtp && bind(s, QD_MTP, p, &p->draft_weights, error, size)))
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
  uint64_t head = (uint64_t)c.vocab * c.dim * (q->rest_bits ? q->rest_bits : 16) / 8;
  p->largest_buffer = qd_pg(qd_max64(layer_experts, head));
  return 0;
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
  p->max_capacity = (uint32_t)qd_min64(c.max_positions, QD_ENGINE_MAX_CAPACITY);
  uint64_t capacity = o->capacity;
  p->state += qd_pg(st.gdp_state);
  p->kv = qd_pg(per_position * capacity);
  p->per_position = per_position;
  p->largest_buffer = qd_max64(p->largest_buffer, qd_pg(per_position / qd_max64(1, c.attention_blocks) * capacity));
  // Scratch at a full chunk: the wide residual streams in fp32 in and out,
  // the widest mixer's activations, the indexer's fp32 scores over every
  // cached position with its top-k, and the routed experts' activations for
  // each token's experts; the logits of one row.
  uint64_t rows = o->prompt ? qd_min64(o->prompt, o->chunk) : o->chunk;
  uint64_t residual = rows * c.residual_streams * c.dim * 4 * 2;
  uint64_t gdp_channels = (uint64_t)c.gdp_heads * c.gdp_qk_dim * (1 + c.gdp_householder) +
                          (uint64_t)c.gdp_householder * c.gdp_heads * c.gdp_v_dim;
  uint64_t gdp = rows * (gdp_channels * 2 * 2 + (uint64_t)c.gdp_heads * c.gdp_v_dim * 4);
  uint64_t attention = rows * ((uint64_t)c.heads * c.head_dim * 2 * 2 +
                               (uint64_t)c.heads * c.index_topk * 4);
  uint64_t index = rows * (capacity * 4 + (uint64_t)c.index_topk * 4 +
                           (uint64_t)c.index_heads * c.index_head_dim * 2);
  uint64_t moe = rows * (uint64_t)c.experts_per_token *
                 ((uint64_t)c.expert_hidden * 2 + c.expert_latent) * 4 +
                 rows * c.experts * 4;
  uint64_t logits = (uint64_t)c.vocab * 4;
  p->scratch = qd_pg(residual + qd_max64(qd_max64(gdp, attention + index), moe) + logits);
  return 0;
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
  int st = m5_check_tensors(&c, checkpoint, &m, error, size);
  qd_checkpoint_close(checkpoint);
  return st;
}

const qd_family_planner qd_plan_mistral5 = {
    .weights = m5_weights, .runtime = m5_runtime, .validate = m5_validate};
