// Engine of the shared decoder (decoder_config.h): the loop that the families
// marked QD_ENGINE_DECODER run on. MLX affine or BF16 weights and BF16 keys and
// values. A rejected draft row needs no undo: the next block starts at an
// earlier position.
//
// Streamed requests reuse the live conversation, its prompt snapshots and
// host-parked conversations through the Qwen3.5 store (qwen35_park.h).
#include "adapter.h"
#include "copy_draft.h"
#include "decoder_graph.h"
#include "graph_cache.h"
#include "hardware.h"
#include "logit_sampler.h"
#include "qwen35_park.h"
#include "stage_device.h"
#include "turn_state.h"
#include "weights_bind.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VARIANTS = 128 };

typedef struct {
  qd_engine_options options;
  const qd_model_family *family;
  qd_decoder_graph g;
  qd_weights *weights;
  qs_sampler *sampler;
  int opened, failed;
  int reusing; // the current request tracks the live conversation
  double bind_s, prewarm_s, gpu_seconds;
  uint32_t pos;
  q35_park_store park;
  qd_copier copier;
  uint32_t *history; // prompt and output IDs of the current request
  qd_op *ops;
  qd_graph_cache cache;
  double *chunk_s;
} decoder;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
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
#define EFAIL(e, ...) fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

static uint32_t buffer(decoder *e, uint64_t bytes) {
  int h = stage_buffer((size_t)bytes);
  if (h > 0)
    return (uint32_t)h;
  EFAIL(e, "cannot allocate %llu-byte buffer", (unsigned long long)bytes);
  return 0;
}

// ---- Weights ----------------------------------------------------------------

static const qd_bound_tensor *bound(decoder *e, const char *name) {
  for (uint32_t i = 0; i < qd_weights_count(e->weights); ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->weights, i);
    if (!strcmp(t->name, name))
      return t;
  }
  EFAIL(e, "missing tensor %s", name);
  return NULL;
}

// Nearest BF16, ties to even.
static uint16_t bf16_from_f16(_Float16 value) {
  float wide = value;
  uint32_t bits;
  memcpy(&bits, &wide, sizeof bits);
  return (uint16_t)((bits + 0x7fffu + (bits >> 16 & 1u)) >> 16);
}

// The kernels read norm weights as BF16. F16 ones are converted, which loses
// nothing where the original model had BF16, as Llama's has.
static int vector(decoder *e, uint32_t *out, const char *stem, const char *name) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full);
  if (!t)
    return -1;
  *out = t->handle;
  if (t->dtype != QD_TYPE_F16)
    return 0;
  const uint8_t *from = stage_mapped_data(t->handle);
  uint16_t *to = from && (*out = buffer(e, t->bytes)) ? stage_data(*out) : NULL;
  if (!to)
    return EFAIL(e, "cannot convert %s", t->name);
  for (uint64_t i = 0; i < t->rows; ++i) {
    _Float16 value;
    memcpy(&value, from + 2u * i, sizeof value);
    to[i] = bf16_from_f16(value);
  }
  return stage_seal_buffer(*out) ? EFAIL(e, "cannot seal %s", t->name) : 0;
}

static int matrix(decoder *e, qd_decoder_matrix *out, const char *stem, const char *name,
                  uint32_t K) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full), *s = NULL, *b = NULL;
  if (!t)
    return -1;
  if (t->dtype == QD_TYPE_U32) {
    snprintf(full, sizeof full, "%s%s.scales", stem, name);
    s = bound(e, full);
    snprintf(full, sizeof full, "%s%s.biases", stem, name);
    b = s ? bound(e, full) : NULL;
    if (!b)
      return -1;
  }
  *out = (qd_decoder_matrix){t->handle, s ? s->handle : 0, b ? b->handle : 0, {0}};
  if (qd_decoder_matrix_format(
          t->dtype, qd_decoder_width(t->rank, t->rows, t->columns, t->bytes, 4), s ? s->dtype : 0,
          s ? qd_decoder_width(s->rank, s->rows, s->columns, s->bytes, 2) : 0, K, &out->format))
    return EFAIL(e, "unsupported matrix %s", t->name);
  return 0;
}

// The same for a module that src/latent_attention.h or src/expert_layer.h reads.
static int shared(decoder *e, q35_matrix *out, const char *stem, const char *name, uint32_t K) {
  qd_decoder_matrix m;
  if (matrix(e, &m, stem, name, K))
    return -1;
  *out = qd_decoder_shared_matrix(m);
  return 0;
}

static int bind_attention(decoder *e, qd_decoder_layer *l, const char *s) {
  const qd_decoder_config *c = &e->g.c;
  uint32_t H = c->hidden;
  if (matrix(e, &l->o, s, "self_attn.o_proj", c->heads * c->head_dim))
    return -1;
  if (!c->latent)
    return matrix(e, &l->q, s, "self_attn.q_proj", H) ||
           matrix(e, &l->k, s, "self_attn.k_proj", H) ||
           matrix(e, &l->v, s, "self_attn.v_proj", H) ||
           (c->qk_norm && (vector(e, &l->q_norm, s, "self_attn.q_norm") ||
                           vector(e, &l->k_norm, s, "self_attn.k_norm")));
  qd_latent_layer *a = &l->latent;
  return shared(e, &a->q_down, s, "self_attn.q_a_proj", H) ||
         vector(e, &a->q_norm, s, "self_attn.q_a_layernorm") ||
         shared(e, &a->q_up, s, "self_attn.q_b_proj", c->q_rank) ||
         shared(e, &a->kv_down, s, "self_attn.kv_a_proj_with_mqa", H) ||
         vector(e, &a->kv_norm, s, "self_attn.kv_a_layernorm") ||
         shared(e, &a->embed, s, "self_attn.embed_q", QD_LATENT_PLAIN) ||
         shared(e, &a->unembed, s, "self_attn.unembed_out", QD_LATENT);
}

static int bind_mlp(decoder *e, uint32_t layer, qd_decoder_layer *l, const char *s) {
  const qd_decoder_config *c = &e->g.c;
  uint32_t H = c->hidden, F = c->inter;
  const char *name = "mlp";
  char full[96];
  if (qd_decoder_has_experts(c, layer)) {
    qd_expert_layer *x = &l->experts;
    snprintf(full, sizeof full, "%smlp.gate.e_score_correction_bias", s);
    const qd_bound_tensor *bias = bound(e, full);
    if (!bias || shared(e, &x->router, s, "mlp.gate", H) ||
        shared(e, &x->gate, s, "mlp.switch_mlp.gate_proj", H) ||
        shared(e, &x->up, s, "mlp.switch_mlp.up_proj", H) ||
        shared(e, &x->down, s, "mlp.switch_mlp.down_proj", c->expert_inter))
      return -1;
    x->bias = bias->handle;
    if (!(F = c->shared_inter))
      return 0;
    name = "mlp.shared_experts";
  }
  qd_decoder_matrix *const parts[] = {&l->gate, &l->up, &l->down};
  static const char *const names[] = {"gate_proj", "up_proj", "down_proj"};
  for (int i = 0; i < 3; ++i) {
    snprintf(full, sizeof full, "%s.%s", name, names[i]);
    if (matrix(e, parts[i], s, full, i < 2 ? H : F))
      return -1;
  }
  return 0;
}

static int bind_roles(decoder *e) {
  qd_decoder_graph *g = &e->g;
  const qd_decoder_config *c = &g->c;
  uint32_t H = c->hidden;
  if (matrix(e, &g->embed, "model.", "embed_tokens", H) || vector(e, &g->norm, "model.", "norm") ||
      (!c->tied && matrix(e, &g->head, "", "lm_head", H)))
    return -1;
  if (c->tied)
    g->head = g->embed;
  for (uint32_t i = 0; i < c->layers; ++i) {
    qd_decoder_layer *l = &g->layer[i];
    char s[64];
    snprintf(s, sizeof s, "model.layers.%u.", i);
    if (vector(e, &l->attention_norm, s, "input_layernorm") ||
        vector(e, &l->mlp_norm, s, "post_attention_layernorm") ||
        bind_attention(e, l, s) || bind_mlp(e, i, l, s))
      return -1;
  }
  return 0;
}

// ---- State ------------------------------------------------------------------

static int alloc_state(decoder *e) {
  qd_decoder_graph *g = &e->g;
  const qd_decoder_config *c = &g->c;
  uint32_t cap = g->capacity, rows = e->copier.gram ? QD_DECODER_VERIFY_ROWS : 1u;
  uint32_t blocks = (c->vocab + Q35_ARGMAX_SPAN - 1u) / Q35_ARGMAX_SPAN;
  if (!(g->io_ids = buffer(e, (uint64_t)e->options.chunk * 4u)) || !(g->dummy = buffer(e, 256)) ||
      !(g->frequencies = buffer(e, qd_decoder_rotary(c) / 2u * 4u)) ||
      !(g->logits = buffer(e, (uint64_t)rows * c->vocab * 2u)) ||
      !(g->pairs = buffer(e, (uint64_t)blocks * 8u)) || !(g->token = buffer(e, 64)) ||
      !(g->row_values = buffer(e, rows * 64u * 4u)) || !(g->row_ids = buffer(e, rows * 64u * 4u)) ||
      !(g->row_tokens = buffer(e, rows * 4u)))
    return -1;
  float *frequencies = stage_data(g->frequencies);
  if (!frequencies)
    return EFAIL(e, "unmapped frequency buffer");
  qd_decoder_rope_frequencies(c, frequencies);
  q35_park_layout layout = {.visits = c->layers, .logits = g->logits, .token = g->token,
                            .vocab = c->vocab, .kv_heads = 1,
                            .kv_row_bytes = qd_decoder_cache_row(c), .capacity = cap};
  uint64_t bytes = qd_decoder_cache_bytes(c, cap);
  for (uint32_t i = 0; i < c->layers; ++i) {
    qd_decoder_layer *l = &g->layer[i];
    if (c->latent) {
      if (!(l->latent.cache = buffer(e, bytes)))
        return -1;
      layout.state[i] = (q35_park_state){.kind = 'C', .a = l->latent.cache, .a_bytes = bytes};
      continue;
    }
    if (!(l->k_cache = buffer(e, bytes)) || !(l->v_cache = buffer(e, bytes)))
      return -1;
    layout.state[i] = (q35_park_state){.kind = 'A', .a = l->k_cache, .b = l->v_cache,
                                       .a_bytes = bytes, .b_bytes = bytes};
  }
  q35_park_init(&e->park, &layout, e->options.park_count, e->options.park_bytes);
  e->history = malloc((size_t)cap * sizeof *e->history);
  e->ops = calloc(QD_DECODER_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc(((size_t)cap + 1u) * sizeof *e->chunk_s);
  return e->history && e->ops && e->chunk_s ? 0 : EFAIL(e, "out of memory");
}

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer((size_t)bytes);
}

// ---- Running ----------------------------------------------------------------

static int build(decoder *e, uint32_t start, uint32_t rows, qd_decoder_output output,
                 uint32_t *count) {
  return qd_decoder_graph_build(&e->g, start, rows, output, e->ops, QD_DECODER_MAX_OPS, count);
}

static int load_ids(decoder *e, const uint32_t *ids, uint32_t rows) {
  uint32_t *dev = stage_data(e->g.io_ids);
  if (!dev)
    return EFAIL(e, "unmapped token buffer");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  return 0;
}

static int run_rows(decoder *e, const uint32_t *ids, uint32_t rows, qd_decoder_output output) {
  uint32_t count;
  if (load_ids(e, ids, rows) || build(e, e->pos, rows, output, &count) ||
      qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_seconds, e->g.error, sizeof e->g.error))
    return -1;
  e->pos += rows;
  return 0;
}

// The next single-row step, encoded while the current one runs.
typedef struct {
  int ready;
  uint32_t slot, pos, next_slot;
  qd_graph_variant *variant;
} pipeline;

static void pipe_discard(pipeline *p) {
  if (p->ready)
    stage_discard_slot(p->slot);
  p->ready = 0;
}

static int encode_row(decoder *e, uint32_t slot, uint32_t pos, qd_graph_variant **v) {
  uint32_t count;
  return build(e, pos, 1, QD_DECODER_LAST, &count)
             ? -1
             : qd_graph_cache_encode_slot(&e->cache, slot, e->ops, count, v, e->g.error,
                                          sizeof e->g.error);
}

static int run_row(decoder *e, uint32_t id, int more, pipeline *p) {
  if (stage_profiling()) {
    pipe_discard(p);
    return run_rows(e, &id, 1, QD_DECODER_LAST);
  }
  uint32_t slot = p->next_slot;
  qd_graph_variant *v = NULL;
  if (load_ids(e, &id, 1)) {
    pipe_discard(p);
    return -1;
  }
  if (p->ready && p->pos == e->pos) {
    slot = p->slot;
    v = p->variant;
    p->ready = 0;
  } else {
    pipe_discard(p);
    if (encode_row(e, slot, e->pos, &v))
      return -1;
  }
  if (stage_commit_slot(slot))
    return EFAIL(e, "cannot commit Metal slot %u", slot);
  qd_graph_cache_set_slot_in_flight(&e->cache, slot, v);
  if (more) {
    qd_graph_variant *next = NULL;
    int st = encode_row(e, slot ^ 1u, e->pos + 1u, &next);
    if (st < 0) {
      char ignored[8];
      qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, ignored, sizeof ignored);
      return -1;
    }
    if (!st)
      *p = (pipeline){.ready = 1, .slot = slot ^ 1u, .pos = e->pos + 1u, .variant = next};
  }
  if (qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->g.error, sizeof e->g.error)) {
    pipe_discard(p);
    return -1;
  }
  p->next_slot = slot ^ 1u;
  e->pos += 1u;
  return 0;
}

static int check_request(decoder *e, const uint32_t *ids, uint32_t count, uint32_t tokens) {
  if (e->failed)
    return EFAIL(e, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return EFAIL(e, "request exceeds capacity %u", e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->g.c.vocab)
      return EFAIL(e, "token ID outside vocabulary");
  return 0;
}

// Prefill what the reused state does not cover. 1 when the request's progress
// callback cancels at a chunk boundary.
static int prefill(decoder *e, const qd_engine_request *q, qd_engine_result *r) {
  e->reusing = q->reuse;
  if (e->reusing) {
    if (q35_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return EFAIL(e, "cannot allocate a prompt snapshot");
  } else {
    q35_park_clear_live(&e->park);
  }
  // Positions are written before they are read, so a cold start needs no reset.
  e->pos = r->reused;
  uint32_t turn = e->reusing && q->turn_mark > e->pos && q->turn_mark < q->count ? q->turn_mark : 0;
  r->chunk_seconds = e->chunk_s;
  while (e->pos < q->count) {
    uint32_t start = e->pos, end = q->count - start > e->options.chunk ? start + e->options.chunk
                                                                       : q->count;
    for (uint32_t s = 0; s < q->split_count; ++s)
      if (q->splits[s] > start && q->splits[s] < end)
        end = q->splits[s];
    if (turn > start && turn < end)
      end = turn;
    double t = now();
    if (run_rows(e, q->ids + start, end - start,
                 end == q->count ? QD_DECODER_LAST : QD_DECODER_STATE))
      return -1;
    e->chunk_s[r->chunks++] = now() - t;
    if (turn && end == turn)
      q35_park_save_turn(&e->park, stage_data, turn);
    if (end < q->count && q->prefill_progress && q->prefill_progress(q->context, end, q->count)) {
      q35_park_clear_live(&e->park);
      e->reusing = 0;
      return 1;
    }
  }
  if (e->reusing)
    q35_park_save_prompt(&e->park, stage_data, q->ids, q->count, r->reused);
  return 0;
}

// ---- Decoding ---------------------------------------------------------------

typedef struct {
  const qd_engine_request *q;
  qd_engine_result *r;
  uint32_t *out; // receives the emitted IDs when set
  uint32_t prompt, max_tokens;
  const uint32_t *stops;
  uint32_t stop_count;
  const qd_engine_sampling *sampling; // NULL: greedy
  int copies;
  double start, gpu_base;
} job;

// Suspend the turn after n emitted IDs, the last of them not yet consumed.
// 1 when suspended, 0 to go on, -1 on error.
static int pause_turn(decoder *e, const job *j, uint32_t n, double gpu_s) {
  const qd_engine_request *q = j->q;
  if (*q->turn_out || j->stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t bytes = q35_park_turn_bytes(&e->park, e->pos);
  uint64_t total = sizeof(qd_turn_state) + ((uint64_t)j->prompt + n) * sizeof(uint32_t) + bytes;
  if (q->turn_max_bytes && total > q->turn_max_bytes)
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  uint8_t *device = malloc(bytes ? bytes : 1);
  if (!ts || !device ||
      qd_turn_state_set_ids(ts, e->history, j->prompt, e->history + j->prompt, n)) {
    free(device);
    qd_turn_state_free(ts);
    return EFAIL(e, "cannot save the turn");
  }
  q35_park_turn_transfer(&e->park, stage_data, device, e->pos, 0);
  ts->arch = e->family->arch;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = e->history[j->prompt + n - 1u];
  ts->max_tokens = j->max_tokens;
  ts->stop_count = j->stop_count;
  if (j->stop_count)
    memcpy(ts->stops, j->stops, j->stop_count * sizeof *j->stops);
  ts->has_sampling = j->sampling != NULL;
  if (j->sampling) {
    ts->sampling = *j->sampling;
    ts->sampler_rng = qs_rng(e->sampler);
  }
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->reuse = (uint32_t)e->reusing;
  memcpy(ts->stats_mtp, j->r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, j->r->copy, sizeof ts->stats_copy);
  ts->first_id_s = j->r->first_id_s;
  ts->decode_gpu_s = gpu_s;
  ts->device_state = device;
  ts->device_bytes = bytes;
  q35_park_clear_live(&e->park);
  *q->turn_out = ts;
  return 1;
}

// The ID after the logits in `row`: a seeded draw, or the greedy ID, held to
// the request's constraint.
static int64_t pick(decoder *e, const job *j, int verified, uint32_t row) {
  uint32_t V = e->g.c.vocab;
  const uint16_t *logits = (const uint16_t *)stage_data(e->g.logits) + (size_t)row * V;
  int64_t id = j->sampling ? qs_draw(e->sampler, logits, NULL)
               : verified  ? ((const uint32_t *)stage_data(e->g.row_tokens))[row]
                           : *(const uint32_t *)stage_data(e->g.token);
  if (id < 0 || id >= V)
    return -1;
  uint32_t held = qs_hold(j->q->constraint, (uint32_t)id, logits, V,
                          j->sampling ? e->sampler : NULL);
  return held < V ? (int64_t)held : -1;
}

// Decode from the logits the prefill left, or resume `ts`. Each step forwards
// the last ID, plus copied IDs when the copier proposes some; a copy is accepted
// while it equals the ID drawn from the model's own logits.
static int decode(decoder *e, const job *j, const qd_turn_state *ts) {
  const qd_engine_request *q = j->q;
  qd_engine_result *r = j->r;
  uint32_t *h = e->history, V = e->g.c.vocab;
  uint32_t block[QD_DECODER_VERIFY_ROWS], drafts = 0, row = 0, block_start = 0, n = 0;
  int verified = 0, pending = ts != NULL, status = -1;
  double first_at = now(), gpu0 = e->gpu_seconds;
  uint32_t id = 0;
  pipeline p = {0};
  if (ts)
    n = ts->generated, id = ts->pending_id;
  for (;;) {
    if (!pending) {
      int64_t choice = pick(e, j, verified, verified ? row : 0);
      if (choice < 0) {
        EFAIL(e, "no finite logits, or no ID may come next");
        goto done;
      }
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = now()) - j->start;
      if (j->out)
        j->out[n] = id;
      uint32_t emitted = id;
      ++n;
      int stop = 0;
      for (uint32_t s = 0; s < j->stop_count; ++s)
        stop |= j->stops[s] == id;
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted; // emit may replace the last ID
      int accepted = verified && row < drafts && id == block[row + 1u];
      if (accepted)
        ++r->mtp[1], ++r->copy[2];
      if (stop || n >= j->max_tokens) {
        if (verified) {
          // As after a one-row step: the consumed rows, and the logits and
          // greedy ID of the last one in row 0.
          e->pos = block_start + row + 1u;
          uint16_t *all = stage_data(e->g.logits);
          memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
          *(uint32_t *)stage_data(e->g.token) = ((uint32_t *)stage_data(e->g.row_tokens))[row];
        }
        break;
      }
      if (id >= V) {
        EFAIL(e, "replacement token outside vocabulary");
        goto done;
      }
      if (j->sampling)
        qs_record(e->sampler, id);
      if (e->reusing) // consumed by the accepted row or the next step
        q35_park_push_live(&e->park, id);
      h[j->prompt + n - 1u] = id;
      if (accepted) {
        ++row;
        continue;
      }
      if (verified) {
        e->pos = block_start + row + 1u;
        qd_copy_observe(&e->copier, drafts, row);
      }
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        pipe_discard(&p);
        int st = pause_turn(e, j, n, j->gpu_base + e->gpu_seconds - gpu0);
        if (st < 0)
          goto done;
        if (st)
          break;
      }
    }
    pending = 0;
    block[0] = id;
    drafts = j->copies ? qd_copy_propose(&e->copier, h, j->prompt + n, j->max_tokens - n, block + 1)
                       : 0;
    uint32_t most = QD_DECODER_VERIFY_ROWS - 1u;
    if (most > e->options.chunk - 1u)
      most = e->options.chunk - 1u;
    if (drafts > most)
      drafts = most;
    block_start = e->pos;
    row = 0;
    verified = drafts != 0;
    ++r->mtp[2];
    if (drafts) {
      pipe_discard(&p);
      ++r->copy[0], r->copy[1] += drafts;
      r->mtp[0] += drafts, ++r->mtp[3];
      if (run_rows(e, block, drafts + 1u, QD_DECODER_VERIFY))
        goto done;
    } else if (run_row(e, id, n + 1u < j->max_tokens, &p)) {
      goto done;
    }
  }
  status = 0;
done:
  pipe_discard(&p);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  return status;
}

static void begin(decoder *e, qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
}

static int run_request(decoder *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  if (q->vision)
    return EFAIL(e, "%s takes no images", e->family->display_name);
  job j = {.q = q, .r = r, .out = out, .prompt = q->count, .max_tokens = q->max_tokens,
           .stops = q->stops, .stop_count = q->stop_count, .copies = e->copier.gram != 0,
           .start = now()};
  if (q->sampling && q->sampling->temperature > 0.f)
    j.sampling = q->sampling;
  if (j.sampling && qs_begin(&e->sampler, e->g.c.vocab, j.sampling, q->ids, q->count))
    return EFAIL(e, "invalid sampling parameters or allocation failure");
  e->failed = 1;
  memcpy(e->history, q->ids, (size_t)q->count * sizeof *e->history);
  e->copier.misses = e->copier.pause = 0;
  int st = prefill(e, q, r);
  if (st < 0 || (!st && decode(e, &j, NULL)))
    return -1;
  e->failed = 0;
  return 0;
}

static int decoder_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                         uint32_t *out, qd_engine_result *r) {
  decoder *e = (decoder *)a;
  begin(e, r);
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request(e, &q, out, r);
}

static int decoder_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  decoder *e = (decoder *)a;
  begin(e, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  const qd_turn_state *ts = q->resume_turn;
  if (!ts)
    return run_request(e, q, NULL, r);
  if (e->failed || qd_turn_state_validate(ts, e->family->arch, e->options.capacity, e->g.c.vocab) ||
      ts->device_bytes != q35_park_turn_bytes(&e->park, ts->pos))
    return EFAIL(e, "invalid turn state");
  job j = {.q = q, .r = r, .prompt = ts->prompt_count, .max_tokens = ts->max_tokens,
           .stops = ts->stops, .stop_count = ts->stop_count,
           .sampling = ts->has_sampling ? &ts->sampling : NULL, .copies = e->copier.gram != 0,
           .start = now(), .gpu_base = ts->decode_gpu_s};
  if (j.sampling && qs_restore(&e->sampler, e->g.c.vocab, j.sampling, ts->sampler_rng,
                               ts->ids, ts->prompt_count, ts->generated))
    return EFAIL(e, "cannot restore the sampler");
  e->failed = 1;
  e->reusing = q->reuse && ts->reuse;
  q35_park_clear_live(&e->park);
  q35_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
  if (e->reusing)
    q35_park_adopt(&e->park, ts->ids, ts->prompt_count + ts->generated);
  e->pos = ts->pos;
  memcpy(e->history, ts->ids, ((size_t)ts->prompt_count + ts->generated) * sizeof *ts->ids);
  e->copier.misses = ts->copy_misses;
  e->copier.pause = ts->copy_pause;
  memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
  memcpy(r->copy, ts->stats_copy, sizeof r->copy);
  r->first_id_s = ts->first_id_s;
  if (decode(e, &j, ts))
    return -1;
  e->failed = 0;
  return 0;
}

// ---- Lifecycle --------------------------------------------------------------

static void decoder_close(qd_adapter *a) {
  decoder *e = (decoder *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  qd_copy_free(&e->copier);
  q35_park_free(&e->park);
  if (e->opened)
    stage_close();
  qd_weights_free(e->weights);
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->history);
  free(e->ops);
  free(e->chunk_s);
  free(e);
}

static int prewarm_matrix(const qd_decoder_matrix *m) {
  const char *const *kernels = m->format.bits ? qd_affine_kernels(m->format) : NULL;
  return kernels ? stage_compile_pipelines(kernels, QD_AFFINE_KERNELS) : 0;
}

// The kernels that a one-row step or the largest verify block names.
static int prewarm_step(decoder *e, uint32_t rows, qd_decoder_output output) {
  static const char *names[QD_DECODER_MAX_OPS];
  uint32_t count;
  if (qd_decoder_graph_build(&e->g, 0, rows, output, e->ops, QD_DECODER_MAX_OPS, &count))
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    names[i] = e->ops[i].kernel;
  return stage_compile_pipelines(names, count);
}

static int prewarm(decoder *e) {
  uint32_t n[3];
  const char *const *sets[] = {qd_decoder_kernels(&n[0]), q35_ops_kernels(&n[1]),
                               q35_prefill_kernels(&n[2])};
  double t = now();
  int status = prewarm_matrix(&e->g.head) || prewarm_step(e, 1, QD_DECODER_LAST) ||
               (e->copier.gram && e->options.chunk >= QD_DECODER_VERIFY_ROWS &&
                prewarm_step(e, QD_DECODER_VERIFY_ROWS, QD_DECODER_VERIFY));
  for (int i = 0; !status && i < 3; ++i)
    status = stage_compile_pipelines(sets[i], n[i]);
  for (uint32_t i = 0; !status && i < e->g.c.layers; ++i) {
    const qd_decoder_layer *l = &e->g.layer[i];
    const qd_decoder_matrix *all[] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->up, &l->down};
    for (size_t k = 0; !status && k < sizeof all / sizeof *all; ++k)
      status = prewarm_matrix(all[k]);
  }
  if (status)
    return EFAIL(e, "cannot compile the pipelines");
  if (stage_warm_residency() < 0)
    return EFAIL(e, "cannot make the weights resident");
  e->prewarm_s = now() - t;
  return 0;
}

static int check_options(decoder *e) {
  const qd_engine_options *o = &e->options;
  const char *name = e->family->display_name;
  if (o->depth || o->vocab_limit || (o->dflash_dir && *o->dflash_dir) ||
      (o->copy_gram && !o->batch_verify) || o->copy_gram > 64 ||
      o->copy_limit > QD_ENGINE_COPY_LIMIT || (!o->copy_gram && o->copy_limit))
    return EFAIL(e, "%s drafts with --copy-drafts only (use --mtp 0)", name);
  if (o->kv_cache_q4)
    return EFAIL(e, "%s requires --kv-cache bf16", name);
  if ((o->prefix_dir && *o->prefix_dir) || o->prefix_bytes)
    return EFAIL(e, "%s has no disk prefix reuse", name);
  return 0;
}

static int open_engine(decoder *e, const char *directory, const char *metallib) {
  qd_decoder_graph *g = &e->g;
  const qd_engine_options *o = &e->options;
  e->family = qd_family(qd_detect_arch(directory, g->error, sizeof g->error));
  if (!e->family || check_options(e) ||
      qd_decoder_config_load(directory, &g->c, g->error, sizeof g->error))
    return -1;
  qd_checkpoint *ck = qd_checkpoint_open(directory, g->error, sizeof g->error);
  if (!ck)
    return -1;
  int status = qd_decoder_check_tensors(&g->c, ck, g->error, sizeof g->error);
  qd_checkpoint_close(ck);
  if (status)
    return -1;
  uint32_t limit = g->c.max_positions < QD_POSITION_LIMIT ? g->c.max_positions : QD_POSITION_LIMIT;
  if (!e->options.capacity)
    e->options.capacity = limit < 32768u ? limit : 32768u;
  if (e->options.capacity > limit)
    return EFAIL(e, "capacity %u exceeds %u positions", e->options.capacity, limit);
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 2048;
  if (e->options.chunk > e->options.capacity)
    e->options.chunk = e->options.capacity;
  g->capacity = e->options.capacity;
  g->scratch.create = scratch_buffer;
  g->scratch.lowest_handle = 1;
  g->scratch.limit = o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->copier.gram = o->copy_gram;
  e->copier.limit = o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
  if (qd_graph_cache_init(&e->cache, o->variant_limit ? o->variant_limit : VARIANTS))
    return EFAIL(e, "out of memory");
  if (qd_decoder_register())
    return EFAIL(e, "cannot register the kernels");
  if (stage_open(metallib))
    return EFAIL(e, "%s", stage_open_error());
  e->opened = 1;
  double t = now();
  e->weights = (g->c.copied ? qd_weights_bind_typed : qd_weights_bind)(directory, QD_BACKBONE,
                                                                       g->error, sizeof g->error);
  if (!e->weights || bind_roles(e) || alloc_state(e))
    return -1;
  // Limit the automatic pair to the two measured dense shapes. No timing
  // or calibration runs on a request. Other configurations stay opt-in.
  const qd_decoder_config *c = &g->c;
  bool measured = (c->hidden == 1024 && c->vocab == 151936 && c->layers == 28 &&
                   c->heads == 16 && c->head_dim == 128 && c->qk_norm && !c->f16) ||
                  (c->hidden == 2048 && c->vocab == 128256 && c->layers == 16 &&
                   c->heads == 32 && c->head_dim == 64 && !c->qk_norm && c->f16);
  qd_hardware hw;
  g->paired_step = measured && c->steps && c->kv_heads == 8 && c->tied && !c->latent &&
                   !c->experts && g->head.format.bits == 4 && g->head.format.group == 64 &&
                   !qd_hardware_probe(&hw) && !hw.simulated && !strcmp(hw.gpu, "Apple M5 Max") &&
                   hw.os_major == 27 && hw.os_minor == 3;
  e->bind_s = now() - t;
  return qd_decoder_graph_prime(g, e->options.chunk, e->copier.gram ? QD_DECODER_VERIFY_ROWS : 0,
                                e->ops, QD_DECODER_MAX_OPS) ||
         (o->prewarm && prewarm(e));
}

static qd_adapter *decoder_open(const char *directory, const char *metallib,
                             const qd_engine_options *options, char *error, size_t size) {
  decoder *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (open_engine(e, directory, metallib)) {
    fail(error, size, "%s", e->g.error);
    decoder_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t decoder_capacity(const qd_adapter *a) {
  return ((const decoder *)a)->options.capacity;
}
static double decoder_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *decoder_error(const qd_adapter *a) { return ((const decoder *)a)->g.error; }
static const char *decoder_draft_mode(const qd_adapter *a) {
  const decoder *e = (const decoder *)a;
  return e->copier.gram ? "copy" : "plain";
}
static const uint16_t *decoder_logits(const qd_adapter *a, uint32_t *count) {
  const decoder *e = (const decoder *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t decoder_layers(const qd_adapter *a) { return ((const decoder *)a)->g.c.layers; }
static uint32_t decoder_shed(qd_adapter *a, int level, uint64_t *freed) {
  return q35_park_shed(&((decoder *)a)->park, level, freed);
}

const qd_adapter_ops qd_decoder_adapter_ops = {
    .name = "decoder", // the family is known once a checkpoint is open
    .open = decoder_open,
    .close = decoder_close,
    .generate = decoder_generate,
    .stream = decoder_stream,
    .capacity = decoder_capacity,
    .warm = decoder_warm,
    .error = decoder_error,
    .draft_mode = decoder_draft_mode,
    .logits = decoder_logits,
    .logical_layers = decoder_layers,
    .shed_parked = decoder_shed,
};
