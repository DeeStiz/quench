// The shared decoder's graph for Qwen3 dense and MoE, Llama 3.2, GLM-4.7-Flash and GPT-OSS:
// what a step records and whether a primed pool holds every later step (no GPU).
#include "../src/decoder_graph.h"
#include "../src/gguf.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CAPACITY = 4096, CHUNK = 512, VERIFY = 8 };

static int counter(void *context, uint64_t bytes) {
  (void)bytes;
  return (int)(*(uint32_t *)context)++;
}

static uint32_t take(uint32_t *next) { return (*next)++; }

static uint8_t table; // type of the scales and biases

static qd_decoder_matrix matrix(uint32_t *next) {
  uint32_t first = *next;
  *next += 3;
  return (qd_decoder_matrix){.weight = first, .scales = first + 1, .biases = first + 2,
                             .format = {.bits = 4, .table = table, .group = 64}};
}

static uint32_t count_ops(const qd_op *ops, uint32_t n, const char *kernel) {
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i)
    found += !strcmp(ops[i].kernel, kernel);
  return found;
}

// The barrier planner accepts a kernel without a signature, but the library
// has none for a misspelled one.
static void known(const char *kernel) {
  if (qd_lookup(kernel))
    return;
  fprintf(stderr, "no kernel is called %s\n", kernel);
  exit(1);
}

// Qwen3-30B-A3B Q2_K has a BF16 router after loading and Q3_K down projections.
static void check_packed_experts(qd_decoder_graph *f, qd_op *ops, uint8_t *plan) {
  for (uint32_t i = 0; i < f->c.layers; ++i) {
    qd_expert_layer *l = &f->layer[i].experts;
    l->router = (qd_matrix){.weight = l->router.weight};
    qd_matrix *bank[] = {&l->gate, &l->up, &l->down};
    for (int j = 0; j < 3; ++j) {
      bank[j]->bits = QD_TYPE_GGML + (j == 2 ? QG_TYPE_Q3_K : QG_TYPE_Q2_K);
      bank[j]->scales = bank[j]->biases = bank[j]->weight;
    }
  }
  const uint32_t sizes[] = {1, VERIFY, CHUNK};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    uint32_t rows = sizes[i], n;
    qd_decoder_output output = rows == VERIFY ? QD_DECODER_VERIFY : QD_DECODER_LAST;
    assert(!qd_decoder_graph_build(f, 0, rows, output, ops, QD_DECODER_MAX_OPS, &n));
    const char *glu = rows == CHUNK ? "affine_staged_q2_k_glu_dual32" : "expert_glu_q2_k";
    const char *down = rows == CHUNK ? "affine_staged_q3_k" : "expert_down_q3_k";
    assert(count_ops(ops, n, glu) == f->c.layers);
    assert(count_ops(ops, n, down) == f->c.layers);
    assert(count_ops(ops, n, "expert_route_softmax") == f->c.layers);
    assert(!qd_plan_ops(ops, n, plan));
    for (uint32_t j = 0; j < n; ++j)
      known(ops[j].kernel);
  }
}

static void check(uint32_t hidden, uint32_t inter, uint32_t heads, uint32_t kv_heads,
                  uint32_t head_dim, uint32_t layers, bool qk_norm, bool tied, bool steps, bool moe) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  f->c = (qd_decoder_config){.hidden = hidden, .inter = inter, .vocab = 151936, .layers = layers,
                             .heads = heads, .kv_heads = kv_heads, .head_dim = head_dim,
                             .max_positions = 40960, .eps = 1e-6f, .rope = {.theta = 1e6f},
                             .qk_norm = qk_norm, .tied = tied, .steps = steps,
                             .f16 = table == QD_TYPE_F16};
  if (moe) {
    f->c.experts = 128;
    f->c.top_k = 8;
    f->c.expert_inter = 768;
    f->c.expert_scale = 1.0f;
    f->c.softmax = true;
  }
  f->paired_step = hidden <= 2048 && !moe;
  f->capacity = CAPACITY;
  uint32_t next = 1;
  f->embed = f->head = matrix(&next);
  if (!tied)
    f->head = matrix(&next);
  uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                        &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
  for (size_t i = 0; i < sizeof single / sizeof *single; ++i)
    *single[i] = take(&next);
  for (uint32_t i = 0; i < layers; ++i) {
    f->layer[i] = (qd_decoder_layer){
        .attention_norm = take(&next), .mlp_norm = take(&next), .q = matrix(&next), .k = matrix(&next), .v = matrix(&next),
        .o = matrix(&next), .gate = matrix(&next), .up = matrix(&next), .down = matrix(&next),
        .q_norm = qk_norm ? take(&next) : 0, .k_norm = qk_norm ? take(&next) : 0, .k_cache = take(&next),
        .v_cache = take(&next)};
    if (moe) {
      qd_decoder_layer *l = &f->layer[i];
      l->experts = (qd_expert_layer){.router = qd_decoder_shared_matrix(matrix(&next)),
                                     .gate = qd_decoder_shared_matrix(l->gate),
                                     .up = qd_decoder_shared_matrix(l->up),
                                     .down = qd_decoder_shared_matrix(l->down)};
      l->gate = l->up = l->down = (qd_decoder_matrix){0};
    }
  }
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  uint64_t bytes = f->scratch.bytes;
  uint32_t starts[] = {0, 1, 700, CAPACITY - CHUNK}, n;
  for (size_t s = 0; s < sizeof starts / sizeof *starts; ++s)
    for (uint32_t rows = 1; rows <= CHUNK; rows += rows < 20 ? 1 : 41)
      for (int output = QD_DECODER_STATE; output <= QD_DECODER_VERIFY; ++output) {
        if (output == QD_DECODER_VERIFY && rows > VERIFY)
          continue;
        assert(!qd_decoder_graph_build(f, starts[s], rows, output, ops, QD_DECODER_MAX_OPS, &n));
        bool state = output == QD_DECODER_STATE;
        bool step = steps && (output == QD_DECODER_VERIFY || (rows == 1 && !state));
        const char *suffix = output != QD_DECODER_VERIFY ? ""
                             : table == QD_TYPE_F16 || rows > 4 ? "_rows"
                             : rows <= 2 ? "_rows2" : "_rows4";
        char project[64], glu[64], residual[64], head[64], *names[] = {project, glu, residual, head};
        const char *kinds[] = {"project", "glu", "residual", "head"};
        for (int i = 0; i < 4; ++i)
          snprintf(names[i], 64, "q35_step_%s_q4%s%s", kinds[i], table == QD_TYPE_F16 ? "_f16" : "",
                   suffix);
        uint32_t routed = moe ? layers - state : 0;
        assert(count_ops(ops, n, "expert_route_softmax") == routed);
        assert(!count_ops(ops, n, "expert_route"));
        assert(count_ops(ops, n, "expert_plan") == (step ? 0 : routed));
        assert(count_ops(ops, n, "expert_combine") == (step ? 0 : routed));
        assert(count_ops(ops, n, "expert_glu_q4") == (step ? routed : 0));
        assert(count_ops(ops, n, project) == (step ? 3 * layers + routed + !f->paired_step : 0));
        assert(count_ops(ops, n, head) == (step && f->paired_step ? 1 : 0));
        assert(count_ops(ops, n, glu) == (step ? layers - routed : 0));
        assert(count_ops(ops, n, residual) == (step ? 2 * layers - routed : 0));
        bool fused = step && f->paired_step;
        assert(count_ops(ops, n, "q35_step_inverse") == (fused ? 1 : 0));
        assert(count_ops(ops, n, "mg15_kv_append") == (fused ? 0 : layers));
        assert(count_ops(ops, n, "decoder_kv_heads") == (fused ? layers : 0));
        assert(count_ops(ops, n, "decoder_heads") == (fused ? layers : 2 * layers - state));
        assert(count_ops(ops, n, "decoder_residual_norm") == (step ? 0 : 2 * (layers - state)));
        bool narrow = head_dim == 64;
        assert(count_ops(ops, n, narrow ? "decoder_prefill_64" : "mg15_prefill_global") ==
               (rows >= 16 ? layers - state : 0));
        assert(count_ops(ops, n, narrow ? "decoder_merge_64" : "mg15_attn_merge") ==
               (rows < 16 ? layers - state : 0));
        assert(count_ops(ops, n, table == QD_TYPE_F16 ? "affine_staged_rows_q4_swiglu_f16"
                                                    : "affine_staged_rows_q4_swiglu") ==
               (rows > 16 ? layers - state - routed : 0));
        assert(!count_ops(ops, n, "q35_argmax") == (output != QD_DECODER_LAST));
        assert(count_ops(ops, n, "vocab_argmax_rows_p2") == (output == QD_DECODER_VERIFY));
        assert(!qd_plan_ops(ops, n, plan));
        for (uint32_t i = 0; i < n; ++i)
          known(ops[i].kernel);
        // Every norm is the one its place asks for, the last one the model's.
        for (uint32_t i = 0; i < n; ++i)
          if (!strcmp(ops[i].kernel, "decoder_heads") || !strcmp(ops[i].kernel, "decoder_kv_heads"))
            assert(ops[i].params[3] == qk_norm && ops[i].buffers[2] == f->frequencies);
      }
  if (moe)
    check_packed_experts(f, ops, plan);
  assert(f->scratch.bytes == bytes); // the primed pool holds every shape
  assert(qd_decoder_graph_build(f, CAPACITY, 1, QD_DECODER_LAST, ops, QD_DECODER_MAX_OPS, &n));
  assert(strstr(f->error, "position 4096 of 4096"));
  assert(qd_decoder_graph_build(f, 0, QD_DECODER_VERIFY_ROWS + 1, QD_DECODER_VERIFY, ops,
                                QD_DECODER_MAX_OPS, &n));
  assert(qd_decoder_graph_build(f, 0, 1, QD_DECODER_LAST, ops, 40, &n)); // too few ops
  if (!steps && hidden == 4096 && qk_norm && !moe) {
    f->c.lastkv = true;
    f->deep_k = take(&next);
    f->deep_v = take(&next);
    for (uint32_t i = 0; i < layers; ++i) {
      qd_decoder_layer *l = &f->layer[i];
      l->ring_k = take(&next);
      l->ring_v = take(&next);
      l->alpha = take(&next);
      l->scale = take(&next);
      l->k_cache = f->layer[0].k_cache;
      l->v_cache = f->layer[0].v_cache;
    }
    assert(qd_decoder_graph_build(f, 1023, 2, QD_DECODER_LAST, ops, QD_DECODER_MAX_OPS, &n));
    assert(qd_decoder_graph_build(f, 1024, 1, QD_DECODER_VERIFY, ops, QD_DECODER_MAX_OPS, &n));
    for (uint32_t pos = 1023; pos <= 2049; ++pos) {
      if (pos > 1025 && pos < 2047)
        continue;
      assert(!qd_decoder_graph_build(f, pos, 1, QD_DECODER_LAST, ops, QD_DECODER_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan));
      assert(count_ops(ops, n, "decoder_lastkv") == layers);
      assert(count_ops(ops, n, "mg15_kv_append") == layers + 1);
      for (uint32_t i = 0; i < n; ++i) {
        if (!strcmp(ops[i].kernel, "decoder_heads"))
          assert(ops[i].params[3] == 2);
        if (!strcmp(ops[i].kernel, "decoder_lastkv")) {
          assert(ops[i].params[0] == pos / 1024 * 1024);
          assert(ops[i].buffers[0] == f->deep_k && ops[i].buffers[1] == f->deep_v);
        }
      }
    }
  }
  qd_scratch_free(&f->scratch);
  free(f);
}

static qd_matrix shared(uint32_t *next, uint8_t bits) {
  qd_decoder_matrix w = matrix(next);
  w.format.bits = bits;
  return qd_decoder_shared_matrix(w);
}

static qd_decoder_matrix q8(uint32_t *next) {
  qd_decoder_matrix w = matrix(next);
  w.format.bits = 8;
  return w;
}

// One sliding/full pair at GPT-OSS 20B widths. A cache-only final layer
// must still write both biased KV projections, without reading a query.
static void check_gpt_oss(void) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  f->c = (qd_decoder_config){.hidden = 2880, .inter = 2880, .vocab = 201088, .layers = 2,
                             .heads = 64, .kv_heads = 8, .head_dim = 64, .eps = 1e-5f,
                             .rope = {.type = QD_ROPE_YARN, .attention_factor = 1.3465736f},
                             .experts = 32, .top_k = 4, .expert_inter = 2880, .expert_scale = 1,
                             .sliding_window = 128, .mxfp4 = true, .steps = true, .softmax = true};
  f->capacity = CAPACITY;
  uint32_t next = 1;
  f->embed = q8(&next);
  f->head = q8(&next);
  uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                        &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
  for (size_t i = 0; i < sizeof single / sizeof *single; ++i)
    *single[i] = take(&next);
  for (uint32_t i = 0; i < f->c.layers; ++i) {
    qd_decoder_layer *l = &f->layer[i];
    *l = (qd_decoder_layer){.attention_norm = take(&next), .mlp_norm = take(&next),
                            .q = q8(&next), .k = q8(&next), .v = q8(&next), .o = q8(&next),
                            .q_bias = take(&next), .k_bias = take(&next), .v_bias = take(&next),
                            .o_bias = take(&next), .sinks = take(&next),
                            .k_cache = take(&next), .v_cache = take(&next)};
    l->experts = (qd_expert_layer){.router = shared(&next, 8), .bias = take(&next),
                                   .gate = shared(&next, 4), .up = shared(&next, 4),
                                   .down = shared(&next, 4)};
    l->experts.gate.group = l->experts.up.group = l->experts.down.group = 32;
  }
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  uint64_t bytes = f->scratch.bytes;
  const uint32_t sizes[] = {1, VERIFY, 15, 16, 33, CHUNK};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    uint32_t rows = sizes[i], n;
    bool state = rows == 33, step = rows == 1 || rows == VERIFY;
    qd_decoder_output output = state ? QD_DECODER_STATE
                               : rows == VERIFY ? QD_DECODER_VERIFY : QD_DECODER_LAST;
    assert(!qd_decoder_graph_build(f, 300, rows, output, ops, QD_DECODER_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    const char *attn = rows >= 16 ? "decoder_prefill_64_sinks" : "decoder_spans_64_sinks";
    assert(!count_ops(ops, n, "decoder_heads") && !count_ops(ops, n, "mg15_kv_append"));
    assert(count_ops(ops, n, "decoder_biased_heads") == 2);
    assert(count_ops(ops, n, attn) == 2u - state);
    assert(count_ops(ops, n, step ? "expert_glu_mxfp4" : "expert_glu_mxfp4_mm") == 2u - state);
    uint32_t layer = 0, updates = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const qd_op *op = &ops[j];
      known(op->kernel);
      if (!strcmp(op->kernel, "decoder_biased_heads")) {
        const qd_decoder_layer *l = &f->layer[layer];
        assert(op->params[0] == 300 && op->params[1] == (state && layer ? 0u : 64u));
        assert(op->buffers[3] == l->q_bias && op->buffers[4] == l->k_bias &&
               op->buffers[5] == l->v_bias && op->buffers[6] == f->frequencies);
        assert(op->buffers[8] == l->k_cache && op->buffers[9] == l->v_cache);
      } else if (!strcmp(op->kernel, attn)) {
        assert(op->buffers[3] == f->layer[layer].sinks);
        assert(op->params[4] == (layer ? 0 : 128));
        if (rows < 16)
          assert(layer ? op->groups[1] > 1 : op->groups[1] == 1);
        ++layer;
      } else if (!strcmp(op->kernel, "q35_bias_add") && op->buffers[1] == f->layer[layer - 1].o_bias) {
        assert(op->params[4] == (step ? 3u : 1u));
        ++updates;
      }
    }
    assert(updates == 2u - state && f->scratch.bytes == bytes);
  }
  qd_scratch_free(&f->scratch);
  // A single prompt row can be a nonfinal chunk or the prefix before a
  // split. Its four expert slots may need four 16-row tiles, even at chunk=1.
  for (uint32_t chunk = 1; chunk <= 2; ++chunk) {
    f->scratch = (qd_scratch_pool){.create = counter, .context = &next, .lowest_handle = 1};
    assert(!qd_decoder_graph_prime(f, chunk, 0, ops, QD_DECODER_MAX_OPS));
    bytes = f->scratch.bytes;
    uint32_t n;
    assert(!qd_decoder_graph_build(f, CAPACITY - 2, 1, QD_DECODER_STATE, ops, QD_DECODER_MAX_OPS, &n));
    assert(count_ops(ops, n, "expert_glu_mxfp4_mm") == 1);
    assert(!qd_decoder_graph_build(f, CAPACITY - 1, 1, QD_DECODER_LAST, ops, QD_DECODER_MAX_OPS, &n));
    assert(count_ops(ops, n, "expert_glu_mxfp4") == 2);
    assert(f->scratch.bytes == bytes);
    qd_scratch_free(&f->scratch);
  }
  // GPT-OSS-120B (36 layers, 128 experts, g32 8-bit projections) with SSD expert cuts.
  qd_decoder_graph *g = calloc(1, sizeof *g);
  assert(g);
  g->c = f->c;
  g->c.layers = 36;
  g->c.experts = 128;
  g->split = true;
  g->capacity = CAPACITY;
  uint32_t next120 = 1;
  g->embed = q8(&next120);
  g->embed.format.group = 32;
  g->head = q8(&next120);
  g->head.format.group = 32;
  uint32_t *single120[] = {&g->norm, &g->frequencies, &g->io_ids, &g->dummy, &g->logits, &g->pairs,
                           &g->token, &g->row_values, &g->row_ids, &g->row_tokens};
  for (size_t i = 0; i < sizeof single120 / sizeof *single120; ++i)
    *single120[i] = take(&next120);
  for (uint32_t i = 0; i < g->c.layers; ++i) {
    qd_decoder_layer *l = &g->layer[i];
    *l = (qd_decoder_layer){.attention_norm = take(&next120), .mlp_norm = take(&next120),
                            .q = q8(&next120), .k = q8(&next120), .v = q8(&next120), .o = q8(&next120),
                            .q_bias = take(&next120), .k_bias = take(&next120), .v_bias = take(&next120),
                            .o_bias = take(&next120), .sinks = take(&next120),
                            .k_cache = take(&next120), .v_cache = take(&next120)};
    l->q.format.group = l->k.format.group = l->v.format.group = l->o.format.group = 32;
    l->experts = (qd_expert_layer){.router = shared(&next120, 8), .bias = take(&next120),
                                   .gate = shared(&next120, 4), .up = shared(&next120, 4),
                                   .down = shared(&next120, 4)};
    l->experts.gate.group = l->experts.up.group = l->experts.down.group = 32;
  }
  g->scratch.create = counter;
  g->scratch.context = &next120;
  g->scratch.lowest_handle = 1;
  assert(!qd_decoder_graph_prime(g, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  uint64_t bytes120 = g->scratch.bytes;
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    uint32_t rows = sizes[i], n;
    bool state = rows == 33, step = rows == 1 || rows == VERIFY;
    qd_decoder_output output = state ? QD_DECODER_STATE
                               : rows == VERIFY ? QD_DECODER_VERIFY : QD_DECODER_LAST;
    assert(!qd_decoder_graph_build(g, 300, rows, output, ops, QD_DECODER_MAX_OPS, &n));
    assert(g->scratch.bytes == bytes120);
    assert(g->step_mode == step);
    assert(g->cut_count == g->c.layers - state);
    assert(step ? g->expert_ids != 0 : (g->expert_owner != 0 && g->expert_runs != 0));
    uint32_t from = 0;
    for (uint32_t c = 0; c <= g->cut_count; ++c) {
      uint32_t end = c < g->cut_count ? g->cuts[c] : n;
      assert(end > from && end <= n);
      if (c < g->cut_count) {
        assert(g->cut_layer[c] == c);
        assert(!strcmp(ops[end - 1].kernel, step ? "expert_route_softmax" : "expert_plan"));
      }
      assert(!qd_plan_ops(ops + from, end - from, plan));
      from = end;
    }
    for (uint32_t j = 0; j < n; ++j)
      known(ops[j].kernel);
  }
  qd_scratch_free(&g->scratch);
  free(g);
  free(f);
}

// A long chunk computes every head's keys and values once, some heads at a time,
// and attends with each before the next ones replace them. Returns the batches.
static uint32_t check_expanded(const qd_op *ops, uint32_t n, uint32_t heads, uint32_t start,
                               uint32_t rows) {
  uint32_t next = 0, batches = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (strcmp(ops[i].kernel, "latent_expand"))
      continue;
    const qd_op *a = &ops[i], *b = &ops[i + 1];
    assert(i + 1 < n && !strcmp(b->kernel, "q35_attention_prefill"));
    assert(a->params[0] == next && b->params[7] == next && a->groups[0] == b->groups[0]);
    assert(a->params[1] == start + rows && b->params[2] == start + rows);
    assert(a->buffers[3] == b->buffers[1] && a->buffers[4] == b->buffers[2]);
    next = (next + a->groups[0]) % heads;
    ++batches;
  }
  assert(!next);
  return batches;
}

// Latent attention in every layer, and experts after the dense ones.
static void check_glm(uint32_t layers, uint32_t dense, bool with_shared, uint8_t bits) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  table = QD_TYPE_BF16;
  f->c = (qd_decoder_config){.hidden = 2048, .inter = 10240, .vocab = 154880, .layers = layers,
                             .heads = 20, .kv_heads = 1, .head_dim = 256, .max_positions = 202752,
                             .eps = 1e-5f, .rope = {.theta = 1e6f}, .latent = true, .q_rank = 768,
                             .experts = 64, .top_k = 4, .expert_inter = 1536,
                             .shared_inter = with_shared ? 1536 : 0, .dense_layers = dense,
                             .expert_scale = 1.8f, .steps = true};
  f->capacity = CAPACITY;
  uint32_t next = 1, n;
  f->embed = matrix(&next);
  f->head = matrix(&next);
  uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                        &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
  for (size_t i = 0; i < sizeof single / sizeof *single; ++i)
    *single[i] = take(&next);
  for (uint32_t i = 0; i < layers; ++i) {
    qd_decoder_layer *l = &f->layer[i];
    *l = (qd_decoder_layer){.attention_norm = take(&next), .mlp_norm = take(&next),
                            .o = matrix(&next), .gate = matrix(&next), .up = matrix(&next),
                            .down = matrix(&next)};
    l->latent = (qd_latent_layer){shared(&next, bits), shared(&next, bits), shared(&next, bits),
                                  shared(&next, bits), shared(&next, bits), take(&next),
                                  take(&next),         take(&next)};
    l->experts = (qd_expert_layer){{.weight = take(&next)}, take(&next), shared(&next, bits),
                                   shared(&next, bits), shared(&next, bits), {0}};
  }
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  if (qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS)) {
    fprintf(stderr, "GLM: %s\n", f->error);
    exit(1);
  }
  uint64_t bytes = f->scratch.bytes;
  uint32_t starts[] = {0, 1, 700, CAPACITY - CHUNK}, moe = layers - dense;
  char glu[64], heads[64];
  snprintf(glu, sizeof glu, "expert_glu_q%u", bits);
  snprintf(heads, sizeof heads, "latent_heads_q%u", bits);
  for (size_t s = 0; s < sizeof starts / sizeof *starts; ++s)
    for (uint32_t rows = 1; rows <= CHUNK; rows += rows < 20 ? 1 : 41)
      for (int output = QD_DECODER_STATE; output <= QD_DECODER_VERIFY; ++output) {
        if (output == QD_DECODER_VERIFY && rows > VERIFY)
          continue;
        if (qd_decoder_graph_build(f, starts[s], rows, output, ops, QD_DECODER_MAX_OPS, &n)) {
          fprintf(stderr, "GLM at %u, %u rows: %s\n", starts[s], rows, f->error);
          exit(1);
        }
        for (uint32_t i = 0; i < n; ++i)
          known(ops[i].kernel);
        bool state = output == QD_DECODER_STATE;
        bool step = output == QD_DECODER_VERIFY || (rows == 1 && !state);
        assert(count_ops(ops, n, "latent_append") == layers);
        bool expand = !step && rows >= QD_LATENT_EXPAND_ROWS;
        assert(count_ops(ops, n, "latent_prefill") == (step || expand ? 0 : layers - state));
        assert(check_expanded(ops, n, f->c.heads, starts[s], rows) ==
               (expand ? layers - state : 0));
        assert(count_ops(ops, n, "latent_merge") == (step ? layers : 0));
        assert(count_ops(ops, n, "expert_plan") == (step ? 0 : moe - (state && moe)));
        assert(count_ops(ops, n, "expert_route") == moe - (state && moe));
        assert(!count_ops(ops, n, "expert_route_softmax"));
        assert(count_ops(ops, n, glu) == (step ? moe : 0));
        assert(count_ops(ops, n, heads) >= (step ? layers : 0));
        assert(!qd_plan_ops(ops, n, plan));
      }
  assert(f->scratch.bytes == bytes); // the primed pool holds every shape
  // A long context takes the heads in batches, and scratch stays far below the
  // 20 KiB per position that all keys and values would need.
  qd_scratch_free(&f->scratch);
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  f->capacity = 131072;
  assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  assert(f->scratch.bytes < 1024ull << 20);
  bytes = f->scratch.bytes;
  const uint32_t ends[][2] = {{16384, 1}, {32768, 2}, {131072, 5}};
  for (size_t i = 0; i < sizeof ends / sizeof *ends; ++i) {
    assert(!qd_decoder_graph_build(f, ends[i][0] - CHUNK, CHUNK, QD_DECODER_LAST, ops,
                                   QD_DECODER_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    uint32_t batches = check_expanded(ops, n, f->c.heads, ends[i][0] - CHUNK, CHUNK);
    if (batches != ends[i][1] * layers) {
      fprintf(stderr, "%u keys: %u batches in %u layers\n", ends[i][0], batches, layers);
      exit(1);
    }
  }
  assert(f->scratch.bytes == bytes);
  assert(qd_decoder_cache_bytes(&f->c, 100) == 100 * 576 * 2 && qd_decoder_caches(&f->c) == 1);
  qd_scratch_free(&f->scratch);
  free(f);
}

// Mistral Small 4 119B: 256-latent MLA (plain 64, value 128), BF16 unpacked
// embed/unembed from kv_b_proj, YaRN + Llama 4 scaling, 128 softmax experts
// with 1 shared expert, and SSD expert cuts.
static void check_mistral4(void) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  table = QD_TYPE_BF16;
  f->c = (qd_decoder_config){
      .hidden = 4096, .inter = 12288, .vocab = 131072, .layers = 36, .heads = 32, .kv_heads = 1,
      .head_dim = 128, .max_positions = 1048576, .eps = 1e-6f,
      .rope = {.type = QD_ROPE_YARN, .theta = 10000.0f, .factor = 128.0f,
               .original_positions = 8192, .beta_fast = 32.0f, .beta_slow = 1.0f,
               .attention_factor = 1.0f, .mscale_all_dim = 1.0f, .llama4_beta = 0.1f},
      .latent = true, .latent_dim = 256, .latent_plain = 64, .latent_value = 128,
      .kv_b_proj = true, .prefixed = true, .q_rank = 1024, .experts = 128, .top_k = 4,
      .expert_inter = 2048, .shared_inter = 2048, .dense_layers = 0, .expert_scale = 1.0f,
      .softmax = true, .steps = true};
  f->split = true;
  f->capacity = CAPACITY;
  uint32_t next = 1, n;
  f->embed = matrix(&next);
  f->head = matrix(&next);
  uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                        &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
  for (size_t i = 0; i < sizeof single / sizeof *single; ++i)
    *single[i] = take(&next);
  for (uint32_t i = 0; i < f->c.layers; ++i) {
    qd_decoder_layer *l = &f->layer[i];
    *l = (qd_decoder_layer){.attention_norm = take(&next), .mlp_norm = take(&next),
                            .o = matrix(&next), .gate = matrix(&next), .up = matrix(&next),
                            .down = matrix(&next)};
    l->latent = (qd_latent_layer){
        .q_down = shared(&next, 4), .q_up = shared(&next, 4), .kv_down = shared(&next, 4),
        .embed = {.weight = take(&next)}, .unembed = {.weight = take(&next)},
        .q_norm = take(&next), .kv_norm = take(&next), .cache = take(&next)};
    l->experts = (qd_expert_layer){.router = shared(&next, 8), .gate = shared(&next, 4),
                                   .up = shared(&next, 4), .down = shared(&next, 4)};
  }
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  uint64_t bytes = f->scratch.bytes;
  assert(qd_decoder_cache_bytes(&f->c, 100) == 100 * 320 * 2 && qd_decoder_caches(&f->c) == 1);
  const uint32_t sizes[] = {1, VERIFY, 16, 200, CHUNK};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    uint32_t rows = sizes[i];
    bool step = rows == 1 || rows == VERIFY;
    qd_decoder_output output = rows == VERIFY ? QD_DECODER_VERIFY : QD_DECODER_LAST;
    assert(!qd_decoder_graph_build(f, 300, rows, output, ops, QD_DECODER_MAX_OPS, &n));
    assert(f->scratch.bytes == bytes);
    assert(f->cut_count == f->c.layers && f->step_mode == step);
    assert(count_ops(ops, n, "latent_append_256") == f->c.layers);
    assert(count_ops(ops, n, "latent_query_256") == f->c.layers);
    assert(count_ops(ops, n, "latent_spans_256") == (step ? f->c.layers : 0));
    assert(count_ops(ops, n, "latent_merge_256") == (step ? f->c.layers : 0));
    assert(count_ops(ops, n, "latent_heads_bf16") == (step ? 2u * f->c.layers : 0));
    assert(count_ops(ops, n, "latent_prefill_256") == (step ? 0 : f->c.layers));
    assert(count_ops(ops, n, "latent_bank_bf16") == (step ? 0 : 2u * f->c.layers));
    assert(count_ops(ops, n, "latent_join_256") == (step ? 0 : f->c.layers));
    assert(count_ops(ops, n, "expert_route_softmax") == f->c.layers);
    uint32_t from = 0;
    for (uint32_t c = 0; c <= f->cut_count; ++c) {
      uint32_t end = c < f->cut_count ? f->cuts[c] : n;
      assert(end > from && end <= n);
      assert(!qd_plan_ops(ops + from, end - from, plan));
      from = end;
    }
    for (uint32_t j = 0; j < n; ++j)
      known(ops[j].kernel);
  }
  qd_scratch_free(&f->scratch);
  free(f);
}

// Run a mixed EXL3 graph at the layer limit, including the separate head.
// The memory planner primes the same buffers without binding any matrices.
static void check_exl3(bool moe) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  f->c = (qd_decoder_config){.hidden = 1024, .inter = 3072, .vocab = 151936,
                             .layers = QD_DECODER_MAX_LAYERS, .heads = 16, .kv_heads = 8,
                             .head_dim = 128, .eps = 1e-6f, .exl3 = true};
  if (moe) {
    f->c.hidden = 2048;
    f->c.inter = 6144;
    f->c.heads = 32;
    f->c.kv_heads = 4;
    f->c.qk_norm = f->c.softmax = true;
    f->c.experts = 128;
    f->c.top_k = 8;
    f->c.expert_inter = 768;
    f->c.expert_scale = 1.0f;
  }
  f->capacity = CAPACITY;
  uint32_t next = 32;
  f->scratch.create = counter;
  f->scratch.context = &next;
  f->scratch.lowest_handle = 1;
  assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, ops, QD_DECODER_MAX_OPS));
  uint64_t bytes = f->scratch.bytes;
  f->embed = (qd_decoder_matrix){.weight = 1, .half_weight = true};
  f->head = (qd_decoder_matrix){.weight = 2, .scales = 3, .biases = 4, .exl3_bits2 = 12};
  qd_decoder_matrix w = {.weight = 5, .scales = 6, .biases = 7, .exl3_bits2 = 5, .exl3_book = 2};
  for (uint32_t i = 0; i < f->c.layers; ++i) {
    qd_decoder_layer *l = &f->layer[i];
    *l = (qd_decoder_layer){.q = w, .k = w, .v = w, .o = w};
    if (moe)
      l->experts = (qd_expert_layer){.router = {.weight = 8, .bits = QD_EXL3_F16},
                                     .gate = {9, 10, 11, QD_EXL3_PACKED, 0},
                                     .up = {12, 13, 14, QD_EXL3_PACKED, 0},
                                     .down = {15, 16, 17, QD_EXL3_PACKED, 0},
                                     .offsets = {18, 19, 20}};
    else
      l->gate = l->up = l->down = w;
  }
  if (!moe)
    f->layer[0].up = f->embed;
  uint32_t sizes[] = {1, VERIFY, 15, 16, CHUNK};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    uint32_t count, rows = sizes[i];
    bool verify = rows == VERIFY;
    bool grouped = rows >= 16u;
    const char *dense_k = rows == 1u ? "exl3_product"
                          : rows <= 8u ? "exl3_product_r8"
                                       : "exl3_product_nax";
    const char *f16_k = rows >= 9u ? "decoder_f16_linear_nax" : "decoder_f16_linear";
    const char *exp_k = grouped ? "exl3_expert_product_grouped" : "exl3_expert_product";
    assert(!qd_decoder_graph_build(f, 0, rows, verify ? QD_DECODER_VERIFY : QD_DECODER_LAST,
                                   ops, QD_DECODER_MAX_OPS, &count));
    assert(f->scratch.bytes == bytes && f->exl3_input != f->exl3_product);
    assert(count_ops(ops, count, "decoder_f16_embed") == 1);
    uint32_t routed = moe ? f->c.layers : 0;
    assert(count_ops(ops, count, f16_k) == (moe ? routed : 1));
    uint32_t total_dense = moe ? 4 * routed + 1 : 7 * f->c.layers;
    if (rows == 1u || verify) {
      assert(count_ops(ops, count, dense_k) == total_dense);
    } else {
      assert(count_ops(ops, count, dense_k) == total_dense - 1u);
      assert(count_ops(ops, count, "exl3_product") == 1u);
    }
    assert(count_ops(ops, count, "expert_route_softmax") == routed);
    assert(count_ops(ops, count, exp_k) == 3 * routed);
    assert(count_ops(ops, count,
                     grouped ? "exl3_expert_combine_grouped" : "ink_moe_combine_slots") == routed);
    assert(count_ops(ops, count, "expert_plan") == (grouped ? routed : 0));
    assert(!qd_plan_ops(ops, count, plan));
    for (uint32_t a = 0; a < count; ++a) {
      known(ops[a].kernel);
      if (!strcmp(ops[a].kernel, exp_k)) {
        uint32_t bank = ops[a].buffers[grouped ? 4 : 3] - 18;
        assert(bank < 3 && ops[a].buffers[1] == 9 + bank * 3);
        assert(a && a + 1 < count &&
               !strcmp(ops[a - 1].kernel,
                       grouped ? "exl3_expert_input_grouped" : "exl3_expert_input") &&
               !strcmp(ops[a + 1].kernel,
                       grouped ? "exl3_expert_output_grouped" : "exl3_expert_output"));
        assert(ops[a].params[0] == (bank == 2 ? 768u : 2048u));
        assert(ops[a].params[1] == (bank == 2 ? 2048u : 768u));
        assert(ops[a - 1].params[1] == (bank != 2));
        if (!grouped)
          assert(ops[a].groups[1] == rows * 8);
        assert(plan[a] && plan[a + 1]);
      }
      if (strcmp(ops[a].kernel, "exl3_product") && strcmp(ops[a].kernel, dense_k))
        continue;
      bool head = ops[a].buffers[1] == f->head.weight;
      assert(a && a + 1 < count && !strcmp(ops[a - 1].kernel, "exl3_input") &&
             !strcmp(ops[a + 1].kernel, "exl3_output"));
      assert(plan[a] && plan[a + 1]);
      assert(ops[a].params[2] == (head ? 12u : 5u) && ops[a].params[3] == (head ? 0u : 2u));
      uint32_t eff = head && !verify ? 1u : rows;
      uint32_t expect_gy = eff <= 8u ? 1u : (eff + 63u) / 64u;
      assert(ops[a].groups[1] == expect_gy);
    }
  }
  qd_scratch_free(&f->scratch);
  free(f);
}

int main(void) {
  assert(qd_decoder_exl3_drafts(124, 7) == 2); // spans 125..127
  assert(qd_decoder_exl3_drafts(127, 7) == 0); // 128 and 129 use different splits
  assert(qd_decoder_exl3_drafts(128, 7) == 7);
  assert(qd_decoder_exl3_drafts(254, 7) == 1);
  assert(qd_decoder_exl3_drafts(4095, 7) == 7);
  assert(!qd_decoder_register() && !qd_decoder_register());
  check_exl3(false);
  check_exl3(true);
  uint32_t kernels;
  const char *const *names = qd_decoder_kernels(&kernels);
  for (uint32_t i = 0; i < kernels; ++i)
    known(names[i]);
  for (int i = 0; i < 4; ++i) {
    bool steps = i % 2;
    table = i < 2 ? QD_TYPE_BF16 : QD_TYPE_F16;
    check(1024, 3072, 16, 8, 128, 28, true, true, steps, false);
    check(4096, 12288, 32, 8, 128, 36, true, false, steps, false);
    check(3072, 8192, 24, 8, 128, 28, false, true, steps, false);
    check(2048, 8192, 32, 8, 64, 16, false, true, steps, false); // Llama 3.2 1B
  }
  // Opt-in --prefill int8 on BF16 and F16 MLX g64 shared-decoder models.
  for (int f16 = 0; f16 < 2; ++f16) {
    table = f16 ? QD_TYPE_F16 : QD_TYPE_BF16;
    static qd_op i8_ops[QD_DECODER_MAX_OPS];
    static uint8_t i8_plan[QD_DECODER_MAX_OPS];
    qd_decoder_graph *f = calloc(1, sizeof *f);
    assert(f);
    f->c = (qd_decoder_config){.hidden = 1024, .inter = 3072, .vocab = 151936, .layers = 4,
                               .heads = 16, .kv_heads = 8, .head_dim = 128,
                               .max_positions = 4096, .eps = 1e-6f, .rope = {.theta = 1e6f},
                               .qk_norm = true, .tied = true, .steps = true, .f16 = f16 != 0};
    f->int8_prefill = true;
    f->capacity = CAPACITY;
    uint32_t next = 1;
    f->embed = f->head = matrix(&next);
    uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                          &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
    for (size_t j = 0; j < sizeof single / sizeof *single; ++j)
      *single[j] = take(&next);
    for (uint32_t l = 0; l < f->c.layers; ++l)
      f->layer[l] = (qd_decoder_layer){
          .attention_norm = take(&next), .mlp_norm = take(&next), .q = matrix(&next),
          .k = matrix(&next), .v = matrix(&next), .o = matrix(&next), .gate = matrix(&next),
          .up = matrix(&next), .down = matrix(&next), .q_norm = take(&next), .k_norm = take(&next),
          .k_cache = take(&next), .v_cache = take(&next)};
    f->scratch.create = counter;
    f->scratch.context = &next;
    f->scratch.lowest_handle = 1;
    assert(!qd_decoder_graph_prime(f, CHUNK, VERIFY, i8_ops, QD_DECODER_MAX_OPS));
    uint64_t bytes = f->scratch.bytes;
    uint32_t n = 0;
    assert(!qd_decoder_graph_build(f, 0, 64, QD_DECODER_LAST, i8_ops, QD_DECODER_MAX_OPS, &n));
    assert(f->scratch.bytes == bytes && !qd_plan_ops(i8_ops, n, i8_plan));
    assert(count_ops(i8_ops, n, "int8_pack_g64") == 4 * f->c.layers);
    assert(count_ops(i8_ops, n, f16 ? "int8_affine_q4_g64_f16" : "int8_affine_q4_g64") ==
           6 * f->c.layers);
    assert(count_ops(i8_ops, n,
                     f16 ? "int8_affine_q4_g64_swiglu_f16" : "int8_affine_q4_g64_swiglu") ==
           f->c.layers);
    for (uint32_t j = 0; j < n; ++j)
      known(i8_ops[j].kernel);
    qd_scratch_free(&f->scratch);
    free(f);
  }
  table = QD_TYPE_BF16;
  check_gpt_oss();
  check(2048, 6144, 32, 4, 128, 48, true, false, true, true); // Qwen3-30B-A3B
  for (uint8_t bits = 4; bits <= 8; bits += bits == 6 ? 2 : 1)
    check_glm(47, 1, true, bits);
  check_glm(3, 3, true, 4);  // no expert layers at all
  check_glm(3, 0, false, 4); // and nothing else, without an MLP beside them
  check_mistral4();
  qd_decoder_config c = {.kv_heads = 8, .head_dim = 128};
  assert(qd_decoder_cache_bytes(&c, 100) == 100 * 8 * 128 * 2);
  puts("decoder graph: ok");
  return 0;
}
