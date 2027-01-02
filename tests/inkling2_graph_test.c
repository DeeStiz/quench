// The ops of an Inkling-2 step for an MLX checkpoint and for a GGUF file (CPU only).
#include "../src/affine_format.h"
#include "../src/expert_layer.h"
#include "../src/ggml_types.h"
#include "../src/gguf.h"
#include "../src/inkling2_graph.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SCRATCH = 10000 }; // the weights have the handles below it
static ink_config config;
static ink_graph graph;
static qd_op ops[INK_MAX_OPS];
static uint32_t count, next_weight, next_scratch;

static int create(void *context, uint64_t bytes) {
  (void)context, (void)bytes;
  return (int)next_scratch++;
}

static void matrix(ink_q4 *m, uint32_t type) {
  m->type = type;
  m->w = next_weight++;
  m->s = type ? m->w : next_weight++;
  m->b = type ? m->w : next_weight++;
}

// Every looped layer twice, one of three full. type 0 is an MLX checkpoint.
static void model(uint32_t type, uint32_t down, int scaled) {
  config = (ink_config){.hidden = 2304, .layers = 6, .vocab_size = 200064, .unpadded_vocab = 200058,
                        .n_heads = 24, .n_kv = 8, .head_dim = 128, .d_rel = 16, .rel_extent = 1024,
                        .window = 512, .ring_cap = 2560, .n_experts = 128, .top_k = 8,
                        .inter_size = 1024, .attn_res_block = 6, .core_start = 2, .core_end = 5,
                        .num_passes = 2, .gate_rank = 64, .eps = 1e-6f, .route_scale = 1,
                        .logit_cap = 30, .num_visits = 9};
  static const uint32_t visits[9][2] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0},
                                        {2, 1}, {3, 1}, {4, 1}, {5, 0}};
  for (int v = 0; v < 9; ++v)
    config.visit_phys[v] = visits[v][0], config.visit_pass[v] = visits[v][1];
  for (uint32_t i = 0; i < 6; ++i) {
    config.layer_is_sliding[i] = i % 3 != 2;
    config.layer_is_loop[i] = i >= 2 && i < 5;
    config.layer_is_boundary[i] = i == 0;
  }
  qd_scratch_free(&graph.scratch);
  memset(&graph, 0, sizeof graph);
  ink_graph_configure(&graph, &config);
  next_weight = 1, next_scratch = SCRATCH;
  graph.scratch = (qd_scratch_pool){.create = create, .create_first = 1};
  graph.capacity = 8192;
  matrix(&graph.embed, type), matrix(&graph.lm_head, type);
  uint32_t *const named[] = {&graph.embed_norm, &graph.final_query, &graph.final_norm,
                             &graph.message_queries};
  for (size_t i = 0; i < sizeof named / sizeof *named; ++i)
    *named[i] = next_weight++;
  graph.layer_queries = type != 0;
  for (uint32_t i = 0; i < 6; ++i) {
    ink_layer *l = &graph.layer[i];
    ink_q4 *const large[] = {&l->q_proj, &l->k_proj, &l->v_proj, &l->r_proj, &l->gate_proj, &l->o_proj};
    for (size_t m = 0; m < sizeof large / sizeof *large; ++m)
      matrix(large[m], type);
    ink_q4 *const small[] = {&l->sink_proj, &l->k_sconv_proj, &l->v_sconv_proj};
    for (size_t m = 0; m < sizeof small / sizeof *small; ++m)
      matrix(small[m], type ? QD_TYPE_BF16 : 0);
    uint32_t *const rest[] = {&l->attn_query, &l->mlp_query, &l->input_norm, &l->q_norm, &l->k_norm,
                              &l->v_norm, &l->post_norm, &l->q_scale, &l->rel_scale, &l->rel_proj,
                              &l->k_sconv_w, &l->v_sconv_w, &l->attn_sconv_w, &l->mlp_sconv_w,
                              &l->router_w, &l->router_bias, &l->gw, &l->gs, &l->gs2, &l->uw, &l->us,
                              &l->us2, &l->dw, &l->ds, &l->ds2, &l->message_queries};
    for (size_t m = 0; m < sizeof rest / sizeof *rest; ++m)
      *rest[m] = next_weight++;
    l->glu_type = type, l->down_type = down, l->scaled = scaled;
  }
  assert(next_weight < SCRATCH);
  uint32_t *const state[] = {&graph.io_ids, &graph.dummy, &graph.logits_buf, &graph.vocab_token,
                             &graph.vocab_winners, &graph.topk_p1_vals, &graph.topk_p1_ids,
                             &graph.topk_meta};
  for (size_t i = 0; i < sizeof state / sizeof *state; ++i)
    *state[i] = next_scratch++;
}

static uint32_t find(const char *kernel) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < count; ++i)
    n += !strcmp(ops[i].kernel, kernel);
  return n;
}

// Every op has the buffers of its signature, and none writes to a weight.
static void step(uint32_t rows, int logits) {
  if (ink_graph_forward(&graph, 300, rows, logits, 0, 0, ops, INK_MAX_OPS, &count)) {
    fprintf(stderr, "%u rows: %s\n", rows, graph.error);
    abort();
  }
  for (uint32_t i = 0; i < count; ++i) {
    const qd_signature *s = qd_lookup(ops[i].kernel);
    if (!s || s->count != ops[i].count || !ops[i].groups[0] || !ops[i].groups[1]) {
      fprintf(stderr, "%s: %u buffers, signature %d\n", ops[i].kernel, ops[i].count, s ? s->count : -1);
      abort();
    }
    for (uint32_t b = 0; b < ops[i].count; ++b)
      assert(!(s->writes >> b & 1) || ops[i].buffers[b] >= next_weight || !ops[i].buffers[b]);
  }
}

int main(void) {
  static const uint32_t rows[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 500, 2048};
  char name[64];
  assert(!qd_expert_register());
#define X(TYPE, NAME) {QD_TYPE_GGML + TYPE, #NAME},
  static const struct {
    uint32_t type;
    const char *name;
  } types[] = {{0, "mlx"}, QD_GGML_TYPES(X)};
#undef X
  for (size_t t = 0; t < sizeof types / sizeof *types; ++t)
    for (int scaled = 0; scaled <= (t != 0); ++scaled) {
      const char *packed = types[t].name, *down = types[t ? 1 : 0].name;
      model(types[t].type, types[t ? 1 : 0].type, scaled);
      for (size_t r = 0; r < sizeof rows / sizeof *rows; ++r)
        for (int logits = 0; logits <= (rows[r] <= 8 ? 2 : 1); ++logits) {
          step(rows[r], logits);
          for (uint32_t i = 0; !t && i < count; ++i)
            assert(!strstr(ops[i].kernel, "ggml") && strcmp(ops[i].kernel, "ink_softcap"));
          if (!t) {
            assert(find("ink_moe_combine_sconv") == 9 && !find("ink_moe_combine_slots"));
            assert(find("ink_attn_res_norm3") == 2); // visits 2 (layer 2, pass 0) and 8 (layer 5)
            continue;
          }
          // One of each per visit, and the soft cap after the head.
          snprintf(name, sizeof name, rows[r] <= 8 ? "ggml_expert_glu_%s" : "affine_staged_%s_glu_dual32_softcap",
                   packed);
          assert(find(name) == 9);
          snprintf(name, sizeof name, rows[r] <= 8 ? "ggml_expert_down_%s" : "affine_staged_%s", down);
          assert(find(name) == 9);
          snprintf(name, sizeof name, "affine_embed_%s", packed);
          assert(find(name) == 1 && find("ink_softcap") == (logits != 0));
        }
    }

  // The head writes the 200,058 IDs, not those that pad the vocabulary to 200,064.
  model(QD_TYPE_GGML + QG_TYPE_Q4_K, QD_TYPE_GGML + QG_TYPE_Q4_K, 0);
  for (uint32_t m = 1; m <= 8; ++m) {
    step(m, 2);
    uint32_t i = 0;
    while (ops[i].buffers[ops[i].count - 1] != graph.logits_buf)
      ++i;
    const uint32_t columns = m == 1 ? 16 : 4;
    assert(ops[i].params[0] == 2304 && ops[i].params[1] == 200058);
    assert(ops[i].groups[0] == (200058 + columns - 1) / columns);
    assert(!strcmp(ops[i + 1].kernel, "ink_softcap") && ops[i + 1].params[0] == m * 200058);
  }

  // Image rows take the place of embeddings, and only in the steps that have some.
  model(0, 0, 0);
  step(64, 0);
  uint32_t plain = count, copies = find("ink_copy_bf16");
  graph.image_rows = next_scratch++;
  step(64, 0);
  assert(count == plain);
  graph.image_runs = 2;
  graph.image_run[0].first = 0, graph.image_run[0].rows = 5;
  graph.image_run[1].first = 40, graph.image_run[1].rows = 24;
  step(64, 0);
  assert(count == plain + 2 && find("ink_copy_bf16") == copies + 2);
  assert(!strcmp(ops[0].kernel, "ink_embed_q4_norm"));
  for (uint32_t i = 0; i < 2; ++i) {
    const qd_op *op = &ops[1 + i];
    uint32_t first = graph.image_run[i].first, n = graph.image_run[i].rows;
    assert(!strcmp(op->kernel, "ink_copy_bf16") && op->buffers[0] == graph.image_rows);
    assert(op->buffers[1] == ops[0].buffers[5] && op->params[1] == n);
    assert(op->params[2] == first && op->params[3] == first && op->groups[0] == n * 2304 / 256);
  }

  // What a DSpark draft takes from a GGUF file's model: embeddings, and the head
  // without the soft cap.
  model(QD_TYPE_GGML + QG_TYPE_Q4_K, QD_TYPE_GGML + QG_TYPE_Q4_K, 0);
  count = 0;
  assert(!ink_graph_logits(&graph, SCRATCH, 7, SCRATCH + 1, ops, &count, INK_MAX_OPS) && count);
  int head = 0;
  for (uint32_t i = 0; i < ops[0].count; ++i)
    head |= ops[0].buffers[i] == graph.lm_head.w;
  assert(head && !find("ink_softcap") && ops[0].params[1] == 200058);
  assert(ink_graph_logits(&graph, SCRATCH, 9, SCRATCH + 1, ops, &count, INK_MAX_OPS));
  uint32_t full = count;
  assert(ink_graph_logits(&graph, SCRATCH, 7, SCRATCH + 1, ops, &full, full));
  ink_builder b = {.g = &graph, .ops = ops, .max = INK_MAX_OPS};
  assert(!ink_emit_embed(&b, graph.io_ids, 1, SCRATCH, SCRATCH + 1) && b.count == 2 && !b.failed);
  assert(!strcmp(ops[1].kernel, "ink_rmsnorm"));
  qd_scratch_free(&graph.scratch);
  puts("inkling2_graph_test: ok");
  return 0;
}
