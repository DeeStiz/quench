// The shared decoder's graph for the shapes of Qwen3 0.6B and 8B and Llama 3.2
// 1B and 3B: what a step records, and that a primed pool holds every later step (no GPU, no model).
#include "../src/decoder_graph.h"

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
  return (qd_decoder_matrix){first, first + 1, first + 2, {4, table, 64}};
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

static void check(uint32_t hidden, uint32_t inter, uint32_t heads, uint32_t kv_heads,
                  uint32_t head_dim, uint32_t layers, bool qk_norm, bool tied, bool steps) {
  static qd_op ops[QD_DECODER_MAX_OPS];
  static uint8_t plan[QD_DECODER_MAX_OPS];
  qd_decoder_graph *f = calloc(1, sizeof *f);
  assert(f);
  f->c = (qd_decoder_config){.hidden = hidden, .inter = inter, .vocab = 151936, .layers = layers,
                             .heads = heads, .kv_heads = kv_heads, .head_dim = head_dim,
                             .max_positions = 40960, .eps = 1e-6f, .rope = {.theta = 1e6f},
                             .qk_norm = qk_norm, .tied = tied, .steps = steps,
                             .f16 = table == QD_TYPE_F16};
  f->capacity = CAPACITY;
  uint32_t next = 1;
  f->embed = f->head = matrix(&next);
  if (!tied)
    f->head = matrix(&next);
  uint32_t *single[] = {&f->norm, &f->frequencies, &f->io_ids, &f->dummy, &f->logits, &f->pairs,
                        &f->token, &f->row_values, &f->row_ids, &f->row_tokens};
  for (size_t i = 0; i < sizeof single / sizeof *single; ++i)
    *single[i] = take(&next);
  for (uint32_t i = 0; i < layers; ++i)
    f->layer[i] = (qd_decoder_layer){
        .attention_norm = take(&next), .mlp_norm = take(&next), .q = matrix(&next), .k = matrix(&next), .v = matrix(&next),
        .o = matrix(&next), .gate = matrix(&next), .up = matrix(&next), .down = matrix(&next),
        .q_norm = qk_norm ? take(&next) : 0, .k_norm = qk_norm ? take(&next) : 0, .k_cache = take(&next),
        .v_cache = take(&next)};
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
        char project[64], glu[64], residual[64], *names[] = {project, glu, residual};
        for (int i = 0; i < 3; ++i)
          snprintf(names[i], 64, "q35_step_%s_q4%s%s", (const char *[]){"project", "glu", "residual"}[i],
                   table == QD_TYPE_F16 ? "_f16" : "", output == QD_DECODER_VERIFY ? "_rows" : "");
        assert(count_ops(ops, n, project) == (step ? 3 * layers + 1 : 0));
        assert(count_ops(ops, n, glu) == (step ? layers : 0));
        assert(count_ops(ops, n, residual) == (step ? 2 * layers : 0));
        assert(count_ops(ops, n, "mg15_kv_append") == layers);
        assert(count_ops(ops, n, "decoder_heads") == 2 * layers - state);
        assert(count_ops(ops, n, "decoder_residual_norm") == (step ? 0 : 2 * (layers - state)));
        bool narrow = head_dim == 64;
        assert(count_ops(ops, n, narrow ? "decoder_prefill_64" : "mg15_prefill_global") ==
               (rows >= 16 ? layers - state : 0));
        assert(count_ops(ops, n, narrow ? "decoder_merge_64" : "mg15_attn_merge") ==
               (rows < 16 ? layers - state : 0));
        assert(count_ops(ops, n, table == QD_TYPE_F16 ? "affine_staged_rows_q4_swiglu_f16"
                                                    : "affine_staged_rows_q4_swiglu") ==
               (rows > 16 ? layers - state : 0));
        assert(!count_ops(ops, n, "q35_argmax") == (output != QD_DECODER_LAST));
        assert(count_ops(ops, n, "vocab_argmax_rows_p2") == (output == QD_DECODER_VERIFY));
        assert(!qd_plan_ops(ops, n, plan));
        for (uint32_t i = 0; i < n; ++i)
          known(ops[i].kernel);
        // Every norm is the one its place asks for, the last one the model's.
        for (uint32_t i = 0; i < n; ++i)
          if (!strcmp(ops[i].kernel, "decoder_heads"))
            assert(ops[i].params[3] == qk_norm && ops[i].buffers[2] == f->frequencies);
      }
  assert(f->scratch.bytes == bytes); // the primed pool holds every shape
  assert(qd_decoder_graph_build(f, CAPACITY, 1, QD_DECODER_LAST, ops, QD_DECODER_MAX_OPS, &n));
  assert(strstr(f->error, "position 4096 of 4096"));
  assert(qd_decoder_graph_build(f, 0, QD_DECODER_VERIFY_ROWS + 1, QD_DECODER_VERIFY, ops,
                                QD_DECODER_MAX_OPS, &n));
  assert(qd_decoder_graph_build(f, 0, 1, QD_DECODER_LAST, ops, 40, &n)); // too few ops
  qd_scratch_free(&f->scratch);
  free(f);
}

int main(void) {
  assert(!qd_decoder_register() && !qd_decoder_register());
  uint32_t kernels;
  const char *const *names = qd_decoder_kernels(&kernels);
  for (uint32_t i = 0; i < kernels; ++i)
    known(names[i]);
  for (int i = 0; i < 4; ++i) {
    bool steps = i % 2;
    table = i < 2 ? QD_TYPE_BF16 : QD_TYPE_F16;
    check(1024, 3072, 16, 8, 128, 28, true, true, steps);
    check(4096, 12288, 32, 8, 128, 36, true, false, steps);
    check(3072, 8192, 24, 8, 128, 28, false, true, steps);
    check(2048, 8192, 32, 8, 64, 16, false, true, steps); // Llama 3.2 1B
  }
  qd_decoder_config c = {.kv_heads = 8, .head_dim = 128};
  assert(qd_decoder_cache_bytes(&c, 100) == 100 * 8 * 128 * 2);
  puts("decoder graph: ok");
  return 0;
}
