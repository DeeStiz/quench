// Check the MTP GGUF budget, nibble order and emitted graphs without Metal.
#include "../src/nemochonk_mtp_internal.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void packing(void) {
  uint8_t blocks[34], codes[32], scales[2];
  for (int b = 0; b < 2; ++b) {
    blocks[17 * b] = 126 + b;
    for (int i = 0; i < 16; ++i)
      blocks[17 * b + i + 1] = (i | ((15 - i) << 4)) ^ (b ? 255 : 0);
  }
  nkt_split_mxfp4(blocks, codes, scales, 2);
  for (int b = 0; b < 2; ++b) {
    assert(scales[b] == 126 + b);
    for (int i = 0; i < 32; ++i) {
      int value = i < 16 ? i : 31 - i;
      assert(((codes[16 * b + i / 2] >> (4 * (i % 2))) & 15) == (b ? 15 - value : value));
    }
  }
}

static int allocate(size_t bytes) {
  static int handle = 100;
  assert(bytes);
  return handle++;
}

static const qd_op *op(const qd_graph *g, const char *name) {
  for (uint32_t i = 0; i < g->count; ++i)
    if (!strcmp(g->ops[i].kernel, name))
      return &g->ops[i];
  return NULL;
}

static void graph(const nkt_graph *d, uint32_t pos, uint32_t rows, int propose) {
  qd_op ops[NKT_OPS];
  qd_graph g = {.ops = ops, .max = NKT_OPS};
  uint32_t hidden = pos ? 40 : d->next;
  assert(!nkt_build(&g, d, pos, hidden, 7, rows, propose));
  uint8_t barriers[NKT_OPS];
  assert(!qd_plan_ops(ops, g.count, barriers));
  for (uint32_t i = 0; i < g.count; ++i) {
    const qd_signature *sig = qd_lookup(ops[i].kernel);
    assert(sig && sig->count == ops[i].count);
    for (uint32_t j = 0; j < ops[i].count; ++j)
      assert(ops[i].buffers[j]);
  }
  const qd_op *join = op(&g, "nkt_join"), *key = op(&g, "nca_index_key");
  assert(join && join->params[0] == 7 && join->buffers[1] == hidden);
  assert(join->groups[0] == 2 && join->groups[1] == rows);
  assert(key && key->params[0] == rows && key->params[1] == pos);
  assert(key->buffers[3] == d->cache.ik && key->buffers[4] == d->cache.iks);
  if (!propose) {
    assert(key == &ops[g.count - 1]);
    assert(!op(&g, "ncm_route") && !op(&g, "q35_argmax"));
    return;
  }
  const qd_op *attn = op(&g, pos >= 2048 ? "nca_attend" : "q35_attention");
  assert(attn && attn->params[0] == pos);
  assert(!!op(&g, "nca_select") == (pos >= 2048));
  assert(op(&g, "ncm_expert_up_mxfp4") && op(&g, "ncm_expert_down_mxfp4"));
  assert(op(&g, "nkt_finish") && op(&g, "nkt_finish")->buffers[3] == d->next);
  assert(op(&g, "q35_argmax") && ops[g.count - 1].buffers[3] == d->token);
}

int main(int argc, char **argv) {
  assert(argc == 2);
  char error[512];
  uint64_t weights = 0, state = 0, kv = 0;
  if (nk_mtp_plan(argv[1], &weights, &state, &kv, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  assert(weights > 3500000000ull && weights < 3520000000ull);
  assert(kv == 1156 && state < 16u << 20);
  packing();
  assert(!nkt_register());
  nkt_graph d = {.up_scales = 50, .down_scales = 51};
  for (uint32_t i = 0; i < NKT_TENSORS; ++i)
    d.w[i] = i + 1;
  uint64_t actual = nkt_buffers(&d, QD_ENGINE_MAX_CAPACITY, allocate);
  assert(actual >= state + kv * QD_ENGINE_MAX_CAPACITY);
  assert(actual - state - kv * QD_ENGINE_MAX_CAPACITY < 4u * 16384);
  assert(nkt_position(0, 2, 1, 8) == 1); // after the initial zero-hidden pair
  assert(nkt_position(2, 3, 3, 8) == 3); // first three proposals
  assert(nkt_position(3, 1, 6, 8) == 4); // rewind and replace a rejected draft
  assert(!nkt_position(8, 1, 6, 12)); // no gaps
  assert(!nkt_position(5, 3, 6, 8)); // proposal past capacity
  assert(!nkt_position(UINT32_MAX, 1, 8, 8));
  graph(&d, 0, NKT_CHUNK, 0);
  graph(&d, 2047, 1, 1);
  graph(&d, 2048, 1, 1);
  graph(&d, 2047, 2, 0); // overwrite rejected keys across the sparse boundary
  graph(&d, QD_ENGINE_MAX_CAPACITY - 1, 1, 1);
  qd_op ops[NKT_OPS];
  qd_graph image = {.ops = ops, .max = NKT_OPS};
  assert(!nkt_build(&image, &d, 1, 40, 0, 3, NKT_IMAGE_FEED));
  assert(!strcmp(image.ops[0].kernel, "nkt_join")); // BF16 features already staged
  qd_graph invalid = {0};
  assert(nkt_build(&invalid, &d, QD_ENGINE_MAX_CAPACITY, 40, 0, 1, 0));
  assert(nkt_build(&invalid, &d, 0, 40, 0, NKT_CHUNK + 1, 0));
  assert(nkt_build(&invalid, &d, 0, 40, UINT32_MAX, 1, 1));
  assert(nkt_build(&invalid, &d, 0, 40, 0, 2, 1));
  return 0;
}
