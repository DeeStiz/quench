// Instrument the one-row graph only in the test dylib. The normal planner
// sees the extra reads and places barriers before the next layer overwrites
// these shared buffers. The streaming and generation binaries are unchanged.
#define qd_build plain_build
#include "../src/decode_build_layers.c"
#undef qd_build
#include "../src/stage_device.h"

static uint32_t boundaries[40];
static int allocated;

void trace_reset(void) { allocated = 0; }

int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count) {
  if (plain_build(m, position, bank, ops, max, count))
    return -1;
  if (m->layers != 40 || *count > max || max - *count < m->layers)
    return qd_db_fail(m, "not enough space for Qwen4 layer traces");

  // Insert from the end so the remaining original offsets stay valid.
  for (uint32_t n = m->layers; n; --n) {
    if (!allocated) {
      int h = stage_buffer(STREAMS * sizeof(uint16_t));
      if (h < 0)
        return qd_db_fail(m, "cannot allocate a layer trace");
      boundaries[n - 1] = (uint32_t)h;
    }
    uint32_t end = m->layer_start[n];
    if (end > *count || end <= m->layer_start[n - 1])
      return qd_db_fail(m, "missing layer in trace");
    memmove(ops + end + 1, ops + end, (*count - end) * sizeof *ops);
    ops[end] = (qd_op){.kernel = "residual_write",
                       .buffers = {m->boundary, m->output, m->gate, boundaries[n - 1]},
                       .count = 4, .params = {1}, .groups = {STREAMS / 128, 1, 1},
                       .width = 128};
    ++*count;
  }
  allocated = 1;
  return 0;
}

// The prefill exposes only final logits. Each one-row decode also exposes
// forty post-MLP residuals and the final mixer output, all in BF16.
int trace_views(qd_model *m, int decode, const uint16_t **views) {
  if (!(views[0] = stage_data(m->scores)))
    return -1;
  if (!decode)
    return 0;
  if (!allocated || !(views[41] = stage_data(m->mixed)))
    return -1;
  for (uint32_t i = 0; i < 40; ++i)
    if (!(views[1 + i] = stage_data(boundaries[i])))
      return -1;
  return 0;
}
