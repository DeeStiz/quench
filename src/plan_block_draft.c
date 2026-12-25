// Memory of a block DFlash2 draft. See plan_block_draft.h.
#include "plan_block_draft.h"

#include <stdio.h>

static int packed_bytes(void *context, q35_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  uint64_t n = (uint64_t)rows * columns;
  (void)name;
  *(uint64_t *)context += qd_pg(n * w->bits / 8u) + 2u * qd_pg(n / w->group * 2u);
  return 0;
}

int qd_plan_draft_weights(const char *directory, const block_draft_target *target,
                          qd_memory_plan *p, char *error, size_t size) {
  block_draft d;
  qd_bind_bytes b;
  qd_checkpoint *ck = block_draft_open(directory, target, &d, error, size);
  if (!ck)
    return -1;
  int st = qd_plan_bind_selected(ck, QD_BACKBONE, block_draft_stored, &b);
  qd_checkpoint_close(ck);
  if (st) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  block_draft_packed(&d, packed_bytes, &b.total);
  p->draft_weights = b.total;
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  return 0;
}

int qd_plan_draft_state(const char *directory, const block_draft_target *target, uint32_t capacity,
                        uint32_t chunk, block_draft *d, qd_memory_plan *p, char *error,
                        size_t size) {
  qd_checkpoint *ck = block_draft_open(directory, target, d, error, size);
  if (!ck)
    return -1;
  qd_checkpoint_close(ck);
  block_draft_size(d, capacity, chunk);
  // Without a window the rings grow with the context, as full attention does.
  for (uint32_t i = 0; i < 2u * BLOCK_DRAFT_LAYERS; ++i)
    qd_plan_add(p, d->window ? &p->state : &p->kv, qd_pg(block_draft_kv_bytes(d)));
  if (!d->window)
    p->per_position += 4ull * BLOCK_DRAFT_LAYERS * d->kv_heads * BLOCK_DRAFT_HEAD_DIM;
  uint32_t io[4];
  block_draft_io_bytes(d, io);
  for (int i = 0; i < 4; ++i)
    p->state += qd_pg(io[i]);
  return 0;
}
