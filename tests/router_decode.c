// The normal generator and server never compile this combined graph.
#define QD_DRAFT_ROUTER
#include "../src/draft_router.h"
#include "../src/decode_loop_internal.h"

// The DFlash2 graph alone handles trunk rollback, delta flush and tap
// commit. Append the MTP fold and predictions to the same submission,
// preserving the boundaries between the cached graph segments.
static int append_mtp(qd_decoder *d, const qd_block *b, uint32_t *starts,
                      uint32_t *segments, uint32_t *count) {
  if (!b->fold_rows && !b->predicts)
    return 0;
  uint32_t extra[SEGMENTS], n, ops;
  if (b->restore_count || b->flush_delta || b->predicts > 2 ||
      *segments + !!b->fold_rows + b->predicts > SEGMENTS)
    return qd_dl_fail(d, "invalid router graph");
  if (qd_build_block(d->model, b, d->ops + *count, MAX_OPS - *count, &ops, extra, &n)) {
    d->broken = 1;
    return qd_dl_fail(d, qd_error(d->model));
  }
  for (uint32_t i = 0; i < n; ++i)
    starts[(*segments)++] = *count + extra[i];
  *count += ops;
  return 0;
}

#include "../src/decode_loop_speculate.c"
