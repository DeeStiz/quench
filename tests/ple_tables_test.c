// CPU only. Bind synthetic file metadata and placeholder handles, never a GPU.
#include "../src/decode_graph.h"
#include "../src/decode_loop_internal.h"
#include <assert.h>
#include <stdio.h>
#include <unistd.h>

static int attach(qd_decoder *d, const qd_ple_tables *t) {
  return qd_decoder_ple(d, t->eos, t->multipliers, t->sizes, t->offsets,
                        t->shards, t->fds, t->starts, t->strides, t->rows);
}

int main(int argc, char **argv) {
  assert(argc == 2);
  char error[256];
  qd_ple_tables t;
  if (qd_ple_tables_read(argv[1], &t, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  uint8_t kind = QD_LINEAR;
  qd_model *m = qd_model_new(16, 1, &kind, 0);
  const char *names[] = {"io.ids", "io.positions", "vocab.token",
                         "ple.packed", "io.residual.0", "io.residual.1"};
  assert(m);
  for (unsigned i = 0; i < sizeof names / sizeof *names; ++i)
    assert(!qd_bind(m, names[i], i, 1));
  qd_decoder *d = qd_decoder_new(m);
  assert(d && !qd_model_set_ple_row(m, t.row) && !attach(d, &t));

  // A token reads 16 rows, each in one piece from GGUF and in three otherwise.
  uint32_t token = 5, parts = t.row == QD_PLE_ROW_Q4 ? 3 : 1, bytes = 0;
  assert(!qd_dl_ple_plan(d, &token, 1) && d->pieces == 16 * parts);
  for (uint32_t i = 0; i < d->pieces; ++i) {
    assert(d->piece_targets[i] == bytes);
    bytes += t.strides[1] == 4 && i % 3 ? 8 : d->piece_sizes[i];
  }
  assert(bytes == 16 * t.row);
  assert(qd_model_set_ple_row(m, t.row + 1));

  assert(!qd_decoder_start(d, 1, 0, 248044, 7));
  assert(qd_decoder_start(d, 2, 1, 248320, 8));
  assert(qd_decoder_start(d, 2, 1, 7, UINT32_MAX));
  uint32_t position, bank, older, last;
  qd_decoder_state(d, &position, &bank, &older, &last);
  assert(position == 1 && bank == 0 && older == 248044 && last == 7);

  // The anchor read during drafting must be the first row planned for the
  // whole block. Planning it twice may not consume the two-token history.
  uint32_t inputs[] = {5, 13, 248044, 5};
  uint8_t anchor[16 * QD_PLE_ROW_BF16] = {0};
  assert(d->ple_mapped && !qd_dl_ple_plan(d, inputs, 1));
  for (uint32_t i = 0; i < d->pieces; ++i)
    assert(pread(d->piece_fds[i], anchor + d->piece_targets[i], d->piece_sizes[i],
                 (off_t)d->piece_offsets[i]) == d->piece_sizes[i]);
  for (uint32_t width = 3; width <= 4; ++width) {
    uint8_t block[4 * sizeof anchor] = {0};
    assert(!qd_dl_ple_plan(d, inputs, width));
    assert(!stage_ple_gather_mapped(d->piece_srcs, d->piece_sizes,
                                    d->piece_targets, d->pieces, block));
    assert(!memcmp(block, anchor, 16 * t.row));
  }
  qd_decoder_state(d, &position, &bank, &older, &last);
  assert(position == 1 && bank == 0 && older == 248044 && last == 7);

  t.multipliers[2] = UINT64_MAX;
  assert(attach(d, &t));
  t.multipliers[2] = 5;
  t.eos = 248320;
  assert(attach(d, &t));
  t.eos = 248044;

  // A valid 80-byte total does not imply compatible piece widths.
  t.strides[0] = 60;
  t.strides[1] = 12;
  assert(attach(d, &t));
  t.strides[0] = 64;
  t.strides[1] = 8;
  t.starts[0] = UINT64_MAX;
  assert(attach(d, &t));
  t.starts[0] = 0;
  t.rows[0] = UINT64_MAX;
  assert(attach(d, &t));
  t.rows[0] = 16;
  t.sizes[15] = UINT64_MAX;
  assert(attach(d, &t));

  // Freeing the decoder waits for a row read that a failed step left running.
  __block int finished = 0;
  dispatch_group_async(d->group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    usleep(100000);
    finished = 1;
  });
  qd_decoder_free(d);
  assert(finished);
  qd_model_free(m);
  qd_ple_tables_free(&t);
  return 0;
}
