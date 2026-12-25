// Loading and running a block DFlash2 draft. See block_draft_run.h.
#include "block_draft_run.h"
#include "affine_quantize.h"
#include "dflash.h"
#include "stage_device.h"
#include "weight_read.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  const qd_checkpoint *ck;
  char *error;
  size_t size;
} loader;

static int fail(char *error, size_t size, const char *what, const char *name) {
  if (size)
    snprintf(error, size, "cannot %s %s of the draft", what, name);
  return -1;
}

static uint32_t buffer(uint64_t bytes) {
  int h = stage_buffer((size_t)bytes);
  return h > 0 ? (uint32_t)h : 0;
}

static uint32_t handle(void *context, const char *name) {
  const qd_weights *w = context;
  for (uint32_t i = 0; i < qd_weights_count(w); ++i)
    if (!strcmp(qd_weights_tensor(w, i)->name, name))
      return qd_weights_tensor(w, i)->handle;
  return 0;
}

// The selector's codebooks are read on the CPU.
static const uint16_t *codebook(uint32_t h) {
  const void *mapped = stage_mapped_data(h);
  return mapped ? mapped : stage_data(h);
}

// Pack one BF16 projection from its file.
static int pack(void *context, q35_matrix *w, const char *name, uint32_t rows, uint32_t columns) {
  loader *l = context;
  const qd_tensor *t = NULL;
  for (uint32_t i = 0; !t && i < qd_checkpoint_count(l->ck); ++i)
    if (!strcmp(qd_checkpoint_tensor(l->ck, i)->name, name))
      t = qd_checkpoint_tensor(l->ck, i);
  uint64_t n = (uint64_t)rows * columns;
  if (!t || !(w->weight = buffer(n * w->bits / 8u)) || !(w->scales = buffer(n / w->group * 2u)) ||
      !(w->biases = buffer(n / w->group * 2u)))
    return fail(l->error, l->size, "allocate", name);
  int fd = openat(qd_checkpoint_directory(l->ck), qd_checkpoint_shard(l->ck, t->shard), O_RDONLY);
  uint16_t *source = fd < 0 ? NULL : malloc(t->bytes);
  int failed = !source || qd_weight_read_one(fd, source, t->offset, t->bytes);
  if (fd >= 0)
    close(fd);
  if (!failed)
    qd_affine_quantize(source, rows, columns, w->group, w->bits, stage_data(w->weight),
                       stage_data(w->scales), stage_data(w->biases));
  free(source);
  return failed ? fail(l->error, l->size, "read", name) : 0;
}

int block_draft_load(block_draft *d, const qd_checkpoint *ck, qd_weights **weights, char *error,
                     size_t size) {
  *weights = qd_weights_bind_selected(ck, QD_BACKBONE, block_draft_stored, error, size);
  if (!*weights || block_draft_bind(d, handle, *weights, error, size))
    return -1;
  if (!codebook(d->predecessor) || !codebook(d->successor))
    return fail(error, size, "read", "the codebooks");
  loader l = {ck, error, size};
  if (block_draft_packed(d, pack, &l))
    return -1;
  uint32_t io[4];
  block_draft_io_bytes(d, io);
  if (!(d->ids = buffer(io[0])) || !(d->proj = buffer(io[1])) || !(d->top_ids = buffer(io[2])) ||
      !(d->top_logits = buffer(io[3])))
    return fail(error, size, "allocate", "the outputs");
  uint64_t bytes = block_draft_kv_bytes(d);
  for (uint32_t i = 0; i < BLOCK_DRAFT_LAYERS; ++i)
    if (!(d->layer[i].kc = buffer(bytes)) || !(d->layer[i].vc = buffer(bytes)))
      return fail(error, size, "allocate", "the K/V");
  return 0;
}

int block_draft_propose(const block_draft *d, const block_draft_runner *run, uint32_t start,
                        uint32_t anchor, uint32_t slots, uint32_t *proposal, float *confidence) {
  uint32_t *ids = stage_data(d->ids), count;
  ids[0] = anchor;
  for (uint32_t i = 1; i < d->block; ++i)
    ids[i] = d->mask;
  // Always the whole block, so its graph is saved once.
  if (block_draft_graph(d, run->scratch, start, run->ops, run->max_ops, &count, run->error,
                        run->error_size) ||
      qd_graph_cache_run(run->cache, run->ops, count, run->gpu_seconds, run->error,
                         run->error_size))
    return -1;
  qd_dflash_walk(d->vocab, codebook(d->predecessor), codebook(d->successor), slots, anchor,
                 stage_data(d->top_ids), stage_data(d->top_logits), BLOCK_DRAFT_TOPK,
                 stage_data(d->proj), 1, 1.0f, NULL, proposal, NULL, confidence);
  return 0;
}
