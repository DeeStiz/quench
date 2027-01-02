// See gemma4_draft_run.h.
#include "gemma4_draft_run.h"
#include "affine_quantize.h"
#include "stage_device.h"
#include "weight_read.h"
#include "weights_bind.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MAX_STEPS = 8 };

struct gemma4_drafter {
  gemma4_draft model;
  const gemma4_config *c;
  const gemma4_roles *r;
  uint32_t steps;
  uint64_t bytes;
  gemma4_draft_costs costs;
  gemma4_draft_pace pace;
};

typedef struct {
  const qd_checkpoint *ck;
  char *error;
  size_t size;
} loader;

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

// Pack one BF16 matrix from its file.
static int pack(void *context, qd_matrix *w, const char *name, uint32_t rows, uint32_t columns) {
  loader *l = context;
  const qd_tensor *t = NULL;
  for (uint32_t i = 0; !t && i < qd_checkpoint_count(l->ck); ++i)
    if (!strcmp(qd_checkpoint_tensor(l->ck, i)->name, name))
      t = qd_checkpoint_tensor(l->ck, i);
  uint64_t n = (uint64_t)rows * columns;
  uint16_t *source = NULL;
  int fd = -1;
  int ok = t && (w->weight = buffer(n * w->bits / 8u)) && (w->scales = buffer(n / w->group * 2u)) &&
           (w->biases = buffer(n / w->group * 2u)) &&
           (fd = openat(qd_checkpoint_directory(l->ck), qd_checkpoint_shard(l->ck, t->shard),
                        O_RDONLY)) >= 0 &&
           (source = malloc(t->bytes)) && !qd_weight_read_one(fd, source, t->offset, t->bytes);
  if (fd >= 0)
    close(fd);
  if (ok)
    qd_affine_quantize(source, rows, columns, w->group, w->bits, stage_data(w->weight),
                       stage_data(w->scales), stage_data(w->biases));
  else if (l->size)
    snprintf(l->error, l->size, "Gemma 4 draft: cannot load %s", name);
  free(source);
  return ok ? 0 : -1;
}

gemma4_drafter *gemma4_drafter_open(const char *directory, const gemma4_config *c,
                                    const gemma4_roles *r, uint32_t steps, int step_kernels,
                                    char *error, size_t size) {
  gemma4_drafter *d = calloc(1, sizeof *d);
  if (!d || !steps || steps > MAX_STEPS || gemma4_draft_register()) {
    if (size)
      snprintf(error, size, "cannot set up the Gemma 4 draft");
    free(d);
    return NULL;
  }
  gemma4_draft *m = &d->model;
  qd_checkpoint *ck = gemma4_draft_open(directory, c, m, error, size);
  qd_weights *w = ck ? qd_weights_bind_selected(ck, QD_BACKBONE, gemma4_draft_keep(m), error, size)
                     : NULL;
  loader l = {ck, error, size};
  int ok = w && !gemma4_draft_bind(m, handle, w, error, size) &&
           (m->packed || !gemma4_draft_matrices(m, pack, &l));
  // The buffers stay with the device.
  qd_weights_free(w);
  qd_checkpoint_close(ck);
  size_t bytes[G4D_BUFFERS];
  if (ok)
    gemma4_draft_sizes(m, steps, bytes);
  for (int i = 0; ok && i < G4D_BUFFERS; ++i) {
    d->bytes += bytes[i];
    if (!(m->buffer[i] = buffer(bytes[i]))) {
      ok = 0;
      if (size)
        snprintf(error, size, "cannot allocate the buffers of the Gemma 4 draft");
    }
  }
  if (!ok) {
    free(d);
    return NULL;
  }
  d->c = c, d->r = r, d->steps = steps;
  d->costs = gemma4_draft_cost(m->target, step_kernels);
  gemma4_drafter_begin(d);
  return d;
}

void gemma4_drafter_close(gemma4_drafter *d) { free(d); }

uint64_t gemma4_drafter_bytes(const gemma4_drafter *d) { return d->bytes; }

void gemma4_drafter_begin(gemma4_drafter *d) { gemma4_draft_begin(&d->pace); }

static int build(const gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap,
                 uint32_t row, uint32_t pos, uint32_t steps) {
  qd_graph g = {.ops = run->ops, .max = run->max_ops, .error = run->error,
                .error_size = run->error_size};
  gemma4_draft_build(&g, &d->model, d->c, d->r, tap, row, run->parts, pos, steps);
  return g.failed ? -1 : (int)g.count;
}

int gemma4_drafter_ops(const gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t steps) {
  return build(d, run, d->model.buffer[G4D_WIDE], 0, 1, steps);
}

// Runs exactly this many steps.
static int draft(gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap, uint32_t row,
                 uint32_t pos, uint32_t id, uint32_t steps, uint32_t *out, float *confidence) {
  *(uint32_t *)stage_data(d->model.buffer[G4D_TOKEN]) = id;
  int ops = build(d, run, tap, row, pos, steps);
  if (ops < 0 || qd_graph_cache_run(run->cache, run->ops, (uint32_t)ops, run->gpu_seconds,
                                    run->error, run->error_size))
    return -1;
  const uint32_t *picks = stage_data(d->model.buffer[G4D_PICKS]);
  for (uint32_t i = 0; i < steps; ++i) {
    out[i] = picks[2 * i];
    memcpy(confidence + i, picks + 2 * i + 1, sizeof *confidence);
  }
  return 0;
}

uint32_t gemma4_drafter_steps(gemma4_drafter *d, uint32_t room) {
  return gemma4_draft_count(&d->pace, d->costs, room < d->steps ? room : d->steps);
}

int gemma4_drafter_propose(gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap,
                           uint32_t row, uint32_t pos, uint32_t id, uint32_t steps,
                           uint32_t *out) {
  float confidence[MAX_STEPS];
  if (draft(d, run, tap, row, pos, id, steps, out, confidence))
    return -1;
  uint32_t checked = gemma4_draft_check(d->costs, confidence, steps);
  if (!checked)
    gemma4_draft_observe(&d->pace, 0, 0);
  return (int)checked;
}

void gemma4_drafter_observe(gemma4_drafter *d, uint32_t checked, uint32_t accepted) {
  gemma4_draft_observe(&d->pace, checked, accepted);
}

void gemma4_drafter_set_gpu_cores(gemma4_drafter *d, uint32_t gpu_cores) {
  d->model.gpu_cores = gpu_cores;
}

void gemma4_drafter_set_costs(gemma4_drafter *d, gemma4_draft_costs costs) {
  d->costs = costs;
}

int gemma4_drafter_time(gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap,
                        uint32_t row, uint32_t pos, uint32_t id, uint32_t steps) {
  uint32_t out[MAX_STEPS];
  float confidence[MAX_STEPS];
  if (!steps || steps > MAX_STEPS)
    return -1;
  return draft(d, run, tap, row, pos, id, steps, out, confidence);
}
