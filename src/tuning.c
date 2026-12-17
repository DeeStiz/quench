#include "tuning.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int stage_open(const char *);
const char *stage_open_error(void);
void stage_close(void);
int stage_buffer(size_t);
void *stage_data(unsigned);
int stage_op(const char *, const uint32_t *, uint32_t, const uint32_t *,
             uint32_t, uint32_t, uint32_t, uint32_t);
double stage_run(void);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t);
int stage_thermal(void);

tune_plan qd_plan;

typedef struct {
  const char *name;
  uint32_t count, groups, rows, threads;
  int choice;
} candidate;

static int compare(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Baseline first. Reject missing writes, non-finite timings and any bit drift.
// Rotate candidate order after pipeline warm-up. Cycle independent weight
// buffers so Q8 decode is measured beyond one cache-hot layer.
static int race(const candidate *c, int count, uint32_t *ids, uint32_t *p,
                size_t bytes, int reps, const uint32_t *weights) {
  double samples[5][15] = {0};
  int ok[5] = {1, 1, 1, 1, 1};
  unsigned char reference[65536];
  if (bytes > sizeof reference || count > 5 || reps > 15)
    return 0;
  for (int r = -1; r < reps; ++r) {
    for (int j = 0; j < count; ++j) {
      int i = (j + r + 1) % count;
      if (!ok[i])
        continue;
      unsigned char *out = stage_data(ids[c[i].count - 1]);
      if (r == -1 && i == 0)
        memset(out, 0xa5, bytes);
      else
        for (size_t w = 0; w < bytes; ++w)
          out[w] = ~reference[w];
      // Repeated dispatches amortize submission noise for narrow operations.
      for (int b = 0; b < 8; ++b) {
        if (weights)
          ids[1] = weights[b];
        if (stage_op(c[i].name, ids, c[i].count, p, c[i].groups, c[i].rows, 1,
                     c[i].threads)) {
          ok[i] = 0;
          break;
        }
      }
      if (ok[i] && stage_run() < 0)
        ok[i] = 0;
      double t = stage_gpu_seconds();
      stage_truncate_ops(0);
      if (!isfinite(t) || t <= 0)
        ok[i] = 0;
      if (i == 0 && r == -1)
        memcpy(reference, out, bytes);
      else if (memcmp(reference, out, bytes))
        ok[i] = 0;
      if (!ok[0])
        return 0;
      if (r >= 0)
        samples[i][r] = t;
    }
  }
  int winner = 0;
  for (int i = 0; i < count; ++i) {
    qsort(samples[i], reps, sizeof(double), compare);
    if (ok[i] && samples[i][reps / 2] < samples[winner][reps / 2] * 0.97)
      winner = i;
  }
  return c[winner].choice;
}

static int sweep(tune_plan *plan, int reps) {
  const size_t sizes[] = {65536, 2048 * 8192, 524288, 524288, 65536};
  uint32_t ids[5], state = 117;
  for (int i = 0; i < 5; i++) {
    int b = stage_buffer(sizes[i]);
    if (b < 0)
      return -1;
    ids[i] = b;
    uint16_t *v = stage_data(b);
    for (size_t j = 0; j < sizes[i] / 2; ++j) {
      state = state * 1664525u + 1013904223u;
      v[j] = i == 1 ? state >> 16
                    : ((state >> 16) & 0x807f) | (i ? 0x3a00 : 0x3e00);
    }
  }
  uint32_t weights[8] = {ids[1]};
  for (int i = 1; i < 8; ++i) {
    int b = stage_buffer(sizes[1]);
    if (b < 0)
      return -1;
    weights[i] = b;
    memcpy(stage_data(b), stage_data(ids[1]), sizes[1]);
  }
  const unsigned shapes[][2] = {{2048, 8192}, {2048, 4096}, {4096, 2048}};
  const char *names[] = {NULL, NULL, "affine_vector_n_2_q8_r2",
                         "affine_vector_three_q8_r2",
                         "affine_vector_four_q8_r2"};
  for (int i = 0; i < 3; ++i) {
    unsigned k = shapes[i][0], n = shapes[i][1], per = k == 4096 ? 4 : 2;
    uint32_t p[8] = {k, n, 8, 64};
    const char *one =
        per == 4 ? "affine_vector_rows_q8_r4" : "affine_vector_rows_q8_r2";
    for (unsigned r = 1; r <= 4; ++r) {
      unsigned width = r == 1 ? per : 2;
      candidate c[4] = {{"affine_split_q8", 5, n, 1, 128, 8}};
      unsigned j = r == 1;
      for (unsigned g = 2; g; g = g == 2 ? 1 : g == 1 ? 4 : 0)
        c[j++] = (candidate){
            r == 1 ? one : names[r], 5, n / (width * g), 1, 32 * g, (int)g};
      plan->projection[i][r] = race(c, j, ids, p, 2 * n * r, reps, weights);
      if (!plan->projection[i][r])
        return -1;
    }
  }

  uint32_t glu[] = {ids[0], ids[1], ids[2], ids[3],
                    ids[1], ids[2], ids[3], ids[4]};
  for (unsigned r = 1; r <= 8; ++r) {
    char name[40];
    snprintf(name, sizeof name, "moe_shared_glu_r%u", r);
    candidate c[] = {{name, 8, 256, 1, 64, 2},
                     {name, 8, 512, 1, 32, 1},
                     {name, 8, 128, 1, 128, 4}};
    plan->expert[r] = race(c, 3, glu, NULL, 1024 * r, reps, NULL);
    if (!plan->expert[r])
      return -1;
  }

  float *scores = stage_data(ids[1]);
  for (unsigned i = 0; i < 16384; ++i)
    scores[i] = (float)((i * 7919u) % 16384);
  uint32_t sel[] = {ids[1], ids[4]};
  for (int i = 0; i < 3; ++i) {
    unsigned n = (unsigned[]){2048, 8192, 16384}[i];
    uint32_t p[8] = {4 * n - 1, n};
    candidate c[] = {{"select_blocks_512", 2, 1, 1, 512, 1},
                     {"select_blocks", 2, 1, 1, 256, 2}};
    plan->selector[i] = race(c, 2, sel, p, 512 * 4, reps, NULL);
    if (!plan->selector[i])
      return -1;
  }
  return 0;
}

int tune_measure(tune_plan *plan, const char *path, int deep) {
  if (stage_thermal() >= 2)
    return -1;
  int rc = stage_open(path);
  if (rc)
    fprintf(stderr, "quench: %s\n", stage_open_error());
  else
    rc = sweep(plan, deep ? 15 : 5);
  stage_close();
  return stage_thermal() >= 2 ? -1 : rc;
}
