// Offline-fitted greedy selector for the fixed-token width experiment.
#ifndef QUENCH_WIDTH_ROUTER_H
#define QUENCH_WIDTH_ROUTER_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  double weights[8], costs[6], penalty;
  int fitted;
} width_model;

// One versioned record, with all times expressed in the same units.
static inline int width_read(width_model *model, FILE *file) {
  width_model m = {0};
  char version[16], extra;
  if (fscanf(file, "%15s", version) != 1 || strcmp(version, "width-v1"))
    return -1;
  for (unsigned i = 0; i < 8; ++i) {
    if (fscanf(file, "%lf", &m.weights[i]) != 1 || !(fabs(m.weights[i]) <= 100))
      return -1;
    m.fitted |= m.weights[i] != 0;
  }
  for (unsigned i = 0; i < 6; ++i)
    if (fscanf(file, "%lf", &m.costs[i]) != 1 || !(m.costs[i] > 0 && m.costs[i] < 1e6))
      return -1;
  if (fscanf(file, "%lf", &m.penalty) != 1 || !(m.penalty >= 0 && m.penalty < 1e6) ||
      fscanf(file, " %c", &extra) != EOF || ferror(file))
    return -1;
  *model = m;
  return 0;
}

// Each slot is conditional on all previous drafts being accepted. The
// current proposal is complete, but target verification has not run yet.
static inline unsigned width_choose(const width_model *m, const float *conf,
                                    unsigned pre, unsigned cap, unsigned stock) {
  if (cap != 8 || pre < 3 || pre > 8)
    return stock;
  double mean = 0;
  for (unsigned i = 0; i < 7; ++i) {
    if (!(conf[i] >= 0 && conf[i] <= 1))
      return stock;
    mean += conf[i];
  }
  mean /= 7;
  double reach = 1, expected = 1, best = -1, prefix = 0;
  unsigned width = 3;
  for (unsigned i = 0; i < 7; ++i) {
    double p = conf[i], q = 0.95 * p;
    if (m->fitted) {
      q = fmax(1e-6, fmin(1 - 1e-6, q));
      double base = log(q / (1 - q));
      double x[] = {1, base, p, p * p, i / 6.0, conf[0], i ? prefix / i : p, mean};
      double delta = 0;
      for (unsigned k = 0; k < 8; ++k)
        delta += m->weights[k] * x[k];
      q = 1 / (1 + exp(-(base + delta)));
    }
    prefix += p;
    reach *= q;
    expected += reach;
    unsigned rows = i + 2;
    if (rows < 3)
      continue;
    double cost = m->costs[rows - 3] + (rows != pre ? m->penalty : 0);
    double rate = expected / cost;
    if (rate > best)
      best = rate, width = rows;
  }
  return width;
}

#endif
