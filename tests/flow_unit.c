#include "../src/flow.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

// Backend handles are not float pointers. Solver execution must go through
// the callbacks in order and must not inspect or allocate backend storage.
typedef struct { unsigned id; float x; } buffer;
typedef struct { unsigned updates, mixes, calls, fail_on_call; } counts;

static int update(void *ctx, void *dst, const void *state, const void *v, size_t n, float h) {
  counts *trace = ctx;
  buffer *out = dst;
  const buffer *x = state, *value = v;
  assert(n == 1 && value->id != x->id);
  ++trace->updates;
  out->x = x->x - h * value->x;
  return 0;
}

static int mix(void *ctx, void *dst, const void *const *v, const float *w, size_t count, size_t n) {
  static const float expected[2][3] = {{1.5f, -.5f, 0}, {23.0f / 12, -16.0f / 12, 5.0f / 12}};
  counts *trace = ctx;
  buffer *out = dst;
  assert(n == 1 && count == (trace->mixes ? 3u : 2u));
  out->x = 0;
  for (size_t i = 0; i < count; ++i) {
    assert(w[i] == expected[count - 2][i]);
    out->x += w[i] * ((const buffer *)v[i])->x;
  }
  ++trace->mixes;
  return 0;
}

static int velocity(void *ctx, void *dst, const void *src, double t, size_t step, bool mid) {
  counts *trace = ctx;
  buffer *out = dst;
  const buffer *x = src;
  assert(t >= 0 && t <= 1 && x->id != out->id);
  if (++trace->calls == trace->fail_on_call)
    return 19;
  if (mid)
    assert(step == 0 && t == .875 && x->x == 3.875f);
  out->x = 1;
  return 0;
}

int main(void) {
  double grid[] = {1, .75, .5, .25, 0};
  buffer x = {0, 4}, scratch[] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}};
  void *handles[] = {&scratch[0], &scratch[1], &scratch[2], &scratch[3], &scratch[4]};
  counts trace = {0};
  const qf_buffer_ops ops = {update, mix};
  assert(!qf_solve(QF_AB3, grid, 4, 1, &x, handles, velocity, &trace, &ops, &trace));
  assert(fabsf(x.x - 3) < 1e-6f && trace.updates == 5 && trace.mixes == 3 && trace.calls == 5);
  x.x = 4;
  trace = (counts){.fail_on_call = 2};
  assert(qf_solve(QF_AB3, grid, 4, 1, &x, handles, velocity, &trace, &ops, &trace) == 19);
  assert(x.x == 4 && trace.updates == 1 && trace.calls == 2);
  trace = (counts){0};
  assert(!qf_solve(QF_EULER, grid, 4, 1, &x, handles, velocity, &trace, &ops, &trace));
  assert(x.x == 3 && trace.updates == 4 && trace.mixes == 0 && trace.calls == 4);
  grid[3] = grid[2];
  assert(qf_solve(QF_EULER, grid, 4, 1, &x, handles, velocity, &trace, &ops, &trace) == -1);
  assert(x.x == 3 && trace.updates == 4 && trace.calls == 4);
  assert(qf_times(grid, 4, 0) == -1 && qf_times(grid, 4, INFINITY) == -1);
  puts("flow C unit: opaque buffer backend, call order, and error propagation pass");
  return 0;
}
