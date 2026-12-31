// Qwen4's 8-bit prompt kernels (src/int8_direct.metal, src/hyper_int8.metal and
// src/delta_blocks.metal) against scalar code on synthetic data. Projections
// match it bit for bit. The hyper-connections and the DeltaNet scan are held to
// the exact result within a tolerance. Run it in a quench-build gpu window:
// make int8-direct-gpu-test.
//   int8_direct_gpu_test METALLIB
#undef NDEBUG
#include "../src/decode_graph.h"
#include "../src/int8_direct.h"
#include "../src/stage_device.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { G = 64, GUARD = 64, ODD = 6, PARAMS = 8 }; // weights start 6 bytes past an aligned place

static uint64_t state = 0x9e3779b97f4a7c15u;
static uint32_t random_u32(void) {
  state ^= state << 13, state ^= state >> 7, state ^= state << 17;
  return (uint32_t)(state >> 32);
}
static float uniform(void) { return (float)(random_u32() >> 8) * 0x1p-24f; }
static float gaussian(void) {
  return sqrtf(-2.0f * logf(uniform() + 0x1p-25f)) * cosf(6.2831853f * uniform());
}
static uint16_t to_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float from_bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static int buffer(size_t bytes) {
  int b = stage_buffer(bytes);
  assert(b >= 0);
  memset(stage_data((unsigned)b), 0xab, bytes);
  return b;
}
static void *data(int b) { return stage_data((unsigned)b); }

// size bytes in a file, bound from ODD past an aligned place: a checkpoint's
// tensors promise no more.
static int place(const void *bytes, size_t size) {
  FILE *file = tmpfile();
  assert(file && !fseek(file, ODD, SEEK_SET) && fwrite(bytes, 1, size, file) == size && !fflush(file));
  int all = stage_map_file(fileno(file), 0, size + ODD);
  assert(all >= 0);
  int v = stage_mapped_slice((unsigned)all, ODD, size);
  assert(v >= 0);
  fclose(file);
  return v;
}

static uint32_t added, finished; // operations
#define RUN(kernel, x, y, width, ids, ...)                                                      \
  run(kernel, (int[])ids, sizeof((int[])ids) / sizeof(int), (uint32_t[]){__VA_ARGS__},          \
      sizeof((uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t), x, y, width)
#define IDS(...) {__VA_ARGS__}
static void run(const char *kernel, const int *ids, size_t count, const uint32_t *params,
                size_t given, uint32_t x, uint32_t y, uint32_t width) {
  const qd_signature *s = qd_lookup(kernel);
  assert(s && s->count == count && given <= PARAMS);
  uint32_t bound[15], p[PARAMS] = {0};
  memcpy(p, params, given * 4);
  for (size_t i = 0; i < count; ++i)
    bound[i] = (uint32_t)ids[i];
  assert(!stage_op_with_read_mask(kernel, bound, (uint32_t)count, p, x, y, 1, width,
                                  ((1u << count) - 1u) & ~s->writes));
  ++added;
}
// stage_run would repeat the earlier ones too, on inputs that have changed.
static void finish(void) {
  assert(stage_run_range(finished, added) >= 0);
  finished = added;
}

// Rows with blocks that stress the rounding: zeros, one large value among small
// ones, a constant, tiny and huge magnitudes.
static void fill(uint16_t *x, size_t count) {
  for (size_t b = 0; b < count / G; ++b) {
    uint32_t kind = random_u32() % 12, outlier = random_u32() % G;
    float size = kind == 4 ? 1e-30f : ldexpf(1.0f, (int)(random_u32() % 9) - 4);
    for (uint32_t i = 0; i < G; ++i)
      x[b * G + i] = to_bf16(kind == 0   ? 0.0f
                             : kind == 1 ? (i == outlier ? 300.0f : gaussian() * 0.01f)
                             : kind == 2 ? -size
                                         : gaussian() * size);
  }
}

static float rounded(float v) { return from_bf16(to_bf16(v)); }
static float gate_probability(float x) { // src/bf16_gate.h
  float lower = rounded(1.0f / rounded(1.0f + rounded(expf(fabsf(x)))));
  return x < 0 ? lower : rounded(1.0f - lower);
}

typedef struct { float step, sum; int8_t code[G]; } block;
static block pack(const uint16_t *x) {
  block b = {0};
  float most = 0;
  int sum = 0;
  for (uint32_t i = 0; i < G; ++i)
    most = fmaxf(most, fabsf(from_bf16(x[i])));
  b.step = fmaxf(most * (1.0f / 127.0f), 0x1p-120f);
  for (uint32_t i = 0; i < G; ++i) {
    b.code[i] = (int8_t)fminf(fmaxf(rintf(from_bf16(x[i]) * (1.0f / b.step)), -127.0f), 127.0f);
    sum += b.code[i];
  }
  b.sum = b.step * (float)sum;
  return b;
}

typedef struct {
  uint32_t k, n, bits, group;
  uint8_t *code;
  uint16_t *scale, *bias;
  int w, s, b;
} matrix;

static matrix make(uint32_t k, uint32_t n, uint32_t bits, uint32_t group, float size) {
  size_t bytes = (size_t)k * n * bits / 8, groups = (size_t)n * (k / group);
  matrix m = {k, n, bits, group, malloc(bytes), malloc(groups * 2), malloc(groups * 2), 0, 0, 0};
  assert(m.code && m.scale && m.bias);
  for (size_t i = 0; i < bytes; ++i)
    m.code[i] = (uint8_t)random_u32();
  for (size_t i = 0; i < groups; ++i) {
    float s = (0.5f + uniform()) * size / (float)(1u << bits);
    m.scale[i] = to_bf16(s);
    m.bias[i] = to_bf16(-s * (float)(1u << (bits - 1)) + (uniform() - 0.5f) * size * 0.1f);
  }
  m.w = place(m.code, bytes), m.s = place(m.scale, groups * 2), m.b = place(m.bias, groups * 2);
  return m;
}
static void drop(matrix *m) { free(m->code), free(m->scale), free(m->bias); }
static uint32_t weight(const matrix *m, uint32_t j, uint32_t i) {
  size_t at = (size_t)j * m->k + i;
  return m->bits == 8 ? m->code[at] : m->code[at / 2] >> (at % 2 * 4) & 15u;
}
static double value(const matrix *m, uint32_t j, uint32_t i) {
  size_t at = (size_t)j * (m->k / m->group) + i / m->group;
  return weight(m, j, i) * (double)from_bf16(m->scale[at]) + from_bf16(m->bias[at]);
}

// One output in the kernels' order of FP32 operations.
static float product(const matrix *m, const block *x, uint32_t j) {
  float total = 0;
  for (uint32_t b = 0; b < m->k / G; ++b) {
    size_t at = (size_t)j * (m->k / m->group) + b * G / m->group;
    float s = from_bf16(m->scale[at]), z = from_bf16(m->bias[at]);
    int sum = 0, tally = 0;
    for (uint32_t i = 0; i < G; ++i) {
      int q = (int)weight(m, j, b * G + i);
      sum += q * (x[b].code[i] + (m->bits == 8 ? 128 : 0));
      tally += q;
    }
    if (m->bits == 8)
      total = fmaf(x[b].step, fmaf(s, (float)sum, -128.0f * s * (float)tally),
                   fmaf(z, x[b].sum, total));
    else
      total = fmaf(z, x[b].sum, fmaf(s * x[b].step, (float)sum, total));
  }
  return total;
}

static void unwritten(const uint16_t *y, size_t from, size_t count) {
  for (size_t i = from; i < from + count; ++i)
    assert(y[i] == 0xabab);
}

// The signed 256-input blocks of the single-scale path: one step per 256
// inputs of a row, and re-rounded weights with one scale per 256 weights.
typedef struct { float step; int8_t code[256]; } block256;
static block256 pack256(const uint16_t *x) {
  block256 b = {0};
  float most = 0;
  for (uint32_t i = 0; i < 256; ++i)
    most = fmaxf(most, fabsf(from_bf16(x[i])));
  b.step = fmaxf(most * (1.0f / 127.0f), 0x1p-120f);
  float inverse = 1.0f / b.step;
  for (uint32_t i = 0; i < 256; ++i)
    b.code[i] = (int8_t)fminf(fmaxf(rintf(from_bf16(x[i]) * inverse), -127.0f), 127.0f);
  return b;
}
static void requant256(const matrix *m, int8_t *q, float *steps) {
  for (uint32_t j = 0; j < m->n; ++j)
    for (uint32_t b = 0; b < m->k / 256; ++b) {
      float w[256], most = 0;
      for (uint32_t i = 0; i < 256; ++i) {
        size_t at = (size_t)j * (m->k / m->group) + (b * 256 + i) / m->group;
        w[i] = (float)weight(m, j, b * 256 + i) * from_bf16(m->scale[at]) + from_bf16(m->bias[at]);
        most = fmaxf(most, fabsf(w[i]));
      }
      float step = fmaxf(most * (1.0f / 127.0f), 0x1p-120f), inverse = 1.0f / step;
      steps[b * m->n + j] = step;
      for (uint32_t i = 0; i < 256; ++i)
        q[(size_t)j * m->k + b * 256 + i] =
            (int8_t)fminf(fmaxf(rintf(w[i] * inverse), -127.0f), 127.0f);
    }
}
static float product256(const int8_t *q, const float *scales, const block256 *x, uint32_t j,
                        uint32_t k, uint32_t n) {
  float total = 0;
  for (uint32_t b = 0; b < k / 256; ++b) {
    int sum = 0;
    for (uint32_t i = 0; i < 256; ++i)
      sum += (int)q[(size_t)j * k + b * 256 + i] * x[b].code[i];
    total = fmaf(x[b].step * scales[b * n + j], (float)sum, total);
  }
  return total;
}

static void dense256(uint32_t k, uint32_t n, uint32_t m, uint32_t group) {
  matrix w = make(k, n, 8, group, 0.06f);
  uint32_t rows = (m + 63) / 64 * 64;
  int x = buffer((size_t)k * m * 2), codes = buffer((size_t)k * rows),
      steps = buffer((size_t)(k / 256) * rows * 4), q = buffer((size_t)k * n),
      scales = buffer((size_t)(k / 256) * n * 4), y = buffer((size_t)n * (m + GUARD) * 2);
  fill(data(x), (size_t)k * m);
  RUN("int8_direct_requant256", k / 256, n, 256, IDS(w.w, w.s, w.b, q, scales), k, n, group);
  RUN("int8_direct_pack256", k / 256, m, 32, IDS(x, codes, steps), k, rows);
  RUN("int8_direct_q8_256", n / 64, rows / 64, 128, IDS(codes, q, scales, y, steps), k, n, m, rows);
  finish();
  int8_t *want_q = malloc((size_t)k * n);
  float *want_s = malloc((size_t)(k / 256) * n * 4);
  assert(want_q && want_s);
  requant256(&w, want_q, want_s);
  assert(!memcmp(data(q), want_q, (size_t)k * n));
  assert(!memcmp(data(scales), want_s, (size_t)(k / 256) * n * 4));
  const uint8_t *c = data(codes);
  const float *s = data(steps);
  const uint16_t *in = data(x), *out = data(y);
  block256 *b = malloc(k / 256 * sizeof *b);
  assert(b);
  double error = 0, norm = 0;
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t g = 0; g < k / 256; ++g) {
      b[g] = pack256(in + (size_t)r * k + g * 256);
      for (uint32_t i = 0; i < 256; ++i)
        assert((int8_t)c[(size_t)r * k + g * 256 + i] == b[g].code[i]);
      assert(s[(size_t)g * rows + r] == b[g].step);
    }
    for (uint32_t j = 0; j < n; ++j) {
      float want = product256(want_q, want_s, b, j, k, n);
      if (to_bf16(want) != out[(size_t)r * n + j]) {
        printf("dense256 k %u n %u m %u g%u row %u output %u: %g, expected %g\n", k, n, m, group, r,
               j, from_bf16(out[(size_t)r * n + j]), want);
        assert(0);
      }
      double exact = 0;
      for (uint32_t i = 0; i < k; ++i)
        exact += from_bf16(in[(size_t)r * k + i]) * value(&w, j, i);
      error += (want - exact) * (want - exact), norm += exact * exact;
    }
  }
  unwritten(out, (size_t)n * m, (size_t)n * GUARD);
  printf("dense256 k %4u n %4u m %3u g%-3u: all outputs match, relative error %.1e\n", k, n, m,
         group, sqrt(error / norm));
  free(b), free(want_q), free(want_s);
  drop(&w);
}

// Times the 64-input and 256-input dense products on the same shapes.
static void bench256(uint32_t k, uint32_t n, uint32_t m) {
  matrix w = make(k, n, 8, 64, 0.06f);
  uint32_t rows = (m + 63) / 64 * 64;
  int x = buffer((size_t)k * m * 2), codes = buffer((size_t)k * rows),
      steps = buffer((size_t)rows * (k / G) * 8), tables = buffer((size_t)n * (k / G) * 12),
      y = buffer((size_t)n * (m + GUARD) * 2),
      q = buffer((size_t)k * n), scales = buffer((size_t)(k / 256) * n * 4),
      codes256 = buffer((size_t)k * rows), steps256 = buffer((size_t)(k / 256) * rows * 4);
  fill(data(x), (size_t)k * m);
  RUN("int8_direct_requant256", k / 256, n, 256, IDS(w.w, w.s, w.b, q, scales), k, n, 64);
  RUN("int8_direct_pack", k / 256, m, 32, IDS(x, codes, steps), k, rows);
  RUN("int8_direct_columns", (n * (k / G) + 127) / 128, 1, 128, IDS(w.w, w.s, w.b, tables), k, n, 64);
  RUN("int8_direct_pack256", k / 256, m, 32, IDS(x, codes256, steps256), k, rows);
  finish();
  const int REPS = 10;
  for (int pass = 0; pass < 2; ++pass) {
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      RUN("int8_direct_q8", n / 64, rows / 64, 128, IDS(codes, w.w, tables, y, steps), k, n, m, rows);
    double t = stage_run_range(finished, added);
    assert(t >= 0);
    finished = added;
    if (pass)
      printf("BENCH q8     k=%5u n=%5u m=%4u: %6.3f ms\n", k, n, m, t * 1e3 / REPS);
  }
  for (int pass = 0; pass < 2; ++pass) {
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      RUN("int8_direct_q8_256", n / 64, rows / 64, 128, IDS(codes256, q, scales, y, steps256), k, n, m, rows);
    double t = stage_run_range(finished, added);
    assert(t >= 0);
    finished = added;
    if (pass)
      printf("BENCH q8_256 k=%5u n=%5u m=%4u: %6.3f ms\n", k, n, m, t * 1e3 / REPS);
  }
  drop(&w);
}

static void dense(uint32_t k, uint32_t n, uint32_t m, uint32_t group) {
  matrix w = make(k, n, 8, group, 0.06f);
  uint32_t rows = (m + 63) / 64 * 64;
  int x = buffer((size_t)k * m * 2), codes = buffer((size_t)k * rows),
      steps = buffer((size_t)rows * (k / G) * 8), tables = buffer((size_t)n * (k / G) * 12),
      y = buffer((size_t)n * (m + GUARD) * 2);
  fill(data(x), (size_t)k * m);
  RUN("int8_direct_pack", k / 256, m, 32, IDS(x, codes, steps), k, rows);
  RUN("int8_direct_columns", (n * (k / G) + 127) / 128, 1, 128,
      IDS(w.w, w.s, w.b, tables), k, n, group);
  RUN("int8_direct_q8", n / 64, rows / 64, 128, IDS(codes, w.w, tables, y, steps), k, n, m, rows);
  finish();
  const uint8_t *c = data(codes);
  const float *s = data(steps);
  const uint16_t *in = data(x), *out = data(y);
  block *b = malloc(k / G * sizeof *b);
  double error = 0, norm = 0;
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t g = 0; g < k / G; ++g) {
      b[g] = pack(in + (size_t)r * k + g * G);
      for (uint32_t i = 0; i < G; ++i)
        assert(c[(size_t)r * k + g * G + i] == b[g].code[i] + 128);
      const float *at = s + ((size_t)g * rows + r) * 2;
      assert(at[0] == b[g].step && at[1] == b[g].sum);
    }
    for (uint32_t j = 0; j < n; ++j) {
      float want = product(&w, b, j), got = from_bf16(out[(size_t)r * n + j]);
      if (to_bf16(want) != out[(size_t)r * n + j]) {
        printf("dense k %u n %u m %u g%u row %u output %u: %g, expected %g\n", k, n, m, group, r, j,
               got, want);
        assert(0);
      }
      double exact = 0;
      for (uint32_t i = 0; i < k; ++i)
        exact += from_bf16(in[(size_t)r * k + i]) * value(&w, j, i);
      error += (want - exact) * (want - exact), norm += exact * exact;
    }
  }
  unwritten(out, (size_t)n * m, (size_t)n * GUARD);
  printf("dense k %4u n %4u m %3u g%-3u: all outputs match, relative error %.1e\n", k, n, m, group,
         sqrt(error / norm));
  assert(sqrt(error / norm) < 0.02);
  free(b);
  drop(&w);
}

// Five tiles of four experts' rows: runs of 64, 48, 16 and 32 rows, whose
// inputs come from scattered places.
static void experts(uint32_t k, uint32_t n, uint32_t mode) {
  enum { EXPERTS = 5, ROWS = 90 };
  const uint32_t tile = mode == 2 ? 16 : 32, most = 64 / tile, size[] = {most, most - 1, 1, 2};
  uint32_t capacity = 0, owner[16], runs[8] = {4};
  for (uint32_t i = 0; i < 4; ++i) {
    runs[1 + i] = capacity | size[i] << 24;
    for (uint32_t t = 0; t < size[i]; ++t)
      owner[capacity++] = (i * 3 + 1) % EXPERTS;
  }
  capacity *= tile;
  matrix gate = make(k, n * EXPERTS, 4, 64, 0.1f), up = make(k, n * EXPERTS, 4, 64, 0.1f);
  int x = buffer((size_t)ROWS * k * 2), codes = buffer((size_t)(ROWS + 64) * k),
      steps = buffer((size_t)(ROWS + 64) * (k / G) * 8), to = buffer(sizeof owner), list = buffer(sizeof runs),
      source = buffer(capacity * 4), folded = buffer((size_t)(capacity + GUARD) * n * 2),
      y = buffer((size_t)(capacity + GUARD) * n * 2);
  fill(data(x), (size_t)ROWS * k);
  memcpy(data(to), owner, sizeof owner), memcpy(data(list), runs, sizeof runs);
  uint32_t *from = data(source);
  for (uint32_t i = 0; i < capacity; ++i)
    from[i] = random_u32() % ROWS;
  RUN("int8_direct_pack_routed", (k + 255) / 256, ROWS, 32, IDS(x, codes, steps), k, ROWS);
  RUN("int8_direct_q4_glu", n / 32, 6, 128,
      IDS(codes, gate.w, gate.s, gate.b, folded, to, list, up.w, up.s,
          up.b, source, steps), k, n, capacity, 64, mode);
  finish();
  // The down product takes its rows in tile order: only the first ROWS exist here.
  uint32_t short_runs[8] = {1, runs[1]};
  memcpy(data(list), short_runs, sizeof short_runs);
  RUN("int8_direct_q4", n / 64, 6, 128,
      IDS(codes, gate.w, gate.s, gate.b, y, to, list, steps), k, n, capacity, 64, mode);
  finish();

  const uint16_t *in = data(x), *glu = data(folded), *out = data(y);
  block *b = malloc(k / G * sizeof *b);
  size_t near = 0, checked = 0;
  for (uint32_t r = 0; r < capacity; ++r) {
    uint32_t first = owner[r / tile] * n;
    for (uint32_t g = 0; g < k / G; ++g)
      b[g] = pack(in + (size_t)from[r] * k + g * G);
    for (uint32_t j = 0; j < n; ++j, ++checked) {
      float a = rounded(product(&gate, b, first + j)), v = rounded(product(&up, b, first + j)),
            want = rounded(a * gate_probability(a)) * v,
            got = from_bf16(glu[(size_t)r * n + j]);
      // exp may round either way, which moves the last bits of the fold.
      if (to_bf16(want) != glu[(size_t)r * n + j]) {
        ++near;
        if (fabsf(got - want) > ldexpf(fabsf(want), -6) && fabsf(want) > 0x1p-100f) {
          printf("glu row %u output %u: %g, expected %g\n", r, j, got, want);
          assert(0);
        }
      }
    }
    if (r >= (runs[1] >> 24) * tile)
      continue;
    for (uint32_t g = 0; g < k / G; ++g)
      b[g] = pack(in + (size_t)r * k + g * G);
    for (uint32_t j = 0; j < n; ++j)
      if (to_bf16(product(&gate, b, first + j)) != out[(size_t)r * n + j]) {
        printf("expert row %u output %u: %g, expected %g\n", r, j, from_bf16(out[(size_t)r * n + j]),
               product(&gate, b, first + j));
        assert(0);
      }
  }
  assert(near * 20 < checked);
  unwritten(glu, (size_t)capacity * n, (size_t)n * GUARD);
  unwritten(out, (size_t)(runs[1] >> 24) * tile * n, (size_t)n * GUARD);
  printf("experts k %4u n %3u runs of %u: %zu outputs match, %zu folds differ in the last bits\n", k, n,
         tile, checked, near);
  free(b);
  drop(&gate), drop(&up);
}

static double relative(const double *want, const uint16_t *got, size_t count) {
  double error = 0, norm = 0;
  for (size_t i = 0; i < count; ++i) {
    double d = from_bf16(got[i]) - want[i];
    assert(isfinite(d));
    error += d * d, norm += want[i] * want[i];
  }
  return sqrt(error / norm);
}

static void hyper(uint32_t m) {
  enum { H = 2048, K = 4 * H, LOW = 256 };
  matrix inject = make(K, 4, 8, 64, 0.05f), up = make(LOW, K, 8, 64, 0.3f);
  uint32_t rows = (m + 63) / 64 * 64;
  int x = buffer((size_t)m * K * 2), branch = buffer((size_t)m * H * 2), gate = buffer(m * 8),
      merged = buffer((size_t)m * K * 2), codes = buffer((size_t)rows * K),
      steps = buffer((size_t)rows * (K / G) * 8), factor = buffer(m * 16), parts = buffer(m * 64),
      gates = buffer((m + GUARD) * 8), low = buffer((size_t)m * LOW * 2), mix = buffer((size_t)rows * LOW),
      mix_steps = buffer((size_t)rows * (LOW / G) * 8), tables = buffer((size_t)K * (LOW / G) * 12),
      y = buffer((size_t)(m + GUARD) * H * 2);
  uint16_t *norms = malloc(K * 2), *in = data(x), *add = data(branch), *g = data(gate), *l = data(low);
  for (size_t i = 0; i < (size_t)m * K; ++i)
    in[i] = to_bf16(gaussian() * 3.0f);
  for (size_t i = 0; i < (size_t)m * H; ++i)
    add[i] = to_bf16(gaussian());
  for (uint32_t i = 0; i < m * 4; ++i)
    g[i] = to_bf16(uniform() * 2.0f);
  for (uint32_t i = 0; i < K; ++i)
    norms[i] = to_bf16(uniform() - 0.5f);
  for (size_t i = 0; i < (size_t)m * LOW; ++i)
    l[i] = to_bf16(gaussian());
  int norm = place(norms, K * 2);
  RUN("hc_merge_int8", m * 4, 1, 256,
      IDS(x, branch, gate, norm, merged, codes, steps, factor, inject.w, inject.s,
          inject.b, parts), rows, 4);
  RUN("hc_inject_int8", (m + 127) / 128, 1, 128, IDS(parts, gates), m);
  RUN("int8_direct_pack", 1, m, 32, IDS(low, mix, mix_steps), LOW, rows);
  RUN("int8_direct_columns", (K * (LOW / G) + 127) / 128, 1, 128,
      IDS(up.w, up.s, up.b, tables), LOW, K, 64);
  RUN("hc_up_int8", H / 64, rows / 64, 128,
      IDS(mix, up.w, tables, mix_steps, merged, norm, factor, y), m, rows);
  finish();

  double *want = calloc((size_t)m * H, sizeof *want), *want_gate = calloc(m * 4, sizeof *want_gate);
  uint16_t *normal = malloc(K * 2);
  const uint8_t *c = data(codes);
  const float *s = data(steps);
  size_t off = 0;
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t t = 0; t < 4; ++t) {
      double sum = 0;
      const uint16_t *out = (const uint16_t *)data(merged) + ((size_t)r * 4 + t) * H;
      for (uint32_t i = 0; i < H; ++i) {
        float part = from_bf16(to_bf16(from_bf16(add[(size_t)r * H + i]) * from_bf16(g[r * 4 + t])));
        assert(out[i] == to_bf16(from_bf16(in[((size_t)r * 4 + t) * H + i]) + part));
        sum += (double)from_bf16(out[i]) * from_bf16(out[i]);
      }
      double inverse = 1.0 / sqrt(sum / H + 1e-6);
      for (uint32_t i = 0; i < H; ++i)
        normal[t * H + i] = to_bf16((float)(from_bf16(out[i]) * inverse * (1.0 + from_bf16(norms[t * H + i]))));
    }
    for (uint32_t b = 0; b < K / G; ++b) {
      block p = pack(normal + b * G);
      assert(fabsf(s[((size_t)b * rows + r) * 2] - p.step) <= p.step * 0.01f);
      for (uint32_t i = 0; i < G; ++i) {
        int d = c[(size_t)r * K + b * G + i] - 128 - p.code[i];
        assert(abs(d) <= 1);
        off += d != 0;
      }
    }
    for (uint32_t n = 0; n < 4; ++n) {
      double sum = 0;
      for (uint32_t i = 0; i < K; ++i)
        sum += from_bf16(normal[i]) * value(&inject, n, i);
      want_gate[r * 4 + n] = 2.0 / (1.0 + exp(-0.25 * sum));
    }
    for (uint32_t i = 0; i < H; ++i)
      for (uint32_t t = 0; t < 4; ++t) {
        double sum = 0;
        for (uint32_t j = 0; j < LOW; ++j)
          sum += from_bf16(l[(size_t)r * LOW + j]) * value(&up, t * H + i, j);
        want[(size_t)r * H + i] += from_bf16(normal[t * H + i]) / (1.0 + exp(-sum)) / 4.0;
      }
  }
  double mixed = relative(want, data(y), (size_t)m * H), injected = relative(want_gate, data(gates), m * 4);
  printf("hyper-connections m %3u: merge exact, %zu of %zu codes one step off, injection %.1e, mix %.1e\n",
         m, off, (size_t)m * K, injected, mixed);
  assert(off * 50 < (size_t)m * K && mixed < 0.01 && injected < 0.01);
  unwritten(data(y), (size_t)m * H, (size_t)H * GUARD);
  unwritten(data(gates), m * 4, GUARD * 4);
  free(normal), free(want), free(want_gate), free(norms);
  drop(&inject), drop(&up);
}

// Two scans in a row, so that the second starts from a state.
static void delta(uint32_t m) {
  enum { ROW = 8192, HEADS = 32, D = 128 };
  int qkv = buffer((size_t)m * ROW * 2), gates = buffer((size_t)m * HEADS * 8),
      solved = buffer((size_t)(m / 16) * HEADS * 1152), a = buffer((size_t)HEADS * D * D * 4),
      b = buffer((size_t)HEADS * D * D * 4), y = buffer((size_t)(m + GUARD) * 4096 * 2);
  double *s = calloc((size_t)HEADS * D * D, sizeof *s), *want = calloc((size_t)m * 4096, sizeof *want);
  memset(data(a), 0, (size_t)HEADS * D * D * 4);
  uint16_t *in = data(qkv);
  float *gate = data(gates);
  for (int turn = 0; turn < 2; ++turn) {
    int prior = turn ? b : a, next = turn ? a : b;
    for (uint32_t r = 0; r < m; ++r) {
      for (uint32_t i = 0; i < ROW; ++i) // queries and keys are unit vectors
        in[(size_t)r * ROW + i] = to_bf16(gaussian() * (i < 4096 ? 0.0884f : 1.0f));
      for (uint32_t h = 0; h < HEADS; ++h)
        gate[((size_t)r * HEADS + h) * 2] = 0.9f + 0.1f * uniform(),
        gate[((size_t)r * HEADS + h) * 2 + 1] = uniform();
    }
    for (uint32_t r = 0; r < m; ++r)
      for (uint32_t h = 0; h < HEADS; ++h) {
        const uint16_t *q = in + (size_t)r * ROW + h / 2 * D, *k = q + 2048,
                       *v = in + (size_t)r * ROW + 4096 + h * D;
        double decay = gate[((size_t)r * HEADS + h) * 2], beta = gate[((size_t)r * HEADS + h) * 2 + 1];
        for (uint32_t i = 0; i < D; ++i) {
          double *line = s + ((size_t)h * D + i) * D, seen = 0, read = 0;
          for (uint32_t j = 0; j < D; ++j)
            line[j] *= decay, seen += line[j] * from_bf16(k[j]);
          double e = beta * (from_bf16(v[i]) - seen);
          for (uint32_t j = 0; j < D; ++j)
            line[j] += e * from_bf16(k[j]), read += line[j] * from_bf16(q[j]);
          want[(size_t)r * 4096 + h * D + i] = read;
        }
      }
    RUN("delta_blocks_solve", 16, m / 16, 32, IDS(qkv, gates, solved), 0);
    RUN("delta_blocks_scan", 8, 32, 32, IDS(qkv, solved, prior, next, y), m / 16);
    if (m % 16)
      RUN("delta_scan_prefill_4", 16, 32, 32, IDS(qkv, gates, next, next, y), m, m / 16 * 16);
    finish();
    double error = 0, norm = 0, read = relative(want, data(y), (size_t)m * 4096);
    const float *got = data(next);
    for (size_t i = 0; i < (size_t)HEADS * D * D; ++i)
      error += (got[i] - s[i]) * (got[i] - s[i]), norm += s[i] * s[i];
    printf("DeltaNet m %3u turn %d: read %.1e, state %.1e\n", m, turn, read, sqrt(error / norm));
    assert(read < 0.01 && sqrt(error / norm) < 0.01);
  }
  unwritten(data(y), (size_t)m * 4096, (size_t)GUARD * 4096);
  free(s), free(want);
}

int main(int argc, char **argv) {
  assert((argc == 2 || (argc == 3 && !strcmp(argv[2], "--bench"))) && !qd_direct_register());
  if (argc == 3) {
    assert(!stage_open(argv[1]));
    added = finished = 0;
    const char *names[16];
    uint32_t count = 0;
    while ((names[count] = qd_direct_kernel(count)))
      ++count;
    assert(!stage_compile_pipelines(names, count));
    // Qwen4's dense shapes: attention and DeltaNet projections, then the shared expert.
    bench256(2048, 8192, 64), bench256(2048, 8192, 2048), bench256(4096, 2048, 64),
        bench256(4096, 2048, 2048), bench256(2048, 512, 64), bench256(512, 2048, 64);
    stage_close();
    return 0;
  }
  for (int part = 0; part < 4; ++part) {
    assert(!stage_open(argv[1]));
    added = finished = 0;
    const char *names[16];
    uint32_t count = 0;
    while ((names[count] = qd_direct_kernel(count)))
      ++count;
    names[count++] = "delta_scan_prefill_4";
    assert(!stage_compile_pipelines(names, count));
    if (part == 0) {
      dense(512, 128, 64, 64), dense(256, 192, 65, 64), dense(512, 64, 127, 128), dense(2048, 64, 100, 64);
      dense256(512, 128, 64, 64), dense256(256, 192, 65, 64), dense256(512, 64, 127, 128),
          dense256(2048, 64, 100, 64), dense256(2048, 512, 64, 128);
    } else if (part == 1) {
      experts(512, 64, 2), experts(2048, 128, 2), experts(512, 64, 1);
    } else if (part == 2) {
      hyper(64), hyper(70), hyper(129);
    } else {
      delta(64), delta(69), delta(95);
    }
    stage_close();
  }
  puts("8-bit prompt kernels of Qwen4 pass");
}
