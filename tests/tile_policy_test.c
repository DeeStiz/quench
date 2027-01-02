#include "../src/tile_policy.h"
#include "../src/tile_qualification.h"
#include <assert.h>
#include <stdlib.h>

// The wide affine kernels in plain C, enough to run their qualification
// without a GPU. Other kernels fail to encode. A grouped run of fault_limit
// rows leaves fault_row unwritten.
static void *buffers[10];
static unsigned buffer_count, last_rows, fault_limit, fault_row, wrong_expert, swap_parts;
// XOR these into the channel and input of a weight's code and into the index
// of its scale and bias, after masking that index.
static struct { unsigned channel, input, table, mask; } wrong = {.mask = ~0u};

int stage_buffer(size_t bytes) {
  buffers[buffer_count] = calloc(1, bytes);
  return (int)buffer_count++;
}
void *stage_data(unsigned index) { return buffers[index]; }
double stage_run(void) { return 0; }
double stage_gpu_seconds(void) { return last_rows; }
void stage_truncate_ops(uint32_t count) { (void)count; }

static float bf_float(uint16_t v) {
  uint32_t bits = (uint32_t)v << 16;
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

static float project(const uint16_t *x, const uint32_t *ids, unsigned channel,
                     unsigned bits, unsigned k, unsigned begin, unsigned end) {
  const uint32_t *codes = buffers[ids[0]];
  const uint16_t *scales = buffers[ids[1]], *biases = buffers[ids[2]];
  float sum = 0;
  for (unsigned i = begin; i < end; ++i) {
    unsigned at = (channel ^ wrong.channel) * k + (i ^ wrong.input);
    unsigned entry = ((channel * k + i) / 64 & wrong.mask) ^ wrong.table;
    unsigned code = codes[at * bits / 32] >> at * bits % 32 & ((1u << bits) - 1);
    sum += bf_float(x[i]) * ((float)code * bf_float(scales[entry]) + bf_float(biases[entry]));
  }
  return sum;
}

int stage_op(const char *kernel, const uint32_t *ids, uint32_t count, const uint32_t *p,
             uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (strncmp(kernel, "affine_staged_q", 15))
    return -1;
  unsigned bits = (unsigned)kernel[15] - '0', k = p[0], n = p[1], parts = p[5];
  int glu = strstr(kernel, "_glu") != NULL, dual = strstr(kernel, "_dual32") != NULL;
  assert(width == 128 && gz == parts && gx * (dual ? 32 : 64) == n && p[3] == 64);
  assert(count == (dual ? 11u : glu ? 10u : 7u));
  const uint32_t *owner = buffers[ids[5]], *runs = buffers[ids[6]];
  last_rows = p[2] * parts;
  for (unsigned g = 0; g < gy * parts; ++g) {
    unsigned part = g / gy, row = g % gy * 64, limit = p[2] - row < 64 ? p[2] - row : 64, expert = 0;
    if (p[4]) {
      if (g >= runs[0])
        continue;
      unsigned tile = 32 / p[4], first = runs[1 + g] & 0xffffffu;
      row = first * tile;
      limit = ((runs[1 + g] >> 24) & 0xfu) * tile;
      expert = owner[first] - (wrong_expert && owner[first]);
    }
    for (unsigned r = row; r < row + limit; ++r) {
      if (p[4] == 2 && limit == fault_limit && r - row == fault_row)
        continue;
      unsigned input = dual ? ((uint32_t *)buffers[ids[10]])[r] : r;
      const uint16_t *x = (uint16_t *)buffers[ids[0]] + input * k;
      for (unsigned c = 0; c < n; ++c) {
        float v = project(x, ids + 1, expert * n + c, bits, k, part * (k / parts), (part + 1) * (k / parts));
        if (glu) // The sigmoid of every fixture's gate rounds to 1.
          v = v >= 20 ? v * project(x, ids + 7, expert * n + c, bits, k, 0, k) : 0;
        if (parts > 1)
          ((float *)buffers[ids[4]])[((part ^ swap_parts) * p[2] + r) * n + c] = v;
        else
          ((uint16_t *)buffers[ids[4]])[r * n + c] = tile_bf(v);
      }
    }
  }
  return 0;
}

static unsigned qualify(double *seconds) {
  unsigned passed = tile_qualify(1, seconds);
  while (buffer_count)
    free(buffers[--buffer_count]);
  return passed;
}

static void qualification_test(void) {
  const unsigned staged = 1u << QD_STAGED4 | 1u << QD_STAGED8;
  const unsigned grouped = 1u << QD_WIDE4 | 1u << QD_WIDE8 | 1u << QD_GLU | 1u << QD_DUAL;
  double seconds[QD_GROUPS + 1] = {0};
  assert(qualify(seconds) == (staged | grouped));
  // The timed dispatch is still the short one.
  assert(seconds[QD_STAGED4] == 32 && seconds[QD_STAGED8] == 32);
  assert(seconds[QD_WIDE4] == 64 && seconds[QD_WIDE8] == 64);
  assert(seconds[QD_GLU] == 32 && seconds[QD_DUAL] == 32);
  fputs("Expect a mismatch from each fault below.\n", stderr);
  // {rows in the run's tiles, unwritten row, whether that row is real}
  const unsigned faults[][3] = {{16, 4, 1}, {16, 11, 1}, {32, 19, 1}, {48, 32, 1}, {64, 63, 1},
                                {16, 12, 0}, {32, 24, 0}, {48, 40, 0}};
  for (unsigned i = 0; i < sizeof faults / sizeof *faults; ++i) {
    fault_limit = faults[i][0];
    fault_row = faults[i][1];
    assert(qualify(NULL) == (faults[i][2] ? staged : staged | grouped));
  }
  fault_limit = 0;
  wrong_expert = 1;
  assert(qualify(NULL) == staged);
  wrong_expert = 0;
  swap_parts = 1;
  assert(qualify(NULL) == (1u << QD_GLU | 1u << QD_DUAL));
  swap_parts = 0;
  // Codes from a neighbouring strip of channels or span of inputs, and tables
  // from another group or strip or always from the first entry.
  const unsigned places[][4] = {{8, 0, 0, ~0u}, {16, 0, 0, ~0u}, {32, 0, 0, ~0u}, {0, 64, 0, ~0u},
                                {0, 128, 0, ~0u}, {0, 256, 0, ~0u}, {0, 0, 1, ~0u},
                                {0, 0, 16 * TILE_K / 64, ~0u}, {0, 0, 0, 0}};
  for (unsigned i = 0; i < sizeof places / sizeof *places; ++i) {
    memcpy(&wrong, places[i], sizeof wrong);
    assert(!qualify(NULL));
  }
  // The first expert's tables. Only the grouped fixtures have others.
  memcpy(&wrong, (unsigned[]){0, 0, 0, TILE_N * TILE_K / 64 - 1}, sizeof wrong);
  assert(qualify(NULL) == staged);
  wrong.mask = ~0u;
}

int main(void) {
  qualification_test();
  assert(qd_tile_choice(0, 0, 1, 2) == QD_TILE_NONE);
  assert(qd_tile_choice(0, 1, 1, 99) == QD_TILE_SIMD);
  assert(qd_tile_choice(1, 0, 99, 1) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 100, 96) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 100, 94) == QD_TILE_SIMD);
  assert(qd_tile_choice(1, 1, NAN, 1) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 1, 0) == QD_TILE_NATIVE);
  double n[QD_GROUPS + 1] = {0, 1, 2, 3, 4, 5, 6}, s[QD_GROUPS + 1] = {0, 2, 3, 4, 5, 6, 7};
  for (unsigned i = 0; i < QD_GROUPS; ++i) {
    unsigned bit = 1u << i;
    assert(qd_tile_group(qd_group_names[i]) == i);
    assert(qd_select_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES, 0, n, s) == bit);
    assert(qd_select_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES ^ bit, 0, n, s) > QD_ALL_TILES);
  }
  assert(qd_tile_group("attention_bf16_probs") == QD_ATTN);
  assert(qd_tile_group("affine_staged_q4_glu") == QD_GLU);
  assert(qd_tile_group("affine_staged_q4_glu_dense32") == QD_DUAL);
  assert(qd_tile_group("other") == QD_LAYOUT);
  n[0] = 1;
  s[0] = 0.8;
  assert(qd_select_routes(QD_ALL_TILES ^ 1, QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << QD_GROUPS));
  assert(qd_select_routes(QD_ALL_TILES ^ 1, QD_ALL_TILES, 1, n, s) == 1);
  // Slow scalar kernels for many rows are a reason to try four. Matrix ones,
  // and scalar ones for a few rows, are not.
  assert(!qd_wide_prefill_slow(0) && !qd_wide_prefill_slow(QD_ALL_TILES << QD_GROUPS));
  assert(!qd_wide_prefill_slow(1u << QD_SHORT4 | 1u << QD_TINY8 | 1u << QD_ATTN | 1u << QD_SPLIT));
  assert(qd_wide_prefill_slow(1) && qd_wide_prefill_slow(1u << QD_GLU | 1u << (QD_STAGED4 + QD_GROUPS)));
  n[QD_GROUPS] = 6;
  s[QD_ATTN] = 1;
  assert(qd_select_routes(QD_ALL_TILES ^ (1u << QD_ATTN), QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << QD_ATTN));
  s[QD_GROUPS] = 3;
  assert(qd_select_routes(QD_ALL_TILES ^ (1u << QD_ATTN), QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << (QD_ATTN + QD_GROUPS)));
  unsigned params[5] = {0, 0, 32, 64, 4};
  assert(qd_shape_group(QD_SHORT8, params) == QD_TINY8);
  assert(qd_shape_group(QD_STAGED4, params) == QD_STAGED4);
  params[2] = 64;
  params[4] = 5;
  assert(qd_shape_group(QD_SHORT8, params) == QD_SHORT8);
  assert(qd_shape_group(QD_STAGED4, params) == QD_WIDE4);
  double m[QD_GROUPS+1] = {0, 0.5};
  assert(qd_select_routes(QD_ALL_TILES ^ 2u, QD_ALL_TILES, 2, n, m) == (2u << QD_GROUPS));
  assert(qd_select_routes(QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES, s, m) == 0);
  assert(!qd_valid_routes(qd_select_routes(0, 0, 0, n, s)));
  // Setting both planes encodes layout-independent linear MPP (QD_ROUTE_LINEAR).
  assert(qd_valid_routes(1 | (1u << QD_GROUPS)));
  assert(qd_group_route(1 | (1u << QD_GROUPS), 0) == QD_ROUTE_LINEAR);
  assert(!qd_wide_prefill_slow(QD_ALL_TILES | (QD_ALL_TILES << QD_GROUPS)));
  assert(qd_valid_routes(2 | (1u << QD_GROUPS)));
  assert(!qd_valid_routes(1u << (2 * QD_GROUPS)));
  // When native fails on a future GPU (e.g. Apple11 / M6), a faster layout-independent
  // linear MPP fallback wins over both portable and 8x8 MMA.
  double l[QD_GROUPS + 1] = {0.2, 0.2};
  assert(qd_select_routes_with_linear(QD_ALL_TILES ^ 2u, QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES,
                                      l, n, m) == qd_route_bits(1, QD_ROUTE_LINEAR));
  assert(qd_select_routes_with_linear(QD_ALL_TILES ^ 1u, QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES,
                                      l, n, s) == qd_route_bits(0, QD_ROUTE_LINEAR));
  assert(qd_select_routes_with_linear(QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES,
                                      l, n, m) == 0);
  return 0;
}
