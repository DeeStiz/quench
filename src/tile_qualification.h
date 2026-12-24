// Model-free qualification for the shared handwritten SIMD tiles. All
// reference values are small integers or halves, exactly representable in BF16.
// Poison outputs before dispatch, so a missing store cannot look like zero.
#ifndef QUENCH_TILE_QUALIFICATION_H
#define QUENCH_TILE_QUALIFICATION_H
#include "stage_device.h"
#include "tile_policy.h"
#include <stdio.h>
#include <string.h>

static uint16_t tile_bf(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof bits);
  return (uint16_t)(bits >> 16);
}

static int tile_submit_parts(const char *name, const uint32_t *ids, uint32_t count,
                             uint32_t *params, uint32_t x, uint32_t y, uint32_t z,
                             uint32_t width) {
  int fail = stage_op(name, ids, count, params, x, y, z, width) || stage_run() < 0;
  stage_truncate_ops(0);
  return fail;
}

static int tile_submit(const char *name, const uint32_t *ids, uint32_t count,
                       uint32_t *params, uint32_t x, uint32_t y, uint32_t width) {
  return tile_submit_parts(name, ids, count, params, x, y, 1, width);
}

static int tile_layout(uint32_t out) {
  float *values = stage_data(out);
  uint32_t p[8] = {3};
  memset(values, 0xff, 9 * 512 * sizeof(float));
  if (tile_submit("qd_tile_probe", &out, 1, p, 9, 1, 32))
    return -1;
  for (int t = 0; t < 9; ++t)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 32; ++c) {
        int seed = 3 + t, want = seed;
        for (int k = 0; k < (t == 6 || t == 7 ? 32 : 16); ++k)
          want += (((r + 3) * (k + 5) + seed) % 11 - 5) *
                  (((c + 7) * (k + 1) + seed) % 13 - 6);
        if (values[t * 512 + r * 32 + c] != (float)want) {
          fprintf(stderr, "tile product %d [%d,%d]: expected %d, got %g\n",
                  t, r, c, want, (double)values[t * 512 + r * 32 + c]);
          return -1;
        }
      }
  return 0;
}

// At 4 bits the first terms repeat every 16 channels and 128 inputs. The last
// two tell those strips and spans apart.
static unsigned tile_code(unsigned c, unsigned k, unsigned bits) {
  return ((c + 11) * (k + 5) + (k >> 3) + 7 * c + 4 * (c >> 4) + 5 * (k >> 7)) &
         ((1u << bits) - 1);
}

// Expert e's channel c has the codes of tile_code(c + 5 * e). Moving by 64
// channels would repeat them.
enum { TILE_K = 512, TILE_N = 64, TILE_EXPERT = 5 };
static void tile_codes(uint32_t id, unsigned experts, unsigned bits) {
  uint32_t *codes = stage_data(id);
  memset(codes, 0, experts * TILE_N * TILE_K * bits / 8);
  for (unsigned c = 0; c < experts * TILE_N; ++c)
    for (unsigned k = 0; k < TILE_K; ++k) {
      unsigned bit = (c * TILE_K + k) * bits;
      codes[bit / 32] |= tile_code(c % TILE_N + c / TILE_N * TILE_EXPERT, k, bits) << (bit % 32);
    }
}

// A weight is scale * (code - zero). A hash of the table index gives other
// groups, channels and experts another pair. Gates are 20 to 84, where the
// BF16 sigmoid is 1, and a gate times an up value still fits BF16 exactly.
static void tile_entry(unsigned index, int gate, int *scale, int *zero) {
  unsigned hash = index * 2654435769u >> 28;
  *scale = (gate ? 2 : 1) << (hash & 1);
  *zero = gate ? -20 / *scale - (int)(hash >> 1 & 1) : 5 + (int)(hash >> 1);
}

static void tile_tables(uint32_t scales, uint32_t biases, unsigned experts, int gate) {
  uint16_t *s = stage_data(scales), *b = stage_data(biases);
  for (unsigned i = 0; i < experts * TILE_N * TILE_K / 64; ++i) {
    int scale, zero;
    tile_entry(i, gate, &scale, &zero);
    s[i] = tile_bf((float)scale);
    b[i] = tile_bf((float)(-scale * zero));
  }
}

static int tile_weight(unsigned expert, unsigned c, unsigned k, unsigned bits, int gate) {
  int scale, zero;
  tile_entry(((expert * TILE_N + c) * TILE_K + k) / 64, gate, &scale, &zero);
  return scale * ((int)tile_code(c + expert * TILE_EXPERT, k, bits) - zero);
}

static int tile_affine(uint32_t *ids, unsigned bits, int full, unsigned group) {
  enum { K = TILE_K, N = TILE_N };
  uint16_t *x = stage_data(ids[0]), *out = stage_data(ids[4]);
  tile_codes(ids[1], 1, bits);
  tile_tables(ids[2], ids[3], 1, 0);
  const unsigned sizes[] = {5, 9, 4, 33, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16,
                            31, 32, 63, 64, 65, 127, 128, 129,
                            255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2048};
  unsigned limit = full ? sizeof sizes / sizeof *sizes : 4;
  for (unsigned i = 0; i < limit; ++i) {
    unsigned rows = sizes[i];
    unsigned padded = (rows + 31) & ~31u;
    unsigned bucket = rows <= 4 ? QD_TINY4 : rows <= 8 ? QD_SHORT4 :
                      rows <= 32 ? QD_STAGED4 : QD_WIDE4;
    if (group != bucket + (bits == 8))
      continue;
    memset(x, 0, padded * K * 2);
    for (unsigned r = 0; r < rows; ++r)
      x[r * K + (r * 79 + 37) % K] = tile_bf(1);
    memset(out, 0xff, (padded + 1) * N * 2);
    const char *short_name = bits == 4 ? "affine_short_nax_fast_q4" : "affine_short_nax_fast_q8";
    const char *long_name = bits == 4 ? "affine_staged_q4" : "affine_staged_q8";
    uint32_t params[8] = {K, N, bits, 64, rows};
    uint32_t staged[8] = {K, N, padded, 64, 0, 1};
    int small = rows <= 8;
    const char *name = small ? short_name : long_name;
    unsigned written = small ? rows : padded;
    if (tile_submit(name, ids, small ? 5 : 7, small ? params : staged,
                    small ? 2 : 1, small ? 1 : (padded + 63) / 64, small ? 256 : 128))
      return -1;
    for (unsigned r = 0; r <= written; ++r)
      for (unsigned c = 0; c < N; ++c) {
        int weight = tile_weight(0, c, (r * 79 + 37) % K, bits, 0);
        uint16_t want = r == written ? 0xffff : tile_bf(r < rows ? (float)weight : 0);
        if (out[r * N + c] != want) {
          fprintf(stderr, "%s rows=%u [%u,%u]: expected %04x, got %04x\n",
                  name, rows, r, c, want, out[r * N + c]);
          return -1;
        }
      }
  }
  return 0;
}

// Force the causal softmax to one exactly representable key per row. Zero
// gate logits give a factor of 1/2. Exercise both KV heads and every column.
static int tile_attention(uint32_t *ids, unsigned rows, unsigned past) {
  uint16_t *q = stage_data(ids[0]), *k = stage_data(ids[1]);
  uint16_t *probs = stage_data(ids[2]), *v = stage_data(ids[3]);
  uint16_t *gate = stage_data(ids[4]), *out = stage_data(ids[5]);
  unsigned total = past + rows;
  memset(q, 0, rows * 16 * 256 * 2);
  memset(k, 0, 2 * total * 256 * 2);
  memset(gate, 0, rows * 16 * 512 * 2);
  memset(probs, 0xff, rows * 16 * 128 * 2);
  memset(out, 0xff, rows * 16 * 256 * 2);
  for (unsigned h = 0; h < rows * 16; ++h)
    q[h * 256 + past + h / 16] = tile_bf(64);
  for (unsigned i = 0; i < 2 * total; ++i) {
    k[i * 256 + i % total] = tile_bf(64);
    for (unsigned j = 0; j < 256; ++j)
      v[i * 256 + j] = tile_bf((float)((i * 7 + j * 13) % 251));
  }
  uint32_t p[8] = {past, total}, a[8] = {rows, total, total};
  if (tile_submit("attention_bf16_probs", ids, 3, p, 16, rows, 32) ||
      tile_submit("attention_bf16_value", ids + 2, 4, a, 8, 16, 32))
    return -1;
  for (unsigned h = 0; h < rows * 16; ++h)
    for (unsigned j = 0; j < 256; ++j) {
      unsigned i = ((h / 8) % 2) * total + past + h / 16;
      if (out[h * 256 + j] != tile_bf((float)((i * 7 + j * 13) % 251) * 0.5f)) {
        fprintf(stderr, "BF16 attention rows=%u past=%u headrow=%u col=%u\n",
                rows, past, h, j);
        return -1;
      }
    }
  return 0;
}

// Uniform scores give exact causal sums. Exercise both KV heads, the
// tail of the last block, and all 258 entries in every partial record.
static int tile_dense(uint32_t *ids, unsigned group) {
  enum { rows = 8, total = 128 };
  uint16_t *v = stage_data(ids[2]);
  float *out = stage_data(ids[3]);
  memset(stage_data(ids[0]), 0, rows * 16 * 256 * 2);
  memset(stage_data(ids[1]), 0, total * 2 * 256 * 2);
  for (unsigned i = 0; i < total * 2 * 256; ++i)
    v[i] = tile_bf((float)(1 + i / (total * 256) + i % 256 % 7));
  memset(out, 0xff, rows * 16 * 258 * sizeof(float));
  uint32_t p[16] = {total - rows, rows, total, 4, 1};
  if (tile_submit(qd_group_names[group], ids, 4, p, 16, 1, 256))
    return 1;
  for (unsigned h = 0; h < rows * 16; ++h, out += 258) {
    unsigned count = total - rows + h / 16 + 1;
    if (out[256] != 0 || out[257] != count)
      return 1;
    for (unsigned j = 0; j < 256; ++j)
      if (out[j] != count * (1 + h % 16 / 8 + j % 7))
        return 1;
  }
  return 0;
}

// One active input per row. A saturated gate and even outputs avoid
// differences from transcendental rounding in the CPU reference.
static int tile_glu(uint32_t *ids, unsigned group) {
  enum { K = 512, N = 64, M = 32 };
  uint16_t *x = stage_data(ids[0]), *s = stage_data(ids[2]);
  uint16_t *b = stage_data(ids[3]), *out = stage_data(ids[4]);
  uint32_t *codes = stage_data(ids[1]), *runs = stage_data(ids[6]);
  uint32_t *source = stage_data(ids[7]);
  memset(x, 0, M * K * 2);
  for (unsigned r = 0; r < M; ++r) {
    source[r] = r;
    x[r * K + r * 15] = tile_bf(1);
  }
  for (unsigned i = 0; i < N * K / 8; ++i)
    codes[i] = (i / (K/8) + i % (K/8)) % 2 ? 0x88888888u : 0;
  for (unsigned i = 0; i < N * K / 64; ++i) {
    s[i] = tile_bf(1);
    b[i] = tile_bf(32);
  }
  *(uint32_t *)stage_data(ids[5]) = 0;
  runs[0] = 1;
  runs[1] = 1u << 24;
  memset(out, 0xff, M * N * 2);
  uint32_t p[16] = {K, N, M, 64, 1, 1};
  uint32_t args[] = {ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                     ids[6], ids[1], ids[2], ids[3], ids[7]};
  int dual = group == QD_DUAL;
  if (tile_submit(qd_group_names[group], args, dual ? 11 : 10, p, dual ? 2 : 1, 1, 128))
    return 1;
  for (unsigned r = 0; r < M; ++r)
    for (unsigned c = 0; c < N; ++c)
      if (out[r*N+c] != tile_bf((c + r * 15 / 8) % 2 ? 1600 : 1024))
        return 1;
  return 0;
}

// Matrix kernels take another path for each number of 8-row blocks in a run,
// so give five experts 5 to 64 rows in 16-row tiles. As in expert_row_map,
// padding names token 0, which can also be a run's last real row. Every token
// activates another input. Compare only real rows, because a kernel may skip
// padding.
static int tile_runs(uint32_t *ids, unsigned group) {
  enum { K = TILE_K, N = TILE_N, RUNS = 5, ROWS = 176 };
  static const unsigned sizes[RUNS] = {5, 12, 20, 33, 64};
  unsigned bits = group == QD_WIDE8 ? 8 : 4;
  int dual = group == QD_DUAL, glu = dual || group == QD_GLU;
  uint16_t *x = stage_data(ids[0]), *out = stage_data(ids[4]);
  uint32_t *owner = stage_data(ids[5]), *runs = stage_data(ids[6]);
  uint32_t *source = stage_data(ids[7]);
  tile_codes(ids[1], RUNS, bits);
  tile_tables(ids[2], ids[3], RUNS, glu);
  tile_tables(ids[8], ids[9], RUNS, 0);
  memset(x, 0, ROWS * K * 2);
  memset(source, 0, ROWS * 4);
  memset(out, 0xff, (ROWS + 1) * N * 2);
  unsigned tile = 0, tokens = 1;
  runs[0] = RUNS;
  for (unsigned i = 0; i < RUNS; ++i) {
    unsigned tiles = (sizes[i] + 15) / 16;
    runs[1 + i] = tile | tiles << 24;
    for (unsigned r = 0; r < sizes[i]; ++r) {
      unsigned row = tile * 16 + r, token = r + 1 < sizes[i] ? tokens++ : 0;
      source[row] = token;
      // Only the dual kernel gathers its rows.
      x[(dual ? token : row) * K + (token * 79 + 37) % K] = tile_bf(1);
    }
    for (unsigned j = 0; j < tiles; ++j)
      owner[tile++] = RUNS - 1 - i;
  }
  uint32_t p[8] = {K, N, ROWS, 64, 2, 1};
  uint32_t args[] = {ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                     ids[6], ids[1], ids[8], ids[9], ids[7]};
  const char *name = glu ? qd_group_names[group] :
                     bits == 4 ? "affine_staged_q4" : "affine_staged_q8";
  if (tile_submit(name, args, dual ? 11 : glu ? 10 : 7, p, dual ? 2 : 1, RUNS, 128))
    return -1;
  for (unsigned i = 0; i < RUNS; ++i) {
    unsigned first = (runs[1 + i] & 0xffffffu) * 16, expert = RUNS - 1 - i;
    for (unsigned r = 0; r < sizes[i]; ++r)
      for (unsigned c = 0; c < N; ++c) {
        unsigned k = (source[first + r] * 79 + 37) % K;
        int gate = glu ? tile_weight(expert, c, k, bits, 1) : 1;
        uint16_t want = tile_bf((float)(gate * tile_weight(expert, c, k, bits, 0)));
        uint16_t got = out[(first + r) * N + c];
        if (got != want) {
          fprintf(stderr, "%s run of %u [%u,%u]: expected %04x, got %04x\n",
                  name, sizes[i], r, c, want, got);
          return -1;
        }
      }
  }
  for (unsigned c = 0; c < N; ++c)
    if (out[ROWS * N + c] != 0xffff)
      return -1;
  return 0;
}

// Two and four K partitions write FP32 partial sums. Each row's one active
// input belongs to one partition, and the others are zero.
static int tile_parts(uint32_t *ids, unsigned bits, unsigned rows) {
  enum { K = TILE_K, N = TILE_N };
  uint16_t *x = stage_data(ids[0]);
  float *out = stage_data(ids[4]);
  const char *name = bits == 4 ? "affine_staged_q4" : "affine_staged_q8";
  tile_codes(ids[1], 1, bits);
  tile_tables(ids[2], ids[3], 1, 0);
  memset(x, 0, rows * K * 2);
  for (unsigned r = 0; r < rows; ++r)
    x[r * K + (r * 79 + 37) % K] = tile_bf(1);
  for (unsigned parts = 2; parts <= 4; parts *= 2) {
    uint32_t p[8] = {K, N, rows, 64, 0, parts};
    memset(out, 0xff, parts * rows * N * sizeof(float));
    if (tile_submit_parts(name, ids, 7, p, 1, (rows + 63) / 64, parts, 128))
      return -1;
    for (unsigned i = 0; i < parts * rows * N; ++i) {
      unsigned part = i / (rows * N), r = i / N % rows, k = (r * 79 + 37) % K;
      float want = k / (K / parts) == part ? (float)tile_weight(0, i % N, k, bits, 0) : 0;
      if (out[i] != want) {
        fprintf(stderr, "%s part %u of %u [%u,%u]: expected %g, got %g\n", name,
                part, parts, r, i % N, (double)want, (double)out[i]);
        return -1;
      }
    }
  }
  return 0;
}

// The full sweep adds shapes that only have to be right. The short fixture
// always comes last, so its timing has the same meaning in every report.
static int tile_fixture(uint32_t *ids, unsigned group, int full) {
  if (group == QD_DENSE || group == QD_SPLIT)
    return tile_dense(ids, group);
  if (group == QD_GLU || group == QD_DUAL)
    return (full && tile_runs(ids, group)) || tile_glu(ids, group);
  if (group == QD_LAYOUT)
    return tile_layout(ids[0]);
  if (group == QD_ATTN)
    return tile_attention(ids, 5, 0) || (full && (tile_attention(ids, 6, 65) ||
           tile_attention(ids, 7, 33) || tile_attention(ids, 8, 119)));
  unsigned bits = group == QD_SHORT4 || group == QD_STAGED4 ||
                  group == QD_TINY4 || group == QD_WIDE4 ? 4 : 8;
  int wide = group == QD_WIDE4 || group == QD_WIDE8;
  if (full && ((wide && tile_runs(ids, group)) ||
               ((wide || group == QD_STAGED4 || group == QD_STAGED8) &&
                tile_parts(ids, bits, wide ? 96 : 32))))
    return -1;
  return tile_affine(ids, bits, full, group);
}

// Measure only the final GPU dispatch of each short fixture, after warmup.
static double tile_median(double *t) {
  if (t[0] > t[1]) { double x = t[1]; t[1] = t[0]; t[0] = x; }
  return t[2] < t[0] ? t[0] : t[2] > t[1] ? t[1] : t[2];
}

// The extra sample times the same attention kernel with 127 keys. A single
// 5-key tile cannot establish a win at the far end of its dispatch range.
// A cold, unprofiled native route must pass the full and cached shapes.
// Native timing never affects routing. Only diagnostics need its medians.
enum { QD_TILE_RECHECK = 2 };
static unsigned tile_qualify(int full, double *seconds) {
  uint32_t ids[10];
  for (int i = 0; i < 10; ++i) {
    int slot = stage_buffer((full && (i == 0 || i == 4) ? 2049 : 160) * 512 * sizeof(uint16_t));
    if (slot < 0)
      return 0;
    ids[i] = (uint32_t)slot;
  }
  unsigned passed = 0;
  for (unsigned g = 0; g < QD_GROUPS; ++g) {
    if (tile_fixture(ids, g, full != 0) ||
        (full == QD_TILE_RECHECK && tile_fixture(ids, g, 0)))
      continue;
    if (seconds) {
      double t[3], longer[3];
      int i = 0;
      for (; i < 3; ++i) {
        if (tile_fixture(ids, g, 0))
          break;
        t[i] = stage_gpu_seconds();
        if (g == QD_ATTN) {
          if (tile_attention(ids, 8, 119))
            break;
          longer[i] = stage_gpu_seconds();
        }
      }
      if (i != 3)
        continue;
      seconds[g] = tile_median(t);
      if (g == QD_ATTN)
        seconds[QD_GROUPS] = tile_median(longer);
    }
    passed |= 1u << g;
  }
  return passed;
}
#endif
