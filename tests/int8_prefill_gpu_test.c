// The 8-bit prompt kernels (src/int8_prefill.metal) against scalar code, on
// synthetic data. Codes, steps and products must match bit for bit. Run it in
// a quench-build gpu window: make int8-prefill-gpu-test.
//   int8_prefill_gpu_test METALLIB
#undef NDEBUG
#include "../src/int8_prefill.h"
#include "../src/affine_format.h"
#include "../src/checkpoint.h"
#include "../src/stage_device.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { BLOCK = 256, G64 = 64, TILE = 64, GUARD = 64 };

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

// Rows of ordinary values with blocks that stress the rounding: zeros, one
// large value among small ones, a constant, tiny and huge magnitudes.
static void fill(uint16_t *x, uint32_t k, uint32_t m) {
  for (uint32_t r = 0; r < m; ++r)
    for (uint32_t b = 0; b < k / G64; ++b) {
      uint32_t kind = random_u32() % 12;
      uint32_t outlier = random_u32() % G64;
      float size = kind == 4 ? 1e-30f : kind == 5 ? 1e20f : ldexpf(1.0f, (int)(random_u32() % 9) - 4);
      for (uint32_t i = 0; i < G64; ++i) {
        float v = gaussian() * size;
        if (kind == 0)
          v = 0.0f;
        else if (kind == 1)
          v = i == outlier ? 300.0f : v * 0.01f;
        else if (kind == 2)
          v = -size;
        x[(size_t)r * k + b * G64 + i] = to_bf16(v);
      }
    }
}

static void pack(const uint16_t *x, uint32_t k, uint32_t m, int8_t *codes, float *steps) {
  static const uint8_t order[8] = {0, 2, 4, 6, 1, 3, 5, 7};
  for (uint32_t r = 0; r < (m + TILE - 1) / TILE * TILE; ++r) {
    const uint16_t *row = x + (size_t)(r < m ? r : m - 1) * k;
    for (uint32_t b = 0; b < k / BLOCK; ++b) {
      float least = INFINITY, most = -INFINITY;
      for (uint32_t i = 0; i < BLOCK; ++i) {
        float v = from_bf16(row[b * BLOCK + i]);
        least = fminf(least, v), most = fmaxf(most, v);
      }
      float step = fmaxf((most - least) / 255.0f, 0x1p-120f), inverse = 1.0f / step;
      float base = fmaf(128.0f, step, least);
      int sum = 0;
      for (uint32_t i = 0; i < BLOCK; ++i) {
        float v = from_bf16(row[b * BLOCK + (i & ~7u) + order[i & 7u]]);
        int c = (int)fminf(fmaxf(rintf((v - base) * inverse), -128.0f), 127.0f);
        codes[(size_t)r * k + b * BLOCK + i] = (int8_t)c;
        sum += c;
      }
      float *s = steps + ((size_t)r * (k / BLOCK) + b) * 4;
      s[0] = step, s[1] = base, s[2] = fmaf(step, (float)sum, 256.0f * base), s[3] = 0.0f;
    }
  }
}

typedef struct {
  uint32_t k, n;
  const uint32_t *codes;
  const uint16_t *scale, *offset; // FP16
} matrix;

static float from_fp16(uint16_t v) {
  _Float16 h;
  memcpy(&h, &v, 2);
  return (float)h;
}
static uint16_t to_fp16(float v) {
  _Float16 h = (_Float16)v;
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}
static uint32_t weight(const matrix *w, uint32_t j, uint32_t i) {
  return w->codes[((size_t)j * w->k + i) / 8] >> (i % 8 * 4) & 15u;
}

// One output of the product, in the kernel's order of FP32 operations. exact
// is the same sum from the unrounded inputs.
static uint16_t product(const matrix *w, const uint16_t *x, const int8_t *codes,
                        const float *steps, uint32_t r, uint32_t j, double *exact) {
  static const uint8_t place[8] = {0, 4, 1, 5, 2, 6, 3, 7}; // of input i among the codes
  float total = 0.0f;
  *exact = 0.0;
  for (uint32_t b = 0; b < w->k / BLOCK; ++b) {
    size_t g = (size_t)j * (w->k / BLOCK) + b;
    float scale = from_fp16(w->scale[g]), offset = from_fp16(w->offset[g]);
    const float *s = steps + ((size_t)r * (w->k / BLOCK) + b) * 4;
    int sum = 0, tally = 0;
    double part = 0.0;
    for (uint32_t i = 0; i < BLOCK; ++i) {
      uint32_t at = b * BLOCK + i, q = weight(w, j, at);
      sum += (int)q * codes[(size_t)r * w->k + (at & ~7u) + place[at & 7u]];
      tally += (int)q;
      part += (double)from_bf16(x[(size_t)r * w->k + at]) * ((double)q + offset);
    }
    *exact += part * scale;
    float part32 = fmaf(offset, s[2], fmaf(s[1], (float)tally, s[0] * (float)sum));
    total = fmaf(part32, scale, total);
  }
  return to_bf16(total);
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

static int run(qd_op *op, const int *ids) {
  uint32_t bound[15];
  for (uint32_t i = 0; i < op->count; ++i) {
    assert(ids[i] >= 0);
    bound[i] = (uint32_t)ids[i];
  }
  // As the engine does: only arguments the kernel reads may be file mappings.
  const qd_signature *sig = qd_lookup(op->kernel);
  assert(sig && sig->count == op->count);
  return stage_op_with_read_mask(op->kernel, bound, op->count, op->params, op->groups[0],
                                 op->groups[1], op->groups[2], op->width,
                                 ((1u << op->count) - 1u) & ~sig->writes);
}

// A matrix of random codes in a file, bound from 8 bytes past an aligned
// place: a checkpoint's tensors promise no more.
static void check(uint32_t k, uint32_t n, uint32_t m, const char *library) {
  assert(!stage_open(library));
  uint32_t kernels;
  const char *const *names = qd_int8_kernels(&kernels);
  assert(!stage_compile_pipelines(names, kernels));
  assert(qd_int8_fits(k, n, m));

  size_t words = (size_t)k * n / 8, groups = (size_t)k / BLOCK * n;
  size_t codes_at = 8, scale_at = codes_at + words * 4, offset_at = scale_at + groups * 2,
         size = offset_at + groups * 2;
  uint8_t *bytes = calloc(1, size);
  assert(bytes);
  uint32_t *code = (uint32_t *)(void *)(bytes + codes_at);
  uint16_t *scale = (uint16_t *)(void *)(bytes + scale_at),
           *offset = (uint16_t *)(void *)(bytes + offset_at);
  for (size_t i = 0; i < words; ++i)
    code[i] = random_u32();
  for (size_t i = 0; i < groups; ++i) {
    scale[i] = to_fp16((0.5f + uniform()) * 0.004f);
    offset[i] = to_fp16(-8.0f + uniform());
  }
  FILE *file = tmpfile();
  assert(file && fwrite(bytes, 1, size, file) == size && !fflush(file));
  matrix w = {k, n, code, scale, offset};

  uint32_t rows = (m + TILE - 1) / TILE * TILE;
  int x = stage_buffer((size_t)k * m * 2), codes = stage_buffer(qd_int8_code_bytes(k, m)),
      steps = stage_buffer(qd_int8_step_bytes(k, m)),
      y = stage_buffer((size_t)n * (m + GUARD) * 2), z = stage_buffer((size_t)n * (m + GUARD) * 2),
      all = stage_map_file(fileno(file), 0, size);
  assert(x >= 0 && codes >= 0 && steps >= 0 && y >= 0 && z >= 0 && all >= 0);
  int parts[3] = {stage_mapped_slice((unsigned)all, codes_at, words * 4),
                  stage_mapped_slice((unsigned)all, scale_at, groups * 2),
                  stage_mapped_slice((unsigned)all, offset_at, groups * 2)};
  uint16_t *in = stage_data((unsigned)x), *out = stage_data((unsigned)y),
           *glu = stage_data((unsigned)z);
  fill(in, k, m);
  memset(out, 0xab, (size_t)n * (m + GUARD) * 2);
  memset(glu, 0xab, (size_t)n * (m + GUARD) * 2);

  qd_op op = {0};
  qd_int8_pack(k, m, &op);
  assert(!run(&op, (int[]){x, codes, steps}));
  qd_int8_packed(k, n, m, &op);
  assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], y, steps}));
  assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], z, steps}));
  // The gate is this product too, so the second output is silu(v) * v.
  qd_int8_packed_swiglu(k, n, m, &op);
  assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], z, steps}));
  double seconds = stage_run();
  assert(seconds >= 0);

  int8_t *want_codes = malloc((size_t)k * rows);
  float *want_steps = malloc((size_t)rows * (k / BLOCK) * 4 * sizeof(float));
  assert(want_codes && want_steps);
  pack(in, k, m, want_codes, want_steps);
  assert(!memcmp(want_codes, stage_data((unsigned)codes), (size_t)k * rows));
  assert(!memcmp(want_steps, stage_data((unsigned)steps),
                 (size_t)rows * (k / BLOCK) * 4 * sizeof(float)));

  size_t checked = 0, near = 0;
  double error = 0, norm = 0;
  // Every output of the first and last rows, and a sample of the others.
  for (uint32_t r = 0; r < m; ++r)
    for (uint32_t j = 0; j < n; ++j) {
      if (r > 1 && r + 2 < m && r % TILE && r % TILE != TILE - 1 && random_u32() % 31)
        continue;
      double exact;
      uint16_t want = product(&w, in, want_codes, want_steps, r, j, &exact);
      uint16_t got = out[(size_t)r * n + j];
      if (want != got) {
        printf("k %u n %u m %u row %u output %u: %04x, expected %04x\n", k, n, m, r, j, got, want);
        assert(0);
      }
      float v = from_bf16(want), fold = from_bf16(to_bf16(silu(v))) * v;
      float folded = from_bf16(glu[(size_t)r * n + j]);
      // exp may round either way, which moves the last bit of the fold.
      if (to_bf16(fold) != glu[(size_t)r * n + j]) {
        ++near;
        assert(fabsf(folded - fold) <= ldexpf(fabsf(fold), -6) || fabsf(fold) < 0x1p-120f);
      }
      if (fabs(exact) < 1e10)
        error += (v - exact) * (v - exact), norm += exact * exact;
      ++checked;
    }
  assert(near * 20 < checked);
  // Rows past m keep what was there.
  for (size_t i = (size_t)n * m; i < (size_t)n * (m + GUARD); ++i)
    assert(out[i] == 0xabab && glu[i] == 0xabab);
  printf("k %5u n %5u m %3u: %zu outputs match, %zu folds differ in the last bits, "
         "relative error %.2e\n", k, n, m, checked, near, sqrt(error / fmax(norm, 1e-300)));
  free(want_steps);
  free(want_codes);
  free(bytes);
  fclose(file);
  stage_close();
}

static void pack_g64(const uint16_t *x, uint32_t k, uint32_t m, int8_t *codes, float *steps) {
  static const uint8_t order[8] = {0, 2, 4, 6, 1, 3, 5, 7};
  for (uint32_t r = 0; r < (m + TILE - 1) / TILE * TILE; ++r) {
    const uint16_t *row = x + (size_t)(r < m ? r : m - 1) * k;
    for (uint32_t b = 0; b < k / G64; ++b) {
      float least = INFINITY, most = -INFINITY;
      for (uint32_t i = 0; i < G64; ++i) {
        float v = from_bf16(row[b * G64 + i]);
        least = fminf(least, v), most = fmaxf(most, v);
      }
      float step = fmaxf((most - least) / 255.0f, 0x1p-120f), inverse = 1.0f / step;
      float base = fmaf(128.0f, step, least);
      int sum = 0;
      for (uint32_t i = 0; i < G64; ++i) {
        float v = from_bf16(row[b * G64 + (i & ~7u) + order[i & 7u]]);
        int c = (int)fminf(fmaxf(rintf((v - base) * inverse), -128.0f), 127.0f);
        codes[(size_t)r * k + b * G64 + i] = (int8_t)c;
        sum += c;
      }
      float *s = steps + ((size_t)r * (k / G64) + b) * 4;
      s[0] = step, s[1] = base, s[2] = fmaf(step, (float)sum, 64.0f * base), s[3] = 0.0f;
    }
  }
}

static uint16_t product_g64(const uint32_t *codes_w, const uint16_t *scale_w,
                            const uint16_t *bias_w, uint32_t bits, int f16, uint32_t k,
                            const uint16_t *x, const int8_t *codes_x, const float *steps,
                            uint32_t r, uint32_t j, double *exact) {
  static const uint8_t place[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  float total = 0.0f;
  *exact = 0.0;
  uint32_t per_word = 32u / bits, mask = (1u << bits) - 1u;
  for (uint32_t b = 0; b < k / G64; ++b) {
    size_t g = (size_t)j * (k / G64) + b;
    float sc = f16 ? from_fp16(scale_w[g]) : from_bf16(scale_w[g]);
    float bi = f16 ? from_fp16(bias_w[g]) : from_bf16(bias_w[g]);
    float bi_eff = bits == 8u ? fmaf(128.0f, sc, bi) : bi;
    const float *s = steps + ((size_t)r * (k / G64) + b) * 4;
    int sum = 0, tally = 0;
    double part = 0.0;
    for (uint32_t i = 0; i < G64; ++i) {
      uint32_t at = b * G64 + i;
      uint32_t q = (codes_w[((size_t)j * k + at) / per_word] >> ((at % per_word) * bits)) & mask;
      int qs = bits == 8u ? (int)q - 128 : (int)q;
      sum += qs * codes_x[(size_t)r * k + (at & ~7u) + place[at & 7u]];
      tally += qs;
      part += (double)from_bf16(x[(size_t)r * k + at]) * ((double)q * sc + bi);
    }
    *exact += part;
    float p32 = fmaf(s[1], (float)tally, s[0] * (float)sum);
    total = fmaf(bi_eff, s[2], fmaf(sc, p32, total));
  }
  return to_bf16(total);
}

static void check_g64(uint32_t k, uint32_t n, uint32_t m, uint32_t bits, int f16,
                      const char *library) {
  assert(!stage_open(library));
  uint32_t kernels;
  const char *const *names = qd_int8_kernels(&kernels);
  assert(!stage_compile_pipelines(names, kernels));
  assert(qd_int8_fits_g64(k, n, m));

  size_t words = (size_t)k * n / (32u / bits), groups = (size_t)k / G64 * n;
  // Unaligned 2-byte offset (6 bytes) stresses FileWord/FileBF16/FileF16 reads.
  size_t codes_at = 6, scale_at = codes_at + words * 4, bias_at = scale_at + groups * 2,
         size = bias_at + groups * 2;
  uint8_t *bytes = calloc(1, size);
  assert(bytes);
  uint32_t *code = malloc(words * 4);
  uint16_t *scale = malloc(groups * 2), *bias = malloc(groups * 2);
  assert(code && scale && bias);
  for (size_t i = 0; i < words; ++i)
    code[i] = random_u32();
  for (size_t i = 0; i < groups; ++i) {
    float sv = (0.5f + uniform()) * (bits == 8u ? 0.00025f : 0.004f);
    float bv = -(bits == 8u ? 128.0f : 8.0f) * sv + (uniform() - 0.5f) * 0.01f;
    scale[i] = f16 ? to_fp16(sv) : to_bf16(sv);
    bias[i] = f16 ? to_fp16(bv) : to_bf16(bv);
  }
  memcpy(bytes + codes_at, code, words * 4);
  memcpy(bytes + scale_at, scale, groups * 2);
  memcpy(bytes + bias_at, bias, groups * 2);
  FILE *file = tmpfile();
  assert(file && fwrite(bytes, 1, size, file) == size && !fflush(file));

  uint32_t rows = (m + TILE - 1) / TILE * TILE;
  int x = stage_buffer((size_t)k * m * 2), codes = stage_buffer(qd_int8_code_bytes(k, m)),
      steps = stage_buffer(qd_int8_step_bytes_g64(k, m)),
      y = stage_buffer((size_t)n * (m + GUARD) * 2), z = stage_buffer((size_t)n * (m + GUARD) * 2),
      all = stage_map_file(fileno(file), 0, size);
  assert(x >= 0 && codes >= 0 && steps >= 0 && y >= 0 && z >= 0 && all >= 0);
  int parts[3] = {stage_mapped_slice((unsigned)all, codes_at, words * 4),
                  stage_mapped_slice((unsigned)all, scale_at, groups * 2),
                  stage_mapped_slice((unsigned)all, bias_at, groups * 2)};
  uint16_t *in = stage_data((unsigned)x), *out = stage_data((unsigned)y),
           *glu = stage_data((unsigned)z);
  fill(in, k, m);
  memset(out, 0xab, (size_t)n * (m + GUARD) * 2);
  memset(glu, 0xab, (size_t)n * (m + GUARD) * 2);

  qd_op op = {0};
  qd_int8_pack_g64(k, m, &op);
  assert(!run(&op, (int[]){x, codes, steps}));
  qd_int8_affine_g64(k, n, m, bits, f16, &op);
  assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], y, steps}));
  if (bits == 4u) {
    assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], z, steps}));
    qd_int8_affine_g64_swiglu(k, n, m, f16, &op);
    assert(!run(&op, (int[]){codes, parts[0], parts[1], parts[2], z, steps}));
  }
  assert(stage_run() >= 0);

  int8_t *want_codes = malloc((size_t)k * rows);
  float *want_steps = malloc((size_t)rows * (k / G64) * 4 * sizeof(float));
  assert(want_codes && want_steps);
  pack_g64(in, k, m, want_codes, want_steps);
  assert(!memcmp(want_codes, stage_data((unsigned)codes), (size_t)k * rows));
  assert(!memcmp(want_steps, stage_data((unsigned)steps),
                 (size_t)rows * (k / G64) * 4 * sizeof(float)));

  size_t checked = 0, near = 0;
  double error = 0, norm = 0;
  for (uint32_t r = 0; r < m; ++r)
    for (uint32_t j = 0; j < n; ++j) {
      if (r > 1 && r + 2 < m && r % TILE && r % TILE != TILE - 1 && random_u32() % 31)
        continue;
      double exact;
      uint16_t want = product_g64(code, scale, bias, bits, f16, k, in, want_codes, want_steps,
                                  r, j, &exact);
      uint16_t got = out[(size_t)r * n + j];
      if (want != got) {
        printf("g64 q%u %s k %u n %u m %u row %u col %u: %04x, expected %04x\n",
               bits, f16 ? "f16" : "bf16", k, n, m, r, j, got, want);
        assert(0);
      }
      float v = from_bf16(want);
      if (bits == 4u) {
        float fold = from_bf16(to_bf16(silu(v))) * v;
        float folded = from_bf16(glu[(size_t)r * n + j]);
        if (to_bf16(fold) != glu[(size_t)r * n + j]) {
          ++near;
          assert(fabsf(folded - fold) <= ldexpf(fabsf(fold), -6) || fabsf(fold) < 0x1p-120f);
        }
      }
      if (fabs(exact) < 1e10)
        error += (v - exact) * (v - exact), norm += exact * exact;
      ++checked;
    }
  if (bits == 4u)
    assert(near * 20 < checked);
  for (size_t i = (size_t)n * m; i < (size_t)n * (m + GUARD); ++i)
    assert(out[i] == 0xabab && (bits != 4u || glu[i] == 0xabab));
  printf("g64 q%u %-4s k %5u n %5u m %3u: %zu exact, rel err %.2e\n",
         bits, f16 ? "f16" : "bf16", k, n, m, checked, sqrt(error / fmax(norm, 1e-300)));
  free(want_steps);
  free(want_codes);
  free(code);
  free(scale);
  free(bias);
  free(bytes);
  fclose(file);
  stage_close();
}

static void bench_compare(uint32_t k, uint32_t n, uint32_t m, const char *library) {
  assert(!stage_open(library));
  uint32_t kernels;
  const char *const *names = qd_int8_kernels(&kernels);
  assert(!stage_compile_pipelines(names, kernels));
  const char *bf_k[] = {"affine_staged_rows_q4_f16", "affine_staged_rows_q8_f16"};
  assert(!stage_compile_pipelines(bf_k, 2));

  size_t w4 = (size_t)k * n / 8, w8 = (size_t)k * n / 4;
  size_t g256 = (size_t)k / BLOCK * n, g64 = (size_t)k / G64 * n;
  int x = stage_buffer((size_t)k * m * 2), codes = stage_buffer(qd_int8_code_bytes(k, m)),
      s256 = stage_buffer(qd_int8_step_bytes(k, m)),
      s64 = stage_buffer(qd_int8_step_bytes_g64(k, m)),
      y = stage_buffer((size_t)n * m * 2),
      bw4 = stage_buffer(w4 * 4), bw8 = stage_buffer(w8 * 4),
      bs = stage_buffer(g64 * 2), bb = stage_buffer(g64 * 2),
      ps = stage_buffer(g256 * 2), po = stage_buffer(g256 * 2);
  assert(x >= 0 && codes >= 0 && s256 >= 0 && s64 >= 0 && y >= 0 && bw4 >= 0 && bw8 >= 0 &&
         bs >= 0 && bb >= 0 && ps >= 0 && po >= 0);
  double flops = 2.0 * (double)k * (double)n * (double)m;

  // Warmup + timed runs (5 matmul dispatches each) for 4 variants.
  const int REPS = 5;
  qd_op op = {0};
  // 1. int8_packed_q4 (g256)
  stage_truncate_ops(0);
  qd_int8_pack(k, m, &op);
  assert(!run(&op, (int[]){x, codes, s256}));
  assert(stage_run() >= 0);
  for (int pass = 0; pass < 2; ++pass) {
    stage_truncate_ops(0);
    qd_int8_packed(k, n, m, &op);
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      assert(!run(&op, (int[]){codes, bw4, ps, po, y, s256}));
    double t = stage_run();
    if (pass)
      printf("BENCH k=%u n=%u m=%u  int8_packed_q4(g256)  : %6.2f ms (%5.1f TFLOPS)\n",
             k, n, m, t * 1e3 / REPS, (flops * REPS) / t / 1e12);
  }
  // 2. int8_affine_q4_g64_f16
  stage_truncate_ops(0);
  qd_int8_pack_g64(k, m, &op);
  assert(!run(&op, (int[]){x, codes, s64}));
  assert(stage_run() >= 0);
  for (int pass = 0; pass < 2; ++pass) {
    stage_truncate_ops(0);
    qd_int8_affine_g64(k, n, m, 4, 1, &op);
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      assert(!run(&op, (int[]){codes, bw4, bs, bb, y, s64}));
    double t = stage_run();
    if (pass)
      printf("BENCH k=%u n=%u m=%u  int8_affine_q4_g64_f16: %6.2f ms (%5.1f TFLOPS)\n",
             k, n, m, t * 1e3 / REPS, (flops * REPS) / t / 1e12);
  }
  // 3. int8_affine_q8_g64_f16
  for (int pass = 0; pass < 2; ++pass) {
    stage_truncate_ops(0);
    qd_int8_affine_g64(k, n, m, 8, 1, &op);
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      assert(!run(&op, (int[]){codes, bw8, bs, bb, y, s64}));
    double t = stage_run();
    if (pass)
      printf("BENCH k=%u n=%u m=%u  int8_affine_q8_g64_f16: %6.2f ms (%5.1f TFLOPS)\n",
             k, n, m, t * 1e3 / REPS, (flops * REPS) / t / 1e12);
  }
  // 4. BF16 NAX affine_staged_rows_q4_f16
  qd_affine f4 = {.bits = 4, .group = 64, .table = QD_TYPE_F16};
  for (int pass = 0; pass < 2; ++pass) {
    stage_truncate_ops(0);
    assert(!qd_affine_select(f4, k, n, m, QD_PROJECT_TILE64, &op));
    for (int r = 0; r < (pass ? REPS : 1); ++r)
      assert(!run(&op, (int[]){x, bw4, bs, bb, y}));
    double t = stage_run();
    if (pass)
      printf("BENCH k=%u n=%u m=%u  bf16_staged_q4_f16    : %6.2f ms (%5.1f TFLOPS)\n",
             k, n, m, t * 1e3 / REPS, (flops * REPS) / t / 1e12);
  }
  stage_close();
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3)
    return 2;
  int bench = argc == 3 && !strcmp(argv[2], "--bench");
  assert(!qd_int8_register() && !qd_affine_register());
  static const uint32_t shapes[][3] = {
      {256, 64, 64},    {256, 128, 65},   {512, 64, 100},   {1024, 192, 128}, {768, 128, 129},
      {4096, 128, 191}, {6656, 128, 200}, {19968, 64, 127}, {6656, 64, 257},
  };
  for (size_t i = 0; i < sizeof shapes / sizeof *shapes; ++i)
    check(shapes[i][0], shapes[i][1], shapes[i][2], argv[1]);
  static const uint32_t g64_shapes[][3] = {
      {256, 64, 64}, {512, 128, 65}, {2112, 128, 129}, {6656, 128, 191},
  };
  for (size_t i = 0; i < sizeof g64_shapes / sizeof *g64_shapes; ++i) {
    check_g64(g64_shapes[i][0], g64_shapes[i][1], g64_shapes[i][2], 4, 0, argv[1]);
    check_g64(g64_shapes[i][0], g64_shapes[i][1], g64_shapes[i][2], 4, 1, argv[1]);
    check_g64(g64_shapes[i][0], g64_shapes[i][1], g64_shapes[i][2], 8, 0, argv[1]);
    check_g64(g64_shapes[i][0], g64_shapes[i][1], g64_shapes[i][2], 8, 1, argv[1]);
  }
  if (bench) {
    bench_compare(6656, 19968, 2048, argv[1]);
    bench_compare(19968, 6656, 2048, argv[1]);
  }
  puts("8-bit prompt kernels: ok");
  return 0;
}
