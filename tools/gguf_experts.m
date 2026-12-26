// Time Qwen4's routed experts in GGUF's Q3_K and Q2_K and in the proposed PRQ types
// against the engine's own 4-bit and IQ2_XXS kernels, on synthetic weights of the
// real size, and check each against the CPU (docs/experiments.md, "3-bit GGUF
// experts" and "PRQ weights"). Not part of the engine.
//
//   gguf_experts LIBGGML_BASE    (GPU, exclusive window, from the repository root)
//
// ggml decodes the weights of the check, so that the reading of its formats is not
// judged by itself. It has no PRQ, which prq_row below decodes one weight at a time.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { EXPERTS = 256, HIDDEN = 2048, MID = 512, TOP = 8, LAYERS = 40, BANKS = 4 };
enum { PROMPT_ROWS = 2048, MOST_ROWS = 6, TRIALS = 61 };
enum { REPEAT = 8 }; // steps in a sample, long enough for the GPU to reach its clock
enum { WEIGHTS = EXPERTS * MID * HIDDEN }; // of one of the three matrices of a layer

typedef enum { Q4, IQ2, Q3K, Q2K, PRQ1, PRQ2, PRQ2_G32, PRQ2_G16, PRQ3, PRQ3_G16, FORMATS } format;
static const char *const names[FORMATS] = {"4-bit MLX", "IQ2_XXS", "Q3_K", "Q2_K", "PRQ1", "PRQ2",
                                           "PRQ2_G32", "PRQ2_G16", "PRQ3", "PRQ3_G16"};
static const size_t block_bytes[FORMATS] = {0, 66, 110, 84, 34, 66, 72, 80, 98, 112}; // 256 weights
static const struct { int bits, group; } prq[FORMATS] = { // group: weights that share a scale
    [PRQ1] = {1, 128},    [PRQ2] = {2, 128}, [PRQ2_G32] = {2, 32},
    [PRQ2_G16] = {2, 16}, [PRQ3] = {3, 128}, [PRQ3_G16] = {3, 16}};
#define TRIAL(NAME) {"glu_" NAME, "down_" NAME, "prompt_glu_" NAME}
static const char *const kernels[FORMATS][3] = {
    {"moe_routed_glu", "moe_routed_down_combine", "affine_staged_q4_glu_dual32"},
    {"moe_routed_glu_iq2_xxs", "moe_routed_down_combine_iq2_xxs", "affine_staged_iq2_xxs_glu_dual32"},
    TRIAL("q3k"), TRIAL("q2k"), TRIAL("prq1"), TRIAL("prq2"), TRIAL("prq2_g32"), TRIAL("prq2_g16"),
    TRIAL("prq3"), TRIAL("prq3_g16")};
static bool in_engine(format f) { return f <= IQ2; } // and takes the engine's arguments

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipes[FORMATS][3];
// Per format, bank and matrix (gate, up, down): codes or blocks, then for the
// 4-bit format scales and biases.
static id<MTLBuffer> weights[FORMATS][BANKS][3][3];
static id<MTLBuffer> x, ids, probs, shared, mid, out, act, owner, runs, source;

static _Noreturn void die(const char *what) {
  fprintf(stderr, "gguf_experts: %s\n", what);
  exit(1);
}

static uint64_t mix(uint64_t z) {
  z = (z + 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static uint16_t bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float from_bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static float noise(uint64_t i) { // near normal, deviation 1
  float sum = 0;
  for (uint64_t k = 0; k < 4; ++k)
    sum += (float)(mix(i * 4 + k) >> 40) / (float)(1 << 24) - 0.5f;
  return sum * 1.7320508f;
}

static id<MTLBuffer> buffer(size_t bytes) {
  id<MTLBuffer> b = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!b)
    die("out of memory");
  return b;
}

static id<MTLBuffer> noisy(size_t count, float size, uint64_t seed) {
  id<MTLBuffer> b = buffer(count * 2);
  uint16_t *p = b.contents;
  for (size_t i = 0; i < count; ++i)
    p[i] = bf16(size * noise(seed + i));
  return b;
}

static void random_bytes(id<MTLBuffer> b, uint64_t seed) {
  uint64_t *p = b.contents;
  size_t step = 1 << 17, n = b.length / 8;
  dispatch_apply((n + step - 1) / step, DISPATCH_APPLY_AUTO, ^(size_t c) {
    for (size_t i = c * step; i < n && i < (c + 1) * step; ++i)
      p[i] = mix(seed + i);
  });
}

// Random codes and scales, with factors that keep every weight small.
static void make_bank(format f, int bank) {
  for (int m = 0; m < 3; ++m) {
    uint64_t seed = mix((uint64_t)(f * 100 + bank * 10 + m));
    if (f == Q4) {
      weights[f][bank][m][0] = buffer(WEIGHTS / 2);
      random_bytes(weights[f][bank][m][0], seed);
      weights[f][bank][m][1] = noisy(WEIGHTS / 64, 0.005f, seed);
      weights[f][bank][m][2] = noisy(WEIGHTS / 64, 0.02f, seed + 1);
      continue;
    }
    size_t size = block_bytes[f], blocks = WEIGHTS / 256;
    id<MTLBuffer> b = weights[f][bank][m][0] = buffer(blocks * size);
    random_bytes(b, seed);
    const __fp16 factors[2] = {0.001f, 0.001f}, small = 0.0005f;
    for (size_t i = 0; i < blocks; ++i) {
      uint8_t *start = (uint8_t *)b.contents + i * size, *end = start + size;
      if (f == IQ2)
        memcpy(start, &small, 2);
      else if (f == Q3K)
        memcpy(end - 2, factors, 2);
      else if (f == Q2K)
        memcpy(end - 4, factors, 4);
      else // scales of either sign, below 0.032
        for (uint8_t *half = start; half < end; half += size / 2)
          for (int g = 0; g < 128 / prq[f].group; ++g)
            half[g] &= 0x8f;
    }
  }
}

typedef void (*quantize_fn)(const float *, void *, int64_t);
typedef void (*decode_fn)(const void *, float *, int64_t);
static quantize_fn quantize[FORMATS];
static decode_fn decode[FORMATS];

// `count` weights of a PRQ type, from the start of a block.
static void prq_row(format f, const uint8_t *b, float *w, int count) {
  static const float size[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  const int bits = prq[f].bits, scales = 128 / prq[f].group;
  const int seed_bits = bits == 3 ? 12 : 16, per_seed = seed_bits / bits;
  for (int i = 0; i < count; ++i) {
    const uint8_t *block = b + i / 128 * (scales + 16 * bits), scale = block[i % 128 / prq[f].group];
    const int at = i % 128 / per_seed * seed_bits, k = i % per_seed;
    const uint8_t *s = block + scales + at / 8;
    const uint32_t seed = ((uint32_t)(s[0] | s[1] << 8) >> at % 8) & ((1u << seed_bits) - 1);
    const uint32_t x = k < 8 ? 1664525u * seed + 1013904223u : 1103515245u * seed + 12345u;
    const uint32_t code = x >> (k % 8 * 4) & 15;
    const int exponent = scale >> 3 & 15, fraction = scale & 7;
    const float v = size[code & 7] * (exponent ? ldexpf((float)(8 + fraction), exponent - 10)
                                              : ldexpf((float)fraction, -9));
    w[i] = (code >> 3 ^ scale >> 7) & 1 ? -v : v;
  }
}

// Weights k .. k + count of the output `row` of a matrix, count a multiple of 256.
static void cpu_row(format f, int m, size_t row, int count, float *w) {
  size_t first = row * (size_t)count;
  if (f != Q4) {
    const uint8_t *blocks = (const uint8_t *)weights[f][0][m][0].contents + first / 256 * block_bytes[f];
    if (prq[f].bits)
      prq_row(f, blocks, w, count);
    else
      decode[f](blocks, w, count);
    return;
  }
  const uint8_t *codes = weights[f][0][m][0].contents;
  const uint16_t *s = weights[f][0][m][1].contents, *b = weights[f][0][m][2].contents;
  for (size_t i = 0; i < (size_t)count; ++i) {
    size_t at = first + i;
    w[i] = (float)((codes[at / 2] >> (at % 2 * 4)) & 15) * from_bf16(s[at / 64]) + from_bf16(b[at / 64]);
  }
}

// Replace the experts that the check uses by quantized noise, if ggml can make it.
static void fill_expert(format f, uint32_t expert) {
  if (!quantize[f])
    return;
  enum { N = MID * HIDDEN };
  float *w = malloc(N * sizeof *w);
  for (int m = 0; m < 3; ++m) {
    for (int i = 0; i < N; ++i)
      w[i] = 0.03f * noise(((uint64_t)expert * 3 + (uint64_t)m) * N + (uint64_t)i);
    quantize[f](w, (char *)weights[f][0][m][0].contents + (size_t)expert * (N / 256) * block_bytes[f], N);
  }
  free(w);
}

static double dot(const float *w, const uint16_t *v, int n) {
  double sum = 0;
  for (int i = 0; i < n; ++i)
    sum += (double)w[i] * from_bf16(v[i]);
  return sum;
}

static void dispatch(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p,
                     id<MTLBuffer> const __unsafe_unretained *b, const size_t *at, int n,
                     const uint32_t *params, MTLSize grid, NSUInteger width) {
  [e setComputePipelineState:p];
  for (int i = 0; i < n; ++i)
    [e setBuffer:b[i] offset:at ? at[i] : 0 atIndex:(NSUInteger)i];
  if (params)
    [e setBytes:params length:6 * 4 atIndex:15];
  [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

// One layer of a decode step.
static void step_layer(id<MTLComputeCommandEncoder> e, format f, int layer, uint32_t rows) {
  id<MTLBuffer> __strong(*w)[3] = weights[f][layer % BANKS];
  size_t route = (size_t)(layer % LAYERS) * MOST_ROWS * TOP * 4;
  if (in_engine(f)) {
    id<MTLBuffer> __unsafe_unretained glu[] = {x, w[0][0], w[0][1], w[0][2], w[1][0], w[1][1], w[1][2], ids, mid};
    dispatch(e, pipes[f][0], glu, (size_t[9]){[7] = route}, 9, NULL, MTLSizeMake(MID / 4, TOP, rows), 128);
    id<MTLBuffer> __unsafe_unretained down[] = {mid, w[2][0], w[2][1], w[2][2], ids, probs, shared, out};
    dispatch(e, pipes[f][1], down, (size_t[8]){[4] = route}, 8, NULL, MTLSizeMake(HIDDEN / 4, rows, 1), 128);
  } else {
    id<MTLBuffer> __unsafe_unretained glu[] = {x, w[0][0], w[1][0], ids, mid};
    dispatch(e, pipes[f][0], glu, (size_t[5]){[3] = route}, 5, NULL, MTLSizeMake(MID / 4, TOP, rows), 128);
    id<MTLBuffer> __unsafe_unretained down[] = {mid, w[2][0], ids, probs, shared, out};
    dispatch(e, pipes[f][1], down, (size_t[6]){[2] = route}, 6, NULL, MTLSizeMake(HIDDEN / 4, rows, 1), 128);
  }
}

// The gate and up products of one layer for a prompt chunk, `rows` for each expert.
static void prompt_layer(id<MTLComputeCommandEncoder> e, format f, int layer, uint32_t rows) {
  id<MTLBuffer> __strong(*w)[3] = weights[f][layer % BANKS];
  id<MTLBuffer> none = weights[Q4][0][0][1];
  id<MTLBuffer> __unsafe_unretained b[] = {
      x, w[0][0], f == Q4 ? w[0][1] : none, f == Q4 ? w[0][2] : none, act, owner, runs,
      w[1][0], f == Q4 ? w[1][1] : none, f == Q4 ? w[1][2] : none, source};
  const uint32_t p[6] = {HIDDEN, MID, EXPERTS * rows, 64, 2, 1};
  dispatch(e, pipes[f][2], b, NULL, 11, p, MTLSizeMake(MID / 32, EXPERTS, 1), 128);
}

// Whole experts in runs of `rows` rows, tiles of 16.
static void plan_prompt(uint32_t rows) {
  uint32_t *o = owner.contents, *r = runs.contents, *s = source.contents;
  r[0] = EXPERTS;
  for (uint32_t e = 0; e < EXPERTS; ++e) {
    r[1 + e] = e * (rows / 16) | (rows / 16) << 24;
    for (uint32_t t = 0; t < rows / 16; ++t)
      o[e * (rows / 16) + t] = e;
    for (uint32_t i = 0; i < rows; ++i)
      s[e * rows + i] = (uint32_t)(mix(e * rows + i) % PROMPT_ROWS);
  }
}

typedef void (*layer_fn)(id<MTLComputeCommandEncoder>, format, int, uint32_t);

static double run(layer_fn encode, format f, uint32_t rows, int layers) {
  id<MTLCommandBuffer> c = [queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [c computeCommandEncoder]; // serial: each dispatch waits
  for (int layer = 0; layer < layers; ++layer)
    encode(e, f, layer, rows);
  [e endEncoding];
  [c commit];
  [c waitUntilCompleted];
  if (c.status != MTLCommandBufferStatusCompleted)
    die(c.error.description.UTF8String);
  return c.GPUEndTime - c.GPUStartTime;
}

typedef struct { double worst, largest; } difference;

static void compare(difference *d, double want, uint16_t got) {
  double off = fabs(want - from_bf16(got));
  d->worst = isfinite(off) ? fmax(d->worst, off) : INFINITY;
  d->largest = fmax(d->largest, fabs(want));
}

// The gate is rounded to BF16 before its sigmoid, as in the kernels.
static double glu(double gate, double up) {
  double g = from_bf16(bf16((float)gate));
  return g / (1 + exp(-g)) * up;
}

static int report(format f, const char *what, difference d) {
  int ok = d.largest > 0.01 && d.worst < 0.02 * d.largest;
  printf("%s  %-10s %-7s largest difference %.2g of %.2g\n", ok ? "ok  " : "FAIL", names[f], what,
         d.worst, d.largest);
  return !ok;
}

static int check(format f) {
  const uint32_t *id = ids.contents, rows = 2;
  float w[HIDDEN], u[HIDDEN];
  int failed = 0;
  for (uint32_t s = 0; s < rows * TOP; ++s)
    fill_expert(f, id[s]);
  fill_expert(f, 0);
  fill_expert(f, EXPERTS - 1);
  run(step_layer, f, rows, 1);

  const uint16_t *in = x.contents, *m = mid.contents, *y = out.contents;
  difference d = {0};
  for (uint32_t s = 0; s < rows * TOP; ++s)
    for (uint32_t c = 0; c < MID; c += 37) {
      const uint16_t *v = in + s / TOP * HIDDEN;
      cpu_row(f, 0, (size_t)id[s] * MID + c, HIDDEN, w);
      cpu_row(f, 1, (size_t)id[s] * MID + c, HIDDEN, u);
      compare(&d, glu(dot(w, v, HIDDEN), dot(u, v, HIDDEN)), m[s * MID + c]);
    }
  failed |= report(f, "gate/up", d);

  d = (difference){0};
  const uint16_t *p = probs.contents, *rest = shared.contents;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < HIDDEN; c += 61) {
      double sum = from_bf16(rest[r * HIDDEN + c]);
      for (uint32_t s = r * TOP; s < (r + 1) * TOP; ++s) {
        cpu_row(f, 2, (size_t)id[s] * HIDDEN + c, MID, w);
        sum += from_bf16(p[s]) * dot(w, m + s * MID, MID);
      }
      compare(&d, sum, y[r * HIDDEN + c]);
    }
  failed |= report(f, "down", d);

  enum { ROWS = 64 };
  plan_prompt(ROWS);
  run(prompt_layer, f, ROWS, 1);
  d = (difference){0};
  const uint32_t *token = source.contents, some[3] = {0, id[3], EXPERTS - 1};
  const uint16_t *a = act.contents;
  for (int k = 0; k < 3; ++k)
    for (uint32_t c = 0; c < MID; c += 37) {
      cpu_row(f, 0, (size_t)some[k] * MID + c, HIDDEN, w);
      cpu_row(f, 1, (size_t)some[k] * MID + c, HIDDEN, u);
      for (uint32_t r = some[k] * ROWS; r < (some[k] + 1) * ROWS; r += 7) {
        const uint16_t *v = in + (size_t)token[r] * HIDDEN;
        compare(&d, glu(dot(w, v, HIDDEN), dot(u, v, HIDDEN)), a[(size_t)r * MID + c]);
      }
    }
  return failed | report(f, "prompt", d);
}

static int by_value(const void *a, const void *b) {
  double p = *(const double *)a, q = *(const double *)b;
  return (p > q) - (p < q);
}

// Take the formats in turn, forwards and backwards, and print medians.
static void time_formats(const char *what, layer_fn encode, uint32_t rows, int layers,
                         double divide) {
  double t[FORMATS][TRIALS];
  for (int i = -2; i < TRIALS; ++i)
    for (int k = 0; k < FORMATS; ++k) {
      format f = (format)(i & 1 ? FORMATS - 1 - k : k);
      double s = run(encode, f, rows, layers);
      if (i >= 0)
        t[f][i] = s * 1e3 / divide;
    }
  printf("%-26s", what);
  for (int f = 0; f < FORMATS; ++f) {
    qsort(t[f], TRIALS, sizeof(double), by_value);
    printf("  %s %.3f ms (%.3f to %.3f)", names[f], t[f][TRIALS / 2], t[f][TRIALS / 10],
           t[f][TRIALS - 1 - TRIALS / 10]);
  }
  printf("  heat %ld\n", (long)NSProcessInfo.processInfo.thermalState);
  fflush(stdout);
}

static void load_ggml(const char *path) {
  void *lib = dlopen(path, RTLD_NOW);
  if (!lib)
    die(dlerror());
  quantize[Q3K] = (quantize_fn)dlsym(lib, "quantize_row_q3_K_ref");
  quantize[Q2K] = (quantize_fn)dlsym(lib, "quantize_row_q2_K_ref");
  decode[IQ2] = (decode_fn)dlsym(lib, "dequantize_row_iq2_xxs");
  decode[Q3K] = (decode_fn)dlsym(lib, "dequantize_row_q3_K");
  decode[Q2K] = (decode_fn)dlsym(lib, "dequantize_row_q2_K");
  if (!quantize[Q3K] || !quantize[Q2K] || !decode[IQ2] || !decode[Q3K] || !decode[Q2K])
    die("this ggml has no Q3_K, Q2_K and IQ2_XXS functions");
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2)
      die("usage: gguf_experts LIBGGML_BASE");
    const char *slot = getenv("QUENCH_SLOT");
    if (!slot || strcmp(slot, "exclusive"))
      die("run via quench-build gpu --consumers-paused");
    load_ggml(argv[1]);
    gpu = MTLCreateSystemDefaultDevice();
    queue = [gpu newCommandQueue];
    for (int f = 0; f < FORMATS; ++f) {
      NSError *error = nil;
      NSURL *url = [NSURL fileURLWithPath:in_engine((format)f) ? @"build/stages.metallib" : @"build/gguf_experts.metallib"];
      id<MTLLibrary> lib = [gpu newLibraryWithURL:url error:&error];
      for (int k = 0; k < 3; ++k) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(kernels[f][k])];
        pipes[f][k] = fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!pipes[f][k] || pipes[f][k].maxTotalThreadsPerThreadgroup < 128)
          die(kernels[f][k]);
      }
      for (int bank = 0; bank < BANKS; ++bank)
        make_bank((format)f, bank);
    }

    x = noisy(PROMPT_ROWS * HIDDEN, 0.5f, 1);
    shared = noisy(MOST_ROWS * HIDDEN, 0.1f, 2);
    probs = buffer(MOST_ROWS * TOP * 2);
    for (int i = 0; i < MOST_ROWS * TOP; ++i)
      ((uint16_t *)probs.contents)[i] = bf16(1.0f / (float)(2 + i % TOP));
    mid = buffer(MOST_ROWS * TOP * MID * 2);
    out = buffer(MOST_ROWS * HIDDEN * 2);
    act = buffer((size_t)EXPERTS * 64 * MID * 2);
    owner = buffer(EXPERTS * 4 * 4);
    runs = buffer((EXPERTS + 1) * 4);
    source = buffer(EXPERTS * 64 * 4);
    // Eight different experts for each row of each layer.
    ids = buffer(LAYERS * MOST_ROWS * TOP * 4);
    uint32_t *id = ids.contents;
    for (int i = 0; i < LAYERS * MOST_ROWS * TOP; ++i)
      for (uint64_t again = 0, same = 1; same; ++again) {
        id[i] = (uint32_t)(mix((uint64_t)i * 977 + again) % EXPERTS);
        same = 0;
        for (int j = i - i % TOP; j < i; ++j)
          same |= id[j] == id[i];
      }

    int failed = 0;
    for (int f = 0; f < FORMATS; ++f)
      failed |= check((format)f);
    fflush(stdout);
    if (failed)
      return 1;

    for (uint32_t rows = 1; rows <= MOST_ROWS; rows += rows == 1 ? 3 : 2) {
      char what[64];
      snprintf(what, sizeof what, "decode step, %u row%s", rows, rows > 1 ? "s" : "");
      time_formats(what, step_layer, rows, LAYERS * REPEAT, REPEAT);
    }
    for (uint32_t rows = 16; rows <= 64; rows *= 4) {
      char what[64];
      snprintf(what, sizeof what, "prompt layer, %u tokens", rows * EXPERTS / TOP);
      plan_prompt(rows);
      time_formats(what, prompt_layer, rows, BANKS * REPEAT, BANKS * REPEAT);
    }
    return 0;
  }
}
