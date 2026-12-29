// Formats, kernel names, dispatch sizes and CPU loads of MLX affine matrices
// (CPU only).
#include "../src/affine_format.h"
#include "../src/affine_load.h"
#include "../src/checkpoint.h"

#include <assert.h>
#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char error[512];

static int parse(const char *json, const char *module, const char *key, qd_affine *out) {
  json_t *root = json_loads(json, 0, NULL);
  assert(root);
  error[0] = 0;
  int status = qd_affine_parse(root, module, key, out, error, sizeof error);
  json_decref(root);
  return status;
}

static void accepts_g(const char *json, const char *module, const char *key,
                      unsigned bits, unsigned group, unsigned lut) {
  qd_affine f;
  assert(!parse(json, module, key, &f));
  assert(f.bits == bits && f.group == group && f.table == 0 && f.lut == lut);
}

static void accepts(const char *json, const char *module, const char *key, unsigned bits) {
  accepts_g(json, module, key, bits, 64, 0);
}

static void refuses(const char *json, const char *module, const char *reason) {
  qd_affine f = {.bits = 4};
  assert(parse(json, module, NULL, &f) == -1);
  assert(!f.bits && strstr(error, reason) && strstr(error, module));
}

static void test_parse(void) {
  // Published mixed files repeat the defaults, override some modules and mark
  // modules they left alone.
  static const char mixed[] =
      "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
      "\"a.q\":{\"group_size\":64,\"bits\":5,\"mode\":\"affine\"},"
      "\"a.k\":{\"group_size\":64,\"bits\":6},"
      "\"a.v\":{\"group_size\":64,\"bits\":8,\"mode\":null},"
      "\"a.norm\":false,\"a.up\":true,\"a.empty\":{},\"a.three\":{\"bits\":3},"
      "\"a.wide\":{\"bits\":4,\"group_size\":128},"
      "\"a.tight\":{\"bits\":4,\"group_size\":32},"
      "\"a.lut\":{\"mode\":\"lut4\",\"bits\":4,\"group_size\":64},"
      "\"a.badgrp\":{\"bits\":4,\"group_size\":256},"
      "\"a.fp4\":{\"mode\":\"nvfp4\",\"bits\":4,\"group_size\":16},"
      "\"a.text\":{\"bits\":\"4\"},\"a.number\":4}";
  accepts(mixed, "a.other", NULL, 4);
  accepts(mixed, "a.q", NULL, 5);
  accepts(mixed, "b.a.q", "a.q", 5);
  accepts(mixed, "a.k", NULL, 6);
  accepts(mixed, "a.v", NULL, 8);
  accepts(mixed, "a.up", NULL, 4);
  accepts(mixed, "a.three", NULL, 3);
  accepts_g(mixed, "a.wide", NULL, 4, 128, 0);
  accepts_g(mixed, "a.tight", NULL, 4, 32, 0);
  accepts_g(mixed, "a.lut", NULL, 4, 64, 1);
  // An entry that names no bits gets MLX's default, not the file's.
  accepts("{\"bits\":8,\"group_size\":64,\"m\":{\"group_size\":64}}", "m", NULL, 4);
  accepts("{\"bits\":8,\"group_size\":64}", "m", NULL, 8);
  accepts("{}", "m", NULL, 4);

  refuses(mixed, "a.norm", "not quantized");
  refuses(mixed, "a.badgrp", "4-bit codes in groups of 256");
  refuses(mixed, "a.fp4", "'nvfp4'");
  refuses(mixed, "a.text", QD_AFFINE_SUPPORTED);
  refuses(mixed, "a.number", "must be an object");
  refuses("{\"bits\":4,\"group_size\":16}", "m", "groups of 16");
  refuses("{\"mode\":\"lut4\",\"bits\":5,\"group_size\":64}", "m", "5-bit codes");
  static const int unsupported[] = {-1, 0, 1, 2, 7, 9, 16, 260};
  for (size_t i = 0; i < sizeof unsupported / sizeof *unsupported; ++i) {
    char json[64];
    snprintf(json, sizeof json, "{\"group_size\":64,\"bits\":%d}", unsupported[i]);
    refuses(json, "m", "3, 4, 5, 6 or 8-bit codes");
  }
  qd_affine f;
  assert(parse("[4, 64]", "m", NULL, &f) == -1 && strstr(error, "must be an object"));
  assert(qd_affine_parse(NULL, "m", NULL, &f, error, sizeof error) == -1);
  assert(qd_affine_parse(NULL, "m", NULL, &f, NULL, 0) == -1);
}

static void test_dispatch(void) {
  static const uint8_t bits[] = {3, 4, 5, 6, 8};
  static const uint8_t tables[] = {QD_TYPE_BF16, QD_TYPE_F16};
  const char *seen[10 * QD_AFFINE_KERNELS];
  size_t count = 0;
  assert(!qd_affine_register() && !qd_affine_register());
  for (size_t t = 0; t < 2; ++t)
    for (size_t b = 0; b < 5; ++b) {
      qd_affine f = {.bits = bits[b], .table = tables[t], .group = 64};
      const uint32_t k = 1536, n = 192;
      assert(qd_affine_words(f, k) == k / 32u * bits[b] && qd_affine_groups(f, k) == k / 64u);
      const char *const *names = qd_affine_kernels(f);
      assert(names);
      for (uint32_t i = 0; i < QD_AFFINE_KERNELS; ++i) {
        int gated = i == QD_AFFINE_SWIGLU;
        char width[8];
        snprintf(width, sizeof width, "_q%u", bits[b]);
        assert(strstr(names[i], width));
        assert(!!strstr(names[i], "_f16") == (tables[t] == QD_TYPE_F16));
        assert(!!strstr(names[i], "_swiglu") == gated);
        for (size_t j = 0; j < count; ++j)
          assert(strcmp(seen[j], names[i]));
        seen[count++] = names[i];
        // Another module may have registered the same kernel first.
        const qd_signature *s = qd_lookup(names[i]);
        assert(s && s->count == (gated ? 8 : 5) && s->writes == 1u << 4);
        assert(s->byte_reads == (gated ? 0xee : 0x0e));
      }
      for (uint32_t m = 1; m <= 200; ++m) {
        qd_op op = {0};
        assert(!qd_affine_project(f, k, n, m, &op));
        // Output channels of one threadgroup.
        uint32_t channels = m == 1 ? 16 : m <= QD_AFFINE_ROWS ? 4 : m <= 16 ? 32 : 64;
        assert(op.kernel == names[m <= 16 ? (m <= QD_AFFINE_ROWS ? m - 1 : QD_AFFINE_TILE)
                                          : QD_AFFINE_STAGED]);
        assert(op.count == 5 && op.groups[0] * channels == n && op.groups[2] == 1);
        assert(op.groups[1] == (m <= 16 ? 1 : (m + 63) / 64));
        assert(op.params[0] == k && op.params[1] == n);
        if (m <= 16) {
          assert(op.params[2] == bits[b] && op.params[3] == 64);
          assert(op.params[4] == (m <= QD_AFFINE_ROWS ? 0 : m));
        } else {
          assert(op.params[2] == m && op.params[3] == 64);
          assert(op.params[4] == n && op.params[5] == 0);
        }
        op = (qd_op){0};
        assert(!qd_affine_swiglu(f, k, n, m, &op));
        assert(op.kernel == names[QD_AFFINE_SWIGLU] && op.count == 8);
        assert(op.groups[0] * 64 == n && op.groups[1] == (m + 63) / 64);
        assert(op.params[2] == m && op.params[4] == n);
      }
      // Shapes no kernel takes, including a code index past 32 bits.
      qd_op op = {0};
      assert(qd_affine_project(f, 96, n, 1, &op) && qd_affine_project(f, k, 96, 1, &op));
      assert(qd_affine_project(f, 0, n, 1, &op) && qd_affine_project(f, k, 0, 1, &op));
      assert(qd_affine_project(f, k, n, 0, &op));
      assert(qd_affine_project(f, 1u << 16, 1u << 16, 1, &op));
      assert(qd_affine_swiglu(f, 96, n, 1, &op) && qd_affine_swiglu(f, 1u << 16, 1u << 16, 1, &op));
      assert(!op.kernel);
      // k need not fill the eight groups of a SIMD-group round.
      assert(!qd_affine_project(f, 704, n, 1, &op) && !qd_affine_project(f, 3840, n, 40, &op));
    }
  // LUT4 dispatch (6 buffers, BF16 and F16 tables, groups 32/64/128).
  for (size_t t = 0; t < 2; ++t) {
    qd_affine fl = {.bits = 4, .table = tables[t], .group = 64, .lut = 1};
    qd_op op = {0};
    assert(!qd_affine_project(fl, 1024, 192, 1, &op) && op.count == 6 &&
           strstr(op.kernel, "_lut4_r4"));
    assert(!qd_affine_project(fl, 1024, 192, 12, &op) && op.count == 6 &&
           strstr(op.kernel, "affine_short_nax_fast_lut4") && op.width == 256);
    assert(!qd_affine_project(fl, 1024, 192, 64, &op) && op.count == 6 &&
           strstr(op.kernel, "affine_staged_rows_lut4"));
    assert(qd_affine_swiglu(fl, 1024, 192, 64, &op) < 0);
  }
  // A packed type of GGUF: row kernels (1..5), 8-SG short tile (6..16), staged (17+).
  qd_affine f = qd_affine_packed(QD_TYPE_GGML + 21);
  const char *const *names = qd_affine_kernels(f);
  assert(f.bits == QD_TYPE_GGML + 21 && names && !strcmp(names[2], "affine_vector_three_iq3_s_r2"));
  for (uint32_t m = 1; m <= 80; ++m) {
    qd_op op = {0}, gated = {0};
    assert(!qd_affine_project(f, 1536, 192, m, &op) && !qd_affine_swiglu(f, 1536, 192, m, &gated));
    const qd_signature *s = qd_lookup(op.kernel);
    assert(s && s->count == 5 && s->writes == 1u << 4 && s->byte_reads == 0x0e);
    if (m <= QD_AFFINE_ROWS)
      assert(op.kernel == names[m - 1] && op.groups[0] * (m == 1 ? 16 : 4) == 192);
    else if (m <= 16)
      assert(!strcmp(op.kernel, "affine_short_rows_iq3_s") && op.params[4] == m &&
             op.groups[0] == 6 && op.width == 256);
    else
      assert(!strcmp(op.kernel, "affine_staged_rows_iq3_s") && op.params[2] == m &&
             op.groups[0] == 3 && op.groups[1] == (m + 63) / 64);
    assert(!strcmp(gated.kernel, "affine_staged_rows_iq3_s_swiglu") && qd_lookup(gated.kernel)->count == 8);
  }
  qd_op eight = {0};
  assert(!qd_affine_rows(f, 512, 64, 8, &eight) && !strcmp(eight.kernel, "affine_vector_n_8_iq3_s_r2"));
  assert(qd_affine_embed(f, 512, 1, 1e-5f, &eight)); // packed embeddings take no norm
  assert(!qd_affine_embed(f, 512, 3, 0, &eight) && !strcmp(eight.kernel, "affine_embed_iq3_s"));
  assert(qd_lookup(eight.kernel) && eight.groups[1] == 3);
  // Q8_1 has no kernels, and an ordinary type is not packed.
  assert(!qd_affine_packed(QD_TYPE_GGML + 9).bits && !qd_affine_packed(QD_TYPE_BF16).bits);
  assert(!qd_affine_packed(QD_TYPE_GGML + 21 + 256).bits);

  // No kernels before the tables' type is known, or for other formats.
  const qd_affine none[] = {{0},
                            {.bits = 4, .group = 64},
                            {.bits = 4, .group = 64, .table = QD_TYPE_F32},
                            {.bits = 4, .group = 256, .table = QD_TYPE_BF16},
                            {.bits = 2, .group = 64, .table = QD_TYPE_BF16},
                            {.bits = 9, .group = 64, .table = QD_TYPE_BF16}};
  for (size_t i = 0; i < sizeof none / sizeof *none; ++i) {
    qd_op op = {0};
    assert(!qd_affine_kernels(none[i]) && qd_affine_project(none[i], 512, 64, 1, &op));
  }
  assert(qd_affine_equal(none[1], none[1]) && !qd_affine_equal(none[1], none[2]));
  assert(!qd_affine_equal(none[2], none[3]) && !qd_affine_equal(none[3], none[4]));
}

// Up to eight rows on kernels that give a row its single-row bits.
static void test_rows(void) {
  static const char *const names[] = {"rows_q%u_r4%s",  "n_2_q%u_r2%s", "three_q%u_r2%s",
                                      "four_q%u_r2%s", "n_5_q%u_r2%s", "n_6_q%u_r2%s",
                                      "n_7_q%u_r2%s",  "n_8_q%u_r2%s"};
  static const uint8_t bits[] = {3, 4, 5, 6, 8};
  for (int t = 0; t < 2; ++t)
    for (size_t b = 0; b < 5; ++b) {
      qd_affine f = {.bits = bits[b], .table = t ? QD_TYPE_F16 : QD_TYPE_BF16, .group = 64};
      for (uint32_t m = 1; m <= 8; ++m) {
        qd_op op = {0}, same = {0};
        char name[64], suffix[48];
        assert(!qd_affine_rows(f, 2816, 2112, m, &op));
        snprintf(suffix, sizeof suffix, names[m - 1], bits[b], t ? "_f16" : "");
        snprintf(name, sizeof name, "affine_vector_%s", suffix);
        assert(!strcmp(op.kernel, name));
        assert(op.count == 5 && op.params[0] == 2816 && op.params[1] == 2112);
        assert(op.params[2] == bits[b] && op.params[3] == 64 && !op.params[4] && !op.params[5]);
        assert(op.groups[0] == 2112 / (m == 1 ? 16 : 4) && op.groups[1] == 1 && op.groups[2] == 1);
        assert(op.width == (m == 1 ? 128 : 64));
        const qd_signature *s = qd_lookup(op.kernel);
        assert(s && s->count == 5 && s->writes == 1u << 4 && s->byte_reads == 0x0e);
        if (m <= QD_AFFINE_ROWS)
          assert(!qd_affine_project(f, 2816, 2112, m, &same) && !memcmp(&op, &same, sizeof op));
      }
      qd_op op = {0};
      assert(qd_affine_rows(f, 2816, 2112, 9, &op) && qd_affine_rows(f, 2816, 2112, 0, &op));
      assert(qd_affine_rows(f, 100, 2112, 1, &op) && !op.kernel);

      assert(!qd_affine_embed(f, 5376, 700, 1e-6f, &op));
      float eps;
      memcpy(&eps, op.params + 2, sizeof eps);
      assert(!strcmp(op.kernel, "affine_embed") && op.count == 5 && eps == 1e-6f);
      assert(op.params[0] == 5376 && op.params[1] == 700 && op.params[3] == bits[b]);
      assert(op.params[4] == 64 && op.params[5] == (uint32_t)t);
      assert(op.groups[0] == 1 && op.groups[1] == 700 && op.groups[2] == 1 && op.width == 256);
      assert(qd_affine_embed(f, 5376, 0, 0, &op) && qd_affine_embed(f, 100, 1, 0, &op));
    }
  const qd_signature *s = qd_lookup("affine_embed");
  assert(s && s->count == 5 && s->writes == 1u << 4 && s->byte_reads == 0x0e);
  qd_op op = {0};
  const qd_affine two = {.bits = 2, .table = QD_TYPE_BF16, .group = 64};
  assert(qd_affine_rows(two, 512, 64, 1, &op) && qd_affine_embed(two, 512, 1, 0, &op));
}

enum { K = 192, N = 3 };

static uint32_t next(void) {
  static uint32_t state = 1;
  return state = state * 1664525u + 1013904223u;
}

static float widen(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// Any scale and bias of ordinary size.
static uint16_t table_value(void) { return (uint16_t)((next() >> 16 & 0x807f) | 0x3c00); }

typedef struct {
  uint32_t codes[N * K / 32 * 8];
  uint16_t scales[N * K / 64], biases[N * K / 64];
  float weights[N * K];
} sample;

// Codes and their weights, with the codes placed one bit at a time.
static void fill(sample *m, uint32_t bits) {
  memset(m, 0, sizeof *m);
  for (size_t i = 0; i < N * K / 64; ++i)
    m->scales[i] = table_value(), m->biases[i] = table_value();
  for (size_t i = 0; i < N * K; ++i) {
    uint32_t code = next() >> (32 - bits);
    for (uint32_t b = 0; b < bits; ++b)
      m->codes[(i * bits + b) / 32] |= (code >> b & 1u) << (i * bits + b) % 32;
    float exact = fmaf((float)code, widen(m->scales[i / 64]), widen(m->biases[i / 64]));
    // The nearest BF16 is one of the two around it, the even one in a tie.
    uint32_t u;
    memcpy(&u, &exact, sizeof u);
    float down = widen((uint16_t)(u >> 16)), up = widen((uint16_t)((u >> 16) + 1));
    float a = fabsf(exact - down), b = fabsf(up - exact);
    m->weights[i] = a < b || (a == b && !(u >> 16 & 1)) ? down : up;
  }
}

static void test_weights(void) {
  static const uint8_t bits[] = {4, 5, 6, 8};
  static sample m;
  static float out[N * K];
  for (size_t b = 0; b < 4; ++b)
    for (int round = 0; round < 20; ++round) {
      fill(&m, bits[b]);
      qd_affine f = {.bits = bits[b], .table = QD_TYPE_BF16, .group = 64};
      qd_affine_weights(f, m.codes, m.scales, m.biases, N * K, out);
      assert(!memcmp(out, m.weights, sizeof out));
    }
}

typedef struct {
  FILE *body;
  char header[4096];
  size_t length;
  long at;
} writer;

static void tensor(writer *w, const char *name, const char *dtype, unsigned rows, unsigned columns,
                   const void *data, size_t bytes) {
  w->length += (size_t)snprintf(
      w->header + w->length, sizeof w->header - w->length,
      "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[%ld,%ld]}",
      w->length ? "," : "{", name, dtype, rows, columns, w->at, w->at + (long)bytes);
  assert(w->length < sizeof w->header - 2);
  assert(fwrite(data, 1, bytes, w->body) == bytes);
  w->at += (long)bytes;
}

static void affine(writer *w, const char *module, const sample *m, unsigned bits) {
  char name[128];
  snprintf(name, sizeof name, "%s.weight", module);
  tensor(w, name, "U32", N, K * bits / 32, m->codes, N * K * bits / 8);
  snprintf(name, sizeof name, "%s.scales", module);
  tensor(w, name, "BF16", N, K / 64, m->scales, sizeof m->scales);
  snprintf(name, sizeof name, "%s.biases", module);
  tensor(w, name, "BF16", N, K / 64, m->biases, sizeof m->biases);
}

static void put(const char *dir, const char *name, const void *data, size_t bytes) {
  char path[128];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(data, 1, bytes, f) == bytes && !fclose(f));
}

// Whole modules from a file, each in its own format.
static void test_load(void) {
  char dir[] = "/tmp/affine_load_test_XXXXXX", path[128];
  assert(mkdtemp(dir));
  static sample five, eight, two;
  fill(&five, 5), fill(&eight, 8), fill(&two, 4);
  static uint16_t plain[N * K];
  for (size_t i = 0; i < N * K; ++i)
    plain[i] = table_value();
  static const char config[] =
      "{\"quantization\":{\"bits\":5,\"group_size\":64,"
      "\"embed_vision.wide\":{\"bits\":8,\"group_size\":64},"
      "\"embed_vision.two\":{\"bits\":2,\"group_size\":64},"
      "\"embed_vision.wrong\":{\"bits\":6,\"group_size\":64}}}";
  put(dir, "config.json", config, sizeof config - 1);
  writer w = {.body = tmpfile()};
  assert(w.body);
  tensor(&w, "embed_vision.plain.weight", "BF16", N, K, plain, sizeof plain);
  affine(&w, "embed_vision.narrow", &five, 5);
  affine(&w, "embed_vision.wide", &eight, 8);
  affine(&w, "embed_vision.two", &two, 4);
  affine(&w, "embed_vision.wrong", &two, 4);
  tensor(&w, "embed_vision.half.weight", "F16", N, K, plain, sizeof plain);
  w.header[w.length++] = '}';
  while (w.length % 8)
    w.header[w.length++] = ' ';
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  uint64_t length = w.length;
  assert(f && fwrite(&length, 1, 8, f) == 8 && fwrite(w.header, 1, w.length, f) == w.length);
  rewind(w.body);
  for (int c; (c = getc(w.body)) != EOF;)
    putc(c, f);
  assert(!fclose(f) && !fclose(w.body));

  qd_checkpoint *ck = qd_checkpoint_open(dir, error, sizeof error);
  if (!ck) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  static float out[N * K];
#define LOAD(MODULE, ROWS, COLUMNS, OUT)                                                      \
  qd_affine_load(ck, "embed_vision." MODULE, ROWS, COLUMNS, OUT, error, sizeof error)
  assert(!LOAD("narrow", N, K, NULL) && !LOAD("narrow", N, K, out));
  assert(!memcmp(out, five.weights, sizeof out));
  assert(!LOAD("wide", N, K, out) && !memcmp(out, eight.weights, sizeof out));
  assert(!LOAD("plain", N, K, out));
  for (size_t i = 0; i < N * K; ++i)
    assert(out[i] == widen(plain[i]));
  out[0] = 42;
  assert(LOAD("two", N, K, out) && strstr(error, "embed_vision.two has 2-bit codes"));
  assert(LOAD("wrong", N, K, out));
  assert(!strcmp(error, "embed_vision.wrong does not hold [3, 192] weights as 6-bit codes in "
                        "groups of 64 with BF16 scales (config.json)"));
  assert(LOAD("wide", N, K + 64, NULL) && LOAD("wide", N + 1, K, NULL));
  assert(LOAD("plain", N, K + 64, out) && strstr(error, "embed_vision.plain.weight is missing"));
  assert(LOAD("half", N, K, out) && LOAD("absent", N, K, out) && LOAD("wid", N, K, out));
  assert(out[0] == 42);
#undef LOAD
  qd_checkpoint_close(ck);
  unlink(path);
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);
}

static void test_selection(void) {
  qd_affine formats[] = {{4, QD_TYPE_BF16, 64, 0}, {6, QD_TYPE_F16, 64, 0},
                         {3, QD_TYPE_BF16, 32, 0}, {4, QD_TYPE_F16, 64, 1},
                         qd_affine_packed(QD_TYPE_GGML + 21)};
  for (size_t i = 0; i < sizeof formats / sizeof *formats; ++i) {
    qd_affine f = formats[i];
    const char *const *names = qd_affine_kernels(f);
    for (uint32_t m = 1; m <= 65; ++m) {
      qd_op op = {0};
      assert(!qd_affine_select(f, 1024, 512, m, QD_PROJECT_TILE64, &op));
      assert(op.kernel == names[QD_AFFINE_STAGED] && op.groups[1] == (m + 63) / 64);
      assert((qd_affine_select(f, 1024, 512, m, QD_PROJECT_EXACT, &op) == 0) == (m <= 8));
      if (m <= 8)
        assert(op.width == (m == 1 ? 128 : 64) && op.params[2] == f.bits);
      int tiled = m <= 16;
      assert((qd_affine_select(f, 1024, 512, m, QD_PROJECT_TILE16, &op) == 0) == tiled);
      if (tiled) {
        assert(op.params[4] == m && op.groups[0] == 16 && op.groups[1] == 1);
        if (f.bits >= QD_TYPE_GGML)
          assert(!strcmp(op.kernel, "affine_short_rows_iq3_s") && op.width == 256);
        else
          assert(op.kernel == names[QD_AFFINE_TILE] && op.width == 256);
      }
    }
    qd_op op = {0};
    assert(qd_affine_select(f, 1024, 512, 4, (qd_affine_request)99, &op) < 0);
    assert(qd_affine_project(f, 1024, 512, UINT32_MAX, &op) < 0);
    assert(qd_affine_project(f, 512, 1024, 1u << 22, &op) < 0);
    assert(!op.kernel);
  }
}

int main(void) {
  test_selection();
  test_parse();
  test_dispatch();
  test_rows();
  test_weights();
  test_load();
  puts("affine_format_test: ok");
  return 0;
}
