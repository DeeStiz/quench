// Formats, kernel names and dispatch sizes of MLX affine matrices (CPU only).
#include "../src/affine_format.h"
#include "../src/checkpoint.h"

#include <assert.h>
#include <jansson.h>
#include <stdio.h>
#include <string.h>

static char error[512];

static int parse(const char *json, const char *module, const char *key, qd_affine *out) {
  json_t *root = json_loads(json, 0, NULL);
  assert(root);
  error[0] = 0;
  int status = qd_affine_parse(root, module, key, out, error, sizeof error);
  json_decref(root);
  return status;
}

static void accepts(const char *json, const char *module, const char *key, unsigned bits) {
  qd_affine f;
  assert(!parse(json, module, key, &f));
  assert(f.bits == bits && f.group == 64 && f.table == 0);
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
      "\"a.fp4\":{\"mode\":\"nvfp4\",\"bits\":4,\"group_size\":16},"
      "\"a.text\":{\"bits\":\"4\"},\"a.number\":4}";
  accepts(mixed, "a.other", NULL, 4);
  accepts(mixed, "a.q", NULL, 5);
  accepts(mixed, "b.a.q", "a.q", 5);
  accepts(mixed, "a.k", NULL, 6);
  accepts(mixed, "a.v", NULL, 8);
  accepts(mixed, "a.up", NULL, 4);
  // An entry that names no bits gets MLX's default, not the file's.
  accepts("{\"bits\":8,\"group_size\":64,\"m\":{\"group_size\":64}}", "m", NULL, 4);
  accepts("{\"bits\":8,\"group_size\":64}", "m", NULL, 8);
  accepts("{}", "m", NULL, 4);

  refuses(mixed, "a.norm", "not quantized");
  refuses(mixed, "a.three", "3-bit codes in groups of 64");
  refuses(mixed, "a.wide", "4-bit codes in groups of 128");
  refuses(mixed, "a.fp4", "'nvfp4'");
  refuses(mixed, "a.text", QD_AFFINE_SUPPORTED);
  refuses(mixed, "a.number", "must be an object");
  refuses("{\"bits\":4,\"group_size\":32}", "m", "groups of 32");
  static const int unsupported[] = {-1, 0, 1, 2, 3, 7, 9, 16, 260};
  for (size_t i = 0; i < sizeof unsupported / sizeof *unsupported; ++i) {
    char json[64];
    snprintf(json, sizeof json, "{\"group_size\":64,\"bits\":%d}", unsupported[i]);
    refuses(json, "m", "4, 5, 6 or 8-bit codes");
  }
  qd_affine f;
  assert(parse("[4, 64]", "m", NULL, &f) == -1 && strstr(error, "must be an object"));
  assert(qd_affine_parse(NULL, "m", NULL, &f, error, sizeof error) == -1);
  assert(qd_affine_parse(NULL, "m", NULL, &f, NULL, 0) == -1);
}

static void test_dispatch(void) {
  static const uint8_t bits[] = {4, 5, 6, 8};
  static const uint8_t tables[] = {QD_TYPE_BF16, QD_TYPE_F16};
  const char *seen[8 * QD_AFFINE_KERNELS];
  size_t count = 0;
  assert(!qd_affine_register() && !qd_affine_register());
  for (size_t t = 0; t < 2; ++t)
    for (size_t b = 0; b < 4; ++b) {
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
      assert(qd_affine_project(f, 256, n, 1, &op) && qd_affine_project(f, k, 96, 1, &op));
      assert(qd_affine_project(f, 0, n, 1, &op) && qd_affine_project(f, k, 0, 1, &op));
      assert(qd_affine_project(f, k, n, 0, &op));
      assert(qd_affine_project(f, 1u << 16, 1u << 16, 1, &op));
      assert(qd_affine_swiglu(f, 256, n, 1, &op) && qd_affine_swiglu(f, 1u << 16, 1u << 16, 1, &op));
      assert(!op.kernel);
    }
  // No kernels before the tables' type is known, or for other formats.
  const qd_affine none[] = {{0},
                            {.bits = 4, .group = 64},
                            {.bits = 4, .group = 64, .table = QD_TYPE_F32},
                            {.bits = 4, .group = 128, .table = QD_TYPE_BF16},
                            {.bits = 3, .group = 64, .table = QD_TYPE_BF16},
                            {.bits = 9, .group = 64, .table = QD_TYPE_BF16}};
  for (size_t i = 0; i < sizeof none / sizeof *none; ++i) {
    qd_op op = {0};
    assert(!qd_affine_kernels(none[i]) && qd_affine_project(none[i], 512, 64, 1, &op));
  }
  assert(qd_affine_equal(none[1], none[1]) && !qd_affine_equal(none[1], none[2]));
  assert(!qd_affine_equal(none[2], none[3]) && !qd_affine_equal(none[3], none[4]));
}

int main(void) {
  test_parse();
  test_dispatch();
  puts("affine_format_test: ok");
  return 0;
}
