// The plain and quantized projections in an EXL3 safetensors folder.
#include "exl3.h"
#include "exl3_banks.h"

#include <stdarg.h>
#include <stdio.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

typedef struct {
  const qd_checkpoint *ck;
  const char *base;
  uint32_t found;
  char *error;
  size_t size;
} checker;

static const qd_tensor *field(checker *k, const char *suffix, bool required) {
  char name[512];
  snprintf(name, sizeof name, "%s.%s", k->base, suffix);
  for (uint32_t i = 0; i < qd_checkpoint_count(k->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(k->ck, i);
    if (!strcmp(t->name, name)) {
      ++k->found;
      return t;
    }
  }
  if (required)
    fail(k->error, k->size, "missing tensor %s", name);
  return NULL;
}

// Older exports store one sign bit per channel in place of F16 factors.
static int check_factor(checker *k, bool input, uint32_t n) {
  const qd_tensor *t = field(k, input ? "suh" : "svh", false);
  if (t) {
    if (t->dtype != QD_TYPE_F16 || t->rank != 1 || t->rows != n)
      return fail(k->error, k->size, "%s: expected F16 [%u]", t->name, n);
  } else {
    t = field(k, input ? "su" : "sv", true);
    if (!t)
      return -1;
    if (t->dtype != QD_TYPE_I16 || t->rank != 1 || t->rows != n / 16u)
      return fail(k->error, k->size, "%s: expected I16 [%u]", t->name, n / 16u);
  }
  return 0;
}

static int check_trellis(checker *k, const qd_tensor *t,
                         uint32_t n, uint32_t K) {
  const qd_tensor *mcg = field(k, "mcg", false);
  const qd_tensor *mul1 = field(k, "mul1", false);
  const qd_tensor *marker = mcg ? mcg : mul1;
  if (mcg && mul1)
    return fail(k->error, k->size, "%s: conflicting EXL3 codebooks", t->name);
  if (marker && (marker->dtype != QD_TYPE_I32 || marker->rank > 1 || marker->rows != 1))
    return fail(k->error, k->size, "%s: expected an I32 codebook marker", marker->name);
  // Each 16 x 16 tile has 16 words per bit per weight. Only mul1 allows half steps.
  if (K % 128u || n % 128u || t->dtype != QD_TYPE_I16 || t->rank != 3 ||
      t->rows != K / 16u || t->columns != n / 16u)
    return fail(k->error, k->size, "%s: expected EXL3 I16 tiles for [%u, %u]",
                t->name, n, K);
  uint64_t words = t->bytes / 2 / t->rows / t->columns;
  if (words < 16 || words > 128 || words % (mul1 ? 8u : 16u))
    return fail(k->error, k->size, "%s: unsupported EXL3 tile width", t->name);
  return check_factor(k, true, K) || check_factor(k, false, n);
}

int qd_exl3_check_matrix(const qd_checkpoint *ck, const char *base, uint32_t K, uint32_t N,
                         bool embed, uint32_t *consumed, char *error, size_t size) {
  checker k = {ck, base, 0, error, size};
  if (!K || !N || N > UINT32_MAX - 127 || strlen(base) > 500)
    return fail(error, size, "invalid EXL3 dimensions or name");
  const qd_tensor *packed = field(&k, "trellis", false);
  if (packed) {
    if (embed)
      return fail(error, size, "EXL3 embeddings must be F16 or BF16");
    if (check_trellis(&k, packed, (N + 127u) & ~127u, K))
      return -1;
  } else {
    const qd_tensor *plain = field(&k, "weight", true);
    if (!plain)
      return -1;
    if ((plain->dtype != QD_TYPE_F16 && plain->dtype != QD_TYPE_BF16) || plain->rank != 2 ||
        plain->rows != N || plain->columns != K)
      return fail(error, size, "%s: expected F16 or BF16 [%u, %u]", plain->name, N, K);
  }
  *consumed += k.found;
  return 0;
}

uint64_t qd_exl3_sign_bytes(const qd_tensor *t) {
  const char *dot = strrchr(t->name, '.');
  return dot && (!strcmp(dot, ".su") || !strcmp(dot, ".sv")) ? t->bytes * 16u : 0;
}

int qd_exl3_check_bank(const qd_checkpoint *ck, const char *base, uint32_t experts,
                       uint32_t K, uint32_t N, uint32_t *consumed, char *error, size_t size) {
  checker k = {ck, base, 0, error, size};
  const qd_tensor *t = field(&k, "trellis", true), *u = field(&k, "suh", true),
                  *v = field(&k, "svh", true), *m = field(&k, "offsets", true);
  if (!t || !u || !v || !m)
    return -1;
  // Only the checkpoint reader can create these virtual tensors. It has
  // validated each projection's dimensions, width, factors and source ranges.
  if (!t->stored || t->stored->change != QD_EXL3_BANK ||
      !u->stored || u->stored->change != QD_EXL3_BANK ||
      !v->stored || v->stored->change != QD_EXL3_BANK ||
      !m->stored || m->stored->change != QD_EXL3_BANK ||
      u->rows != experts || u->columns != K || v->rows != experts || v->columns != N ||
      m->rows != experts || m->columns != 3)
    return fail(error, size, "%s: expected %u packed EXL3 experts [%u, %u]", base, experts, N, K);
  *consumed += k.found;
  return 0;
}
