#include "affine_load.h"

#include "affine_format.h"
#include "weight_read.h"

#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

static const qd_tensor *find(const qd_checkpoint *ck, const char *module, const char *part) {
  size_t length = strlen(module);
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strncmp(t->name, module, length) && !strcmp(t->name + length, part))
      return t;
  }
  return NULL;
}

static int is(const qd_tensor *t, uint8_t dtype, uint32_t width, uint32_t rows, uint64_t columns) {
  return t && t->dtype == dtype && t->rank == 2 && t->rows == rows && t->columns == columns &&
         t->bytes == columns * rows * width;
}

static void *contents(const qd_checkpoint *ck, const qd_tensor *t) {
  int fd = openat(qd_checkpoint_directory(ck), qd_checkpoint_shard(ck, t->shard),
                  O_RDONLY | O_CLOEXEC);
  void *raw = fd < 0 ? NULL : malloc(t->bytes);
  if (raw && qd_weight_read_one(fd, raw, t->offset, t->bytes)) {
    free(raw);
    raw = NULL;
  }
  if (fd >= 0)
    close(fd);
  return raw;
}

static int format(const qd_checkpoint *ck, const char *module, qd_affine *f, char *error,
                  size_t size) {
  int fd = openat(qd_checkpoint_directory(ck), "config.json", O_RDONLY | O_CLOEXEC);
  json_t *config = fd < 0 ? NULL : json_loadfd(fd, JSON_REJECT_DUPLICATES, NULL);
  if (fd >= 0)
    close(fd);
  int status = config ? qd_affine_parse(json_object_get(config, "quantization"), module, NULL, f,
                                        error, size)
                      : fail(error, size, "cannot read config.json");
  json_decref(config);
  if (!status && f->lut)
    status = fail(error, size, "%s uses lut4; CPU weight loader reads MLX affine codes only",
                  module);
  f->table = QD_TYPE_BF16;
  return status;
}

int qd_affine_load(const qd_checkpoint *ck, const char *module, uint32_t n, uint32_t k, float *out,
                   char *error, size_t size) {
  const qd_tensor *t[3] = {find(ck, module, ".weight"), find(ck, module, ".scales"),
                           find(ck, module, ".biases")};
  size_t count = (size_t)n * k;
  qd_affine f = {0};
  if (!t[1]) {
    if (!is(t[0], QD_TYPE_BF16, 2, n, k))
      return fail(error, size, "%s.weight is missing or not BF16 [%u, %u]", module, n, k);
  } else {
    if (format(ck, module, &f, error, size))
      return -1;
    if (k % f.group || !is(t[0], QD_TYPE_U32, 4, n, qd_affine_words(f, k)) ||
        !is(t[1], QD_TYPE_BF16, 2, n, qd_affine_groups(f, k)) ||
        !is(t[2], QD_TYPE_BF16, 2, n, qd_affine_groups(f, k)))
      return fail(error, size,
                  "%s does not hold [%u, %u] weights as %u-bit codes in groups of %u with BF16 "
                  "scales (config.json)",
                  module, n, k, f.bits, f.group);
  }
  if (!out)
    return 0;
  void *raw[3] = {0};
  int parts = f.bits ? 3 : 1, ok = 1;
  for (int i = 0; i < parts; ++i)
    ok = ok && (raw[i] = contents(ck, t[i]));
  if (ok && f.bits)
    qd_affine_weights(f, raw[0], raw[1], raw[2], count, out);
  else if (ok)
    for (size_t i = 0; i < count; ++i) {
      uint32_t bits = (uint32_t)((const uint16_t *)raw[0])[i] << 16;
      memcpy(out + i, &bits, sizeof bits);
    }
  for (int i = 0; i < parts; ++i)
    free(raw[i]);
  return ok ? 0 : fail(error, size, "cannot read %s", module);
}
