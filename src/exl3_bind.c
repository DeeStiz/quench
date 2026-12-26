// Bind EXL3 to native buffers. Keep the packed matrices in their file layout.
#include "exl3.h"
#include "exl3_banks.h"
#include "expert_layer.h"
#include "stage_device.h"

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

static const void *host_data(const qd_bound_tensor *t) {
  // Sealed copies, like file views, expose their bytes as a mapped span.
  const void *data = stage_mapped_data(t->handle);
  return data ? data : stage_data(t->handle);
}

static uint32_t allocate(uint64_t bytes) {
  int h = stage_buffer(bytes);
  return h > 0 ? (uint32_t)h : 0;
}

static const qd_bound_tensor *find(const qd_weights *weights, const char *name) {
  for (uint32_t i = 0; i < qd_weights_count(weights); ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(weights, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

int qd_exl3_bf16(const qd_bound_tensor *t, uint32_t *out, char *error, size_t size) {
  if (t->dtype == QD_TYPE_BF16) {
    *out = t->handle;
    return 0;
  }
  if (t->dtype != QD_TYPE_F16 && t->dtype != QD_TYPE_F32)
    return fail(error, size, "cannot convert %s to BF16", t->name);
  uint64_t n = t->bytes / (t->dtype == QD_TYPE_F16 ? 2 : 4);
  const uint8_t *from = host_data(t);
  uint16_t *to = from && (*out = allocate(n * 2)) ? stage_data(*out) : NULL;
  if (!to)
    return fail(error, size, "cannot convert %s", t->name);
  for (uint64_t i = 0; i < n; ++i) {
    float value;
    if (t->dtype == QD_TYPE_F16) {
      _Float16 h;
      memcpy(&h, from + 2 * i, sizeof h);
      value = h;
    } else
      memcpy(&value, from + 4 * i, sizeof value);
    to[i] = qd_bf16_nearest(value);
  }
  return stage_seal_buffer(*out) ? fail(error, size, "cannot seal %s", t->name) : 0;
}

static int exl3_factor(const qd_weights *weights, const char *base, uint32_t *out,
                  bool input, char *error, size_t size) {
  char full[512];
  snprintf(full, sizeof full, "%s.%s", base, input ? "suh" : "svh");
  const qd_bound_tensor *t = find(weights, full);
  if (t) {
    *out = t->handle;
    return 0;
  }
  // Legacy signs are packed least significant bit first. Expand only the
  // per-channel factors, leaving all trellis tiles in their file layout.
  snprintf(full, sizeof full, "%s.%s", base, input ? "su" : "sv");
  t = find(weights, full);
  if (!t)
    return fail(error, size, "missing tensor %s", full);
  const uint8_t *from = host_data(t);
  _Float16 *to = from && (*out = allocate(t->bytes * 16u)) ? stage_data(*out) : NULL;
  if (!to)
    return fail(error, size, "cannot expand %s", t->name);
  for (uint64_t i = 0; i < t->rows * 16u; ++i)
    to[i] = (from[i / 8u] >> (i % 8u)) & 1u ? -1 : 1;
  return stage_seal_buffer(*out) ? fail(error, size, "cannot seal %s", t->name) : 0;
}

int qd_exl3_bind_matrix(const qd_weights *weights, const char *base, qd_matrix *out,
                        char *error, size_t size) {
  char full[512];
  snprintf(full, sizeof full, "%s.trellis", base);
  const qd_bound_tensor *t = find(weights, full);
  if (!t) {
    snprintf(full, sizeof full, "%s.weight", base);
    t = find(weights, full);
    if (!t || (t->dtype != QD_TYPE_BF16 && t->dtype != QD_TYPE_F16))
      return fail(error, size, "missing or invalid tensor %s", full);
    *out = (qd_matrix){.weight = t->handle, .bits = t->dtype == QD_TYPE_F16 ? QD_EXL3_F16 : 0};
    return 0;
  }
  if (!t->rows || !t->columns)
    return fail(error, size, "invalid EXL3 matrix %s", full);
  snprintf(full, sizeof full, "%s.mul1", base);
  const qd_bound_tensor *marker = find(weights, full);
  bool mul1 = marker != NULL;
  if (!marker) {
    snprintf(full, sizeof full, "%s.mcg", base);
    marker = find(weights, full);
  }
  // The marker stores the multiplier used by the packed codebook. Check
  // the actual payload before selecting a kernel that hardcodes that value.
  if (marker) {
    const void *data = host_data(marker);
    uint32_t multiplier;
    if (!data || marker->bytes != sizeof multiplier)
      return fail(error, size, "cannot read %s", marker->name);
    memcpy(&multiplier, data, sizeof multiplier);
    if (multiplier != (mul1 ? 0x83dcd12du : 0xcbac1fedu))
      return fail(error, size, "%s: unsupported EXL3 codebook multiplier", marker->name);
  }
  uint64_t words = t->bytes / 2 / t->rows / t->columns;
  *out = (qd_matrix){.weight = t->handle, .bits = QD_EXL3_PACKED + (uint32_t)(words / 8u),
                     .group = mul1 ? 2 : marker ? 1 : 0};
  return exl3_factor(weights, base, &out->scales, true, error, size) ||
         exl3_factor(weights, base, &out->biases, false, error, size);
}

static int bind_bank(const qd_weights *weights, const char *base, qd_matrix *out,
                      uint32_t *offsets, char *error, size_t size) {
  static const char *const fields[] = {"trellis", "suh", "svh", "offsets"};
  uint32_t handles[4];
  for (unsigned i = 0; i < 4; ++i) {
    char name[512];
    snprintf(name, sizeof name, "%s.%s", base, fields[i]);
    const qd_bound_tensor *t = find(weights, name);
    if (!t || !t->stored || t->stored->change != QD_EXL3_BANK)
      return fail(error, size, "%s: missing EXL3 bank", name);
    handles[i] = t->handle;
  }
  *out = (qd_matrix){handles[0], handles[1], handles[2], QD_EXL3_PACKED, 0};
  *offsets = handles[3];
  return 0;
}

int qd_expert_bind_exl3(const qd_weights *weights, const char *stem,
                         qd_expert_layer *l, char *error, size_t size) {
  char base[256];
  snprintf(base, sizeof base, "%smlp.gate", stem);
  if (qd_exl3_bind_matrix(weights, base, &l->router, error, size))
    return -1;
  static const char *const parts[] = {"gate_proj", "up_proj", "down_proj"};
  qd_matrix *const banks[] = {&l->gate, &l->up, &l->down};
  for (uint32_t i = 0; i < 3; ++i) {
    snprintf(base, sizeof base, "%smlp.switch_mlp.%s", stem, parts[i]);
    if (bind_bank(weights, base, banks[i], &l->offsets[i], error, size))
      return -1;
  }
  return 0;
}
