// Default Metal stage backend, weight binder and submission helper for the
// Qwen4 graph builder. Kept out of decode_build*.c so the memory planner
// (build/quench) can link and run the exact builders without Metal.
#include "decode_build_internal.h"
#include "stage_device.h"
#include "exl3.h"

static int default_buffer(void *ctx, size_t bytes) {
  (void)ctx;
  return stage_buffer(bytes);
}

static void *default_data(void *ctx, unsigned index) {
  (void)ctx;
  return stage_data(index);
}

static const void *default_mapped_data(void *ctx, unsigned index) {
  (void)ctx;
  return stage_mapped_data(index);
}

static int default_seal_buffer(void *ctx, unsigned index) {
  (void)ctx;
  return stage_seal_buffer(index);
}

static const char *default_architecture(void *ctx) {
  (void)ctx;
  return stage_architecture();
}

static const qd_stage_hooks k_default_hooks = {
    .buffer = default_buffer,
    .data = default_data,
    .mapped_data = default_mapped_data,
    .seal_buffer = default_seal_buffer,
    .architecture = default_architecture,
};

qd_model *qd_model_new(uint32_t capacity, uint32_t layers, const uint8_t *kinds,
                       uint32_t ple_layer) {
  return qd_model_new_hooks(capacity, layers, kinds, ple_layer, &k_default_hooks);
}

// ---- mlx-lm text exports -------------------------------------------------
// mlx-community's Qwen4 MoE text exports (mlx-lm) name the trunk model.* and
// the head lm_head.*, quantize every matrix to 4 bits in groups of 64, merge
// each hyper connection's block inject into the last four rows of its mix
// down, store the folded norms as 1 + w and drop the n-gram weight scale.
// The binder renames, splits and zero-extends them into the oQ layout the
// graphs read. Every conversion keeps the dequantized values exact.

static uint8_t *new_weight(qd_model *m, uint64_t bytes, int *handle) {
  *handle = m->hooks.buffer(m->hooks.ctx, bytes);
  uint8_t *data = *handle < 0 ? NULL : m->hooks.data(m->hooks.ctx, (unsigned)*handle);
  if (!data)
    qd_db_fail(m, "cannot create a converted weight");
  return data;
}

static int bind_new(qd_model *m, const char *name, int handle, uint64_t bytes,
                    uint8_t dtype, uint32_t rank, uint64_t rows, uint64_t columns) {
  if (m->hooks.seal_buffer(m->hooks.ctx, (unsigned)handle))
    return qd_db_fail(m, "cannot seal %s", name);
  if (qd_bind_weight(m, name, (uint32_t)handle, bytes, 0))
    return -1;
  qd_db_set_meta(m, name, dtype, rank, rows, columns);
  return 0;
}

static int bind_widened(qd_model *m, const char *name, const uint8_t *src,
                        uint64_t first, uint64_t rows, uint32_t k, uint32_t bits) {
  uint64_t row_bytes = (uint64_t)k * bits / 8, bytes = rows * row_bytes;
  int h;
  uint8_t *dst = new_weight(m, bytes, &h);
  if (!dst)
    return -1;
  qd_widen_q4(src + first * (k / 2), rows, k, bits, dst);
  return bind_new(m, name, h, bytes, QD_TYPE_U32, 2, rows, row_bytes / 4);
}

static int bind_rows(qd_model *m, const char *name, const uint8_t *src,
                     uint64_t first, uint64_t rows, uint64_t row_bytes,
                     uint8_t dtype, uint64_t columns) {
  int h;
  uint8_t *dst = new_weight(m, rows * row_bytes, &h);
  if (!dst)
    return -1;
  memcpy(dst, src + first * row_bytes, rows * row_bytes);
  return bind_new(m, name, h, rows * row_bytes, dtype, 2, rows, columns);
}

static int bind_unfolded(qd_model *m, const char *name, const qd_bound_tensor *t,
                         const uint8_t *src) {
  int h;
  uint8_t *dst = new_weight(m, t->bytes, &h);
  if (!dst)
    return -1;
  for (uint64_t i = 0; i < t->bytes / 2; ++i) {
    uint16_t v;
    memcpy(&v, src + 2 * i, 2);
    uint16_t w;
    if (qd_bf16_unfold(v, &w))
      return qd_db_fail(m, "%s: cannot recover w from 1 + w exactly", name);
    memcpy(dst + 2 * i, &w, 2);
  }
  return bind_new(m, name, h, t->bytes, t->dtype, t->rank, t->rows, t->columns);
}

static const uint8_t *host_bytes(const qd_model *m, uint32_t handle) {
  const void *p = m->hooks.mapped_data(m->hooks.ctx, handle);
  return p ? p : m->hooks.data(m->hooks.ctx, handle);
}

static int bind_mlx(qd_model *m, const qd_bound_tensor *t, const char *name) {
  qd_mlx_copy copy;
  int convert = qd_mlx_layout(t->name, t->dtype, t->rank, t->rows, t->bytes, &copy);
  if (convert < 0)
    return qd_db_fail(m, "%s: unsupported mlx-lm tensor layout", name);
  if (!convert)
    return 0;
  const uint8_t *src = host_bytes(m, t->handle);
  if (!src)
    return qd_db_fail(m, "cannot read %s", name);
  if (copy.unfold)
    return bind_unfolded(m, name, t, src) ? -1 : 1;
  uint64_t first = 0;
  char other[300];
  for (unsigned part = 0; part < (copy.inject ? 2u : 1u); ++part) {
    uint64_t rows = part ? copy.inject : copy.rows;
    if (first) {
      const char *at = strstr(name, "input_mix_weight_down.");
      if (!at)
        return qd_db_fail(m, "cannot split %s", name);
      snprintf(other, sizeof other, "%.*sblock_inject_weight%s",
               (int)(at - name), name, strrchr(name, '.'));
      name = other;
    }
    int rc = copy.bits ? bind_widened(m, name, src, first, rows, copy.k, copy.bits)
                       : bind_rows(m, name, src, first, rows, copy.row_bytes, t->dtype, copy.k / 64);
    if (rc)
      return -1;
    first += rows;
  }
  return 1;
}

int qd_model_bind_weights(qd_model *m, const qd_weights *w) {
  int mlx = 0;
  for (uint32_t i = 0, n = qd_weights_count(w); i < n; ++i) {
    const char *name = qd_weights_tensor(w, i)->name;
    if (!strcmp(name, "language_model.lm_head.trellis"))
      m->exl3 = 1;
  }
  for (uint32_t i = 0, n = qd_weights_count(w); i < n; ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(w, i);
    uint32_t handle = t->handle, columns = t->columns, remainder = t->remainder;
    uint64_t bytes = t->bytes;
    char renamed[256];
    const char *name = t->name;
    if (!qd_q4_valid_offsets(name, t->stored))
      return qd_db_fail(m, "unexpected expert offsets %s", name);
    if (m->exl3) {
      const char *field = strrchr(name, '.');
      if (field && (!strcmp(field, ".mul1") || !strcmp(field, ".mcg"))) {
        const uint8_t *data = host_bytes(m, handle);
        uint32_t marker;
        if (!data || t->dtype != QD_TYPE_I32 || t->rank > 1 || bytes != sizeof marker)
          return qd_db_fail(m, "invalid EXL3 codebook marker %s", name);
        memcpy(&marker, data, sizeof marker);
        if (marker != (!strcmp(field, ".mul1") ? 0x83dcd12du : 0xcbac1fedu))
          return qd_db_fail(m, "unsupported EXL3 codebook multiplier %s", name);
      }
      if (qd_q4_exl3_bf16(name, t->dtype)) {
        if (qd_exl3_bf16(t, &handle, m->error, sizeof m->error) ||
            qd_bind_weight(m, name, handle, bytes, 0))
          return -1;
        qd_db_set_meta(m, name, QD_TYPE_BF16, t->rank, t->rows, columns);
        continue;
      }
    }
    if (qd_mlx_name(name)) {
      if (snprintf(renamed, sizeof renamed, "language_model.%s", name) >= (int)sizeof renamed)
        return qd_db_fail(m, "mlx-lm tensor name too long");
      name = renamed;
      mlx = 1;
      int status = bind_mlx(m, t, name);
      if (status) {
        if (status < 0)
          return -1;
        continue;
      }
    }
    // oQ3h uses affine Q6 for a few narrow delta gates. Zero-extend
    // their codes once at bind, keeping the exact BF16 scales and biases.
    if (t->rank == 2 && t->rows == 32 && columns == 384 &&
        t->dtype == QD_TYPE_U32 && bytes == 32 * 384 * 4 &&
        (strstr(name, ".linear_attn.in_proj_a.weight") ||
         strstr(name, ".linear_attn.in_proj_b.weight"))) {
      const uint8_t *src = m->hooks.mapped_data(m->hooks.ctx, handle);
      int h = m->hooks.buffer(m->hooks.ctx, 32 * HIDDEN);
      uint8_t *dst = h < 0 ? NULL : m->hooks.data(m->hooks.ctx, (unsigned)h);
      if (!src || !dst)
        return qd_db_fail(m, "cannot widen %s", name);
      for (uint32_t j = 0; j < 32 * HIDDEN; j += 4, src += 3) {
        uint32_t pack = src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16);
        for (uint32_t b = 0; b < 4; ++b)
          dst[j + b] = (pack >> (6 * b)) & 63;
      }
      handle = (uint32_t)h;
      if (m->hooks.seal_buffer(m->hooks.ctx, handle))
        return qd_db_fail(m, "cannot seal %s", name);
      columns = HIDDEN / 4;
      bytes = 32 * HIDDEN;
      remainder = 0;
    }
    if (qd_bind_weight(m, name, handle, bytes, remainder))
      return -1;
    qd_db_set_meta(m, name, t->dtype, t->rank, t->rows, columns);
  }
  // The mlx-lm export folds the n-gram weight scale into the tables.
  char scale[128];
  snprintf(scale, sizeof scale,
           "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.weight_scale",
           m->ple_layer);
  if (mlx && !qd_db_has_binding(m, scale)) {
    int h;
    uint8_t *one = new_weight(m, 2, &h);
    if (!one)
      return -1;
    uint16_t bits = qd_bf16_bits(1.0f);
    memcpy(one, &bits, 2);
    if (bind_new(m, scale, h, 2, QD_TYPE_BF16, 1, 1, 0))
      return -1;
  }
  return 0;
}

double qd_submit(const qd_op *ops, uint32_t count) {
  uint8_t *plan = malloc(count ? count : 1);
  if (!plan || qd_plan_ops(ops, count, plan)) {
    free(plan);
    return -1;
  }
  double seconds = -1;
  uint32_t i = 0;
  for (; i < count; ++i) {
    const qd_signature *sig = qd_lookup(ops[i].kernel);
    if (!sig || sig->count != ops[i].count)
      break;
    uint32_t reads = ((1u << ops[i].count) - 1) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(ops[i].kernel, ops[i].buffers, ops[i].count,
                                ops[i].params, ops[i].groups[0],
                                ops[i].groups[1], ops[i].groups[2],
                                ops[i].width, reads))
      break;
  }
  if (i == count)
    seconds = stage_run_mask(0, count, plan);
  stage_truncate_ops(0);
  free(plan);
  return seconds;
}
