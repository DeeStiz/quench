// Qwen4 scratch pool, layer emitters and trunk graph builders.
#include "decode_build_internal.h"
#include "int8_direct.h"

void qd_db_scope(qd_model *m) {
  for (uint32_t i = 0; i < m->touched_count; ++i)
    m->pools[m->touched[i]].cursor = 0;
  m->touched_count = 0;
}

static uint32_t size_hash(uint64_t size) {
  size *= 0x9e3779b97f4a7c15ull;
  return (uint32_t)(size >> 32);
}

// The pool for size, created if new; NULL when out of memory.
static pool *find_pool(qd_model *m, uint64_t size) {
  uint32_t mask = m->pool_slot_count - 1;
  if (m->pool_slot_count)
    for (uint32_t i = size_hash(size) & mask; m->pool_slots[i]; i = (i + 1) & mask)
      if (m->pools[m->pool_slots[i] - 1].size == size)
        return &m->pools[m->pool_slots[i] - 1];
  if (m->pool_count == m->pool_capacity) {
    uint32_t capacity = m->pool_capacity ? 2 * m->pool_capacity : 256;
    pool *pools = realloc(m->pools, capacity * sizeof *pools);
    if (!pools)
      return NULL;
    m->pools = pools;
    uint32_t *touched = realloc(m->touched, capacity * sizeof *touched);
    if (!touched)
      return NULL;
    m->touched = touched;
    m->pool_capacity = capacity;
  }
  if (2 * (m->pool_count + 1) > m->pool_slot_count) {
    uint32_t count = m->pool_slot_count ? 2 * m->pool_slot_count : 512;
    uint32_t *slots = calloc(count, sizeof *slots);
    if (!slots)
      return NULL;
    for (uint32_t j = 0; j < m->pool_count; ++j) {
      uint32_t i = size_hash(m->pools[j].size) & (count - 1);
      while (slots[i])
        i = (i + 1) & (count - 1);
      slots[i] = j + 1;
    }
    free(m->pool_slots);
    m->pool_slots = slots;
    m->pool_slot_count = count;
    mask = count - 1;
  }
  uint32_t i = size_hash(size) & mask;
  while (m->pool_slots[i])
    i = (i + 1) & mask;
  m->pool_slots[i] = m->pool_count + 1;
  pool *p = &m->pools[m->pool_count++];
  memset(p, 0, sizeof *p);
  p->size = size;
  return p;
}

// Scratch sizes are rounded up to a power of two (at least 16 KiB). Graphs
// for different row counts and positions then share buffers instead of each
// keeping its own: a served conversation prefills a different number of rows
// every turn, and exact sizes grew scratch without bound.
static uint64_t size_class(uint64_t size) {
  uint64_t c = 16384;
  while (c < size)
    c <<= 1;
  return c;
}

uint32_t qd_db_alloc(qd_model *m, uint64_t size) {
  size = size_class(size);
  pool *p = find_pool(m, size);
  if (!p) {
    qd_db_fail(m, "out of memory");
    return 0;
  }
  if (!p->cursor)
    m->touched[m->touched_count++] = (uint32_t)(p - m->pools);
  if (p->cursor == p->count) {
    if (p->count == p->capacity) {
      uint32_t capacity = p->capacity ? 2 * p->capacity : 8;
      uint32_t *grown = realloc(p->handles, capacity * sizeof *grown);
      if (!grown) {
        qd_db_fail(m, "out of memory");
        return 0;
      }
      p->handles = grown;
      p->capacity = capacity;
    }
    // The memory guard: a graph that would pass the scratch limit fails to
    // build, so nothing of it is submitted.
    if (m->scratch_limit && m->scratch_bytes + size > m->scratch_limit) {
      qd_db_fail(m, "scratch would reach %.2f GiB, above the %.2f GiB limit",
           (double)(m->scratch_bytes + size) / (1u << 30),
           (double)m->scratch_limit / (1u << 30));
      return 0;
    }
    int handle = m->hooks.buffer(m->hooks.ctx, size);
    if (handle < 0) {
      qd_db_fail(m, "Metal buffer of %llu bytes", (unsigned long long)size);
      return 0;
    }
    m->scratch_bytes += size;
    p->handles[p->count++] = (uint32_t)handle;
  }
  return p->handles[p->cursor++];
}


void qd_db_emit(qd_model *m, const char *kernel, const uint32_t *buffers,
                 uint32_t count, const uint32_t *params, uint32_t param_count,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (m->error[0])
    return;
  if (m->op_count == m->op_max) {
    qd_db_fail(m, "op buffer full at %u", m->op_max);
    return;
  }
  qd_op *op = &m->ops[m->op_count++];
  memset(op, 0, sizeof *op);
  op->kernel = kernel;
  op->count = (uint8_t)count;
  memcpy(op->buffers, buffers, count * sizeof *buffers);
  memcpy(op->params, params, param_count * sizeof *params);
  op->groups[0] = gx, op->groups[1] = gy, op->groups[2] = gz;
  op->width = width;
}

typedef struct {
  uint32_t ids, slots, owner, total, tiles;
} trellis_routes;

// mode 0: dense, 1: routed gate/up (one rotation per token),
// 2: routed down (one rotation per token/expert pair).
static uint32_t trellis_linear(qd_model *m, uint32_t x, const affine *a,
                               uint32_t rows, uint32_t mode,
                               const trellis_routes *routes) {
  uint32_t ids = mode ? routes->ids : m->dummy;
  static const char *const batch[] = {
      [16] = "tq_batch_16", [20] = "tq_batch_20", [24] = "tq_batch_24",
      [28] = "tq_batch_28", [32] = "tq_batch_32", [40] = "tq_batch_40",
      [48] = "tq_batch_48"};
  static const char *const kernel[] = {
      [16] = "tq_product_16", [20] = "tq_product_20", [24] = "tq_product_24",
      [28] = "tq_product_28", [32] = "tq_product_32", [40] = "tq_product_40",
      [48] = "tq_product_48"};
  uint32_t input = mode == 2 ? rows * 8 : rows;
  uint32_t output = mode ? rows * 8 : rows;
  uint32_t rotated = qd_db_alloc(m, (uint64_t)input * a->k * 4);
  uint32_t dots = qd_db_alloc(m, (uint64_t)output * a->n * 4);
  uint32_t y = qd_db_alloc(m, (uint64_t)tile_rows(output) * a->n * 2);
  uint32_t batched = mode ? routes->tiles != 0 : rows > 8;
  OP(m, "tq_rotate", B(x, a->isign, ids, rotated), P(a->k, mode == 2, batched),
     input, 1, 1, 256);
  if (batched) {
    uint32_t slots = mode ? routes->slots : m->dummy;
    uint32_t owner = mode ? routes->owner : m->dummy;
    uint32_t total = mode ? routes->total : m->dummy;
    uint32_t tiles = mode ? routes->tiles : (rows + 7) / 8;
    OP(m, batch[a->code], B(rotated, a->w, a->s, slots, owner, total, dots),
       P(a->k, a->n, mode, a->skip, output), a->n / 16, tiles, 1, 128);
  } else {
    OP(m, kernel[a->code], B(rotated, a->w, a->s, ids, dots),
       P(a->k, a->n, mode, a->skip), a->n / 16, output, 1, 128);
  }
  OP(m, "tq_finish", B(dots, a->osign, ids, y), P(a->n, mode, a->skip),
     a->n / 128, output, 1, 32);
  return y;
}

static const char *const exl3_row_kernels[9] = {
    [1] = "exl3_product",    [2] = "exl3_product_r2", [3] = "exl3_product_r3",
    [4] = "exl3_product_r4", [5] = "exl3_product_r5", [6] = "exl3_product_r6",
    [7] = "exl3_product_r7", [8] = "exl3_product_r8",
};

// EXL3 keeps one rotation and one FP32 product per selected expert. The
// routed gate and up read a token row eight times, each with a different
// expert's factors. The down projection already has one row per slot.
static uint32_t exl3_linear(qd_model *m, const affine *a, uint32_t x, uint32_t rows,
                            uint32_t ids, uint32_t expand, uint32_t out) {
  uint32_t k = a->k, n = a->n;
  if (a->offsets)
    rows *= Q4_TOP_EXPERTS;
  if (!out)
    out = qd_db_alloc(m, (uint64_t)tile_rows(rows) * n * 2);
  if (a->plain == QD_TYPE_F16) {
    if (rows >= 9u && k % 16u == 0u)
      OP(m, "decoder_f16_linear_nax", B(x, a->w, out), P(k, n, rows),
         (n + 63u) / 64u, (rows + 63u) / 64u, 1, 128);
    else
      OP(m, "decoder_f16_linear", B(x, a->w, out), P(k, n), (n + 3) / 4, rows, 1, 128);
  } else if (a->plain == QD_TYPE_BF16) {
    OP(m, "skinny", B(x, a->w, out), P(k, n), n, rows, 1, 32);
  } else {
    uint32_t rot = qd_db_alloc(m, (uint64_t)rows * k * 4);
    uint32_t dots = qd_db_alloc(m, (uint64_t)rows * n * 4);
    if (a->offsets) {
      OP(m, "exl3_expert_input", B(x, a->s, ids, rot), P(k, expand), k / 128, rows, 1, 128);
      OP(m, "exl3_expert_product", B(rot, a->w, ids, a->offsets, dots), P(k, n),
         n / 16, rows, 1, 128);
      OP(m, "exl3_expert_output", B(dots, a->b, ids, out), P(n), n / 128, rows, 1, 128);
    } else {
      OP(m, "exl3_input", B(x, a->s, rot), P(k), k / 128, rows, 1, 128);
      if (rows <= 8u) {
        OP(m, exl3_row_kernels[rows], B(rot, a->w, dots), P(k, n, a->exl3_bits2, a->book),
           n / 16, 1, 1, 128);
      } else {
        OP(m, "exl3_product_nax", B(rot, a->w, dots), P(k, n, a->exl3_bits2, a->book, rows),
           n / 64, (rows + 63u) / 64u, 1, 128);
      }
      OP(m, "exl3_output", B(dots, a->b, out), P(n), n / 128, rows, 1, 128);
    }
  }
  return out;
}

static uint32_t exl3_expert_grouped(qd_model *m, const affine *a, uint32_t x, uint32_t packed,
                                    uint32_t runs, uint32_t owner, uint32_t runs_buf,
                                    uint32_t source, uint32_t expand) {
  uint32_t k = a->k, n = a->n;
  uint32_t rot = qd_db_alloc(m, (uint64_t)packed * k * 4);
  uint32_t dots = qd_db_alloc(m, (uint64_t)packed * n * 4);
  uint32_t out = qd_db_alloc(m, (uint64_t)packed * n * 2);
  OP(m, "exl3_expert_input_grouped", B(x, a->s, owner, runs_buf, source, rot), P(k, expand),
     k / 128, runs, 1, 128);
  OP(m, "exl3_expert_product_grouped", B(rot, a->w, owner, runs_buf, a->offsets, dots), P(k, n),
     n / 64, runs, 1, 128);
  OP(m, "exl3_expert_output_grouped", B(dots, a->b, owner, runs_buf, out), P(n),
     n / 128, runs, 1, 128);
  return out;
}

// Stage.linear for up to eight rows outside verification: window
// projections in hyper blocks; for one row, row kernels or affine_vector;
// for more, the short batched kernels (attention projections only here).
uint32_t qd_db_linear_rows_nax(qd_model *m, uint32_t x, const affine *a,
                                int window, uint32_t rows, int nax);

// The batched verifier's projection of 3 to 8 rows, each row with the same
// arithmetic.
static const char *multi_row_kernel(uint32_t rows) {
  static const char *const names[QD_VERIFY_ROWS + 1] = {
      [3] = "affine_vector_three", [4] = "affine_vector_four",
      [5] = "affine_vector_n_5",    [6] = "affine_vector_n_6",
      [7] = "affine_vector_n_7",    [8] = "affine_vector_n_8"};
  return names[rows];
}

// The verifier's projection of 2 to 8 rows with the bit width a compile-time
// constant and two output rows a simdgroup sharing the activation loads: the
// same arithmetic as affine_vector_three, affine_vector_four and
// affine_vector_n_*. NULL when it does not apply.
static const char *three_rows_kernel(uint32_t rows, uint32_t n, uint32_t bits) {
  static const char *const names[2][QD_VERIFY_ROWS + 1] = {
      {[2] = "affine_vector_n_2_q4_r2",
       [3] = "affine_vector_three_q4_r2", [4] = "affine_vector_four_q4_r2",
       [5] = "affine_vector_n_5_q4_r2", [6] = "affine_vector_n_6_q4_r2",
       [7] = "affine_vector_n_7_q4_r2", [8] = "affine_vector_n_8_q4_r2"},
      {[2] = "affine_vector_n_2_q8_r2",
       [3] = "affine_vector_three_q8_r2", [4] = "affine_vector_four_q8_r2",
       [5] = "affine_vector_n_5_q8_r2", [6] = "affine_vector_n_6_q8_r2",
       [7] = "affine_vector_n_7_q8_r2", [8] = "affine_vector_n_8_q8_r2"}};
  if (rows < 2 || rows > QD_VERIFY_ROWS || n % 4 || (bits != 4 && bits != 8))
    return NULL;
  return names[bits == 8][rows];
}

// One SIMD group per output for wide verify blocks. Accumulate each row
// in affine_vector order. NAX's group reduction can change the next ID.
static const char *wide_verify(const affine *a, uint32_t rows) {
  static const char *const names[2][QD_VERIFY_ROWS + 1] = {
      {[5] = "affine_vector_fast_q4_r5", [6] = "affine_vector_fast_q4_r6",
       [7] = "affine_vector_fast_q4_r7", [8] = "affine_vector_fast_q4_r8"},
      {[5] = "affine_vector_fast_q8_r5", [6] = "affine_vector_fast_q8_r6",
       [7] = "affine_vector_fast_q8_r7", [8] = "affine_vector_fast_q8_r8"}};
  if (rows < 5 || rows > QD_VERIFY_ROWS || a->k % 512 || a->n % 8 ||
      (a->bits != 4 && !(a->bits == 8 && a->group == 64)))
    return NULL;
  return names[a->bits == 8][rows];
}

// Whether a verification of these rows runs on the matrix units. They compute
// up to 16 rows at once, which pays from seven. Scores then round differently
// from a single row's (qd_model_matrix_verify).
static int matrix_rows(const qd_model *m, uint32_t rows) {
  return m->matrix_verify && m->fast_decode && m->verify_rows && rows >= 7;
}

static const char *matrix_projection(const qd_model *m, const affine *a,
                                     uint32_t rows) {
  if (!matrix_rows(m, rows) || a->n % 32 || a->k < 1024 || a->k % 512 ||
      a->group != 64 || (a->bits != 4 && a->bits != 8))
    return NULL;
  return a->bits == 8 ? "affine_short_nax_fast_q8" : "affine_short_nax_fast_q4";
}

uint32_t qd_db_linear_rows(qd_model *m, uint32_t x, const affine *a,
                            int window, uint32_t rows) {
  return qd_db_linear_rows_nax(m, x, a, window, rows, 1);
}

// nax: Stage.linear may pick affine_short_nax for 6-8 rows. Python allows it
// only for the delta qkv, z and out projections, the shared expert and
// attention; callers pass 0 for the delta a and b projections.
uint32_t qd_db_linear_rows_nax(qd_model *m, uint32_t x, const affine *a,
                                int window, uint32_t rows, int nax) {
  if (m->exl3)
    return exl3_linear(m, a, x, rows, 0, 0, 0);
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  uint32_t y = qd_db_alloc(m, (uint64_t)PADDED * a->n * (window ? 4 : 2));
  uint32_t k = a->k, n = a->n;
  if (window) {
    if (k == STREAMS && n == LOW)
      OP(m, "hc_window_down8_grouped", B(x, a->w, a->s, a->b, y),
         P(k, n, a->group), n / 4, rows, 1, 512);
    else if (k == LOW)
      OP(m, "hc_window_up8", B(x, a->w, a->s, a->b, y), P(k, n, a->group),
         (n + 3) / 4, rows, 1, 128);
    else
      OP(m, "hc_window_inject8_wide", B(x, a->w, a->s, a->b, y),
         P(k, n, a->group), n, rows, 1, 1024);
    return y;
  }
  int shape = tune_shape(k, n);
  int choice = qd_plan.active && a->bits == 8 && shape >= 0 && rows <= 4
                   ? qd_plan.projection[shape][rows] : 0;
  if (rows > 1 && m->verify_rows) {
    const char *matrix = nax ? matrix_projection(m, a, rows) : NULL;
    if (matrix) {
      OP(m, matrix, B(x, a->w, a->s, a->b, y),
         P(k, n, a->bits, a->group, rows), n / 32, 1, 1, 256);
      return y;
    }
    const char *wide = m->fast_decode ? wide_verify(a, rows) : NULL;
    if (wide) {
      OP(m, wide, B(x, a->w, a->s, a->b, y), P(k, n, a->bits, a->group),
         n / 4, 1, 1, 128);
      return y;
    }
    const char *three = three_rows_kernel(rows, n, a->bits);
    if (k % 512 == 0 && n % 8 == 0 && three) {
      unsigned groups = choice ? choice : 2;
#ifdef QD_NARROW_TRIAL
      if (m->fast_decode && narrow(rows) && narrow_groups != 2) {
        groups = narrow_groups;
        ++projections[rows - 3];
      }
#endif
      OP(m, three, B(x, a->w, a->s, a->b, y), P(k, n, a->bits, a->group),
         n / (2 * groups), 1, 1, 32 * groups);
    } else if (rows >= 3 && k % 512 == 0 && n % 8 == 0)
      OP(m, multi_row_kernel(rows), B(x, a->w, a->s, a->b, y),
         P(k, n, a->bits, a->group), n, 1, 1, 32);
    else
      OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
         P(k, n, a->bits, a->group, 0), n, rows, 1, 32);
    return y;
  }
  if (rows > 1 && nax && rows >= 6 && n % 32 == 0 && k >= 1024 &&
      k % 128 == 0) {
    const char *kn = (m->fast_decode && (a->bits == 4 || a->bits == 8))
                         ? (a->bits == 8 ? "affine_short_nax_fast_q8"
                                         : "affine_short_nax_fast_q4")
                         : "affine_short_nax";
    OP(m, kn, B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group, rows), n / 32, 1, 1, 256);
    return y;
  }
  if (rows > 1 && n >= 4) {
    OP(m, "affine_short_batch", B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group, rows), (n + 3) / 4, (rows + 3) / 4, 1, 32);
    return y;
  }
  if (rows > 1) {
    OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(k, n, a->bits, a->group, 0), n, rows, 1, 32);
    return y;
  }
  if ((!choice || choice == 8) && a->bits == 8 && (k == 2048 || k == 4096) && n >= 2048) {
    OP(m, "affine_split_q8", B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group), n, 1, 1, 128);
    return y;
  }
  uint32_t per = k >= 4096 ? 4 : 2;
  if (k % 512 == 0 && n % (2 * per) == 0) {
    static const char *const kernels[2][2] = {
        {"affine_vector_rows_q4_r2", "affine_vector_rows_q4_r4"},
        {"affine_vector_rows_q8_r2", "affine_vector_rows_q8_r4"}};
    unsigned groups = choice ? choice : 2;
    OP(m, kernels[a->bits == 8][per == 4], B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group), n / (groups * per), 1, 1, groups * 32);
    return y;
  }
  OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
     P(k, n, a->bits, a->group, 0), n, 1, 1, 32);
  return y;
}

// Split-K sums: partial products in FP32, added by sum_partitions into y.
static void sum_parts(qd_model *m, uint32_t partials, uint32_t y,
                      uint32_t count, uint32_t parts) {
  FLAT(m, "sum_partitions", B(partials, y), count, P(count, parts));
}

// The fast DeltaNet gates have 32 columns and the mixer and router have
// 256. Increase tile size as the grid fills. All three keep the full K.
static void narrow_projection(qd_model *m, uint32_t x, uint32_t w, uint32_t y,
                              uint32_t k, uint32_t n, uint32_t padded) {
  if (n == 32 || padded <= 384)
    OP(m, "projection_16x16", B(x, w, y), P(k, n, padded), n / 16, padded / 16,
       1, 32);
  else if (padded <= 1280)
    OP(m, "projection_16x32", B(x, w, y), P(k, n, padded), n / 32, padded / 16,
       1, 32);
  else
    OP(m, "projection_32x64", B(x, w, y), P(k, n, padded), n / 64, padded / 32,
       1, 64);
}

// Stage.linear for an ungrouped projection of more than eight rows outside
// verification, padded to 32-row tiles.
uint32_t qd_db_linear_large(qd_model *m, uint32_t x, const affine *a,
                             uint32_t rows, int where) {
  if (m->exl3)
    return exl3_linear(m, a, x, rows, 0, 0, 0);
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  uint32_t padded = tile_rows(rows), k = a->k, n = a->n;
  uint64_t count = (uint64_t)padded * n;
  uint32_t y = qd_db_alloc(m, count * 2);
  if (where == IN_DELTA_AB && rows >= 64 && a->bits == 8) {
    if (m->fast_decode && n == 32) {
      uint32_t words = n * k / 4;
      uint32_t unpacked = qd_db_alloc(m, (uint64_t)n * k * 2);
      FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
           P(words, a->group));
      narrow_projection(m, x, unpacked, y, k, n, padded);
      return y;
    }
    // MLX's split for the original 32-column gate projection.
    uint32_t span = a->group > 32 ? a->group : 32;
    uint32_t parts = 512 / (padded / 32);
    parts = parts ? parts : 1;
    if (k / span < parts)
      parts = k / span;
    while (k % (parts * span))
      --parts;
    uint32_t partial = qd_db_alloc(m, (uint64_t)parts * count * 4);
    OP(m, "delta_gate_partials", B(x, a->w, a->s, a->b, partial),
       P(k, n, padded, a->group, parts), n / 16, padded / 16, parts, 32);
    sum_parts(m, partial, y, (uint32_t)count, parts);
    return y;
  }
  // For large dense Q8 projections (rows >= 256), dequantizing once via
  // affine_q8_vec and running Apple MPP matmul2d avoids staging weights
  // repeatedly and eliminates the IN_MIX_DOWN K-partition sum.
  if (m->fast_decode && a->bits == 8 && rows >= 256 && n % 64 == 0 &&
      (padded % 64 == 0 || m->resume_full_k)) {
    uint32_t words = n * k / 4;
    uint32_t unpacked = qd_db_alloc(m, (uint64_t)n * k * 2);
    FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->group));
    if (where == IN_MIX_DOWN && n == 256)
      narrow_projection(m, x, unpacked, y, k, n, padded);
    // A resumed chunk can end on a half tile. Keep the uninterrupted
    // chunk's full reduction, without reading beyond the 32-row padding.
    else if (padded % 64)
      OP(m, "projection_32x64", B(x, unpacked, y), P(k, n, padded), n / 64,
         padded / 32, 1, 64);
    else if (padded % 128 == 0 && n >= 2048)
      OP(m, "projection_128x64", B(x, unpacked, y), P(k, n, padded), n / 64,
         padded / 128, 1, 128);
    else
      OP(m, "projection_wide", B(x, unpacked, y), P(k, n, padded), n / 64,
         padded / 64, 1, 128);
    return y;
  }
  if (n >= 32 && where != IN_ATTENTION) {
    if (n % 32 || k % 64)
      return qd_db_fail(m, "no large-row kernel for a %u x %u projection", k, n), y;
    uint32_t parts = 1;
    if (where == IN_MIX_DOWN) {
      uint32_t output_tiles = (rows + 63) / 64 * (n / 64);
      while (parts < 4 && 2 * parts * output_tiles <= 256)
        parts *= 2;
    }
    uint32_t partials =
        parts > 1 ? qd_db_alloc(m, (uint64_t)parts * count * 4) : y;
    if (n % 64 == 0 && k % (64 * parts) == 0) {
      static const char *const staged[9] = {[4] = "affine_staged_q4",
                                            [6] = "affine_staged_q6",
                                            [8] = "affine_staged_q8"};
      OP(m, staged[a->bits], B(x, a->w, a->s, a->b, partials, m->dummy, m->dummy),
         P(k, n, padded, a->group, 0, parts), n / 64, (padded + 63) / 64, parts,
         128);
    } else {
      OP(m, "affine_projection",
         B(x, a->w, a->s, a->b, partials, m->dummy, m->dummy),
         P(k, n, padded, 0, a->bits, a->group, parts), n / 32, padded / 32,
         parts, 128);
    }
    if (parts > 1)
      sum_parts(m, partials, y, (uint32_t)count, parts);
    return y;
  }
  // Dequantize the whole projection, then a BF16 product.
  uint32_t words = n * k / 32 * a->bits;
  uint32_t unpacked = qd_db_alloc(m, (uint64_t)n * k * 2);
  if (m->fast_decode && a->bits == 8)
    FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->group));
  else
    FLAT(m, "affine", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->bits, a->group));
  if (where == IN_ATTENTION && rows >= 32 && n % 64 == 0 && padded % 64 == 0)
    OP(m, "projection_wide", B(x, unpacked, y), P(k, n, padded), n / 64,
       padded / 64, 1, 128);
  else if (n < 32)
    OP(m, "skinny", B(x, unpacked, y), P(k, n), n, rows, 1, 32);
  else
    OP(m, "projection", B(x, unpacked, y, m->dummy, m->dummy),
       P(k, n, padded, 0), n / 32, padded / 32, 1, 128);
  return y;
}

// Prompt products on 8-bit inputs (src/int8_direct.metal). An input's codes are
// made once, for all the projections that read it.
typedef struct {
  uint32_t codes, steps, rows; // codes 0: this chunk stays in BF16
} coded;

static int direct_chunk(const qd_model *m, uint32_t rows) {
  return m->int8_prefill && m->fast_decode && !m->verify_rows && rows >= 64;
}

// Room for the codes of rows of k inputs, up to whole tiles of 64 rows.
static coded coded_rows(qd_model *m, uint32_t k, uint32_t rows) {
  uint32_t whole = (rows + 63) / 64 * 64;
  coded c = {.rows = whole};
  c.codes = qd_db_alloc(m, (uint64_t)whole * k);
  c.steps = qd_db_alloc(m, (uint64_t)whole * (k / 64) * 8);
  return c;
}

static coded code_rows(qd_model *m, uint32_t x, uint32_t k, uint32_t rows, int routed) {
  coded c = coded_rows(m, k, rows);
  OP(m, routed ? "int8_direct_pack_routed" : "int8_direct_pack", B(x, c.codes, c.steps),
     P(k, c.rows), k / 256, rows, 1, 32);
  return c;
}

static int direct_fits(const affine *a) {
  return !a->code && a->bits == 8 && (a->group == 64 || a->group == 128) && a->k % 256 == 0 &&
         a->n % 64 == 0;
}

static uint32_t direct_columns(qd_model *m, const affine *a) {
  uint32_t entries = a->n * (a->k / 64);
  uint32_t columns = qd_db_alloc(m, (uint64_t)entries * 12);
  FLAT(m, "int8_direct_columns", B(a->w, a->s, a->b, columns), entries,
       P(a->k, a->n, a->group));
  return columns;
}

static uint32_t direct_linear(qd_model *m, coded x, const affine *a, uint32_t rows) {
  uint32_t columns = direct_columns(m, a);
  uint32_t y = qd_db_alloc(m, (uint64_t)tile_rows(rows) * a->n * 2);
  OP(m, "int8_direct_q8", B(x.codes, a->w, columns, y, x.steps), P(a->k, a->n, rows, x.rows),
     a->n / 64, x.rows / 64, 1, 128);
  return y;
}

// Trial (QUENCH_INT8_SCALE256=1): one scale for each 256 weights and one step
// for each 256 inputs. Each chunk re-rounds the weights it multiplies into
// scratch, so no second copy of the model is kept.
static int scale256(void) {
  static int on = -1;
  if (on < 0) {
    const char *v = getenv("QUENCH_INT8_SCALE256");
    on = v && v[0] == '1' && !v[1];
  }
  return on;
}

static coded code_rows256(qd_model *m, uint32_t x, uint32_t k, uint32_t rows) {
  uint32_t whole = (rows + 63) / 64 * 64;
  coded c = {.rows = whole};
  c.codes = qd_db_alloc(m, (uint64_t)whole * k);
  c.steps = qd_db_alloc(m, (uint64_t)whole * (k / 256) * 4);
  OP(m, "int8_direct_pack256", B(x, c.codes, c.steps), P(k, whole), k / 256, rows, 1, 32);
  return c;
}

static uint32_t direct_linear256(qd_model *m, coded x, const affine *a, uint32_t rows) {
  uint32_t weights = qd_db_alloc(m, (uint64_t)a->k * a->n);
  uint32_t scales = qd_db_alloc(m, (uint64_t)(a->k / 256) * a->n * 4);
  OP(m, "int8_direct_requant256", B(a->w, a->s, a->b, weights, scales), P(a->k, a->n, a->group),
     a->k / 256, a->n, 1, 256);
  uint32_t y = qd_db_alloc(m, (uint64_t)tile_rows(rows) * a->n * 2);
  OP(m, "int8_direct_q8_256", B(x.codes, weights, scales, y, x.steps), P(a->k, a->n, rows, x.rows),
     a->n / 64, x.rows / 64, 1, 128);
  return y;
}

// A projection of a chunk's x, whose codes c gets with the first that takes them.
static uint32_t chunk_linear(qd_model *m, uint32_t x, coded *c, const affine *a, uint32_t rows,
                             int where) {
  if (!direct_chunk(m, rows) || !direct_fits(a))
    return qd_db_linear_large(m, x, a, rows, where);
  if (scale256()) {
    if (!c->rows)
      *c = code_rows256(m, x, a->k, rows);
    return direct_linear256(m, *c, a, rows);
  }
  if (!c->rows)
    *c = code_rows(m, x, a->k, rows, 0);
  return direct_linear(m, *c, a, rows);
}

// hyper_large with the normalized streams kept as codes (src/hyper_int8.metal).
static hyper_out hyper_direct(qd_model *m, const hyper *h, uint32_t x, const uint32_t *write,
                              uint32_t residual_to, uint32_t mixed_to, uint32_t injection_to,
                              uint32_t rows) {
  uint64_t padded = tile_rows(rows);
  hyper_out out = {0};
  out.residual = residual_to ? residual_to : qd_db_alloc(m, padded * STREAMS * 2);
  coded norm = coded_rows(m, STREAMS, rows);
  uint32_t factor = qd_db_alloc(m, rows * 4 * 4), parts = m->dummy;
  const affine *inject = &h->inject;
  uint32_t outputs = h->has_inject ? 4 : 0;
  if (outputs)
    parts = qd_db_alloc(m, rows * 4 * 16);
  else
    inject = &h->down; // bound, not read
  OP(m, "hc_merge_int8",
     B(x, write[0], write[1], h->norm, out.residual, norm.codes, norm.steps, factor, inject->w,
       inject->s, inject->b, parts),
     P(norm.rows, outputs), rows * 4, 1, 1, 256);
  if (outputs) {
    out.injection = injection_to ? injection_to : qd_db_alloc(m, rows * 4 * 2);
    FLAT(m, "hc_inject_int8", B(parts, out.injection), rows, P(rows));
  }
  uint32_t low = direct_linear(m, norm, &h->down, rows);
  FLAT(m, "hc_low", B(low, low), rows * LOW, P(rows * LOW));
  coded mix = code_rows(m, low, LOW, rows, 0);
  out.mixed = mixed_to ? mixed_to : qd_db_alloc(m, padded * HIDDEN * 2);
  uint32_t columns = direct_columns(m, &h->up);
  OP(m, "hc_up_int8",
     B(mix.codes, h->up.w, columns, mix.steps, out.residual, h->norm, factor, out.mixed),
     P(rows, mix.rows), HIDDEN / 64, mix.rows / 64, 1, 128);
  return out;
}

static int hyper_fits(const hyper *h) {
  const affine *a = &h->inject;
  return direct_fits(&h->down) && h->down.k == STREAMS && h->down.n == LOW &&
         direct_fits(&h->up) && h->up.k == LOW && h->up.n == STREAMS &&
         (!h->has_inject ||
          (!a->code && a->bits == 8 && a->n == 4 && a->k == STREAMS && a->group == 64));
}

// Stage.hyper above eight rows: full-width norm, staged down projection, and
// the Q8 block injection kernel for the checkpoint's 4 x 8,192 layout.
static hyper_out hyper_large(qd_model *m, const hyper *h, uint32_t x,
                             const uint32_t *write, uint32_t residual_to,
                             uint32_t mixed_to, uint32_t injection_to,
                             uint32_t rows) {
  if (write && direct_chunk(m, rows) && hyper_fits(h))
    return hyper_direct(m, h, x, write, residual_to, mixed_to, injection_to, rows);
  hyper_out out = {0};
  uint64_t padded = tile_rows(rows);
  // hc_merge_norm and hc_up_combine repeat residual_write + hc_norm and the
  // up projection + hc_combine exactly, without the intermediate buffers.
  uint32_t norm;
  if (write) {
    uint32_t merged = residual_to ? residual_to : qd_db_alloc(m, padded * STREAMS * 2);
    norm = qd_db_alloc(m, padded * STREAMS * 2);
    OP(m, "hc_merge_norm", B(x, write[0], write[1], h->norm, merged, norm), NONE,
       rows * 4, 1, 1, 256);
    x = merged;
  } else {
    norm = qd_db_alloc(m, padded * STREAMS * 2);
    OP(m, "hc_norm", B(x, h->norm, norm), NONE, rows * 4, 1, 1, 256);
  }
  uint32_t low = qd_db_linear_large(m, norm, &h->down, rows, IN_MIX_DOWN);
  FLAT(m, "hc_low", B(low, low), rows * LOW, P(rows * LOW));
  uint32_t mixed = mixed_to ? mixed_to : qd_db_alloc(m, padded * HIDDEN * 2);
  const affine *up = &h->up;
  if (up->bits == 8 && up->k == LOW && up->n == STREAMS) {
    OP(m, "hc_up_combine", B(low, up->w, up->s, up->b, norm, mixed),
       P(up->k, (uint32_t)padded, up->group, rows), HIDDEN / 16,
       (uint32_t)(padded + 63) / 64, 1, 128);
  } else {
    uint32_t mix = qd_db_linear_large(m, low, up, rows, IN_HYPER);
    FLAT(m, "hc_combine", B(mix, norm, mixed), rows * HIDDEN, P(rows));
  }
  out.mixed = mixed;
  out.residual = x;
  if (h->has_inject) {
    const affine *a = &h->inject;
    uint32_t injection;
    if (m->exl3) {
      uint32_t inject = exl3_linear(m, a, norm, rows, 0, 0, 0);
      injection = injection_to ? injection_to : inject;
      FLAT(m, "hc_injection", B(inject, injection), rows * 4, P(rows * 4));
    } else if (a->bits == 8 && a->n == 4 && a->k == STREAMS && a->group == 64) {
      injection = injection_to ? injection_to : qd_db_alloc(m, rows * 4 * 2);
      OP(m, "hc_prefill_inject_q8", B(norm, a->w, a->s, a->b, injection), NONE,
         4, rows, 1, 256);
    } else {
      uint32_t inject = qd_db_alloc(m, padded * a->n * 2);
      OP(m, "affine_short_batch", B(norm, a->w, a->s, a->b, inject),
         P(a->k, a->n, a->bits, a->group, rows), (a->n + 3) / 4, (rows + 3) / 4,
         1, 32);
      injection = injection_to ? injection_to : inject;
      FLAT(m, "hc_injection", B(inject, injection), rows * 4, P(rows * 4));
    }
    out.injection = injection;
  }
  return out;
}

// Stage.hyper for `rows` rows with incoming write (output, gate) when write
// is not NULL. Nonzero *_to handles are the caller's destinations.
hyper_out qd_db_hyper_rows(qd_model *m, const hyper *h, uint32_t x,
                            const uint32_t *write, uint32_t residual_to,
                            uint32_t mixed_to, uint32_t injection_to,
                            uint32_t rows) {
  // The short fused kernels assume MLX Q8. The generic path also works
  // for a single row of EXL3's unquantized hyper-connection projections.
  if (rows > 8 || m->exl3)
    return hyper_large(m, h, x, write, residual_to, mixed_to, injection_to,
                       rows);
  hyper_out out = {0};
  // The fused kernels repeat the unfused chain's arithmetic exactly
  // (residual_write + hc_window_norm, the down projection + hc_window_low,
  // the up projection + hc_window_mix), one dispatch fewer each.
  uint32_t norm;
  if (write) {
    uint32_t merged = residual_to ? residual_to : qd_db_alloc(m, PADDED * STREAMS * 2);
    norm = qd_db_alloc(m, PADDED * STREAMS * 2);
    OP(m, "hc_window_merge_norm", B(x, write[0], write[1], h->norm, merged, norm),
       NONE, rows * 4, 1, 1, 256);
    x = merged;
  } else {
    norm = qd_db_alloc(m, PADDED * STREAMS * 2);
    OP(m, "hc_window_norm", B(x, h->norm, norm), NONE, rows * 4, 1, 1, 256);
  }
  const affine *down = &h->down, *up = &h->up;
  uint32_t active = qd_db_alloc(m, PADDED * LOW * 2);
  if (m->fast_decode && down->k == STREAMS && down->n == LOW &&
      up->k == LOW && up->n == STREAMS &&
      (!h->has_inject || (h->inject.k == STREAMS && h->inject.n == 4 && h->inject.bits == 8))) {
    static const char *const down_inj[9] = {
        [1] = "hc_window_down8_inject_r1", [2] = "hc_window_down8_inject_r2",
        [3] = "hc_window_down8_inject_r3", [4] = "hc_window_down8_inject_r4",
        [5] = "hc_window_down8_inject_r5", [6] = "hc_window_down8_inject_r6",
        [7] = "hc_window_down8_inject_r7", [8] = "hc_window_down8_inject_r8"};
    static const char *const up_fast[9] = {
        [1] = "hc_window_up8_mix_fast_r1", [2] = "hc_window_up8_mix_fast_r2",
        [3] = "hc_window_up8_mix_fast_r3", [4] = "hc_window_up8_mix_fast_r4",
        [5] = "hc_window_up8_mix_fast_r5", [6] = "hc_window_up8_mix_fast_r6",
        [7] = "hc_window_up8_mix_fast_r7", [8] = "hc_window_up8_mix_fast_r8"};
    const affine *inj = h->has_inject ? &h->inject : down;
    uint32_t injection = h->has_inject ? (injection_to ? injection_to : qd_db_alloc(m, rows * 4 * 2)) : active;
    // Their tiles read one scale for each 64 weights.
    int matrix = matrix_rows(m, rows) && down->group >= 64 && up->group >= 64 &&
                 inj->group >= 64;
    if (matrix)
      OP(m, "qt_hc_down",
         B(norm, down->w, down->s, down->b, inj->w, inj->s, inj->b, active, injection),
         P(rows, down->group, inj->group), h->has_inject ? 9 : 8, 1, 1, 256);
    else
      OP(m, down_inj[rows],
         B(norm, down->w, down->s, down->b, inj->w, inj->s, inj->b, active, injection),
         P(down->k, down->n, down->group, inj->group),
         h->has_inject ? 65 : 64, 1, 1, 512);
    uint32_t mixed = mixed_to ? mixed_to : qd_db_alloc(m, PADDED * HIDDEN * 2);
    uint32_t up_cols = rows <= 4 ? 2 : 1;
    if (matrix)
      OP(m, "qt_hc_up", B(active, up->w, up->s, up->b, norm, mixed),
         P(rows, up->group), HIDDEN / 32, 1, 1, 128);
    else
      OP(m, up_fast[rows], B(active, up->w, up->s, up->b, norm, mixed),
         P(up->k, up->n, up->group), HIDDEN / up_cols, 1, 1, 128);
    out.mixed = mixed;
    out.residual = x;
    if (h->has_inject)
      out.injection = injection;
    return out;
  }
  // Two to eight rows: one threadgroup reads each code byte once for every
  // row (hc_window_down8_low_r*, hc_window_up8_mix_r*), same arithmetic.
  static const char *const down_rows[9] = {
      [2] = "hc_window_down8_low_r2", [3] = "hc_window_down8_low_r3",
      [4] = "hc_window_down8_low_r4", [5] = "hc_window_down8_low_r5",
      [6] = "hc_window_down8_low_r6", [7] = "hc_window_down8_low_r7",
      [8] = "hc_window_down8_low_r8"};
  static const char *const up_rows[9] = {
      [2] = "hc_window_up8_mix_r2", [3] = "hc_window_up8_mix_r3",
      [4] = "hc_window_up8_mix_r4", [5] = "hc_window_up8_mix_r5",
      [6] = "hc_window_up8_mix_r6", [7] = "hc_window_up8_mix_r7",
      [8] = "hc_window_up8_mix_r8"};
  if (down->k == STREAMS && down->n == LOW && rows >= 2) {
    OP(m, down_rows[rows], B(norm, down->w, down->s, down->b, active),
       P(down->k, down->n, down->group), down->n / 4, 1, 1, 512);
  } else if (down->k == STREAMS && down->n == LOW) {
    OP(m, "hc_window_down8_low", B(norm, down->w, down->s, down->b, active),
       P(down->k, down->n, down->group), down->n / 4, rows, 1, 512);
  } else {
    uint32_t low = qd_db_linear_rows(m, norm, down, 1, rows);
    FLAT(m, "hc_window_low", B(low, active), rows * LOW, P(rows * LOW));
  }
  uint32_t mixed = mixed_to ? mixed_to : qd_db_alloc(m, PADDED * HIDDEN * 2);
  if (up->k == LOW && up->n == STREAMS && rows >= 2) {
    OP(m, up_rows[rows], B(active, up->w, up->s, up->b, norm, mixed),
       P(up->k, up->n, up->group), HIDDEN, 1, 1, 128);
  } else if (up->k == LOW && up->n == STREAMS) {
    OP(m, "hc_window_up8_mix", B(active, up->w, up->s, up->b, norm, mixed),
       P(up->k, up->n, up->group), HIDDEN, rows, 1, 128);
  } else {
    uint32_t mix = qd_db_linear_rows(m, active, up, 1, rows);
    OP(m, "hc_window_mix", B(mix, norm, mixed), NONE, rows * STREAMS / 128, 1, 1,
       128);
  }
  out.mixed = mixed;
  out.residual = x;
  if (h->has_inject) {
    uint32_t inject = qd_db_linear_rows(m, norm, &h->inject, 1, rows);
    uint32_t injection = injection_to ? injection_to : qd_db_alloc(m, rows * 4 * 2);
    FLAT(m, "hc_window_inject", B(inject, injection), rows * 4, P(rows * 4));
    out.injection = injection;
  }
  return out;
}

hyper_out qd_db_hyper_block(qd_model *m, const hyper *h, uint32_t x,
                             const uint32_t *write, uint32_t residual_to,
                             uint32_t mixed_to, uint32_t injection_to) {
  return qd_db_hyper_rows(m, h, x, write, residual_to, mixed_to, injection_to, 1);
}

static uint32_t delta_block(qd_model *m, const delta *d, uint32_t x,
                            uint32_t bank, uint32_t rows) {
  uint32_t qkv, z, a, b, padded = tile_rows(rows);
  if (rows <= 8) {
    qkv = qd_db_linear_rows(m, x, &d->qkv, 0, rows);
    z = qd_db_linear_rows(m, x, &d->z, 0, rows);
    a = qd_db_linear_rows_nax(m, x, &d->a, 0, rows, 0);
    b = qd_db_linear_rows_nax(m, x, &d->b, 0, rows, 0);
  } else {
    // Stage.delta_inputs: one dispatch for both Q8 projections of a 2,043-
    // or 2,048-row chunk.
    if (!m->fast_decode && (rows == 2043 || rows == 2048) && d->qkv.bits == 8 &&
        d->z.bits == 8 && d->qkv.k == HIDDEN && d->z.k == HIDDEN &&
        d->qkv.n == 8192 && d->z.n == 4096 && d->qkv.group == d->z.group) {
      qkv = qd_db_alloc(m, (uint64_t)padded * 8192 * 2);
      z = qd_db_alloc(m, (uint64_t)padded * 4096 * 2);
      OP(m, "delta_qkv_z",
         B(x, d->qkv.w, d->qkv.s, d->qkv.b, d->z.w, d->z.s, d->z.b, qkv, z),
         P(HIDDEN, 8192, 4096, padded, d->qkv.group), (8192 + 4096) / 64,
         (padded + 63) / 64, 1, 128);
    } else {
      coded c = {0};
      qkv = chunk_linear(m, x, &c, &d->qkv, rows, IN_DELTA);
      z = chunk_linear(m, x, &c, &d->z, rows, IN_DELTA);
    }
    a = qd_db_linear_large(m, x, &d->a, rows, IN_DELTA_AB);
    b = qd_db_linear_large(m, x, &d->b, rows, IN_DELTA_AB);
  }
  int deferred = m->deferred_delta && m->verify_rows;
  uint32_t conv = deferred ? d->verify_conv[bank]
                           : qd_db_alloc(m, (uint64_t)rows * 8192 * 2);
  uint32_t prior = d->conv[bank], prev = d->state[bank];
  uint32_t recent = d->conv[1 - bank], state = d->state[1 - bank];
  int capture = m->capture && rows > 1;
  if (m->fast_decode && rows <= 8) {
    OP(m, "causal_conv_qk",
       B(qkv, prior, d->conv1d, conv, recent,
         capture ? d->conv_snapshots : m->dummy),
       P(rows, capture ? 1u : 0u), 64, 1, 1, 32);
  } else {
    if (capture)
      FLAT(m, "causal_conv_checkpoints",
           B(qkv, prior, d->conv1d, conv, recent, d->conv_snapshots),
           rows * 8192, P(rows));
    else
      FLAT(m, "causal_conv", B(qkv, prior, d->conv1d, conv, recent),
           rows * 8192, P(rows));
    OP(m, "delta_qk", B(conv), NONE, 32, rows, 1, 32);
  }
  uint32_t gb = deferred ? d->verify_gb[bank] : qd_db_alloc(m, (uint64_t)rows * 32 * 8);
  FLAT(m, "delta_gates", B(a, b, d->a_log, d->dt_bias, gb), rows * 32,
       P(rows, 0));
  uint32_t recur = qd_db_alloc(m, (uint64_t)(rows > 8 ? padded : PADDED) * 4096 * 2);
  if (direct_chunk(m, rows)) {
    uint32_t blocks = rows / 16, solved = qd_db_alloc(m, (uint64_t)blocks * 32 * 1152);
    OP(m, "delta_blocks_solve", B(conv, gb, solved), NONE, 16, blocks, 1, 32);
    OP(m, "delta_blocks_scan", B(conv, solved, prev, state, recur), P(blocks), 8, 32, 1, 32);
    if (rows % 16)
      OP(m, "delta_scan_prefill_4", B(conv, gb, state, state, recur), P(rows, blocks * 16), 16,
         32, 1, 32);
  } else if (rows >= 64 && m->fast_decode)
    OP(m, "delta_scan_prefill_4", B(conv, gb, prev, state, recur), P(rows, 0), 16,
       32, 1, 32);
  else if (rows >= 64)
    OP(m, "delta_scan_prefill", B(conv, gb, prev, state, recur), P(rows), 32,
       32, 1, 32);
  else if (deferred)
    OP(m, "delta_scan_deferred",
       B(d->verify_conv[1 - bank], d->verify_gb[1 - bank], conv, gb, prev,
         state, recur),
       P(rows, m->pending_delta), 128, 32, 1, 32);
  else if (capture)
    OP(m, "delta_scan_checkpoints",
       B(conv, gb, prev, state, recur, d->state_snapshots), P(rows), 128, 32, 1,
       32);
  else
    OP(m, "delta_scan", B(conv, gb, prev, state, recur), P(rows), 128, 32, 1,
       32);
  if (m->fast_decode)
    OP(m, "delta_norm_gate_fast", B(recur, z, d->norm, recur), NONE, rows * 8,
       1, 1, 128);
  else
    OP(m, "delta_norm_gate", B(recur, z, d->norm, recur), NONE, rows * 32, 1, 1,
       32);
  coded c = {0};
  return rows > 8 ? chunk_linear(m, recur, &c, &d->out, rows, IN_DELTA)
                  : qd_db_linear_rows(m, recur, &d->out, 0, rows);
}

// out holds `capacity` rows.
static uint32_t normalized_capacity(qd_model *m, uint32_t x, uint32_t weight,
                                    uint32_t positions, uint32_t dim,
                                    uint32_t heads, uint32_t stride,
                                    uint32_t step, uint32_t rows,
                                    uint32_t capacity) {
  uint32_t out = qd_db_alloc(m, (uint64_t)capacity * heads * dim * 2);
  OP(m, "normalize_rope", B(x, weight, positions, out),
     P(dim, heads, stride, step), heads, rows, 1, dim / 4);
  return out;
}

uint32_t qd_db_normalized_rows(qd_model *m, uint32_t x, uint32_t weight,
                                uint32_t positions, uint32_t dim, uint32_t heads,
                                uint32_t stride, uint32_t step, uint32_t rows) {
  uint32_t out = qd_db_alloc(m, (uint64_t)rows * heads * dim * 2);
  OP(m, "normalize_rope", B(x, weight, positions, out),
     P(dim, heads, stride, step), heads, rows, 1, dim / 4);
  return out;
}

void qd_model_kv_schedule(qd_model *m, qd_kv_schedule *schedule) {
  m->kv_schedule = schedule;
}

static void kv_split(qd_model *m, const attention *a, uint32_t picks) {
  qd_kv_schedule *s = m->kv_schedule;
  if (!s)
    return;
  if (s->count >= s->capacity) {
    qd_db_fail(m, "too many attention layers for KV backing");
    return;
  }
  s->splits[s->count++] = (qd_kv_split){m->op_count, a->keys, a->values, picks};
}

// AttentionCache.append for `rows` new keys, then its block-index update.
// raw holds the index keys alone (stride 128) or after the index queries in
// the full projection (stride 640).
static const char *q4_kv_kernel(int mode, const char *q4, const char *q8,
                                const char *k8v4) {
  return mode == QD_KV_Q8 ? q8 : mode == QD_KV_K8V4 ? k8v4 : q4;
}

void qd_db_append_rows(qd_model *m, const attention *a, uint32_t k,
                        uint32_t value, uint32_t raw, uint32_t pos,
                        uint32_t start, uint32_t rows, uint32_t stride) {
  if (m->exl3)
    stride = 640;
  if (qd_model_grow(m, start + rows)) {
    qd_db_fail(m, "no memory for position %u of the conversation", start + rows);
    return;
  }
  if (m->quant_kv)
    OP(m, q4_kv_kernel(m->quant_kv, "attention_append_q4", "attention_append_q8",
                       "attention_append_k8v4"),
       B(k, value, raw, pos, a->keys, a->values, a->index_cache, a->positions),
       P(start, rows, m->capacity, stride), rows, 2, 1, 256);
  else
    FLAT(m, "attention_append",
         B(k, value, raw, pos, a->keys, a->values, a->index_cache, a->positions),
         rows * 512, P(start, rows, m->capacity, stride));
  uint32_t first = start / 4, end = (start + rows) / 4;
  if (a->has_bank && end > first) {
    uint32_t count = end - first;
    if (m->own_state) {
      OP(m, "pool_normalize_bank",
         B(a->index_cache, a->positions, a->index_norm, a->bank),
         P(end, first), count, 1, 1, 32);
    } else {
      OP(m, "pool_index",
         B(a->index_cache, a->positions, a->pooled, a->block_positions),
         P(end, first), count, 1, 1, 128);
      OP(m, "normalize_rope",
         B(a->pooled, a->index_norm, a->block_positions, a->bank),
         P(128, 1, 128, 128, first), 1, count, 1, 32);
    }
  }
}

// masked_attention_partitions in tests/reference/native_stages.py: MLX's
// masked vector plan for 1-4 rows on Max-class GPUs once the index is sparse,
// or 0. One row took eight splits until 2026-12; the masked plan cut sparse
// decode by about 0.5-0.8 ms per token.
static uint32_t masked_partitions(const qd_model *m, uint32_t rows,
                                  uint32_t total) {
  // Prefill takes it for up to four rows, batched verification for all.
  if (total / 4 <= 512 || rows < 1 ||
      rows > (m->verify_rows ? QD_VERIFY_ROWS : 4) || !m->max_class)
    return 0;
  return total <= 8192 ? 128 : total <= 32768 ? 256 : total <= 65536 ? 512 : 1024;
}

// The selector counts the blocks that tie in 20 bits (select_row in sparse.metal).
_Static_assert(QD_ENGINE_MAX_CAPACITY / 4 < 1u << 20, "selector count overflow");

_Static_assert(QD_INDEX_MIN_BAND_BYTES >= ((QD_ENGINE_MAX_CAPACITY / 4 + 31) / 32 * 32) * 8 * 4,
               "an index band must hold one full scoring tile");

// The four head scores are reduced into one FP32 score per row and
// complete block. Consume one band before reusing its scores. The picks
// remain in prompt order for the full attention dispatch.
static void select_attention_blocks(qd_model *m, uint32_t iq,
                                    const attention *a, uint32_t picks,
                                    uint32_t start, uint32_t rows, int fast) {
  uint32_t total = start + rows, width = (total / 4 + 31) / 32 * 32;
  // Keep the selector width of the original chunk even for a short tail.
  const char *selector;
  uint32_t threads;
  if (!fast || !m->wide_select || (rows >= 128 && total <= 32768) ||
      (rows == 1 && qd_plan.active && qd_plan.selector[tune_bucket(total)] == 2)) {
    selector = "select_blocks";
    threads = 256;
  } else if (total / 4 <= 512 * 64) {
    selector = "select_blocks_512";
    threads = 512;
  } else {
    selector = "select_blocks_wide";
    threads = 1024;
  }
  uint32_t limit = qd_index_band_bytes(rows, m->quant_kv);
  uint32_t band = rows;
  if (fast && (uint64_t)rows * width * 4 > limit) {
    // A scoring tile reads eight rows. Only the last band may use padding.
    band = (limit / (width * 4)) & ~7u;
  }
  uint32_t combined = qd_db_alloc(m, (uint64_t)band * width * 4);
  const char *score = band < rows ? "index_scores_band_32x128"
                                  : "index_scores_reduced_32x128";
  for (uint32_t first = 0; first < rows; first += band) {
    uint32_t take = rows - first < band ? rows - first : band;
    uint32_t count = (take * 4 + 31) / 32 * 32;
    OP(m, score, B(iq, a->bank, combined), P(count, width, take, first),
       (width + 127) / 128, count / 32, 1, 128);
    OP(m, selector, B(combined, picks), P(start + first, width, first),
       take, 1, 1, threads);
  }
}

static void partition_gate(qd_model *m, uint32_t partial, uint32_t query,
                           uint32_t gated, uint32_t parts, uint32_t rows) {
  if (m->fast_decode)
    OP(m, "attention_masked_gate4", B(partial, query, gated), P(parts), 8,
       rows * 16, 1, 256);
  else
    OP(m, "attention_masked_gate", B(partial, query, gated), P(parts), 256,
       rows * 16, 1, 32);
}

// Stage.attention once more than 512 index blocks exist: score the blocks
// with the rows' index queries, select up to 512 and attend over them.
static uint32_t sparse_attention(qd_model *m, const attention *a, uint32_t q,
                                 uint32_t query, uint32_t raw, uint32_t pos,
                                 uint32_t start, uint32_t rows) {
  uint32_t total = start + rows;
  uint32_t count = (rows * 4 + 31) / 32 * 32;
  uint32_t picks = qd_db_alloc(m, (uint64_t)rows * 512 * 4);
  uint32_t iq = normalized_capacity(m, raw, a->index_q_norm, pos, 128, 4, 640,
                                    128, rows, (count + 3) / 4);
  select_attention_blocks(m, iq, a, picks, start, rows, 1);
  kv_split(m, a, picks);
  if (m->quant_kv && rows <= QD_VERIFY_ROWS) {
    uint32_t parts = m->picked_parts ? m->picked_parts : 32u;
    uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    uint32_t gated = qd_db_alloc(m, PADDED * 4096 * 2);
    OP(m, q4_kv_kernel(m->quant_kv, "attention_picked_gqa_q4",
                       "attention_picked_gqa_q8", "attention_picked_gqa_k8v4"),
       B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity, parts), 2, rows, parts, 128);
    partition_gate(m, partial, query, gated, parts, rows);
    return gated;
  }
  if (m->picked_parts && rows <= QD_VERIFY_ROWS) {
    uint32_t parts = m->picked_parts;
    uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    uint32_t gated = qd_db_alloc(m, PADDED * 4096 * 2);
    if (m->fast_decode)
      OP(m, "attention_picked_gqa", B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
    else
      OP(m, "attention_picked_partition", B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 16, rows, parts, 32);
    partition_gate(m, partial, query, gated, parts, rows);
    return gated;
  }
  uint32_t masked = masked_partitions(m, rows, total);
  uint32_t splits = masked ? masked : 8;
  uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * splits * 258 * 4);
  uint32_t gated = qd_db_alloc(m, PADDED * 4096 * 2);
  if (masked) {
    uint32_t mask_width = (total + 3) / 4;
    uint32_t padded = (mask_width + 31) / 32 * 32;
    uint32_t mask = qd_db_alloc(m, (uint64_t)rows * padded);
    OP(m, "attention_mask_blocks", B(picks, mask), P(mask_width, rows, start),
       (rows * padded + 127) / 128, 1, 1, 128);
    OP(m, "attention_masked_partition",
       B(q, a->keys, a->values, mask, partial),
       P(start, rows, m->capacity, splits), 16, rows, splits, 32);
    partition_gate(m, partial, query, gated, splits, rows);
  } else {
    OP(m, "attention_partial", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 16, rows, 8, 32);
    FLAT(m, "attention_gate", B(partial, query, gated), rows * 4096,
         P(rows, splits));
  }
  return gated;
}

// Stage.attention above eight rows: BF16 projections after dequantizing,
// then partial sums over the keys (selected blocks once sparse from 32 rows,
// 64-row tiles from 32 dense rows, else eight splits) and their gate.
static uint32_t attention_large(qd_model *m, const attention *a, uint32_t x,
                                uint32_t start, uint32_t pos, uint32_t rows,
                                int cache_only) {
  coded c = {0}, gated_codes = {0};
  uint32_t query = cache_only ? 0 : chunk_linear(m, x, &c, &a->q, rows, IN_ATTENTION);
  uint32_t key = chunk_linear(m, x, &c, &a->k, rows, IN_ATTENTION);
  uint32_t value = chunk_linear(m, x, &c, &a->v, rows, IN_ATTENTION);
  uint32_t total = start + rows;
  int sparse = total / 4 > 512;
  uint32_t raw = chunk_linear(m, x, &c, sparse ? &a->index_full : &a->index, rows, IN_ATTENTION);
  uint32_t q = cache_only ? 0 : qd_db_normalized_rows(m, query, a->q_norm, pos,
                                                 256, 16, 8192, 512, rows);
  uint32_t k = qd_db_normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
  qd_db_append_rows(m, a, k, value, raw, pos, start, rows, sparse ? 640 : 128);
  if (cache_only) {
    kv_split(m, a, UINT32_MAX);
    return 0;
  }
  uint32_t picks = m->dummy;
  if (sparse) {
    uint32_t count = (rows * 4 + 31) / 32 * 32;
    picks = qd_db_alloc(m, (uint64_t)rows * 512 * 4);
    uint32_t iq = normalized_capacity(m, raw, a->index_q_norm, pos, 128, 4, 640,
                                      128, rows, (count + 3) / 4);
    select_attention_blocks(m, iq, a, picks, start, rows, m->fast_decode);
  }
  kv_split(m, a, sparse ? picks : UINT32_MAX);
  uint32_t gated = qd_db_alloc(m, (uint64_t)tile_rows(rows) * 4096 * 2);
  if (m->quant_kv) {
    if (sparse && rows >= 32) {
      OP(m, q4_kv_kernel(m->quant_kv, "attention_selected_fast_q4",
                         "attention_selected_fast_q8",
                         "attention_selected_fast_k8v4"),
         B(q, a->keys, a->values, picks, query, gated),
         P(start, rows, m->capacity), rows, 2, 1, 64);
    } else if (rows >= 32) {
      OP(m, q4_kv_kernel(m->quant_kv, "attention_dense_staged_q4",
                         "attention_dense_staged_q8",
                         "attention_dense_staged_k8v4"),
         B(q, a->keys, a->values, query, gated), P(start, rows, m->capacity),
         16, (rows + 63) / 64, 1, 256);
    } else {
      uint32_t parts = 16u;
      uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
      OP(m, q4_kv_kernel(m->quant_kv, "attention_picked_gqa_q4",
                         "attention_picked_gqa_q8",
                         "attention_picked_gqa_k8v4"),
         B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
      partition_gate(m, partial, query, gated, parts, rows);
    }
    return chunk_linear(m, gated, &gated_codes, &a->o, rows, IN_ATTENTION);
  }
  if (m->fast_decode && sparse && rows >= 32) {
    OP(m, "attention_selected_fast",
       B(q, a->keys, a->values, picks, query, gated),
       P(start, rows, m->capacity), rows, 2, 1, 64);
    return chunk_linear(m, gated, &gated_codes, &a->o, rows, IN_ATTENTION);
  }
  uint32_t splits = rows >= 32 ? 1 : 8;
  uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * splits * 258 * 4);
  if (sparse && rows >= 32)
    OP(m, "attention_selected", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 2, rows, 1, 64);
  else if (rows >= 32)
    OP(m, "attention_dense_staged", B(q, a->keys, a->values, partial),
       P(start, rows, m->capacity), 16, (rows + 63) / 64, 1, 256);
  else
    OP(m, "attention_partial", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 16, rows, 8, 32);
  FLAT(m, "attention_gate", B(partial, query, gated), rows * 4096,
       P(rows, splits));
  return chunk_linear(m, gated, &gated_codes, &a->o, rows, IN_ATTENTION);
}

uint32_t qd_db_attention_block(qd_model *m, const attention *a, uint32_t x,
                                uint32_t start, uint32_t pos, uint32_t rows) {
  if (rows > 8)
    return attention_large(m, a, x, start, pos, rows, 0);
  uint32_t query = qd_db_linear_rows(m, x, &a->q, 0, rows);
  uint32_t key = qd_db_linear_rows(m, x, &a->k, 0, rows);
  uint32_t value = qd_db_linear_rows(m, x, &a->v, 0, rows);
  uint32_t total = start + rows;
  int sparse = total / 4 > 512;
  uint32_t raw = qd_db_linear_rows(m, x, sparse ? &a->index_full : &a->index, 0, rows);
  uint32_t q = qd_db_normalized_rows(m, query, a->q_norm, pos, 256, 16, 8192, 512, rows);
  uint32_t k = qd_db_normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
  qd_db_append_rows(m, a, k, value, raw, pos, start, rows, sparse ? 640 : 128);
  if (sparse)
    return qd_db_linear_rows(m, sparse_attention(m, a, q, query, raw, pos, start, rows),
                       &a->o, 0, rows);
  kv_split(m, a, UINT32_MAX);
  // Stage.short_dense_attention.
  uint32_t gated = qd_db_alloc(m, PADDED * 4096 * 2);
  if (m->quant_kv) {
    if (total >= 1024) {
      uint32_t parts = 32u;
      uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
      OP(m, q4_kv_kernel(m->quant_kv, "attention_picked_gqa_q4",
                         "attention_picked_gqa_q8",
                         "attention_picked_gqa_k8v4"),
         B(q, a->keys, a->values, m->dummy, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
      partition_gate(m, partial, query, gated, parts, rows);
    } else {
      OP(m, q4_kv_kernel(m->quant_kv, "attention_dense_vector_q4",
                         "attention_dense_vector_q8",
                         "attention_dense_vector_k8v4"),
         B(q, a->keys, a->values, query, gated), P(start, m->capacity), 16,
         rows, 1, 1024);
    }
    return qd_db_linear_rows(m, gated, &a->o, 0, rows);
  }
  // Verification rows take the one-row plans below.
  if (rows > 4 && total < 128 && !m->verify_rows) {
    uint32_t probs = qd_db_alloc(m, rows * 16 * 128 * 2);
    OP(m, "attention_bf16_probs", B(q, a->keys, probs), P(start, m->capacity),
       16, rows, 1, 32);
    OP(m, "attention_bf16_value", B(probs, a->values, query, gated),
       P(rows, total, m->capacity), 8, 16, 1, 32);
  } else if (rows > 4 && !m->verify_rows) {
    // Sixteen packed rows per tile; 32-key tiles spread over 320 groups.
    uint32_t key_tiles = (total + 31) / 32, row_groups = (8 * rows + 15) / 16;
    uint32_t target = 320 / (2 * row_groups);
    uint32_t per = (key_tiles + target - 1) / target;
    uint32_t parts = (key_tiles + per - 1) / per;
    uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    OP(m, "attention_short_split", B(q, a->keys, a->values, partial),
       P(start, rows, m->capacity, per, parts), 16, 1, parts, 256);
    OP(m, "attention_short_split_gate", B(partial, query, gated), P(parts), 16,
       rows, 1, 32);
  } else if (total >= 1024) {
    // MLX's masked vector plan without a mask, 64 partitions at exactly 1,024
    // keys and 128 after.
    uint32_t parts = total == 1024 ? 64 : 128;
    uint32_t partial = qd_db_alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    OP(m, "attention_masked_partition",
       B(q, a->keys, a->values, m->dummy, partial),
       P(start, rows, m->capacity, parts, 1), 16, rows, parts, 32);
    partition_gate(m, partial, query, gated, parts, rows);
  } else {
    OP(m, "attention_dense_vector", B(q, a->keys, a->values, query, gated),
       P(start, m->capacity), 16, rows, 1, 1024);
  }
  return qd_db_linear_rows(m, gated, &a->o, 0, rows);
}


// The fused small-batch MoE kernels decode the shared expert as Q8 g128 or Q4 g64.
static int shared_q8(const moe *e) {
  for (int j = 0; j < 3; ++j)
    if (e->shared[j].bits != 8 || e->shared[j].group != 128)
      return 0;
  return 1;
}

static int shared_q4(const moe *e) {
  for (int j = 0; j < 3; ++j)
    if (e->shared[j].bits != 4 || e->shared[j].group != 64)
      return 0;
  return 1;
}

static const char *const routers[9] = {
    [1] = "moe_router_r1", [2] = "moe_router_r2", [3] = "moe_router_r3",
    [4] = "moe_router_r4", [5] = "moe_router_r5", [6] = "moe_router_r6",
    [7] = "moe_router_r7", [8] = "moe_router_r8"};
static const char *const sh_glu_q8[9] = {
    [1] = "moe_shared_glu_r1", [2] = "moe_shared_glu_r2", [3] = "moe_shared_glu_r3",
    [4] = "moe_shared_glu_r4", [5] = "moe_shared_glu_r5", [6] = "moe_shared_glu_r6",
    [7] = "moe_shared_glu_r7", [8] = "moe_shared_glu_r8"};
static const char *const sh_down_q8[9] = {
    [1] = "moe_shared_down_r1", [2] = "moe_shared_down_r2", [3] = "moe_shared_down_r3",
    [4] = "moe_shared_down_r4", [5] = "moe_shared_down_r5", [6] = "moe_shared_down_r6",
    [7] = "moe_shared_down_r7", [8] = "moe_shared_down_r8"};
static const char *const sh_glu_q4[9] = {
    [1] = "moe_shared_glu_q4_r1", [2] = "moe_shared_glu_q4_r2", [3] = "moe_shared_glu_q4_r3",
    [4] = "moe_shared_glu_q4_r4", [5] = "moe_shared_glu_q4_r5", [6] = "moe_shared_glu_q4_r6",
    [7] = "moe_shared_glu_q4_r7", [8] = "moe_shared_glu_q4_r8"};
static const char *const sh_down_q4[9] = {
    [1] = "moe_shared_down_q4_r1", [2] = "moe_shared_down_q4_r2", [3] = "moe_shared_down_q4_r3",
    [4] = "moe_shared_down_q4_r4", [5] = "moe_shared_down_q4_r5", [6] = "moe_shared_down_q4_r6",
    [7] = "moe_shared_down_q4_r7", [8] = "moe_shared_down_q4_r8"};

// Small fallback when a shared expert cannot take the fused path.
static void moe_grouped(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                        uint32_t rows) {
  uint32_t logits = qd_db_alloc(m, PADDED * 256 * 2);
  OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256), 256, rows,
     1, 32);
  uint32_t ids = qd_db_alloc(m, rows * 8 * 4), ordinal = qd_db_alloc(m, rows * 8 * 4);
  uint32_t inverse = qd_db_alloc(m, rows * 8 * 4), probs = qd_db_alloc(m, rows * 8 * 2);
  uint32_t counts = qd_db_alloc(m, 256 * 4), base = qd_db_alloc(m, 256 * 4);
  uint32_t active = rows * 8 < 256 ? rows * 8 : 256;
  uint32_t capacity = tile_rows(rows * 8 + active * 31), bound = capacity / 32;
  uint32_t owner = qd_db_alloc(m, bound * 4), total = qd_db_alloc(m, 4);
  FLAT(m, "clear_counts", B(counts), 256, NONE);
  OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1,
     32);
  uint32_t runs = qd_db_alloc(m, (bound + 1) * 4);
  OP(m, "expert_offsets32_parallel", B(counts, base, owner, total, runs), NONE,
     1, 1, 1, 256);
  uint32_t packed = qd_db_alloc(m, (uint64_t)capacity * HIDDEN * 2);
  OP(m, "pack_tokens", B(x, ids, ordinal, base, packed, inverse), NONE,
     rows * 8, 1, 1, 32);
  // Routed GLU over the grouped rows (Stage.linear with grouped).
  uint32_t act[2];
  for (uint32_t j = 0; j < 2; ++j) {
    const affine *a = &e->expert[j];
    act[j] = qd_db_alloc(m, (uint64_t)capacity * a->n * 2);
    OP(m, "affine_vector", B(packed, a->w, a->s, a->b, act[j], ids, inverse),
       P(a->k, a->n, a->bits, a->group, 1), a->n, rows * 8, 1, 32);
  }
  FLAT(m, "swiglu", B(act[0], act[1], act[0]), capacity * 512,
       P(capacity * 512));
  const affine *down = &e->expert[2];
  uint32_t experts = qd_db_alloc(m, (uint64_t)capacity * down->n * 2);
  OP(m, "affine_vector", B(act[0], down->w, down->s, down->b, experts, ids,
                           inverse),
     P(down->k, down->n, down->bits, down->group, 1), down->n, rows * 8, 1, 32);
  // Shared expert over the padded rows.
  uint32_t gate = qd_db_linear_rows(m, x, &e->shared[0], 0, rows);
  uint32_t up = qd_db_linear_rows(m, x, &e->shared[1], 0, rows);
  FLAT(m, "swiglu", B(gate, up, gate), PADDED * 512, P(PADDED * 512));
  const affine *sd = &e->shared[2];
  uint32_t shared;
  if (rows == 8 && sd->k == 512 && sd->n == HIDDEN && sd->bits == 8 &&
      sd->group == 128) {
    const uint32_t *w = e->shared_down_aligned;
    shared = qd_db_alloc(m, PADDED * HIDDEN * 2);
    uint32_t partials = qd_db_alloc(m, 2ull * PADDED * HIDDEN * 4);
    OP(m, "affine_staged_q8",
       B(gate, w[0], w[1], w[2], partials, m->dummy, m->dummy),
       P(512, HIDDEN, PADDED, 128, 0, 2), HIDDEN / 64, 1, 2, 128);
    FLAT(m, "sum_partitions", B(partials, shared), PADDED * HIDDEN,
         P(PADDED * HIDDEN, 2));
  } else {
    shared = qd_db_linear_rows(m, gate, sd, 0, rows);
  }
  uint32_t shared_gate = qd_db_linear_rows(m, x, &e->shared_gate, 0, rows);
  FLAT(m, "moe_scatter", B(experts, inverse, probs, shared, shared_gate, out),
       rows * HIDDEN, P(rows));
}

// Stage.linear for a routed projection of a chunk above eight rows over the
// grouped rows: per-expert runs of `tile` rows (bound runs).
static uint32_t linear_grouped(qd_model *m, uint32_t x, const affine *a,
                               uint32_t capacity, uint32_t owner,
                               uint32_t runs, uint32_t total, uint32_t tile,
                               uint32_t bound) {
  uint32_t k = a->k, n = a->n;
  uint32_t y = qd_db_alloc(m, (uint64_t)capacity * n * 2);
  if (n % 32 || k % 64)
    return qd_db_fail(m, "no grouped kernel for a %u x %u projection", k, n), y;
  if (n % 64 == 0) {
    static const char *const staged[9] = {[4] = "affine_staged_q4",
                                          [6] = "affine_staged_q6",
                                          [8] = "affine_staged_q8"};
    OP(m, a->packed ? a->packed->prompt_linear : staged[a->bits],
       B(x, a->w, a->s, a->b, y, owner, runs),
       P(k, n, capacity, a->group, 32 / tile, 1), n / 64, bound, 1, 128);
  } else {
    OP(m, "affine_projection", B(x, a->w, a->s, a->b, y, owner, total),
       P(k, n, capacity, 1, a->bits, a->group, 1), n / 32, capacity / 32, 1,
       128);
  }
  return y;
}

// Stage.moe above eight rows. The fused Q4 gate/up path can use 16-row
// expert tiles when the down projection also handles half tiles.
static void moe_large(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                      uint32_t rows) {
  uint32_t padded = tile_rows(rows);
  uint32_t logits = qd_db_alloc(m, (uint64_t)padded * 256 * 2);
  if (m->fast_decode && (padded % 64 == 0 || m->resume_full_k))
    narrow_projection(m, x, e->gate, logits, HIDDEN, 256, padded);
  else
    OP(m, "projection", B(x, e->gate, logits, m->dummy, m->dummy),
       P(HIDDEN, 256, padded, 0), 256 / 32, padded / 32, 1, 128);
  uint32_t ids = qd_db_alloc(m, rows * 8 * 4), ordinal = qd_db_alloc(m, rows * 8 * 4);
  uint32_t inverse = qd_db_alloc(m, rows * 8 * 4), probs = qd_db_alloc(m, rows * 8 * 2);
  uint32_t counts = qd_db_alloc(m, 256 * 4), base = qd_db_alloc(m, 256 * 4);
  const affine *g = &e->expert[0], *u = &e->expert[1], *down = &e->expert[2];
  // Binding requires Q4 g64 for all three MLX projections. Gather directly
  // for short prompt steps too. Keep packed weights and trial verification
  // on their existing schedules.
  int fused = rows >= 64 || (m->fast_decode && !m->verify_rows &&
                             !g->packed && !u->packed && !down->packed);
#ifdef QD_VERIFY16_TRIAL
  // Reuse the large-prompt expert buckets, mapped inputs, fused Q4 GLU
  // and half-tile matrix projections for one small verification chunk.
  if (rows == 16 && verify16_tiles) {
    if (!m->fast_decode || down->k != 512 || down->n != HIDDEN ||
        (down->bits != 4 && down->bits != 8) || e->expert[0].packed)
      return (void)qd_db_fail(m, "unsupported 16-row expert format");
    fused = 1;
    ++verify16_layers;
  }
#endif
  uint32_t tile = fused && down->k == 512 && down->n == HIDDEN &&
                          (down->bits == 4 || down->bits == 8)
                      ? 16
                      : 32;
  uint32_t active = rows * 8 < 256 ? rows * 8 : 256;
  uint32_t capacity = tile_rows(rows * 8 + active * (tile - 1));
  uint32_t bound = capacity / tile;
  if (tile == 16 && active + (rows * 8 - 1) / 64 < bound)
    bound = active + (rows * 8 - 1) / 64;
  uint32_t owner = qd_db_alloc(m, capacity / tile * 4), total = qd_db_alloc(m, 4);
  FLAT(m, "clear_counts", B(counts), 256, NONE);
  OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1,
     32);
  uint32_t runs = qd_db_alloc(m, (bound + 1) * 4);
  OP(m, tile == 16 ? "expert_offsets16_parallel" : "expert_offsets32_parallel",
     B(counts, base, owner, total, runs), NONE, 1, 1, 1, 256);
  uint32_t packed = 0, source = 0;
  if (fused && m->fast_decode) {
    source = qd_db_alloc(m, capacity * 4);
    FLAT(m, "expert_row_map", B(ids, ordinal, base, counts, source, inverse),
         rows * 8, P(rows * 8, tile));
  } else {
    packed = qd_db_alloc(m, (uint64_t)capacity * HIDDEN * 2);
    OP(m, "pack_tokens", B(x, ids, ordinal, base, packed, inverse), NONE,
       rows * 8, 1, 1, 32);
  }
  uint32_t act;
  int direct = direct_chunk(m, rows) && tile == 16 && !g->packed && !u->packed && !down->packed &&
               !g->code && !down->code && g->group == 64 && down->group == 64 && down->bits == 4 &&
               g->k == HIDDEN && u->k == HIDDEN;
  coded wide = {0};
  if (direct)
    wide = code_rows(m, x, HIDDEN, rows, 1);
  if (fused) {
    if (g->bits != 4 || u->bits != 4 || g->group != u->group)
      return (void)qd_db_fail(m, "the routed gate/up projections are not Q4");
    act = qd_db_alloc(m, (uint64_t)capacity * g->n * 2);
    if (direct)
      OP(m, "int8_direct_q4_glu",
         B(wide.codes, g->w, g->s, g->b, act, owner, runs, u->w, u->s, u->b, source, wide.steps),
         P(g->k, g->n, capacity, g->group, 32 / tile), g->n / 32, bound, 1, 128);
    else if (m->fast_decode)
      OP(m, g->packed ? g->packed->prompt_glu : "affine_staged_q4_glu_dual32",
         B(x, g->w, g->s, g->b, act, owner, runs, u->w, u->s, u->b, source),
         P(g->k, g->n, capacity, g->group, 32 / tile, 1), g->n / 32, bound, 1, 128);
    else
      OP(m, "affine_staged_q4_glu",
         B(packed, g->w, g->s, g->b, act, owner, runs, u->w, u->s, u->b),
         P(g->k, g->n, capacity, g->group, 32 / tile, 1), g->n / 64, bound, 1, 128);
  } else {
    act = linear_grouped(m, packed, g, capacity, owner, runs, total, tile, bound);
    uint32_t up =
        linear_grouped(m, packed, u, capacity, owner, runs, total, tile, bound);
    FLAT(m, "swiglu", B(act, up, act), capacity * g->n, P(capacity * g->n));
  }
  uint32_t experts;
  if (direct) {
    coded narrow = code_rows(m, act, down->k, capacity, 1);
    experts = qd_db_alloc(m, (uint64_t)capacity * down->n * 2);
    OP(m, "int8_direct_q4",
       B(narrow.codes, down->w, down->s, down->b, experts, owner, runs, narrow.steps),
       P(down->k, down->n, capacity, down->group, 32 / tile), down->n / 64, bound, 1, 128);
  } else {
    experts = linear_grouped(m, act, down, capacity, owner, runs, total, tile, bound);
  }
  coded c = {0};
  uint32_t gate = chunk_linear(m, x, &c, &e->shared[0], rows, IN_MLP);
  uint32_t up = chunk_linear(m, x, &c, &e->shared[1], rows, IN_MLP);
  FLAT(m, "swiglu", B(gate, up, gate), padded * e->shared[0].n,
       P(padded * e->shared[0].n));
  uint32_t shared = qd_db_linear_large(m, gate, &e->shared[2], rows, IN_MLP);
  uint32_t shared_gate = qd_db_linear_large(m, x, &e->shared_gate, rows, IN_MLP);
  FLAT(m, "moe_scatter", B(experts, inverse, probs, shared, shared_gate, out),
       rows * HIDDEN, P(rows));
}

static void trellis_moe(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                        uint32_t rows) {
  uint32_t logits = qd_db_alloc(m, (uint64_t)rows * 256 * 2);
  uint32_t ids = qd_db_alloc(m, rows * 8 * 4), probs = qd_db_alloc(m, rows * 8 * 2);
  // Match the single-row reduction order even during speculative verification.
  if (rows <= 8)
    OP(m, routers[rows], B(x, e->gate, logits), P(HIDDEN, 256), 128, 1, 1, 64);
  else
    OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256),
       256, rows, 1, 32);
  trellis_routes routes = {.ids = ids};
  // Amortize the sort and partial expert tiles on longer prompts. Reuse
  // the same slot permutation for both projections, with no activation copy.
  if (!m->exl3 && rows >= 128) {
    uint32_t ordinal = qd_db_alloc(m, rows * 8 * 4), counts = qd_db_alloc(m, 256 * 4);
    uint32_t base = qd_db_alloc(m, 256 * 4);
    // Each of 256 experts needs at most seven padding slots.
    routes.tiles = (rows * 8 + 256 * 7) / 8;
    routes.slots = qd_db_alloc(m, routes.tiles * 8 * 4);
    routes.owner = qd_db_alloc(m, routes.tiles * 4);
    routes.total = qd_db_alloc(m, 4);
    uint32_t runs = qd_db_alloc(m, (routes.tiles + 1) * 4);
    FLAT(m, "clear_counts", B(counts), 256, NONE);
    OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1, 32);
    OP(m, "tq_expert_offsets", B(counts, base, routes.owner, routes.total, runs),
       NONE, 1, 1, 1, 256);
    FLAT(m, "tq_slots", B(ids, ordinal, base, counts, routes.slots),
         rows * 8, P(rows * 8));
  } else {
    OP(m, "route_rows", B(logits, ids, probs), P(rows <= 8 ? 1 : rows), rows, 1, 1, 32);
  }
  uint32_t gate = rows <= 8 ? qd_db_linear_rows(m, x, &e->shared_gate, 0, rows)
                            : qd_db_linear_large(m, x, &e->shared_gate, rows, IN_MLP);
  uint32_t result[2];
  if (m->exl3 && rows >= 16u) {
    uint32_t slots = rows * 8u;
    uint32_t active = slots < 256u ? slots : 256u;
    uint32_t packed = (active + (slots - active) / 16u) * 16u;
    uint32_t runs = active + (slots - active) / 64u;
    uint32_t pos = qd_db_alloc(m, (uint64_t)slots * 4u);
    uint32_t owner = qd_db_alloc(m, (uint64_t)(packed / 16u) * 4u);
    uint32_t runs_buf = qd_db_alloc(m, (uint64_t)(1u + runs) * 4u);
    uint32_t source = qd_db_alloc(m, (uint64_t)packed * 4u);
    OP(m, "expert_plan", B(ids, pos, owner, runs_buf, source), P(slots, 256u, 8u), 1, 1, 1, 256);
    uint32_t g = exl3_expert_grouped(m, &e->expert[0], x, packed, runs, owner, runs_buf, source, 1);
    uint32_t u = exl3_expert_grouped(m, &e->expert[1], x, packed, runs, owner, runs_buf, source, 1);
    uint32_t hidden = qd_db_alloc(m, (uint64_t)packed * 512u * 2u);
    FLAT(m, "swiglu", B(g, u, hidden), packed * 512u, P(packed * 512u));
    result[0] = exl3_expert_grouped(m, &e->expert[2], hidden, packed, runs, owner, runs_buf, source, 0);
    uint32_t sg = exl3_linear(m, &e->shared[0], x, rows, 0, 1, 0);
    uint32_t su = exl3_linear(m, &e->shared[1], x, rows, 0, 1, 0);
    uint32_t sh = qd_db_alloc(m, (uint64_t)rows * 512u * 2u);
    FLAT(m, "swiglu", B(sg, su, sh), rows * 512u, P(rows * 512u));
    result[1] = exl3_linear(m, &e->shared[2], sh, rows, 0, 0, 0);
    FLAT(m, "exl3_q4_combine_grouped", B(result[0], pos, probs, result[1], gate, out),
         rows * HIDDEN, P(rows));
    return;
  }
  for (unsigned shared = 0; shared < 2; ++shared) {
    const affine *a = shared ? e->shared : e->expert;
    uint32_t count = rows * (shared ? 1 : 8) * 512;
    if (m->exl3) {
      uint32_t g = exl3_linear(m, &a[0], x, rows, ids, 1, 0);
      uint32_t u = exl3_linear(m, &a[1], x, rows, ids, 1, 0);
      uint32_t hidden = qd_db_alloc(m, count * 2);
      FLAT(m, "swiglu", B(g, u, hidden), count, P(count));
      result[shared] = exl3_linear(m, &a[2], hidden, rows, ids, 0, 0);
    } else {
      uint32_t both = trellis_linear(m, x, &a[0], rows, shared ? 0 : 1, &routes);
      uint32_t hidden = qd_db_alloc(m, count * 2);
      FLAT(m, "tq_glu", B(both, hidden), count, P(count));
      result[shared] = trellis_linear(m, hidden, &a[2], rows, shared ? 0 : 2, &routes);
    }
  }
  FLAT(m, "tq_combine", B(result[0], probs, result[1], gate, out),
       rows * HIDDEN, P(rows));
}

// Fused shared and routed experts for prompts, decode and verification up to eight rows.
static void moe_fast_rows(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                          uint32_t rows, int q8) {
  const char *const *sh_glu = q8 ? sh_glu_q8 : sh_glu_q4;
  const char *const *sh_down = q8 ? sh_down_q8 : sh_down_q4;
  uint32_t logits = qd_db_alloc(m, PADDED * 256 * 2);
  uint32_t sh_hidden = qd_db_alloc(m, rows * 512 * 2);
  uint32_t sh_out = qd_db_alloc(m, rows * HIDDEN * 2);
  const uint32_t *g = e->glu, *d = e->down;
  const qd_expert_kernels *glu = e->expert[0].packed, *down = e->expert[2].packed;
  // The router, shared GLU and gate read only x. Start all three before a barrier.
  OP(m, routers[rows], B(x, e->gate, logits), P(HIDDEN, 256), 256 / 2, 1, 1, 64);
  unsigned groups = qd_plan.active ? qd_plan.expert[rows] : 2;
#ifdef QD_NARROW_TRIAL
  int parallel_down = 0;
  if (m->verify_rows && narrow(rows)) {
    if (narrow_groups != 2) {
      groups = narrow_groups;
      ++shared[rows - 3];
    }
    if (!down && narrow_parallel) {
      parallel_down = 1;
      ++parallel[rows - 3];
    }
  }
#endif
  OP(m, sh_glu[rows],
     B(x, g[6], g[7], g[8], g[9], g[10], g[11], sh_hidden),
     NONE, 512 / groups, 1, 1, groups * 32);
  uint32_t gate = qd_db_linear_rows(m, x, &e->shared_gate, 0, rows);
  // Run routing and the shared down projection together.
  uint32_t ids = qd_db_alloc(m, rows * 8 * 4), probs = qd_db_alloc(m, rows * 8 * 2);
  // Verification uses the single-token reduction independently on every row.
  OP(m, "route_rows", B(logits, ids, probs), P(m->verify_rows ? 1 : rows), rows, 1, 1, 32);
  if (matrix_rows(m, rows) && q8)
    OP(m, "qt_shared_down", B(sh_hidden, d[3], d[4], d[5], gate, sh_out),
       P(rows), HIDDEN / 32, 1, 1, 128);
  else
    OP(m, sh_down[rows], B(sh_hidden, d[3], d[4], d[5], gate, sh_out),
       NONE, HIDDEN / 4, 1, 1, 64);
  // The routed GLU shares input loads across the gate and up projections.
  uint32_t hidden = qd_db_alloc(m, rows * 8 * 512 * 2);
  OP(m, glu ? glu->glu : "moe_routed_glu",
     B(x, g[0], g[1], g[2], g[3], g[4], g[5], ids, hidden),
     NONE, 512 / 4, 8, rows, 128);
  // The routed down projection adds the weighted and shared contributions.
#ifdef QD_NARROW_TRIAL
  if (parallel_down) {
    OP(m, "moe_routed_down_parallel",
       B(hidden, d[0], d[1], d[2], ids, probs, sh_out, out),
       NONE, HIDDEN / 2, rows, 1, 256);
    return;
  }
#endif
  const char *kernel = "moe_routed_down_combine";
  if (down)
    kernel = down->down[m->rows_mtp];
  else if (m->rows_mtp)
    kernel = rows == 3 ? "moe_routed_down_parallel_r3" : "moe_routed_down_parallel";
  OP(m, kernel,
     B(hidden, d[0], d[1], d[2], ids, probs, sh_out, out),
     NONE, HIDDEN / (m->rows_mtp ? 2 : 4), rows, 1, m->rows_mtp ? 256 : 128);
}

void qd_db_moe_block(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                      uint32_t rows) {
  if (m->exl3 || e->expert[0].code) {
    trellis_moe(m, e, x, out, rows);
    return;
  }
  // The fused fast-decode kernels read Q8 g128 or Q4 g64; the non-fast
  // moe_one_* fallback reads Q8 g128 only.
  int q8 = shared_q8(e), q4 = !q8 && shared_q4(e);
  if (e->expert[0].packed && !(m->fast_decode && (q8 || q4)))
    return (void)qd_db_fail(m, "packed experts need the fused kernels");
  if (rows > 8) {
    moe_large(m, e, x, out, rows);
    return;
  }
  if (m->fast_decode && rows <= QD_VERIFY_ROWS && (q8 || q4)) {
    moe_fast_rows(m, e, x, out, rows, q8);
    return;
  }
  if ((rows > 1 && !m->verify_rows) || !q8) {
    moe_grouped(m, e, x, out, rows);
    return;
  }
  // The remaining Q8 path handles a single row or independent verification positions.
  uint32_t logits = qd_db_alloc(m, PADDED * 256 * 2);
  OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256), 256, rows,
     1, 32);
  uint32_t ids = qd_db_alloc(m, rows * 8 * 4), probs = qd_db_alloc(m, rows * 8 * 2);
  OP(m, "route_rows", B(logits, ids, probs), P(1), rows, 1, 1, 32);
  // Groups 0-7 are the routed experts; group 8 is the shared expert.
  uint32_t hidden = qd_db_alloc(m, rows * 9 * 512 * 2);
  uint32_t projected = qd_db_alloc(m, rows * 9 * 2048 * 2);
  const uint32_t *g = e->glu, *d = e->down;
  OP(m, "moe_one_glu",
     B(x, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10],
       g[11], ids, hidden),
     NONE, 512 / 4, 9, rows, 128);
  OP(m, "moe_one_down",
     B(hidden, d[0], d[1], d[2], d[3], d[4], d[5], ids, projected), NONE,
     2048 / 4, 9, rows, 128);
  uint32_t gate = qd_db_linear_rows(m, x, &e->shared_gate, 0, rows);
  FLAT(m, "moe_one_combine", B(projected, probs, gate, out), rows * HIDDEN,
       P(rows));
}

// NativePLE._project.
static uint32_t ple_project(qd_model *m, uint32_t x, const affine *a,
                            uint32_t rows) {
  if (m->exl3)
    return exl3_linear(m, a, x, rows, 0, 0, 0);
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  if (rows > 8) {
    if (m->fast_decode && rows >= 256)
      return qd_db_linear_large(m, x, a, rows, IN_MLP);
    // The staged Q8 projection over 32-row tiles.
    uint32_t padded = tile_rows(rows);
    uint32_t y = qd_db_alloc(m, (uint64_t)padded * a->n * 2);
    OP(m, "affine_staged_q8", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(HIDDEN, a->n, padded, 64, 0, 1), a->n / 64, (padded + 63) / 64, 1, 128);
    return y;
  }
  uint32_t y = qd_db_alloc(m, (uint64_t)rows * a->n * 2);
  const char *matrix = matrix_projection(m, a, rows);
  const char *wide = m->fast_decode && m->verify_rows ? wide_verify(a, rows) : NULL;
  if (matrix)
    OP(m, matrix, B(x, a->w, a->s, a->b, y), P(HIDDEN, a->n, a->bits, a->group, rows),
       a->n / 32, 1, 1, 256);
  else if (wide)
    OP(m, wide, B(x, a->w, a->s, a->b, y), P(HIDDEN, a->n, 8, 64),
       a->n / 4, 1, 1, 128);
  else if (m->fast_decode && !m->verify_rows && rows >= 5 && a->n % 32 == 0)
    OP(m, "affine_short_nax_fast_q8", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 32, 1, 1, 256);
  else if (rows >= 3 && m->verify_rows && three_rows_kernel(rows, a->n, 8))
    OP(m, three_rows_kernel(rows, a->n, 8), B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64), a->n / 4, 1, 1, 64);
  else if (rows >= 3 && m->verify_rows)
    OP(m, multi_row_kernel(rows), B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64), a->n, 1, 1, 32);
  else if (rows >= 6 && !m->verify_rows)
    OP(m, "affine_short_nax", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 32, 1, 1, 256);
  else if (rows > 1 && !m->verify_rows)
    OP(m, "affine_short_batch", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 4, (rows + 3) / 4, 1, 32);
  else
    OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(HIDDEN, a->n, 8, 64, 0), a->n, rows, 1, 32);
  return y;
}

static uint32_t ple_block(qd_model *m, uint32_t hidden, uint32_t start,
                          uint32_t rows) {
  const ple *p = &m->ple;
  uint64_t padded = rows > 8 ? tile_rows(rows) : PADDED;
  uint32_t embedding = qd_db_alloc(m, (rows > 8 ? padded : rows) * HIDDEN * 2);
  uint32_t packed = m->ple_slot ? p->packed_alt : p->packed;
  uint32_t bits = q4_exl3_ple_bits(m->ple_row);
  if (bits)
    OP(m, "exl3_ple", B(packed, p->scale, embedding), P(bits, rows), rows * 16, 1, 1, 128);
  else if (m->ple_row == QD_PLE_ROW_Q4)
    FLAT(m, "ple_dequantize", B(packed, p->scale, embedding), rows * HIDDEN, P(rows));
  else
    FLAT(m, m->ple_row == QD_PLE_ROW_BF16 ? "ple_rows_bf16" : "ple_rows_q8_0",
         B(packed, embedding), rows * HIDDEN, P(rows));
  uint32_t key = ple_project(m, embedding, &p->key, rows);
  uint32_t values = ple_project(m, embedding, &p->value, rows);
  uint32_t keys = qd_db_alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(key, p->norm_key, keys), NONE, rows * 4, 1, 1, 512);
  uint32_t queries = qd_db_alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(hidden, p->norm_query, queries), NONE, rows * 4, 1, 1, 512);
  uint32_t gated = qd_db_alloc(m, rows * 8192 * 2);
  OP(m, "ple_gate", B(keys, queries, values, gated), NONE, rows * 4, 1, 1, 512);
  uint32_t normed = qd_db_alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(gated, p->norm_conv, normed), NONE, rows * 4, 1, 1, 512);
  if (m->capture && rows > 1)
    FLAT(m, "forward_copy_bf16", B(normed, m->verify_normed), rows * 8192,
         P(rows * 8192));
  uint32_t output = qd_db_alloc(m, padded * STREAMS * 2);
  FLAT(m, "ple_conv",
       B(hidden, gated, normed, p->conv_state, p->conv1d, output),
       padded * STREAMS, P(rows, start));
  FLAT(m, "ple_save_conv", B(normed, p->conv_state), rows * STREAMS,
       P(rows, start));
  return output;
}

void qd_db_embed(qd_model *m, uint32_t ids, uint32_t out, uint32_t rows, uint32_t copies) {
  if (m->exl3)
    OP(m, "exl3_embed_tokens", B(ids, m->embed[0], m->embed[1], out),
       P(HIDDEN, m->embed[2], copies), HIDDEN / 256, rows, 1, 256);
  else
    FLAT(m, "vocab_embed_q8", B(ids, m->embed[0], m->embed[1], m->embed[2], out),
         rows * HIDDEN, P(rows, copies));
}

// Precompute each row's 32 activation sums once for all vocabulary IDs.
// The one-token and batched targets then share the same Q6 arithmetic.
void qd_db_fast_head(qd_model *m, uint32_t x, uint32_t out, uint32_t limit,
                      uint32_t start, uint32_t rows) {
  if (m->exl3) {
    // A single prompt tail or a block of eight aligned verifier rows.
    if (start) {
      uint32_t count = rows * HIDDEN, selected = qd_db_alloc(m, count * 2);
      FLAT(m, "checkpoint_select_u16", B(x, selected), count, P(count, start / rows));
      x = selected;
    }
    // The head always emits full rows. The sampler applies the draft limit.
    exl3_linear(m, &m->exl3_head, x, rows, 0, 0, out);
    return;
  }
  static const char *const heads[QD_VERIFY_ROWS + 1] = {
      [1] = "vocab_project_q6_fast_r1", [2] = "vocab_project_q6_fast_r2",
      [3] = "vocab_project_q6_fast_r3", [4] = "vocab_project_q6_fast_r4",
      [5] = "vocab_project_q6_fast_r5", [6] = "vocab_project_q6_fast_r6",
      [7] = "vocab_project_q6_fast_r7", [8] = "vocab_project_q6_fast_r8"};
  uint32_t sums = qd_db_alloc(m, QD_VERIFY_ROWS * 32 * sizeof(float));
  OP(m, "vocab_group_sums", B(x, sums), P(start), rows, 1, 1, 32);
  OP(m, heads[rows], B(x, m->head[0], m->head[1], m->head[2], out, sums),
     P(limit, start), (limit + 7) / 8, 1, 1, 64);
}

// Prefill projects only the final row. Single-row verification and the
// masked two-row plan use this same one-row interface.
void qd_db_head_project(qd_model *m, uint32_t rows, uint32_t row) {
  if (m->exl3 || (m->fast_decode && rows < 6))
    qd_db_fast_head(m, m->mixed, m->scores, VOCAB, row, 1);
  else if (rows >= 6)
    OP(m, "vocab_project_q6_nax",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), VOCAB / 32, 1, 1, 256);
  else if (rows >= 2)
    OP(m, "vocab_project_q6_wide",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
  else
    OP(m, "vocab_project_q6",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
}

// The GPU's pick for each of rows logits: the top-64 lists a sampled target
// draws from, or the greedy IDs. Needs fast_decode and the top-k buffers.
static void emit_row_picks(qd_model *m, uint32_t logits, uint32_t rows) {
  if (m->sampling_mode && qd_use_shortlist(&m->sample)) {
    uint32_t apply_seen = m->sample.presence != 0.f ? 1u : 0u;
    uint32_t pres_bits = apply_seen ? f32_bits(m->sample.presence) : 0u;
    OP(m, "vocab_topk_pass1",
       B(logits, m->vocab_seen, m->topk_p1_vals, m->topk_p1_ids, m->topk_p1_bad),
       P(VOCAB, 64, pres_bits, apply_seen), 64, rows, 1, 256);
    OP(m, "vocab_topk_pass2",
       B(m->topk_p1_vals, m->topk_p1_ids, m->topk_p1_bad, m->topk_vals,
         m->topk_ids, m->topk_meta),
       P(64, apply_seen), 1, rows, 1, 256);
    return;
  }
  OP(m, "vocab_argmax_rows_p1", B(logits, m->topk_p1_vals, m->topk_p1_ids),
     P(VOCAB, 64), 64, rows, 1, 256);
  OP(m, "vocab_argmax_rows_p2", B(m->topk_p1_vals, m->topk_p1_ids, m->topk_meta),
     P(64), 1, rows, 1, 64);
}

int qd_build_row_picks(qd_model *m, uint32_t row, qd_op *ops, uint32_t max,
                       uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_batch || !m->fast_decode || !m->has_topk)
    return qd_db_fail(m, "row picks need batched verification");
  if (row % QD_VERIFY_ROWS || row + QD_VERIFY_ROWS > qd_model_rows(m))
    return qd_db_fail(m, "invalid pick row %u", row);
  m->ops = ops, m->op_max = max, m->op_count = 0;
  qd_db_scope(m);
  uint32_t logits = m->batch_scores[QD_VERIFY_ROWS - 3];
  qd_db_fast_head(m, m->mixed, logits, VOCAB, row, QD_VERIFY_ROWS);
  emit_row_picks(m, logits, QD_VERIFY_ROWS);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

// Build a prefill chunk or verify one through eight tokens from position.
static int build_trunk(qd_model *m, uint32_t position, uint32_t bank,
                       uint32_t rows, int verify, int logits, int capture,
                       int cache_tail, qd_op *ops,
                       uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared)
    return qd_db_fail(m, "qd_prepare has not succeeded");
  if (bank > 1)
    return qd_db_fail(m, "invalid bank %u", bank);
  if (verify && (!rows || rows > QD_VERIFY_ROWS || (rows > 1 && !m->has_batch)))
    return qd_db_fail(m, "unsupported verify rows %u", rows);
  if (!verify && (!rows || rows > (m->max_rows > 8 ? m->max_rows : 8)))
    return qd_db_fail(m, "unsupported prefill rows %u", rows);
  if (rows > 8) {
    // The I/O roles hold the chunk's rows padded to 32-row tiles.
    uint64_t padded = tile_rows(rows);
    qd_db_need(m, padded * 4, "io.ids");
    qd_db_need(m, padded * STREAMS * 2, "io.embedded");
    qd_db_need(m, padded * 4, "io.positions");
    qd_db_need(m, padded * STREAMS * 2, "io.boundary");
    qd_db_need(m, padded * HIDDEN * 2, "io.output");
    qd_db_need(m, padded * 4 * 2, "io.gate");
    qd_db_need(m, padded * HIDDEN * 2, "io.mixed");
    qd_db_need(m, padded * STREAMS * 2, "io.residual.%u", 1 - bank);
    if (m->error[0])
      return -1;
  }
  if (rows > m->ple_rows)
    return qd_db_fail(m, "ple.packed holds %u rows, not %u", m->ple_rows, rows);
  if (!qd_positions_fit(m->capacity, position, rows))
    return qd_db_fail(m, "position %u is outside the decode graph",
                position);
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  if (m->kv_schedule) {
    m->kv_schedule->start = position;
    m->kv_schedule->rows = rows;
    m->kv_schedule->count = 0;
  }
  m->resume_full_k = !verify && position && position == m->resume_at;
  m->verify_rows = verify;
  m->capture = verify && rows > 1;
  qd_db_embed(m, m->ids, m->embedded, rows, 4);
  uint32_t streams = m->embedded;
  const uint32_t write[2] = {m->output, m->gate};
  const uint32_t *incoming = NULL;
  for (uint32_t i = 0; i < m->layers && !m->error[0]; ++i) {
    const layer *l = &m->layer[i];
    qd_db_scope(m);
    m->layer_start[i] = m->op_count;
    if (i == m->ple_layer) {
      if (incoming) {
        uint32_t full =
            qd_db_alloc(m, (uint64_t)(rows > 8 ? tile_rows(rows) : PADDED) * STREAMS * 2);
        FLAT(m, "residual_write",
             B(streams, incoming[0], incoming[1], full), rows * STREAMS,
             P(rows));
        streams = full;
        incoming = NULL;
      }
      streams = ple_block(m, streams, position, rows);
    }
    hyper_out h = qd_db_hyper_rows(m, &l->attn_hyper, streams, incoming, 0, 0, 0, rows);
    if (capture && m->has_dflash) {
      for (uint32_t t = 0; t < 5; ++t) {
        if (m->dflash_tap_layers[t] == i) {
          OP(m, "dflash_capture_tap", B(h.mixed, m->dflash_taps),
             P(rows, t, 5), 1, rows, 1, 256);
          break;
        }
      }
    }
    // No following layer consumes this chunk's last attention output. DFlash
    // has already captured any input tap. Keep K, V and the full sparse index
    // projection identical, including the append at a partial block boundary.
    if (cache_tail && i + 1 == m->layers && m->kinds[i] == QD_ATTENTION) {
      attention_large(m, &l->attention, h.mixed, position, m->positions, rows, 1);
      m->layer_start[m->layers] = m->op_count;
      goto finish;
    }
    uint32_t branch = m->kinds[i] == QD_LINEAR
                          ? delta_block(m, &l->delta, h.mixed, bank, rows)
                          : qd_db_attention_block(m, &l->attention, h.mixed, position,
                                            m->positions, rows);
    const uint32_t attn_write[2] = {branch, h.injection};
    hyper_out mlp = qd_db_hyper_rows(m, &l->mlp_hyper, h.residual, attn_write,
                               m->boundary, 0, m->gate, rows);
    qd_db_moe_block(m, &l->moe, mlp.mixed, m->output, rows);
    streams = m->boundary;
    incoming = write;
  }
  m->layer_start[m->layers] = m->op_count;
  qd_db_scope(m);
  qd_db_hyper_rows(m, &m->mixer, streams, incoming, m->residual[1 - bank], m->mixed,
             0, rows);
  uint32_t blocks = (VOCAB + 255) / 256;
  if (!verify && logits) {
    // NativeVocabulary.project of the last row, then greedy.
    qd_db_head_project(m, rows, rows - 1);
    OP(m, "vocab_argmax", B(m->scores, m->dummy, m->winners),
       P(VOCAB, blocks, 0), blocks, 1, 1, 256);
    OP(m, "vocab_argmax", B(m->scores, m->winners, m->token), P(blocks, 1, 1),
       1, 1, 1, 256);
  } else if (verify) {
    // NativeVocabulary.encode_greedy_rows (or GPU top-64 when sampling).
    uint32_t batch = rows >= 3 ? m->batch_scores[rows - 3] : 0;
    // Only one width runs at a time. Reuse the three-row output for two
    // greedy rows so we read the Q6 weights once without another allocation.
    if (rows == 2 && m->fast_decode)
      batch = m->batch_scores[0];
    static const char *const heads[QD_VERIFY_ROWS + 1] = {
        [3] = "vocab_project_q6_three", [4] = "vocab_project_q6_four",
        [5] = "vocab_project_q6_n_5", [6] = "vocab_project_q6_n_6",
        [7] = "vocab_project_q6_n_7", [8] = "vocab_project_q6_n_8"};
    if (batch && (m->fast_decode || m->exl3))
      qd_db_fast_head(m, m->mixed, batch, VOCAB, 0, rows);
    else if (batch)
      OP(m, heads[rows], B(m->mixed, m->head[0], m->head[1], m->head[2], batch),
         P(VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
    if (m->fast_decode && m->has_topk) {
      if (!batch)
        qd_db_head_project(m, 1, 0);
      emit_row_picks(m, batch ? batch : m->scores, rows);
    } else {
      for (uint32_t row = 0; row < rows; ++row) {
        uint32_t logits = batch ? batch : m->scores;
        uint32_t offset = batch ? row * VOCAB : 0;
        uint32_t out = row ? m->row_tokens[row] : m->row_token;
        if (!batch) // Verify rows follow pinned oMLX's row-exact one-row order.
          qd_db_head_project(m, 1, row);
        OP(m, "vocab_argmax", B(logits, m->dummy, m->winners),
           P(VOCAB, blocks, 0, offset), blocks, 1, 1, 256);
        OP(m, "vocab_argmax", B(logits, m->winners, out), P(blocks, 1, 1, offset),
           1, 1, 1, 256);
      }
    }
  }
finish:
  m->ops = NULL;
  m->verify_rows = m->capture = m->resume_full_k = 0;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

void qd_model_long_attention(qd_model *m, uint32_t parts, int wide_select) {
  m->picked_parts = parts;
  m->wide_select = wide_select;
}

void qd_model_deferred_delta(qd_model *m, int on) {
  m->deferred_delta = on;
  m->prepared = 0;
}

int qd_model_has_deferred_delta(const qd_model *m) {
  return m->deferred_delta;
}

void qd_model_pending_delta(qd_model *m, uint32_t count) {
  m->pending_delta = count;
}

void qd_model_ple_slot(qd_model *m, uint32_t slot) {
  m->ple_slot = slot ? 1u : 0u;
}

void qd_model_fast_decode(qd_model *m, int on) {
  m->fast_decode = on;
}

// Once the weights are known: other formats than MLX's 8-bit codes stay in BF16.
void qd_db_int8_weights(qd_model *m) {
  if (m->exl3 || m->trellis || !hyper_fits(&m->layer[0].attn_hyper))
    m->int8_prefill = 0;
}

void qd_model_int8_prefill(qd_model *m, int on) {
  m->int8_prefill = on && !qd_direct_register();
  if (m->prepared)
    qd_db_int8_weights(m);
}

int qd_model_has_int8_prefill(const qd_model *m) { return m->int8_prefill; }

int qd_model_has_trellis(const qd_model *m) { return m->trellis || m->exl3; }

int qd_model_can_resume_q8(const qd_model *m) {
  if (!m->fast_decode || qd_model_has_trellis(m) || !m->has_dflash ||
      m->quant_kv || m->mixer.down.bits != 8)
    return 0;
  for (uint32_t i = 0; i < m->layers; ++i)
    if (m->layer[i].attn_hyper.down.bits != 8 || m->layer[i].mlp_hyper.down.bits != 8)
      return 0;
  return 1;
}

void qd_model_resume_at(qd_model *m, uint32_t position) {
  m->resume_at = position;
  m->resume_full_k = 0;
}

int qd_model_has_exl3(const qd_model *m) { return m->exl3; }

void qd_model_matrix_verify(qd_model *m, int on) {
  m->matrix_verify = on;
}

int qd_model_rows_mtp(qd_model *m, const char *route, uint32_t depth, int batch, int quant_kv) {
  m->rows_mtp = m->fast_decode && depth == 2 && batch && !quant_kv &&
                route && !strcmp(route, "rows-mtp");
  if (m->rows_mtp)
    m->matrix_verify = 0;
  return m->rows_mtp;
}

int qd_model_has_fast_decode(const qd_model *m) {
  return m->fast_decode;
}

void qd_model_quant_kv(qd_model *m, int on) {
  m->quant_kv = on;
}

int qd_model_has_quant_kv(const qd_model *m) {
  return m->quant_kv;
}

void qd_model_dflash(qd_model *m, uint32_t mask_token_id,
                     const uint32_t tap_layers[5]) {
  _Static_assert(QD_MAX_CHUNK <= QD_DFLASH_WINDOW, "concurrent ring writes must be unique");
  _Static_assert((QD_DFLASH_WINDOW & (QD_DFLASH_WINDOW - 1)) == 0, "power-of-two ring");
  m->has_dflash = 1;
  m->dflash_mask_token = mask_token_id;
  memcpy(m->dflash_tap_layers, tap_layers, sizeof m->dflash_tap_layers);
  m->prepared = 0;
}

int qd_model_has_dflash(const qd_model *m) {
  return m->has_dflash;
}

void qd_model_sampling_mode(qd_model *m, int on, const qd_sampling *s) {
  m->sampling_mode = on && s && s->temperature > 0.f && m->has_topk;
  if (m->sampling_mode)
    m->sample = *s;
}

int qd_model_max_rows(qd_model *m, uint32_t rows) {
  if (!rows || rows > QD_MAX_CHUNK)
    return qd_db_fail(m, "prefill chunks take 1 to %u rows", QD_MAX_CHUNK);
  m->max_rows = rows;
  m->prepared = 0;
  return 0;
}

uint32_t qd_model_capacity(const qd_model *m) { return m->capacity; }
int qd_model_grow(qd_model *m, uint32_t end) {
  return m->reserve ? m->reserve(m->reserve_ctx, end) : 0;
}

void qd_model_reserve(qd_model *m, int (*fn)(void *ctx, uint32_t end), void *ctx) {
  m->reserve = fn;
  m->reserve_ctx = ctx;
}

uint32_t qd_model_rows(const qd_model *m) {
  return m->max_rows > 8 ? m->max_rows : 8;
}

void qd_model_scratch_limit(qd_model *m, uint64_t bytes) {
  m->scratch_limit = bytes;
}

uint64_t qd_model_scratch_bytes(const qd_model *m) { return m->scratch_bytes; }

int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count) {
  return build_trunk(m, position, bank, 1, 0, 1, 1, 0, ops, max, count);
}

int qd_build_prefill(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t rows, int logits, qd_op *ops, uint32_t max,
                     uint32_t *count) {
  return build_trunk(m, position, bank, rows, 0, logits, 1, 0, ops, max, count);
}

int qd_prefill_layer(const qd_model *m, uint32_t op) {
  int i = (int)m->layers;
  while (i >= 0 && op < m->layer_start[i])
    --i;
  return i;
}

int qd_build_prefill_chunk(qd_model *m, uint32_t position, uint32_t bank,
                           uint32_t rows, uint32_t remaining, qd_op *ops,
                           uint32_t max, uint32_t *count) {
  return build_trunk(m, position, bank, rows, 0, remaining == 0,
                     remaining < QD_DFLASH_WINDOW,
                     remaining && rows > 8 && m->has_dflash && !m->has_head &&
                         m->fast_decode,
                     ops, max, count);
}

int qd_build_verify(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
                    uint32_t max, uint32_t *count) {
  return qd_build_verify_rows(m, position, bank, 1, ops, max, count);
}

int qd_build_verify_rows(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t rows, qd_op *ops, uint32_t max,
                         uint32_t *count) {
  *count = 0;
  if (!m->prepared || (!m->has_head && !m->has_dflash))
    return qd_db_fail(m, "no prepared draft head");
  return build_trunk(m, position, bank, rows, 1, 0, 1, 0, ops, max, count);
}

// fuse_inputs: centered norms, the two Q8 FCs and their BF16 sum. The hidden
