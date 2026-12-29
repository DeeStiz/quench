// See gguf_read.h.
#include "gguf_read.h"
#include "affine_quantize.h"
#include "ggml_unpack.h"
#include "gguf.h"
#include "gguf_model.h"
#include "weight_read.h"

#include <errno.h>
#include <math.h>
#include <float.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Nearest BF16, ties to even.
static uint16_t bf16(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  return (uint16_t)((bits + 0x7fffu + (bits >> 16 & 1u)) >> 16);
}

// Where value head h is in the file. The model orders the heads by key head;
// the file has the first head of every key head, then every second one.
static uint64_t stored_head(const qd_stored *s, uint64_t h) {
  uint64_t each = s->heads / s->groups;
  return h % each * s->groups + h / each;
}

// The Nano converter applies the residual gates once and stores their
// coefficients. Undo them for the same F32 kernels as the original checkpoint.
// A coefficient rounded to an endpoint must stay there under the sigmoid.
static int read_gates(int fd, const qd_stored *s, uint64_t rows, uint64_t bytes, float *out) {
  int mix = (s->change & QD_GGUF_MIX) != 0;
  float values[24];
  if (!rows || rows > 24 || (mix && rows != 3) || s->type != QG_TYPE_F32 ||
      bytes != rows * sizeof(float) || s->bytes[0] != bytes * (mix ? rows : 1) || s->bytes[1]) {
    errno = ENOTSUP;
    return -1;
  }
  qd_weight_piece p = {values, s->offset[0], s->bytes[0]};
  if (qd_weight_read(fd, &p, 1))
    return -1;
  for (uint64_t i = 0; i < rows; ++i) {
    float v = values[mix ? i * (rows + 1) : i];
    if (!isfinite(v))
      goto invalid;
    if (mix) {
      for (uint64_t j = 0; j < rows; ++j)
        if (i != j && values[i * rows + j] != 0)
          goto invalid;
      if (v < 0.9f || v > 1.0f)
        goto invalid;
      v = fmaxf(0, 1.0f - (1.0f - v) / 0.1f);
    } else if (s->change & QD_GGUF_WRITE)
      v *= 0.5f;
    if (s->change & (QD_GGUF_READ | QD_GGUF_WRITE | QD_GGUF_MIX)) {
      if (v < 0 || v > 1)
        goto invalid;
      v = logf(fmaxf(v, FLT_MIN)) - logf(fmaxf(1 - v, FLT_MIN));
    } else if (s->change & QD_GGUF_MINUS_EXP) {
      if (v >= 0)
        goto invalid;
      v = logf(-v);
    }
    out[i] = v;
  }
  return 0;
invalid:
  errno = EINVAL;
  return -1;
}

// The convolution concatenates Q, K and V. Only K and V were transposed
// from (head, update, channel) to (update, head, channel).
static uint64_t conv_row(uint64_t row) {
  if (row < 3072)
    return row;
  uint64_t start = row < 12288 ? 3072 : 12288;
  uint64_t width = row < 12288 ? 128 : 64;
  uint64_t h = (row - start) / width;
  return start + (h % 3 * 24 + h / 3) * width + (row - start) % width;
}

// The columns of a small matrix as rows, the last one first when it is reversed.
static int read_transposed(int fd, const qd_stored *s, uint64_t rows, uint64_t bytes, uint16_t *out) {
  const int wide = s->type == QG_TYPE_F32;
  const uint64_t columns = rows ? bytes / 2 / rows : 0, size = wide ? 4 : 2;
  if (!columns || bytes != rows * columns * 2 || s->bytes[0] != rows * columns * size ||
      s->bytes[1] || (!wide && s->type != QG_TYPE_BF16)) {
    errno = ENOTSUP;
    return -1;
  }
  uint8_t *raw = malloc(s->bytes[0]);
  qd_weight_piece p = {raw, s->offset[0], s->bytes[0]};
  int status = raw ? qd_weight_read(fd, &p, 1) : -1;
  for (uint64_t r = 0; r < rows && !status; ++r)
    for (uint64_t c = 0; c < columns; ++c) {
      const uint8_t *at = raw + (c * rows + (s->change & QD_GGUF_REVERSED ? rows - 1 - r : r)) * size;
      float x;
      if (wide)
        memcpy(&x, at, sizeof x), out[r * columns + c] = bf16(x);
      else
        memcpy(&out[r * columns + c], at, 2);
    }
  free(raw);
  return status;
}

// Half of each row straight to its place. An expert's part of a bank is a row
// here, so a copy of the whole tensor would be hundreds of megabytes.
static int read_halves(int fd, const qd_stored *s, uint64_t rows, uint64_t width, uint8_t *out) {
  qd_weight_piece *pieces = malloc(rows * sizeof *pieces);
  const uint64_t begin = s->offset[0] + (s->change & QD_GGUF_RIGHT ? width : 0);
  for (uint64_t r = 0; pieces && r < rows; ++r)
    pieces[r] = (qd_weight_piece){out + r * width, begin + 2 * r * width, width};
  int status = pieces && rows <= UINT32_MAX ? qd_weight_read(fd, pieces, (uint32_t)rows) : -1;
  free(pieces);
  return status;
}

int qd_gguf_read(int fd, const qd_stored *s, uint64_t rows, uint64_t bytes, void *out) {
  if (s->change & QD_GGUF_F32)
    return read_gates(fd, s, rows, bytes, out);
  if (s->change & QD_GGUF_TRANSPOSED)
    return read_transposed(fd, s, rows, bytes, out);
  int conv = (s->change & QD_GGUF_GDP_CONV) != 0;
  if (!rows || (conv && rows != 16896)) {
    errno = ENOTSUP;
    return -1;
  }
  const uint64_t all = s->bytes[0] + s->bytes[1], stride = all / rows;
  const int half = s->change & (QD_GGUF_LEFT | QD_GGUF_RIGHT);
  const int columns = s->change & QD_GGUF_HEAD_COLUMNS;
  const int in_rows = s->change & (QD_GGUF_HEAD_ROWS | QD_GGUF_HEAD_LAST_ROWS);
  const uint64_t width = half ? stride / 2 : stride; // of a row that is kept
  const uint64_t begin = s->change & QD_GGUF_RIGHT ? width : 0;
  const uint64_t fixed = s->change & QD_GGUF_HEAD_LAST_ROWS ? rows / 2 : 0; // rows in order
  uint64_t block = 0, block_bytes = 0;
  errno = ENOTSUP;
  if (qg_type_geometry(s->type, &block, &block_bytes))
    return -1;
  if ((columns || in_rows) &&
      (!s->groups || !s->heads || s->heads % s->groups ||
       (columns ? width % (s->heads * block_bytes) : (rows - fixed) % s->heads)))
    return -1;
  const int wide = s->type == QG_TYPE_F32;
  if (bytes != (wide ? rows * width / 2 : rows * width) ||
      (!wide && s->change & (QD_GGUF_PLUS_ONE | QD_GGUF_MINUS_EXP)))
    return -1;
  if (!wide && !s->bytes[1] && (s->change == QD_GGUF_LEFT || s->change == QD_GGUF_RIGHT))
    return read_halves(fd, s, rows, width, out);

  uint8_t *raw = malloc(all), *row = malloc(width);
  qd_weight_piece pieces[2] = {{raw, s->offset[0], s->bytes[0]},
                               {raw ? raw + s->bytes[0] : NULL, s->offset[1], s->bytes[1]}};
  int status = raw && row ? qd_weight_read(fd, pieces, s->bytes[1] ? 2 : 1) : -1;
  for (uint64_t r = 0; r < rows && !status; ++r) {
    uint64_t from = conv ? conv_row(r) : r;
    if (in_rows && r >= fixed) {
      uint64_t each = (rows - fixed) / s->heads, h = (r - fixed) / each;
      from = fixed + stored_head(s, h) * each + (r - fixed) % each;
    }
    const uint8_t *source = raw + from * stride + begin;
    if (columns) {
      uint64_t each = width / s->heads;
      for (uint64_t h = 0; h < s->heads; ++h)
        memcpy(row + h * each, source + stored_head(s, h) * each, each);
      source = row;
    }
    if (!wide) {
      memcpy((uint8_t *)out + r * width, source, width);
      continue;
    }
    uint16_t *to = (uint16_t *)out + r * (width / 4);
    for (uint64_t c = 0; c < width / 4; ++c) {
      float x;
      memcpy(&x, source + 4 * c, sizeof x);
      if (s->change & QD_GGUF_PLUS_ONE)
        x -= 1.0f;
      if (s->change & QD_GGUF_MINUS_EXP)
        x = logf(-x);
      to[c] = bf16(x);
    }
  }
  free(raw), free(row);
  return status;
}

typedef struct {
  uint32_t type, group, bits;
  uint64_t rows, columns, stride;
  const uint8_t *packed;
  uint16_t *values;
  uint8_t *codes;
  uint16_t *scales, *biases;
  int status;
} gguf_affine_job;

static void *gguf_affine_worker(void *arg) {
  gguf_affine_job *j = arg;
  j->status = qd_ggml_unpack(j->type, j->packed, j->rows * j->columns, j->values);
  if (!j->status)
    qd_affine_quantize(j->values, (uint32_t)j->rows, (uint32_t)j->columns, j->group, j->bits,
                       j->codes, j->scales, j->biases);
  return NULL;
}

static unsigned gguf_worker_count(uint64_t rows, uint64_t columns) {
  if (rows < 64 || rows * columns < 262144u)
    return 1u;
  long cpus = sysconf(_SC_NPROCESSORS_ONLN);
  unsigned threads = cpus > 1 ? (unsigned)(cpus > 8 ? 8 : cpus) : 1u;
  if (threads > rows / 32u)
    threads = (unsigned)(rows / 32u);
  return threads > 1u ? threads : 1u;
}

int qd_gguf_read_affine(int fd, const qd_stored *s, uint64_t rows, uint64_t columns,
                        uint8_t *codes, uint16_t *scales, uint16_t *biases) {
  const uint32_t type = s->type == QG_TYPE_F32 ? QG_TYPE_BF16 : s->type; // qd_gguf_read's
  uint64_t block = 0, block_bytes = 0;
  if (qg_type_geometry(type, &block, &block_bytes) || columns % block || columns % s->group ||
      !qd_ggml_unpacks(type)) {
    errno = ENOTSUP;
    return -1;
  }
  const uint64_t stride = columns / block * block_bytes, stored = (s->bytes[0] + s->bytes[1]) / rows;
  // A few megabytes of values at a time keeps memory bounded while giving
  // worker threads enough rows to saturate CPU unpack + Q8 quantization.
  const uint64_t chunk_elems = 4u << 20;
  const uint64_t step = columns < chunk_elems ? chunk_elems / columns : 1;
  const uint64_t read = s->change || s->bytes[1] || rows < step ? rows : step;
  uint8_t *packed = malloc(read * stride);
  uint16_t *values = malloc((rows < step ? rows : step) * columns * sizeof *values);
  int status = packed && values ? 0 : -1;
  for (uint64_t r = 0; r < rows && !status; r += step) {
    const uint64_t n = rows - r < step ? rows - r : step, groups = columns / s->group;
    if (r % read == 0) {
      qd_stored part = *s;
      if (read < rows)
        part.offset[0] += r * stored, part.bytes[0] = n * stored;
      status = qd_gguf_read(fd, &part, read < rows ? n : rows, (read < rows ? n : rows) * stride, packed);
    }
    if (status)
      break;
    const uint8_t *base_packed = packed + (r % read) * stride;
    unsigned workers = gguf_worker_count(n, columns);
    if (workers <= 1u) {
      status = qd_ggml_unpack(type, base_packed, n * columns, values);
      if (!status)
        qd_affine_quantize(values, (uint32_t)n, (uint32_t)columns, s->group, s->bits,
                           codes + r * columns * s->bits / 8, scales + r * groups, biases + r * groups);
      continue;
    }
    pthread_t tids[8];
    gguf_affine_job jobs[8];
    unsigned started = 0;
    for (unsigned t = 0; t < workers; ++t) {
      uint64_t lo = n * t / workers, hi = n * (t + 1u) / workers;
      jobs[t] = (gguf_affine_job){
          .type = type,
          .group = s->group,
          .bits = s->bits,
          .rows = hi - lo,
          .columns = columns,
          .stride = stride,
          .packed = base_packed + lo * stride,
          .values = values + lo * columns,
          .codes = codes + (r + lo) * columns * s->bits / 8,
          .scales = scales + (r + lo) * groups,
          .biases = biases + (r + lo) * groups,
          .status = 0,
      };
      if (t + 1u == workers) {
        gguf_affine_worker(&jobs[t]);
      } else if (!pthread_create(&tids[started], NULL, gguf_affine_worker, &jobs[t])) {
        ++started;
      } else {
        gguf_affine_worker(&jobs[t]);
      }
    }
    for (unsigned t = 0; t < started; ++t)
      pthread_join(tids[t], NULL);
    for (unsigned t = 0; t < workers; ++t)
      if (jobs[t].status)
        status = jobs[t].status;
  }
  free(packed), free(values);
  return status;
}
