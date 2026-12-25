// See gguf_read.h.
#include "gguf_read.h"
#include "affine_quantize.h"
#include "ggml_unpack.h"
#include "gguf.h"
#include "gguf_model.h"
#include "weight_read.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

int qd_gguf_read(int fd, const qd_stored *s, uint64_t rows, uint64_t bytes, void *out) {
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

  uint8_t *raw = malloc(all), *row = malloc(width);
  qd_weight_piece pieces[2] = {{raw, s->offset[0], s->bytes[0]},
                               {raw ? raw + s->bytes[0] : NULL, s->offset[1], s->bytes[1]}};
  int status = raw && row ? qd_weight_read(fd, pieces, s->bytes[1] ? 2 : 1) : -1;
  for (uint64_t r = 0; r < rows && !status; ++r) {
    uint64_t from = r;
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
  // A megabyte of values at a time, so that a large table needs no copy in memory.
  // Rows that were moved or come in two parts are read all at once.
  const uint64_t step = columns < 1u << 20 ? (1u << 20) / columns : 1;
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
    if (!status)
      status = qd_ggml_unpack(type, packed + r % read * stride, n * columns, values);
    if (!status)
      qd_affine_quantize(values, (uint32_t)n, (uint32_t)columns, s->group, s->bits,
                         codes + r * columns * s->bits / 8, scales + r * groups, biases + r * groups);
  }
  free(packed), free(values);
  return status;
}
