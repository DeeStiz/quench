// See q4_kv_store.h. One record holds both heads' keys and values for a
// single position, so adjacent picks can share a read.
#ifndef __APPLE__
#define _POSIX_C_SOURCE 200809L
#endif
#include "q4_kv_store.h"

#include "affine_widen.h"
#include "qwen4_config.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
  BLOCK = Q4_INDEXER_RATIO,
  PICKS = Q4_INDEXER_BUDGET / BLOCK,
  BATCH = 128, // at most 256 KiB of scratch, shared across layers
  HEADS = 2 * Q4_KV_HEADS,
  WIDTH = Q4_HEAD_DIM,
};

typedef struct {
  float scale;
  int8_t code[WIDTH];
} packed_head;

struct q4_kv_store {
  uint32_t layers, capacity, row_bytes, slots;
  uint32_t length[Q4_MAX_LAYERS + 1];
  uint8_t *need;      // union of this step's old blocks
  uint8_t *backing;   // RAM mode
  FILE *file;         // disk mode
  uint8_t *scratch;
  uint32_t *tag;      // per layer, block + 1 or 0 for empty
  uint8_t *cache;
  q4_kv_stats stats;
};

void q4_kv_close(q4_kv_store *s) {
  if (!s)
    return;
  if (s->file)
    fclose(s->file);
  free(s->backing);
  free(s->scratch);
  free(s->need);
  free(s->tag);
  free(s->cache);
  free(s);
}

q4_kv_stats q4_kv_get_stats(const q4_kv_store *s) {
  return s ? s->stats : (q4_kv_stats){0};
}

q4_kv_store *q4_kv_open(uint32_t layers, uint32_t capacity, int int8, int disk,
                        uint32_t cache_blocks) {
  if (!layers || layers > Q4_MAX_LAYERS + 1 || !capacity ||
      capacity > Q4_KV_STORAGE_LIMIT)
    return NULL;
  q4_kv_store *s = calloc(1, sizeof *s);
  if (!s)
    return NULL;
  s->layers = layers;
  s->capacity = capacity;
  s->row_bytes = HEADS * (int8 ? sizeof(packed_head) : WIDTH * sizeof(uint16_t));
  size_t blocks = (capacity + BLOCK - 1) / BLOCK;
  // The largest allocation (including a padded last block) and all file
  // offsets must be representable before computing layer strides.
  uint64_t bound = (uint64_t)layers * blocks * BLOCK * s->row_bytes;
  if ((uint64_t)(size_t)bound != bound || (disk && (uint64_t)(off_t)bound != bound))
    goto fail;
  s->need = malloc(blocks);
  s->stats.resident_bytes = sizeof *s + blocks;
  if (!s->need)
    goto fail;
  if (disk) {
    s->file = tmpfile();
    if (!s->file)
      goto fail;
#ifdef F_NOCACHE
    if (fcntl(fileno(s->file), F_NOCACHE, 1) < 0)
      goto fail;
#endif
    s->scratch = malloc(BATCH * s->row_bytes);
    if (!s->scratch)
      goto fail;
    s->stats.resident_bytes += BATCH * s->row_bytes;
    s->slots = cache_blocks < blocks ? cache_blocks : (uint32_t)blocks;
    if (s->slots) {
      size_t n = (size_t)layers * s->slots, bytes = n * BLOCK * s->row_bytes;
      s->tag = calloc(n, sizeof *s->tag);
      s->cache = malloc(bytes);
      if (!s->tag || !s->cache)
        goto fail;
      s->stats.resident_bytes += n * sizeof *s->tag + bytes;
    }
  } else {
    size_t bytes = (size_t)layers * capacity * s->row_bytes;
    s->backing = malloc(bytes);
    if (!s->backing)
      goto fail;
    s->stats.resident_bytes += bytes;
  }
  return s;
fail:
  q4_kv_close(s);
  return NULL;
}

// Symmetric INT8, one FP32 scale per head. Nonnegative BF16 bit patterns
// sort like floats. Reject nonfinite values before converting to an integer.
static int pack(packed_head *p, const uint16_t *src) {
  uint16_t peak = 0;
  for (unsigned i = 0; i < WIDTH; i++) {
    uint16_t x = src[i] & 0x7fffu;
    if (x > peak)
      peak = x;
  }
  if (peak >= 0x7f80u)
    return -1;
  float max = qd_bf16_value(peak);
  p->scale = (max > 1e-30f ? max : 1e-30f) / 127.0f;
  float inv = 1.0f / p->scale;
  for (unsigned i = 0; i < WIDTH; i++) {
    float x = qd_bf16_value(src[i]) * inv;
    p->code[i] = (int8_t)(x + (x < 0 ? -0.5f : 0.5f));
  }
  return 0;
}

// New positions must have the same precision in attention as later reads.
static int move_rows(const q4_kv_store *s, uint16_t *const head[HEADS],
                     uint32_t start, uint32_t rows, uint8_t *data, int save) {
  for (uint32_t r = 0; r < rows; r++) {
    for (unsigned h = 0; h < HEADS; h++) {
      uint16_t *x = head[h] + (start + r) * WIDTH;
      if (s->row_bytes == HEADS * WIDTH * sizeof *x) {
        if (save)
          memcpy(data, x, WIDTH * sizeof *x);
        else
          memcpy(x, data, WIDTH * sizeof *x);
        data += WIDTH * sizeof *x;
      } else {
        packed_head *p = (packed_head *)data;
        if (save && pack(p, x))
          return -1;
        for (unsigned i = 0; i < WIDTH; i++)
          x[i] = qd_bf16_bits(p->scale * p->code[i]);
        data += sizeof *p;
      }
    }
  }
  return 0;
}

static int transfer(FILE *file, size_t offset, uint8_t *data, size_t bytes,
                    int save) {
  int fd = fileno(file);
  while (bytes) {
    ssize_t n = save ? pwrite(fd, data, bytes, (off_t)offset)
                     : pread(fd, data, bytes, (off_t)offset);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    bytes -= (size_t)n;
    offset += (size_t)n;
    data += n;
  }
  return 0;
}

// Validate the selector before changing state. 'start' can cut through a
// block: keep the old part when attention reads the incomplete last block.
static int mark_history(uint8_t *need, uint32_t start, uint32_t rows,
                        const uint32_t *picks) {
  uint32_t blocks = (start + BLOCK - 1) / BLOCK;
  memset(need, picks ? 0 : 1, blocks);
  if (!picks)
    return 0;
  for (uint32_t i = 0; i < rows; i++, picks += PICKS) {
    uint32_t end = start + i + 1, full = end / BLOCK;
    for (uint32_t j = 0; j < full && j < PICKS; j++) {
      uint32_t b = picks[j];
      if (b >= full || (j && b <= picks[j - 1]))
        return -1;
      if (b < blocks)
        need[b] = 1;
    }
    if (end % BLOCK && full < blocks)
      need[full] = 1;
  }
  return 0;
}

static int step(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
                const uint32_t *picks, uint16_t *k, uint16_t *v, int append_only) {
  if (!s || layer >= s->layers || !k || !v || !rows ||
      start > s->length[layer] || (uint64_t)start + rows > s->capacity ||
      (!append_only && mark_history(s->need, start, rows, picks)))
    return -1;
  size_t stride = s->capacity * WIDTH;
  uint16_t *head[HEADS] = {k, k + stride, v, v + stride};
  size_t base = (size_t)layer * s->capacity * s->row_bytes;
  for (uint32_t first = start; first < start + rows;) {
    uint32_t n = start + rows - first;
    if (n > BATCH)
      n = BATCH;
    size_t offset = base + (size_t)first * s->row_bytes;
    size_t bytes = n * s->row_bytes;
    uint8_t *data = s->file ? s->scratch : s->backing + offset;
    if (move_rows(s, head, first, n, data, 1) ||
        (s->file && transfer(s->file, offset, data, bytes, 1)))
      return -1;
    s->stats.write_bytes += bytes;
    first += n;
  }
  size_t from = (size_t)layer * s->slots, until = from + s->slots;
  if (s->slots && start < s->length[layer])
    memset(s->tag + from, 0, s->slots * sizeof *s->tag);
  s->length[layer] = start + rows;
  if (append_only)
    return 0;

  // Keep exactly the overlap with the new selection. Only complete
  // historical blocks can be carried across steps.
  size_t block_bytes = BLOCK * s->row_bytes;
  for (size_t i = from; i < until; i++) {
    uint32_t b = s->tag[i] - 1;
    if (b >= start / BLOCK || !s->need[b]) {
      s->tag[i] = 0;
      continue;
    }
    move_rows(s, head, b * BLOCK, BLOCK, s->cache + i * block_bytes, 0);
    s->need[b] = 0;
    s->stats.hits++;
  }

  // Coalesce consecutive misses. Do not overwrite newly appended rows
  // when fetching the old portion of a block.
  uint32_t blocks = (start + BLOCK - 1) / BLOCK;
  size_t slot = from;
  for (uint32_t b = 0; b < blocks;) {
    if (!s->need[b]) {
      b++;
      continue;
    }
    uint32_t first = b;
    while (b < blocks && s->need[b] && b - first < BATCH / BLOCK)
      b++;
    uint32_t pos = first * BLOCK, end = b * BLOCK < start ? b * BLOCK : start;
    size_t offset = base + (size_t)pos * s->row_bytes;
    size_t bytes = (end - pos) * s->row_bytes;
    uint8_t *data = s->file ? s->scratch : s->backing + offset;
    if (s->file && transfer(s->file, offset, data, bytes, 0))
      return -1;
    move_rows(s, head, pos, end - pos, data, 0);
    s->stats.misses += b - first;
    s->stats.read_bytes += bytes;
    for (uint32_t j = first; j < end / BLOCK && slot < until; j++) {
      while (slot < until && s->tag[slot])
        slot++;
      if (slot < until) {
        s->tag[slot] = j + 1;
        memcpy(s->cache + slot * block_bytes, data + (j - first) * block_bytes,
               block_bytes);
        slot++;
      }
    }
  }
  return 0;
}

int q4_kv_step(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
               const uint32_t *picks, uint16_t *k, uint16_t *v) {
  return step(s, layer, start, rows, picks, k, v, 0);
}

int q4_kv_append(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
                 uint16_t *k, uint16_t *v) {
  return step(s, layer, start, rows, NULL, k, v, 1);
}
