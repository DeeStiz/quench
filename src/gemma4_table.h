// The table of per-layer inputs in Gemma 4 E2B and E4B: one packed row per
// token with 256 values for every layer. It is more than a third of an E2B
// file and a step reads one row per token, so it stays mapped from the file
// and out of Metal. A step copies its rows, still packed, into buffers that
// the embedding kernel unpacks.
#ifndef QUENCH_GEMMA4_TABLE_H
#define QUENCH_GEMMA4_TABLE_H

#include "checkpoint.h"
#include "gemma4_config.h"

#include <stddef.h>
#include <stdint.h>

enum { GEMMA4_TABLE_PARTS = 3 }; // codes, scales, biases

typedef struct {
  const uint8_t *data[GEMMA4_TABLE_PARTS];
  size_t stride[GEMMA4_TABLE_PARTS];
  void *map[GEMMA4_TABLE_PARTS];
  size_t mapped[GEMMA4_TABLE_PARTS];
  uint32_t rows;
} gemma4_table;

// Bytes of a packed row in each part. Zero without per-layer inputs, and for the
// scales and biases of ggml's types, which keep them between the codes.
void gemma4_table_strides(const gemma4_config *c, size_t stride[GEMMA4_TABLE_PARTS]);
// Map the table of a checkpoint that gemma4_validate_checkpoint accepted.
int gemma4_table_open(gemma4_table *t, const gemma4_config *c, const qd_checkpoint *ck,
                      char *error, size_t size);
void gemma4_table_close(gemma4_table *t);
// Copy the rows of count tokens to the start of the three buffers. UINT32_MAX is
// a row of an image (qv_overlay), which has the padding token's inputs.
int gemma4_table_copy(const gemma4_table *t, const uint32_t *ids, uint32_t count,
                      uint8_t *const out[GEMMA4_TABLE_PARTS]);

#endif
