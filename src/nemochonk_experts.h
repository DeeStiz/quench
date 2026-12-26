// Where NemoChonk's routed experts are in a checkpoint's files, for reading them
// one at a time (src/expert_store.h, docs/ssd-experts.md). Metal-free: the
// planner sizes the same layout.
#ifndef QUENCH_NEMOCHONK_EXPERTS_H
#define QUENCH_NEMOCHONK_EXPERTS_H

#include "checkpoint.h"
#include "expert_store.h"
#include "mistral5_config.h"

typedef struct {
  qd_expert_files files;           // a layer per MoE block, in order
  uint32_t block[M5_MAX_BLOCKS];   // of each layer
  int32_t layer[M5_MAX_BLOCKS];    // of each block, or -1
  // Owned; files points to them.
  const char **path;
  uint64_t *offset;
  uint8_t *size;
  // GGUF packs all experts of a given layer and direction alike. A pool
  // has one common slot stride per direction, even when layer formats differ.
  uint64_t layer_bytes[M5_MAX_BLOCKS * 2];
  uint8_t ggml[M5_MAX_BLOCKS][2];
} nk_expert_map;

// Reads the expert tables of a converted checkpoint, whose experts have 2, 3 or
// 4 bits (size classes 0 to 2; parts: codes, then scales). An MLX file's MXFP4
// experts have one size (parts: codes and exponents of up, then of down).
// GGUF experts have two parts, up and down, with inline quantization scales.
// v has passed m5_check_converted. 0, or -1 with a message.
int nk_expert_map_open(const m5_config *c, const m5_converted *v, const qd_checkpoint *checkpoint,
                       nk_expert_map *out, char *error, size_t size);
void nk_expert_map_free(nk_expert_map *m);

// The tensors to load when the experts are read one at a time (nk_resident
// without them).
int nk_resident_split(const char *name);

#endif
