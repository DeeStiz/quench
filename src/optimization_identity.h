// Structural qualification for the Qwen4 fused rows-mtp path.
#ifndef QUENCH_OPTIMIZATION_IDENTITY_H
#define QUENCH_OPTIMIZATION_IDENTITY_H

#include "checkpoint.h"
#include "program_path.h"
#include "qwen4_config.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// A NULL library means the default stages.metallib beside the executable.
// Symlinks and alternate spellings of that same file are equivalent.
static inline int qd_optimization_stock_library(const char *library) {
  struct stat stock, supplied;
  char path[PATH_MAX];
  return !qd_beside_program("stages.metallib", path, sizeof path) &&
         !stat(path, &stock) && S_ISREG(stock.st_mode) && stock.st_size > 0 &&
         (!library || (!stat(library, &supplied) && stock.st_dev == supplied.st_dev &&
                       stock.st_ino == supplied.st_ino));
}

// Check the routed down projections that use the parallel kernel. The
// safetensors indexer has already checked tensor ranges and shapes against
// each shard's payload. The engine's binder checks the rest of the graph.
static inline int qd_optimization_layout(const qwen4_config *config,
                                          const qd_checkpoint *checkpoint) {
  // The measured graph has 40 trunk layers (30 recurrent and 10 attention)
  // and one MTP block, all with 4-bit group-64 routed down projections.
  if (!checkpoint || config->layers != 40 || config->linear_layers != 30 ||
      !qd_checkpoint_payload(checkpoint, QD_MTP))
    return 0;
  static const char trunk[] = "language_model.model.layers.";
  static const char head[] = "mtp.layers.0.";
  static const char down[] = "mlp.switch_mlp.down_proj.";
  static const struct {
    const char *suffix;
    uint32_t dtype, bytes_per_output;
  } parts[] = {
      {"weight", QD_TYPE_U32, Q4_EXPERT_WIDTH / 2},
      {"scales", QD_TYPE_BF16, Q4_EXPERT_WIDTH / 64 * 2},
      {"biases", QD_TYPE_BF16, Q4_EXPERT_WIDTH / 64 * 2},
  };
  uint64_t masks[sizeof parts / sizeof *parts] = {0};
  int has_head = 0;
  for (uint32_t i = 0, count = qd_checkpoint_count(checkpoint); i < count; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    const char *name = t->name;
    if (t->component == QD_MTP && !strcmp(name, "mtp.fc_hidden.weight")) {
      has_head = t->rank == 2 && t->rows == Q4_HIDDEN;
      continue;
    }
    unsigned long layer;
    if (t->component == QD_MTP && !strncmp(name, head, sizeof head - 1)) {
      layer = config->layers;
      name += sizeof head - 1;
    } else if (t->component == QD_BACKBONE && !strncmp(name, trunk, sizeof trunk - 1)) {
      const char *index = name + sizeof trunk - 1;
      char *end;
      if (*index < '0' || *index > '9' ||
          (*index == '0' && index[1] >= '0' && index[1] <= '9'))
        continue;
      layer = strtoul(index, &end, 10);
      if (layer >= config->layers || *end != '.')
        continue;
      name = end + 1;
    } else {
      continue;
    }
    if (t->rank != 3 || t->rows != Q4_EXPERTS || t->columns != Q4_HIDDEN ||
        strncmp(name, down, sizeof down - 1))
      continue;
    const char *suffix = name + sizeof down - 1;
    for (unsigned p = 0; p < sizeof parts / sizeof *parts; ++p) {
      if (!strcmp(suffix, parts[p].suffix) && t->dtype == parts[p].dtype &&
          t->bytes == (uint64_t)Q4_EXPERTS * Q4_HIDDEN * parts[p].bytes_per_output)
        masks[p] |= (uint64_t)1 << layer;
    }
  }
  uint64_t all = ((uint64_t)1 << (config->layers + 1)) - 1;
  return has_head && masks[0] == all && masks[1] == all && masks[2] == all;
}

static inline int qd_optimization_qualified(const char *directory,
                                             const char *library) {
  qwen4_config config;
  if (!directory || !qd_optimization_stock_library(library) ||
      qwen4_config_read(directory, &config, NULL, 0))
    return 0;
  qd_checkpoint *checkpoint = qd_checkpoint_open(directory, NULL, 0);
  int compatible = qd_optimization_layout(&config, checkpoint);
  qd_checkpoint_close(checkpoint);
  return compatible;
}

#endif
