// Family-agnostic SSD expert map and runtime slot loader over src/expert_store.h.
// Maps standard 3-matrix (gate, up, down) and 2-matrix (fc1, fc2) routed expert
// banks in MLX affine, MXFP4 or GGML packed checkpoints without touching Metal,
// so the adapters and memory planners share one layout (docs/ssd-experts.md).
#ifndef QUENCH_MOE_EXPERTS_H
#define QUENCH_MOE_EXPERTS_H

#include "checkpoint.h"
#include "expert_layer.h"
#include "expert_store.h"

#include <stddef.h>
#include <stdint.h>

typedef enum {
  QD_MOE_MLX_3,   // gate/up/down x (weight, scales, biases) = 9 parts
  QD_MOE_MXFP4_3, // gate/up/down x (weight, scales, bias) = 9 parts
  QD_MOE_GGML_3,  // gate/up/down x weight (in-place packed GGML) = 3 parts
  QD_MOE_MLX_2,   // fc1/fc2 x (weight, scales, biases) = 6 parts
  QD_MOE_GGML_2,  // up/down x weight (in-place packed GGML) = 2 parts
} qd_moe_kind;

typedef struct {
  qd_moe_kind kind;
  uint32_t layers;          // MoE layers to page
  uint32_t experts;         // routed experts per MoE layer
  const char *prefix;       // e.g. "model.layers." or "language_model.model.layers."
  const char *bank;              // e.g. "mlp.switch_mlp", "mlp.experts", "mixer.switch_mlp"
  const uint32_t *layer_id;      // checkpoint layer index for each MoE layer (NULL: 0..layers-1)
  const uint32_t *layer_experts; // optional per-layer expert counts (<= experts; NULL: uniform)
  // Optional per-layer intermediate widths for consumers whose kernels accept a
  // padded max-width slot stride (Nemotron-H Bolt). NULL requires uniform
  // per-expert byte size across all layers.
  const uint32_t *layer_inter;
} qd_moe_spec;

typedef struct {
  qd_moe_kind kind;
  qd_expert_files files;
  uint32_t *layer_id; // [layers] checkpoint layer index
  const char **path;  // [layers * parts]
  uint64_t *offset;   // [layers * experts * parts]
  uint8_t *size;      // [layers * experts]
  uint64_t *layer_bytes; // optional [layers * parts]
} qd_moe_map;

// Map every MoE layer's routed expert tensors from checkpoint into m->files.
// Returns 0, or -1 with a message when a tensor is missing or has an
// unsupported or non-uniform stride.
int qd_moe_map_open(const qd_checkpoint *checkpoint, const qd_moe_spec *spec, qd_moe_map *m,
                    char *error, size_t size);
void qd_moe_map_free(qd_moe_map *m);

// Bind the store's pool buffers for MoE layer `moe_layer` into a 3-matrix
// qd_expert_layer (gate, up, down). The caller keeps bits/group as validated.
void qd_moe_bind_layer(const qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                       qd_expert_layer *x);
// Bind the store's pool buffers for a 2-matrix ReLU^2 MoE layer (fc1, fc2).
void qd_moe_bind_2(const qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                   qd_matrix *fc1, qd_matrix *fc2);

// Load the experts in ids[0..count-1] for a step/verify pass, wait for SSD
// reads, and rewrite ids[i] in place to each expert's pool slot index.
int qd_moe_load_step(qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                     uint32_t *ids, uint32_t count, char *error, size_t size);

// Load the experts referenced by expert_plan's runs[0..n] for a prompt chunk,
// wait for SSD reads, and rewrite owner[tile] in place to each expert's pool
// slot index. max_runs is qd_expert_runs(rows * top_k, experts).
int qd_moe_load_chunk(qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                      uint32_t *owner, const uint32_t *runs, uint32_t max_runs, char *error,
                      size_t size);

// Whether tensor `name` belongs to a routed expert bank that SSD paging owns
// (so resident binding skips it).
int qd_moe_is_expert_tensor(const char *name);

#endif
