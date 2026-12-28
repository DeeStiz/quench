// Qwen3.5 hybrid language model (Qwen3_5ForConditionalGeneration /
// Qwen3_5ForCausalLM, model_type qwen3_5 / qwen3_5_text): GatedDeltaNet and
// gated GQA attention blocks, dense or routed SiLU-GLU layers, with the
// optional ACE-Music loop sidecar (loop/config.json, loop/weights.safetensors,
// loop/initial_state.safetensors).
//
// The configuration and manifest functions here are CPU only: they read
// config.json and safetensors headers (8-byte length + JSON), never tensor
// payloads, and never touch Metal. src/qwen35.c is the Metal adapter
// (QD_ARCH_QWEN35) built on src/layer_ops.{h,metal}.
#ifndef QUENCH_QWEN35_H
#define QUENCH_QWEN35_H

#include <stddef.h>
#include <stdint.h>

struct qd_checkpoint;

// EXL3 weight selection and conversions shared with the memory planner.
int q35_exl3_keep(const char *name);
int q35_exl3_convert(const char *name, uint32_t rank, uint32_t dtype);

enum {
  Q35_MAX_LAYERS = 128,
  QD_MAX_VISITS = 512,
  Q35_MAX_EOS = 8,
  Q35_MAX_FILES = 64,
  Q35_MAX_DIMS = 5, // includes the ignored vision patch convolution
};

typedef struct {
  uint32_t quant_group; // group of MLX affine matrices
  int exl3; // EXL3 projections, with plain F16 or BF16 matrices
  int gguf; // packed GGML matrices, with small projections in BF16 or MLX affine
  uint32_t hidden, layers, vocab, inter;
  // Gated GQA attention ('A' layers): q_proj holds query and gate per head.
  uint32_t n_heads, n_kv, head_dim, rot_dims;
  float rope_theta;
  // GatedDeltaNet ('L' layers).
  uint32_t k_heads, v_heads, k_dim, v_dim, conv_kernel;
  // Value heads that share a key head are apart, all first ones before all second
  // ones, as llama.cpp's converter stores them. Else they are next to each other.
  int tiled_heads;
  float eps;
  int tied; // lm head = embed_tokens
  uint32_t eos[Q35_MAX_EOS], eos_count;
  char kind[Q35_MAX_LAYERS]; // 'L' (linear_attention) or 'A' (full_attention)
  uint32_t n_linear, n_attn;
  // With routed experts, inter is the shared expert's width.
  uint32_t experts, top_k, moe_inter;
  int qwen3_next; // model_type qwen3_next (interleaved fused GDN projections)
} q35_config;

static inline uint32_t q35_key_dim(const q35_config *c) {
  return c->k_heads * c->k_dim;
}
static inline uint32_t q35_value_dim(const q35_config *c) {
  return c->v_heads * c->v_dim;
}
// Depthwise convolution channels: q, k and v.
static inline uint32_t q35_conv_dim(const q35_config *c) {
  return 2u * q35_key_dim(c) + q35_value_dim(c);
}
// Bytes of one cached key or value row of one KV head: BF16, or an NVFP4
// row (D / 2 code bytes and D / 16 FP16 scales, src/nvfp4.h).
static inline uint32_t q35_kv_row_bytes(const q35_config *c, int nvfp4) {
  return nvfp4 ? c->head_dim / 2u + c->head_dim / 8u : c->head_dim * 2u;
}

// Read <directory>/config.json (top level or text_config) and check that the
// kernels support it. Returns 0, or -1 with a message in error.
int q35_config_load(const char *directory, q35_config *c, char *error,
                    size_t error_size);

// Shared loop schedule: physical layers [0, a) run once, [a, a + b) (the
// core) run `depth` times, [a + b, layers) once. Each visit keeps its own
// cache and recurrent state and shares the physical layer's weights. Before
// the core's first layer on every ACE visit (see docs/ace-music.md):
//   step = softplus(dt_bias); scale = bf16(step);
//   decay = bf16(exp(-step * exp(log_a)))
//   first visit: write = bf16(bf16(h @ P^T) * scale); state = initial[pos]
//   later:       state = h
//   retained = bf16(state * decay)
//   orthoinj:    retained = bf16(retained - <retained, write> /
//                                 (<write, write> + eps) * write)  (F32)
//   h = bf16(retained + write)
typedef struct {
  int present;
  uint32_t layout[3];
  uint32_t depth, default_depth;
  int loopres; // Sabi 1.5: two passes with learned depth attention
  int ortho;  // injection "orthoinj"; else additive
  float eps;  // ortho_eps
  uint32_t initial_rows; // rows of loop/initial_state.safetensors (0: absent)
} q35_loop;

// Detect ACE loop/ or Sabi loopres_adapter/. Depth 0 uses the checkpoint
// default. ACE accepts overrides 1..3, Sabi requires depth 2.
int q35_loop_load(const char *directory, uint32_t depth, q35_loop *l,
                  char *error, size_t error_size);

// Logical layer order: visits[i] is the physical layer of logical layer i.
// Returns the visit count (layers without a loop).
uint32_t q35_visits(const q35_config *c, const q35_loop *l, uint16_t *visits);
// The logical layer that enters the core on visit v (v < depth), or
// UINT32_MAX without a loop.
uint32_t q35_core_entry(const q35_loop *l, uint32_t v);

// One tensor of the checkpoint (headers only).
typedef struct {
  char name[160];
  uint32_t file;   // index into q35_manifest.files
  uint64_t offset; // absolute file offset of the payload
  uint64_t bytes;
  uint32_t dims, shape[Q35_MAX_DIMS];
  char dtype[8];
  // Matrices only: the width and group size of MLX affine codes, or the packed
  // type of a GGUF file (QD_TYPE_GGML and up), whose scales are in the matrix itself.
  uint32_t bits, group, scale_index, bias_index;
  int role; // nonzero once the manifest bound it
} q35_tensor;

typedef struct {
  char files[Q35_MAX_FILES][256]; // paths relative to the model directory
  uint32_t file_count;
  q35_tensor *tensors;
  uint32_t count;
  uint32_t bound;        // tensors the adapter binds
  uint32_t skipped;      // vision tower / MTP tensors present, not bound
  uint64_t bound_bytes;
  char prefix[64];  // model tensor prefix, e.g. "model.language_model."
  char head[64]; // logical head name when separate, empty for tied embeddings
  int offset_norms; // HF layout (conv1d [C, 1, K]): the input, post-attention,
                    // final, q and k norms scale by bf16(1 + w), as mlx_lm's
                    // sanitize makes them
  int fused_qkvz, fused_ba; // Qwen3-Next fused linear_attn.in_proj_{qkvz,ba}
  struct qd_checkpoint *checkpoint; // GGUF and EXL3 use the shared binder
} q35_manifest;

// Read every safetensors header (model.safetensors.index.json and its shards,
// or a single model.safetensors, or else the folder's GGUF model) and, with a
// loop, loop/weights.safetensors and loop/initial_state.safetensors. Check every tensor the adapter binds by
// name, dtype and shape, and fail on any unknown tensor (vision tower and MTP
// tensors are counted in skipped). Returns 0, or -1 with the first mismatch.
int q35_manifest_check(const char *directory, const q35_config *c,
                       const q35_loop *l, q35_manifest *m, char *error,
                       size_t error_size);
void q35_manifest_free(q35_manifest *m);
// The tensor named name (with the prefix for model tensors), or NULL.
const q35_tensor *q35_manifest_find(const q35_manifest *m, const char *name);

// Generic safetensors header reader (CPU, headers only): calls visit for each
// tensor of one file. Returns 0, or -1 with a message in error.
typedef int (*q35_header_visit)(void *context, const char *name,
                                const char *dtype, uint32_t dims,
                                const uint64_t *shape, uint64_t offset,
                                uint64_t bytes);
int q35_read_header(const char *path, q35_header_visit visit, void *context,
                    char *error, size_t error_size);

#endif
