// Nemotron-H (NemotronHForCausalLM, model_type nemotron_h) configuration and
// checkpoint manifest, shared by the Metal adapter (src/nemotron_h.c) and the
// CPU-only manifest check (tests/nemotron_h_manifest_cli.c). Neither function
// here touches Metal or maps tensor payloads: the manifest reads only
// model.safetensors.index.json and each shard's header.
#ifndef QUENCH_NEMOTRON_H_H
#define QUENCH_NEMOTRON_H_H

#include <stddef.h>
#include <stdint.h>

enum {
  NH_MAX_LAYERS = 128,
  NH_MAX_EOS = 8,
  NH_MAX_TOPK = 32,
  NH_MAX_EXPERTS = 512,
};

typedef struct {
  uint32_t hidden, layers, vocab;
  // Attention ('*' layers): GQA without position encoding.
  uint32_t n_heads, n_kv, head_dim;
  // Mamba2 ('M' layers).
  uint32_t m_heads, m_head_dim, m_groups, m_state, conv_kernel;
  float dt_lo, dt_hi; // time_step_limit, (0, inf) when absent
  // MoE ('E' layers): sigmoid router with selection-only correction bias,
  // ReLU^2 routed experts (optionally through moe_latent) plus one shared
  // ReLU^2 expert. Per-layer arrays support heterogeneous Puzzle models (Bolt).
  uint32_t n_experts, top_k, moe_inter, shared_inter, moe_latent;
  uint32_t layer_experts[NH_MAX_LAYERS];
  uint32_t layer_top_k[NH_MAX_LAYERS];
  uint32_t layer_moe_inter[NH_MAX_LAYERS];
  int norm_topk;
  float route_scale;
  float eps;
  uint32_t group_size, bits; // MLX affine quantization (0 on GGUF)
  int gguf;                  // packed GGML checkpoint (nemotron_h_moe)
  int prefixed;              // language_model. wrapper (nemotron_h_omni)
  uint32_t eos[NH_MAX_EOS], eos_count;
  uint32_t mtp_layers; // num_nextn_predict_layers as declared (may be absent
                       // from the tensors)
  char kind[NH_MAX_LAYERS]; // 'M', '*' or 'E' per layer
  uint32_t n_mamba, n_attn, n_moe;
} nh_config;

static inline uint32_t nh_moe_in(const nh_config *c) {
  return c->moe_latent ? c->moe_latent : c->hidden;
}
static inline uint32_t nh_layer_experts(const nh_config *c, uint32_t l) {
  return c->layer_experts[l] ? c->layer_experts[l] : c->n_experts;
}
static inline uint32_t nh_layer_top_k(const nh_config *c, uint32_t l) {
  return c->layer_top_k[l] ? c->layer_top_k[l] : c->top_k;
}
static inline uint32_t nh_layer_moe_inter(const nh_config *c, uint32_t l) {
  return c->layer_moe_inter[l] ? c->layer_moe_inter[l] : c->moe_inter;
}

static inline uint32_t nh_d_inner(const nh_config *c) {
  return c->m_heads * c->m_head_dim;
}
static inline uint32_t nh_conv_dim(const nh_config *c) {
  return nh_d_inner(c) + 2u * c->m_groups * c->m_state;
}
// in_proj rows: gate (d_inner), conv input (conv_dim), dt (m_heads).
static inline uint32_t nh_in_proj(const nh_config *c) {
  return nh_d_inner(c) + nh_conv_dim(c) + c->m_heads;
}

// Read <directory>/config.json and check that the adapter's kernels support
// it. Returns 0, or -1 with a message in error.
int nh_config_load(const char *directory, nh_config *c, char *error,
                   size_t error_size);

typedef struct {
  uint32_t tensors;  // tensors in the index
  uint32_t matched;  // backbone tensors the adapter binds (all of them)
  uint32_t mtp;      // mtp.* tensors present (not bound)
  uint64_t backbone_bytes;
} nh_manifest;

// Check every tensor the adapter binds against the safetensors headers:
// name, leading dimension and byte size; and that no other backbone tensor
// exists. Returns 0, or -1 with the first mismatch in error.
int nh_manifest_check(const char *directory, const nh_config *c,
                      nh_manifest *m, char *error, size_t error_size);

#endif
