// Mistral 5 hybrid checkpoints ("NemoChonk" Nano 95B-A7B Preview) in Mistral's
// consolidated format: params.json, consolidated.safetensors.index.json and
// tekken.json, no config.json (docs/nemochonk.md). Pure C23 plus jansson and
// the safetensors index, no Metal: the planner, quench check and portable
// tests share it with the engine to come.
//
// The reader checks every params.json field against what Quench implements,
// refusing an unknown key or an unsupported value by field, value and reason,
// and checks every tensor's name, dtype and shape against the configuration
// (the hybrid pattern's blocks, MTP head and vision encoder).
#ifndef QUENCH_MISTRAL5_CONFIG_H
#define QUENCH_MISTRAL5_CONFIG_H

#include <stddef.h>
#include <stdint.h>

#include "model_family.h"

typedef struct qd_checkpoint qd_checkpoint;

enum { M5_MAX_SUBLAYERS = 256, M5_MAX_BLOCKS = 128 };
enum { M5_MIXER_GDP = 0, M5_MIXER_ATTENTION = 1 };
enum { M5_FFN_NONE = 0, M5_FFN_DENSE = 1, M5_FFN_MOE = 2 };

// One decoder block: a mixer sublayer (M or *) and at most one FFN sublayer
// (- or E) after it. Checkpoint names use sublayer indices; the dense FFN keeps
// its own index while MoE tensors sit under the mixer's (docs/nemochonk.md).
typedef struct {
  uint8_t mixer, ffn, indexer;
  uint16_t mixer_sublayer, ffn_sublayer; // ffn_sublayer == mixer_sublayer for none
} m5_block;

typedef struct {
  int gguf; // Nano GGUF, indexed by block instead of sublayer
  // Trunk.
  uint32_t dim, sublayers, blocks, vocab, hidden_dim;
  uint32_t heads, kv_heads, head_dim;
  uint64_t max_positions;
  double norm_eps, rope_theta;
  int unembed_fp32;
  // Gated DeltaProduct linear attention.
  uint32_t gdp_heads, gdp_qk_dim, gdp_v_dim, gdp_conv, gdp_householder;
  // Sparse attention indexer (DSA).
  uint32_t index_topk, index_heads, index_head_dim;
  double index_norm_eps;
  int fp8_indexer, fp8_kv_cache;
  // Latent shortcut MoE with one shared expert.
  uint32_t experts, experts_per_token, expert_hidden, expert_latent, shared_experts;
  double routed_scale;
  // Squared ReLU with a tanh clamp, wide residual.
  double tanh_clamp;
  uint32_t residual_streams;
  double write_init_scale, retention_init, max_forget;
  // Block size of the BF16 weights' fp8 fake-quantisation scales.
  uint32_t qscale_block;
  // MTP head (mtp_layers == 0 when params.json has none).
  uint32_t mtp_layers, mtp_depth;
  uint32_t mtp_index_topk, mtp_index_heads, mtp_index_head_dim;
  int mtp_fp8_indexer; // the MTP layer's own indexer key precision
  // Pixtral-style vision encoder (vision == 0 when absent).
  int vision;
  uint32_t v_hidden, v_layers, v_heads, v_intermediate, v_patch, v_image, v_merge, v_channels;
  uint32_t image_token, image_break_token, image_end_token;
  char pattern[M5_MAX_SUBLAYERS + 1];
  int16_t block_of[M5_MAX_SUBLAYERS]; // sublayer -> block
  m5_block block[M5_MAX_BLOCKS];
  uint32_t gdp_blocks, attention_blocks, moe_blocks, dense_blocks, indexer_blocks;
} m5_config;

// Parses and checks a params.json object, or the config.json of an oQ export
// (one with a text_config). 0, or -1 with "params.json: FIELD is VALUE;
// REASON" (or a structural message) in error.
int m5_config_parse(const json_t *params, m5_config *c, char *error, size_t size);
// Reads DIRECTORY/config.json, or params.json without one, and parses it.
int m5_config_load(const char *directory, m5_config *c, char *error, size_t size);

// Byte categories of the stored checkpoint (payload bytes as indexed).
enum {
  M5_BYTES_EXPERTS,      // routed experts (MXFP4 words and scales)
  M5_BYTES_MIXERS,       // GDP and attention mixers, including indexers
  M5_BYTES_VISION,       // vision encoder, merger and adapter
  M5_BYTES_MTP,          // MTP head
  M5_BYTES_EMBED,        // tok_embeddings
  M5_BYTES_HEAD,         // output (unembedding)
  M5_BYTES_SHARED,       // shared experts
  M5_BYTES_OTHER,        // dense FFN, routers, latent projections, norms, logits
  M5_BYTES_COUNT
};
const char *m5_bytes_name(int category);

typedef struct {
  uint64_t bytes[M5_BYTES_COUNT];
  uint64_t total;
  uint32_t tensors;
} m5_manifest;

// Checks every tensor of the checkpoint against the configuration: each
// expected tensor present once with its dtype and shape, nothing else. 0, or
// -1 with the first problem (and a count of the rest).
int m5_check_tensors(const m5_config *c, const qd_checkpoint *checkpoint, m5_manifest *out,
                     char *error, size_t size);

// Every tensor a checkpoint of this configuration holds, by its checkpoint
// name (trunk tensors under the sublayer index the converter writes: a dense
// FFN under its own sublayer, everything else under the block's mixer), with
// its dtype (QD_TYPE_*) and shape: rows x columns, columns 0 for a vector;
// for the 4-D patch convolution, columns is the elements of each row. The
// synthetic test checkpoint and a converter's output list are written from
// it. 0, or -1 when out of memory.
typedef void (*m5_tensor_fn)(void *context, const char *name, uint8_t dtype, uint64_t rows,
                             uint64_t columns);
int m5_expected_tensors(const m5_config *c, m5_tensor_fn fn, void *context);

// A requantised variant: experts and the other large matrices at the given
// effective bits per weight (scales included), vision and the MTP head kept
// or dropped. Norms, convolutions, routers, small projections and logits stay
// as stored; fp8 qscale_weight tensors are dropped (folded in by the converter).
typedef struct {
  double expert_bits, rest_bits; // 0: as stored
  int vision, mtp;               // 1 keep, 0 drop
} m5_requant;

typedef struct {
  uint64_t experts, rest, kept;  // bytes by treatment
  uint64_t vision, mtp;          // of the total, the parts in vision and MTP
  uint64_t total;
} m5_requant_bytes;

// Bytes of a requantised variant from the checkpoint's own tensor list.
int m5_requant_plan(const m5_config *c, const qd_checkpoint *checkpoint, const m5_requant *r,
                    m5_requant_bytes *out, char *error, size_t size);

// Per-position and fixed state of an engine over this configuration
// (docs/nemochonk.md, "C reader, tokenizer and memory plan").
typedef struct {
  uint64_t kv_per_position;      // full-attention K and V, all layers
  uint64_t index_per_position;   // indexer keys, all indexer layers
  uint64_t gdp_state;            // recurrent state and conv tails, all GDP layers
  uint64_t mtp_kv_per_position, mtp_index_per_position;
} m5_state_sizes;
void m5_state(const m5_config *c, int bf16_kv, m5_state_sizes *out);

// A Mistral consolidated checkpoint directory: params.json present and no
// config.json.
int m5_is_consolidated(const char *directory);

// ---- Converted checkpoints (tools/nemochonk_convert.py) -------------------
//
// A folder with quench_nemochonk.json beside params.json (docs/nemochonk.md,
// "Converted checkpoint"): the consolidated names, with every large BF16
// matrix packed as NAME.weight (U32 codes), NAME.scales and NAME.biases (BF16)
// at the bits and group of the metadata's quant map, each MoE layer's routed
// experts as PREFIX.experts.table (U32 [E, 5]), .codes (U32) and .scales
// (BF16), the GDP conv weights joined into attention.conv_w, logits and decay
// vectors widened to F32, the fp8 qscales and the vision encoder dropped.
#define M5_CONVERTED_FORMAT "quench-nemochonk/1"
#define M5_EXPERT_LAYOUT "lsb-stream-u32/g128/bf16-scale-then-bias/record5"
enum { M5_EXPERT_GROUP = 128, M5_EXPERT_RECORD = 5 };

typedef struct {
  char *name;     // packed matrix (checkpoint name without .weight)
  uint32_t bits, group;
  uint64_t rows, columns;
} m5_quant;

//
// The same calls read an oQ export of the model (config.json, MLX names;
// docs/nemochonk.md, "MLX files") through the converted names. There m5_quant
// also lists matrices left in BF16, with bits 0, and the experts are MXFP4.
typedef struct {
  int mlx;          // an oQ export
  int mtp;          // holds an MTP head this reader knows
  char mtp_problem[256]; // why an export's head is not read
  m5_quant *quant;  // sorted by name
  uint32_t quant_count;
} m5_converted;

// DIRECTORY holds quench_nemochonk.json.
int m5_is_converted(const char *directory);
// A NemoChonk checkpoint the engine runs as stored: a converted one, or one
// with a config.json.
int m5_is_packed(const char *directory);

// Where an oQ export keeps a tensor or module of the converted checkpoint:
// its name, and for a part of a matrix that several share, the part's first
// row and the matrix's rows (0: not shared).
typedef struct {
  char name[160];
  uint32_t row, rows;
} m5_place;
// 0, or -1 for a name the export does not have.
int m5_mlx_name(const m5_config *c, const char *name, m5_place *out);

// Reads DIRECTORY/quench_nemochonk.json and checks it against c: the format,
// the expert layout, the dimensions and blocks it records, that vision is
// absent, and the quant map (bits 4 or 8 with groups of 64, which the kernels
// take). For an oQ export it reads config.json's quantization instead, and
// the tensor names say which matrices without an entry are quantized. 0, or
// -1 with a message.
int m5_converted_load(const char *directory, const m5_config *c, const qd_checkpoint *checkpoint,
                      m5_converted *out, char *error, size_t size);
void m5_converted_free(m5_converted *v);
// The packed matrix NAME (without .weight), or NULL.
const m5_quant *m5_converted_matrix(const m5_converted *v, const char *name);
// Checks every tensor of a converted checkpoint (as m5_check_tensors does for
// the consolidated one), and each expert table against the widths in its first
// column: the records ncm_expert_table would build, and the code and scale
// buffers' lengths. Reads the tables (10 KiB a layer). 0, or -1 with the first
// problem.
int m5_check_converted(const m5_config *c, const m5_converted *v,
                       const qd_checkpoint *checkpoint, m5_manifest *out, char *error,
                       size_t size);
// Code words and scale values of one expert at bits (up and down together).
uint64_t m5_expert_words(const m5_config *c, uint32_t bits);
uint64_t m5_expert_values(const m5_config *c);

#endif
