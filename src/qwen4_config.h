// Qwen4 config.json checks that need no GPU (src/qwen4_config.c), and the one
// architecture shape this build's graph builder and Metal kernels implement.
// docs/qwen4-dimensions.md traces every value to the code that fixes it.
#ifndef QUENCH_QWEN4_CONFIG_H
#define QUENCH_QWEN4_CONFIG_H
#include <stddef.h>
#include <stdint.h>

// Compile-time dimensions. Each is written into kernel bodies, thread-group
// shapes or the graph's topology, so a checkpoint must declare exactly these
// (or omit them); the layer count and the order of layer kinds are the only
// sizes read from config.json at run time.
enum {
  Q4_HIDDEN = 2048,               // hidden_size
  Q4_HC_COUNT = 4,                // hc_count: residual streams
  Q4_HC_LOWRANK = 256,            // hc_lowrank
  Q4_HEADS = 16,                  // num_attention_heads
  Q4_KV_HEADS = 2,                // num_key_value_heads
  Q4_HEAD_DIM = 256,              // head_dim
  Q4_LINEAR_CONV_KERNEL = 4,      // linear_conv_kernel_dim
  Q4_LINEAR_KEY_HEADS = 16,       // linear_num_key_heads
  Q4_LINEAR_KEY_HEAD_DIM = 128,   // linear_key_head_dim
  Q4_LINEAR_VALUE_HEADS = 32,     // linear_num_value_heads
  Q4_LINEAR_VALUE_HEAD_DIM = 128, // linear_value_head_dim
  Q4_INDEXER_BUDGET = 2048,       // indexer_budget
  Q4_INDEXER_RATIO = 4,           // indexer_compress_ratio
  Q4_INDEXER_HEADS = 4,           // indexer_n_heads
  Q4_INDEXER_KV_HEADS = 1,        // indexer_kv_heads
  Q4_INDEXER_HEAD_DIM = 128,      // indexer_head_dim
  Q4_EXPERTS = 256,               // num_experts
  Q4_TOP_EXPERTS = 8,             // num_experts_per_tok
  Q4_EXPERT_WIDTH = 512,          // moe_intermediate_size
  Q4_SHARED_EXPERT_WIDTH = 512,   // shared_expert_intermediate_size
  Q4_PLE_CONV_KERNEL = 4,         // ple_conv_kernel_size
  Q4_PLE_LAYER = 1,               // ple_layer_ids [2]: the block runs before layer 1
  Q4_PLE_EMBED = 2048,            // ple_embed_dim
  Q4_PLE_NGRAM = 3,               // ngram_size
  Q4_PLE_HEADS_PER_NGRAM = 8,     // heads_per_ngram
  Q4_VOCAB_IDS = 248320,          // vocab_size

  // Derived widths.
  Q4_STREAMS = Q4_HC_COUNT * Q4_HIDDEN, // one residual row: 8192 BF16 values
  Q4_DELTA_KEYS = Q4_LINEAR_KEY_HEADS * Q4_LINEAR_KEY_HEAD_DIM,       // 2048
  Q4_DELTA_VALUES = Q4_LINEAR_VALUE_HEADS * Q4_LINEAR_VALUE_HEAD_DIM, // 4096
  Q4_DELTA_QKV = 2 * Q4_DELTA_KEYS + Q4_DELTA_VALUES, // in_proj_qkv and its convolution: 8192
  // Per linear layer and bank: the convolution's prior rows (BF16 values) and
  // the recurrent state (FP32 values).
  Q4_DELTA_CONV_STATE = (Q4_LINEAR_CONV_KERNEL - 1) * Q4_DELTA_QKV,
  Q4_DELTA_RECURRENT_STATE =
      Q4_LINEAR_VALUE_HEADS * Q4_LINEAR_KEY_HEAD_DIM * Q4_LINEAR_VALUE_HEAD_DIM,
  Q4_ATTENTION_WIDTH = Q4_HEADS * Q4_HEAD_DIM, // 4096; q_proj adds as many gate columns
  Q4_KV_WIDTH = Q4_KV_HEADS * Q4_HEAD_DIM,     // 512 BF16 values per cached position
  // ple_conv dilates its taps by 3 (config.json has no field for it), so the
  // PLE keeps 9 prior rows (BF16 values).
  Q4_PLE_CONV_DILATION = 3,
  Q4_PLE_CONV_STATE = (Q4_PLE_CONV_KERNEL - 1) * Q4_PLE_CONV_DILATION * Q4_STREAMS,

  // The layer count is free between these. The upper bound is the tightest of
  // the fixed tables a larger model would outgrow first: the graph builder's
  // binding table (4,095 names; about 73 per layer), then its 64-layer arrays
  // and the DFlash2 tap mask, then the decode loop's op buffer
  // (QD_MAX_OPS). tests/qwen4_graph_test.c builds the largest model against
  // all of them.
  Q4_MIN_LAYERS = 2,
  Q4_MAX_LAYERS = 48,
};

_Static_assert(Q4_STREAMS == 8192 && Q4_DELTA_QKV == 8192 && Q4_DELTA_VALUES == 4096 &&
                   Q4_DELTA_CONV_STATE == 3 * 8192 &&
                   Q4_DELTA_RECURRENT_STATE == 32 * 128 * 128 &&
                   Q4_ATTENTION_WIDTH == 4096 && Q4_KV_WIDTH == 512 &&
                   Q4_PLE_CONV_STATE == 9 * 8192,
               "the Qwen4 kernels are written for these widths");

// EXL3 PLE rows store one FP16 scale, then 128 symbols of 1 to 8 bits.
static inline uint32_t q4_exl3_ple_bits(uint64_t bytes) {
  return bytes >= 18 && bytes <= 130 && bytes % 16 == 2 ? (uint32_t)(bytes / 16) : 0;
}

// What config.json leaves open, after every other setting matched the build.
typedef struct {
  uint32_t layers;                    // 2 to Q4_MAX_LAYERS
  uint32_t linear_layers, attention_layers; // each at least 1
  uint32_t ple_layer;                 // Q4_PLE_LAYER
  uint8_t kinds[Q4_MAX_LAYERS];       // QD_LINEAR or QD_ATTENTION per layer
} qwen4_config;

struct json_t;

// Checks a parsed config.json (the text model's settings may sit under
// "text_config") and fills c. Returns -1 with "unsupported Qwen4
// configuration: <field> ..." naming the first setting this build does not
// implement, its value and what fixes it.
int qwen4_config_parse(const struct json_t *root, qwen4_config *c, char *error,
                       size_t size);
// The same for <directory>/config.json. The engine (src/engine.c) and the
// memory planner (src/plan_qwen4.c) both open a checkpoint through this, so
// they give the same verdict.
int qwen4_config_read(const char *directory, qwen4_config *c, char *error, size_t size);
// A DFlash2 draft captures the trunk's residual at the entry of each of its
// tap layers; -1 with a message when the trunk has no such layer.
int qwen4_config_taps(uint32_t layers, const uint32_t *taps, uint32_t count,
                      char *error, size_t size);

#endif
