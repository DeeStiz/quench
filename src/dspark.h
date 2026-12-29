// Reusable DSpark block-diffusion + Markov RNN speculative drafter
// (config.json `mtp_config` + standalone BF16 `mtp.safetensors`, or for a GGUF
// model companions/dspark-*.gguf, see dspark_gguf.h).
//
// Designed as an adapter-agnostic backend component: any model adapter that
// captures target hidden taps and supplies a Q4 affine lm_head, or the ops of
// another one, can run DSpark
// block-8 drafting, NVFP4/BF16 context KV caching, exact rejection sampling,
// and snapshot/park state persistence with zero model-specific code here.
#ifndef QUENCH_DSPARK_H
#define QUENCH_DSPARK_H
#include <stddef.h>
#include <stdint.h>

#include "decode_graph.h"

typedef struct qd_dspark qd_dspark;

enum {
  QD_DSPARK_MAX_LAYERS = 8,
  QD_DSPARK_MAX_TAPS = 4,
  QD_DSPARK_MAX_BLOCK = 8,
  QD_DSPARK_MAX_SLOTS = 7,
  QD_DSPARK_TOPK = 64,
};

typedef struct {
  uint32_t w, s, b;     // target lm_head Q4 affine g=64 buffers
  uint32_t k, vocab;    // k = hidden_size, vocab = unpadded_vocab_size
  float logit_cap;      // final_logit_softcapping (0 = none)
  uint32_t last_tap;    // highest target state the adapter captures (inclusive)
  // A head that isn't MLX's Q4: appends the ops for y[rows, vocab] = x W^T, BF16
  // and without the softcap. Nonzero when they don't fit in max.
  int (*logits)(void *context, uint32_t x, uint32_t rows, uint32_t y, qd_op *ops,
                uint32_t *count, uint32_t max);
  void *context;
} qd_dspark_lm;

typedef struct {
  uint32_t max_rows;   // max prefill/verify chunk rows for taps & ctx buffers
  uint32_t capacity;   // max global context capacity (positions)
  int kv_cache_q4;     // 1 = NVFP4 global KV (3.2x smaller), 0 = BF16
  uint32_t dummy;      // shared dummy buffer handle
  uint32_t vocab_seen; // zeroed seen bitset for vocab_topk_pass1 (unused when apply_seen=0)
} qd_dspark_init;

typedef struct {
  float temperature, top_p, min_p;
  uint32_t top_k;
  float uniforms[QD_DSPARK_MAX_SLOTS];
} qd_dspark_sample;

// What mtp_config fixes (src/dspark_check.c, no GPU).
typedef struct {
  uint32_t hidden, inter, num_layers, n_heads, n_kv, head_dim;
  uint32_t vocab_size, unpadded_vocab, block_size, rank, window;
  uint32_t num_taps, tap_ids[QD_DSPARK_MAX_TAPS];
  uint8_t is_local[QD_DSPARK_MAX_LAYERS];
  float eps, rope_theta;
} qd_dspark_config;

struct json_t;
// 1 when root has no mtp_config, 0 when supported, -1 with error otherwise.
int qd_dspark_decode_config(const struct json_t *root, qd_dspark_config *ds,
                            const qd_dspark_lm *lm, char *error, size_t size);
// 0 when the kernels support these sizes, else -1.
int qd_dspark_config_supported(const qd_dspark_config *ds);
int qd_dspark_layout(const qd_dspark_config *ds, const char *name, const struct json_t *tensor);
// The loader's checks without the GPU: 1 when the sidecar or mtp_config (or a
// GGUF model's companion) is absent, 0 when qd_dspark_open would accept it, -1 with error otherwise.
int qd_dspark_check(const char *directory, const qd_dspark_lm *lm, char *error, size_t size);

// Open DSpark sidecar (`mtp.safetensors` + `mtp_config` in `config.json`, or a
// GGUF model's `companions/dspark-*.gguf`).
// Returns NULL with error[0] == 0 if these are absent.
// Returns NULL with error[0] != 0 if present but invalid or GPU fold fails.
qd_dspark *qd_dspark_open(const char *directory, const qd_dspark_lm *lm,
                          const qd_dspark_init *init, char *error,
                          size_t error_size);
void qd_dspark_free(qd_dspark *ds);

uint32_t qd_dspark_block_size(const qd_dspark *ds);
uint32_t qd_dspark_num_taps(const qd_dspark *ds);
const uint32_t *qd_dspark_tap_ids(const qd_dspark *ds);
uint32_t qd_dspark_window(const qd_dspark *ds);

uint32_t qd_dspark_taps_buf(const qd_dspark *ds);
uint32_t qd_dspark_draft_ids_buf(const qd_dspark *ds);
uint32_t qd_dspark_slot_conf_buf(const qd_dspark *ds);
uint32_t qd_dspark_q_ids_buf(const qd_dspark *ds);
uint32_t qd_dspark_q_probs_buf(const qd_dspark *ds);

// Pipeline list for upfront compilation/prewarm.
const char *const *qd_dspark_kernels(uint32_t *count);

// Reset DSpark runtime KV caches (called on fresh conversation).
void qd_dspark_reset(qd_dspark *ds);

// Emit op to capture one target hidden layer [rows, H] into taps[:, tap_idx, :].
int qd_dspark_emit_capture(const qd_dspark *ds, uint32_t src_buf, uint32_t rows,
                           uint32_t tap_idx, qd_op *ops, uint32_t *count,
                           uint32_t max_ops);

// Emit ops to commit `rows` rows from taps[row_off .. row_off+rows-1] into
// DSpark's context KV cache at positions [start_pos .. start_pos+rows-1] and
// store the last committed row's taps into `last_taps` for Markov f_rnn.
// Set `skip_local = 1` on early prefill chunks outside the sliding window.
int qd_dspark_emit_commit(const qd_dspark *ds, uint32_t start_pos, uint32_t rows,
                          uint32_t row_off, int skip_local, qd_op *ops,
                          uint32_t *count, uint32_t max_ops);

// Emit ops for full block-B draft + Markov RNN head (writing draft_ids[1..draft_count],
// slot_conf[0..draft_count-1], and when sampling != NULL, q_ids & q_probs).
// Caller writes anchor token into draft_ids[0] and supplies anchor_embed_buf [H] BF16.
int qd_dspark_emit_draft(const qd_dspark *ds, uint32_t anchor_embed_buf,
                         uint32_t prefix_len, uint32_t draft_count,
                         const qd_dspark_lm *lm,
                         const qd_dspark_sample *sampling, qd_op *ops,
                         uint32_t *count, uint32_t max_ops);

// Snapshot & parking helpers (local ring KV + last_taps; global KV [0..len)).
uint64_t qd_dspark_local_bytes(const qd_dspark *ds);
void qd_dspark_copy_local(const qd_dspark *ds, uint8_t *buf, int save);
uint64_t qd_dspark_global_bytes(const qd_dspark *ds, uint32_t len);
void qd_dspark_copy_global(const qd_dspark *ds, uint8_t *buf, uint32_t len,
                           int save);

// Throughput-maximizing verify row count R in [3, max_rows] from slot_conf[0..].
uint32_t qd_dspark_choose_rows(const float *slot_conf, uint32_t max_rows,
                               uint32_t pre_rows, int sampling);

#endif
