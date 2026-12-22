// DFlash2 block-diffusion speculative draft model loader and CPU CandidateSelector
// (RadixArk/Qwen4-35B-A3B-Dflash2: 5 causal sliding-window GQA layers, B=8,
// grouped dynamic 2-tap conv, rank-256 top-16 bilinear candidate selector).
#ifndef QUENCH_DFLASH_H
#define QUENCH_DFLASH_H

#include <stddef.h>
#include <stdint.h>

typedef struct qd_model qd_model;
typedef struct qd_dflash qd_dflash;

enum {
  QD_DFLASH_LAYERS = 5,
  QD_DFLASH_TAPS = 5,
  QD_DFLASH_BLOCK = 8,
  QD_DFLASH_SLOTS = 7,
  QD_DFLASH_TOPK = 16,
  QD_DFLASH_RANK = 256,
  QD_DFLASH_WINDOW = 2048,
  // Proposal shortlist: the first head rows, then the special IDs at the end.
  QD_DFLASH_SHORT = 98304,
  QD_DFLASH_TAIL = 288,
  QD_DFLASH_SHORT_WINDOW = 64,
};

// What config.json fixes for the loader.
typedef struct {
  uint32_t vocab_size, mask_token_id;
  uint32_t tap_layers[QD_DFLASH_TAPS];
} qd_dflash_info;

// CPU-only checks (src/dflash_check.c), shared with quench check.
struct json_t;
int qd_dflash_decode_config(const struct json_t *root, const char *path, qd_dflash_info *df,
                            char *error, size_t size);
int qd_dflash_read_config(const char *dir, qd_dflash_info *df, char *error, size_t size);
int qd_dflash_layout(const char *name, const struct json_t *tensor);
// config.json, every tensor's range and shape, and both codebook sizes.
int qd_dflash_check(const char *dir, char *error, size_t size);

// Open a DFlash2 draft checkpoint directory (config.json + model.safetensors).
// Maps active transformer/fc/projection weights into Metal via stage_map_file
// and keeps the two 127 MB selector codebooks host-only via read-only mmap.
qd_dflash *qd_dflash_open(const char *directory, char *error, size_t error_size);
void qd_dflash_free(qd_dflash *df);

// Bind all DFlash2 GPU weights onto m and configure m's tap layer IDs.
int qd_dflash_bind(qd_model *m, const qd_dflash *df);

// Whether to draft from the shortlist: none of the last QD_DFLASH_SHORT_WINDOW
// IDs of the conversation lies outside it.
int qd_dflash_use_shortlist(const uint32_t *ids, uint32_t count);
// The vocabulary ID of a shortlist row.
uint32_t qd_dflash_shortlist_id(uint32_t row);

uint32_t qd_dflash_mask_token(const qd_dflash *df);
const uint32_t *qd_dflash_tap_layers(const qd_dflash *df);

// Run the DFlash2 CandidateSelector walk over slots 0..6 using the top-16
// candidates from the target lm_head and projected draft hidden states.
//   cand_ids, unary_logits: [7, topk_stride] (reads first 16 entries per row)
//   proj_h: [7, 256] BF16 (from hidden_projection)
//   uniforms: [7] floats in [0, 1) (used only when !greedy)
//   draft_ids: [7] output token IDs
//   q_probs: [7 * 16] output draft probabilities (may be NULL if not needed)
//   slot_conf: [7] output expected T=1 confidence under each proposal
//              (may be NULL if not needed)
void qd_dflash_select(const qd_dflash *df, uint32_t anchor_id,
                      const uint32_t *cand_ids, const float *unary_logits,
                      uint32_t topk_stride, const uint16_t *proj_h, int greedy,
                      float temperature, const float *uniforms,
                      uint32_t *draft_ids, float *q_probs, float *slot_conf);

// Same selector on explicit rank-256 codebooks and a variable slot count.
void qd_dflash_walk(uint32_t vocab, const uint16_t *pred_cb, const uint16_t *succ_cb,
                    uint32_t slots, uint32_t anchor_id, const uint32_t *cand_ids,
                    const float *unary_logits, uint32_t topk_stride,
                    const uint16_t *proj_h, int greedy, float temperature,
                    const float *uniforms, uint32_t *draft_ids, float *q_probs,
                    float *slot_conf);

// Choose the throughput-maximizing verify row count R in [3, max_rows] from
// per-slot T=1 confidence estimates (slot_conf[0..6]). pre_rows is the
// pre-encoded row count in slot 1 (receives hysteresis against re-encoding).
uint32_t qd_dflash_choose_rows(const float *slot_conf, uint32_t max_rows,
                               uint32_t pre_rows, int sampling);

#endif
