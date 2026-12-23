// NemoChonk sparse attention on Metal: the nca_* kernel signatures
// (src/nemochonk_attn.metal) and emit helpers that record one attention
// block into a q35_graph (docs/nemochonk.md#sparse-attention-on-metal-srcnemochonk_attn).
// Metal-free: the planner and the CPU tests build the same op lists.
//
// One block, rows query tokens at positions pos0 .. pos0 + rows - 1, BF16 x
// [rows, dim] to BF16 out [rows, dim]:
//   q (q4g64) into [rows, H * D]; k and v (q4g64) straight into the caches
//   at row pos0 (one KV head, no RoPE: NemoChonk is NoPE MQA);
//   the indexer key: wk (q4g64) into [rows, 128], then nca_index_key
//   (LayerNorm with bias, FP8 E4M3 with a power-of-two scale per row) into
//   the indexer cache at row pos0;
//   when pos0 + rows > topk (some row sees more than topk keys):
//     nca_layernorm(x) -> wq_b (q4g64) -> indexer queries [rows, Hi * 128],
//     weights_proj (q8g64) on x -> head weights [rows, Hi],
//     nca_index_score: score[r, l] = sum_h w_h * Dk^-1/2 * Hi^-1/2 *
//       relu(q_h . k_l) for l <= pos0 + r,
//     nca_select: per row, the topk greatest scores (ties to the lower
//       position) in ascending position order,
//     nca_attend: softmax attention over those keys (all of them for rows
//       that see at most topk keys);
//   else q35_attention (dense causal, reused from Qwen3.5);
//   then wo (q4g64).
// Caches are position-indexed, so MTP rollback is a length change: the next
// call passes pos0 = accepted length and overwrites the rejected rows.
#ifndef QUENCH_NEMOCHONK_ATTN_H
#define QUENCH_NEMOCHONK_ATTN_H

#include "qwen35_ops.h"

#include <stddef.h>
#include <stdint.h>

enum {
  NCA_INDEX_DIM = 128,  // fixed by nca_index_key and nca_index_score
  NCA_MAX_INDEX_HEADS = 8,
  NCA_MAX_HEAD_DIM = 256,
  NCA_SELECT_WIDTH = 1024, // threads of one nca_select row
  NCA_OPS_DENSE = 7,
  NCA_OPS_SPARSE = 12, // one score band, two more ops per additional band
  NCA_SCORE_VALUES = 32u * 1024u * 1024u, // at most 128 MiB for the engine
};

typedef struct {
  uint32_t heads, head_dim, kv_heads, index_heads, index_dim, topk, dim;
  float eps; // the indexer LayerNorms' (params.json dsa.norm_eps)
} nca_dims;

// 0 when the kernels support d; else -1 with a message.
int nca_dims_check(const nca_dims *d, char *error, size_t size);
// Cache bytes per position: BF16 K and V, FP8 indexer key and its F32 scale.
uint64_t nca_cache_bytes_per_position(const nca_dims *d);
// Scratch for rows query rows at positions pos0 ..: q, ik, xn, iq, iw,
// scores (one F32 band of complete key rows), sel (U32 [rows, topk]), attn.
typedef struct {
  uint64_t q, ik, xn, iq, iw, scores, sel, attn;
} nca_scratch_bytes;
nca_scratch_bytes nca_scratch_size(const nca_dims *d, uint32_t pos0,
                                   uint32_t rows);
// 1 when a call of rows at pos0 takes the indexer path.
int nca_sparse(const nca_dims *d, uint32_t pos0, uint32_t rows);
uint32_t nca_block_ops(const nca_dims *d, uint32_t pos0, uint32_t rows);

int nca_ops_register(void);
const qd_signature *nca_ops_signatures(uint32_t *count);
const char *const *nca_ops_kernels(uint32_t *count);

typedef struct {
  q35_matrix wq, wk, wv, wo;
  q35_matrix iq; // indexer wq_b, applied to LayerNorm(x)
  q35_matrix ik; // indexer wk
  q35_matrix iw; // indexer weights_proj, applied to x
  uint32_t q_norm_w, q_norm_b; // BF16 [dim]: indexer q_input_norm
  uint32_t k_norm_w, k_norm_b; // BF16 [128]: indexer k_norm
  uint32_t wk_row, wv_row; // first rows, when wq, wk and wv are one matrix
} nca_weights;

typedef struct {
  uint32_t q, ik, xn, iq, iw, scores, sel, attn;
} nca_scratch;

// k, v: BF16 [cap, head_dim]; ik: FP8 E4M3 bytes [cap, 128]; iks: F32 [cap].
typedef struct {
  uint32_t k, v, ik, iks, cap;
} nca_cache;

// Records the block's ops into g. Returns 0, or -1 (g->failed set) for
// unsupported input or pos0 + rows > cap.
int nca_emit_block(q35_graph *g, const nca_dims *d, const nca_weights *w,
                   const nca_scratch *s, const nca_cache *c, uint32_t x,
                   uint32_t out, uint32_t pos0, uint32_t rows);

// nca_attend over s->sel (as nca_select leaves it), then wo: for tests that
// feed their own selection.
int nca_emit_attend(q35_graph *g, const nca_dims *d, const nca_weights *w,
                    const nca_scratch *s, const nca_cache *c, uint32_t out,
                    uint32_t pos0, uint32_t rows);

#endif
