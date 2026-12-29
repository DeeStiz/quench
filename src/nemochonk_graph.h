// NemoChonk forward graph (docs/nemochonk.md#engine-assembly): the ops and
// scratch requests of one step over the merged GDP, attention, MoE and wide
// residual emitters, recorded without Metal. The adapter (src/nemochonk.c)
// binds the handles and runs what is recorded; the memory planner
// (src/plan_mistral5.c) takes the same scratch requests on a pool that only
// counts, so a plan's scratch is what the engine asks for.
#ifndef QUENCH_NEMOCHONK_GRAPH_H
#define QUENCH_NEMOCHONK_GRAPH_H

#include "mistral5_config.h"
#include "nemochonk_residual.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum {
  NK_MAX_OPS = 4096, // room for 64 score bands in each of 18 sparse layers
};

// The kernels' dimensions from params.json (no checks).
void nk_dims(const m5_config *c, ncr_model_dims *d);
// 0 when every kernel family takes d; else -1 with a message.
int nk_dims_check(const ncr_model_dims *d, char *error, size_t size);

typedef struct {
  uint32_t mixer, ffn; // NCR_MIX_*, NCR_FFN_*
  ncr_connection mix, ffn_conn;
  ncg_weights gdp;
  ncg_cache gdp_cache;
  nca_weights attn;
  nca_cache attn_cache;
  ncm_weights moe;
  ncr_dense_weights dense;
} nk_block;

// What a graph is built from. Handles only name buffers in the recorded ops.
typedef struct {
  ncr_model_dims d;
  uint32_t vocab, blocks, capacity;
  uint32_t hidden; // normalized BF16 rows consumed by the draft head
  int mtp;
  // With MTP, what a kept conversation holds besides the target's state: the
  // head's attention cache and the normalized BF16 row of the last position.
  nca_cache draft;
  uint32_t tail;
  nk_block block[M5_MAX_BLOCKS];
  qd_matrix embed, head;
  uint32_t readout, norm_f; // F32 [streams] read logits, BF16 [dim]
  uint32_t io_ids, dummy, logits, pairs, token; // io_ids indexes the staged embedding rows
  // Verify blocks (logits NK_VERIFY): per-row argmax partials and IDs;
  // logits then holds one row per verified ID.
  uint32_t row_vals, row_ids, row_tokens;
  // Debug taps (0: off, no ops recorded): F32 [blocks, nk_tap_width] of the
  // last row after each block: its S streams, then for an MoE block the
  // router logits [experts], the chosen IDs [topk] (u32) and weights [topk].
  uint32_t tap;
  // Set when some experts stay on the SSD (docs/ssd-experts.md). MoE blocks
  // then route before their mixer, and nk_forward_build says where to stop:
  // cuts holds the op counts after each block's routing and after its mixer,
  // and picked the buffer the routing leaves the experts in (ids of a decode
  // step, runs of a prompt chunk).
  int split;
  uint32_t cuts[2 * M5_MAX_BLOCKS], cut_count, picked;
  qd_scratch_pool scratch;
  char error[512];
} nk_forward;

// The scratch of one graph: the streams (F32 [rows, S, dim]), the readout
// before (F32) and after (BF16) the final norm, the last row's normed
// readout, and each kernel family's working set, sized for rows at pos0.
typedef struct {
  uint32_t streams, pre, out, last;
  ncg_scratch g;
  nca_scratch a;
  ncm_scratch m;
  ncr_scratch r;
} nk_work;

// Takes the scratch of a graph of rows at pos0 in mode (NCR_PREFILL or
// NCR_DECODE) from f->scratch. 0, or -1 with f->error set.
int nk_take_scratch(nk_forward *f, uint32_t pos0, uint32_t rows, uint32_t mode, nk_work *w);

// The graph that prefills (NCR_PREFILL, any rows) or decodes (NCR_DECODE, 1 to
// 8 rows) rows tokens from io_ids at positions pos0 ..: the embedding, every
// block, and with logits the readout, the head on the last row (BF16 logits)
// and the argmax into token. 0 with the op count, or -1 with f->error set.
// logits NK_VERIFY (mode NCR_DECODE | NCR_CAPTURE, with the GDP checkpoints
// bound) gives every row's logits and greedy ID (row_tokens) instead.
enum { NK_VERIFY = 2 };
int nk_forward_build(nk_forward *f, uint32_t pos0, uint32_t rows, uint32_t mode, int logits,
                     qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// After a captured verify block, return every GDP block's state and conv
// window to their checkpoint after the block's first keep rows. Attention
// caches need nothing: the next block overwrites the rejected positions.
int nk_forward_rollback(nk_forward *f, uint32_t keep, qd_op *ops, uint32_t max_ops,
                        uint32_t *out_count);

// The largest graph the engine runs: a whole chunk (or the capacity, when
// smaller) ending at the capacity, so the attention scores cover every cached
// position and past the indexer's top-k the sparse path's buffers exist. The
// engine builds it once when it opens; the planner takes the same scratch.
uint32_t nk_prime_rows(uint32_t chunk, uint32_t capacity);
// F32 values a tap row holds (see nk_forward.tap).
uint32_t nk_tap_width(const ncr_model_dims *d);
int nk_forward_prime(nk_forward *f, uint32_t chunk, qd_op *ops, uint32_t max_ops);

#endif
