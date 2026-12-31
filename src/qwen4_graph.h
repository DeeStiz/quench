// Qwen4 text model graph builder and decode/MTP/DFlash loop (src/decode_build.c,
// src/decode_loop.c).
#ifndef QUENCH_QWEN4_GRAPH_H
#define QUENCH_QWEN4_GRAPH_H

#include "graph_ir.h"
#include "weights_bind.h"

// Full BF16 chunks already use 64 MiB buffers elsewhere in the graph.
// A wider band reuses that size class and needs fewer scoring dispatches.
static inline uint32_t qd_index_band_bytes(uint32_t rows, int nvfp4) {
  return rows == QD_MAX_CHUNK && !nvfp4 ? 64u << 20 : QD_INDEX_MIN_BAND_BYTES;
}

typedef struct qd_model qd_model;

// Optional synchronization points between the GPU selector and attention.
// One per full-attention layer. Dense chunks have no selection buffer.
typedef struct {
  uint32_t end, keys, values, picks; // end is the first op after the split
} qd_kv_split;
typedef struct {
  uint32_t start, rows, count, capacity;
  qd_kv_split *splits;
} qd_kv_schedule;

void qd_model_kv_schedule(qd_model *m, qd_kv_schedule *schedule);

typedef struct {
  void *ctx;
  int (*buffer)(void *ctx, size_t bytes);
  void *(*data)(void *ctx, unsigned index);
  const void *(*mapped_data)(void *ctx, unsigned index);
  int (*seal_buffer)(void *ctx, unsigned index);
  const char *(*architecture)(void *ctx);
} qd_stage_hooks;

enum { QD_LINEAR = 0, QD_ATTENTION = 1 };

qd_model *qd_model_new(uint32_t capacity, uint32_t layers, const uint8_t *kinds,
                       uint32_t ple_layer);
qd_model *qd_model_new_hooks(uint32_t capacity, uint32_t layers,
                             const uint8_t *kinds, uint32_t ple_layer,
                             const qd_stage_hooks *hooks);
void qd_model_free(qd_model *m);
// Bytes of the n-gram table's rows (ple_layout.h), 80 unless set. Set it
// before anything is built.
int qd_model_set_ple_row(qd_model *m, uint64_t bytes);
// A plain EXL3 weight read by an existing BF16 kernel. The planner accounts
// for the same converted buffers as the binder.
int qd_q4_exl3_bf16(const char *name, uint8_t dtype);
int qd_q4_valid_offsets(const char *name, const struct qd_stored *stored);
uint32_t qd_model_ple_row(const qd_model *m);
const char *qd_error(const qd_model *m);

int qd_build_prefill(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t rows, int logits, qd_op *ops, uint32_t max,
                     uint32_t *count);
int qd_build_prefill_chunk(qd_model *m, uint32_t position, uint32_t bank,
                           uint32_t rows, uint32_t remaining, qd_op *ops,
                           uint32_t max, uint32_t *count);
int qd_prefill_layer(const qd_model *m, uint32_t op);

int qd_model_max_rows(qd_model *m, uint32_t rows);
void qd_model_long_attention(qd_model *m, uint32_t parts, int wide_select);
void qd_model_deferred_delta(qd_model *m, int on);
int qd_model_has_deferred_delta(const qd_model *m);
void qd_model_fast_decode(qd_model *m, int on);
// Prompt chunks of 64 rows or more multiply 8-bit inputs by the stored weight
// codes and scan DeltaNet in blocks (src/int8_direct.h). Needs fast decode and
// the integer matrix units. MLX affine weights only. Others keep BF16.
void qd_model_int8_prefill(qd_model *m, int on);
int qd_model_has_int8_prefill(const qd_model *m);
// Verify seven or more rows on the matrix units. Their scores round differently
// from a single row's, so a near tie can pick another token.
void qd_model_matrix_verify(qd_model *m, int on);
// Configure once before building graphs. Returns true if this mode took over
// verification. Other combinations keep the normal device policy.
int qd_model_rows_mtp(qd_model *m, const char *route, uint32_t depth, int batch, int quant_kv);
int qd_model_has_fast_decode(const qd_model *m);
int qd_model_has_trellis(const qd_model *m);
int qd_model_can_resume_q8(const qd_model *m);
void qd_model_resume_at(qd_model *m, uint32_t position);
int qd_model_has_exl3(const qd_model *m);
void qd_model_quant_kv(qd_model *m, int on);
int qd_model_has_quant_kv(const qd_model *m);
void qd_model_dflash(qd_model *m, uint32_t mask_token_id,
                     const uint32_t tap_layers[5]);
int qd_model_has_dflash(const qd_model *m);
void qd_model_pending_delta(qd_model *m, uint32_t count);
void qd_model_ple_slot(qd_model *m, uint32_t slot);
// fn has to give the attention caches memory for positions below end. A graph
// that writes there fails to build if it returns nonzero.
void qd_model_reserve(qd_model *m, int (*fn)(void *ctx, uint32_t end), void *ctx);
int qd_model_grow(qd_model *m, uint32_t end); // call it now
uint32_t qd_model_rows(const qd_model *m);
uint32_t qd_model_capacity(const qd_model *m);

void qd_model_scratch_limit(qd_model *m, uint64_t bytes);
uint64_t qd_model_scratch_bytes(const qd_model *m);

int qd_bind(qd_model *m, const char *name, uint32_t handle, uint64_t size);
int qd_binding(qd_model *m, const char *name, uint32_t *handle);
int qd_prepare(qd_model *m);
int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count);
int qd_build_verify(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
                    uint32_t max, uint32_t *count);
int qd_build_verify_rows(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t rows, qd_op *ops, uint32_t max,
                         uint32_t *count);
int qd_build_restore(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t count, qd_op *ops, uint32_t max,
                     uint32_t *out_count);

typedef struct {
  uint32_t restore_count, restore_position, restore_bank;
  uint32_t flush_delta, flush_bank;
  uint32_t fold_rows, fold_offset;
  uint32_t predicts, predict_offset, vocab_limit;
  uint32_t draft_rng_u[3];
} qd_block;
int qd_build_block(qd_model *m, const qd_block *b, qd_op *ops, uint32_t max,
                   uint32_t *count, uint32_t *starts, uint32_t *segments);

// Picks for rows row..row+7 of the chunk qd_build_prefill last ran, into the
// buffers an eight-row verification uses. row is a multiple of eight.
int qd_build_row_picks(qd_model *m, uint32_t row, qd_op *ops, uint32_t max,
                       uint32_t *count);

int qd_build_dflash_commit(qd_model *m, uint32_t position, uint32_t rows,
                           qd_op *ops, uint32_t max, uint32_t *count);
typedef struct {
  uint32_t restore_count, restore_position, restore_bank;
  uint32_t flush_delta, flush_bank;
  uint32_t commit_rows, commit_position;
  uint32_t draft_prefix;
  int do_draft;
  int shortlist; // score QD_DFLASH_SHORT + QD_DFLASH_TAIL rows
} qd_dflash_block;
int qd_build_dflash_block(qd_model *m, const qd_dflash_block *b, qd_op *ops,
                          uint32_t max, uint32_t *count, uint32_t *starts,
                          uint32_t *segments);

int qd_build_prime(qd_model *m, uint32_t offset, uint32_t rows, uint32_t bank,
                   qd_op *ops, uint32_t max, uint32_t *count);
int qd_build_head(qd_model *m, uint32_t offset, uint32_t rows, int predict,
                  uint32_t vocab_limit, qd_op *ops, uint32_t max,
                  uint32_t *count, uint32_t *residual);
double qd_submit(const qd_op *ops, uint32_t count);

typedef struct qd_decoder qd_decoder;
struct qv_prompt;
void qd_decoder_vision(qd_decoder *d, const struct qv_prompt *vision);
qd_decoder *qd_decoder_new(qd_model *m);
void qd_decoder_free(qd_decoder *d);
struct q4_kv_store;
void qd_decoder_kv_store(qd_decoder *d, struct q4_kv_store *store, uint32_t layers);
const char *qd_decoder_error(const qd_decoder *d);
int qd_decoder_ple(qd_decoder *d, uint64_t eos, const uint64_t *multipliers,
                   const uint64_t *sizes, const uint64_t *offsets,
                   uint32_t shards, const int32_t *fds, const uint64_t *starts,
                   const uint32_t *strides, const uint64_t *rows);
int qd_decoder_start(qd_decoder *d, uint32_t position, uint32_t bank,
                     uint32_t older, uint32_t last);
void qd_decoder_state(const qd_decoder *d, uint32_t *position, uint32_t *bank,
                      uint32_t *older, uint32_t *last);
double qd_decoder_gpu_seconds(const qd_decoder *d);
enum { QD_PHASES = 8 };
double qd_decoder_phase_seconds(const qd_decoder *d, uint32_t i);
int qd_decoder_step(qd_decoder *d, uint32_t token, uint32_t *next);
int qd_decoder_run(qd_decoder *d, uint32_t token, uint32_t count,
                   uint32_t *out, double *seconds);
// DFlash checkpoint-only segments can omit both next and hidden.
int qd_decoder_prefill(qd_decoder *d, const uint32_t *ids, uint32_t count,
                       const uint32_t *chunks, uint32_t chunk_count,
                       uint32_t *next, uint16_t *hidden, double *seconds);
// The next qd_decoder_prefill call ends at a save point, and the one after it
// starts with `rows` rows of `ids`. It reads their n-gram rows during its last
// chunk. Zero rows: nothing follows. The caches get memory up to position `end`
// while the first chunk runs, instead of between later ones.
void qd_decoder_prefill_ahead(qd_decoder *d, const uint32_t *ids, uint32_t rows, uint32_t end);
// Drop what was read ahead, for a prompt that stops at a save point.
void qd_decoder_prefill_drop(qd_decoder *d);
// Install optional inter-chunk prefill callback on the Qwen4 decoder.
void qd_decoder_prefill_progress(
    qd_decoder *d, int (*fn)(void *context, uint32_t done, uint32_t total),
    void *context);
int qd_decoder_was_cancelled(const qd_decoder *d);

int qd_decoder_mtp(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                   uint32_t head_offset, int batch);
struct qd_dflash;
int qd_decoder_dflash(qd_decoder *d, const struct qd_dflash *df,
                      uint32_t max_rows);
uint32_t qd_decoder_head_offset(const qd_decoder *d);
void qd_decoder_overlap(qd_decoder *d, int on);
void qd_decoder_prime_parts(qd_decoder *d, int on);
uint32_t qd_decoder_overlapped(const qd_decoder *d);
int qd_decoder_prewarm(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                       int batch);
uint32_t qd_decoder_variants(const qd_decoder *d);
uint32_t qd_decoder_evictions(const qd_decoder *d);
int qd_decoder_variant_limit(qd_decoder *d, uint32_t limit);
int qd_decoder_speculate(qd_decoder *d, uint32_t first,
                         const uint16_t *first_hidden, uint32_t max_tokens,
                         uint32_t *tokens, uint32_t *drafts, uint32_t *stats);
int qd_decoder_plain_stream(qd_decoder *d, uint32_t first, uint32_t max_tokens,
                            uint32_t *tokens);
int qd_decoder_stream(qd_decoder *d,
                      int (*emit)(void *, uint32_t *, uint32_t),
                      void *context, const uint32_t *stops, uint32_t count);

typedef qd_engine_sampling qd_sampling;
void qd_model_sampling_mode(qd_model *m, int on, const qd_sampling *s);
int qd_decoder_sampling(qd_decoder *d, const qd_sampling *s,
                        const uint32_t *prompt, uint32_t count);
void qd_decoder_sampling_end(qd_decoder *d);
uint32_t qd_decoder_draw(qd_decoder *d, const uint16_t *logits, uint32_t index);
// Holds every ID of the next run to c; call it after qd_decoder_sampling,
// which clears it. qd_decoder_hold does so for one ID picked from logits as
// output index, and returns the ID to use, or the vocabulary size or more when
// there is none.
int qd_decoder_constrain(qd_decoder *d, const qd_constraint *c);
uint32_t qd_decoder_hold(qd_decoder *d, uint32_t id, const uint16_t *logits,
                         uint32_t index);
const uint16_t *qd_decoder_prefill_logits(const qd_decoder *d);
void qd_decoder_seen(qd_decoder *d, uint32_t id);
uint32_t qd_decoder_generated(const qd_decoder *d);
const uint16_t *qd_decoder_last_hidden(const qd_decoder *d);
void qd_decoder_carry(qd_decoder *d, const uint16_t *hidden);
// Verify long copied runs 64 or 128 rows at a time with the prefill kernels
// (DFlash2 only). Their rounding differs from the verification kernels', so a
// near tie can pick another ID than plain decoding.
void qd_decoder_bulk_copy(qd_decoder *d, int on);
int qd_decoder_copy(qd_decoder *d, uint32_t gram, uint32_t limit,
                    const uint32_t *ids, uint32_t count, uint32_t capacity);
void qd_decoder_copy_stats(const qd_decoder *d, uint32_t *stats);
// Deterministic verification-block preemption hooks (src/turn_state.h).
void qd_decoder_preempt(qd_decoder *d,
                        int (*check)(void *context, uint32_t generated),
                        void *context);
void qd_decoder_resume_state(qd_decoder *d, uint32_t generated,
                             uint32_t last_df_rows,
                             const uint32_t copy_state[5],
                             const uint32_t mtp_stats[4]);
int qd_decoder_was_paused(const qd_decoder *d);
void qd_decoder_get_turn_meta(const qd_decoder *d, uint32_t *last_df_rows,
                              uint32_t copy_state[5]);

int qd_model_bind_weights(qd_model *m, const qd_weights *w);
int qd_check_ops(qd_model *m, const qd_op *ops, uint32_t count);
void qd_model_own_state(qd_model *m, int batch);
int qd_model_reset_state(qd_model *m);
int qd_bind_weight(qd_model *m, const char *name, uint32_t handle,
                   uint64_t size, uint32_t remainder);
// The type and shape of a bound weight, which preparing then checks.
void qd_db_set_meta(qd_model *m, const char *name, uint8_t dtype, uint32_t rank,
                    uint64_t rows, uint64_t columns);

#endif
