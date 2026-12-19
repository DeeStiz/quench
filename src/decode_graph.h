#pragma once
#include "engine.h"
#include <stddef.h>
#include <stdint.h>

// Buffer slot count, writable-slot mask and the slots that read through
// byte-aligned loads (ForwardDevice._byte_reader_slots), or NULL if unknown.
typedef struct {
  const char *name;
  uint8_t count;
  uint16_t writes;
  uint16_t byte_reads;
} qd_signature;
const qd_signature *qd_lookup(const char *kernel);
// The i-th table entry, or NULL past the end.
const qd_signature *qd_signature_at(uint32_t i);
// Modules with their own kernels (new adapters, audio, diffusion) register a
// static table here instead of growing the built-in one; qd_lookup searches
// the built-in table first, then registered tables in order. Registering the
// same table twice is a no-op. qd_signature_at stays the built-in table only
// (the Qwen4 engine compiles all of it); qd_registered_signature_at
// enumerates the registered entries for tests and pipeline compilation.
int qd_register_signatures(const qd_signature *table, uint32_t count);
const qd_signature *qd_registered_signature_at(uint32_t i);

// One flag per op: keep the dispatch barrier before it. ops[i] uses
// buffers[offsets[i] .. offsets[i + 1]). Same rule as the Python planner: keep
// a barrier before an op that touches a buffer written since the last barrier
// or writes one read since then; unknown kernels are fenced on both sides.
// Returns 0, or -1 if a handle is >= limit or memory runs out.
int qd_barrier_plan(const char *const *kernels, const uint32_t *buffers,
                    const uint32_t *offsets, uint32_t count, uint32_t limit,
                    uint8_t *plan);

// One recorded dispatch. Kernel names are static strings.
typedef struct {
  const char *kernel;
  uint32_t buffers[15];
  uint32_t params[8];
  uint32_t groups[3];
  uint32_t width;
  uint8_t count;
} qd_op;

// Same planner over recorded ops.
int qd_plan_ops(const qd_op *ops, uint32_t count, uint8_t *plan);

// One-row decode graph for the Qwen4 text model: the last position of a graph
// stays within QD_POSITION_LIMIT, including up to 128 output positions
// after a full 131,072-token prompt. Fused experts; dense attention below 1,024 keys, masked partitions
// from 1,024 and selected index blocks from 2,052.
// QD_VERIFY_ROWS: the most rows one batched verification takes.
// QD_MAX_OPS: the decode loop's op buffer; one graph of the largest accepted
// model must fit it (tests/qwen4_graph_test.c).
enum {
  QD_POSITION_LIMIT = QD_ENGINE_MAX_CAPACITY,
  QD_MAX_CHUNK = 2048,
  QD_INDEX_MIN_BAND_BYTES = 32u << 20,
  QD_VERIFY_ROWS = 8,
  QD_MAX_OPS = 4096,
};
// Full BF16 chunks already use 64 MiB buffers elsewhere in the graph.
// A wider band reuses that size class and needs fewer scoring dispatches.
static inline uint32_t qd_index_band_bytes(uint32_t rows, int nvfp4) {
  return rows == QD_MAX_CHUNK && !nvfp4 ? 64u << 20 : QD_INDEX_MIN_BAND_BYTES;
}

typedef struct qd_model qd_model;

enum { QD_LINEAR = 0, QD_ATTENTION = 1 };

// capacity: attention cache length in tokens. kinds: one QD_* per layer, for
// any layer count and order the builder's tables hold (the engine passes
// what src/qwen4_config.c accepted). ple_layer: the layer the PLE block
// precedes.
qd_model *qd_model_new(uint32_t capacity, uint32_t layers, const uint8_t *kinds,
                       uint32_t ple_layer);
void qd_model_free(qd_model *m);
const char *qd_error(const qd_model *m);

// NativeForward.forward for rows prompt tokens at position (1-8 rows, or up
// to qd_model_max_rows): the prefill graph outside verification, with grouped
// experts for 2-8 rows and short attention for 5-8. logits appends the last
// row's projection and greedy argmax into vocab.token. ple.packed must hold
// rows packed n-gram rows. 8-row chunks use the
// "<layer>.mlp.shared_expert.down_proj.{weight,scales,biases}@aligned"
// bindings when they exist.
int qd_build_prefill(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t rows, int logits, qd_op *ops, uint32_t max,
                     uint32_t *count);

// remaining counts rows until the next save point or prompt end. Skip
// DFlash taps that cannot survive until then and score only the last chunk.
// Intermediate DFlash-only chunks need not produce output residuals.
int qd_build_prefill_chunk(qd_model *m, uint32_t position, uint32_t bank,
                           uint32_t rows, uint32_t remaining, qd_op *ops,
                           uint32_t max, uint32_t *count);
// Last prefill graph only. Embedding is -1, final mixer/head is layer count.
int qd_prefill_layer(const qd_model *m, uint32_t op);

// The largest prefill chunk qd_build_prefill takes: 1 to QD_MAX_CHUNK rows,
// 8 by default (rows below 8 keep 8). Call before qd_prepare. Owned I/O roles
// and ple.packed are sized for it; bound ones must hold each chunk's rows
// padded to 32-row tiles and its packed n-gram rows. Above 8 rows the graph
// follows the Python runner's large-chunk Stage paths.
int qd_model_max_rows(qd_model *m, uint32_t rows);
// Sparse attention for up to QD_VERIFY_ROWS rows (decode, verification,
// short prefill chunks): with parts, split the selected keys into that many
// partitions instead of MLX's masked plan, which visits every position and
// grows to 512 partitions past 32,768 keys; with wide_select, select blocks
// with up to 1,024 threads per row (the same picks). Both off by default
// for reference parity. The engine turns them on.
void qd_model_long_attention(qd_model *m, uint32_t parts, int wide_select);
// Defer DeltaNet recurrent-state rollback instead of writing per-row
// state_snapshots (516 MiB) and copying them with checkpoint_select_f32.
// Call before qd_prepare.
void qd_model_deferred_delta(qd_model *m, int on);
int qd_model_has_deferred_delta(const qd_model *m);
// Fast decode/verify HC and MoE kernels (fused down+inject, simd_sum up+mix,
// shared-expert overlapped with router, fused routed gate+up and down+combine).
void qd_model_fast_decode(qd_model *m, int on);
int qd_model_has_fast_decode(const qd_model *m);
int qd_model_has_trellis(const qd_model *m);
// QAT-native NVFP4 (group-16, 160 B/row) KV cache (must be enabled before qd_prepare).
void qd_model_quant_kv(qd_model *m, int on);
int qd_model_has_quant_kv(const qd_model *m);
// DFlash2 block-diffusion draft model (must be configured before qd_prepare).
void qd_model_dflash(qd_model *m, uint32_t mask_token_id,
                     const uint32_t tap_layers[5]);
int qd_model_has_dflash(const qd_model *m);
// Number of accepted rows from the previous rejected verify block for the next
// qd_build_verify_rows to replay in registers (patched param, no new variants).
void qd_model_pending_delta(qd_model *m, uint32_t count);
// Select active PLE packed buffer slot (0 or 1) for chunk c+1 prefill overlap.
void qd_model_ple_slot(qd_model *m, uint32_t slot);
uint32_t qd_model_rows(const qd_model *m);
uint32_t qd_model_capacity(const qd_model *m);

// The memory guard: building a graph fails, before anything is submitted,
// when its new scratch buffers would take the model's scratch past bytes
// (0, the default: no limit). Scratch is kept for reuse and never freed.
void qd_model_scratch_limit(qd_model *m, uint64_t bytes);
uint64_t qd_model_scratch_bytes(const qd_model *m);

// Name a buffer: a checkpoint tensor by its full name (a column slice as
// "<name>[first:end]"), or a role such as "state.layers.0.conv.1".
int qd_bind(qd_model *m, const char *name, uint32_t handle, uint64_t size);
// The handle bound to name.
int qd_binding(qd_model *m, const char *name, uint32_t *handle);
// Resolve and validate every binding the graph reads.
int qd_prepare(qd_model *m);
// Record the ops for one decode token at `position` reading recurrent bank
// `bank`. Scratch comes from the model's size-keyed arena.
int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count);
// The same trunk token, writing its greedy ID to "vocab.row_token.0" as the
// MTP verifier does.
int qd_build_verify(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
                    uint32_t max, uint32_t *count);
// NativeTarget.verify of 1 to 8 rows: tokens in io.ids at positions from
// io.positions; row r's greedy ID goes to "vocab.row_token.<r>". More than one
// row needs the batched-verification bindings and keeps each row's recurrent
// and PLE state for qd_build_restore.
int qd_build_verify_rows(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t rows, qd_op *ops, uint32_t max,
                         uint32_t *count);
// NativeForward.restore_prefix: after a verify from `position` that left the
// trunk on `bank`, keep the first `count` (1-7) rows' PLE convolution,
// recurrent state and residual ("io.accepted_residual").
int qd_build_restore(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t count, qd_op *ops, uint32_t max,
                     uint32_t *out_count);
// One submission of head and rollback work between verifications: the
// previous block's restore_prefix (restore_count 0-7), its head fold
// (fold_rows 0-3 confirmed rows from mtp.ids, mtp.hidden, mtp.positions), then
// `predicts` chained drafts from predict_offset. Draft 0 reads
// mtp.draft.ids.0 and mtp.draft.hidden.0; draft i writes mtp.draft.token.<i>
// and reads mtp.draft.positions.<i>. starts receives the first op of each of
// the (at most 5) segments, which replay as separately saved graphs.
typedef struct {
  uint32_t restore_count, restore_position, restore_bank;
  uint32_t flush_delta, flush_bank;
  uint32_t fold_rows, fold_offset;
  uint32_t predicts, predict_offset, vocab_limit;
  uint32_t draft_rng_u[3]; // float bits in [0, 1) when GPU draft sampling is on
} qd_block;
int qd_build_block(qd_model *m, const qd_block *b, qd_op *ops, uint32_t max,
                   uint32_t *count, uint32_t *starts, uint32_t *segments);
// DFlash2 context KV commit (for prefill chunks of 1..max_rows) and combined
// rollback + context commit + 8-row parallel draft block.
int qd_build_dflash_commit(qd_model *m, uint32_t position, uint32_t rows,
                           qd_op *ops, uint32_t max, uint32_t *count);
typedef struct {
  uint32_t restore_count, restore_position, restore_bank;
  uint32_t flush_delta, flush_bank;
  uint32_t commit_rows, commit_position;
  uint32_t draft_prefix;
  int do_draft;
} qd_dflash_block;
int qd_build_dflash_block(qd_model *m, const qd_dflash_block *b, qd_op *ops,
                          uint32_t max, uint32_t *count, uint32_t *starts,
                          uint32_t *segments);
// One draft-head advance at head cache offset. predict: one row, full layer,
// mixer and greedy over the first vocab_limit IDs into "vocab.token";
// *residual receives the scratch buffer holding the next draft hidden row.
// Otherwise a fold of 1 to 3 confirmed rows that only appends their keys,
// values and index keys. Inputs: "mtp.ids", "mtp.hidden", "mtp.positions".
// NativeMTP.prime for a prefill chunk of more than eight rows in one fold:
// rows confirmed pairs from mtp.ids and mtp.positions, with the hidden rows
// read in place from io.residual.<bank>.
int qd_build_prime(qd_model *m, uint32_t offset, uint32_t rows, uint32_t bank,
                   qd_op *ops, uint32_t max, uint32_t *count);
int qd_build_head(qd_model *m, uint32_t offset, uint32_t rows, int predict,
                  uint32_t vocab_limit, qd_op *ops, uint32_t max,
                  uint32_t *count, uint32_t *residual);
// Encode, plan and run ops as one submission. Returns GPU seconds or < 0.
double qd_submit(const qd_op *ops, uint32_t count);

// Greedy one-row decode loop over a prepared model. Each step writes the
// token and position, reads the token's PLE rows, submits the decode graph
// and returns the argmax. Graph variants are encoded once and patched.
typedef struct qd_decoder qd_decoder;
struct qv_prompt;
void qd_decoder_vision(qd_decoder *d, const struct qv_prompt *vision);
qd_decoder *qd_decoder_new(qd_model *m);
void qd_decoder_free(qd_decoder *d);
const char *qd_decoder_error(const qd_decoder *d);
// N-gram tables: 16 heads, the first 8 hash token pairs and the rest
// triples. Shard s stores rows[s] rows as three file pieces (code, scales,
// biases) at fds[3s + j], starts[3s + j], with strides of 64, 8 and 8 bytes per row.
int qd_decoder_ple(qd_decoder *d, uint64_t eos, const uint64_t *multipliers,
                   const uint64_t *sizes, const uint64_t *offsets,
                   uint32_t shards, const int32_t *fds, const uint64_t *starts,
                   const uint32_t *strides, const uint64_t *rows);
// Continue after `position` tokens; bank holds the current recurrent state
// and (older, last) are the two preceding tokens for the PLE n-grams.
int qd_decoder_start(qd_decoder *d, uint32_t position, uint32_t bank,
                     uint32_t older, uint32_t last);
void qd_decoder_state(const qd_decoder *d, uint32_t *position, uint32_t *bank,
                      uint32_t *older, uint32_t *last);
double qd_decoder_gpu_seconds(const qd_decoder *d);
// Accumulated host seconds: 0 row plan and graph build, 1 variant patch,
// 2 command setup, 3 encode, 4 commit, 5 commit to GPU start, 6 GPU end to
// wake, 7 waiting for PLE rows after encoding.
enum { QD_PHASES = 8 };
double qd_decoder_phase_seconds(const qd_decoder *d, uint32_t i);
// Append token and return the greedy next token.
int qd_decoder_step(qd_decoder *d, uint32_t token, uint32_t *next);
// count steps from token: out[i] is the token after out[i - 1]. seconds, if
// not NULL, receives each step's wall time. On failure the steps before the
// failing one are complete; qd_decoder_state reports how far it got.
int qd_decoder_run(qd_decoder *d, uint32_t token, uint32_t count,
                   uint32_t *out, double *seconds);

// Prefill count prompt IDs from the decoder's position in chunks of chunks[i]
// rows (up to qd_model_rows, covering the prompt). The full range is checked
// before submission. Write the greedy ID after the prompt to next. With MTP
// configured, each chunk's residual rows and the
// prompt IDs after them are folded into the draft head (NativeMTP.prime).
// hidden, if not NULL, receives the last row's residual (8192 BF16 values);
// seconds, if not NULL, each chunk's wall time.
int qd_decoder_prefill(qd_decoder *d, const uint32_t *ids, uint32_t count,
                       const uint32_t *chunks, uint32_t chunk_count,
                       uint32_t *next, uint16_t *hidden, double *seconds);

// MTP with the checkpoint draft head. Configure depth (1-3), the draft
// vocabulary limit and the head's cache offset. Verification is single-row,
// or with batch one submission per block followed by restore_prefix on a
// rejected guess (needs the batched-verification bindings).
int qd_decoder_mtp(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                   uint32_t head_offset, int batch);
struct qd_dflash;
int qd_decoder_dflash(qd_decoder *d, const struct qd_dflash *df, uint32_t max_rows);
uint32_t qd_decoder_head_offset(const qd_decoder *d);
// With batched verification, each block's verification is encoded while its
// drafts run (on by default). Off encodes it after the drafts are read, as
// single-row verification always does.
void qd_decoder_overlap(qd_decoder *d, int on);
// Prime the draft head in eight-row folds after each prefill chunk, as
// NativeMTP.prime does, instead of one fold per chunk (a control).
void qd_decoder_prime_parts(qd_decoder *d, int on);
// Verifications encoded while their drafts ran, over the decoder's life.
uint32_t qd_decoder_overlapped(const qd_decoder *d);
// Encode and save the graphs a run will replay before it starts: plain
// decode (depth 0) or the MTP loop at this depth, draft limit and verifier.
// Shapes the model's capacity cannot hold are skipped. The loop still
// encodes any shape it meets that was not warmed.
int qd_decoder_prewarm(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                       int batch);
// Saved graph variants, at most 256. When all are in use the least recently
// used one is evicted and its saved slot reused; evictions counts them.
uint32_t qd_decoder_variants(const qd_decoder *d);
uint32_t qd_decoder_evictions(const qd_decoder *d);
// For tests: keep at most limit (8-256) saved variants, to exercise eviction.
int qd_decoder_variant_limit(qd_decoder *d, uint32_t limit);
// Generate max_tokens starting with first, whose trunk residual is
// first_hidden (8192 BF16 values); the last token stays pending. drafts, if
// not NULL, receives every draft guess (at most max_tokens * depth). stats
// receives proposed, accepted, target calls, verification blocks and the
// number of drafts.
int qd_decoder_speculate(qd_decoder *d, uint32_t first,
                         const uint16_t *first_hidden, uint32_t max_tokens,
                         uint32_t *tokens, uint32_t *drafts, uint32_t *stats);
// Stream one target ID at a time when the checkpoint has no draft head.
int qd_decoder_plain_stream(qd_decoder *d, uint32_t first, uint32_t max_tokens,
                            uint32_t *tokens);
// For either streaming loop, emit (if not NULL) receives each
// block's new IDs and returns nonzero to end the run after that block. A stop
// ID ends the run too: a draft equal to one is not accepted, so a stop ID is
// always the run's last ID and is never fed to the trunk. Afterwards the
// trunk holds every ID but the last (qd_decoder_generated of them were
// produced). With MTP the head has folded all pairs before the last fed row.
// emit may replace the block's last ID (the one not yet fed to the trunk);
// the run continues from the replacement.
enum { QD_STOP_IDS = 8 };
int qd_decoder_stream(qd_decoder *d,
                      int (*emit)(void *, uint32_t *, uint32_t),
                      void *context, const uint32_t *stops, uint32_t count);

// Sampling for plain streaming and batched verification. Temperature 0
// (or NULL settings) is greedy. top_k 0 and top_p 1 keep everything.
// The presence penalty applies once per emitted ID. Changing the draft
// distribution can change the sequence for a given seed.
typedef qd_engine_sampling qd_sampling;
// Enable GPU top-64 extraction and stochastic draft sampling in build_trunk
// and qd_build_block (requires fast_decode and own_state top-k buffers).
void qd_model_sampling_mode(qd_model *m, int on, const qd_sampling *s);
int qd_decoder_sampling(qd_decoder *d, const qd_sampling *s);
// Draw output ID index from 248,320 BF16 logits (greedy without sampling).
uint32_t qd_decoder_draw(qd_decoder *d, const uint16_t *logits, uint32_t index);
// The last row's logits after qd_decoder_prefill (248,320 BF16 values).
const uint16_t *qd_decoder_prefill_logits(const qd_decoder *d);
// Mark an ID as output (for the presence penalty), e.g. the first ID.
void qd_decoder_seen(qd_decoder *d, uint32_t id);
uint32_t qd_decoder_generated(const qd_decoder *d);
// The trunk residual of the last fed row after qd_decoder_speculate (8192
// BF16 values), valid until the next run.
const uint16_t *qd_decoder_last_hidden(const qd_decoder *d);
// Continue a sequence: the next qd_decoder_prefill first folds hidden (the
// residual of the row before its first ID, 8192 BF16 values) into the head
// with that first ID. NULL clears it.
void qd_decoder_carry(qd_decoder *d, const uint16_t *hidden);

// Draft from the context in qd_decoder_speculate (batched verification
// only): when the last gram (1-64) IDs occurred before, verify up to limit
// (1 to QD_VERIFY_ROWS - 1) of the IDs that followed instead of the head's
// drafts. ids (count) is the prompt; capacity bounds prompt plus output. gram
// 0 turns it off. Set it before qd_decoder_prewarm to encode the copy blocks'
// shapes too.
int qd_decoder_copy(qd_decoder *d, uint32_t gram, uint32_t limit,
                    const uint32_t *ids, uint32_t count, uint32_t capacity);
// Copy blocks, copied drafts and accepted copied drafts since qd_decoder_copy.
void qd_decoder_copy_stats(const qd_decoder *d, uint32_t *stats);

// Checkpoint binding (src/checkpoint_bind.c), as ForwardDevice.bind_extents:
// each nonempty tensor of a component becomes a slice of a read-only file
// mapping or, if its offset is not 16-byte aligned and it is not part of a
// packed affine family, a sealed aligned copy. Derived bindings follow the
// checkpoint tensors: rows 512:640 of each indexer query-key projection
// ("<name>[512:640]") and, after qd_weights_align, aligned copies
// ("<name>@aligned").
typedef struct {
  const char *name, *shard;
  uint64_t offset, bytes; // file offset and size
  uint64_t rows;          // leading dimension
  uint32_t handle;
  uint32_t remainder; // address modulo 16 of a file-backed view, else 0
  uint32_t source;    // 1 + index of the tensor a derived binding views
  uint8_t mapped, quantized, dtype; // QD_TYPE_* in checkpoint.h
  uint32_t rank;
  uint64_t columns; // second dimension, or 0 for scalars and vectors
} qd_bound_tensor;
typedef struct {
  uint32_t handle;
  const char *shard;
  uint64_t offset, bytes;
} qd_bound_span;
typedef struct qd_weights qd_weights;
// component is QD_BACKBONE (0) or QD_MTP (1) from src/checkpoint.h.
qd_weights *qd_weights_bind(const char *directory, uint32_t component,
                            char *error, size_t error_size);
// For kernels requiring aligned typed loads, copy even misaligned packed
// families directly from the shard instead of keeping a second mapped view.
qd_weights *qd_weights_bind_typed(const char *directory, uint32_t component,
                                  char *error, size_t error_size);
// Bind only the selected typed tensors of an already validated checkpoint.
// The caller keeps the checkpoint open until the weights have been freed.
struct qd_checkpoint;
// As above with the packed-weight alignment rules and no selection filter.
qd_weights *qd_weights_bind_packed(const struct qd_checkpoint *checkpoint,
                                   uint32_t component, char *error, size_t error_size);
qd_weights *qd_weights_bind_selected(const struct qd_checkpoint *checkpoint,
                                      uint32_t component, int (*keep)(const char *),
                                      char *error, size_t error_size);
// Aligned copies of the byte-aligned tensors whose names contain pattern.
int qd_weights_align(qd_weights *w, const char *pattern, char *error,
                     size_t error_size);
// Frees the description; the buffers stay with the device.
void qd_weights_free(qd_weights *w);
uint32_t qd_weights_count(const qd_weights *w);
const qd_bound_tensor *qd_weights_tensor(const qd_weights *w, uint32_t i);
uint32_t qd_weights_spans(const qd_weights *w);
const qd_bound_span *qd_weights_span(const qd_weights *w, uint32_t i);
// Bind every tensor of w by name.
int qd_model_bind_weights(qd_model *m, const qd_weights *w);
// -1 if an op passes a byte-aligned weight through a slot outside its
// kernel's byte_reads mask. The decode loop checks each graph variant when it
// first encodes it; replays bind the same buffers.
int qd_check_ops(qd_model *m, const qd_op *ops, uint32_t count);
// Let qd_prepare create every state and I/O role left unbound (attention
// caches, recurrent state, PLE window, residuals, vocabulary outputs, the draft
// head's inputs and cache, and with batch the verification snapshots), each
// zero-filled at the size the graph reads. Without it a missing role fails.
void qd_model_own_state(qd_model *m, int batch);
// Zero every buffer qd_prepare created, as when it created them. The device
// must be idle.
int qd_model_reset_state(qd_model *m);
// qd_bind for a weight whose address is remainder modulo 16.
int qd_bind_weight(qd_model *m, const char *name, uint32_t handle,
                   uint64_t size, uint32_t remainder);

