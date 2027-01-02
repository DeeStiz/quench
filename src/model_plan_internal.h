// Shared by src/model_plan.c and the per-family planners (src/plan_*.c).
#ifndef QUENCH_MODEL_PLAN_INTERNAL_H
#define QUENCH_MODEL_PLAN_INTERNAL_H

#include "checkpoint.h"
#include "model_plan.h"
#include "scratch_pool.h"

#include <jansson.h>

// Metal rounds each buffer, and each file mapping with its offset into the
// first page, to the 16 KiB page (stage_device.m).
#define QD_PLAN_PAGE 16384ull
static inline uint64_t qd_pg(uint64_t bytes) {
  return (bytes + QD_PLAN_PAGE - 1) / QD_PLAN_PAGE * QD_PLAN_PAGE;
}
static inline uint64_t qd_round_up(uint64_t x, uint64_t m) {
  return (x + m - 1) / m * m;
}
static inline uint64_t qd_max64(uint64_t a, uint64_t b) { return a > b ? a : b; }
static inline uint64_t qd_min64(uint64_t a, uint64_t b) { return a < b ? a : b; }

// A model as the planners see it.
typedef struct {
  const char *directory;
  const json_t *config; // config.json
  const json_t *text;   // its text_config, or config.json itself
  const qd_checkpoint *checkpoint;
  // What weights() read from files for the runtime() calls that follow: 0 at first,
  // QD_PLAN_MEMO bytes.
  void *memo;
} qd_plan_source;
enum { QD_PLAN_MEMO = 256 };

// Options after the family's server defaults are applied.
typedef struct {
  uint32_t capacity, chunk, depth, vocab_limit, copy_gram;
  uint32_t gpu_cores; // 0 when unknown (keeps reference 40-core split-K budgets)
  int nvfp4, batch_verify, dspark;
  const char *verifier; // resolved Qwen4 route, shared with the engine
  int int8_prefill; // prompt batches multiply 8-bit inputs (src/int8_prefill.h)
  const char *dflash_dir;
  uint32_t prompt, tokens; // one request (tokens at least 1), or prompt 0
  uint64_t expert_bytes; // memory for experts, the others on the SSD; 0 for all
  qd_plan_requant requant; // Mistral 5 only
} qd_plan_settings;

// Weights as one binder maps and copies them. duplicates are copied bytes
// that a mapped span's pages also cover: Metal counts them twice. buffers
// counts the Metal buffers (file mappings and copies) the binder creates.
typedef struct {
  uint64_t total, copies, duplicates, largest;
  uint32_t buffers;
} qd_bind_bytes;

// One tensor of a safetensors file, for binders that read files the
// checkpoint index does not list (DSpark's mtp.safetensors, DFlash2).
typedef struct {
  char *name;
  uint64_t offset, bytes; // absolute file offset
} qd_plan_tensor;

// A rule deciding whether a tensor binds in place (1) or is copied (0).
typedef int (*qd_map_rule)(const char *name, uint64_t offset, int quantized,
                           void *context);

// checkpoint_bind.c's binder over a checkpoint component: a tensor is read in
// place when its offset is 16-byte aligned or, untyped, when it is part of a
// quantized group, and copied otherwise. Spans hold only tensors read in place
// (QD_BIND_SPLIT_COPIES in bind_layout.h).
int qd_plan_bind_checkpoint(const qd_checkpoint *c, uint32_t component,
                            int typed, qd_bind_bytes *out);

// Match qd_weights_bind_selected for an aligned, filtered component.
int qd_plan_bind_selected(const qd_checkpoint *c, uint32_t component,
                           int (*keep)(const char *), qd_bind_bytes *out);

// The DFlash2 and DSpark loaders' layout over one safetensors file's tensors
// (sorted by offset here), with rule deciding which tensors map: a span covers
// its whole contiguous group, copies included (QD_BIND_WHOLE_GROUP).
int qd_plan_bind_file(qd_plan_tensor *tensors, uint32_t count, qd_map_rule rule,
                      void *context, qd_bind_bytes *out);

// Reads one safetensors header. 0, or -1 with a message.
int qd_plan_read_safetensors(const char *path, qd_plan_tensor **tensors,
                             uint32_t *count, char *error, size_t size);
void qd_plan_free_tensors(qd_plan_tensor *tensors, uint32_t count);

// config.json helpers: an unsigned field, or fallback when absent.
uint64_t qd_plan_uint(const json_t *object, const char *key, uint64_t fallback);
// Entries of a string array equal to value.
uint32_t qd_plan_count(const json_t *array, const char *value);

// Adds bytes to *field and tracks the plan's largest buffer.
static inline void qd_plan_add(qd_memory_plan *p, uint64_t *field, uint64_t bytes) {
  *field += bytes;
  if (bytes > p->largest_buffer)
    p->largest_buffer = bytes;
}

// Graph scratch. Nemotron-H, Qwen3.5 and Inkling-2 take it from
// src/scratch_pool.c, which creates buffers through a function its owner
// supplies. Their planners run the adapter's own graph builder over the steps
// an engine would take, on a pool whose buffers are only counted here, so the
// plan holds the requests the engine makes.
typedef struct {
  int handles;      // buffers created
  uint64_t metal;   // their bytes as Metal counts them, each rounded to the page
  uint64_t largest; // the largest of them
} qd_plan_counter;

// State handles in a planner's graph are QD_PLAN_HANDLE (a zero head output
// would be taken from scratch); the counted scratch handles follow it.
enum { QD_PLAN_HANDLE = 1 };

static inline int qd_plan_count_buffer(void *context, uint64_t bytes) {
  qd_plan_counter *c = context;
  c->metal += qd_pg(bytes);
  c->largest = qd_max64(c->largest, qd_pg(bytes));
  return QD_PLAN_HANDLE + ++c->handles;
}

// A pool for a planner: no limit, so a plan can report scratch past the
// engine's and qd_plan_fit refuses it.
static inline qd_scratch_pool qd_plan_pool(qd_plan_counter *c, int create_first) {
  return (qd_scratch_pool){.create = qd_plan_count_buffer,
                           .context = c,
                           .lowest_handle = create_first ? 0 : 1,
                           .create_first = create_first};
}

// The pool's total is the scratch_bytes the engine reports. Metal rounds each
// of its buffers up to the page; that excess counts as state.
static inline void qd_plan_take_scratch(qd_memory_plan *p, const qd_scratch_pool *pool,
                                        const qd_plan_counter *c) {
  p->scratch = pool->bytes;
  p->state += c->metal - pool->bytes;
  p->largest_buffer = qd_max64(p->largest_buffer, c->largest);
}

// The chunks an engine prefills a prompt in: rows of the chunk at start, and
// whether it is the last. Returns 0 when start is the prompt's end.
static inline uint32_t qd_plan_chunk_rows(const qd_plan_settings *o, uint32_t start,
                                          int *last) {
  uint32_t left = o->prompt - start, rows = left < o->chunk ? left : o->chunk;
  *last = rows == left;
  return rows;
}

typedef struct {
  // Weights (fills weights, weight_copies, draft_weights, largest_buffer,
  // host_bytes). Called once per distinct draft setting.
  int (*weights)(const qd_plan_source *s, const qd_plan_settings *o,
                 qd_memory_plan *p, char *error, size_t size);
  // Everything that depends on the settings: state, kv, scratch,
  // per_position (fills those fields; largest_buffer may grow).
  int (*runtime)(const qd_plan_source *s, const qd_plan_settings *o,
                 qd_memory_plan *p, char *error, size_t size);
  // The adapter's own CPU-only configuration check (optional): a checkpoint
  // the engine would refuse is unsupported however much memory there is.
  int (*validate)(const char *directory, char *error, size_t size);
  // The least and the most memory for experts (QD_CAP_SSD_EXPERTS); both 0 when
  // this checkpoint's cannot be read one at a time.
  int (*experts)(const qd_plan_source *s, uint64_t *least, uint64_t *all, char *error, size_t size);
} qd_family_planner;

extern const qd_family_planner qd_plan_qwen4, qd_plan_inkling2,
    qd_plan_nemotron_h, qd_plan_qwen35, qd_plan_gemma4, qd_plan_mistral5,
    qd_plan_muse_glimmer, qd_plan_lfm3, qd_plan_qwen4_exp, qd_plan_decoder,
    qd_plan_dory2;

#endif
