// Nemotron-H memory plan (src/nemotron_h.c).
#include "model_plan_internal.h"
#include "verify_width.h"
#include "nemotron_h.h"
#include "nemotron_h_graph.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

// Block kinds as the engine reads them (src/nemotron_h_config.c): 'M' Mamba,
// '*' attention, 'E' MoE; 0 for anything it does not run.
static char block_kind(const char *s) {
  if (!strcmp(s, "M") || !strcmp(s, "mamba") || !strcmp(s, "linear_attention") ||
      !strcmp(s, "conv"))
    return 'M';
  if (!strcmp(s, "*") || !strcmp(s, "attention") || !strcmp(s, "full_attention"))
    return '*';
  if (!strcmp(s, "E") || !strcmp(s, "moe"))
    return 'E';
  return 0;
}

// Counts Mamba and attention blocks from hybrid_override_pattern,
// layers_block_type or layer_types, as a string of letters or an array of
// names. Returns -1 when the list is missing or names an unsupported block.
static int count_blocks(const json_t *t, uint64_t *mamba, uint64_t *attention) {
  const json_t *pat = json_object_get(t, "hybrid_override_pattern");
  if (!pat || json_is_null(pat))
    pat = json_object_get(t, "layers_block_type");
  if (!pat || json_is_null(pat))
    pat = json_object_get(t, "layer_types");
  *mamba = *attention = 0;
  size_t n = json_is_string(pat) ? strlen(json_string_value(pat))
             : json_is_array(pat) ? json_array_size(pat)
                                  : 0;
  if (!n)
    return -1;
  for (size_t i = 0; i < n; ++i) {
    char one[2] = {0, 0};
    const char *name = one;
    if (json_is_string(pat))
      one[0] = json_string_value(pat)[i];
    else
      name = json_string_value(json_array_get(pat, i));
    char kind = name ? block_kind(name) : 0;
    if (!kind)
      return -1;
    *mamba += kind == 'M';
    *attention += kind == '*';
  }
  return 0;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  return 0;
}

// Graph scratch: the adapter's own graph builder (src/nemotron_h_graph.c) on
// a pool that only counts, over the steps an engine takes.
typedef struct {
  nh_graph g;
  qd_plan_counter counter;
  qd_op ops[NH_MAX_OPS];
} nh_plan;

static int step(nh_plan *w, uint64_t start, uint32_t rows, int logits) {
  uint32_t count;
  return nh_graph_forward(&w->g, (uint32_t)start, rows, logits, w->ops, NH_MAX_OPS, &count);
}

// Steps of rows each from first while they end by end, with the head. The
// position changes a step's requests only through the attention's split
// (nh_graph_parts), so one graph is built per split.
static int walk(nh_plan *w, uint64_t first, uint32_t rows, uint64_t end) {
  uint32_t built = UINT32_MAX;
  for (uint64_t start = first; rows && start + rows <= end; start += rows) {
    uint32_t parts = nh_graph_parts(&w->g, (uint32_t)start, rows);
    if (parts != built && step(w, start, rows, 1))
      return -1;
    built = parts;
  }
  return 0;
}

static int copies(const qd_plan_settings *o) {
  return o->copy_gram && o->batch_verify && !o->nvfp4;
}

static int scratch(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  nh_plan *w = calloc(1, sizeof *w);
  if (!w) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  char refused[512];
  int st = nh_config_load(s->directory, &w->g.c, refused, sizeof refused);
  if (st) {
    snprintf(error, size, "%s: %s", s->directory, refused);
  } else {
    nh_graph *g = &w->g;
    g->capacity = o->capacity;
    g->kv_cache_q4 = o->nvfp4;
    nh_graph_shape(g);
    g->io_ids = g->dummy = g->logits = g->winners = g->token = QD_PLAN_HANDLE;
    g->scratch = qd_plan_pool(&w->counter, 0);
    // The whole chunk's graph the engine builds when it opens.
    st = nh_graph_prime(g, o->chunk, copies(o), w->ops, NH_MAX_OPS);
    if (!st && o->prompt) {
      // One request: the prompt in chunks, then one row per further output ID.
      int last = 0;
      for (uint32_t at = 0, rows; !st && (rows = qd_plan_chunk_rows(o, at, &last)); at += rows)
        st = step(w, at, rows, last);
      if (!st)
        st = walk(w, o->prompt, 1, (uint64_t)o->prompt + o->tokens - 1);
    } else if (!st) {
      // Whole chunks from the start, and a decode step at every position.
      uint32_t rows = (uint32_t)qd_min64(o->chunk, o->capacity);
      st = walk(w, 0, rows, o->capacity) || walk(w, 0, 1, o->capacity);
    }
    if (st)
      snprintf(error, size, "%s: %s", s->directory, g->error);
    else
      qd_plan_take_scratch(p, &g->scratch, &w->counter);
    qd_scratch_free(&g->scratch);
  }
  free(w);
  return st ? -1 : 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text;
  uint64_t mamba, attention;
  if (count_blocks(t, &mamba, &attention)) {
    snprintf(error, size, "%s: config.json has no supported Nemotron-H block list", s->directory);
    return -1;
  }
  uint64_t heads = qd_plan_uint(t, "mamba_num_heads", 0),
           head_dim = qd_plan_uint(t, "mamba_head_dim", 0),
           groups = qd_plan_uint(t, "n_groups", 0),
           ssm = qd_plan_uint(t, "ssm_state_size", 0),
           kernel = qd_plan_uint(t, "conv_kernel", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0),
           vocab = qd_plan_uint(t, "vocab_size", 0);
  if (!mamba || !attention || !heads || !head_dim || !ssm || !kernel || !nkv || !hd || !vocab) {
    snprintf(error, size, "%s: incomplete Nemotron-H config.json", s->directory);
    return -1;
  }
  uint64_t c = o->capacity, k = qd_work_rows(o->chunk, copies(o) ? NH_VERIFY_ROWS : 1u, o->capacity);
  uint64_t conv = heads * head_dim + 2 * groups * ssm;
  uint64_t k_row = qd_kv_k_row_bytes(o->nvfp4, (uint32_t)hd);
  uint64_t v_row = qd_kv_v_row_bytes(o->nvfp4, (uint32_t)hd);
  uint64_t layer_k = qd_pg(nkv * c * k_row);
  uint64_t layer_v = qd_pg(nkv * c * v_row);
  p->kv = attention * (layer_k + layer_v);
  p->per_position = attention * nkv * (k_row + v_row);
  p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(layer_k, layer_v));
  p->state = mamba * (qd_pg((kernel - 1) * conv * 2) + qd_pg(heads * head_dim * ssm * 4)) +
             qd_pg(4 * k) + qd_pg(256) + qd_pg(2 * vocab) + qd_pg((vocab + 255) / 256 * 4) +
             qd_pg(64) + (1u << 20);
  // Copied drafts with BF16 KV (src/nemotron_h.c alloc_state): per Mamba2
  // layer the state before a verify block and the block's in_proj and conv
  // rows; eight logits rows and the per-row argmax.
  if (copies(o)) {
    uint64_t in_proj = heads * head_dim + conv + heads, rows = 8;
    p->state += mamba * (qd_pg((kernel - 1) * conv * 2) + qd_pg(heads * head_dim * ssm * 4) +
                         qd_pg(rows * in_proj * 2) + qd_pg(rows * conv * 2)) +
                qd_pg(rows * 2 * vocab) - qd_pg(2 * vocab) + 2 * qd_pg(rows * 64 * 4) +
                qd_pg(rows * 4);
  }
  return scratch(s, o, p, error, size);
}

static int validate(const char *directory, char *error, size_t size) {
  nh_config *c = calloc(1, sizeof *c);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : nh_config_load(directory, c, error, size);
  free(c);
  return st;
}

const qd_family_planner qd_plan_nemotron_h = {.weights = weights, .runtime = runtime, .validate = validate};
