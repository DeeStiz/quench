// Gemma 4 memory plan (src/gemma4.c state(), src/gemma4_moe.c): typed
// binding copies every unaligned tensor; scratch is the adapter's own list of
// buffers (src/gemma4_scratch.h).
#include "gemma4_config.h"
#include "gemma4_draft.h"
#include "verify_width.h"
#include "gemma4_scratch.h"
#include "gemma_media_memory.h"
#include "gemma_mmproj.h"
#include "model_plan_internal.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

// The most copied tokens a step checks. A draft model may write as many.
enum { COPY_LIMIT = 7 };

static qd_checkpoint *open_draft(const qd_plan_source *s, const char *directory, gemma4_draft *d,
                                 char *error, size_t size) {
  gemma4_config *c = calloc(1, sizeof *c);
  if (!c)
    snprintf(error, size, "out of memory");
  qd_checkpoint *ck = c && !gemma4_parse_config(s->directory, c, error, size)
                          ? gemma4_draft_open(directory, c, d, error, size) : NULL;
  free(c);
  return ck;
}

// A matrix that the loader packs, which the file has in BF16.
static int packed_bytes(void *context, qd_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  (void)name;
  qd_memory_plan *p = context;
  uint64_t n = (uint64_t)rows * columns, groups = qd_pg(n / w->group * 2u);
  qd_plan_add(p, &p->draft_weights, qd_pg(n * w->bits / 8u));
  p->draft_weights += 2 * groups;
  return 0;
}

static int draft_weights(const qd_plan_source *s, const char *directory, qd_memory_plan *p,
                         char *error, size_t size) {
  gemma4_draft d;
  qd_checkpoint *ck = open_draft(s, directory, &d, error, size);
  if (!ck)
    return -1;
  qd_bind_bytes b;
  int status = qd_plan_bind_selected(ck, QD_BACKBONE, gemma4_draft_keep(&d), &b);
  if (status)
    snprintf(error, size, "out of memory");
  else {
    p->draft_weights = b.total;
    p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
    if (!d.packed)
      gemma4_draft_matrices(&d, packed_bytes, p);
    // A draft always checks COPY_LIMIT rows. Save its scratch sizes
    // before closing the checkpoint so the context search can reuse them.
    size_t draft[G4D_BUFFERS];
    static_assert(sizeof draft <= QD_PLAN_MEMO);
    gemma4_draft_sizes(&d, COPY_LIMIT, draft);
    memcpy(s->memo, draft, sizeof draft);
  }
  qd_checkpoint_close(ck);
  return status;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_bind_bytes b;
  if (qd_plan_bind_selected(s->checkpoint, QD_BACKBONE, gemma4_loads, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  // The table of per-layer inputs is mapped outside Metal (src/gemma4_table.h).
  for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i)
    if (gemma4_is_table(qd_checkpoint_tensor(s->checkpoint, i)->name))
      p->host_bytes += qd_checkpoint_tensor(s->checkpoint, i)->bytes;
  return o->dflash_dir ? draft_weights(s, o->dflash_dir, p, error, size) : 0;
}

// What reading the longest input takes: with the encoder in the checkpoint, or
// for a GGUF model the one beside it. 0 for a model that only reads text.
static uint64_t media(const qd_plan_source *s, uint32_t hidden) {
  const json_t *v = json_object_get(s->config, "vision_config");
  uint64_t width = qd_plan_uint(v, "hidden_size", 0), heads = qd_plan_uint(v, "num_attention_heads", 0),
           ff = qd_plan_uint(v, "intermediate_size", 0);
  int unified = qd_plan_uint(v, "mm_embed_dim", 0) == GEM_WIDTH, found = 0;
  if (!v) {
    gemma_mmproj p;
    if (gemma_mmproj_open(&p, s->directory, hidden, NULL, 0))
      return 0;
    width = (uint64_t)p.width, ff = (uint64_t)p.ff, heads = p.head ? (uint64_t)(p.width / p.head) : 0;
    unified = p.unified;
    gemma_mmproj_close(&p);
  } else {
    for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint) && !found; ++i)
      found = !strcmp(qd_checkpoint_tensor(s->checkpoint, i)->name,
                      "embed_vision.embedding_projection.weight");
    if (!found)
      return 0;
  }
  if (unified)
    return gemma_project_bytes();
  if (!heads || !width || width > 65536 || ff > 65536)
    return 0; // the server takes no images for such a file
  size_t bytes[G4V_BUFFERS];
  uint64_t total = 0;
  gemma4_vit_sizes(width, width / heads, ff, hidden, G4V_MAX_SOFT, bytes);
  for (int i = 0; i < G4V_BUFFERS; ++i)
    total += qd_pg(bytes[i]);
  return total;
}

static void scratch(qd_memory_plan *p, uint64_t bytes) {
  if (!bytes)
    return;
  qd_plan_add(p, &p->scratch, qd_pg(bytes));
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layer_types");
  uint64_t layers = json_array_size(types), shared = qd_plan_uint(t, "num_kv_shared_layers", 0),
           inputs = qd_plan_uint(t, "hidden_size_per_layer_input", 0);
  uint64_t H = qd_plan_uint(t, "hidden_size", 0), FF = qd_plan_uint(t, "intermediate_size", 0),
           V = qd_plan_uint(t, "vocab_size", 0), heads = qd_plan_uint(t, "num_attention_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0), ghd = qd_plan_uint(t, "global_head_dim", hd),
           kvh = qd_plan_uint(t, "num_key_value_heads", 0),
           gkvh = qd_plan_uint(t, "num_global_key_value_heads", kvh),
           window = qd_plan_uint(t, "sliding_window", 0),
           positions = qd_plan_uint(t, "max_position_embeddings", 0);
  if (!layers || layers > GEMMA4_MAX_LAYERS || shared >= layers || inputs > 256 || !H || !FF ||
      !V || !heads || !hd || !kvh || !window) {
    snprintf(error, size, "%s: incomplete Gemma 4 text_config", s->directory);
    return -1;
  }
  if (positions && positions < p->max_capacity)
    p->max_capacity = (uint32_t)positions;
  uint32_t checked = o->copy_gram || o->dflash_dir ? COPY_LIMIT : 0; // tokens a step checks
  uint64_t c = o->capacity, k = qd_work_rows(o->chunk, checked + 1u, o->capacity);
  uint64_t ring = window + k - 1, sliding_slots = qd_min64(c, ring);
  uint64_t full_kv = qd_pg(c * ghd * gkvh * 2), sliding_kv = qd_pg(sliding_slots * hd * kvh * 2);
  // The last shared layers read the caches of earlier ones.
  uint64_t full = 0, sliding = 0;
  for (uint64_t i = 0; i + shared < layers; ++i) {
    const char *type = json_string_value(json_array_get(types, i));
    if (type && !strcmp(type, "full_attention"))
      ++full;
    else
      ++sliding;
  }
  p->kv = 2 * full * full_kv;
  p->state = 2 * sliding * sliding_kv; // sliding rings stop growing at the window
  p->per_position = 2 * full * ghd * gkvh * 2 + (c < ring ? 2 * sliding * hd * kvh * 2 : 0);
  p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(full_kv, sliding_kv));
  // The buffers state() and gemma4_moe_alloc create, from the adapter's lists.
  const json_t *moe = json_object_get(t, "enable_moe_block");
  uint64_t E = qd_plan_uint(t, "num_experts", 0), top = qd_plan_uint(t, "top_k_experts", 0),
           MF = qd_plan_uint(t, "moe_intermediate_size", 0);
  // The lists take the adapter's 32-bit widths; its loader holds them far lower.
  const uint64_t widths[] = {H, FF, V, heads, hd, ghd, kvh, gkvh, E, top, MF};
  int wide = 0;
  for (size_t i = 0; i < sizeof widths / sizeof *widths; ++i)
    wide |= widths[i] > UINT32_MAX;
  if (wide || heads * qd_max64(hd, ghd) > UINT32_MAX || kvh * hd > UINT32_MAX ||
      gkvh * ghd > UINT32_MAX || k * top > UINT32_MAX / 64) {
    snprintf(error, size, "%s: unsupported Gemma 4 text_config", s->directory);
    return -1;
  }
  gemma4_config g = {.enable_moe = json_is_true(moe),
                     .hidden = (uint32_t)H,
                     .ff = (uint32_t)FF,
                     .vocab = (uint32_t)V,
                     .heads = (uint32_t)heads,
                     .kv_heads = (uint32_t)kvh,
                     .global_kv_heads = (uint32_t)gkvh,
                     .head_dim = (uint32_t)hd,
                     .global_head_dim = (uint32_t)ghd,
                     .num_experts = (uint32_t)E,
                     .top_k = (uint32_t)top,
                     .moe_ff = (uint32_t)MF,
                     .layers = (uint32_t)layers,
                     .layer_inputs = (uint32_t)inputs,
                     .shared = (uint32_t)shared};
  if (json_is_true(json_object_get(t, "use_double_wide_mlp"))) {
    if (FF > UINT32_MAX / 2) {
      snprintf(error, size, "%s: unsupported Gemma 4 text_config", s->directory);
      return -1;
    }
    g.shared_ff = 2 * (uint32_t)FF;
  }
  if (inputs && (qd_affine_parse(json_object_get(s->config, "quantization"), GEMMA4_TABLE_NAME,
                                 NULL, &g.input_table, error, size) ||
                 gemma4_table_format(&g, s->checkpoint, error, size)))
    return -1;
  size_t bytes[GEMMA4_SCRATCH], moe_bytes[GEMMA4_MOE_SCRATCH];
  gemma4_scratch_sizes_for(&g, (uint32_t)k, o->capacity, checked, o->gpu_cores, bytes);
  p->scratch = 0;
  if (o->dflash_dir) {
    size_t draft[G4D_BUFFERS];
    memcpy(draft, s->memo, sizeof draft);
    for (uint32_t i = 0; i < G4D_BUFFERS; ++i)
      scratch(p, draft[i]);
    // A GGUF file's checked rows run as a short prompt chunk.
    int blocks = 0;
    for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i)
      blocks |= qd_checkpoint_tensor(s->checkpoint, i)->dtype >= QD_TYPE_GGML;
    if (blocks)
      bytes[GEMMA4_PARTIAL] =
          gemma4_row_part_bytes_for(&g, o->capacity, checked + 1u, o->gpu_cores);
  }
  for (uint32_t i = 0; i < GEMMA4_SCRATCH; ++i)
    scratch(p, bytes[i]);
  if (g.enable_moe) {
    gemma4_moe_scratch_sizes(&g, (uint32_t)k, moe_bytes);
    for (uint32_t i = 0; i < GEMMA4_MOE_SCRATCH; ++i)
      scratch(p, moe_bytes[i]);
  }
  if (o->int8_prefill) {
    size_t i8_c = 0, i8_s = 0;
    gemma4_int8_scratch_sizes(&g, (uint32_t)k, &i8_c, &i8_s);
    scratch(p, i8_c);
    scratch(p, i8_s);
  }
  p->media = media(s, g.hidden);
  p->state += 1u << 20; // small buffers (measured residual)
  return 0;
}

static int validate(const char *directory, char *error, size_t size) {
  gemma4_config *c = calloc(1, sizeof *c);
  qd_checkpoint *ck = NULL;
  if (!c)
    snprintf(error, size, "out of memory");
  int st = !c || gemma4_parse_config(directory, c, error, size) ||
           !(ck = qd_checkpoint_open(directory, error, size)) ||
           gemma4_table_format(c, ck, error, size) ||
           gemma4_validate_checkpoint(c, ck, error, size);
  qd_checkpoint_close(ck);
  free(c);
  return st ? -1 : 0;
}

const qd_family_planner qd_plan_gemma4 = {.weights = weights, .runtime = runtime, .validate = validate};
