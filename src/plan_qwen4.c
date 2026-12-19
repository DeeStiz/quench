// Qwen4 memory plan (src/engine.c, src/decode_build.c, src/dflash.c).
// Shapes the engine compiles in (src/qwen4_config.h): hidden 2048, vocabulary
// 248,320, DeltaNet conv 3x8192 BF16 and recurrent 32x128x128 FP32 state per
// linear layer. The layer count and the order of layer kinds come from
// config.json: weights follow the checkpoint's tensors, state and KV count
// the layers of each kind, and graph scratch does not depend on either
// (tests/qwen4_graph_test.c).
#include "decode_graph.h"
#include "dflash.h"
#include "qwen4_config.h"
#include "qwen4_mlx.h"
#include "qwen4_park.h"
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = Q4_VOCAB_IDS };

static int contains(const char *s, const char *part) { return strstr(s, part) != NULL; }

// checkpoint_bind.c mark_quantized for one tensor: trellis words, or the
// weight, scales or biases of a group whose X.scales and X.weight exist.
static int quantized_group(const qd_checkpoint *c, const char *name) {
  if (strstr(name, ".tq_words"))
    return 1;
  const char *dot = strrchr(name, '.');
  if (!dot || (strcmp(dot, ".weight") && strcmp(dot, ".scales") && strcmp(dot, ".biases")))
    return 0;
  size_t stem = (size_t)(dot + 1 - name);
  int scales = 0, weight = 0;
  for (uint32_t i = 0, n = qd_checkpoint_count(c); i < n && !(scales && weight); ++i) {
    const char *other = qd_checkpoint_tensor(c, i)->name;
    if (!strncmp(other, name, stem)) {
      scales |= !strcmp(other + stem, "scales");
      weight |= !strcmp(other + stem, "weight");
    }
  }
  return scales && weight;
}

static int dflash_rule(const char *name, uint64_t offset, int quantized, void *context) {
  (void)name, (void)quantized, (void)context;
  return offset % 16 == 0;
}

static void converted(qd_memory_plan *p, uint64_t bytes) {
  uint64_t pages = qd_pg(bytes);
  p->weights += pages;
  p->weight_copies += pages;
  ++p->weight_buffers;
  p->largest_buffer = qd_max64(p->largest_buffer, pages);
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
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
  int mlx = 0, scale = 0;
  for (uint32_t i = 0, n = qd_checkpoint_count(s->checkpoint); i < n; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (t->component != QD_BACKBONE)
      continue;
    if (qd_mlx_name(t->name)) {
      mlx = 1;
      scale |= contains(t->name, ".ple_embedding.ngram_embedding.weight_scale");
      qd_mlx_copy copy;
      int rc = qd_mlx_layout(t->name, t->dtype, t->rank, t->rows, t->bytes, &copy);
      if (rc < 0) {
        snprintf(error, size, "%s: unsupported mlx-lm tensor layout", t->name);
        return -1;
      }
      if (rc) {
        converted(p, copy.rows * copy.row_bytes);
        if (copy.inject)
          converted(p, copy.inject * copy.row_bytes);
      }
    }
    // qd_weights_align copies shared-expert down projections that were mapped
    // at an unaligned offset (quantized groups; other unaligned tensors were
    // already copied by the binder).
    if (contains(t->name, ".mlp.shared_expert.down_proj.") && t->offset % 16 &&
        quantized_group(s->checkpoint, t->name))
      p->weights += qd_pg(t->bytes), p->weight_copies += qd_pg(t->bytes), ++p->weight_buffers;
    // Trellis (oQ3h) gate projections are widened to 64 KiB.
    if ((contains(t->name, "in_proj_a.weight") || contains(t->name, "in_proj_b.weight")) &&
        t->dtype == QD_TYPE_U32 && t->rows == 32 && t->columns == 384)
      p->weights += 65536, p->weight_copies += 65536, ++p->weight_buffers;
  }
  if (mlx && !scale)
    converted(p, 2); // the folded PLE weight scale is bound as BF16 1
  p->host_bytes = qd_checkpoint_payload(s->checkpoint, QD_PLE);
  if (o->depth) {
    if (!qd_checkpoint_payload(s->checkpoint, QD_MTP)) {
      snprintf(error, size, "%s has no MTP head; plan with --mtp 0 or a DFlash2 draft",
               s->directory);
      return -1;
    }
    if (qd_plan_bind_checkpoint(s->checkpoint, QD_MTP, 0, &b)) {
      snprintf(error, size, "out of memory");
      return -1;
    }
    p->draft_weights += b.total;
    p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  }
  if (o->dflash_dir) {
    // The loader's own checks first (src/dflash_check.c): an unusable draft is
    // an error, not a plan.
    if (qd_dflash_check(o->dflash_dir, error, size))
      return -1;
    // The engine's tap check (src/engine.c): every tap layer must exist.
    qd_dflash_info draft;
    size_t layers = json_array_size(json_object_get(s->text, "layer_types"));
    if (layers && (qd_dflash_read_config(o->dflash_dir, &draft, error, size) ||
                   qwen4_config_taps((uint32_t)layers, draft.tap_layers, QD_DFLASH_TAPS,
                                     error, size)))
      return -1;
    char path[4096];
    snprintf(path, sizeof path, "%s/model.safetensors", o->dflash_dir);
    qd_plan_tensor *t, *bound;
    uint32_t n, kept = 0;
    if (qd_plan_read_safetensors(path, &t, &n, error, size))
      return -1;
    if (!(bound = calloc(n + 1, sizeof *bound))) {
      qd_plan_free_tensors(t, n);
      snprintf(error, size, "out of memory");
      return -1;
    }
    // The candidate selector's codebooks stay in host memory.
    for (uint32_t i = 0; i < n; ++i)
      if (!contains(t[i].name, "candidate_selector.predecessor_codebook") &&
          !contains(t[i].name, "candidate_selector.successor_codebook"))
        bound[kept++] = t[i];
      else
        p->host_bytes += t[i].bytes;
    int status = qd_plan_bind_file(bound, kept, dflash_rule, NULL, &b);
    free(bound);
    qd_plan_free_tensors(t, n);
    if (status) {
      snprintf(error, size, "out of memory");
      return -1;
    }
    p->draft_weights += b.total;
    p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  }
  return 0;
}

// One attention layer's caches at capacity c.
static uint64_t attention_layer(uint64_t c, uint64_t unit, uint64_t *largest) {
  uint64_t kv = qd_pg(2 * c * unit);
  *largest = qd_max64(*largest, kv);
  uint64_t bytes = 2 * kv + qd_pg(256 * c) + qd_pg(4 * c);
  if (c / 4 > 512) { // sparse attention's block bank
    uint64_t w = qd_round_up((c + 3) / 4, 32);
    bytes += 2 * qd_pg(256 * w) + qd_pg(4 * w);
  }
  return bytes;
}

static uint64_t size_class(uint64_t bytes) {
  uint64_t c = 1;
  while (c < bytes)
    c <<= 1;
  return c;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *types = json_object_get(s->text, "layer_types");
  uint64_t linear = qd_plan_count(types, "linear_attention");
  uint64_t attention = qd_plan_count(types, "full_attention") + (o->depth > 0);
  if (!linear || attention == (o->depth > 0)) {
    snprintf(error, size, "%s: config.json has no layer_types", s->directory);
    return -1;
  }
  uint64_t c = o->capacity, k = o->chunk, unit = o->nvfp4 ? 160 : 512, largest = 0;
  p->kv = attention * attention_layer(c, unit, &largest);
  uint64_t ignored = 0;
  p->per_position =
      (attention * attention_layer(c + 1024, unit, &ignored) - p->kv + 1023) / 1024;
  p->largest_buffer = qd_max64(p->largest_buffer, largest);

  int snapshots = o->depth || o->dflash_dir;
  uint64_t state = linear * (2 * qd_pg(Q4_DELTA_CONV_STATE * 2) +
                             2 * qd_pg(Q4_DELTA_RECURRENT_STATE * 4));
  if (snapshots)
    state += linear * (qd_pg(QD_VERIFY_ROWS * Q4_DELTA_CONV_STATE * 2) +
                       2 * qd_pg(QD_VERIFY_ROWS * Q4_DELTA_QKV * 2) +
                       2 * qd_pg(QD_VERIFY_ROWS * Q4_LINEAR_VALUE_HEADS * 8));
  uint64_t rows = qd_max64(k, 8), tile = qd_round_up(rows, 32);
  state += 2 * qd_pg(1280 * rows); // PLE packed rows
  static const uint64_t widths[] = {4, 16384, 4, 16384, 4096, 8, 4096, 16384, 16384};
  for (size_t i = 0; i < sizeof widths / sizeof *widths; ++i)
    state += qd_pg(tile * widths[i]);
  state += qd_pg(147456) + qd_pg(VOCAB * 2) + qd_pg((VOCAB + 255) / 256 * 4) +
           qd_pg(VOCAB / 32 * 4 + 4) + 3 * qd_pg(131072) + qd_pg(16384);
  for (uint64_t r = 3; r <= 8; ++r) // batched verification scores
    state += qd_pg(r * VOCAB * 2);
  if (o->depth)
    state += qd_pg(qd_max64(tile, 32) * 4) + qd_pg((k > 8 ? tile : 8) * 4) +
             2 * qd_pg(131072) + 3 * qd_pg(16384) + 7 * qd_pg(128);
  if (o->dflash_dir)
    state += 10 * qd_pg(2 * 2048 * 128 * 2) +
             qd_pg(qd_max64(64, qd_round_up(k, 64)) * 5 * 2048 * 2);
  state += 4u << 20; // constant slabs and small buffers (measured residual)
  p->state = state;

  // Graph scratch, fitted to measured allocations (docs/memory-planning.md):
  // affine checkpoints at chunks 512 and 2048; trellis words keep FP32
  // intermediates for every routed projection.
  int trellis = 0;
  for (uint32_t i = 0, n = qd_checkpoint_count(s->checkpoint); i < n && !trellis; ++i)
    trellis = strstr(qd_checkpoint_tensor(s->checkpoint, i)->name, ".tq_words") != NULL;
  // Pools round to powers of two, so small chunks keep a floor: measured
  // 241,975,296 bytes at 43 rows, 294,207,488 at 512 and 850,739,200 at
  // 2,048 (BF16 KV, MTP), interpolated between and held below 43 rows.
  static const double rows_at[] = {43, 512, 2048},
                      bytes_at[] = {241975296.0, 294207488.0, 850739200.0};
  double scratch = bytes_at[0];
  for (int i = 1; i < 3; ++i)
    if ((double)k > rows_at[i - 1])
      scratch = bytes_at[i - 1] + (bytes_at[i] - bytes_at[i - 1]) *
                                      ((double)k - rows_at[i - 1]) / (rows_at[i] - rows_at[i - 1]);
  if ((double)k > rows_at[2])
    scratch = bytes_at[2];
  // NVFP4 KV and DFlash2 save this much at 2,048 rows (one point each);
  // scale the saving down with the chunk rather than claim it unmeasured.
  if (o->nvfp4)
    scratch -= 67108864.0 * (double)k / 2048.0;
  if (o->dflash_dir)
    scratch -= 1441792.0 * (double)k / 2048.0;
  if (trellis) // oQ3h and oQ4h at 2,048 rows
    scratch *= 1.4398;
  // Sparse prefill's combined buffer takes a new power-of-two pool each time
  // the filled positions pass a size class (measured up to 4,096 positions).
  uint64_t base = size_class(k * 1024 * 4);
  uint64_t top = size_class(k * qd_round_up((c + 3) / 4, 32) * 4);
  // The fast path reuses one score buffer across bands throughout a chunk.
  uint64_t limit = qd_index_band_bytes(o->chunk, o->nvfp4);
  if (top > limit)
    top = limit;
  for (uint64_t pool = base * 2; pool <= top; pool *= 2)
    scratch += (double)pool;
  p->scratch = (uint64_t)scratch;
  return 0;
}

// The engine's config.json checks (src/qwen4_config.c). The scratch fit above
// holds because they pin every dimension it depends on; the layers they
// leave open change only the per-layer counts in runtime().
static int validate(const char *directory, char *error, size_t size) {
  qwen4_config config;
  return qwen4_config_read(directory, &config, error, size);
}

const qd_family_planner qd_plan_qwen4 = {weights, runtime, validate};
