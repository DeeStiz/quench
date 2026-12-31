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
#include "exl3.h"
#include "ple_layout.h"
#include "qwen4_mlx.h"
#include "qwen4_park.h"
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = Q4_VOCAB_IDS };

static int contains(const char *s, const char *part) { return strstr(s, part) != NULL; }
static int ends_with(const char *s, const char *suffix) {
  size_t n = strlen(s), k = strlen(suffix);
  return n >= k && !strcmp(s + n - k, suffix);
}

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
  int exl3 = qd_exl3_config(s->config);
  for (uint32_t i = 0, n = qd_checkpoint_count(s->checkpoint); i < n; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (exl3 && qd_q4_exl3_bf16(t->name, t->dtype)) {
      if (t->component == QD_BACKBONE)
        converted(p, t->bytes);
      if (t->component == QD_MTP && o->depth)
        p->draft_weights += qd_pg(t->bytes);
    }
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
static uint64_t attention_layer(uint64_t c, uint64_t k_unit, uint64_t v_unit,
                                uint64_t *largest) {
  uint64_t kv_k = qd_pg(2 * c * k_unit), kv_v = qd_pg(2 * c * v_unit);
  *largest = qd_max64(*largest, qd_max64(kv_k, kv_v));
  uint64_t bytes = kv_k + kv_v + qd_pg(256 * c) + qd_pg(4 * c);
  if (c / 4 > 512) { // sparse attention's BF16 block bank (fused pool_normalize_bank)
    uint64_t w = qd_round_up((c + 3) / 4, 32);
    bytes += qd_pg(256 * w);
  }
  return bytes;
}

static uint64_t size_class(uint64_t bytes) {
  uint64_t c = 1;
  while (c < bytes)
    c <<= 1;
  return c;
}

typedef struct {
  uint32_t next;
  const char *arch;
} q4_plan_stage;

static int plan_buffer(void *ctx, size_t bytes) {
  (void)bytes;
  q4_plan_stage *st = ctx;
  return st->next < 1u << 24 ? (int)st->next++ : -1;
}

static void *plan_data(void *ctx, unsigned index) {
  q4_plan_stage *st = ctx;
  static uint8_t page[16384];
  return index && index < st->next ? page : NULL;
}

static const void *plan_mapped(void *ctx, unsigned index) {
  return plan_data(ctx, index);
}

static int plan_seal(void *ctx, unsigned index) {
  q4_plan_stage *st = ctx;
  return index && index < st->next ? 0 : -1;
}

static const char *plan_arch(void *ctx) {
  return ((q4_plan_stage *)ctx)->arch;
}

static int plan_bind_tensor(qd_model *m, q4_plan_stage *st, const char *name,
                            uint64_t bytes, uint32_t remainder) {
  int h = plan_buffer(st, (size_t)bytes);
  return h < 0 ? -1 : qd_bind_weight(m, name, (uint32_t)h, bytes, remainder);
}

// Compute exact graph scratch by running the real Qwen4 graph builder
// (src/decode_build*.c) on a counting hook backend. Returns 1 if the
// checkpoint headers do not bind (only allowed to fall back under
// QUENCH_PLAN_SKIP_ADAPTER_CHECK for incomplete synthetic test fixtures).
static int builder_scratch(const qd_plan_source *s, const qd_plan_settings *o,
                           uint64_t *out, char *error, size_t size) {
  qwen4_config cfg;
  if (qwen4_config_read(s->directory, &cfg, error, size))
    return 1;
  uint32_t eff_chunk = o->chunk < o->capacity ? o->chunk : o->capacity;
  int batch = (o->depth && o->batch_verify) || o->dflash_dir != NULL;
  q4_plan_stage st = {.next = 1, .arch = "applegpu_g17s"};
  qd_stage_hooks hooks = {
      .ctx = &st,
      .buffer = plan_buffer,
      .data = plan_data,
      .mapped_data = plan_mapped,
      .seal_buffer = plan_seal,
      .architecture = plan_arch,
  };
  qd_model *m =
      qd_model_new_hooks(o->capacity, cfg.layers, cfg.kinds, cfg.ple_layer, &hooks);
  if (!m) {
    snprintf(error, size, "cannot create Qwen4 planner graph");
    return -1;
  }
  int mlx = 0, scale = 0, rc = 0;
  int exl3 = qd_exl3_config(s->config);
  for (uint32_t i = 0, n = qd_checkpoint_count(s->checkpoint); i < n && !rc; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (t->component == QD_PLE && t->rows &&
        (ends_with(t->name, ".ngram_embedding.weight") ||
         (exl3 && ends_with(t->name, ".ngram_embedding.shard_0.trellis"))))
      rc = qd_model_set_ple_row(m, t->bytes / t->rows);
    if (t->component != QD_BACKBONE && !(o->depth && t->component == QD_MTP))
      continue;
    char renamed[320];
    const char *name = t->name;
    if (!qd_q4_valid_offsets(name, t->stored)) {
      snprintf(error, size, "unexpected expert offsets %s", name);
      qd_model_free(m);
      return 1;
    }
    if (t->component == QD_BACKBONE && qd_mlx_name(name)) {
      mlx = 1;
      scale |= contains(name, ".ple_embedding.ngram_embedding.weight_scale");
      snprintf(renamed, sizeof renamed, "language_model.%s", name);
      name = renamed;
      qd_mlx_copy copy;
      int conv = qd_mlx_layout(t->name, t->dtype, t->rank, t->rows, t->bytes, &copy);
      if (conv < 0) {
        rc = -1;
        break;
      }
      if (conv) {
        uint64_t bytes = copy.rows * copy.row_bytes;
        rc = plan_bind_tensor(m, &st, name, bytes, 0);
        if (!rc && copy.inject) {
          const char *at = strstr(name, "input_mix_weight_down.");
          if (at) {
            char other[360];
            snprintf(other, sizeof other, "%.*sblock_inject_weight%s",
                     (int)(at - name), name, strrchr(name, '.'));
            rc = plan_bind_tensor(m, &st, other, copy.inject * copy.row_bytes, 0);
          }
        }
        continue;
      }
    }
    uint64_t bytes = t->bytes;
    uint32_t remainder = (uint32_t)(t->offset % 16);
    if ((contains(name, ".linear_attn.in_proj_a.weight") ||
         contains(name, ".linear_attn.in_proj_b.weight")) &&
        t->dtype == QD_TYPE_U32 && t->rows == 32 && t->columns == 384) {
      bytes = 32u * Q4_HIDDEN;
      remainder = 0;
    }
    if (remainder && !quantized_group(s->checkpoint, t->name))
      remainder = 0; // binder copies unaligned non-quantized tensors
    rc = plan_bind_tensor(m, &st, name, bytes, remainder);
    if (!rc && (t->in_place || exl3)) {
      uint8_t dtype = exl3 && qd_q4_exl3_bf16(name, t->dtype) ? QD_TYPE_BF16 : t->dtype;
      qd_db_set_meta(m, name, dtype, t->rank, t->rows, t->columns);
    }
    if (!rc && contains(name, ".self_attn.indexer.index_qk_proj.") &&
        (ends_with(name, ".weight") || ends_with(name, ".scales") ||
         ends_with(name, ".biases")) &&
        t->rows >= 640 && t->bytes % t->rows == 0) {
      char sliced[360];
      snprintf(sliced, sizeof sliced, "%s[512:640]", name);
      uint64_t width = t->bytes / t->rows;
      uint32_t slice_rem = (uint32_t)((remainder + 512u * width) % 16);
      rc = plan_bind_tensor(m, &st, sliced, 128u * width, slice_rem);
    }
    if (!rc && contains(name, ".mlp.shared_expert.down_proj.") &&
        t->offset % 16 && quantized_group(s->checkpoint, t->name)) {
      char aligned[360];
      snprintf(aligned, sizeof aligned, "%s@aligned", name);
      rc = plan_bind_tensor(m, &st, aligned, bytes, 0);
    }
  }
  if (!rc && mlx && !scale) {
    char sname[160];
    snprintf(sname, sizeof sname,
             "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.weight_scale",
             cfg.ple_layer);
    rc = plan_bind_tensor(m, &st, sname, 2, 0);
  }
  if (!rc && o->dflash_dir) {
    qd_dflash_info draft;
    if (qd_dflash_read_config(o->dflash_dir, &draft, error, size)) {
      qd_model_free(m);
      return -1;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/model.safetensors", o->dflash_dir);
    qd_plan_tensor *dt = NULL;
    uint32_t dn = 0;
    if (qd_plan_read_safetensors(path, &dt, &dn, error, size)) {
      qd_model_free(m);
      return -1;
    }
    for (uint32_t i = 0; i < dn && !rc; ++i) {
      const char *raw =
          !strncmp(dt[i].name, "model.", 6) ? dt[i].name + 6 : dt[i].name;
      if (!strcmp(raw, "candidate_selector.predecessor_codebook") ||
          !strcmp(raw, "candidate_selector.successor_codebook"))
        continue;
      char dname[320];
      snprintf(dname, sizeof dname, "dflash.%s", raw);
      rc = plan_bind_tensor(m, &st, dname, dt[i].bytes, 0);
    }
    qd_plan_free_tensors(dt, dn);
    if (!rc)
      qd_model_dflash(m, draft.mask_token_id, draft.tap_layers);
  }
  if (rc || qd_model_max_rows(m, eff_chunk)) {
    snprintf(error, size, "%s", qd_error(m)[0] ? qd_error(m) : "bind failed");
    qd_model_free(m);
    return 1;
  }
  qd_model_long_attention(m, 32, 1);
  qd_model_fast_decode(m, 1);
  qd_model_int8_prefill(m, o->int8_prefill);
  if (!qd_model_rows_mtp(m, o->verifier, o->depth, batch, o->nvfp4))
    qd_model_matrix_verify(m, o->verifier && !strcmp(o->verifier, "matrix"));
  if (o->nvfp4)
    qd_model_quant_kv(m, o->nvfp4);
  if (batch)
    qd_model_deferred_delta(m, 1);
  qd_model_own_state(m, batch);
  if (qd_prepare(m)) {
    snprintf(error, size, "%s", qd_error(m));
    qd_model_free(m);
    return 1;
  }
  qd_op *ops = malloc((size_t)QD_MAX_OPS * sizeof *ops);
  if (!ops) {
    qd_model_free(m);
    snprintf(error, size, "out of memory");
    return -1;
  }
  uint32_t count = 0, starts[8], segments = 0;
  // Prefill chunks: exact prompt chunks when --prompt is given, otherwise
  // position 0, each sparse score size-class transition, and the final chunk.
  if (o->prompt) {
    for (uint32_t at = 0; !rc && at < o->prompt; at += eff_chunk) {
      uint32_t rows = o->prompt - at < eff_chunk ? o->prompt - at : eff_chunk;
      rc = qd_build_prefill_chunk(m, at, 0, rows, o->prompt - at - rows, ops,
                                  QD_MAX_OPS, &count);
    }
  } else {
    uint64_t seen_cls = 0;
    uint32_t band_cap = qd_index_band_bytes(eff_chunk, o->nvfp4);
    for (uint32_t at = 0; !rc && at < o->capacity; at += eff_chunk) {
      uint32_t rows = o->capacity - at < eff_chunk ? o->capacity - at : eff_chunk;
      uint64_t blocks = qd_round_up(((uint64_t)at + rows + 3) / 4, 32);
      uint64_t cls = size_class((uint64_t)rows * blocks * 4);
      if (cls > band_cap)
        cls = band_cap;
      int boundary = (at + rows == 32768);
      int last = at + rows >= o->capacity;
      if (at == 0 || cls != seen_cls || boundary || last) {
        rc = qd_build_prefill_chunk(m, at, 0, rows, o->capacity - at - rows, ops,
                                    QD_MAX_OPS, &count);
        seen_cls = cls;
      }
    }
    // Enumerate every reachable prefill tail width below min(eff_chunk, capacity)
    // so intermediate changes of kernel or scratch size class cannot exceed
    // the unrestricted plan. Packed experts still switch tiles at 64 rows.
    if (!rc) {
      uint32_t max_tail = eff_chunk < o->capacity ? eff_chunk : o->capacity;
      for (uint32_t tail = 1; tail < max_tail && !rc; ++tail) {
        uint32_t at = o->capacity - tail;
        rc = qd_build_prefill_chunk(m, at, 0, tail, 0, ops, QD_MAX_OPS, &count);
      }
    }
  }
  // Decode / verify steps at dense and (if reachable) sparse positions,
  // including every transition inside [prompt, prompt + tokens - 1].
  uint32_t max_pos = o->capacity > QD_VERIFY_ROWS ? o->capacity - QD_VERIFY_ROWS : 0;
  uint32_t pos_list[12] = {0}, npos = 0;
  if (o->prompt) {
    uint32_t p0 = o->prompt < max_pos ? o->prompt : max_pos;
    uint64_t end = (uint64_t)o->prompt + (o->tokens ? o->tokens - 1 : 0);
    uint32_t p1 = end < max_pos ? (uint32_t)end : max_pos;
    pos_list[npos++] = p0;
    static const uint32_t cuts[] = {2051, 2052, 4096, 8192, 16384, 32767, 32768, 65536};
    for (size_t i = 0; i < sizeof cuts / sizeof *cuts; ++i)
      if (cuts[i] > p0 && cuts[i] < p1 && npos < 11)
        pos_list[npos++] = cuts[i];
    if (p1 > p0 && npos < 12)
      pos_list[npos++] = p1;
  } else {
    pos_list[npos++] = max_pos > 1024 ? 1024 : max_pos;
    if (o->capacity > 2052 && max_pos > pos_list[0])
      pos_list[npos++] = max_pos;
  }
  for (uint32_t p = 0; p < npos && !rc; ++p) {
    uint32_t pos = pos_list[p];
    if (batch) {
      for (uint32_t rows = 1; rows <= QD_VERIFY_ROWS && !rc; ++rows) {
        if (pos + rows > o->capacity)
          break;
        qd_model_pending_delta(m, rows > 1 ? rows - 1 : 0);
        rc = qd_build_verify_rows(m, pos, 0, rows, ops, QD_MAX_OPS, &count);
      }
      qd_model_pending_delta(m, 0);
      if (!rc)
        rc = qd_build_restore(m, pos, 0, 1, ops, QD_MAX_OPS, &count);
    } else {
      rc = qd_build(m, pos < o->capacity ? pos : o->capacity - 1, 0, ops,
                    QD_MAX_OPS, &count);
    }
  }
  if (!rc && o->depth) {
    if (eff_chunk > 8)
      rc = qd_build_prime(m, 0, eff_chunk, 0, ops, QD_MAX_OPS, &count);
    if (!rc) {
      qd_block b = {.restore_count = 1,
                    .restore_position = pos_list[0],
                    .flush_delta = 1,
                    .fold_rows = 1,
                    .fold_offset = pos_list[0],
                    .predicts = o->depth,
                    .predict_offset = pos_list[0] + 1,
                    .vocab_limit = 32768};
      rc = qd_build_block(m, &b, ops, QD_MAX_OPS, &count, starts, &segments);
    }
  }
  if (!rc && o->dflash_dir) {
    rc = qd_build_dflash_commit(m, 0, eff_chunk, ops, QD_MAX_OPS, &count);
    if (!rc) {
      qd_dflash_block db = {.restore_count = 1,
                            .restore_position = pos_list[0],
                            .flush_delta = 1,
                            .commit_rows = 1,
                            .commit_position = pos_list[0],
                            .draft_prefix = pos_list[0],
                            .do_draft = 1};
      rc = qd_build_dflash_block(m, &db, ops, QD_MAX_OPS, &count, starts,
                                 &segments);
    }
  }
  free(ops);
  if (rc) {
    snprintf(error, size, "%s", qd_error(m)[0] ? qd_error(m) : "graph build failed");
    qd_model_free(m);
    return -1;
  }
  *out = qd_model_scratch_bytes(m);
  qd_model_free(m);
  return 0;
}

static uint64_t fitted_scratch(const qd_plan_source *s,
                               const qd_plan_settings *o, uint64_t c,
                               uint64_t k) {
  int trellis = 0;
  for (uint32_t i = 0, n = qd_checkpoint_count(s->checkpoint); i < n && !trellis; ++i)
    trellis = strstr(qd_checkpoint_tensor(s->checkpoint, i)->name, ".tq_words") != NULL;
  static const double rows_at[] = {43, 512, 2048},
                      bytes_at[] = {241975296.0, 294207488.0, 850739200.0};
  double scratch = bytes_at[0];
  for (int i = 1; i < 3; ++i)
    if ((double)k > rows_at[i - 1])
      scratch = bytes_at[i - 1] + (bytes_at[i] - bytes_at[i - 1]) *
                                      ((double)k - rows_at[i - 1]) / (rows_at[i] - rows_at[i - 1]);
  if ((double)k > rows_at[2])
    scratch = bytes_at[2];
  if (o->nvfp4)
    scratch -= 67108864.0 * (double)k / 2048.0;
  if (o->dflash_dir)
    scratch -= 1441792.0 * (double)k / 2048.0;
  if (trellis)
    scratch *= 1.4398;
  uint64_t base = size_class(k * 1024 * 4);
  uint64_t top = size_class(k * qd_round_up((c + 3) / 4, 32) * 4);
  uint64_t limit = qd_index_band_bytes(o->chunk, o->nvfp4);
  if (top > limit)
    top = limit;
  for (uint64_t pool = base * 2; pool <= top; pool *= 2)
    scratch += (double)pool;
  return (uint64_t)scratch;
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
  uint64_t c = o->capacity, k = o->chunk, largest = 0;
  uint64_t k_unit = qd_kv_k_row_bytes(o->nvfp4, 256u);
  uint64_t v_unit = qd_kv_v_row_bytes(o->nvfp4, 256u);
  p->kv = attention * attention_layer(c, k_unit, v_unit, &largest);
  uint64_t ignored = 0;
  p->per_position =
      (attention * attention_layer(c + 1024, k_unit, v_unit, &ignored) - p->kv + 1023) / 1024;
  p->largest_buffer = qd_max64(p->largest_buffer, largest);

  int snapshots = o->depth || o->dflash_dir;
  uint64_t state = linear * (2 * qd_pg(Q4_DELTA_CONV_STATE * 2) +
                             2 * qd_pg(Q4_DELTA_RECURRENT_STATE * 4));
  if (snapshots)
    state += linear * (qd_pg(QD_VERIFY_ROWS * Q4_DELTA_CONV_STATE * 2) +
                       2 * qd_pg(QD_VERIFY_ROWS * Q4_DELTA_QKV * 2) +
                       2 * qd_pg(QD_VERIFY_ROWS * Q4_LINEAR_VALUE_HEADS * 8));
  uint64_t rows = qd_max64(k, 8), tile = qd_round_up(rows, 32);
  uint64_t ple_row = QD_PLE_ROW_Q4;
  if (qd_exl3_config(s->config)) {
    qd_ple_tables tables;
    if (qd_ple_tables_read(s->directory, &tables, error, size))
      return -1;
    ple_row = tables.row;
    qd_ple_tables_free(&tables);
  }
  state += 2 * qd_pg(QD_PLE_HEADS * ple_row * rows);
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

  uint64_t built = 0;
  char berr[256] = "";
  int st = builder_scratch(s, o, &built, berr, sizeof berr);
  if (!st) {
    p->scratch = built;
    return 0;
  }
  if (st > 0 && getenv("QUENCH_PLAN_SKIP_ADAPTER_CHECK")) {
    p->scratch = fitted_scratch(s, o, c, k);
    return 0;
  }
  snprintf(error, size, "%s: %s", s->directory, berr[0] ? berr : "scratch plan failed");
  return -1;
}

// The engine's config.json checks (src/qwen4_config.c). The scratch fit above
// holds because they pin every dimension it depends on; the layers they
// leave open change only the per-layer counts in runtime().
static int validate(const char *directory, char *error, size_t size) {
  qwen4_config config;
  return qwen4_config_read(directory, &config, error, size);
}

const qd_family_planner qd_plan_qwen4 = {.weights = weights, .runtime = runtime, .validate = validate};
