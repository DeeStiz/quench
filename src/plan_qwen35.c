// Qwen3.5 memory plan (src/qwen35.c): its own binder for safetensors maps
// 8-byte aligned tensors in spans of at most 1 GiB that need not be contiguous.
#include "model_plan_internal.h"
#include "exl3.h"
#include "plan_block_draft.h"
#include "verify_width.h"
#include "qwen35.h"
#include "qwen35_forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// Use the engine's visit schedule for both loop formats. Only the ACE
// initial-state table caps the number of token positions.
typedef struct {
  q35_loop schedule;
  uint64_t bytes, largest;
} loop_info;

static int read_loop(const char *dir, loop_info *l, char *error, size_t size) {
  memset(l, 0, sizeof *l);
  uint32_t depth = 0;
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  if (env && *env) {
    char *end;
    unsigned long d = strtoul(env, &end, 10);
    if (*end || d < 1 || d > 3) {
      snprintf(error, size, "QUENCH_LOOP_DEPTH must be 1, 2 or 3");
      return -1;
    }
    depth = (uint32_t)d;
  }
  if (q35_loop_load(dir, depth, &l->schedule, error, size))
    return -1;
  if (!l->schedule.present)
    return 0;
  const char *files[] = {l->schedule.loopres ? "loopres_adapter/adapter" : "loop/weights",
                         "loop/initial_state"};
  for (size_t i = 0; i < (l->schedule.loopres ? 1u : 2u); ++i) {
    char path[4096];
    struct stat st;
    snprintf(path, sizeof path, "%s/%s.safetensors", dir, files[i]);
    if (stat(path, &st)) {
      snprintf(error, size, "%s is missing", path);
      return -1;
    }
    l->bytes += qd_pg((uint64_t)st.st_size);
    l->largest = qd_max64(l->largest, qd_pg((uint64_t)st.st_size));
  }
  if (!l->schedule.loopres && !l->schedule.initial_rows) {
    snprintf(error, size, "%s: cannot read initial_state rows", dir);
    return -1;
  }
  return 0;
}

typedef struct {
  const char *shard;
  uint64_t offset, bytes;
} item;

static int by_place(const void *a, const void *b) {
  const item *x = a, *y = b;
  int s = strcmp(x->shard, y->shard);
  return s ? s : (x->offset > y->offset) - (x->offset < y->offset);
}

// What a draft must fit, after q35_open's checks of the options it needs.
static int draft_target(const qd_plan_source *s, const qd_plan_settings *o,
                        block_draft_target *target, char *error, size_t size) {
  q35_config c;
  loop_info loop;
  if (q35_config_load(s->directory, &c, error, size) || read_loop(s->directory, &loop, error, size))
    return -1;
  if (c.experts) {
    snprintf(error, size, "Qwen3.5 MoE takes no DFlash2 draft");
    return -1;
  }
  if (o->nvfp4 || loop.schedule.present) {
    snprintf(error, size, o->nvfp4 ? "Qwen3.5 drafts with --dflash require --kv-cache bf16"
                                   : "Qwen3.5 models with a loop take no DFlash2 draft");
    return -1;
  }
  *target = q35_draft_target(&c);
  return 0;
}

static int draft_weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                         char *error, size_t size) {
  block_draft_target target;
  if (!o->dflash_dir)
    return 0;
  return draft_target(s, o, &target, error, size) ||
                 qd_plan_draft_weights(o->dflash_dir, &target, p, error, size)
             ? -1
             : 0;
}

static int keep_gguf_non_paged(const char *name) {
  return !strstr(name, ".mtp.") && !strstr(name, ".mlp.switch_mlp.");
}

// GGUF and EXL3 both use the shared binder. Count additional EXL3 sign,
// norm and per-head decay buffers exactly as the engine allocates them.
static int shared_weights(const qd_plan_source *s, int exl3, int paged, qd_memory_plan *p,
                          char *error, size_t size) {
  qd_bind_bytes b;
  if (exl3 ? qd_plan_bind_selected(s->checkpoint, QD_BACKBONE, q35_exl3_keep, &b)
           : paged ? qd_plan_bind_selected(s->checkpoint, QD_BACKBONE, keep_gguf_non_paged, &b)
                   : qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (t->component != QD_BACKBONE || (exl3 && !q35_exl3_keep(t->name)) ||
        (paged && !keep_gguf_non_paged(t->name)))
      continue;
    uint64_t bytes = exl3 ? qd_exl3_sign_bytes(t) : 0;
    if (exl3 && q35_exl3_convert(t->name, t->rank, t->dtype))
      bytes = t->dtype == QD_TYPE_F32 ? t->bytes / 2 : t->bytes;
    if (t->dtype == QD_TYPE_BF16 && t->rank == 1 && strstr(t->name, ".A_log"))
      bytes = t->rows * sizeof(float);
    if (bytes) {
      b.total += qd_pg(bytes);
      b.copies += qd_pg(bytes);
      b.largest = qd_max64(b.largest, qd_pg(bytes));
      ++b.buffers;
    }
  }
  p->weights += b.total;
  p->weight_copies += b.copies;
  p->weight_duplicates += b.duplicates;
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  p->weight_buffers += b.buffers;
  return 0;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  loop_info loop;
  if (read_loop(s->directory, &loop, error, size))
    return -1;
  p->weights += loop.bytes;
  p->largest_buffer = qd_max64(p->largest_buffer, loop.largest);
  const char *file = qd_checkpoint_shard(s->checkpoint, 0);
  int exl3 = qd_exl3_config(s->config);
  int paged = !exl3 && o->expert_bytes != 0 && qd_plan_uint(s->text, "num_experts", 0) != 0;
  if (exl3 || (file && strlen(file) > 5 && !strcmp(file + strlen(file) - 5, ".gguf")))
    return shared_weights(s, exl3, paged, p, error, size) || draft_weights(s, o, p, error, size)
               ? -1
               : 0;
  uint32_t total = qd_checkpoint_count(s->checkpoint), n = 0;
  item *t = malloc((total ? total : 1) * sizeof *t);
  if (!t) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *x = qd_checkpoint_tensor(s->checkpoint, i);
    // MLX files keep a draft head under the text model's name. It is not loaded.
    if (x->component == QD_BACKBONE && x->bytes && !strstr(x->name, ".mtp.") &&
        (!paged || !strstr(x->name, ".mlp.switch_mlp.")))
      t[n++] = (item){qd_checkpoint_shard(s->checkpoint, x->shard), x->offset, x->bytes};
  }
  qsort(t, n, sizeof *t, by_place);
  for (uint32_t i = 0; i < n;) {
    uint32_t first = i;
    uint64_t start = t[i].offset, end = start + t[i].bytes;
    for (++i; i < n && !strcmp(t[i].shard, t[first].shard) &&
              t[i].offset + t[i].bytes - start <= (1ull << 30);
         ++i)
      end = t[i].offset + t[i].bytes;
    int mapped = 0;
    uint64_t copied = 0;
    for (uint32_t j = first; j < i; ++j)
      if (t[j].offset % 8 == 0) {
        mapped = 1;
      } else {
        copied += qd_pg(t[j].bytes);
        ++p->weight_buffers;
        p->largest_buffer = qd_max64(p->largest_buffer, qd_pg(t[j].bytes));
      }
    p->weights += copied;
    p->weight_copies += copied;
    if (mapped) {
      uint64_t span = qd_pg(start % QD_PLAN_PAGE + end - start);
      p->weights += span;
      p->weight_duplicates += copied;
      ++p->weight_buffers;
      p->largest_buffer = qd_max64(p->largest_buffer, span);
    }
  }
  free(t);
  return draft_weights(s, o, p, error, size);
}

// QUENCH_LOOP_DEPTH as the engine reads it (src/qwen35.c): 0 for the
// sidecar's own depth.
static uint32_t loop_depth(void) {
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  return env && *env ? (uint32_t)strtoul(env, NULL, 10) : 0;
}

// Copied drafts as q35_open takes them: NVFP4 KV decodes plainly.
static int copies(const qd_plan_settings *o) {
  return o->copy_gram && o->batch_verify && !o->nvfp4;
}

// Whether the engine keeps what verify blocks need, for drafts of either kind.
static int verifies(const qd_plan_settings *o) { return copies(o) || o->dflash_dir; }

// Graph scratch: the adapter's own graph builder (src/qwen35_forward.c) on a
// pool that only counts, over the steps an engine takes. A step's requests
// follow from its rows and its kind (prefill with or without the head, decode
// step, verify block), not from its position.
typedef struct {
  q35_forward f;
  qd_plan_counter counter;
  qd_op ops[Q35_MAX_OPS];
} q35_plan;

static int step(q35_plan *w, uint32_t start, uint32_t rows, int logits) {
  uint32_t count;
  return q35_forward_build(&w->f, start, rows, logits, w->ops, Q35_MAX_OPS, &count);
}

// Use the same packed types as bind_roles. In particular, different
// shared gate/up types require two temporary projections during a step.
static void gguf_mlp(const qd_checkpoint *checkpoint, q35_forward *f) {
  for (uint32_t i = 0; i < qd_checkpoint_count(checkpoint); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    unsigned layer;
    int start = 0;
    if (sscanf(t->name, "language_model.model.layers.%u.mlp.%n", &layer, &start) != 1 ||
        !start || layer >= f->c.layers)
      continue;
    q35_layer *l = &f->layer[layer];
    const char *name = t->name + start;
    qd_matrix m = {.weight = QD_PLAN_HANDLE, .scales = QD_PLAN_HANDLE, .biases = QD_PLAN_HANDLE,
                   .bits = t->in_place ? t->dtype : t->dtype == QD_TYPE_U32 ? 8u : 0u, .group = 64};
    if (!strcmp(name, "gate.weight"))
      l->experts.router = m;
    else if (!strcmp(name, "switch_mlp.gate_proj.weight"))
      l->experts.gate = m;
    else if (!strcmp(name, "switch_mlp.up_proj.weight"))
      l->experts.up = m;
    else if (!strcmp(name, "switch_mlp.down_proj.weight"))
      l->experts.down = m;
    else if (!strcmp(name, "shared_expert_gate.weight"))
      l->shared_gate = m;
    else if (!strcmp(name, "shared_expert.gate_proj.weight"))
      l->gate = m;
    else if (!strcmp(name, "shared_expert.up_proj.weight"))
      l->up = m;
    else if (!strcmp(name, "shared_expert.down_proj.weight"))
      l->down = m;
  }
}

static int scratch(const qd_plan_source *s, const qd_plan_settings *o, const block_draft *draft,
                   qd_memory_plan *p, char *error, size_t size) {
  q35_plan *w = calloc(1, sizeof *w);
  if (!w) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  q35_forward *f = &w->f;
  int st = q35_config_load(s->directory, &f->c, error, size) ||
           q35_loop_load(s->directory, loop_depth(), &f->loop, error, size);
  if (!st && f->c.experts) {
    if (f->loop.present || (copies(o) && !f->c.exl3 && !q35_forward_steps(f))) {
      snprintf(error, size, "%s", f->loop.present ? "Qwen3.5 MoE takes no loop sidecar"
                                                : "Qwen3.5 MoE copied drafts require decode kernels");
      st = -1;
    }
    // The affine path needs the weight format to select a kernel. EXL3
    // reserves its rotations and products from the config alone.
    if (!st && f->c.gguf)
      gguf_mlp(s->checkpoint, f);
    else if (!st && !f->c.exl3) {
      const qd_matrix packed = {.bits = 4, .group = 64};
      for (uint32_t i = 0; i < f->c.layers; ++i) {
        q35_layer *l = &f->layer[i];
        l->gate = l->up = l->down = l->shared_gate = packed;
        l->experts.router = l->experts.gate = l->experts.up = l->experts.down = packed;
      }
    }
  }
  if (!st) {
    f->visit_count = q35_visits(&f->c, &f->loop, f->visits);
    if (f->visit_count > QD_MAX_VISITS) {
      snprintf(error, size, "%s: too many logical layers", s->directory);
      st = -1;
    }
  }
  if (!st) {
    for (uint32_t i = 0; f->c.qwen3_next && i < qd_checkpoint_count(s->checkpoint); ++i) {
      const char *name = qd_checkpoint_tensor(s->checkpoint, i)->name;
      if (strstr(name, ".linear_attn.in_proj_qkvz.weight"))
        f->fused_qkvz = 1;
      if (strstr(name, ".linear_attn.in_proj_ba.weight"))
        f->fused_ba = 1;
    }
    f->split = o->expert_bytes && o->expert_bytes != QD_EXPERTS_ALL && f->c.experts && !f->c.exl3;
    f->int8_prefill = o->int8_prefill && !f->c.exl3;
    f->capacity = o->capacity;
    f->gpu_cores = o->gpu_cores;
    f->kv_q4 = o->nvfp4;
    f->io_ids = f->dummy = f->logits = f->pairs = f->token = f->allow = QD_PLAN_HANDLE;
    f->scratch = qd_plan_pool(&w->counter, 0);
    f->step = q35_forward_steps(f);
    f->draft = draft;
    // The graphs the engine builds when it opens.
    st = q35_forward_prime(f, o->chunk, verifies(o), w->ops, Q35_MAX_OPS);
    if (!st && o->prompt) {
      // One request: the prompt in chunks, then one row per further output ID.
      int last = 0;
      for (uint32_t at = 0, rows; !st && (rows = qd_plan_chunk_rows(o, at, &last)); at += rows)
        st = step(w, at, rows, last);
      if (!st && o->tokens > 1)
        st = step(w, o->prompt, 1, Q35_STEP);
    } else if (!st) {
      // A whole chunk and a decode step.
      st = step(w, 0, (uint32_t)qd_min64(o->chunk, o->capacity), 1) || step(w, 0, 1, Q35_STEP);
    }
    if (st)
      snprintf(error, size, "%s: %s", s->directory, f->error);
    else
      qd_plan_take_scratch(p, &f->scratch, &w->counter);
    qd_scratch_free(&f->scratch);
  }
  free(w);
  return st ? -1 : 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layer_types");
  loop_info loop;
  if (read_loop(s->directory, &loop, error, size))
    return -1;
  const q35_loop *schedule = &loop.schedule;
  // Layer kinds as the engine decides them (src/qwen35_config.c): layer i is
  // full attention when (i + 1) % full_attention_interval == 0, or as
  // layer_types lists. Each loop visit has its own state.
  uint64_t layers = json_is_array(types) ? json_array_size(types)
                                         : qd_plan_uint(t, "num_hidden_layers", 0),
           interval = qd_plan_uint(t, "full_attention_interval", 4), linear = 0, full = 0;
  for (uint64_t i = 0; interval && i < layers; ++i) {
    const char *kind = json_is_array(types) ? json_string_value(json_array_get(types, i)) : NULL;
    int attention = kind ? !strcmp(kind, "full_attention") : (i + 1) % interval == 0;
    uint64_t visits = schedule->present && i >= schedule->layout[0] &&
                              i < (uint64_t)schedule->layout[0] + schedule->layout[1]
                          ? schedule->depth
                          : 1;
    if (attention)
      full += visits;
    else if (!kind || !strcmp(kind, "linear_attention"))
      linear += visits;
  }
  if (schedule->present && !schedule->loopres)
    p->max_capacity = (uint32_t)qd_min64(p->max_capacity, schedule->initial_rows);
  uint64_t kernel = qd_plan_uint(t, "linear_conv_kernel_dim", 0),
           kh = qd_plan_uint(t, "linear_num_key_heads", 0),
           kd = qd_plan_uint(t, "linear_key_head_dim", 0),
           vh = qd_plan_uint(t, "linear_num_value_heads", 0),
           vd = qd_plan_uint(t, "linear_value_head_dim", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           heads = qd_plan_uint(t, "num_attention_heads", 0),
           hidden = qd_plan_uint(t, "hidden_size", 0),
           inter = qd_plan_uint(t, qd_plan_uint(t, "num_experts", 0)
                                       ? "shared_expert_intermediate_size" : "intermediate_size", 0),
           hd = qd_plan_uint(t, "head_dim", heads ? hidden / heads : 0),
           vocab = qd_plan_uint(t, "vocab_size", 0);
  if (!full || !kernel || !kh || !kd || !vh || !vd || !nkv || !hd || !vocab || !hidden ||
      !inter || !heads) {
    snprintf(error, size, "%s: incomplete Qwen3.5 text_config", s->directory);
    return -1;
  }
  if (o->nvfp4 && hd != 256) {
    snprintf(error, size, "%s: %s KV needs head_dim 256 (this checkpoint has %llu)",
             s->directory, qd_kv_display(o->nvfp4), (unsigned long long)hd);
    return -1;
  }
  // Cached rows (src/qwen35.c alloc_state): BF16, NVFP4, Q8 or K8V4.
  uint32_t k = qd_work_rows(o->chunk, verifies(o) ? Q35_VERIFY_ROWS : 1u, o->capacity);
  uint64_t c = o->capacity;
  uint64_t k_row = qd_kv_k_row_bytes(o->nvfp4, (uint32_t)hd);
  uint64_t v_row = qd_kv_v_row_bytes(o->nvfp4, (uint32_t)hd);
  uint64_t layer_k = qd_pg(nkv * c * k_row);
  uint64_t layer_v = qd_pg(nkv * c * v_row);
  p->kv = full * (layer_k + layer_v);
  p->per_position = full * nkv * (k_row + v_row);
  p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(layer_k, layer_v));
  p->state = linear * (qd_pg((kernel - 1) * (2 * kh * kd + vh * vd) * 2) +
                       qd_pg(vh * vd * kd * 4)) +
             2 * qd_pg(4 * k) + qd_pg(256) + qd_pg(2 * vocab) +
             qd_pg((vocab + 4095) / 4096 * 8) + qd_pg(64) + qd_pg((vocab + 31) / 32 * 4) +
             (1u << 20);
  // Drafts (src/qwen35.c alloc_state): per GatedDeltaNet visit the
  // state before a verify block and the block's qkv, conv, a and b rows;
  // eight logits rows and the per-row argmax. NVFP4 KV decodes plainly.
  if (verifies(o)) {
    uint64_t cd = 2 * kh * kd + vh * vd, rows = 8;
    p->state += linear * (qd_pg((kernel - 1) * cd * 2) + qd_pg(vh * vd * kd * 4) +
                          2 * qd_pg(rows * cd * 2) + 2 * qd_pg(rows * vh * 2)) +
                qd_pg(rows * 2 * vocab) - qd_pg(2 * vocab) + 2 * qd_pg(rows * 64 * 4) +
                qd_pg(rows * 4);
  }
  block_draft draft;
  block_draft_target target;
  if (o->dflash_dir &&
      (draft_target(s, o, &target, error, size) ||
       qd_plan_draft_state(o->dflash_dir, &target, o->capacity, o->chunk, &draft, p, error, size)))
    return -1;
  if (o->dflash_dir)
    draft.exl3 = qd_exl3_config(s->config);
  return scratch(s, o, o->dflash_dir ? &draft : NULL, p, error, size);
}

// q35_open's checks before Metal: config, loop sidecar and tensor manifest.
static int validate(const char *directory, char *error, size_t size) {
  q35_config *c = calloc(1, sizeof *c);
  q35_loop *l = calloc(1, sizeof *l);
  q35_manifest *m = calloc(1, sizeof *m);
  uint32_t depth = loop_depth();
  int st = !c || !l || !m ? (snprintf(error, size, "out of memory"), -1)
           : q35_config_load(directory, c, error, size) ||
                   q35_loop_load(directory, depth, l, error, size) ||
                   q35_manifest_check(directory, c, l, m, error, size)
               ? -1
               : 0;
  if (m)
    q35_manifest_free(m);
  free(c);
  free(l);
  free(m);
  return st;
}

static int has_expert_tensors(const qd_checkpoint *ck) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
    if (qd_moe_is_expert_tensor(qd_checkpoint_tensor(ck, i)->name))
      return 1;
  return 0;
}

static int q35_experts(const qd_plan_source *s, uint64_t *least, uint64_t *all, char *error,
                       size_t size) {
  *least = *all = 0;
  if (!has_expert_tensors(s->checkpoint))
    return 0;
  q35_config *c = calloc(1, sizeof *c);
  if (!c) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  int st = q35_config_load(s->directory, c, error, size);
  if (!st && c->experts && !c->exl3) {
    qd_moe_map m;
    st = q35_moe_map(c, s->checkpoint, NULL, &m, error, size);
    if (!st && m.files.layers) {
      *least = qd_expert_store_least(&m.files);
      *all = qd_expert_store_all(&m.files);
    }
    qd_moe_map_free(&m);
  }
  free(c);
  return st;
}

const qd_family_planner qd_plan_qwen35 = {
    .weights = weights, .runtime = runtime, .validate = validate, .experts = q35_experts};
