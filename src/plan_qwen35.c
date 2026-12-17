// Qwen3.5 memory plan (src/qwen35.c): its own binder maps 8-byte aligned
// tensors in spans of at most 1 GiB that need not be contiguous.
#include "model_plan_internal.h"
#include "qwen35.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// A loop sidecar (ACE-Music's LM; src/qwen35_config.c q35_loop_load): layers
// layout[0] .. layout[0] + layout[1] - 1 run depth times, each visit with its
// own state, and loop/ adds weights and an initial state that caps positions.
typedef struct {
  int present;
  uint32_t layout[3], depth;
  uint64_t rows, bytes, largest;
} loop_info;

static int read_loop(const char *dir, loop_info *l, char *error, size_t size) {
  memset(l, 0, sizeof *l);
  char path[4096];
  struct stat st;
  snprintf(path, sizeof path, "%s/loop/config.json", dir);
  if (stat(path, &st))
    return 0;
  json_t *root = json_load_file(path, 0, NULL), *layout = json_object_get(root, "layout");
  int ok = json_is_array(layout) && json_array_size(layout) == 3;
  for (size_t i = 0; ok && i < 3; ++i) {
    json_t *v = json_array_get(layout, i);
    ok = json_is_integer(v) && json_integer_value(v) > 0 && json_integer_value(v) <= 4096;
    if (ok)
      l->layout[i] = (uint32_t)json_integer_value(v);
  }
  json_t *depth = json_object_get(root, "depth");
  l->depth = json_is_integer(depth) ? (uint32_t)json_integer_value(depth) : 1;
  json_decref(root);
  // The engine's override (src/qwen35.c).
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  if (env && *env) {
    char *end;
    unsigned long d = strtoul(env, &end, 10);
    l->depth = *end ? 0 : (uint32_t)d;
  }
  if (!ok || l->depth < 1 || l->depth > 3) {
    snprintf(error, size, "%s: unsupported loop layout or depth", path);
    return -1;
  }
  static const char *const files[] = {"weights", "initial_state"};
  for (size_t i = 0; i < 2; ++i) {
    snprintf(path, sizeof path, "%s/loop/%s.safetensors", dir, files[i]);
    if (stat(path, &st)) {
      snprintf(error, size, "%s is missing", path);
      return -1;
    }
    l->bytes += qd_pg((uint64_t)st.st_size);
    l->largest = qd_max64(l->largest, qd_pg((uint64_t)st.st_size));
  }
  // Positions: rows of the initial_state tensor.
  FILE *f = fopen(path, "rb");
  uint64_t n = 0;
  char *header = NULL;
  if (f && fread(&n, 8, 1, f) == 1 && n && n < (64u << 20) && (header = malloc(n + 1)) &&
      fread(header, 1, n, f) == n) {
    header[n] = 0;
    json_t *h = json_loads(header, 0, NULL);
    json_t *shape = json_object_get(json_object_get(h, "initial_state"), "shape");
    if (json_array_size(shape) == 2 && json_is_integer(json_array_get(shape, 0)))
      l->rows = (uint64_t)json_integer_value(json_array_get(shape, 0));
    json_decref(h);
  }
  free(header);
  if (f)
    fclose(f);
  if (!l->rows) {
    snprintf(error, size, "%s: cannot read initial_state rows", path);
    return -1;
  }
  l->present = 1;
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

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  loop_info loop;
  if (read_loop(s->directory, &loop, error, size))
    return -1;
  p->weights += loop.bytes;
  p->largest_buffer = qd_max64(p->largest_buffer, loop.largest);
  uint32_t total = qd_checkpoint_count(s->checkpoint), n = 0;
  item *t = malloc((total ? total : 1) * sizeof *t);
  if (!t) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *x = qd_checkpoint_tensor(s->checkpoint, i);
    if (x->component == QD_BACKBONE && x->bytes)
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
  return 0;
}

// Elements per prefill row in the scratch pool (src/qwen35.c forward): the
// pool shares buffers of equal size, so each size needs its base count plus
// the larger of what a linear or an attention visit takes.
typedef struct {
  uint64_t hidden, inter, conv, value, v_heads, q, kv;
  int loop;
} q35_widths;

static uint64_t row_elements(const q35_widths *w) {
  enum { N = 12 };
  uint64_t size[N] = {0}, base[N] = {0}, kind[2][N] = {{0}};
  int n = 0;
#define TAKE(where, s, c)                                                      \
  do {                                                                         \
    int i_ = 0;                                                                \
    while (i_ < n && size[i_] != (s))                                          \
      ++i_;                                                                    \
    if (i_ == n && n < N)                                                      \
      size[n++] = (s);                                                         \
    if (i_ < N)                                                                \
      (where)[i_] += (c);                                                      \
  } while (0)
  TAKE(base, w->hidden, 3 + (w->loop ? 1 : 0)); // xa, xb, hn (+ loop write)
  for (int k = 0; k < 2; ++k) {
    // mixer output, hn2 and down (+ the loop projection), and the MLP.
    TAKE(kind[k], w->hidden, 3 + (w->loop ? 1 : 0));
    TAKE(kind[k], w->inter, 3);
  }
  TAKE(kind[0], w->conv, 2);
  TAKE(kind[0], w->value, 3);
  TAKE(kind[0], w->v_heads, 2);
  TAKE(kind[1], 2 * w->q, 1);
  TAKE(kind[1], w->kv, 3);
  TAKE(kind[1], w->q, 3);
#undef TAKE
  uint64_t total = 0;
  for (int i = 0; i < n; ++i)
    total += size[i] * (base[i] + qd_max64(kind[0][i], kind[1][i]));
  return total;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layer_types");
  loop_info loop;
  if (read_loop(s->directory, &loop, error, size))
    return -1;
  // Layer kinds as the engine decides them (src/qwen35_config.c): layer i is
  // full attention when (i + 1) % full_attention_interval == 0, or as
  // layer_types lists. Each loop visit has its own state.
  uint64_t layers = json_is_array(types) ? json_array_size(types)
                                         : qd_plan_uint(t, "num_hidden_layers", 0),
           interval = qd_plan_uint(t, "full_attention_interval", 4), linear = 0, full = 0;
  for (uint64_t i = 0; interval && i < layers; ++i) {
    const char *kind = json_is_array(types) ? json_string_value(json_array_get(types, i)) : NULL;
    int attention = kind ? !strcmp(kind, "full_attention") : (i + 1) % interval == 0;
    uint64_t visits = loop.present && i >= loop.layout[0] &&
                              i < (uint64_t)loop.layout[0] + loop.layout[1]
                          ? loop.depth
                          : 1;
    if (attention)
      full += visits;
    else if (!kind || !strcmp(kind, "linear_attention"))
      linear += visits;
  }
  if (loop.present)
    p->max_capacity = (uint32_t)qd_min64(p->max_capacity, loop.rows);
  uint64_t kernel = qd_plan_uint(t, "linear_conv_kernel_dim", 0),
           kh = qd_plan_uint(t, "linear_num_key_heads", 0),
           kd = qd_plan_uint(t, "linear_key_head_dim", 0),
           vh = qd_plan_uint(t, "linear_num_value_heads", 0),
           vd = qd_plan_uint(t, "linear_value_head_dim", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           heads = qd_plan_uint(t, "num_attention_heads", 0),
           hidden = qd_plan_uint(t, "hidden_size", 0),
           inter = qd_plan_uint(t, "intermediate_size", 0),
           hd = qd_plan_uint(t, "head_dim", heads ? hidden / heads : 0),
           vocab = qd_plan_uint(t, "vocab_size", 0);
  if (!full || !kernel || !kh || !kd || !vh || !vd || !nkv || !hd || !vocab || !hidden ||
      !inter || !heads) {
    snprintf(error, size, "%s: incomplete Qwen3.5 text_config", s->directory);
    return -1;
  }
  uint64_t c = o->capacity, k = o->chunk;
  uint64_t layer_kv = qd_pg(nkv * c * hd * 2);
  p->kv = 2 * full * layer_kv;
  p->per_position = 2 * full * nkv * hd * 2;
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);
  p->state = linear * (qd_pg((kernel - 1) * (2 * kh * kd + vh * vd) * 2) +
                       qd_pg(vh * vd * kd * 4)) +
             2 * qd_pg(4 * k) + qd_pg(256) + qd_pg(2 * vocab) +
             qd_pg((vocab + 4095) / 4096 * 8) + qd_pg(64) + qd_pg((vocab + 31) / 32 * 4) +
             (1u << 20);
  // Graph scratch fitted at chunks 512 and 2,048 on Qwen3.5 4B
  // (docs/memory-planning.md); the per-row part scales with the pool's widths.
  static const q35_widths calibrated = {2560, 9216, 2 * 16 * 128 + 32 * 128, 32 * 128, 32,
                                        16 * 256, 4 * 256, 0};
  q35_widths w = {hidden, inter, 2 * kh * kd + vh * vd, vh * vd, vh, heads * hd, nkv * hd,
                  loop.present};
  p->scratch = (uint64_t)(636203.0 + 149674.7 * (double)k * (double)row_elements(&w) /
                                         (double)row_elements(&calibrated));
  return 0;
}

// q35_open's checks before Metal: config, loop sidecar and tensor manifest.
static int validate(const char *directory, char *error, size_t size) {
  q35_config *c = calloc(1, sizeof *c);
  q35_loop *l = calloc(1, sizeof *l);
  q35_manifest *m = calloc(1, sizeof *m);
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  uint32_t depth = env && *env ? (uint32_t)strtoul(env, NULL, 10) : 0;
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

const qd_family_planner qd_plan_qwen35 = {weights, runtime, validate};
