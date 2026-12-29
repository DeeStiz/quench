// See gemma_mmproj.h. llama.cpp's converter renames the tensors, turns the patch
// matrices from RGB pixels into three colour planes and swaps the first two axes
// of the 12B's position table. The values stay what they were.
#include "gemma_mmproj.h"
#include "weight_read.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { PATCH = 16, MERGED = 48, POSITIONS = 10240, UNIFIED_WIDTH = 3840, UNIFIED_POSITIONS = 1120 };

typedef struct {
  const char *from, *to; // in the original, in the file
} part;

// Longer names come before the ones that they start with.
static const part k_names[] = {
    {"vision_tower.patch_embedder.input_proj.weight", "v.patch_embd.weight"},
    {"vision_tower.patch_embedder.position_embedding_table", "v.position_embd.weight"},
    {"vision_tower.std_", "v.std_"},
    {"embed_vision.embedding_projection.", "mm.input_projection."},
    {"embed_audio.embedding_projection.", "mm.a.input_projection."},
    {"vision_embedder.patch_dense.", "v.patch_embd."},
    {"vision_embedder.patch_ln1.", "v.patch_norm.1."},
    {"vision_embedder.patch_ln2.", "v.patch_norm.2."},
    {"vision_embedder.pos_norm.", "v.patch_norm.3."},
    {"vision_embedder.pos_embedding", "v.position_embd.weight"},
};

static const part k_norms[] = {
    {"input_layernorm.", "ln1."},
    {"post_attention_layernorm.", "attn_post_norm."},
    {"pre_feedforward_layernorm.", "ln2."},
    {"post_feedforward_layernorm.", "ffn_post_norm."},
    {"self_attn.q_norm.", "attn_q_norm."},
    {"self_attn.k_norm.", "attn_k_norm."},
};

static const part k_matrices[] = {
    {"self_attn.q_proj.", "attn_q."},  {"self_attn.k_proj.", "attn_k."},
    {"self_attn.v_proj.", "attn_v."},  {"self_attn.o_proj.", "attn_out."},
    {"mlp.gate_proj.", "ffn_gate."},   {"mlp.up_proj.", "ffn_up."},
    {"mlp.down_proj.", "ffn_down."},
};

enum { NAMES = sizeof k_names / sizeof *k_names, NORMS = sizeof k_norms / sizeof *k_norms,
       MATRICES = sizeof k_matrices / sizeof *k_matrices };

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static const qg_tensor *find(const gemma_mmproj *p, const char *name) {
  for (uint64_t i = 0; i < qg_tensor_count(p->gguf); ++i)
    if (!strcmp(qg_tensor_at(p->gguf, i)->name, name))
      return qg_tensor_at(p->gguf, i);
  return NULL;
}

// The rest of name after the entry of list that it starts with.
static const char *match(const part *list, int count, const char *name, const char **to) {
  for (int i = 0; i < count; ++i) {
    size_t n = strlen(list[i].from);
    if (!strncmp(name, list[i].from, n)) {
      *to = list[i].to;
      return name + n;
    }
  }
  return NULL;
}

static const qg_tensor *renamed(const gemma_mmproj *p, const char *name) {
  char stored[96];
  const char *to = "", *rest;
  int layer, at = 0;
  if (sscanf(name, "vision_tower.encoder.layers.%d.%n", &layer, &at) == 1 && at) {
    if (!(rest = match(k_norms, NORMS, name + at, &to))) {
      if (!(rest = match(k_matrices, MATRICES, name + at, &to)))
        return NULL;
      if (!strncmp(rest, "linear.", 7)) // the bounds of its input and output have no such part
        rest += 7;
    }
    snprintf(stored, sizeof stored, "v.blk.%d.%s%s", layer, to, rest);
  } else {
    if (!(rest = match(k_names, NAMES, name, &to)))
      return NULL;
    snprintf(stored, sizeof stored, "%s%s", to, rest);
  }
  return find(p, stored);
}

static int readable(uint32_t type) {
  return type == QG_TYPE_F32 || type == QG_TYPE_F16 || type == QG_TYPE_BF16;
}

// Reads values as they are in the file. The packed ones go to the end of out
// first, and widening from the front never passes them.
static int stored_values(const gemma_mmproj *p, const qg_tensor *t, uint64_t first, uint64_t count,
                         float *out) {
  if (!readable(t->type) || first > t->elements || count > t->elements - first)
    return -1;
  const uint64_t each = t->type == QG_TYPE_F32 ? 4 : 2;
  const uint8_t *raw = (uint8_t *)out + count * (4 - each);
  if (qd_weight_read_one(p->fd, (void *)raw, qg_data_offset(p->gguf) + t->offset + first * each,
                         count * each))
    return -1;
  for (uint64_t i = 0; each == 2 && i < count; ++i) {
    uint16_t bits;
    memcpy(&bits, raw + 2 * i, sizeof bits);
    if (t->type == QG_TYPE_BF16) {
      uint32_t wide = (uint32_t)bits << 16;
      memcpy(out + i, &wide, sizeof wide);
    } else {
      _Float16 half;
      memcpy(&half, &bits, sizeof half);
      out[i] = (float)half;
    }
  }
  return 0;
}

// Rows of three colour planes of side * side pixels become rows of RGB pixels.
static int join_planes(float *x, uint64_t count, int side) {
  const size_t pixels = (size_t)side * (size_t)side;
  float *row = malloc(3 * pixels * sizeof *row);
  for (uint64_t at = 0; row && at + 3 * pixels <= count; at += 3 * pixels) {
    for (size_t i = 0; i < pixels; ++i)
      for (size_t c = 0; c < 3; ++c)
        row[3 * i + c] = x[at + c * pixels + i];
    memcpy(x + at, row, 3 * pixels * sizeof *row);
  }
  int status = row ? 0 : -1;
  free(row);
  return status;
}

int gemma_mmproj_read(const gemma_mmproj *p, const char *name, uint64_t first, uint64_t count,
                      float *out) {
  const qg_tensor *t = renamed(p, name);
  if (!t)
    return -1;
  // These have another order in the file, so they are only read whole.
  const int planes = p->unified ? !strcmp(t->name, "v.patch_embd.weight") ||
                                      !strncmp(t->name, "v.patch_norm.1.", 15)
                                : !strcmp(t->name, "v.patch_embd.weight");
  const int table = p->unified && !strcmp(t->name, "v.position_embd.weight");
  if ((planes || table) && (first || count != t->elements))
    return -1;
  if (planes)
    return stored_values(p, t, 0, count, out) ||
           join_planes(out, count, p->unified ? MERGED : PATCH);
  if (!table)
    return stored_values(p, t, first, count, out);
  // [axis, position, width] becomes [position, axis, width].
  float *raw = malloc(count * sizeof *raw);
  int status = raw ? stored_values(p, t, 0, count, raw) : -1;
  for (size_t i = 0; !status && i < 2 * UNIFIED_POSITIONS; ++i)
    memcpy(out + (i % UNIFIED_POSITIONS * 2 + i / UNIFIED_POSITIONS) * UNIFIED_WIDTH,
           raw + i * UNIFIED_WIDTH, UNIFIED_WIDTH * sizeof *raw);
  free(raw);
  return status;
}

// ---- Checks -----------------------------------------------------------------

static const char *label(const qg_file *g, const char *key) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_STRING ? k->val.str : "";
}

static int number(const qg_file *g, const char *key) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_UINT32 && k->val.u64 <= INT_MAX ? (int)k->val.u64 : -1;
}

static int other_channel(void *value, uint64_t i, const qg_kv *k) {
  (void)i;
  return k->val.f64 != *(const double *)value;
}

static int channels(const qg_file *g, const char *key, double value) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_ARRAY && k->array_type == QG_META_FLOAT32 && k->array_len == 3 &&
         !qg_each(g, k, other_channel, &value);
}

// The settings that the encoders have in their code.
static int known_settings(gemma_mmproj *p) {
  const qg_file *g = p->gguf;
  const qg_kv *eps = qg_find_kv(g, "clip.vision.attention.layer_norm_epsilon");
  const qg_kv *pool = qg_find_kv(g, "clip.vision.projector.scale_factor");
  const char *type = label(g, "clip.vision.projector_type");
  if (!*type)
    type = label(g, "clip.projector_type");
  p->unified = !strcmp(type, "gemma4uv");
  if ((!p->unified && strcmp(type, "gemma4v")) || !eps || eps->type != QG_META_FLOAT32 ||
      (float)eps->val.f64 != 1e-6f || (pool && number(g, "clip.vision.projector.scale_factor") != 3) ||
      number(g, "clip.vision.patch_size") != PATCH || !channels(g, "clip.vision.image_mean", 0) ||
      !channels(g, "clip.vision.image_std", 1))
    return 0;
  p->width = number(g, "clip.vision.embedding_length");
  if (p->unified)
    return p->width == UNIFIED_WIDTH && p->out == UNIFIED_WIDTH;
  int heads = number(g, "clip.vision.attention.head_count");
  p->ff = number(g, "clip.vision.feed_forward_length");
  p->depth = number(g, "clip.vision.block_count");
  p->head = heads > 0 ? p->width / heads : 0;
  return (p->width == 768 && heads == 12 && p->ff == 3072 && p->depth == 16) ||
         (p->width == 1152 && heads == 16 && p->ff == 4304 && p->depth == 27);
}

// The first dimension that varies is the last one. A 0 ends the shape.
static int has(const gemma_mmproj *p, const char *name, const uint64_t shape[4], const char **bad) {
  const qg_tensor *t = find(p, name);
  uint32_t dims = 0;
  while (dims < 4 && shape[dims])
    ++dims;
  int ok = t && readable(t->type) && t->dims == dims;
  for (uint32_t i = 0; ok && i < dims; ++i)
    ok = t->shape[i] == shape[i];
  if (!ok)
    *bad = name;
  return ok;
}

#define HAS(name, ...) has(p, name, (const uint64_t[4]){__VA_ARGS__}, &missing)

static int all_tensors(const gemma_mmproj *p, char *error, size_t size) {
  static const char *const bounds[] = {"input_min", "input_max", "output_min", "output_max"};
  const uint64_t D = (uint64_t)p->width, F = (uint64_t)p->ff, O = (uint64_t)p->out;
  const char *missing = NULL;
  char name[96];
  uint64_t count;
  int ok = HAS("mm.input_projection.weight", D, O);
  if (p->unified) {
    count = 11;
    const uint64_t pixels = MERGED * MERGED * 3;
    ok = ok && HAS("mm.a.input_projection.weight", 640, O) &&
         HAS("v.patch_embd.weight", pixels, D) && HAS("v.patch_embd.bias", D) &&
         HAS("v.patch_norm.1.weight", pixels) && HAS("v.patch_norm.1.bias", pixels) &&
         HAS("v.patch_norm.2.weight", D) && HAS("v.patch_norm.2.bias", D) &&
         HAS("v.patch_norm.3.weight", D) && HAS("v.patch_norm.3.bias", D) &&
         HAS("v.position_embd.weight", D, UNIFIED_POSITIONS, 2);
  } else {
    const int small = p->width == 768; // these clip, the others standardize
    count = 3 + (small ? 0 : 2) + (uint64_t)p->depth * (NORMS + MATRICES * (small ? 5u : 1u));
    ok = ok && HAS("v.patch_embd.weight", PATCH, PATCH, 3, D) &&
         HAS("v.position_embd.weight", D, POSITIONS, 2) &&
         (small || (HAS("v.std_bias", D) && HAS("v.std_scale", D)));
    for (int l = 0; ok && l < p->depth; ++l) {
      for (int i = 0; ok && i < NORMS; ++i) {
        snprintf(name, sizeof name, "v.blk.%d.%sweight", l, k_norms[i].to);
        ok = HAS(name, i < 4 ? D : (uint64_t)p->head);
      }
      for (int i = 0; ok && i < MATRICES; ++i) {
        snprintf(name, sizeof name, "v.blk.%d.%sweight", l, k_matrices[i].to);
        ok = HAS(name, i == 6 ? F : D, i == 4 || i == 5 ? F : D);
        for (int b = 0; ok && small && b < 4; ++b) {
          snprintf(name, sizeof name, "v.blk.%d.%s%s", l, k_matrices[i].to, bounds[b]);
          ok = HAS(name, 1);
        }
      }
    }
  }
  if (!ok)
    return fail(error, size, "%s is missing or has another shape or type (F32, F16 and BF16 work)",
                missing);
  // A tensor without a name here would be a part of the encoder that is left out.
  // Only the audio encoder of E2B and E4B is.
  for (uint64_t i = 0; i < qg_tensor_count(p->gguf); ++i) {
    const char *n = qg_tensor_at(p->gguf, i)->name;
    count -= p->unified || (strncmp(n, "a.", 2) && strncmp(n, "mm.a.", 5));
  }
  return count ? fail(error, size, "it has tensors that Quench doesn't know") : 0;
}

// ---- Files ------------------------------------------------------------------

static int projector_name(const char *directory, char file[NAME_MAX + 1], char *error, size_t size) {
  DIR *d = opendir(directory);
  int found = 0;
  for (struct dirent *e; d && (e = readdir(d));) {
    size_t n = strlen(e->d_name);
    if (n < 11 || strncmp(e->d_name, "mmproj", 6) || strcmp(e->d_name + n - 5, ".gguf"))
      continue;
    if (found++) {
      const int before = strcmp(file, e->d_name) < 0;
      fail(error, size, "%s has more than one image projector (%s and %s); keep one", directory,
           before ? file : e->d_name, before ? e->d_name : file);
      break;
    }
    snprintf(file, NAME_MAX + 1, "%s", e->d_name);
  }
  if (d)
    closedir(d);
  if (!found)
    fail(error, size, "%s has no image projector (mmproj-*.gguf)", directory);
  return found == 1 ? 0 : found ? -1 : 1;
}

int gemma_mmproj_open(gemma_mmproj *p, const char *directory, uint32_t hidden, char *error,
                      size_t size) {
  char folder[PATH_MAX], path[PATH_MAX + NAME_MAX + 2], file[NAME_MAX + 1] = "", why[256];
  *p = (gemma_mmproj){.fd = -1, .out = hidden <= INT_MAX ? (int)hidden : -1};
  if (snprintf(folder, sizeof folder, "%s/companions", directory) >= (int)sizeof folder)
    return fail(error, size, "the path of the model is too long");
  int status = projector_name(folder, file, error, size);
  if (status)
    return status;
  snprintf(path, sizeof path, "%s/%s", folder, file);
  p->gguf = qg_open(path, why, sizeof why);
  struct stat st;
  if (!p->gguf)
    status = fail(error, size, "%s", why);
  else if (strcmp(label(p->gguf, "general.architecture"), "clip"))
    status = fail(error, size, "%s isn't an image projector", path);
  else if (number(p->gguf, "clip.vision.projection_dim") != p->out)
    status = fail(error, size, "%s belongs to another model: it makes rows of %d values, and this "
                               "one takes %d", path, number(p->gguf, "clip.vision.projection_dim"),
                  p->out);
  else if (!known_settings(p))
    status = fail(error, size, "%s has settings that Quench doesn't expect of Gemma 4", path);
  else if (all_tensors(p, why, sizeof why))
    status = fail(error, size, "%s: %s", path, why);
  else if ((p->fd = open(path, O_RDONLY | O_CLOEXEC)) < 0 || fstat(p->fd, &st) ||
           (uint64_t)st.st_size != qg_file_bytes(p->gguf))
    status = fail(error, size, "%s: %s", path, p->fd < 0 ? strerror(errno) : "it has changed");
  if (status)
    gemma_mmproj_close(p);
  return status;
}

void gemma_mmproj_close(gemma_mmproj *p) {
  if (p->fd >= 0)
    close(p->fd);
  qg_close(p->gguf);
  *p = (gemma_mmproj){.fd = -1};
}
