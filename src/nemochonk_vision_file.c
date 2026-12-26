// See nemochonk_vision_file.h. No tensor payload is needed for discovery.
#include "nemochonk_vision_file.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int label(const qg_file *g, const char *key, const char *value) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_STRING && !strcmp(k->val.str, value);
}

static int number(const qg_file *g, const char *key, uint32_t type, uint32_t value) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == type && k->val.u64 == value;
}

static int channel(void *context, uint64_t index, const qg_kv *k) {
  float *rgb = context;
  rgb[index] = (float)k->val.f64;
  return !isfinite(rgb[index]);
}

static int channels(const qg_file *g, const char *key, float *rgb) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_ARRAY && k->array_type == QG_META_FLOAT32 &&
         k->array_len == 3 && !qg_each(g, k, channel, rgb);
}

static int metadata(nkv_file *f, uint32_t type) {
  const qg_file *g = f->gguf;
  const qg_kv *eps = qg_find_kv(g, "clip.vision.attention.layer_norm_epsilon");
  const qg_kv *base = qg_find_kv(g, "clip.rope.freq_base");
  if (!eps || eps->type != QG_META_FLOAT32 || !base || base->type != QG_META_FLOAT32 ||
      !channels(g, "clip.vision.image_mean", f->mean) ||
      !channels(g, "clip.vision.image_std", f->std))
    return 0;
  f->epsilon = (float)eps->val.f64;
  f->theta = (float)base->val.f64;
  for (int i = 0; i < 3; ++i)
    if (f->std[i] <= 0.0f || f->std[i] > 1.0f || f->mean[i] < 0.0f || f->mean[i] > 1.0f)
      return 0;
  return f->epsilon == 1e-5f && f->theta == 10000.0f &&
         label(g, "general.architecture", "clip") && label(g, "general.type", "mmproj") &&
         label(g, "general.name", "NemoChonk Nano 95B A7B Preview") &&
         label(g, "clip.projector_type", "pixtral") &&
         label(g, "clip.vision.image_resize_algo", "bicubic_opencv") &&
         number(g, "general.file_type", QG_META_UINT32, type == QG_TYPE_Q8_0 ? 7 : 32) &&
         number(g, "clip.has_vision_encoder", QG_META_BOOL, 1) &&
         number(g, "clip.use_silu", QG_META_BOOL, 1) &&
         number(g, "clip.vision.image_size", QG_META_UINT32, NKV_MAX_SIDE) &&
         number(g, "clip.vision.preproc_image_size", QG_META_UINT32, NKV_MAX_SIDE) &&
         number(g, "clip.vision.patch_size", QG_META_UINT32, NKV_PATCH) &&
         number(g, "clip.vision.spatial_merge_size", QG_META_UINT32, NKV_MERGE) &&
         number(g, "clip.vision.embedding_length", QG_META_UINT32, NKV_WIDTH) &&
         number(g, "clip.vision.feed_forward_length", QG_META_UINT32, NKV_FF) &&
         number(g, "clip.vision.projection_dim", QG_META_UINT32, NKV_OUT) &&
         number(g, "clip.vision.block_count", QG_META_UINT32, NKV_BLOCKS) &&
         number(g, "clip.vision.attention.head_count", QG_META_UINT32, NKV_HEADS);
}

// GGUF puts the input axis first. Only the patch convolution has rank four.
static const qg_tensor *tensor(const qg_file *g, int layer, const char *suffix,
                               uint32_t type, uint32_t in, uint32_t out) {
  char name[80];
  if (layer >= 0) {
    snprintf(name, sizeof name, "v.blk.%d.%s.weight", layer, suffix);
    suffix = name;
  }
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    if (strcmp(t->name, suffix))
      continue;
    if (t->type != type || t->shape[0] != in)
      return NULL;
    if (in == NKV_PATCH)
      return t->dims == 4 && t->shape[1] == NKV_PATCH && t->shape[2] == 3 &&
                     t->shape[3] == out ? t : NULL;
    if (out)
      return t->dims == 2 && t->shape[1] == out ? t : NULL;
    return t->dims == 1 ? t : NULL;
  }
  return NULL;
}

static int bind_tensors(nkv_file *f, uint32_t type) {
  const qg_file *g = f->gguf;
  enum { D = NKV_WIDTH, F = NKV_FF, O = NKV_OUT };
  if (qg_tensor_count(g) != 7 + NKV_BLOCKS * 9)
    return -1;
  f->patch = tensor(g, -1, "v.patch_embd.weight", QG_TYPE_F32, NKV_PATCH, D);
  f->pre = tensor(g, -1, "v.pre_ln.weight", QG_TYPE_F32, D, 0);
  f->norm = tensor(g, -1, "mm.input_norm.weight", QG_TYPE_F32, D, 0);
  f->merge = tensor(g, -1, "mm.patch_merger.weight", QG_TYPE_F32, 4 * D, D);
  f->first = tensor(g, -1, "mm.1.weight", type, D, O);
  f->second = tensor(g, -1, "mm.2.weight", type, O, O);
  // The exported break vector is token 12 from the language embedding table.
  if (!f->patch || !f->pre || !f->norm || !f->merge || !f->first || !f->second ||
      !tensor(g, -1, "v.token_embd.img_break", QG_TYPE_F32, O, 0))
    return -1;
  for (int i = 0; i < NKV_BLOCKS; ++i) {
    nkv_layer *l = f->layers + i;
    l->ln1 = tensor(g, i, "ln1", QG_TYPE_F32, D, 0);
    l->q = tensor(g, i, "attn_q", type, D, D);
    l->k = tensor(g, i, "attn_k", type, D, D);
    l->v = tensor(g, i, "attn_v", type, D, D);
    l->o = tensor(g, i, "attn_out", type, D, D);
    l->ln2 = tensor(g, i, "ln2", QG_TYPE_F32, D, 0);
    l->gate = tensor(g, i, "ffn_gate", type, D, F);
    l->up = tensor(g, i, "ffn_up", type, D, F);
    l->down = tensor(g, i, "ffn_down", type, F, D);
    if (!l->ln1 || !l->q || !l->k || !l->v || !l->o || !l->ln2 || !l->gate ||
        !l->up || !l->down)
      return -1;
  }
  return 0;
}

void nkv_close(nkv_file *f) {
  if (f->fd >= 0)
    close(f->fd);
  qg_close(f->gguf);
  *f = (nkv_file){.fd = -1};
}

int nkv_open(nkv_file *f, const char *directory, char *error, size_t size) {
  *f = (nkv_file){.fd = -1};
  const char *choice = getenv("QUENCH_NEMO_PROJECTOR");
  if (choice && strcmp(choice, "q8_0") && strcmp(choice, "bf16")) {
    snprintf(error, size, "QUENCH_NEMO_PROJECTOR must be q8_0 or bf16");
    return -1;
  }
  char path[4096];
  struct stat st;
  uint32_t type = choice && !strcmp(choice, "bf16") ? QG_TYPE_BF16 : QG_TYPE_Q8_0;
  for (;;) {
    int n = snprintf(path, sizeof path, "%s/companions/mmproj-NemoChonk-Nano-95B-A7B-Preview-%s.gguf",
                     directory ? directory : "", type == QG_TYPE_Q8_0 ? "Q8_0" : "BF16");
    if (!directory || !*directory || n < 0 || (size_t)n >= sizeof path) {
      snprintf(error, size, "invalid NemoChonk model directory");
      return -1;
    }
    // Only an absent default permits fallback. Surface damaged files.
    if (choice || type == QG_TYPE_BF16 || !stat(path, &st) || errno != ENOENT)
      break;
    type = QG_TYPE_BF16;
  }
  f->gguf = qg_open(path, error, size);
  if (!f->gguf)
    return -1;
  if (!metadata(f, type) || bind_tensors(f, type)) {
    snprintf(error, size, "incompatible NemoChonk vision projector: %s", path);
    nkv_close(f);
    return -1;
  }
  f->fd = open(path, O_RDONLY | O_CLOEXEC);
  if (f->fd < 0 || fstat(f->fd, &st) || !S_ISREG(st.st_mode) ||
      (uint64_t)st.st_size != qg_file_bytes(f->gguf)) {
    snprintf(error, size, "cannot open NemoChonk vision projector: %s", path);
    nkv_close(f);
    return -1;
  }
  return 0;
}

int nk_vision_available(const char *directory) {
  nkv_file f;
  if (nkv_open(&f, directory, NULL, 0))
    return 0;
  nkv_close(&f);
  return 1;
}

int nkv_read(const nkv_file *f, const qg_tensor *t, float *dst) {
  // Expand forwards from the tail of the reused matrix buffer. Copy the
  // whole source block before writing since the last block overlaps itself.
  unsigned char *raw = (unsigned char *)dst + t->elements * sizeof(float) - t->bytes;
  if (qd_weight_read_one(f->fd, raw, qg_data_offset(f->gguf) + t->offset, t->bytes))
    return -1;
  if (t->type == QG_TYPE_BF16) {
    for (size_t i = 0; i < t->elements; i += 8) {
      uint16_t bits[8];
      uint32_t wide[8];
      memcpy(bits, raw + i * 2, sizeof bits);
      for (int j = 0; j < 8; ++j)
        wide[j] = (uint32_t)bits[j] << 16;
      memcpy(dst + i, wide, sizeof wide);
    }
  } else if (t->type == QG_TYPE_Q8_0) {
    // Preserve FP32 products here. qd_ggml_unpack would round them to BF16.
    for (size_t i = 0; i < t->elements; i += 32, raw += 34) {
      _Float16 scale;
      int8_t values[32];
      memcpy(&scale, raw, sizeof scale);
      memcpy(values, raw + 2, sizeof values);
      for (int j = 0; j < 32; ++j)
        dst[i + j] = (float)scale * (float)values[j];
    }
  }
  return 0;
}
