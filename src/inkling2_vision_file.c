// See inkling2_vision_file.h.
#include "inkling2_vision_file.h"
#include "gguf_model.h"
#include "vision_tower.h"
#include "weight_read.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// The rows and columns of PROJ_OUT follow from the language model.
static const struct {
  const char *mlx, *gguf;
  uint32_t rows, columns;
} k_parts[I2V_PARTS] = {
    [I2V_CLASS] = {"embeddings.class_embedding", "v.class_embd", I2V_WIDTH, 1},
    [I2V_CLASS_POSITION] = {"embeddings.cls_position_embedding", "v.class_position_embd.weight",
                            I2V_WIDTH, 1},
    [I2V_PATCHES] = {"embeddings.patch_embedding.weight", "v.patch_embd.weight", I2V_WIDTH,
                     I2V_VALUES},
    [I2V_POSITIONS] = {"embeddings.position_embedding", "v.position_embd.weight",
                       I2V_GRID * I2V_GRID, I2V_WIDTH},
    [I2V_PRE] = {"pre_layernorm.weight", "v.pre_ln.weight", I2V_WIDTH, 1},
    [I2V_PRE_BIAS] = {"pre_layernorm.bias", "v.pre_ln.bias", I2V_WIDTH, 1},
    [I2V_PROJ_IN] = {"proj_in.weight", "mm.1.weight", I2V_FF, 4 * I2V_WIDTH},
    [I2V_PROJ_OUT] = {"proj_out.weight", "mm.2.weight", 0, I2V_FF},
#define PAIR(part, mlx_, gguf_, rows_, columns_)                                                   \
  [part] = {mlx_ ".weight", gguf_ ".weight", rows_, columns_},                                     \
  [part##_BIAS] = {mlx_ ".bias", gguf_ ".bias", rows_, 1}
    PAIR(I2V_NORM1, "layernorm_before", "ln1", I2V_WIDTH, 1),
    PAIR(I2V_Q, "self_attn.q_proj", "attn_q", I2V_WIDTH, I2V_WIDTH),
    PAIR(I2V_K, "self_attn.k_proj", "attn_k", I2V_WIDTH, I2V_WIDTH),
    PAIR(I2V_V, "self_attn.v_proj", "attn_v", I2V_WIDTH, I2V_WIDTH),
    PAIR(I2V_O, "self_attn.out_proj", "attn_out", I2V_WIDTH, I2V_WIDTH),
    [I2V_SCALE1] = {"lambda_1", "ls1.weight", I2V_WIDTH, 1},
    PAIR(I2V_NORM2, "layernorm_after", "ln2", I2V_WIDTH, 1),
    PAIR(I2V_FC1, "mlp.fc1", "ffn_up", I2V_FF, I2V_WIDTH),
    PAIR(I2V_FC2, "mlp.fc2", "ffn_down", I2V_WIDTH, I2V_FF),
    [I2V_SCALE2] = {"lambda_2", "ls2.weight", I2V_WIDTH, 1},
#undef PAIR
};

void i2v_shape(const i2v_file *f, i2v_part part, uint32_t *rows, uint32_t *columns) {
  *rows = k_parts[part].rows ? k_parts[part].rows : f->out;
  *columns = k_parts[part].columns;
}

// ---- Tensors ----------------------------------------------------------------

typedef struct {
  uint64_t offset, bytes;
  uint32_t shard;
  int wide; // F32, else BF16
} place;

static int find_mlx(const i2v_file *f, int layer, i2v_part part, place *p) {
  char name[128];
  if (layer < 0)
    snprintf(name, sizeof name, "vision_tower.%s", k_parts[part].mlx);
  else
    snprintf(name, sizeof name, "vision_tower.layers.%d.%s", layer, k_parts[part].mlx);
  uint32_t rows, columns;
  i2v_shape(f, part, &rows, &columns);
  for (uint32_t i = 0; i < qd_checkpoint_count(f->checkpoint); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(f->checkpoint, i);
    if (t->component != QD_VISION || strcmp(t->name, name))
      continue;
    *p = (place){t->offset, t->bytes, t->shard, 0};
    return t->dtype == QD_TYPE_BF16 && t->rank == (columns > 1 ? 2u : 1u) && t->rows == rows &&
                   (columns == 1 || t->columns == columns) &&
                   t->bytes == (uint64_t)rows * columns * 2
               ? 0
               : -1;
  }
  return -1;
}

static int find_gguf(const i2v_file *f, int layer, i2v_part part, place *p) {
  char name[64];
  if (layer < 0)
    snprintf(name, sizeof name, "%s", k_parts[part].gguf);
  else
    snprintf(name, sizeof name, "v.blk.%d.%s", layer, k_parts[part].gguf);
  uint32_t rows, columns;
  i2v_shape(f, part, &rows, &columns);
  for (uint64_t i = 0; i < qg_tensor_count(f->gguf); ++i) {
    const qg_tensor *t = qg_tensor_at(f->gguf, i);
    if (strcmp(t->name, name))
      continue;
    int fits = part == I2V_PATCHES
                   ? t->dims == 4 && t->shape[0] == I2V_PATCH && t->shape[1] == I2V_PATCH &&
                         t->shape[2] == 3 && t->shape[3] == rows
               : columns > 1 ? t->dims == 2 && t->shape[0] == columns && t->shape[1] == rows
                             : t->dims == 1 && t->shape[0] == rows;
    *p = (place){qg_data_offset(f->gguf) + t->offset, t->bytes, 0, t->type == QG_TYPE_F32};
    return fits && (t->type == QG_TYPE_F32 || t->type == QG_TYPE_BF16) ? 0 : -1;
  }
  return -1;
}

static int find(const i2v_file *f, int layer, i2v_part part, place *p) {
  return f->gguf ? find_gguf(f, layer, part, p) : find_mlx(f, layer, part, p);
}

// The first tensor that is missing or different, as a name for messages, or NULL.
static const char *missing(const i2v_file *f) {
  place p;
  for (int part = 0; part < I2V_TOP; ++part)
    if (find(f, -1, (i2v_part)part, &p))
      return f->gguf ? k_parts[part].gguf : k_parts[part].mlx;
  for (int layer = 0; layer < I2V_BLOCKS; ++layer)
    for (int part = I2V_TOP; part < I2V_PARTS; ++part)
      if (find(f, layer, (i2v_part)part, &p))
        return f->gguf ? k_parts[part].gguf : k_parts[part].mlx;
  return NULL;
}

int i2v_read(const i2v_file *f, int layer, i2v_part part, float *dst) {
  place p;
  if (find(f, layer, part, &p))
    return -1;
  int fd = f->fd;
  if (f->checkpoint && (fd = openat(qd_checkpoint_directory(f->checkpoint),
                                    qd_checkpoint_shard(f->checkpoint, p.shard),
                                    O_RDONLY | O_CLOEXEC)) < 0)
    return -1;
  // BF16 values go to the end of dst and are widened from the front.
  const uint64_t count = p.bytes / (p.wide ? 4 : 2);
  unsigned char *raw = (unsigned char *)dst + count * 4 - p.bytes;
  int status = qd_weight_read_one(fd, raw, p.offset, p.bytes);
  if (f->checkpoint)
    close(fd);
  if (status)
    return -1;
  for (uint64_t i = 0; !p.wide && i < count; ++i) {
    uint16_t bits;
    memcpy(&bits, raw + i * 2, 2);
    uint32_t wide = (uint32_t)bits << 16;
    memcpy(dst + i, &wide, 4);
  }
  if (part == I2V_PATCHES && f->gguf) // stored as channel, row, column
    for (uint32_t r = 0; r < I2V_WIDTH; ++r) {
      float planar[I2V_VALUES], *row = dst + (size_t)r * I2V_VALUES;
      memcpy(planar, row, sizeof planar);
      for (int i = 0; i < I2V_VALUES; ++i)
        row[i] = planar[i % 3 * (I2V_PATCH * I2V_PATCH) + i / 3];
    }
  return 0;
}

// ---- MLX checkpoints --------------------------------------------------------

static int is(const json_t *o, const char *key, json_int_t value) {
  const json_t *v = json_object_get(o, key);
  return json_is_integer(v) && json_integer_value(v) == value;
}

int i2v_config(const json_t *config) {
  const json_t *v = json_object_get(config, "vision_config");
  const char *type = json_string_value(json_object_get(v, "model_type"));
  const json_t *channels = json_object_get(v, "num_channels");
  const json_t *theta = json_object_get(v, "rope_theta");
  return type && !strcmp(type, "inkling2_vision") && is(v, "native_patch_size", I2V_PATCH) &&
         is(v, "adapter_merge_size", I2V_MERGE) && is(v, "projection_hidden_dim", I2V_FF) &&
         json_is_false(json_object_get(v, "projector_bias")) && is(v, "hidden_size", I2V_WIDTH) &&
         is(v, "num_hidden_layers", I2V_BLOCKS) && is(v, "num_attention_heads", I2V_HEADS) &&
         json_number_value(json_object_get(v, "mlp_ratio")) == 4 &&
         is(v, "posemb_grid_size", I2V_GRID) &&
         json_number_value(json_object_get(v, "layer_norm_eps")) == 1e-5 &&
         (!channels || is(v, "num_channels", 3)) && (!theta || json_number_value(theta) == 10000);
}

int i2v_from_checkpoint(i2v_file *f, const qd_checkpoint *ck, uint32_t out) {
  *f = (i2v_file){.checkpoint = ck, .fd = -1, .out = out};
  return out && !missing(f) ? 0 : -1;
}

// ---- Companions of GGUF models ----------------------------------------------

static int label(const qg_file *g, const char *key, const char *value) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_STRING && !strcmp(k->val.str, value);
}

static int number(const qg_file *g, const char *key, uint32_t value) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_UINT32 && k->val.u64 == value;
}

static int is_half(void *context, uint64_t index, const qg_kv *k) {
  (void)context, (void)index;
  return k->val.f64 != 0.5;
}

static int halves(const qg_file *g, const char *key) {
  const qg_kv *k = qg_find_kv(g, key);
  return k && k->type == QG_META_ARRAY && k->array_type == QG_META_FLOAT32 && k->array_len == 3 &&
         !qg_each(g, k, is_half, NULL);
}

static int metadata(const qg_file *g) {
  const qg_kv *encoder = qg_find_kv(g, "clip.has_vision_encoder");
  const qg_kv *eps = qg_find_kv(g, "clip.vision.attention.layer_norm_epsilon");
  return label(g, "general.architecture", "clip") &&
         (label(g, "clip.vision.projector_type", "inkling2v") ||
          label(g, "clip.projector_type", "inkling2v")) &&
         encoder && encoder->type == QG_META_BOOL && encoder->val.u64 &&
         eps && eps->type == QG_META_FLOAT32 && (float)eps->val.f64 == 1e-5f &&
         number(g, "clip.vision.patch_size", I2V_PATCH) &&
         number(g, "clip.vision.spatial_merge_size", I2V_MERGE) &&
         number(g, "clip.vision.image_size", I2V_PATCH * I2V_GRID) &&
         number(g, "clip.vision.embedding_length", I2V_WIDTH) &&
         number(g, "clip.vision.feed_forward_length", I2V_FF) &&
         number(g, "clip.vision.block_count", I2V_BLOCKS) &&
         number(g, "clip.vision.attention.head_count", I2V_HEADS) &&
         halves(g, "clip.vision.image_mean") && halves(g, "clip.vision.image_std");
}

// Both files are named after the model they were converted from.
static int same_model(const qg_file *g, const char *directory, uint32_t *out) {
  char ignored[1];
  qg_file *model = qd_gguf_open(directory, ignored, 0);
  const qg_kv *width = model ? qd_gguf_value(model, "embedding_length") : NULL;
  const char *a = model ? qg_name(model) : NULL, *b = qg_name(g);
  int same = width && width->type == QG_META_UINT32 && a && b && !strcmp(a, b) &&
             !strcmp(qg_architecture(model), "inkling2_loop") &&
             number(g, "clip.vision.projection_dim", (uint32_t)width->val.u64);
  *out = same ? (uint32_t)width->val.u64 : 0;
  qg_close(model);
  return same;
}

int i2v_open(i2v_file *f, const char *directory, char *error, size_t size) {
  static const char *const preferred[] = {"-BF16.gguf", "-F32.gguf", NULL};
  char path[PATH_MAX];
  *f = (i2v_file){.fd = -1};
  if (size)
    error[0] = 0;
  if (!qd_gguf_companion(directory, "mmproj-", preferred, path))
    return 1;
  if (!(f->gguf = qg_open(path, error, size)))
    return -1;
  const char *tensor = NULL;
  int status = !metadata(f->gguf)
                   ? fail(error, size, "%s isn't an image encoder of Inkling-2", path)
               : !same_model(f->gguf, directory, &f->out)
                   ? fail(error, size, "%s is the image encoder of another model", path)
               : (tensor = missing(f))
                   ? fail(error, size, "%s: Quench needs %s in BF16 or F32", path, tensor)
               : (f->fd = open(path, O_RDONLY | O_CLOEXEC)) < 0
                   ? fail(error, size, "cannot open %s", path)
                   : 0;
  if (status)
    i2v_close(f);
  return status;
}

void i2v_close(i2v_file *f) {
  if (f->fd >= 0)
    close(f->fd);
  qg_close(f->gguf);
  *f = (i2v_file){.fd = -1};
}

void i2v_sizes(size_t tokens, size_t out, size_t bytes[I2V_MEM_COUNT]) {
  const size_t n = 4 * tokens + 1, joined = 4 * I2V_WIDTH, widest = out > joined ? out : joined;
  for (int i = I2V_MEM_X; i <= I2V_MEM_V; ++i)
    bytes[i] = n * I2V_WIDTH * sizeof(float);
  bytes[I2V_MEM_WEIGHT] = I2V_FF * widest * sizeof(float);
  // The patches' values, the hidden rows of the MLP and those of the projector.
  bytes[I2V_MEM_F] = n * I2V_FF * sizeof(float);
  bytes[I2V_MEM_ROWS] = tokens * widest * sizeof(float);
  bytes[I2V_MEM_VEC] = widest * sizeof(float);
  bytes[I2V_MEM_TABLE] = n * (I2V_WIDTH / I2V_HEADS) * sizeof(float);
  bytes[I2V_MEM_SCORES] = (size_t)QV_ATTN_WORKERS * QV_ATTN_TILE * n * sizeof(float);
  bytes[I2V_MEM_FEATURES] = tokens * out * sizeof(uint16_t);
}

int i2v_available(const char *directory) {
  i2v_file f;
  char file[NAME_MAX + 1], path[PATH_MAX], ignored[1];
  if (qd_gguf_find(directory, file, ignored, 0)) {
    int status = i2v_open(&f, directory, ignored, 0);
    i2v_close(&f);
    return !status;
  }
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *config = json_load_file(path, 0, NULL);
  uint32_t out = (uint32_t)json_integer_value(
      json_object_get(json_object_get(config, "text_config"), "hidden_size"));
  qd_checkpoint *ck = i2v_config(config) ? qd_checkpoint_open(directory, ignored, 0) : NULL;
  int ok = ck && !i2v_from_checkpoint(&f, ck, out);
  qd_checkpoint_close(ck);
  json_decref(config);
  return ok;
}
