// The image encoder's files of Inkling-2 (src/inkling2_vision_file.c): a checkpoint and
// a companion with the real layouts, as sparse files, and those that Quench refuses.
#include "../src/inkling2_vision_file.h"
#include "gguf_writer.h"

#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { OUT = 2304 };

typedef enum { GOOD, AUDIO, PATCH, MEAN, NAME, WIDTH, SHAPE, MISSING, PACKED, VARIANTS } variant;

static char g_dir[] = "/tmp/quench-inkling-vision-XXXXXX";

static const char *at(const char *file) {
  static char path[256];
  snprintf(path, sizeof path, "%s/%s", g_dir, file);
  return path;
}

typedef struct {
  writer w;
  uint64_t bytes;
} sparse;

static void hole(sparse *s, const char *name, uint32_t type, uint32_t dims, const uint64_t *shape) {
  uint64_t values = 1;
  put_text(&s->w.tensors, name), put32(&s->w.tensors, dims);
  for (uint32_t i = 0; i < dims; ++i)
    put64(&s->w.tensors, shape[i]), values *= shape[i];
  put32(&s->w.tensors, type), put64(&s->w.tensors, s->bytes);
  uint64_t bytes = type == QG_TYPE_Q8_0 ? values / 32 * 34 : values * (type == QG_TYPE_F32 ? 4 : 2);
  s->bytes += (bytes + 31) / 32 * 32;
  ++s->w.tensor_count;
}

static void vector(sparse *s, const char *name, uint64_t n) {
  hole(s, name, QG_TYPE_F32, 1, &n);
}

static void matrix(sparse *s, const char *name, uint32_t type, uint64_t columns, uint64_t rows) {
  hole(s, name, type, 2, (uint64_t[]){columns, rows});
}

// Values first, first + 1, ... in float32 from the start of a tensor.
static void fill(const char *path, const char *name, int count, float first) {
  char error[256];
  qg_file *g = qg_open(path, error, sizeof error);
  assert(g);
  int fd = open(path, O_WRONLY);
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    for (int k = 0; !strcmp(t->name, name) && k < count; ++k) {
      float v = first + (float)k;
      assert(pwrite(fd, &v, 4, (off_t)(qg_data_offset(g) + t->offset + (uint64_t)k * 4)) == 4);
    }
  }
  assert(!close(fd));
  qg_close(g);
}

static void companion(variant v) {
  sparse s = {.w = new_writer("clip")};
  writer *w = &s.w;
  set_text(w, "general.name", v == NAME ? "Another" : "Inkling-2-Mini");
  set(w, "clip.has_vision_encoder", QG_META_BOOL), put(&w->settings, "\1", 1);
  set_text(w, "clip.vision.projector_type", v == AUDIO ? "pixtral" : "inkling2v");
  set_int(w, "clip.vision.projection_dim", v == WIDTH ? OUT / 2 : OUT);
  set_int(w, "clip.vision.image_size", 640);
  set_int(w, "clip.vision.patch_size", v == PATCH ? 16 : 20);
  set_int(w, "clip.vision.embedding_length", I2V_WIDTH);
  set_int(w, "clip.vision.feed_forward_length", I2V_FF);
  set_int(w, "clip.vision.block_count", I2V_BLOCKS);
  set_int(w, "clip.vision.attention.head_count", I2V_HEADS);
  set_float(w, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  set_int(w, "clip.vision.spatial_merge_size", 2);
  const float half[] = {0.5f, v == MEAN ? 0.4f : 0.5f, 0.5f};
  set_list(w, "clip.vision.image_mean", QG_META_FLOAT32, 3), put(&w->settings, half, sizeof half);
  set_list(w, "clip.vision.image_std", QG_META_FLOAT32, 3);
  put(&w->settings, (float[]){0.5f, 0.5f, 0.5f}, 12);

  vector(&s, "v.class_embd", I2V_WIDTH);
  vector(&s, "v.class_position_embd.weight", I2V_WIDTH);
  hole(&s, "v.patch_embd.weight", QG_TYPE_F32, 4, (uint64_t[]){20, 20, 3, I2V_WIDTH});
  matrix(&s, "v.position_embd.weight", QG_TYPE_F32, I2V_WIDTH, 1024);
  vector(&s, "v.pre_ln.weight", I2V_WIDTH), vector(&s, "v.pre_ln.bias", I2V_WIDTH);
  matrix(&s, "mm.1.weight", QG_TYPE_BF16, 4096, 4096);
  matrix(&s, "mm.2.weight", QG_TYPE_BF16, 4096, OUT);
  static const struct {
    const char *name;
    uint32_t columns, rows;
  } block[] = {{"ln1", 0, 1024},         {"ln2", 0, 1024},         {"attn_q", 1024, 1024},
               {"attn_k", 1024, 1024},   {"attn_v", 1024, 1024},   {"attn_out", 1024, 1024},
               {"ffn_up", 1024, 4096},   {"ffn_down", 4096, 1024}, {"ls1", 0, 1024},
               {"ls2", 0, 1024}};
  for (int l = 0; l < I2V_BLOCKS; ++l)
    for (int i = 0; i < 10; ++i) {
      char name[64];
      int last = l == I2V_BLOCKS - 1 && i == 7;
      snprintf(name, sizeof name, "v.blk.%d.%s.weight", l, block[i].name);
      if (!block[i].columns)
        vector(&s, name, block[i].rows);
      else if (last && v == SHAPE)
        matrix(&s, name, QG_TYPE_BF16, block[i].rows, block[i].columns);
      else if (!last || v != MISSING)
        matrix(&s, name, last && v == PACKED ? QG_TYPE_Q8_0 : QG_TYPE_BF16, block[i].columns,
               block[i].rows);
      snprintf(name, sizeof name, "v.blk.%d.%s.bias", l, block[i].name);
      if (i < 8)
        vector(&s, name, block[i].rows);
    }
  const char *path = at("companions/mmproj-BF16.gguf");
  finish(w, path);
  struct stat st;
  assert(!stat(path, &st) && !truncate(path, (st.st_size + 31) / 32 * 32 + (off_t)s.bytes));
}

static void refused(variant v, const char *why) {
  char error[512];
  i2v_file f;
  companion(v);
  assert(i2v_open(&f, g_dir, error, sizeof error) == -1 && !f.gguf && f.fd < 0);
  if (!strstr(error, why))
    fprintf(stderr, "%d: %s\n", v, error);
  assert(strstr(error, why) && strstr(error, "mmproj-BF16.gguf") && !i2v_available(g_dir));
}

static void check_companion(void) {
  char error[512];
  i2v_file f;
  writer w = new_writer("inkling2_loop");
  set_text(&w, "general.name", "Inkling-2-Mini");
  set_int(&w, "inkling2_loop.embedding_length", OUT);
  tensor(&w, "token_embd_norm.weight", QG_TYPE_F32, 0, 4, (float[4]){0}, 16);
  finish(&w, at("model.gguf"));
  assert(i2v_open(&f, g_dir, error, sizeof error) == 1 && !*error && !i2v_available(g_dir));
  assert(!mkdir(at("companions"), 0700));
  assert(i2v_open(&f, g_dir, error, sizeof error) == 1 && !*error);

  companion(GOOD);
  fill(at("companions/mmproj-BF16.gguf"), "v.patch_embd.weight", I2V_VALUES, 0);
  int status = i2v_open(&f, g_dir, error, sizeof error);
  if (status)
    fprintf(stderr, "%s\n", error);
  assert(!status && f.out == OUT && i2v_available(g_dir));
  float *v = malloc(4096ull * 4096 * sizeof *v);
  assert(v && !i2v_read(&f, -1, I2V_PATCHES, v));
  // Channel, row, column in the file; row, column, channel here.
  assert(v[0] == 0 && v[1] == 400 && v[2] == 800 && v[3] == 1 && v[60] == 20 && v[1199] == 1199);
  assert(!i2v_read(&f, I2V_BLOCKS - 1, I2V_FC2, v) && !i2v_read(&f, -1, I2V_PROJ_IN, v));
  uint32_t rows, columns;
  i2v_shape(&f, I2V_PROJ_OUT, &rows, &columns);
  assert(rows == OUT && columns == 4096);
  i2v_close(&f);
  i2v_close(&f); // twice is fine
  free(v);

  refused(AUDIO, "isn't an image encoder"), refused(PATCH, "isn't an image encoder");
  refused(MEAN, "isn't an image encoder"), refused(NAME, "of another model");
  refused(WIDTH, "of another model"), refused(SHAPE, "ffn_down.weight");
  refused(MISSING, "ffn_down.weight"), refused(PACKED, "ffn_down.weight");
  assert(!unlink(at("companions/mmproj-BF16.gguf")) && !rmdir(at("companions")));
  assert(!unlink(at("model.gguf")));
}

typedef struct {
  char *text;
  size_t length;
  uint64_t bytes;
} header;

static void entry(header *h, const char *name, uint32_t rows, uint32_t columns) {
  uint64_t bytes = (uint64_t)rows * (columns ? columns : 1) * 2;
  char shape[32];
  snprintf(shape, sizeof shape, columns ? "%u,%u" : "%u", rows, columns);
  h->length += (size_t)snprintf(
      h->text + h->length, (1u << 18) - h->length,
      "%c\"vision_tower.%s\":{\"dtype\":\"BF16\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      h->length ? ',' : '{', name, shape, (unsigned long long)h->bytes,
      (unsigned long long)(h->bytes + bytes));
  h->bytes += bytes;
}

// skip leaves out the last tensor, as text-only exports leave out all of them.
static int checkpoint(const char *grid, int skip) {
  FILE *f = fopen(at("config.json"), "w");
  assert(f);
  fprintf(f,
          "{\"model_type\":\"inkling2_loop\",\"text_config\":{\"hidden_size\":%d},"
          "\"vision_config\":{\"model_type\":\"inkling2_vision\",\"text_hidden_size\":%d,"
          "\"native_patch_size\":20,\"adapter_merge_size\":2,\"projection_hidden_dim\":4096,"
          "\"projector_bias\":false,\"hidden_size\":1024,\"num_hidden_layers\":23,"
          "\"num_attention_heads\":16,\"mlp_ratio\":4.0,\"posemb_grid_size\":%s,"
          "\"layer_norm_eps\":1e-05}}",
          OUT, OUT, grid);
  assert(!fclose(f));
  header h = {.text = malloc(1u << 18)};
  assert(h.text);
  entry(&h, "embeddings.class_embedding", 1024, 0);
  entry(&h, "embeddings.cls_position_embedding", 1024, 0);
  entry(&h, "embeddings.patch_embedding.weight", 1024, 1200);
  entry(&h, "embeddings.position_embedding", 1024, 1024);
  entry(&h, "pre_layernorm.weight", 1024, 0), entry(&h, "pre_layernorm.bias", 1024, 0);
  entry(&h, "proj_in.weight", 4096, 4096), entry(&h, "proj_out.weight", OUT, 4096);
  static const struct {
    const char *name;
    uint32_t rows, columns;
  } parts[] = {{"layernorm_before", 1024, 0},      {"layernorm_after", 1024, 0},
               {"self_attn.q_proj", 1024, 1024},   {"self_attn.k_proj", 1024, 1024},
               {"self_attn.v_proj", 1024, 1024},   {"self_attn.out_proj", 1024, 1024},
               {"mlp.fc1", 4096, 1024},            {"mlp.fc2", 1024, 4096}};
  for (int l = 0; l < I2V_BLOCKS; ++l) {
    char name[96];
    for (int i = 0; i < 8; ++i) {
      snprintf(name, sizeof name, "layers.%d.%s.weight", l, parts[i].name);
      entry(&h, name, parts[i].rows, parts[i].columns);
      snprintf(name, sizeof name, "layers.%d.%s.bias", l, parts[i].name);
      entry(&h, name, parts[i].rows, 0);
    }
    snprintf(name, sizeof name, "layers.%d.lambda_1", l), entry(&h, name, 1024, 0);
    snprintf(name, sizeof name, "layers.%d.lambda_2", l);
    if (!skip || l < I2V_BLOCKS - 1)
      entry(&h, name, 1024, 0);
  }
  h.text[h.length++] = '}';
  while (h.length % 8)
    h.text[h.length++] = ' ';
  uint64_t length = h.length;
  f = fopen(at("model.safetensors"), "wb");
  assert(f && fwrite(&length, 8, 1, f) == 1 && fwrite(h.text, 1, h.length, f) == h.length);
  const uint16_t first[] = {0x3f80, 0xc000}; // 1, -2
  assert(fwrite(first, 1, 4, f) == 4 && !fclose(f));
  assert(!truncate(at("model.safetensors"), (off_t)(8 + h.length + h.bytes)));
  free(h.text);
  return i2v_available(g_dir);
}

int main(void) {
  assert(mkdtemp(g_dir));
  check_companion();
  assert(!checkpoint("16", 0) && !checkpoint("32", 1) && checkpoint("32", 0));
  char error[256];
  i2v_file f;
  qd_checkpoint *ck = qd_checkpoint_open(g_dir, error, sizeof error);
  float v[I2V_WIDTH];
  assert(ck && i2v_from_checkpoint(&f, ck, OUT / 2) && !i2v_from_checkpoint(&f, ck, OUT));
  assert(!i2v_read(&f, -1, I2V_CLASS, v) && v[0] == 1 && v[1] == -2 && v[2] == 0);
  qd_checkpoint_close(ck);
  assert(!unlink(at("model.safetensors")) && !unlink(at("config.json")) && !rmdir(g_dir));
  size_t one[I2V_MEM_COUNT], most[I2V_MEM_COUNT], total = 0;
  i2v_sizes(1, 2304, one); // four patches and the class row
  i2v_sizes(512, 2304, most);
  assert(one[I2V_MEM_X] == 5 * 1024 * 4 && one[I2V_MEM_F] == 5 * 4096 * 4);
  assert(one[I2V_MEM_ROWS] == 4096 * 4 && one[I2V_MEM_FEATURES] == 2304 * 2);
  for (int i = 0; i < I2V_MEM_COUNT; ++i)
    total += most[i];
  assert(most[I2V_MEM_WEIGHT] == 1u << 26 && total > 150u << 20 && total < 180u << 20);
  puts("Inkling-2 image encoder files passed");
  return 0;
}
