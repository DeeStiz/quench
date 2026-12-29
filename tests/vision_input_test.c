// CPU-only contracts. Pass MODEL and an inline image request file to exercise
// the complete tower without allocating a Metal device.
#include "../src/vision_input.h"
#include "../src/nemochonk_embedding.h"
#include "../src/nemochonk_vision_file.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

// The image and audio input of a Gemma 4 12B file: its settings and the headers
// of its tensors. The probe reads no weights, so the file holds none.
typedef struct {
  char header[1 << 17];
  size_t length;
  uint64_t bytes;
} media_file;

// rows 0: one value without a shape.
static void tensor(media_file *f, const char *name, const char *dtype, unsigned rows,
                   unsigned columns, unsigned depth) {
  uint64_t bytes = (uint64_t)(rows ? rows : 1) * (columns ? columns : 1) * (depth ? depth : 1) *
                   (*dtype == 'U' ? 4 : 2);
  char shape[48];
  shape[0] = 0;
  if (rows)
    snprintf(shape, sizeof shape, depth ? "%u,%u,%u" : columns ? "%u,%u" : "%u", rows, columns,
             depth);
  f->length += (size_t)snprintf(
      f->header + f->length, sizeof f->header - f->length,
      "%c\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      f->length ? ',' : '{', name, dtype, shape, (unsigned long long)f->bytes,
      (unsigned long long)(f->bytes + bytes));
  assert(f->length < sizeof f->header - 16);
  f->bytes += bytes;
}

static void write_tensors(media_file *f, const char *path) {
  f->header[f->length++] = '}';
  while (f->length % 8)
    f->header[f->length++] = ' ';
  FILE *out = fopen(path, "wb");
  uint64_t length = f->length;
  assert(out && fwrite(&length, 1, 8, out) == 8 &&
         fwrite(f->header, 1, f->length, out) == f->length);
  assert(!fflush(out) && !ftruncate(fileno(out), (off_t)(8 + f->length + f->bytes)) &&
         !fclose(out));
}

// bits 0: BF16 projections.
static int gemma_probe(unsigned bits, const char *vision, const char *audio) {
  char dir[] = "/tmp/quench-vision-input.XXXXXX", path[64], name[96];
  assert(mkdtemp(dir));
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "w");
  assert(out);
  fprintf(out,
          "{\"model_type\":\"gemma4_unified\",\"image_token_id\":258880,\"audio_token_id\":258881,"
          "\"video_token_id\":258884,\"boi_token_id\":255999,\"eoi_token_id\":258882,"
          "\"boa_token_id\":256000,\"eoa_token_index\":258883,"
          "\"quantization\":{\"group_size\":64,\"bits\":%u},"
          "\"vision_config\":{\"mm_embed_dim\":3840,\"mm_posemb_size\":1120,%s},"
          "\"audio_config\":{%s}}",
          bits ? bits : 4, vision, audio);
  assert(!fclose(out));

  media_file f = {0};
  const struct {
    const char *name;
    unsigned columns;
  } matrices[] = {{"embed_audio.embedding_projection", 640},
                  {"embed_vision.embedding_projection", 3840},
                  {"vision_embedder.patch_dense", 6912}};
  for (int i = 0; i < 3; ++i) {
    unsigned k = matrices[i].columns;
    snprintf(name, sizeof name, "%s.weight", matrices[i].name);
    tensor(&f, name, bits ? "U32" : "BF16", 3840, bits ? k * bits / 32 : k, 0);
    for (int part = 0; bits && part < 2; ++part) {
      snprintf(name, sizeof name, "%s.%s", matrices[i].name, part ? "biases" : "scales");
      tensor(&f, name, "BF16", 3840, k / 64, 0);
    }
  }
  static const char *const vectors[] = {"patch_dense.bias", "patch_ln1.weight", "patch_ln1.bias",
                                        "patch_ln2.weight", "patch_ln2.bias",   "pos_norm.weight",
                                        "pos_norm.bias"};
  for (int i = 0; i < 7; ++i) {
    snprintf(name, sizeof name, "vision_embedder.%s", vectors[i]);
    tensor(&f, name, "BF16", i == 1 || i == 2 ? 6912 : 3840, 0, 0);
  }
  tensor(&f, "vision_embedder.pos_embedding", "BF16", 1120, 2, 3840);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  write_tensors(&f, path);

  qv_connector c = qv_probe(QD_ARCH_GEMMA4, dir);
  assert(!c.ops || c.out == 3840);
  assert(!unlink(path));
  snprintf(path, sizeof path, "%s/config.json", dir);
  assert(!unlink(path) && !rmdir(dir));
  return c.ops != NULL;
}

// The encoder of E2B and E4B: the settings of the published files and the headers
// of its tensors, without the one called missing.
static qv_connector small_gemma(const char *clipped, const char *missing) {
  char dir[] = "/tmp/quench-vision-small.XXXXXX", path[64], name[128];
  assert(mkdtemp(dir));
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "w");
  assert(out);
  fprintf(out,
          "{\"model_type\":\"gemma4\",\"image_token_id\":258880,\"audio_token_id\":258881,"
          "\"video_token_id\":258884,\"boi_token_id\":255999,\"eoi_token_id\":258882,"
          "\"boa_token_id\":256000,\"eoa_token_index\":258883,"
          "\"text_config\":{\"model_type\":\"gemma4_text\",\"hidden_size\":1536},"
          "\"vision_config\":{\"model_type\":\"gemma4_vision\",\"hidden_size\":768,"
          "\"num_attention_heads\":12,\"num_key_value_heads\":12,\"head_dim\":64,"
          "\"intermediate_size\":3072,\"num_hidden_layers\":16,\"patch_size\":16,"
          "\"pooling_kernel_size\":3,\"position_embedding_size\":10240,"
          "\"default_output_length\":280,\"standardize\":false,\"use_clipped_linears\":%s,"
          "\"hidden_activation\":\"gelu_pytorch_tanh\","
          "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":100.0}},"
          "\"audio_config\":{\"model_type\":\"gemma4_audio\",\"hidden_size\":1024}}",
          clipped);
  assert(!fclose(out));

  static const struct {
    const char *name;
    unsigned rows, columns, depth;
  } layer[] = {{"input_layernorm.weight", 768, 0, 0},
               {"post_attention_layernorm.weight", 768, 0, 0},
               {"pre_feedforward_layernorm.weight", 768, 0, 0},
               {"post_feedforward_layernorm.weight", 768, 0, 0},
               {"self_attn.q_norm.weight", 64, 0, 0},
               {"self_attn.k_norm.weight", 64, 0, 0},
               {"self_attn.q_proj", 768, 768, 0},
               {"self_attn.k_proj", 768, 768, 0},
               {"self_attn.v_proj", 768, 768, 0},
               {"self_attn.o_proj", 768, 768, 0},
               {"mlp.gate_proj", 3072, 768, 0},
               {"mlp.up_proj", 3072, 768, 0},
               {"mlp.down_proj", 768, 3072, 0}};
  static const char *const parts[] = {"linear.weight", "input_min", "input_max", "output_min",
                                      "output_max"};
  static media_file f;
  f = (media_file){0};
  tensor(&f, "embed_vision.embedding_projection.weight", "BF16", 1536, 768, 0);
  tensor(&f, "vision_tower.patch_embedder.input_proj.weight", "BF16", 768, 768, 0);
  tensor(&f, "vision_tower.patch_embedder.position_embedding_table", "BF16", 2, 10240, 768);
  for (int l = 0; l < 16; ++l)
    for (size_t i = 0; i < sizeof layer / sizeof *layer; ++i)
      for (int part = 0; part < (layer[i].columns ? 5 : 1); ++part) {
        int length = snprintf(name, sizeof name, "vision_tower.encoder.layers.%d.%s", l, layer[i].name);
        if (layer[i].columns)
          snprintf(name + length, sizeof name - (size_t)length, ".%s", parts[part]);
        if (!missing || strcmp(name, missing))
          tensor(&f, name, "BF16", part ? 0 : layer[i].rows, part ? 0 : layer[i].columns, 0);
      }
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  write_tensors(&f, path);
  qv_connector c = qv_probe(QD_ARCH_GEMMA4, dir);

  // Quench doesn't have their audio encoder, and takes no video for them.
  static const char *const kinds[][2] = {
      {"input_audio", "audio"}, {"video_url", "video"}, {"image_url", "image"}};
  for (int i = 0; i < (c.ops ? 2 : 3); ++i) {
    json_t *messages = json_pack("[{s:s,s:[{s:s,s:{}}]}]", "role", "user", "content", "type",
                                 kinds[i][0], kinds[i][0]);
    char error[256], want[96];
    snprintf(want, sizeof want, "does not support %s input", kinds[i][1]);
    qt_ids ids = {0};
    qv_prompt prompt = {0};
    assert(messages && qv_gemma_prepare(&c, dir, NULL, messages, &ids, 64, &prompt, error,
                                        sizeof error) == -1);
    assert(strstr(error, want) && !prompt.count);
    json_decref(messages);
  }
  assert(!unlink(path));
  snprintf(path, sizeof path, "%s/config.json", dir);
  assert(!unlink(path) && !rmdir(dir));
  return c;
}

static void test_small_gemma_probe(void) {
  qv_connector c = small_gemma("true", NULL);
  assert(c.ops && c.ops->capabilities == QD_CAP_IMAGE && c.clipped && !c.mmproj);
  assert(c.width == 768 && c.head == 64 && c.ff == 3072 && c.depth == 16 && c.out == 1536);
  // Without a clipping bound, or with settings that say it has none, it isn't read.
  assert(!small_gemma("true", "vision_tower.encoder.layers.15.mlp.up_proj.output_max").ops);
  assert(!small_gemma("true", "vision_tower.encoder.layers.7.self_attn.k_norm.weight").ops);
  assert(!small_gemma("false", NULL).ops);
}

// Inkling-2: an image keeps its size and place, the rest of its last tiles is marked,
// and transparent pixels show the checkerboard. Large images shrink to the budget.
static void test_tiles(void) {
  static const char small[] = "data:image/png;base64,"
                         "iVBORw0KGgoAAAANSUhEUgAAABEAAAAJCAYAAADU6McMAAAAOElEQVR42mNkYGBg+M/A8P"
                         "9kihEDNmAx5xzjiRSj/wx4AEEFxAAmBiqAUUMGyhCLOecY8cufZQAAldwNDz2mYygAAAAA"
                         "SUVORK5CYII=";
  static const char wide[] = "data:image/png;base64,"
                         "iVBORw0KGgoAAAANSUhEUgAAB9AAAAH0AQAAAABNrovOAAACAUlEQVR42u3PQQEAAAQEsK"
                         "N/Z2J42BqsJl911NXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV"
                         "1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1d"
                         "XV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV"
                         "1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1d"
                         "XV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV"
                         "1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1d"
                         "XV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV"
                         "1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1d"
                         "XV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dXV"
                         "1dXV1dXV1dXV1dXV1dXV1dXV1dXV1dVPLA0JBOemjkCAAAAAAElFTkSuQmCC";
  assert(qv_side(QD_ARCH_INKLING2) == 40 && qv_side(QD_ARCH_QWEN4) == 32);
  json_t *url = json_string(small);
  qv_image im = {0};
  uint8_t *p = NULL;
  assert(!qv_decode_image(url, &im, &p, 0, QV_TILES) && im.width == 1 && im.height == 1);
#define PIXEL(x, y) (p + ((y) * 40 + (x)) * 4)
  assert(!memcmp(PIXEL(0, 0), (uint8_t[]){204, 204, 204, 255}, 4)); // clear
  assert(!memcmp(PIXEL(8, 0), (uint8_t[]){153, 153, 153, 255}, 4));
  assert(!memcmp(PIXEL(8, 8), (uint8_t[]){204, 204, 204, 255}, 4));
  assert(!memcmp(PIXEL(1, 0), (uint8_t[]){255, 0, 0, 255}, 4));
  assert(!memcmp(PIXEL(16, 8), (uint8_t[]){0, 0, 255, 255}, 4));
  assert(!memcmp(PIXEL(2, 5), (uint8_t[]){200, 100, 50, 255}, 4));
  static const uint8_t none[4];
  assert(!memcmp(PIXEL(17, 0), none, 4) && !memcmp(PIXEL(0, 9), none, 4));
  assert(!memcmp(PIXEL(39, 39), none, 4));
#undef PIXEL
  free(p);
  json_decref(url);
  url = json_string(wide); // 2000 x 500
  p = NULL;
  assert(!qv_decode_image(url, &im, &p, 0, QV_TILES));
  assert(im.width * im.height <= QV_GROUPS && im.width * im.height > 400);
  assert(im.width > 3 * im.height && im.width < 5 * im.height && p[3] == 255 && p[0] == 255);
  free(p);
  json_decref(url);
}

static void test_gemma_probe(void) {
  const char *const vision = "\"patch_size\":16,\"pooling_kernel_size\":3,\"model_patch_size\":48",
                    *const audio = "\"audio_embed_dim\":640,\"audio_samples_per_token\":640,"
                                   "\"output_proj_dims\":640";
  static const unsigned widths[] = {0, 4, 5, 6, 8};
  for (int i = 0; i < 5; ++i)
    assert(gemma_probe(widths[i], vision, audio));
  assert(!gemma_probe(2, vision, audio));
  // The published QAT files leave out the sizes that follow from the others.
  const char *const patch = "\"patch_size\":16,\"pooling_kernel_size\":3",
                    *const frame = "\"audio_embed_dim\":640";
  assert(gemma_probe(4, patch, frame));
  assert(!gemma_probe(4, "\"patch_size\":16,\"pooling_kernel_size\":2", frame));
  assert(!gemma_probe(4, "\"patch_size\":16,\"pooling_kernel_size\":3,\"model_patch_size\":32", frame));
  assert(!gemma_probe(4, patch, "\"audio_embed_dim\":512"));
  assert(!gemma_probe(4, patch, "\"audio_embed_dim\":640,\"audio_samples_per_token\":320"));
}

static int nemo_encodes;

static int fake_nemo(const qv_connector *c, const qd_checkpoint *ck, qv_image *im,
                     const uint8_t *rgba, int metal, char *error, size_t size) {
  (void)error;
  (void)size;
  assert(!ck && !metal && rgba && c->directory && !strcmp(c->directory, "nano"));
  assert(im->height == 2 && im->width == 2);
  ++nemo_encodes;
  im->features = calloc(4 * NKV_OUT, sizeof(uint16_t));
  assert(im->features);
  for (int i = 0; i < 4; ++i)
    im->features[i * NKV_OUT] = (uint16_t)(i + 1);
  return 0;
}

static int memory_pressure(void) {
  int level = 0;
  size_t size = sizeof level;
  return !sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0) && level > 1;
}

static void test_nemo_images(void) {
  // The 32px PNG from quench_favicon_ico in src/server_favicon.h.
  static const char url[] =
      "data:image/png;base64,"
      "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"
      "SUVORK5CYII=";
  json_t *messages = json_pack("[{s:[{s:s,s:{s:s}},{s:s,s:{s:s}}]}]", "content",
                               "type", "image_url", "image_url", "url", url,
                               "type", "image_url", "image_url", "url", url);
  const qd_vision_adapter_ops ops = {.arch = QD_ARCH_MISTRAL5, .encode = fake_nemo};
  qv_connector c = {.ops = &ops, .pad = NK_IMG, .end = NK_END, .out = NKV_OUT};
  qv_cache *cache = qv_cache_open(&c);
  assert(messages && cache);
  qt_ids ids = {0};
  const uint32_t prompt[] = {95, NK_IMG, 71, NK_IMG, 111};
  for (int i = 0; i < 5; ++i)
    assert(!qt_ids_push(&ids, prompt[i]));
  qv_prompt v = {0};
  char error[256];
  const uint32_t expanded[] = {95, 10, 10, 12, 10, 10, 13, 71, 10, 10, 12, 10, 10, 13, 111};
  // Reserve one slot for generation and leave the original IDs intact on failure.
  assert(qv_prepare(&c, cache, "nano", messages, &ids, 15, &v, error, sizeof error));
  assert(!v.count && !nemo_encodes && ids.count == 5 && !memcmp(ids.ids, prompt, sizeof prompt));
  int pressure = memory_pressure();
  assert(!qv_prepare(&c, cache, "nano", messages, &ids, 16, &v, error, sizeof error));
  assert(ids.count == 15 && !memcmp(ids.ids, expanded, sizeof expanded));
  assert(v.count == 2 && v.pad == NK_IMG && v.dim == NKV_OUT);
  assert(v.images[0].start == 1 && v.images[1].start == 8);
  // The cache deliberately bypasses both reads and writes under memory pressure.
  assert(v.cache_hits == 1 || pressure || memory_pressure());
  assert(nemo_encodes + v.cache_hits == 2);
  assert(v.images[0].features != v.images[1].features);
  for (int i = 0; i < 4; ++i)
    assert(v.images[0].features[i * NKV_OUT] == i + 1 &&
           v.images[1].features[i * NKV_OUT] == i + 1);
  qv_cache_close(cache);
  qv_free(&v);
  qt_ids_free(&ids);
  json_decref(messages);
}

int main(int argc, char **argv) {
  qv_prompt v = {.count = 2,
                 .images = {{.start = 3, .height = 2, .width = 3},
                            {.start = 11, .height = 3, .width = 1}}};
  test_gemma_probe();
  test_small_gemma_probe();
  test_nemo_images();
  test_tiles();
  assert(qv_position(NULL, QD_ENGINE_MAX_CAPACITY - 1) == QD_ENGINE_MAX_CAPACITY - 1);
  // Text stays its own position on every axis.
  for (uint32_t axis = 0; axis < 3; ++axis)
    assert(qv_axis(QD_ENGINE_MAX_CAPACITY - 1, axis) == QD_ENGINE_MAX_CAPACITY - 1);
  // Every row and column of every shape an image can have.
  for (uint32_t h = 0; h < 128; ++h)
    for (uint32_t w = 0; w < 128 && (h + 1) * (w + 1) <= QV_GROUPS; ++w) {
      uint32_t t = QD_ENGINE_MAX_CAPACITY - 1, at = qv_pack(t, h, w);
      assert(qv_axis(at, 0) == t && qv_axis(at, 1) == t + h && qv_axis(at, 2) == t + w);
    }
  assert(qv_position(&v, 2) == 2 && qv_position(&v, 3) == 3);
  assert(qv_position(&v, 8) == (3 | (1 << 20) | (2 << 26)));
  assert(qv_position(&v, 9) == 6 && qv_position(&v, 11) == 8);
  assert(qv_position(&v, 13) == (8 | (2 << 20)));
  assert(qv_position(&v, 14) == 11);
  // Cross a prefill boundary with the tail of one image, text and the
  // first row of the next image. Keep each Qwen4 stream identical.
  uint16_t a[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  uint16_t b[] = {13, 14, 15, 16, 17, 18};
  v.dim = 2;
  v.images[0].features = a;
  v.images[1].features = b;
  uint32_t chunk[] = {QV_PAD, 248054, 248053, QV_PAD};
  uint16_t out[32] = {0};
  qv_overlay(&v, 8, 4, chunk, out, 4);
  assert(chunk[0] == UINT32_MAX && chunk[3] == UINT32_MAX);
  assert(chunk[1] == 248054 && chunk[2] == 248053);
  for (int i = 0; i < 8; ++i) {
    assert(out[i] == 11 + i % 2 && out[24 + i] == 13 + i % 2);
    assert(out[8 + i] == 0 && out[16 + i] == 0);
  }
  v = (qv_prompt){0};
  qt_ids ids = {0};
  char error[256];
  json_t *messages =
      json_pack("[{s:[{s:s,s:{s:s}}]}]", "content", "type", "image_url",
                "image_url", "url", "https://example.invalid/x");
  qv_connector c = {0};
  assert(
      qv_prepare(&c, NULL, "", messages, &ids, 4096, &v, error, sizeof error));
  assert(!v.count && strstr(error, "does not support"));
  json_decref(messages);
  const char *unsupported[] = {"audio", "audio_url", "input_audio", "video",
                               "video_url", "input_video", "input_image"};
  for (size_t i = 0; i < sizeof unsupported / sizeof *unsupported; ++i) {
    messages = json_pack("[{s:[{s:s,s:s},{s:s}]}]", "content", "type", "text",
                         "text", "Describe this.", "type", unsupported[i]);
    assert(messages);
    assert(qv_prepare(&c, NULL, "", messages, &ids, 4096, &v, error,
                      sizeof error));
    assert(!v.count && !ids.count && strstr(error, "unsupported"));
    json_decref(messages);
  }
  messages = json_pack("[{s:[{s:s},{s:s}]}]", "content", "type", "text", "type",
                       "input_text");
  assert(messages);
  assert(!qv_prepare(&c, NULL, "", messages, &ids, 4096, &v, error, sizeof error));
  json_t *part = json_array_get(json_object_get(json_array_get(messages, 0),
                                                "content"), 0);
  assert(!json_object_set_new(part, "type", json_stringn("text\0video", 10)));
  assert(qv_prepare(&c, NULL, "", messages, &ids, 4096, &v, error, sizeof error));
  assert(!v.count && !ids.count && strstr(error, "invalid"));
  json_decref(messages);
  if (argc == 3) {
    c = qv_probe(QD_ARCH_QWEN4, argv[1]);
    if (!c.ops)
      c = qv_probe(QD_ARCH_QWEN35, argv[1]);
    if (!c.ops)
      c = qv_probe(QD_ARCH_LFM3, argv[1]);
    assert(c.ops);
    qv_cache *cache = qv_cache_open(&c);
    assert(cache);
    messages = json_load_file(argv[2], 0, NULL);
    assert(messages);
    assert(!qt_ids_push(&ids, c.start) && !qt_ids_push(&ids, c.pad) &&
           !qt_ids_push(&ids, c.end));
    assert(qv_prepare(&c, cache, argv[1], messages, &ids, 3, &v, error,
                      sizeof error));
    assert(!v.count && ids.count == 3);
    if (qv_prepare(&c, cache, argv[1], messages, &ids, 4096, &v, error,
                   sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    assert(v.count == 1 && v.images[0].start == 1);
    assert(ids.count == 2 + v.images[0].height * v.images[0].width);
    assert(
        memcmp(v.images[0].features, v.images[0].features + v.dim, 2 * v.dim));
    printf("image grid %ux%u\n", v.images[0].height, v.images[0].width);
    assert(qv_valid(&v, ids.ids, (uint32_t)ids.count, c.out));
    assert(!qv_valid(&v, ids.ids, (uint32_t)ids.count, c.out + 1));
    qt_ids_free(&ids);
    assert(!qt_ids_push(&ids, c.start) && !qt_ids_push(&ids, c.pad) &&
           !qt_ids_push(&ids, c.end));
    qv_prompt repeat = {0};
    assert(!qv_prepare(&c, cache, argv[1], messages, &ids, 4096, &repeat, error,
                       sizeof error));
    assert(!memcmp(v.images[0].features, repeat.images[0].features,
                   v.images[0].width * v.images[0].height * v.dim * 2));
    printf("feature hits %u\n", repeat.cache_hits);
    // The cache owns an independent copy, never a request buffer.
    assert(repeat.images[0].features != v.images[0].features);
    qv_free(&repeat);
    qv_cache_close(cache);
    json_decref(messages);
    qt_ids_free(&ids);
    qv_free(&v);
  }
  puts("vision input checks passed");
}
