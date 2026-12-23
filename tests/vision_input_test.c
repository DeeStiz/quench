// CPU-only contracts. Pass MODEL and an inline image request file to exercise
// the complete tower without allocating a Metal device.
#include "../src/vision_input.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// The image and audio input of a Gemma 4 12B file: its settings and the headers
// of its tensors. The probe reads no weights, so the file holds none.
typedef struct {
  char header[4096];
  size_t length;
  uint64_t bytes;
} media_file;

static void tensor(media_file *f, const char *name, const char *dtype, unsigned rows,
                   unsigned columns, unsigned depth) {
  uint64_t bytes = (uint64_t)rows * (columns ? columns : 1) * (depth ? depth : 1) *
                   (*dtype == 'U' ? 4 : 2);
  char shape[48];
  snprintf(shape, sizeof shape, depth ? "%u,%u,%u" : columns ? "%u,%u" : "%u", rows, columns, depth);
  f->length += (size_t)snprintf(
      f->header + f->length, sizeof f->header - f->length,
      "%c\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      f->length ? ',' : '{', name, dtype, shape, (unsigned long long)f->bytes,
      (unsigned long long)(f->bytes + bytes));
  assert(f->length < sizeof f->header - 16);
  f->bytes += bytes;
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
  f.header[f.length++] = '}';
  while (f.length % 8)
    f.header[f.length++] = ' ';
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  out = fopen(path, "wb");
  uint64_t length = f.length;
  assert(out && fwrite(&length, 1, 8, out) == 8 && fwrite(f.header, 1, f.length, out) == f.length);
  assert(!fflush(out) && !ftruncate(fileno(out), (off_t)(8 + f.length + f.bytes)) && !fclose(out));

  qv_connector c = qv_probe(QD_ARCH_GEMMA4, dir);
  assert(!c.ops || c.out == 3840);
  assert(!unlink(path));
  snprintf(path, sizeof path, "%s/config.json", dir);
  assert(!unlink(path) && !rmdir(dir));
  return c.ops != NULL;
}

// E2B and E4B have encoders Quench lacks, so neither Gemma connector takes them
// and the server refuses their images and audio.
static void test_small_gemma_probe(void) {
  char dir[] = "/tmp/quench-vision-small.XXXXXX", path[64];
  assert(mkdtemp(dir));
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "w");
  assert(out);
  fputs("{\"model_type\":\"gemma4\",\"image_token_id\":258880,\"audio_token_id\":258881,"
        "\"video_token_id\":258884,\"boi_token_id\":255999,\"eoi_token_id\":258882,"
        "\"boa_token_id\":256000,\"eoa_token_index\":258883,"
        "\"text_config\":{\"model_type\":\"gemma4_text\",\"hidden_size\":1536},"
        "\"vision_config\":{\"model_type\":\"gemma4_vision\",\"hidden_size\":768,"
        "\"num_attention_heads\":12,\"num_key_value_heads\":12,\"head_dim\":64,"
        "\"intermediate_size\":3072,\"num_hidden_layers\":16,\"patch_size\":16,"
        "\"pooling_kernel_size\":3,\"position_embedding_size\":10240,"
        "\"default_output_length\":280,\"standardize\":false,\"use_clipped_linears\":true,"
        "\"hidden_activation\":\"gelu_pytorch_tanh\","
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":100.0}},"
        "\"audio_config\":{\"model_type\":\"gemma4_audio\",\"hidden_size\":1024}}", out);
  assert(!fclose(out));
  qv_connector none = qv_probe(QD_ARCH_GEMMA4, dir);
  assert(!none.ops);
  static const char *const kinds[][2] = {
      {"image_url", "image"}, {"input_audio", "audio"}, {"video_url", "video"}};
  for (int i = 0; i < 3; ++i) {
    json_t *messages = json_pack("[{s:s,s:[{s:s,s:{}}]}]", "role", "user", "content", "type",
                                 kinds[i][0], kinds[i][0]);
    char error[256], want[96];
    snprintf(want, sizeof want, "does not support %s input", kinds[i][1]);
    qt_ids ids = {0};
    qv_prompt prompt = {0};
    assert(messages && qv_gemma_prepare(&none, dir, NULL, messages, &ids, 64, &prompt, error,
                                        sizeof error) == -1);
    assert(strstr(error, want) && !prompt.count);
    json_decref(messages);
  }
  assert(!unlink(path) && !rmdir(dir));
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

int main(int argc, char **argv) {
  qv_prompt v = {.count = 2,
                 .images = {{.start = 3, .height = 2, .width = 3},
                            {.start = 11, .height = 3, .width = 1}}};
  test_gemma_probe();
  test_small_gemma_probe();
  assert(qv_position(NULL, 131199) == 131199);
  assert(qv_position(&v, 2) == 2 && qv_position(&v, 3) == 3);
  assert(qv_position(&v, 8) == (3 | (1 << 18) | (2 << 25)));
  assert(qv_position(&v, 9) == 6 && qv_position(&v, 11) == 8);
  assert(qv_position(&v, 13) == (8 | (2 << 18)));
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
