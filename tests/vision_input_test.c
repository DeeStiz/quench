// CPU-only contracts. Pass MODEL and an inline image request file to exercise
// the complete tower without allocating a Metal device.
#include "../src/vision_input.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
  qv_prompt v = {.count = 2,
                 .images = {{.start = 3, .height = 2, .width = 3},
                            {.start = 11, .height = 3, .width = 1}}};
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
