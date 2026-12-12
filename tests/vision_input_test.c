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
  qv_free(&v);
  qt_ids ids = {0};
  char error[256];
  json_t *messages =
      json_pack("[{s:[{s:s,s:{s:s}}]}]", "content", "type", "image_url",
                "image_url", "url", "https://example.invalid/x");
  assert(qv_prepare("", messages, &ids, 4096, &v, error, sizeof error));
  assert(!v.count && strstr(error, "inline"));
  json_decref(messages);
  if (argc == 3) {
    messages = json_load_file(argv[2], 0, NULL);
    assert(messages);
    assert(!qt_ids_push(&ids, 248053) && !qt_ids_push(&ids, QV_PAD) &&
           !qt_ids_push(&ids, 248054));
    assert(qv_prepare(argv[1], messages, &ids, 3, &v, error, sizeof error));
    assert(!v.count && ids.count == 3);
    if (qv_prepare(argv[1], messages, &ids, 4096, &v, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    assert(v.count == 1 && v.images[0].start == 1);
    assert(ids.count == 2 + v.images[0].height * v.images[0].width);
    assert(memcmp(v.images[0].features, v.images[0].features + QV_DIM,
                  2 * QV_DIM));
    printf("image grid %ux%u\n", v.images[0].height, v.images[0].width);
    json_decref(messages);
    qt_ids_free(&ids);
    qv_free(&v);
  }
  puts("vision input checks passed");
}
