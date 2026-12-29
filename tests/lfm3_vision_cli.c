// Encode raw RGBA pixels with a checkpoint's image tower, for
// tests/lfm3_oracle.py and tests/gemma4_vision_oracle.py: lfm3_vision_cli MODEL HEIGHT WIDTH RGBA OUT [cpu]
// HEIGHT and WIDTH count merged patches. OUT gets BF16 rows.
//   lfm3_vision_cli MODEL url FILE OUT PIXELS [cpu]
// takes the data URL in a JSON list as a request does. PIXELS gets the prepared RGBA.
#include "../src/vision_input.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Gemma 4 12B has no tower, only projections that take a whole prompt.
static int project(const qv_connector *c, const char *model, qv_image *im, void *pixels,
                   char *error, size_t size) {
  uint32_t id = GEM_IMAGE;
  qv_prompt v = {.count = 1, .images = {{.height = im->height, .width = im->width}}};
  int st = qv_gemma_project(c, model, &v, &id, &pixels, error, size);
  im->features = v.images[0].features;
  return st;
}

int main(int argc, char **argv) {
  if (argc < 6)
    return 2;
  char error[256] = "";
  qd_arch arch = qd_detect_arch(argv[1], error, sizeof error);
  qv_connector c = qv_probe(arch, argv[1]);
  if (!c.ops || (!c.ops->encode && arch != QD_ARCH_GEMMA4)) {
    fprintf(stderr, "no image tower in %s\n", argv[1]);
    return 1;
  }
  int url = !strcmp(argv[2], "url");
  qv_image im = {.height = (uint32_t)atoi(argv[2]), .width = (uint32_t)atoi(argv[3])};
  int own = !c.ops->weights || c.mmproj; // the encoder opens its own file
  int side = arch == QD_ARCH_GEMMA4 ? 48 : (int)qv_side(arch);
  uint8_t *pixels = NULL;
  if (url) {
    json_t *list = json_load_file(argv[3], 0, NULL);
    int layout = arch == QD_ARCH_INKLING2 ? QV_TILES : arch == QD_ARCH_MISTRAL5 ? QV_PIXTRAL : c.dust;
    int bad = qv_decode_image(json_array_get(list, 0), &im, &pixels, 0, layout);
    json_decref(list);
    if (bad)
      return 1;
    printf("%u %u\n", im.height, im.width);
  }
  size_t bytes = (size_t)im.height * im.width * (size_t)(side * side) * 4u;
  FILE *raw = fopen(argv[url ? 5 : 4], url ? "wb" : "rb");
  if (!url)
    pixels = malloc(bytes);
  if (!pixels || !raw ||
      (url ? fwrite(pixels, 1, bytes, raw) : fread(pixels, 1, bytes, raw)) != bytes)
    return 1;
  fclose(raw);
  c.directory = argv[1];
  qd_checkpoint *ck = own ? NULL : qd_checkpoint_open(argv[1], error, sizeof error);
  int metal = argc < 7 || strcmp(argv[6], "cpu"), st = (own || ck) ? 0 : -1;
  for (int run = 0; !st && run < 2; ++run) { // the second has warm files
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    free(im.features);
    im.features = NULL;
    st = c.ops->encode ? c.ops->encode(&c, ck, &im, pixels, metal, error, sizeof error)
                       : project(&c, argv[1], &im, pixels, error, sizeof error);
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%.1f ms\n", (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) / 1e6);
  }
  if (st) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  FILE *out = fopen(argv[url ? 4 : 5], "wb");
  size_t values = (size_t)im.height * im.width * (size_t)c.out;
  st = !out || fwrite(im.features, 2, values, out) != values;
  st |= out && fclose(out);
  free(im.features);
  free(pixels);
  qd_checkpoint_close(ck);
  return st;
}
