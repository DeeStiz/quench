// Exercise the on-disk connector pair without executing a GPU graph.
#include "../src/ltx_cache.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static sd_tensor_t *tensor(int width, float value) {
  const int64_t dims[] = {width, 1024};
  size_t n = width * 1024;
  float *data = calloc(n, sizeof(float));
  assert(data);
  data[n - 1] = value;
  sd_tensor_t *t =
      sd_tensor_create(SD_TENSOR_F32, 2, dims, data, n * sizeof(float));
  free(data);
  assert(t);
  return t;
}

static void touch(const char *path) {
  FILE *f = fopen(path, "ab");
  assert(f && fputc(1, f) == 1 && !fclose(f));
}

static void first_frame(const char *home) {
  const int w = 256, h = 512;
  size_t n = 3u * w * h;
  unsigned char *pixels = calloc(n, 1);
  assert(pixels);
  sd_tensor_t *a = sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, w, h},
                                    pixels, n);
  sd_tensor_t *b = sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, h, w},
                                    pixels, n);
  pixels[n - 1] = 1;
  sd_tensor_t *c = sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, w, h},
                                    pixels, n);
  free(pixels);
  assert(a && b && c);
  ltx_image_cache slot, other;
  assert(ltx_image_init(&slot, home, "image", "model", a, w, h));
  assert(!ltx_image_read(&slot));
  assert(!ltx_image_init(&other, home, "image", "model", a, h, w));
  assert(!ltx_image_write(&slot, a));
  float latent[8 * 16 * 128] = {1};
  sd_tensor_t *key = sd_tensor_create(SD_TENSOR_F32, 5, slot.dims, latent,
                                      sizeof latent);
  assert(key && ltx_image_write(&slot, key));
  struct stat st;
  assert(!stat(slot.slot.path, &st) && (st.st_mode & 0777) == 0600);
  sd_tensor_t *out = ltx_image_read(&slot);
  assert(out && sd_tensor_rank(out) == 5 && sd_tensor_dim(out, 0) == 8 &&
         sd_tensor_dim(out, 1) == 16 &&
         !memcmp(sd_tensor_data(out), latent, sizeof latent));
  sd_tensor_free(out);
  assert(ltx_image_init(&other, home, "image", "model", b, h, w));
  assert(!ltx_image_read(&other) && !ltx_image_write(&other, key));
  assert(ltx_image_init(&other, home, "image", "model", c, w, h));
  assert(!ltx_image_read(&other));
  assert(ltx_image_init(&other, home, "new graph", "model", a, w, h));
  assert(!ltx_image_read(&other));
  touch("model");
  assert(ltx_image_init(&other, home, "image", "model", a, w, h));
  assert(!ltx_image_read(&other));
  FILE *f = fopen(slot.slot.path, "r+b");
  assert(f && !fseek(f, 64, SEEK_SET) && fputc(7, f) == 7 && !fclose(f));
  assert(!ltx_image_read(&slot));
  assert(!truncate(slot.slot.path, 64) && !ltx_image_read(&slot));
  sd_tensor_free(key);
  sd_tensor_free(a);
  sd_tensor_free(b);
  sd_tensor_free(c);
}

int main(int argc, char **argv) {
  assert(argc == 2 && !chdir(argv[1]));
  assert(!mkdir("Library", 0700) && !mkdir("Library/Caches", 0700));
  touch("model");
  touch("text");
  first_frame(argv[1]);
  ltx_cache slot, other;
  assert(ltx_cache_init(&slot, argv[1], "program", "a", "model", "text"));
  sd_tensor_t *out[2] = {0};
  sd_tensor_t *in[] = {tensor(4096, 2), tensor(2048, -3)};
  assert(!ltx_cache_read(&slot, out));
  assert(ltx_cache_write(&slot, in));
  struct stat st;
  assert(!stat(slot.path, &st) && (st.st_mode & 0777) == 0600);
  assert(ltx_cache_read(&slot, out));
  for (int i = 0; i < 2; i++) {
    assert(sd_tensor_type(out[i]) == SD_TENSOR_F32 &&
           sd_tensor_rank(out[i]) == 2);
    assert(sd_tensor_byte_size(out[i]) == sd_tensor_byte_size(in[i]));
    assert(!memcmp(sd_tensor_data(out[i]), sd_tensor_data(in[i]),
                   sd_tensor_byte_size(in[i])));
    sd_tensor_free(out[i]);
    out[i] = NULL;
  }
  assert(ltx_cache_init(&other, argv[1], "program", "b", "model", "text"));
  assert(!ltx_cache_read(&other, out));
  assert(
      ltx_cache_init(&other, argv[1], "new dimensions", "a", "model", "text"));
  assert(!ltx_cache_read(&other, out));
  touch("model");
  assert(ltx_cache_init(&other, argv[1], "program", "a", "model", "text"));
  assert(!ltx_cache_read(&other, out));
  assert(ltx_cache_write(&other, in));
  touch("text");
  assert(ltx_cache_init(&slot, argv[1], "program", "a", "model", "text"));
  assert(!ltx_cache_read(&slot, out));
  assert(ltx_cache_write(&slot, in));
  FILE *f = fopen(slot.path, "r+b");
  assert(f && !fseek(f, 99, SEEK_SET) && fputc(7, f) == 7 && !fclose(f));
  assert(!ltx_cache_read(&slot, out));
  assert(!truncate(slot.path, 64) && !ltx_cache_read(&slot, out));
  assert(!unlink(slot.path) && !symlink("model", slot.path));
  assert(!ltx_cache_read(&slot, out));
  sd_tensor_t *swapped[] = {in[1], in[0]};
  assert(!ltx_cache_write(&slot, swapped));
  assert(!out[0] && !out[1]);
  sd_tensor_free(in[0]);
  sd_tensor_free(in[1]);
  return 0;
}
