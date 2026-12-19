#ifndef QUENCH_LTX_CACHE_H
#define QUENCH_LTX_CACHE_H
#include <limits.h>
#include <stable-diffusion.h>

typedef struct {
  char path[PATH_MAX];
  unsigned char key[32];
} ltx_cache;

// The key covers only the inputs to the text graph. The sampler owns the
// seed, duration and optional first frame.
bool ltx_cache_init(ltx_cache *cache, const char *home, const char *graph,
                    const char *prompt, const char *model, const char *text);
bool ltx_cache_read(const ltx_cache *cache, sd_tensor_t *pair[2]);
bool ltx_cache_write(const ltx_cache *cache, sd_tensor_t *const pair[2]);

// One normalized first frame, separate from the two prompt tensors.
typedef struct {
  ltx_cache slot;
  int64_t dims[5];
} ltx_image_cache;

bool ltx_image_init(ltx_image_cache *cache, const char *home, const char *graph,
                    const char *vae, const sd_tensor_t *pixels, int w, int h);
sd_tensor_t *ltx_image_read(const ltx_image_cache *cache);
bool ltx_image_write(const ltx_image_cache *cache, const sd_tensor_t *latent);

#endif
