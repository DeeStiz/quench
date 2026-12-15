// Reusable FLUX.2 Klein 4B image generation lane interface (pure C ABI, no MLX
// headers exposed). Built into build/quench_image_lane.dylib and loaded
// dynamically by quench-server when --image-model is configured.
#ifndef QUENCH_IMAGE_ENGINE_H
#define QUENCH_IMAGE_ENGINE_H

#include <stddef.h>
#include <stdint.h>

typedef struct qi_engine qi_engine;

typedef struct {
  const char *prompt;
  int width;    // 256..1024, multiple of 16 (0 -> 512)
  int height;   // 256..1024, multiple of 16 (0 -> 512)
  uint64_t seed;
  int has_seed;
} qi_request;

typedef struct {
  uint8_t *png_data;
  size_t png_len;
  uint64_t seed;
  int width;
  int height;
  double encode_s;
  double sample_s;
  double decode_s;
  double total_s;
  double peak_gib;
} qi_result;

qi_engine *qi_open(const char *model_dir, int keep_resident, char *error,
                   size_t error_size);
void qi_unload(qi_engine *e);
void qi_close(qi_engine *e);
int qi_is_loaded(const qi_engine *e);
uint64_t qi_estimated_bytes(const qi_engine *e);
int qi_generate_png(qi_engine *e, const qi_request *req, qi_result *out,
                    char *error, size_t error_size);
void qi_result_free(qi_result *out);

// Dynamic loader function table used by quench-server via dlopen().
typedef struct {
  void *dl_handle;
  qi_engine *(*open)(const char *model_dir, int keep_resident, char *error,
                     size_t error_size);
  void (*unload)(qi_engine *e);
  void (*close)(qi_engine *e);
  int (*is_loaded)(const qi_engine *e);
  uint64_t (*estimated_bytes)(const qi_engine *e);
  int (*generate_png)(qi_engine *e, const qi_request *req, qi_result *out,
                      char *error, size_t error_size);
  void (*result_free)(qi_result *out);
} qi_lane_api;

#endif
