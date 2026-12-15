#pragma once
#include <stable-diffusion.h>
#define LTX_VAE "ltx-2.5-video-vae-conv-bf16.safetensors"
#define LTX_BF16 "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
#define LTX_PACKED "gemma4-12b-with-proj-ltx-2.5-bf16.gguf"
#define LTX_CONNECTORS "ltx-2.5-connectors.gguf"
#define LTX_Q8 "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf"

sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int width,
                        int height, int frames);

#define LTX_MAX_JOBS 16
typedef struct {
  const char *prompt;
  const char *output; // NULL only for dry runs
  int64_t seed;
} ltx_job;

int ltx_generate(const char *dir, const char *const paths[5],
                 const ltx_job *jobs, size_t count, int w, int h, int frames,
                 const sd_tensor_t *first, bool cache, bool buffered,
                 bool cache_image);
