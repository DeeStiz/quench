#pragma once
#include <stable-diffusion.h>
#define LTX_VAE "ltx-2.5-video-vae-conv-bf16.safetensors"
sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int width,
                        int height, int frames);
int ltx_generate(const char *dir, const char *const paths[4],
                 const char *prompt, int w, int h, int frames, int64_t seed,
                 const sd_tensor_t *first, const char *out);
