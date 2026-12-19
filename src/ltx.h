#ifndef QUENCH_LTX_H
#define QUENCH_LTX_H
#include <stable-diffusion.h>
#define LTX_VAE "ltx-2.5-video-vae-conv-bf16.safetensors"
#define LTX_AUDIO_VAE "ltx-2.5-audio-vae-bf16.safetensors"
#define LTX_BF16 "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
#define LTX_PACKED "gemma4-12b-with-proj-ltx-2.5-bf16.gguf"
#define LTX_CONNECTORS "ltx-2.5-connectors.gguf"
#define LTX_Q8 "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf"
#define LTX_MLX_Q6 "ltx-2.5-22b-distilled-mlx-q6.safetensors"
#define LTX_MLX_Q4 "ltx-2.5-22b-distilled-mlx-q4.safetensors"
#define LTX_MLX_MIXED "ltx-2.5-22b-distilled-mlx-mixed.safetensors"
#define LTX_UPSCALER "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

sd_tensor_t *ltx_encode(const char *dir, const sd_tensor_t *first, int width,
                        int height);
sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int width,
                        int height, int frames);
sd_tensor_t *ltx_audio_decode(const char *dir, const sd_tensor_t *latent,
                              uint32_t *out_rate);
sd_tensor_t *ltx_upscale_latent(const char *dir, const sd_tensor_t *latent);
int ltx_sample_mlx(const char *dir, const char *weights_file,
                   const sd_tensor_t *vision, const sd_tensor_t *sound,
                   const sd_tensor_t *key, int width, int height, int frames,
                   int64_t seed, const float *sigmas, int n_steps,
                   const sd_tensor_t *init_video,
                   const sd_tensor_t *init_audio,
                   sd_tensor_t **out_video, sd_tensor_t **out_audio);
int ltx_sample_two_stage_mlx(const char *dir, const char *weights_file,
                             const sd_tensor_t *vision,
                             const sd_tensor_t *sound,
                             const sd_tensor_t *key_half,
                             const sd_tensor_t *key_full, int width, int height,
                             int frames, int64_t seed,
                             const float *sigmas_s1, int n_steps_s1,
                             const float *sigmas_s2, int n_steps_s2,
                             sd_tensor_t **out_video, sd_tensor_t **out_audio);

#define LTX_MAX_JOBS 16
typedef struct {
  const char *prompt;
  const char *output; // NULL only for dry runs
  int64_t seed;
} ltx_job;

int ltx_generate(const char *dir, const char *const paths[5],
                 const ltx_job *jobs, size_t count, int w, int h, int frames,
                 const sd_tensor_t *first, bool cache, bool buffered,
                 bool cache_image, const char *mlx_weights, bool two_stage);

#endif
