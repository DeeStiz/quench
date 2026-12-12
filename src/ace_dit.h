// ACE-Music-V1-Flash DiT: the two Qwen3.5 text encoders, music-code and time
// conditioning, the 24-layer bidirectional hybrid tower with its refiner, the
// flow head and the streaming-window flow sampler. Math: docs/ace-dit.md.
//
// Lifecycle: either the host calls stage_open (src/stage_device.m) once, then
// ace_dit_open (refused while a stage session is open), or the host opens a
// stage session (src/stage_session.h) and ace_dit_open_in_session borrows it
// (ace_dit_close returns it). Weights are mapped read-only from
// dit/weights.safetensors (tensors at unaligned offsets are copied); scratch
// is allocated once for the limits given at open and stays until the device
// closes. Every graph is one synchronous submission appended after the
// current op list (stage_op_count) and truncated back to it, so ops another
// component recorded but has not run survive; calls are single-threaded.
#ifndef QUENCH_ACE_DIT_H
#define QUENCH_ACE_DIT_H

#include "stage_session.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint32_t hidden, intermediate, layers, heads, kv_heads, head_dim, rot;
  uint32_t lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel;
  uint32_t interval; // full_attention_interval (mlx_lm default 4)
  float eps, theta;
} ace_tower_config;

typedef struct {
  ace_tower_config tower, text;
  uint32_t vocab;                     // text encoder vocabulary
  uint32_t music_codes, music_width;  // ace_music_token_embed [codes, width]
  uint32_t time_rows, silence_rows;   // time_embed rows, silence_latents rows
  uint32_t latent;                    // 128
  // config.json "sampler" (num_steps is informational: upstream takes the
  // step count from the request, default 15 AB3 intervals).
  uint32_t num_steps;
  float cfg_scale, shift, apg_momentum, apg_eta, apg_threshold;
  float interval_start, interval_end;
  int guidance_cfg; // guidance_mode "cfg" (1) or "apg" (0)
} ace_dit_config;

// Scratch limits fixed at open (0 selects upstream's: 512 caption IDs, 2048
// lyric IDs, 768 frames).
typedef struct {
  uint32_t prompt, lyric, frames;
} ace_dit_limits;

enum { ACE_DIT_PROMPT_LIMIT = 512, ACE_DIT_LYRIC_LIMIT = 2048, ACE_DIT_WINDOW = 768,
       ACE_DIT_REFINER_SLOTS = 16, ACE_DIT_REFINER_LAYERS = 6 };

typedef struct ace_dit ace_dit;

int ace_dit_config_load(const char *dir, ace_dit_config *c, char *error, size_t size);
// config.json and every weights.safetensors header entry (names, dtypes,
// shapes, byte ranges); no Metal, no tensor payloads. config (with the
// header-derived table sizes) and tensors (the count) may be NULL.
int ace_dit_check(const char *dir, ace_dit_config *config, uint32_t *tensors, char *error,
                  size_t size);

ace_dit *ace_dit_open(const char *dir, const ace_dit_limits *limits, char *error,
                      size_t size);
ace_dit *ace_dit_open_in_session(qd_stage_session *s, const char *dir,
                                 const ace_dit_limits *limits, char *error, size_t size);
// Enable tiled BF16 projections before setting the condition.
void ace_dit_fast(ace_dit *d, int enabled);
void ace_dit_close(ace_dit *d);
const ace_dit_config *ace_dit_get_config(const ace_dit *d);
const char *ace_dit_error(const ace_dit *d);
double ace_dit_gpu_seconds(const ace_dit *d);
uint64_t ace_dit_device_bytes(const ace_dit *d);

// Encodes the caption and lyric IDs with their causal towers (kept until the
// next call). Both lists need at least one ID.
int ace_dit_set_condition(ace_dit *d, const uint32_t *caption, uint32_t captions,
                          const uint32_t *lyric, uint32_t lyrics);
// The last encoder outputs as floats (exact BF16 values), [rows, text hidden].
int ace_dit_condition(const ace_dit *d, int lyric, float *out, uint32_t *rows);

// The MLX solver grid: shift * u / (1 + (shift - 1) * u) with
// u = linspace(1, 0, steps + 1) as MLX computes it (fl(fl(-i) / steps) + 1),
// all in F32, then widened (steps + 1 values).
int ace_dit_grid(double *grid, uint32_t steps, float shift);

typedef int (*ace_dit_trace_fn)(void *context, const float *state, float time,
                                const float *velocity, uint32_t rows, int uncond);

typedef struct {
  const uint32_t *codes; // music codes (< music_codes)
  uint32_t frames;       // <= limits.frames (streaming: <= 768)
  const float *reference; // [reference_frames, latent] previous overlap
  uint32_t reference_frames, redo; // redo <= reference_frames < frames
  const float *noise;    // [frames, latent] initial noise
  uint32_t steps;        // solver intervals (AB3: steps + 1 evaluations)
  int euler;             // 0 = AB3 (upstream default), 1 = Euler
  float cfg_scale;       // 1 = no guidance (upstream default)
  int full_context;      // whole-song mode (odd length gets a silence row)
  const double *grid;    // optional steps + 1 nodes; NULL = ace_dit_grid
  ace_dit_trace_fn trace; // optional: every forward's input and output
  void *trace_context;
} ace_dit_window;

// Runs the window sampler; latent receives [frames, latent] floats.
int ace_dit_generate(ace_dit *d, const ace_dit_window *w, float *latent);

// Lower level (tests): fix a window's constant inputs for `frames` model rows
// (full_context: mask id 0 for rows >= valid), then evaluate one forward of
// state x [frames, latent] at time t (uncond: the null text condition).
int ace_dit_prepare(ace_dit *d, const uint32_t *codes, uint32_t frames,
                    uint32_t valid);
int ace_dit_forward(ace_dit *d, const float *x, float t, int uncond, float *velocity);

// Tests: rows of the prepared window's DiT sequence (P + L + 2 + frames; 0
// before a condition and a window), and the tower's residual stream. With h
// NULL (first 0) the sequence for state x at time t is assembled as in
// ace_dit_forward; otherwise layers [first, last) run on the residual h
// [rows, hidden] (rounded to BF16). out receives (last - first + 1) x rows x
// hidden floats: the input residual, then the residual after each layer.
uint32_t ace_dit_sequence_rows(const ace_dit *d);
int ace_dit_debug_tower(ace_dit *d, const float *x, float t, int uncond, const float *h,
                        uint32_t first, uint32_t last, float *out);

#endif
