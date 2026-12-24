// Modular media lane helpers for quench-server: base64 codec, multipart WAV
// extraction, dynamic dylib loaders for image/voice lanes, and LTX-2.5 video
// subprocess runner. Keeps libmlxc, libonnxruntime, and libstable-diffusion
// completely out of quench-server's link dependencies.
#ifndef QUENCH_SERVER_MEDIA_H
#define QUENCH_SERVER_MEDIA_H

#include "image_engine.h"
#include "server_paths.h"
#include "voice_engine.h"

#include <stddef.h>
#include <stdint.h>

char *qm_base64_encode(const uint8_t *src, size_t len);
int qm_base64_decode(const char *src, size_t len, uint8_t **out,
                     size_t *out_len);

// One field of a form. value points into the body and has no terminator.
typedef void (*qm_field_fn)(void *ctx, const char *name, const uint8_t *value, size_t len);

// Extract the "file" binary part (and optional "model" text field) from an
// HTTP multipart/form-data body. Returns 0 on success (file_out points into
// body without copying), -1 if boundary or file part is missing. Every other
// field goes to other, unless that is NULL.
int qm_multipart_extract(const char *content_type, const uint8_t *body,
                         size_t body_len, const uint8_t **file_out,
                         size_t *file_len, char *model_out, size_t model_cap,
                         qm_field_fn other, void *ctx);

typedef struct {
  const uint8_t *image_data;
  size_t image_len;
  char prompt[8193];
  char model[256];
  char size[64];
  char response_format[32];
  uint64_t seed;
  int has_seed;
  const char *error; // why a field that would change the picture is refused
} qm_image_edit_parts;

// Returns 0, or -1 when the image or the prompt is missing or error is set.
int qm_multipart_extract_image_edit(const char *content_type,
                                    const uint8_t *body, size_t body_len,
                                    qm_image_edit_parts *out);

// Each finds its library as qm_dlopen_sibling does (server_paths.h).
int qm_load_image_lane_api(const char *override_path, const char *program,
                           qi_lane_api *api, char *error, size_t err_size);
int qm_load_voice_lane_api(const char *override_path, const char *program,
                           qv_voice_lane_api *api, char *error,
                           size_t err_size);

// Resolve the quench-media binary path (override, beside argv0, or build/).
int qm_find_media_bin(const char *override_path, const char *argv0, char *out,
                      size_t out_size, char *error, size_t err_size);

// Validate an LTX-2.5 checkpoint directory (non-blocking metadata check).
int qm_validate_ltx_dir(const char *dir, int *has_mlx_q4, int *has_mlx_q6,
                        int *has_upscaler, char *error, size_t err_size);

// Decode arbitrary PNG/JPEG/HEIC bytes, apply EXIF orientation, center-crop
// to match target_w:target_h without stretching, scale to exact target_w x
// target_h, and write an upright sRGB PNG to out_path.
int qm_normalize_png_to_file(const uint8_t *img_bytes, size_t img_len,
                             int target_w, int target_h, const char *out_path,
                             char *error, size_t err_size);

// Whether a picture's file declares a size over the limit (src/image_size.h).
int qm_image_too_large(const uint8_t *data, size_t len);

typedef void (*qm_progress_fn)(const char *stage, int step, int total_steps,
                               float fraction, void *user);

typedef struct {
  const char *media_bin;
  const char *model_dir;
  const char *prompt;
  const char *image_path; // optional upright WxH PNG for I2V
  const char *sampler;    // "auto", "mlx-q4", "mlx-q6", "mlx-mixed", "sd"
  int width;
  int height;
  int seconds; // 1..4
  int two_stage;
  uint64_t seed;
  qm_progress_fn progress_cb;
  void *progress_user;
} qm_video_request;

typedef struct {
  uint8_t *mp4_data;
  size_t mp4_len;
  uint64_t seed;
  int width;
  int height;
  int seconds;
  int two_stage;
  double total_s;
} qm_video_result;

int qm_video_generate(const qm_video_request *req, qm_video_result *out,
                      char *error, size_t err_size);
void qm_video_result_free(qm_video_result *out);

#endif
