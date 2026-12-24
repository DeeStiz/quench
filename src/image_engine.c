// Reusable FLUX.2 Klein 4B image lane backed by MLX C (src/klein_*.c).
// Runs all MLX C operations on a dedicated affinity thread so cached weight
// maps, MLX streams, and cross-lane evictions always execute on the same thread
// while overlapping concurrently with Metal 4 LLM decoding on another thread.
#include "image_engine.h"
#include "lane_abi.h"

QUENCH_EXPORT_LANE_ABI(QD_LANE_PLUGIN_IMAGE, "image", qi_lane_api)

#include "flow.h"
#include "image_io.h"
#include "klein.h"
#include "tokenizer.h"

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

enum qi_cmd_kind {
  QI_CMD_NONE = 0,
  QI_CMD_GENERATE,
  QI_CMD_UNLOAD,
  QI_CMD_QUIT,
};

struct qi_engine {
  char model_dir[4096];
  qt_tokenizer *tok;
  int keep_resident;
  int loaded;
  int stream_open;
  uint64_t est_bytes;

  // Dedicated MLX C affinity thread state.
  pthread_t thread;
  pthread_mutex_t mu;
  pthread_cond_t cv_req;
  pthread_cond_t cv_done;
  enum qi_cmd_kind cmd;
  int cmd_done;
  int cmd_rc;
  const qi_request *cmd_req;
  qi_result *cmd_out;
  char *cmd_err;
  size_t cmd_err_size;
};

static char g_mlx_last_error[256];

static void mlx_error_cb(const char *message, void *user) {
  (void)user;
  if (message && *message)
    snprintf(g_mlx_last_error, sizeof g_mlx_last_error, "%s", message);
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int set_error(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

static int file_size(const char *dir, const char *rel, uint64_t *out) {
  char path[4096];
  if (snprintf(path, sizeof path, "%s/%s", dir, rel) >= (int)sizeof path)
    return -1;
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
    return -1;
  *out = (uint64_t)st.st_size;
  return 0;
}

static int tokenize_prompt(qt_tokenizer *tok, const char *prompt,
                           uint32_t ids[TEXT], char *error, size_t error_size) {
  qt_ids tokens = {0};
  const char *start = "<|im_start|>user\n";
  const char *end =
      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  int pad = qt_special(tok, "<|endoftext|>");
  if (pad != 151643 || qt_special(tok, "<|im_start|>") != 151644 ||
      qt_special(tok, "<|im_end|>") != 151645)
    return set_error(error, error_size, "invalid FLUX.2 Klein tokenizer");
  if (qt_encode(tok, start, strlen(start), 1, &tokens) ||
      qt_encode(tok, prompt, strlen(prompt), 0, &tokens) ||
      qt_encode(tok, end, strlen(end), 1, &tokens)) {
    qt_ids_free(&tokens);
    return set_error(error, error_size, "prompt tokenization failed");
  }
  if (tokens.count > TEXT) {
    qt_ids_free(&tokens);
    return set_error(error, error_size,
                     "prompt exceeds 512 tokens including template");
  }
  int length = (int)tokens.count;
  for (int i = 0; i < TEXT; ++i)
    ids[i] = i < length ? tokens.ids[i] : (uint32_t)pad;
  qt_ids_free(&tokens);
  return length;
}

// Runs exclusively on e->thread.
static void unload_on_worker(qi_engine *e) {
  klein_unload_all();
  if (e->stream_open) {
    mlx_stream_free(stream);
    stream = (mlx_stream){0};
    e->stream_open = 0;
  }
  e->loaded = 0;
}

// Runs exclusively on e->thread.
static int generate_on_worker(qi_engine *e, const qi_request *req,
                              qi_result *out, char *error, size_t error_size) {
  memset(out, 0, sizeof *out);
  if (!req->prompt || !*req->prompt || strlen(req->prompt) > 8192)
    return set_error(error, error_size, "prompt must be 1..8192 bytes");
  int w = req->width;
  int h = req->height;
  float *volatile ref_rgb = NULL;
  if (req->ref_image_data && req->ref_image_len > 0) {
    float *decoded = NULL;
    if (image_decode_memory(req->ref_image_data, req->ref_image_len, &w, &h,
                            &decoded) != 0)
      return set_error(error, error_size,
                       "could not decode the reference image (PNG or JPEG, at most 16384 "
                       "pixels a side and 40 megapixels)");
    ref_rgb = decoded;
  } else {
    if (!w)
      w = 512;
    if (!h)
      h = 512;
  }
  if (w < 256 || w > 2048 || (w % 16) != 0 || h < 256 || h > 2048 ||
      (h % 16) != 0) {
    free(ref_rgb);
    return set_error(error, error_size,
                     "width and height must be multiples of 16 in 256..2048");
  }

  uint32_t ids[TEXT];
  int length = tokenize_prompt(e->tok, req->prompt, ids, error, error_size);
  if (length < 0) {
    free(ref_rgb);
    return -1;
  }

  uint64_t seed = req->seed;
  if (!req->has_seed)
    arc4random_buf(&seed, sizeof seed);

  int n = (h / 16) * (w / 16);
  float *volatile noise_buf = malloc((size_t)n * 128 * sizeof(float));
  if (!noise_buf) {
    free(ref_rgb);
    return set_error(error, error_size, "out of memory for latent noise");
  }
  qf_noise_normal(noise_buf, n * 128, seed);

  g_mlx_last_error[0] = 0;
  mlx_set_error_handler(mlx_error_cb, NULL, NULL);
  if (!e->stream_open) {
    stream = mlx_default_gpu_stream_new();
    e->stream_open = 1;
  }
  size_t old_limit = 0;
  mlx_set_cache_limit(&old_limit, 512u << 20);
  model_root = e->model_dir;
  klein_set_keep_loaded(e->keep_resident);

  char trap_err[256] = {0};
  jmp_buf trap;
  if (setjmp(trap) != 0) {
    free(noise_buf);
    noise_buf = NULL;
    free(ref_rgb);
    ref_rgb = NULL;
    klein_set_progress_cb(NULL, NULL);
    klein_set_error_trap(NULL, NULL, 0);
    if (g_mlx_last_error[0])
      return set_error(error, error_size, "%s (%s)", trap_err, g_mlx_last_error);
    return set_error(error, error_size, "%s",
                     trap_err[0] ? trap_err : "image generation failed");
  }
  klein_set_error_trap(&trap, trap_err, sizeof trap_err);

  double start = now_s();
  A ref = none;
  if (ref_rgb) {
    if (req->progress_cb)
      req->progress_cb("Encoding image", 0, STEPS, 0.05f, req->progress_user);
    ref = encode_rgb(
        hold(mlx_array_new_data(ref_rgb, DIMS(1, h, w, 3), MLX_FLOAT32)));
    free(ref_rgb);
    ref_rgb = NULL;
  }
  if (req->progress_cb)
    req->progress_cb("Encoding prompt", 0, STEPS, 0.14f, req->progress_user);
  A context = encode_prompt(ids, length);
  double encoded = now_s();
  A input = hold(mlx_array_new_data(noise_buf, DIMS(n, 128), MLX_FLOAT32));
  free(noise_buf);
  noise_buf = NULL;
  klein_set_progress_cb(req->progress_cb, req->progress_user);
  A latent = denoise(input, context, ref, h / 16, w / 16);
  klein_set_progress_cb(NULL, NULL);
  double sampled = now_s();
  if (req->progress_cb)
    req->progress_cb("Decoding image", STEPS, STEPS, 0.90f, req->progress_user);
  A result = decode_rgb(latent, h / 16, w / 16);
  if (mlx_array_size(result) != (size_t)h * (size_t)w * 3)
    fail("decoded RGB dimensions mismatch");

  if (req->progress_cb)
    req->progress_cb("Encoding PNG", STEPS, STEPS, 0.97f, req->progress_user);
  uint8_t *png_data = NULL;
  size_t png_len = 0;
  if (image_encode_png(w, h, mlx_array_data_float32(result), &png_data,
                       &png_len))
    fail("PNG encoding failed");

  size_t peak = 0;
  mlx_get_peak_memory(&peak);
  double done = now_s();

  release_to(0);
  klein_set_error_trap(NULL, NULL, 0);
  e->loaded = e->keep_resident ? 1 : 0;

  out->png_data = png_data;
  out->png_len = png_len;
  out->seed = seed;
  out->width = w;
  out->height = h;
  out->encode_s = encoded - start;
  out->sample_s = sampled - encoded;
  out->decode_s = done - sampled;
  out->total_s = done - start;
  out->peak_gib = (double)peak / 1073741824.0;
  return 0;
}

static void *mlx_worker_main(void *arg) {
  qi_engine *e = arg;
  pthread_mutex_lock(&e->mu);
  for (;;) {
    while (e->cmd == QI_CMD_NONE)
      pthread_cond_wait(&e->cv_req, &e->mu);
    enum qi_cmd_kind cmd = e->cmd;
    if (cmd == QI_CMD_QUIT) {
      unload_on_worker(e);
      e->cmd = QI_CMD_NONE;
      e->cmd_done = 1;
      pthread_cond_signal(&e->cv_done);
      pthread_mutex_unlock(&e->mu);
      return NULL;
    }
    const qi_request *req = e->cmd_req;
    qi_result *out = e->cmd_out;
    char *err = e->cmd_err;
    size_t err_size = e->cmd_err_size;
    pthread_mutex_unlock(&e->mu);

    int rc = 0;
    if (cmd == QI_CMD_GENERATE)
      rc = generate_on_worker(e, req, out, err, err_size);
    else if (cmd == QI_CMD_UNLOAD)
      unload_on_worker(e);

    pthread_mutex_lock(&e->mu);
    e->cmd_rc = rc;
    e->cmd = QI_CMD_NONE;
    e->cmd_done = 1;
    pthread_cond_signal(&e->cv_done);
  }
}

static int run_worker_cmd(qi_engine *e, enum qi_cmd_kind cmd,
                          const qi_request *req, qi_result *out, char *error,
                          size_t error_size) {
  pthread_mutex_lock(&e->mu);
  e->cmd_req = req;
  e->cmd_out = out;
  e->cmd_err = error;
  e->cmd_err_size = error_size;
  e->cmd_done = 0;
  e->cmd = cmd;
  pthread_cond_signal(&e->cv_req);
  while (!e->cmd_done)
    pthread_cond_wait(&e->cv_done, &e->mu);
  int rc = e->cmd_rc;
  pthread_mutex_unlock(&e->mu);
  return rc;
}

qi_engine *qi_open(const char *model_dir, int keep_resident, char *error,
                   size_t error_size) {
  if (!model_dir || !*model_dir) {
    set_error(error, error_size, "missing image model directory");
    return NULL;
  }
  uint64_t te1 = 0, te2 = 0, dit = 0, vae = 0;
  if (file_size(model_dir, "text_encoder/model-00001-of-00002.safetensors", &te1) ||
      file_size(model_dir, "text_encoder/model-00002-of-00002.safetensors", &te2) ||
      file_size(model_dir, "transformer/diffusion_pytorch_model.safetensors", &dit) ||
      file_size(model_dir, "vae/diffusion_pytorch_model.safetensors", &vae)) {
    set_error(error, error_size,
              "%s does not contain FLUX.2 Klein 4B safetensors stages", model_dir);
    return NULL;
  }
  char tok_path[4096];
  if (snprintf(tok_path, sizeof tok_path, "%s/tokenizer", model_dir) >=
      (int)sizeof tok_path) {
    set_error(error, error_size, "image model path too long");
    return NULL;
  }
  qt_tokenizer *tok = qt_open(tok_path, error, error_size);
  if (!tok)
    return NULL;
  if (qt_special(tok, "<|endoftext|>") != 151643 ||
      qt_special(tok, "<|im_start|>") != 151644 ||
      qt_special(tok, "<|im_end|>") != 151645) {
    qt_free(tok);
    set_error(error, error_size, "unexpected FLUX.2 Klein tokenizer special IDs");
    return NULL;
  }
  qi_engine *e = calloc(1, sizeof *e);
  if (!e) {
    qt_free(tok);
    set_error(error, error_size, "out of memory");
    return NULL;
  }
  snprintf(e->model_dir, sizeof e->model_dir, "%s", model_dir);
  e->tok = tok;
  e->keep_resident = keep_resident ? 1 : 0;
  uint64_t te = te1 + te2;
  uint64_t workspace = 3ull << 29; // ~1.5 GiB activations + MLX buffer pool
  if (e->keep_resident) {
    e->est_bytes = te + dit + vae + workspace;
  } else {
    uint64_t peak_stage = te > dit ? te : dit;
    if (vae > peak_stage)
      peak_stage = vae;
    e->est_bytes = peak_stage + workspace;
  }
  if (pthread_mutex_init(&e->mu, NULL) != 0 ||
      pthread_cond_init(&e->cv_req, NULL) != 0 ||
      pthread_cond_init(&e->cv_done, NULL) != 0 ||
      pthread_create(&e->thread, NULL, mlx_worker_main, e) != 0) {
    qt_free(tok);
    free(e);
    set_error(error, error_size, "cannot start MLX image lane worker thread");
    return NULL;
  }
  return e;
}

void qi_unload(qi_engine *e) {
  if (!e)
    return;
  run_worker_cmd(e, QI_CMD_UNLOAD, NULL, NULL, NULL, 0);
}

void qi_close(qi_engine *e) {
  if (!e)
    return;
  run_worker_cmd(e, QI_CMD_QUIT, NULL, NULL, NULL, 0);
  pthread_join(e->thread, NULL);
  pthread_cond_destroy(&e->cv_done);
  pthread_cond_destroy(&e->cv_req);
  pthread_mutex_destroy(&e->mu);
  qt_free(e->tok);
  free(e);
}

int qi_is_loaded(const qi_engine *e) {
  if (!e)
    return 0;
  qi_engine *m = (qi_engine *)e;
  pthread_mutex_lock(&m->mu);
  int v = m->loaded;
  pthread_mutex_unlock(&m->mu);
  return v;
}

uint64_t qi_estimated_bytes(const qi_engine *e) { return e ? e->est_bytes : 0; }

int qi_generate_png(qi_engine *e, const qi_request *req, qi_result *out,
                    char *error, size_t error_size) {
  if (!e || !req || !out)
    return set_error(error, error_size, "invalid image request");
  return run_worker_cmd(e, QI_CMD_GENERATE, req, out, error, error_size);
}

void qi_result_free(qi_result *out) {
  if (!out)
    return;
  free(out->png_data);
  memset(out, 0, sizeof *out);
}
