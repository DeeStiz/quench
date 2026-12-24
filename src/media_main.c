// Local FLUX.3 and LTX provider. Dry runs never open Metal.
#include "docs_url.h"
#include "image_io.h"
#include "ltx.h"
#include "media_output.h"
#include <errno.h>
#include <inttypes.h>
#include <jansson.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

static void die(const char *msg) {
  fprintf(stderr, "quench-media: %s\n", msg);
  exit(1);
}
static void log_message(enum sd_log_level_t level, const char *message,
                        void *user) {
  (void)user;
  if (level >= SD_LOG_WARN)
    fprintf(stderr, "%s\n", message);
}
static void check(sd_status_t status) {
  if (status != SD_STATUS_OK)
    die(sd_get_last_error());
}
static int64_t number(const char *s) {
  if (!*s || strspn(s, "0123456789") != strlen(s))
    die("expected unsigned decimal");
  errno = 0;
  int64_t n = strtoll(s, NULL, 10);
  if (errno)
    die("value out of range");
  return n;
}
static int dimension(const char *s) {
  int64_t n = number(s);
  if (n < 256 || n > 1024 || n % 16)
    die("use multiples of 16 between 256 and 1024");
  return (int)n;
}
static void join(char path[PATH_MAX], const char *base, const char *leaf) {
  if (!base || !*base ||
      snprintf(path, PATH_MAX, "%s/%s", base, leaf) >= PATH_MAX)
    die("invalid directory");
}
static bool readable_file(const char *path) {
  struct stat st;
  return !stat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
         !access(path, R_OK);
}

static void component(sd_opt_t *ctx, const char *key, const char *dir,
                      const char *file, bool dry, char path[PATH_MAX]) {
  join(path, dir, file);
  struct stat st;
  if (!dry && (stat(path, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
               access(path, R_OK))) {
    fprintf(stderr, "Missing or unreadable %s\n", path);
    die("check --weights or run tools/media_pack.py");
  }
  check(sd_opt_set_string(ctx, key, path));
}
static sd_tensor_t *reference(const char *file, int w, int h) {
  size_t n = 3u * w * h;
  float *rgb = malloc(n * sizeof(float));
  uint8_t *data = malloc(n);
  if (!rgb || !data)
    die("out of memory");
  if (image_read(file, w, h, rgb))
    die("expected upright PNG or JPEG matching output dimensions");
  for (size_t i = 0; i < n; i++)
    data[i] = (uint8_t)lrintf((rgb[i] + 1) * 127.5f);
  sd_tensor_t *t =
      sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, w, h}, data, n);
  free(rgb);
  free(data);
  if (!t)
    die(sd_get_last_error());
  return t;
}
static void require_slot(const char *home) {
  char path[PATH_MAX];
  join(path, home, ".config/build-router/quench");
  const char *slot = getenv("QUENCH_SLOT");
  if ((!access(path, F_OK) || errno != ENOENT) &&
      (!slot || strcmp(slot, "exclusive")))
    die("use quench-build gpu in an exclusive window");
}
static void fresh(const char *out, const char *suffix) {
  const char *ext = strrchr(out, '.');
  struct stat st;
  if (!ext || strcmp(ext, suffix))
    die("invalid output extension");
  if (!lstat(out, &st) || errno != ENOENT)
    die("supply a fresh output path");
}

// The manifest owns the strings until generation finishes. Validate every
// destination before loading weights, including in a batch dry run.
static json_t *batch_jobs(const char *file, ltx_job jobs[LTX_MAX_JOBS],
                          const char *prompt, int64_t seed, bool dry) {
  json_error_t error;
  json_t *list = json_load_file(file, JSON_REJECT_DUPLICATES, &error);
  if (!list) {
    fprintf(stderr, "%s:%d: %s\n", file, error.line, error.text);
    die("cannot read LTX batch");
  }
  size_t count = json_array_size(list);
  if (!count || count > LTX_MAX_JOBS)
    die("expected an array of 1 to 16 LTX jobs");
  struct stat dirs[LTX_MAX_JOBS];
  const char *names[LTX_MAX_JOBS];
  for (size_t i = 0; i < count; i++) {
    const char *text = prompt, *out = NULL;
    json_int_t value = seed;
    if (json_unpack_ex(json_array_get(list, i), &error, JSON_STRICT,
                       "{s:s,s?:s,s?:I}", "output", &out, "prompt", &text,
                       "seed", &value) ||
        !text || !*text || strlen(text) > 8192 || value < 0) {
      fprintf(stderr, "Invalid LTX job %zu\n", i + 1);
      die("expected output, a prompt and a nonnegative seed");
    }
    fresh(out, ".mp4");
    const char *slash = strrchr(out, '/');
    names[i] = slash ? slash + 1 : out;
    char parent[PATH_MAX] = ".";
    if (slash) {
      size_t n = names[i] - out;
      if (n >= sizeof parent)
        die("output directory too long");
      memcpy(parent, out, n);
      parent[n] = '\0';
    }
    if (stat(parent, &dirs[i]) || !S_ISDIR(dirs[i].st_mode))
      die("missing LTX output directory");
    for (size_t j = 0; j < i; j++)
      if (dirs[j].st_dev == dirs[i].st_dev && dirs[j].st_ino == dirs[i].st_ino &&
          !strcasecmp(names[j], names[i]))
        die("duplicate LTX output");
    jobs[i] = (ltx_job){text, out, value};
  }
  if (dry)
    for (size_t i = 0; i < count; i++)
      jobs[i].output = NULL;
  return list;
}

static void usage_to(FILE *out) {
  fprintf(out,
          "usage: quench-media --model flux3-klein|ltx-2.5 --prompt TEXT\n"
          "  [--weights DIR] [--image FILE] [--width W --height H] [--seed N]\n"
          "  [--seconds 1..4] [--cache-image] [--buffered-weights] [--no-prompt-cache] "
          "[--encoder bf16|packed|q8] [--sampler auto|mlx-q6|mlx-q4|mlx-mixed|sd] "
          "[--two-stage] [--reference-decoder] (--output NEW.png|NEW.mp4 "
          "| --dry-run)\n"
          "  or: quench-media --model ltx-2.5 --batch JOBS.json "
          "[--prompt DEFAULT] [--seed N] [--dry-run] [LTX options]\n");
}

static int usage(void) {
  usage_to(stderr);
  return 2;
}

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  const char *model = NULL, *prompt = NULL, *dir = NULL, *out = NULL,
             *images[10];
  size_t count = 0;
  int w = 0, h = 0;
  int64_t seed = 42, seconds = 0;
  const char *encoder = NULL, *batch = NULL, *sampler = NULL;
  bool buffered = false, cache = true, dry = false, reference_path = false;
  bool cache_image = false, two_stage = false;
  for (int i = 1; i < argc; i++) {
    const char *key = argv[i];
    if (!strcmp(key, "--buffered-weights")) {
      buffered = true;
      continue;
    }
    if (!strcmp(key, "--cache-image")) {
      cache_image = true;
      continue;
    }
    if (!strcmp(key, "--two-stage")) {
      two_stage = true;
      continue;
    }
    if (!strcmp(key, "--no-prompt-cache")) {
      cache = false;
      continue;
    }
    if (!strcmp(key, "--reference-decoder")) {
      reference_path = true;
      continue;
    }
    if (!strcmp(key, "--dry-run")) {
      dry = true;
      continue;
    }
    if (++i == argc || !argv[i][0])
      return usage();
    const char *value = argv[i];
    if (!strcmp(key, "--model"))
      model = value;
    else if (!strcmp(key, "--encoder")) {
      if (!strcmp(value, "bf16"))
        encoder = LTX_BF16;
      else if (!strcmp(value, "packed"))
        encoder = LTX_PACKED;
      else if (!strcmp(value, "q8"))
        encoder = LTX_Q8;
      else
        return usage();
    } else if (!strcmp(key, "--sampler")) {
      if (!strcmp(value, "auto") || !strcmp(value, "mlx-q6") ||
          !strcmp(value, "mlx-q4") || !strcmp(value, "mlx-mixed") ||
          !strcmp(value, "sd"))
        sampler = value;
      else
        return usage();
    } else if (!strcmp(key, "--batch"))
      batch = value;
    else if (!strcmp(key, "--prompt"))
      prompt = value;
    else if (!strcmp(key, "--weights"))
      dir = value;
    else if (!strcmp(key, "--output"))
      out = value;
    else if (!strcmp(key, "--seed"))
      seed = number(value);
    else if (!strcmp(key, "--width"))
      w = dimension(value);
    else if (!strcmp(key, "--height"))
      h = dimension(value);
    else if (!strcmp(key, "--image") && count < 10)
      images[count++] = value;
    else if (!strcmp(key, "--seconds")) {
      seconds = number(value);
      if (seconds < 1 || seconds > 4)
        return usage();
    } else
      return usage();
  }
  if (!model || (prompt && strlen(prompt) > 8192) ||
      (!batch && (!prompt || dry == (out != NULL))))
    return usage();
  bool video = !strcmp(model, "ltx-2.5");
  if (cache_image && (!video || reference_path || !count))
    return usage();
  if (batch && (!video || out || reference_path))
    return usage();
  if (reference_path && (encoder || buffered || !cache || sampler || two_stage))
    return usage();
  if (!video && (strcmp(model, "flux3-klein") || seconds || buffered ||
                 !cache || encoder || reference_path || sampler || two_stage))
    return usage();
  if (two_stage && (buffered || (sampler && !strcmp(sampler, "sd"))))
    return usage();
  if (!w)
    w = video ? 384 : 512;
  if (!h)
    h = video ? 256 : 512;
  if (video && (count > 1 || w % 32 || h % 32 || w > 768 || h > 768))
    die("video requires at most one input and multiples of 32 up to 768");
  if (two_stage && (w % 64 || h % 64))
    die("two-stage requires width and height to be multiples of 64");
  int frames = video ? (int)(seconds ? seconds : 1) * 24 + 1 : 1;
  if (out)
    fresh(out, video ? ".mp4" : ".png");
  ltx_job jobs[LTX_MAX_JOBS] = {{prompt, out, seed}};
  json_t *list = batch ? batch_jobs(batch, jobs, prompt, seed, dry) : NULL;
  size_t njobs = batch ? json_array_size(list) : 1;
  char root[PATH_MAX];
  const char *home = getenv("HOME");
  if (!dir) {
    join(root, home, video ? "models/LTX-2.5" : "models/flux-3-image-klein");
    dir = root;
  }
  sd_opt_t *opts = sd_ctx_opt_create();
  sd_opt_t *req = video ? sd_vid_gen_opt_create() : sd_img_gen_opt_create();
  if (!opts || !req)
    die("cannot allocate options");
  char paths[4][PATH_MAX];
  component(opts, "diffusion_model_path", dir,
            video ? "ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"
                  : "flux3-image-klein-Q8_0.gguf",
            dry, paths[0]);
  char connector[PATH_MAX], packed[PATH_MAX];
  const char *projection = paths[0];
  if (video && !reference_path) {
    join(connector, dir, LTX_CONNECTORS);
    join(packed, dir, LTX_PACKED);
    // Only a complete, explicitly installed pair supersedes safetensors.
    struct stat pst, cst;
    bool installed =
        !dry && !stat(packed, &pst) && S_ISREG(pst.st_mode) &&
        pst.st_size == 26231635456LL && !access(packed, R_OK) &&
        !stat(connector, &cst) && S_ISREG(cst.st_mode) &&
        cst.st_size == 1353417312LL && !access(connector, R_OK);
    if (!encoder && installed && !buffered)
      encoder = LTX_PACKED;
    if (encoder && !strcmp(encoder, LTX_PACKED)) {
      if (!dry && !installed)
        die("Expected " LTX_PACKED " and " LTX_CONNECTORS
            " (see " QD_DOCS "media.md)");
      projection = connector;
    }
  }
  component(opts, "llm_path", dir,
            video ? (encoder ? encoder : LTX_BF16)
                  : "Qwen3VL-4B-Instruct-Q8_0.gguf",
            dry, paths[1]);
  component(opts, "vae_path", dir, video ? LTX_VAE : "flux2-vae.safetensors",
            dry, paths[2]);
  if (video)
    component(opts, "audio_vae_path", dir, "ltx-2.5-audio-vae-bf16.safetensors",
              dry, paths[3]);
  for (size_t i = 0; i < njobs; i++)
    printf("%s %dx%d seed %" PRId64 " steps %s frames %d inputs %zu\n", model,
           w, h, jobs[i].seed, two_stage ? "8+3" : (video ? "8" : "16"), frames,
           count);
  fflush(stdout);
  if (!dry) {
    require_slot(home);
    sd_set_log_callback(log_message, NULL, false);
  }
  if (video && !reference_path) {
    const char *mlx_weights = NULL;
    char mlx_path[PATH_MAX];
    if (sampler && !strcmp(sampler, "mlx-q6")) {
      join(mlx_path, dir, LTX_MLX_Q6);
      if (!dry && !readable_file(mlx_path))
        die("missing " LTX_MLX_Q6 " (run build/quench-ltx-mlx-pack q6 DIR)");
      mlx_weights = LTX_MLX_Q6;
    } else if (sampler && !strcmp(sampler, "mlx-q4")) {
      join(mlx_path, dir, LTX_MLX_Q4);
      if (!dry && !readable_file(mlx_path))
        die("missing " LTX_MLX_Q4 " (run build/quench-ltx-mlx-pack q4 DIR)");
      mlx_weights = LTX_MLX_Q4;
    } else if (sampler && !strcmp(sampler, "mlx-mixed")) {
      join(mlx_path, dir, LTX_MLX_MIXED);
      if (!dry && !readable_file(mlx_path))
        die("missing " LTX_MLX_MIXED " (run build/quench-ltx-mlx-pack mixed DIR)");
      mlx_weights = LTX_MLX_MIXED;
    } else if ((!sampler || !strcmp(sampler, "auto")) && !dry && !buffered) {
      join(mlx_path, dir, LTX_MLX_Q6);
      if (readable_file(mlx_path)) {
        mlx_weights = LTX_MLX_Q6;
      } else {
        join(mlx_path, dir, LTX_MLX_Q4);
        if (readable_file(mlx_path))
          mlx_weights = LTX_MLX_Q4;
      }
    }
    if (two_stage && !dry) {
      if (!mlx_weights)
        die("two-stage requires packed MLX weights (run build/quench-ltx-mlx-pack)");
      join(mlx_path, dir, LTX_UPSCALER);
      if (!readable_file(mlx_path))
        die("missing " LTX_UPSCALER
            " (run tools/media_pack.py ltx-2.5-upscaler DIR)");
    }
    const char *files[] = {paths[0], paths[1], paths[2], paths[3], projection};
    sd_tensor_t *first = count ? reference(images[0], w, h) : NULL;
    sd_opt_free(req);
    sd_opt_free(opts);
    int rc = ltx_generate(dir, files, jobs, njobs, w, h, frames, first, cache,
                          buffered, cache_image, mlx_weights, two_stage);
    json_decref(list);
    if (first)
      sd_tensor_free(first);
    if (rc)
      die("LTX generation failed");
    return 0;
  }
  check(sd_opt_set_int(opts, "n_threads", 8));
  check(sd_opt_set_bool(opts, "enable_mmap", true));
  check(sd_opt_set_string(opts, "params_backend", video ? "disk" : "cpu"));
  check(sd_opt_set_bool(opts, "flash_attn", true));
  check(sd_opt_set_string(req, "prompt", prompt));
  check(sd_opt_set_int(req, "width", w));
  check(sd_opt_set_int(req, "height", h));
  check(sd_opt_set_int(req, "seed", seed));
  check(sd_opt_set_int(req, "sample.steps", video ? 8 : 16));
  check(sd_opt_set_float(req, "sample.guidance.txt_cfg", 1));
  check(sd_opt_set_string(req, "sample.method", video ? "euler_a" : "euler"));
  if (video) {
    // LTX-2.5 distilled stage one, with the endpoint frame for temporal
    // compression.
    const float sigmas[] = {1,         0.99375f, 0.9875f,   0.98125f, 0.975f,
                            0.909375f, 0.725f,   0.421875f, 0};
    check(sd_opt_set_floats(req, "sample.sigmas", sigmas, 9));
    check(sd_opt_set_float(req, "sample.eta", 1));
    check(sd_opt_set_int(req, "video_frames", frames));
    check(sd_opt_set_int(req, "fps", 24));
  }
  if (count) {
    sd_tensor_t *owned[10];
    const sd_tensor_t *refs[10];
    for (size_t i = 0; i < count; i++)
      refs[i] = owned[i] = reference(images[i], w, h);
    if (video) {
      // The LTX mask is 1 - strength on the first latent frame.
      check(sd_opt_set_float(req, "strength", 1));
      check(sd_opt_set_tensor(req, "init_image", refs[0]));
    } else
      check(sd_opt_set_tensors(req, "ref_images", refs, count));
    for (size_t i = 0; i < count; i++)
      sd_tensor_free(owned[i]);
  }
  if (!dry) {
    sd_ctx_t *ctx = NULL;
    check(sd_ctx_create(opts, &ctx));
    sd_result_t *result = NULL;
    check(video ? sd_generate_video(ctx, req, &result)
                : sd_generate_image(ctx, req, &result));
    sd_ctx_free(ctx);
    int rc;
    if (video) {
      const sd_video_t *v = sd_result_get_video(result);
      if (!v)
        die(sd_get_last_error());
      if (!v->audio.data)
        die("LTX returned no audio");
      fprintf(stderr,
              "Decoded %" PRId64 " frames at %d fps, %" PRId64
              " audio samples at %u Hz\n",
              sd_tensor_dim(v->data, 3), v->fps,
              sd_tensor_dim(v->audio.data, 1), v->audio.sample_rate);
      rc = media_mp4(out, w, h, frames, v);
    } else {
      rc = media_png(out, w, h, sd_result_get_image(result, 0));
    }
    sd_result_free(result);
    if (rc)
      die("invalid result or output failure");
  }
  sd_opt_free(req);
  sd_opt_free(opts);
  return 0;
}
