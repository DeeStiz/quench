// LTX 2.5 single-stage sampling through the pinned provider's graph API.
// Encode prompts before opening the diffusion model. A batch reuses a
// single sampler context and always starts a fresh graph and RNG per clip.
#include "ltx.h"
#include "ltx_cache.h"
#include "media_output.h"
#include <dispatch/dispatch.h>
#include <inttypes.h>
#include <jansson.h>
#include <limits.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

// Native MLX C image VAE encoder version tag for the image cache key.
static const char image_tag[] = "quench-mlx-ltx-vae-encode-f32-v1";

static const char first_frame[] =
    " initial = tensor::replace_slice(empty, key, axis=2, start=0)\n"
    " mask0 = tensor::index_fill(tensor::full(shape, 1), axis=2, indices=[0], "
    "value=0)\n"
    " mask = tensor::concat([mask0, tensor::full(tail_shape, 1)], axis=3)\n";

// Resource paths must be literal JSON strings. Bind the prompt and image as
// data.
static const char encoder[] =
    "# version: 0.0.0\n"
    "var {\n model_path=%s\n text_path=%s\n}\n"
    "fn main(prompt) {\n"
    " text=load_text_encoder(text_path, family=\"ltxav\", "
    "%sprojection_path=model_path, "
    "attn_type=\"flash\")\n"
    " cond=encode_prompt(text,prompt,width=%d,height=%d,clip_skip=0)\n"
    " return {vision=cond.crossattn,sound=cond.extra_crossattn[0]}\n"
    "}\n";

// Same model identity and placement as the sampler. Executing this tiny
// graph with eager_load populates the reusable context while the VAE runs.
static const char preload_graph[] =
    "# version: 0.0.0\n"
    "var {\n model_path=%s\n}\n"
    "fn main() {\n"
    " model=load_dit(model_path, family=\"ltxav\", attn_type=\"flash\")\n"
    " return {ready=1}\n"
    "}\n";

// The pinned LTX audio VAE uses 16 frequency bins, 8 channels and 25
// latent ticks per second. Include the video endpoint before rounding up.
static const char graph[] =
    "# version: 0.0.0\n"
    "var {\n model_path=%s\n "
    "width=%d\n height=%d\n frames=%d\n seed=%" PRId64 "\n}\n"
    "fn main(vision,sound%s) {\n"
    " model=load_dit(model_path, family=\"ltxav\", %s"
    "attn_type=\"flash\")\n"
    " rng=make_rng(\"cuda\",seed=seed)\n"
    " shape=[%d,%d,%d,128,1]\n"
    " empty=tensor::zeros(shape)\n"
    " sound_shape=[16,%d,8,1]\n"
    " count=math::product(sound_shape)\n"
    " span=shape[0]*shape[1]*shape[2]\n"
    " tail_shape=[shape[0],shape[1],shape[2],math::ceil_div(count,span),1]\n"
    "%s"
    " base=tensor::concat([initial,tensor::zeros(tail_shape)],axis=3)\n"
    " conditioning={crossattn=vision,extra_crossattn=[sound]}\n"
    " pred=predictor(model,conditioning,guidance=3.5,audio_length=sound_shape["
    "1],fps=24)\n"
    " guided=cfg(pred,pred,scale=1.0)\n"
    " sigmas=tensor::vector([1.0,0.99375,0.9875,0.98125,0.975,0.909375,0.725,0."
    "421875,0.0],dtype=\"f32\")\n"
    " noisy=add_noise(guided,base,tensor::randn_like(base,rng=rng),sigma="
    "sigmas[0])\n"
    " z=sample(noisy,sigmas,predict=guided,method=\"euler_a\",rng=rng,eta=1.0%"
    "s)\n"
    " tail=z[:,:,:,128:]\n"
    " flat=tensor::reshape(tail,[tensor::numel(tail)])\n"
    " return {latent=z[:,:,:,:128], "
    "audio=tensor::reshape(flat[:count],sound_shape)}\n"
    "}\n";

static const char audio_graph[] =
    "# version: 0.0.0\n"
    "var {\n audio_path=%s\n}\n"
    "fn main(samples) {\n"
    " audio=load_audio_vae(audio_path, family=\"ltxav\", "
    "params_backend=\"disk\", attn_type=\"flash\")\n"
    " wave=audio_vae_decode(audio,samples)\n"
    " return {pcm=wave.samples, rate=wave.sample_rate}\n"
    "}\n";

static double seconds(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec + 1e-9 * now.tv_nsec;
}

// Start-up costs such as bringing mapped transformer weights into memory
// can dominate the first evaluation. Report each step independently of
// first-frame encoding, audio reconstruction and MP4 publication.
static void step_progress(const sd_generation_progress_t *event, void *user) {
  (void)user;
  if (event->completed > 0 && event->stage_data &&
      !strcmp(event->stage, "sampling")) {
    const sd_sampling_progress_t *step = event->stage_data;
    fprintf(stderr, "LTX step %" PRId64 "/%" PRId64 " %.4f s\n",
            event->completed, event->total, step->step_seconds);
  }
}

typedef enum { PROMPT, IMAGE, PRELOAD, SAMPLE, AUDIO } stage;

// Configure once. Changing placement on a live context can evict its models.
static sd_dgl_result_t *run(sd_dgl_ctx_t **slot, bool reuse,
                            const char *program, const sd_dgl_input_t *args,
                            size_t count, bool mapped, stage phase) {
  sd_dgl_result_t *result = NULL;
  if (!*slot) {
    sd_dgl_ctx_t *ctx = reuse ? sd_dgl_ctx_create() : sd_dgl_ctx_create_once();
    *slot = ctx;
    const char *budget = phase == PROMPT ? "32" : "20";
    bool sampling = phase == PRELOAD || phase == SAMPLE;
    if (!ctx ||
        (sampling && sd_dgl_ctx_set_progress_callback(
                         ctx, step_progress, NULL, NULL) != SD_STATUS_OK) ||
        (phase == PRELOAD && !sd_dgl_ctx_set(ctx, "eager_load", "true")) ||
        !sd_dgl_ctx_set(ctx, "n_threads", "8") ||
        !sd_dgl_ctx_set(ctx, "max_vram", mapped ? budget : "16") ||
        !sd_dgl_ctx_set(ctx, "enable_mmap", mapped ? "true" : "false"))
      goto error;
  }
  if (sd_dgl_run(*slot, program, args, count, &result) == SD_STATUS_OK)
    return result;
error:
  fprintf(stderr, "LTX graph: %s\n", sd_get_last_error());
  if (result)
    sd_dgl_result_free(result);
  return NULL;
}

static int condition(sd_dgl_ctx_t **ctx, bool reuse, const char *encode,
                     const char *const paths[5], const char *prompt,
                     bool cache, bool map_text, sd_tensor_t *emb[2]) {
  sd_dgl_input_t input = {"prompt", SD_DGL_INPUT_STRING, {.string = prompt}};
  double start = seconds();
  ltx_cache slot;
  bool enabled = cache && ltx_cache_init(&slot, getenv("HOME"), encode,
                                         prompt, paths[4], paths[1]);
  bool hit = enabled && ltx_cache_read(&slot, emb);
  if (!hit) {
    sd_dgl_result_t *encoded =
        run(ctx, reuse, encode, &input, 1, map_text, PROMPT);
    if (!encoded)
      return -1;
    const sd_tensor_t *v = sd_dgl_result_tensor(encoded, "vision");
    const sd_tensor_t *a = sd_dgl_result_tensor(encoded, "sound");
    if (!v || !a) {
      sd_dgl_result_free(encoded);
      return -1;
    }
    emb[0] = sd_tensor_retain(v);
    emb[1] = sd_tensor_retain(a);
    sd_dgl_result_free(encoded);
    if (enabled && !ltx_cache_write(&slot, emb))
      fprintf(stderr, "LTX prompt not cached\n");
  }
  fprintf(stderr, "LTX prompt %.3f s (cache %s)\n", seconds() - start,
          hit       ? "hit"
          : enabled ? "miss"
                    : "off");
  return 0;
}

typedef struct {
  const char *dir, *program;
  int w, h, frames;
  const sd_tensor_t *video, *audio;
  sd_tensor_t *rgb;
  sd_tensor_t *mlx_pcm;
  uint32_t mlx_rate;
  sd_dgl_result_t *wave;
  bool mapped, mlx_audio;
  double audio_time, video_time;
} decode_pair;

static void decode_track(void *data, size_t index) {
  decode_pair *d = data;
  double start = seconds();
  if (index == 0) {
    d->rgb = ltx_decode(d->dir, d->video, d->w, d->h, d->frames);
    d->video_time = seconds() - start;
  } else if (d->mlx_audio) {
    d->mlx_pcm = ltx_audio_decode(d->dir, d->audio, &d->mlx_rate);
    d->audio_time = seconds() - start;
  } else {
    sd_dgl_ctx_t *ctx = NULL;
    sd_dgl_input_t input = {"samples", SD_DGL_INPUT_TENSOR, {.tensor = d->audio}};
    d->wave = run(&ctx, false, d->program, &input, 1, d->mapped, AUDIO);
    if (ctx)
      sd_dgl_ctx_free(ctx);
    d->audio_time = seconds() - start;
  }
}

static int publish_tensors(const char *dir, const char *out, int w, int h,
                           int frames, const sd_tensor_t *video,
                           const sd_tensor_t *audio, double start,
                           const char *program, bool mapped, bool mlx_audio) {
  double decode = seconds();
  decode_pair pair = {.dir = dir, .program = program, .mapped = mapped,
                      .mlx_audio = mlx_audio, .w = w, .h = h, .frames = frames,
                      .video = video, .audio = audio};
  int rc = -1;
  // Run native MLX audio + video sequentially so neither contends for GPU or
  // MLX's process-global buffer cache; keep concurrent ggml+MLX for sd path.
  if (pair.video && pair.audio) {
    if (mlx_audio) {
      decode_track(&pair, 1);
      if (pair.mlx_pcm)
        decode_track(&pair, 0);
    } else if (mapped) {
      dispatch_apply_f(2, DISPATCH_APPLY_AUTO, &pair, decode_track);
    } else {
      decode_track(&pair, 1);
      if (pair.wave)
        decode_track(&pair, 0);
    }
  }
  if (pair.rgb && (pair.mlx_pcm || pair.wave)) {
    const sd_tensor_t *pcm = pair.mlx_pcm
                                 ? pair.mlx_pcm
                                 : sd_dgl_result_tensor(pair.wave, "pcm");
    int64_t rate = pair.mlx_pcm ? (int64_t)pair.mlx_rate : 0;
    bool rate_ok =
        pair.mlx_pcm ||
        sd_dgl_value_get_int(
            sd_dgl_value_field(sd_dgl_result_root(pair.wave), "rate"), &rate) ==
            SD_STATUS_OK;
    if (pcm && rate_ok && rate > 0 && rate <= 96000) {
      fprintf(stderr, "LTX sampling %.3f s, audio %.3f s, video %.3f s, "
                      "decode wall %.3f s\n", decode - start, pair.audio_time,
              pair.video_time, seconds() - decode);
      sd_video_t clip = {pair.rgb, 24, {(uint32_t)rate, pcm}};
      rc = media_mp4(out, w, h, frames, &clip);
    }
  }
  if (pair.rgb)
    sd_tensor_free(pair.rgb);
  if (pair.mlx_pcm)
    sd_tensor_free(pair.mlx_pcm);
  if (pair.wave)
    sd_dgl_result_free(pair.wave);
  return rc;
}

static int publish(const char *dir, const char *out, int w, int h, int frames,
                   sd_dgl_result_t *result, double start, const char *program,
                   bool mapped) {
  int rc = publish_tensors(dir, out, w, h, frames,
                           sd_dgl_result_tensor(result, "latent"),
                           sd_dgl_result_tensor(result, "audio"),
                           start, program, mapped, false);
  sd_dgl_result_free(result);
  return rc;
}

static void report_job(size_t i, size_t count, double start) {
  task_vm_info_data_t info;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  fprintf(stderr, "LTX job %zu/%zu %.3f s", i + 1, count, seconds() - start);
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) ==
          KERN_SUCCESS && n >= TASK_VM_INFO_REV1_COUNT)
    fprintf(stderr, ", process footprint %.0f MiB", info.phys_footprint / 1048576.);
  fputc('\n', stderr);
}

typedef struct {
  const char *dir, *warm;
  const sd_tensor_t *first;
  int w, h;
  sd_dgl_ctx_t *sampler;
  sd_tensor_t *key;
} prepare_pair;

static void prepare(void *data, size_t index) {
  prepare_pair *p = data;
  double start = seconds();
  if (index) {
    sd_dgl_result_t *r =
        run(&p->sampler, true, p->warm, NULL, 0, true, PRELOAD);
    if (r) {
      fprintf(stderr, "LTX transformer preload %.3f s\n", seconds() - start);
      sd_dgl_result_free(r);
    } else if (p->sampler) {
      // Loading early is optional. Retry normally after image encoding.
      sd_dgl_ctx_free(p->sampler);
      p->sampler = NULL;
    }
  } else {
    p->key = ltx_encode(p->dir, p->first, p->w, p->h);
    fprintf(stderr, "LTX image encode %.3f s\n", seconds() - start);
  }
}

static bool prepare_image(const char *dir, sd_dgl_ctx_t **sampler,
                          sd_tensor_t **key, const sd_tensor_t *first, int w,
                          int h, bool mapped, bool dry, bool cache,
                          const char *model, const char *vae_path,
                          bool use_mlx) {
  double start = seconds();
  char warm[1024 + 6 * PATH_MAX];
  int m = snprintf(warm, sizeof warm, preload_graph, model);
  if (m < 0 || m >= (int)sizeof warm)
    return false;
  if (dry)
    return sd_dgl_check_inputs(warm, NULL, 0) == SD_STATUS_OK;

  ltx_image_cache slot;
  bool enabled = cache && ltx_image_init(&slot, getenv("HOME"), image_tag,
                                         vae_path, first, w, h);
  if (enabled)
    *key = ltx_image_read(&slot);
  bool hit = *key != NULL;
  if (!hit) {
    prepare_pair p = {.dir = dir, .warm = warm, .first = first, .w = w, .h = h};
    if (mapped && !use_mlx)
      dispatch_apply_f(2, DISPATCH_APPLY_AUTO, &p, prepare);
    else
      prepare(&p, 0);
    *sampler = p.sampler;
    *key = p.key;
    if (!*key)
      return false;
    if (enabled && !ltx_image_write(&slot, *key))
      fprintf(stderr, "LTX image not cached\n");
  }
  fprintf(stderr, "LTX image preparation %.3f s (cache %s)\n", seconds() - start,
          hit ? "hit" : enabled ? "miss" : "off");
  return true;
}

static const float ltx_distilled_sigmas[9] = {
    1.0f,     0.99375f, 0.9875f, 0.98125f, 0.975f,
    0.909375f, 0.725f,  0.421875f, 0.0f};
static const float ltx_stage2_sigmas[4] = {0.909375f, 0.725f, 0.421875f, 0.0f};

static sd_tensor_t *downsample_2x_rgb(const sd_tensor_t *src, int w, int h) {
  int w2 = w / 2, h2 = h / 2;
  const uint8_t *in = sd_tensor_data(src);
  if (!in || w2 <= 0 || h2 <= 0)
    return NULL;
  size_t n = (size_t)3 * (size_t)w2 * (size_t)h2;
  uint8_t *out = malloc(n);
  if (!out)
    return NULL;
  for (int y = 0; y < h2; y++) {
    const uint8_t *r0 = in + (size_t)(2 * y) * (size_t)w * 3;
    const uint8_t *r1 = in + (size_t)(2 * y + 1) * (size_t)w * 3;
    uint8_t *dst = out + (size_t)y * (size_t)w2 * 3;
    for (int x = 0; x < w2; x++) {
      for (int c = 0; c < 3; c++) {
        int s = r0[6 * x + c] + r0[6 * x + 3 + c] + r1[6 * x + c] +
                r1[6 * x + 3 + c] + 2;
        dst[3 * x + c] = (uint8_t)(s >> 2);
      }
    }
  }
  sd_tensor_t *t =
      sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, w2, h2}, out, n);
  free(out);
  return t;
}

static int generate(const char *dir, const char *const paths[5],
                    const ltx_job *jobs, size_t count, int w, int h, int frames,
                    const sd_tensor_t *first, bool cache, bool mapped,
                    bool map_text, const char *encode, char *const quoted[5],
                    bool cache_image, const char *mlx_weights, bool two_stage) {
  sd_tensor_t *pairs[LTX_MAX_JOBS][2] = {0};
  sd_dgl_ctx_t *ctx = NULL;
  bool reuse = count > 1, dry = !jobs[0].output;
  sd_tensor_t *key = NULL, *key_half = NULL;
  char audio[1024 + 6 * PATH_MAX];
  int len = snprintf(audio, sizeof audio, audio_graph, quoted[3]);
  if (len < 0 || len >= (int)sizeof audio)
    return -1;
  int rc = -1;
  if (!dry)
    fprintf(stderr, "LTX encoder %s (%s), sampler %s%s\n", paths[1],
            map_text ? "mapped" : "buffered",
            mlx_weights ? mlx_weights : (mapped ? "mapped" : "buffered"),
            two_stage ? " (two-stage)" : "");
  // At most 16 pairs of 24 MiB. The text model never overlaps the sampler.
  for (size_t i = 0; i < count; i++) {
    const char *prompt = jobs[i].prompt;
    if (dry) {
      sd_dgl_input_t input = {"prompt", SD_DGL_INPUT_STRING, {.string = prompt}};
      if (sd_dgl_check_inputs(encode, &input, 1) != SD_STATUS_OK)
        goto invalid;
      const float zero = 0;
      pairs[i][0] = sd_tensor_create(SD_TENSOR_F32, 0, NULL, &zero, sizeof zero);
      if (!pairs[i][0])
        goto done;
      pairs[i][1] = sd_tensor_retain(pairs[i][0]);
      continue;
    }
    size_t j = 0;
    while (j < i && strcmp(prompt, jobs[j].prompt))
      j++;
    if (j < i) {
      for (int k = 0; k < 2; k++)
        pairs[i][k] = sd_tensor_retain(pairs[j][k]);
      fprintf(stderr, "LTX prompt reused from job %zu\n", j + 1);
    } else if (condition(&ctx, reuse, encode, paths, prompt, cache, map_text,
                         pairs[i]))
      goto done;
  }
  if (ctx) {
    sd_dgl_ctx_free(ctx);
    ctx = NULL;
  }
  if (first && !prepare_image(dir, &ctx, &key, first, w, h, mapped, dry,
                              cache_image, quoted[0], paths[2],
                              mlx_weights != NULL))
    goto done;
  if (first && two_stage && !dry) {
    // Encode the half-resolution key directly (~0.09 s) without overwriting
    // the full-resolution image cache entry.
    sd_tensor_t *half = downsample_2x_rgb(first, w, h);
    bool ok = half && prepare_image(dir, &ctx, &key_half, half, w / 2, h / 2,
                                    mapped, false, false, quoted[0], paths[2],
                                    true);
    if (half)
      sd_tensor_free(half);
    if (!ok)
      goto done;
  }
  for (size_t i = 0; i < count; i++) {
    double start = seconds();
    int64_t seed = jobs[i].seed;
    if (dry || !mlx_weights) {
      char program[8192 + 24 * PATH_MAX];
      const char disk[] = "params_backend=\"disk\", ";
      int n = snprintf(program, sizeof program, graph, quoted[0],
                       w, h, frames, seed, first ? ", key" : "",
                       mapped ? "" : disk, w / 32, h / 32, (frames - 1) / 8 + 1,
                       (frames * 25 + 23) / 24,
                       first ? first_frame : " initial=empty\n",
                       first ? ",base=base,denoise_mask=mask,mask_input=true" : "");
      if (n < 0 || n >= (int)sizeof program)
        goto done;
      sd_dgl_input_t args[] = {
          {"vision", SD_DGL_INPUT_TENSOR, {.tensor = pairs[i][0]}},
          {"sound", SD_DGL_INPUT_TENSOR, {.tensor = pairs[i][1]}},
          {"key", SD_DGL_INPUT_TENSOR, {.tensor = dry ? first : key}}};
      if (dry) {
        sd_dgl_input_t a = {
            "samples", SD_DGL_INPUT_TENSOR, {.tensor = pairs[i][0]}};
        if (sd_dgl_check_inputs(audio, &a, 1) != SD_STATUS_OK ||
            sd_dgl_check_inputs(program, args, first ? 3 : 2) != SD_STATUS_OK)
          goto invalid;
        continue;
      }
      sd_dgl_result_t *result = run(&ctx, reuse, program, args, first ? 3 : 2,
                                    mapped, SAMPLE);
      for (int k = 0; k < 2; k++) {
        sd_tensor_free(pairs[i][k]);
        pairs[i][k] = NULL;
      }
      if (!result)
        goto done;
      if (i + 1 == count) {
        sd_dgl_ctx_free(ctx);
        ctx = NULL;
      }
      if (publish(dir, jobs[i].output, w, h, frames, result, start, audio, mapped))
        goto done;
    } else if (two_stage) {
      sd_tensor_t *v_lat = NULL, *a_lat = NULL;
      int s_rc = ltx_sample_two_stage_mlx(
          dir, mlx_weights, pairs[i][0], pairs[i][1], key_half, key, w, h,
          frames, seed, ltx_distilled_sigmas, 8, ltx_stage2_sigmas, 3, &v_lat,
          &a_lat);
      for (int k = 0; k < 2; k++) {
        sd_tensor_free(pairs[i][k]);
        pairs[i][k] = NULL;
      }
      if (s_rc || !v_lat || !a_lat) {
        if (v_lat) sd_tensor_free(v_lat);
        if (a_lat) sd_tensor_free(a_lat);
        goto done;
      }
      int p_rc = publish_tensors(dir, jobs[i].output, w, h, frames, v_lat,
                                 a_lat, start, audio, mapped, true);
      sd_tensor_free(v_lat);
      sd_tensor_free(a_lat);
      if (p_rc)
        goto done;
    } else {
      sd_tensor_t *v_lat = NULL, *a_lat = NULL;
      int s_rc = ltx_sample_mlx(dir, mlx_weights, pairs[i][0], pairs[i][1], key,
                                w, h, frames, seed, ltx_distilled_sigmas, 8,
                                NULL, NULL, &v_lat, &a_lat);
      for (int k = 0; k < 2; k++) {
        sd_tensor_free(pairs[i][k]);
        pairs[i][k] = NULL;
      }
      if (s_rc || !v_lat || !a_lat) {
        if (v_lat) sd_tensor_free(v_lat);
        if (a_lat) sd_tensor_free(a_lat);
        goto done;
      }
      int p_rc = publish_tensors(dir, jobs[i].output, w, h, frames, v_lat,
                                 a_lat, start, audio, mapped, true);
      sd_tensor_free(v_lat);
      sd_tensor_free(a_lat);
      if (p_rc)
        goto done;
    }
    if (reuse)
      report_job(i, count, start);
  }
  rc = 0;
  goto done;
invalid:
  fprintf(stderr, "LTX graph: %s\n", sd_get_last_error());
done:
  if (key_half)
    sd_tensor_free(key_half);
  if (key)
    sd_tensor_free(key);
  if (ctx)
    sd_dgl_ctx_free(ctx);
  for (size_t i = 0; i < count; i++)
    for (int k = 0; k < 2; k++)
      if (pairs[i][k])
        sd_tensor_free(pairs[i][k]);
  return rc;
}

int ltx_generate(const char *dir, const char *const paths[5],
                 const ltx_job *jobs, size_t count, int w, int h, int frames,
                 const sd_tensor_t *first, bool cache, bool buffered,
                 bool cache_image, const char *mlx_weights, bool two_stage) {
  if (!count || count > LTX_MAX_JOBS)
    return -1;
  char *quoted[5];
  for (int i = 0; i < 5; i++) {
    json_t *value = json_string(paths[i]);
    quoted[i] = value ? json_dumps(value, JSON_ENCODE_ANY) : NULL;
    json_decref(value);
    if (!quoted[i]) {
      while (i)
        free(quoted[--i]);
      return -1;
    }
  }
  char encode[4096 + 12 * PATH_MAX];
  // Disk staging plus mmap keeps two resident copies. Allow Metal to
  // address the mapped weights directly on large unified-memory Macs.
  uint64_t ram = 0;
  size_t len = sizeof ram;
  bool mapped = !buffered && !sysctlbyname("hw.memsize", &ram, &len, NULL, 0) &&
                ram >= (48ULL << 30);
  // The original safetensors mixes aligned matrices and two-byte scalars.
  // It needs buffered copies even on a machine with enough free memory.
  const char *ext = strrchr(paths[1], '.');
  bool map_text = mapped && ext && !strcmp(ext, ".gguf");
  const char disk[] = "params_backend=\"disk\", ";
  int m = snprintf(encode, sizeof encode, encoder, quoted[4], quoted[1],
                   map_text ? "" : disk, w, h);
  int rc = -1;
  if (m >= 0 && m < (int)sizeof encode)
    rc = generate(dir, paths, jobs, count, w, h, frames, first, cache, mapped,
                  map_text, encode, quoted, cache_image, mlx_weights,
                  two_stage);
  for (int i = 0; i < 5; i++)
    free(quoted[i]);
  return rc;
}
