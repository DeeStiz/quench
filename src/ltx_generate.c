// LTX 2.5 single-stage sampling through the pinned provider's graph API.
// Encode prompts before opening the diffusion model. A batch reuses a
// single sampler context and always starts a fresh graph and RNG per clip.
#include "ltx.h"
#include "ltx_cache.h"
#include "media_output.h"
#include <inttypes.h>
#include <jansson.h>
#include <limits.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

static const char first_frame[] =
    " encoder = load_vae(vae_path, family=\"ltxav\", params_backend=\"disk\", "
    "attn_type=\"flash\")\n"
    " image = tensor::unsqueeze(image::to_f32(first, channels=3), axis=2)\n"
    " key = vae_to_dit_latents(encoder, vae_encode(encoder, image, rng=rng))\n"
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

static const char graph[] =
    "# version: 0.0.0\n"
    "var {\n model_path=%s\n vae_path=%s\n audio_path=%s\n "
    "width=%d\n height=%d\n frames=%d\n seed=%" PRId64 "\n}\n"
    "fn main(vision,sound%s) {\n"
    " model=load_dit(model_path, family=\"ltxav\", %s"
    "attn_type=\"flash\")\n"
    " audio=load_audio_vae(audio_path, family=\"ltxav\", "
    "params_backend=\"disk\", attn_type=\"flash\")\n"
    " rng=make_rng(\"cuda\",seed=seed)\n"
    " shape=[%d,%d,%d,128,1]\n"
    " empty=tensor::zeros(shape)\n"
    " sound_shape=audio_latent_shape(audio,frames=frames,fps=24)\n"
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
    " wave=audio_vae_decode(audio,tensor::reshape(flat[:count],sound_shape))\n"
    " return {latent=z[:,:,:,:128], pcm=wave.samples, rate=wave.sample_rate}\n"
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

// Configure once. Changing placement on a live context can evict its models.
static sd_dgl_result_t *run(sd_dgl_ctx_t **slot, bool reuse,
                            const char *program, const sd_dgl_input_t *args,
                            size_t count, bool mapped, const char *budget,
                            sd_generation_progress_cb_t progress) {
  sd_dgl_result_t *result = NULL;
  if (!*slot) {
    sd_dgl_ctx_t *ctx = reuse ? sd_dgl_ctx_create() : sd_dgl_ctx_create_once();
    *slot = ctx;
    if (!ctx ||
        (progress && sd_dgl_ctx_set_progress_callback(ctx, progress, NULL,
                                                      NULL) != SD_STATUS_OK) ||
        !sd_dgl_ctx_set(ctx, "n_threads", "8") ||
        !sd_dgl_ctx_set(ctx, "max_vram", mapped ? budget : "16") ||
        !sd_dgl_ctx_set(ctx, "enable_mmap", mapped ? "true" : "false"))
      goto error;
  }
  if (sd_dgl_run(*slot, program, args, count, &result) == SD_STATUS_OK)
    return result;
error:
  fprintf(stderr, "LTX graph: %s\n", sd_get_last_error());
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
        run(ctx, reuse, encode, &input, 1, map_text, "32", NULL);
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

static int publish(const char *dir, const char *out, int w, int h, int frames,
                   sd_dgl_result_t *result, double start) {
  double decode = seconds();
  const sd_tensor_t *z = sd_dgl_result_tensor(result, "latent");
  const sd_tensor_t *pcm = sd_dgl_result_tensor(result, "pcm");
  int64_t rate;
  int rc = -1;
  if (z && pcm &&
      sd_dgl_value_get_int(
          sd_dgl_value_field(sd_dgl_result_root(result), "rate"), &rate) ==
          SD_STATUS_OK &&
      rate > 0 && rate <= 96000) {
    sd_tensor_t *rgb = ltx_decode(dir, z, w, h, frames);
    if (rgb) {
      fprintf(stderr, "LTX sampling and audio %.3f s, video decode %.3f s\n",
              decode - start, seconds() - decode);
      sd_video_t clip = {rgb, 24, {(uint32_t)rate, pcm}};
      rc = media_mp4(out, w, h, frames, &clip);
      sd_tensor_free(rgb);
    }
  }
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

static int generate(const char *dir, const char *const paths[5],
                    const ltx_job *jobs, size_t count, int w, int h, int frames,
                    const sd_tensor_t *first, bool cache, bool mapped,
                    bool map_text, const char *encode, char *const quoted[5]) {
  sd_tensor_t *pairs[LTX_MAX_JOBS][2] = {0};
  sd_dgl_ctx_t *ctx = NULL;
  bool reuse = count > 1, dry = !jobs[0].output;
  int rc = -1;
  if (!dry)
    fprintf(stderr, "LTX encoder %s (%s), sampler %s\n", paths[1],
            map_text ? "mapped" : "buffered", mapped ? "mapped" : "buffered");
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
  for (size_t i = 0; i < count; i++) {
    double start = seconds();
    int64_t seed = jobs[i].seed;
    char program[8192 + 24 * PATH_MAX];
    const char disk[] = "params_backend=\"disk\", ";
    int n = snprintf(program, sizeof program, graph, quoted[0], quoted[2],
                     quoted[3], w, h, frames, seed, first ? ", first" : "",
                     mapped ? "" : disk, w / 32, h / 32, (frames - 1) / 8 + 1,
                     first ? first_frame : " initial=empty\n",
                     first ? ",base=base,denoise_mask=mask,mask_input=true" : "");
    if (n < 0 || n >= (int)sizeof program)
      goto done;
    sd_dgl_input_t args[] = {
        {"vision", SD_DGL_INPUT_TENSOR, {.tensor = pairs[i][0]}},
        {"sound", SD_DGL_INPUT_TENSOR, {.tensor = pairs[i][1]}},
        {"first", SD_DGL_INPUT_TENSOR, {.tensor = first}}};
    if (dry) {
      if (sd_dgl_check_inputs(program, args, first ? 3 : 2) != SD_STATUS_OK)
        goto invalid;
      continue;
    }
    sd_dgl_result_t *result = run(&ctx, reuse, program, args, first ? 3 : 2,
                                  mapped, "20", step_progress);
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
    if (publish(dir, jobs[i].output, w, h, frames, result, start))
      goto done;
    if (reuse)
      report_job(i, count, start);
  }
  rc = 0;
  goto done;
invalid:
  fprintf(stderr, "LTX graph: %s\n", sd_get_last_error());
done:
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
                 const sd_tensor_t *first, bool cache, bool buffered) {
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
                  map_text, encode, quoted);
  for (int i = 0; i < 5; i++)
    free(quoted[i]);
  return rc;
}
