// Run the real batch scheduler, graph checker and tensor reference counts.
// Stand in for the provider's model calls and the two output stages on CPU.
#include "../src/ltx.h"
#include "../src/media_output.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

struct sd_dgl_ctx_t {
  bool sampling, live;
};
struct sd_dgl_result_t {
  sd_tensor_t *data;
};
struct sd_dgl_value_t {
  int64_t rate;
};

static struct sd_dgl_ctx_t slots[2];
static struct sd_dgl_result_t result, wave;
static const ltx_job jobs[] = {
    {"A", "one.mp4", 42}, {"B", "two.mp4", 43}, {"A", "three.mp4", 42}};
static int opened, encoded, sampled, written, total, fail_at;
static int images, audio;
static bool with_image, fail_audio;

sd_dgl_ctx_t *sd_dgl_ctx_create(void) {
  opened++;
  sd_dgl_ctx_t *ctx = slots[0].live ? &slots[1] : &slots[0];
  assert(!ctx->live);
  *ctx = (sd_dgl_ctx_t){.live = true};
  return ctx;
}

sd_dgl_ctx_t *sd_dgl_ctx_create_once(void) {
  return sd_dgl_ctx_create();
}

bool sd_dgl_ctx_set(sd_dgl_ctx_t *ctx, const char *key, const char *value) {
  assert(ctx->live && key && value);
  return true;
}

sd_status_t sd_dgl_ctx_set_progress_callback(sd_dgl_ctx_t *ctx,
    sd_generation_progress_cb_t cb, void *user, const sd_progress_options_t *opts) {
  assert(ctx->live && cb && !user && !opts);
  ctx->sampling = true;
  return SD_STATUS_OK;
}

void sd_dgl_ctx_free(sd_dgl_ctx_t *ctx) {
  assert(ctx->live);
  ctx->live = false;
}

sd_status_t sd_dgl_run(sd_dgl_ctx_t *ctx, const char *source,
                       const sd_dgl_input_t *args, size_t n,
                       sd_dgl_result_t **out) {
  assert(ctx->live);
  assert(sd_dgl_check_inputs(source, args, n) == SD_STATUS_OK);
  uint8_t value;
  sd_dgl_result_t *r = &result;
  if (strstr(source, "audio_vae_decode")) {
    assert(n == 1 && args[0].value.tensor == result.data);
    r = &wave;
    value = *(const uint8_t *)sd_tensor_data(result.data);
    audio++;
    if (fail_audio && audio == 2)
      return SD_STATUS_GENERATION_FAILED;
  } else if (strstr(source, "vae_encode")) {
    assert(n == 1 && with_image && !images && !sampled);
    images++;
    value = 'I';
  } else if (ctx->sampling) {
    assert(n == (with_image ? 3 : 2) && sampled < total);
    if (with_image)
      assert(*(const uint8_t *)sd_tensor_data(args[2].value.tensor) == 'I');
    assert(strstr(source, "sound_shape=[16,27,8,1]"));
    value = jobs[sampled].prompt[0];
    for (size_t i = 0; i < 2; i++)
      assert(*(const uint8_t *)sd_tensor_data(args[i].value.tensor) == value);
    assert(strstr(source, sampled == 1 ? "seed=43\n" : "seed=42\n"));
    sampled++;
  } else {
    assert(opened == 1 && n == 1 && encoded < 2);
    value = args[0].value.string[0];
    assert(value == jobs[encoded].prompt[0]);
    encoded++;
  }
  assert(!r->data);
  r->data = sd_tensor_create(SD_TENSOR_U8, 0, NULL, &value, 1);
  assert(r->data);
  *out = r;
  return SD_STATUS_OK;
}

const sd_tensor_t *sd_dgl_result_tensor(const sd_dgl_result_t *r, const char *name) {
  assert((r == &result || r == &wave) && name);
  return r->data;
}
void sd_dgl_result_free(sd_dgl_result_t *r) {
  assert((r == &result || r == &wave) && r->data);
  sd_tensor_free(r->data);
  r->data = NULL;
}
const sd_dgl_value_t *sd_dgl_result_root(const sd_dgl_result_t *r) {
  static const sd_dgl_value_t root = {48000};
  assert(r == &wave);
  return &root;
}
const sd_dgl_value_t *sd_dgl_value_field(const sd_dgl_value_t *v, const char *name) {
  assert(!strcmp(name, "rate"));
  return v;
}
sd_status_t sd_dgl_value_get_int(const sd_dgl_value_t *v, int64_t *out) {
  *out = v->rate;
  return SD_STATUS_OK;
}

sd_tensor_t *ltx_encode(const char *dir, const sd_tensor_t *first, int w, int h) {
  assert(dir && first && with_image && !images && !sampled && w == 384 && h == 256);
  images++;
  const uint8_t value = 'I';
  return sd_tensor_create(SD_TENSOR_U8, 0, NULL, &value, 1);
}
sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int w, int h, int frames) {
  assert(slots[0].live == (sampled < total));
  assert(dir && w == 384 && h == 256 && frames == 25);
  return sd_tensor_retain(z);
}
sd_tensor_t *ltx_audio_decode(const char *dir, const sd_tensor_t *latent,
                              uint32_t *out_rate) {
  (void)dir; (void)latent; (void)out_rate;
  assert(0 && "unexpected MLX audio decode call in DGL batch test");
  return NULL;
}
sd_tensor_t *ltx_upscale_latent(const char *dir, const sd_tensor_t *latent) {
  (void)dir; (void)latent;
  assert(0 && "unexpected MLX upscale call in DGL batch test");
  return NULL;
}
int ltx_sample_mlx(const char *dir, const char *weights_file,
                   const sd_tensor_t *vision, const sd_tensor_t *sound,
                   const sd_tensor_t *key, int w, int h, int frames,
                   int64_t seed, const float *sigmas, int n_steps,
                   const sd_tensor_t *init_video,
                   const sd_tensor_t *init_audio,
                   sd_tensor_t **out_video, sd_tensor_t **out_audio) {
  (void)dir; (void)weights_file; (void)vision; (void)sound; (void)key;
  (void)w; (void)h; (void)frames; (void)seed; (void)sigmas; (void)n_steps;
  (void)init_video; (void)init_audio; (void)out_video; (void)out_audio;
  assert(0 && "unexpected MLX sampler call in DGL batch test");
  return -1;
}
int ltx_sample_two_stage_mlx(const char *dir, const char *weights_file,
                             const sd_tensor_t *vision,
                             const sd_tensor_t *sound,
                             const sd_tensor_t *key_half,
                             const sd_tensor_t *key_full, int w, int h,
                             int frames, int64_t seed,
                             const float *sigmas_s1, int n_steps_s1,
                             const float *sigmas_s2, int n_steps_s2,
                             sd_tensor_t **out_video,
                             sd_tensor_t **out_audio) {
  (void)dir; (void)weights_file; (void)vision; (void)sound; (void)key_half;
  (void)key_full; (void)w; (void)h; (void)frames; (void)seed; (void)sigmas_s1;
  (void)n_steps_s1; (void)sigmas_s2; (void)n_steps_s2; (void)out_video;
  (void)out_audio;
  assert(0 && "unexpected MLX two-stage sampler call in DGL batch test");
  return -1;
}
int media_mp4(const char *out, int w, int h, int frames, const sd_video_t *clip) {
  assert(w == 384 && h == 256 && frames == 25 && clip->audio.sample_rate == 48000);
  assert(*(const uint8_t *)sd_tensor_data(clip->audio.data) == jobs[written].prompt[0]);
  assert(!strcmp(out, jobs[written].output));
  written++;
  return written == fail_at ? -1 : 0;
}

static void exercise(int count, int fail, bool image) {
  const char *paths[] = {"model", "text", "video", "audio", "connectors"};
  with_image = image;
  opened = encoded = sampled = written = images = audio = 0;
  total = count;
  fail_at = fail;
  const uint8_t zero = 0;
  sd_tensor_t *first = sd_tensor_create(SD_TENSOR_U8, 0, NULL, &zero, 1);
  int rc = ltx_generate(".", paths, jobs, count, 384, 256, 25,
                        image ? first : NULL, false, true, false, NULL, false);
  sd_tensor_free(first);
  assert((rc != 0) == (fail != 0 || fail_audio));
  assert(encoded == (count == 1 ? 1 : 2));
  if (fail_audio)
    assert(sampled == 2 && written == 1);
  else
    assert(sampled == (fail ? fail : count) && written == sampled);
  assert(images == image && audio == sampled && opened == 2 + audio);
  assert(!slots[0].live && !slots[1].live && !result.data && !wave.data);
}

int main(void) {
  exercise(3, 2, true);
  exercise(3, 0, true);
  exercise(3, 0, false);
  exercise(1, 0, false);
  fail_audio = true;
  exercise(3, 0, true);
}
