// Run the real batch scheduler, graph checker and tensor reference counts.
// Stand in for the provider's model calls and the two output stages on CPU.
#include "../src/ltx.h"
#include "../src/media_output.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

struct sd_dgl_ctx_t {
  bool sampling;
};
struct sd_dgl_result_t {
  sd_tensor_t *data;
};
struct sd_dgl_value_t {
  int64_t rate;
};

static struct sd_dgl_ctx_t slot;
static struct sd_dgl_result_t result;
static const ltx_job jobs[] = {
    {"A", "one.mp4", 42}, {"B", "two.mp4", 43}, {"A", "three.mp4", 42}};
static int opened, encoded, sampled, written, total, fail_at;
static bool live;

sd_dgl_ctx_t *sd_dgl_ctx_create(void) {
  opened++;
  assert(!live && opened <= 2);
  live = true;
  slot.sampling = false;
  return &slot;
}

sd_dgl_ctx_t *sd_dgl_ctx_create_once(void) {
  assert(total == 1);
  return sd_dgl_ctx_create();
}

bool sd_dgl_ctx_set(sd_dgl_ctx_t *ctx, const char *key, const char *value) {
  assert(live && ctx == &slot && key && value);
  return true;
}

sd_status_t sd_dgl_ctx_set_progress_callback(sd_dgl_ctx_t *ctx,
    sd_generation_progress_cb_t cb, void *user, const sd_progress_options_t *opts) {
  assert(live && ctx == &slot && cb && !user && !opts);
  ctx->sampling = true;
  return SD_STATUS_OK;
}

void sd_dgl_ctx_free(sd_dgl_ctx_t *ctx) {
  assert(live && ctx == &slot);
  live = false;
}

sd_status_t sd_dgl_run(sd_dgl_ctx_t *ctx, const char *source,
                       const sd_dgl_input_t *args, size_t n,
                       sd_dgl_result_t **out) {
  assert(live && !result.data && ctx == &slot);
  assert(sd_dgl_check_inputs(source, args, n) == SD_STATUS_OK);
  uint8_t value;
  if (ctx->sampling) {
    assert(opened == 2 && n == 2 && sampled < total);
    value = jobs[sampled].prompt[0];
    for (size_t i = 0; i < n; i++)
      assert(*(const uint8_t *)sd_tensor_data(args[i].value.tensor) == value);
    assert(strstr(source, sampled == 1 ? "seed=43\n" : "seed=42\n"));
    sampled++;
  } else {
    assert(opened == 1 && n == 1 && encoded < 2);
    value = args[0].value.string[0];
    assert(value == jobs[encoded].prompt[0]);
    encoded++;
  }
  result.data = sd_tensor_create(SD_TENSOR_U8, 0, NULL, &value, 1);
  assert(result.data);
  *out = &result;
  return SD_STATUS_OK;
}

const sd_tensor_t *sd_dgl_result_tensor(const sd_dgl_result_t *r, const char *name) {
  assert(r == &result && name);
  return r->data;
}
void sd_dgl_result_free(sd_dgl_result_t *r) {
  assert(r == &result && r->data);
  sd_tensor_free(r->data);
  r->data = NULL;
}
const sd_dgl_value_t *sd_dgl_result_root(const sd_dgl_result_t *r) {
  static const sd_dgl_value_t root = {48000};
  assert(r == &result);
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

sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int w, int h, int frames) {
  assert(live == (sampled < total));
  assert(dir && w == 384 && h == 256 && frames == 25);
  return sd_tensor_retain(z);
}
int media_mp4(const char *out, int w, int h, int frames, const sd_video_t *clip) {
  assert(w == 384 && h == 256 && frames == 25 && clip->audio.sample_rate == 48000);
  assert(!strcmp(out, jobs[written].output));
  written++;
  return written == fail_at ? -1 : 0;
}

static void exercise(int count, int fail) {
  const char *paths[] = {"model", "text", "video", "audio", "connectors"};
  opened = encoded = sampled = written = 0;
  total = count;
  fail_at = fail;
  int rc = ltx_generate(".", paths, jobs, count, 384, 256, 25, NULL, false, true);
  assert((rc != 0) == (fail != 0));
  assert(encoded == (count == 1 ? 1 : 2));
  assert(sampled == (fail ? fail : count) && written == sampled);
  assert(opened == 2 && !live && !result.data);
}

int main(void) {
  exercise(3, 2);
  exercise(3, 0);
  exercise(1, 0);
}
