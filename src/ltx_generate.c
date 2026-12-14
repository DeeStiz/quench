// LTX 2.5 single-stage sampling through the pinned provider's graph API.
// Leave the normalized video latents on the host while releasing the text,
// diffusion and audio models. The MLX decoder starts only after that release.
#include "ltx.h"
#include "media_output.h"
#include <inttypes.h>
#include <jansson.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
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
static const char graph[] =
    "# version: 0.0.0\n"
    "var {\n model_path=%s\n text_path=%s\n vae_path=%s\n audio_path=%s\n "
    "width=%d\n height=%d\n frames=%d\n seed=%" PRId64 "\n}\n"
    "fn main(prompt%s) {\n"
    " model=load_dit(model_path, family=\"ltxav\", params_backend=\"disk\", "
    "attn_type=\"flash\")\n"
    " text=load_text_encoder(text_path, family=\"ltxav\", "
    "params_backend=\"disk\", projection_path=model_path, "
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
    " conditioning=encode_prompt(text,prompt,width=width,height=height,clip_"
    "skip=0)\n"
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

int ltx_generate(const char *dir, const char *const paths[4],
                 const char *prompt, int w, int h, int frames, int64_t seed,
                 const sd_tensor_t *first, const char *out) {
  char program[8192 + 24 * PATH_MAX];
  char *quoted[4];
  for (int i = 0; i < 4; i++) {
    json_t *value = json_string(paths[i]);
    quoted[i] = value ? json_dumps(value, JSON_ENCODE_ANY) : NULL;
    json_decref(value);
    if (!quoted[i]) {
      while (i)
        free(quoted[--i]);
      return -1;
    }
  }
  int n = snprintf(program, sizeof program, graph, quoted[0], quoted[1],
                   quoted[2], quoted[3], w, h, frames, seed,
                   first ? ", first" : "", w / 32, h / 32, (frames - 1) / 8 + 1,
                   first ? first_frame : " initial=empty\n",
                   first ? ",base=base,denoise_mask=mask,mask_input=true" : "");
  for (int i = 0; i < 4; i++)
    free(quoted[i]);
  if (n < 0 || n >= (int)sizeof program)
    return -1;
  sd_dgl_input_t args[] = {{"prompt", SD_DGL_INPUT_STRING, {.string = prompt}},
                           {"first", SD_DGL_INPUT_TENSOR, {.tensor = first}}};
  size_t count = first ? 2 : 1;
  if (!out) {
    if (sd_dgl_check_inputs(program, args, count) == SD_STATUS_OK)
      return 0;
    fprintf(stderr, "LTX graph: %s\n", sd_get_last_error());
    return -1;
  }
  double start = seconds();
  sd_dgl_ctx_t *ctx = sd_dgl_ctx_create_once();
  sd_dgl_result_t *result = NULL;
  if (!ctx || !sd_dgl_ctx_set(ctx, "n_threads", "8") ||
      !sd_dgl_ctx_set(ctx, "max_vram", "16") ||
      !sd_dgl_ctx_set(ctx, "enable_mmap", "false") ||
      sd_dgl_run(ctx, program, args, count, &result) != SD_STATUS_OK) {
    fprintf(stderr, "LTX sampler: %s\n", sd_get_last_error());
    sd_dgl_ctx_free(ctx);
    return -1;
  }
  sd_dgl_ctx_free(ctx);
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
