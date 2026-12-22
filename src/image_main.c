#include "flow.h"
#include "image_io.h"
#include "klein.h"
#include "tokenizer.h"
#include <errno.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static void mlx_error_message(const char *message, void *user) {
  (void)user;
  fprintf(stderr, "MLX: %s\n", message);
}

static void usage_to(FILE *out) {
  fprintf(out, "usage: quench-image --prompt TEXT [--model flux2-klein | "
                  "DIR] [--seed N] [--width W --height H] [--image INPUT] "
                  "(--output NEW.png | --dry-run)\n");
}

static int usage(void) {
  usage_to(stderr);
  return 2;
}
static uint64_t number(const char *str) {
  if (!*str || strspn(str, "0123456789") != strlen(str))
    fail("expected an unsigned decimal");
  errno = 0;
  unsigned long long value = strtoull(str, NULL, 10);
  if (errno)
    fail("number too large");
  return value;
}
static int dimension(const char *str) {
  uint64_t n = number(str);
  if (n < 256 || n > 2048 || n % 16)
    fail("dimensions must be multiples of 16 from 256 to 2048");
  return (int)n;
}
static int tokenize(const char *prompt, uint32_t ids[TEXT]) {
  char path[4096], error[256] = {0};
  if (snprintf(path, sizeof path, "%s/tokenizer", model_root) >=
      (int)sizeof path)
    fail("model path too long");
  qt_tokenizer *t = qt_open(path, error, sizeof error);
  if (!t)
    fail(error);
  qt_ids tokens = {0};
  const char *start = "<|im_start|>user\n";
  const char *end =
      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  int pad = qt_special(t, "<|endoftext|>");
  if (pad != 151643 || qt_special(t, "<|im_start|>") != 151644 ||
      qt_special(t, "<|im_end|>") != 151645)
    fail("invalid Klein tokenizer");
  if (qt_encode(t, start, strlen(start), 1, &tokens) ||
      qt_encode(t, prompt, strlen(prompt), 0, &tokens) ||
      qt_encode(t, end, strlen(end), 1, &tokens))
    fail("tokenization failed");
  if (tokens.count > TEXT)
    fail("prompt exceeds 512 tokens including template");
  int length = (int)tokens.count;
  for (int i = 0; i < TEXT; i++)
    ids[i] = i < length ? tokens.ids[i] : (uint32_t)pad;
  qt_ids_free(&tokens);
  qt_free(t);
  return length;
}
static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static bool router_configured(const char *home) {
  char path[4096];
  struct stat st;
  if (!home)
    return false;
  if (snprintf(path, sizeof path, "%s/.config/build-router/quench", home) >=
      (int)sizeof path)
    fail("HOME path too long");
  return !stat(path, &st);
}

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  const char *prompt = NULL, *out = NULL, *image = NULL, *model = "flux2-klein";
  uint64_t seed = 42;
  int w = 512, h = 512;
  bool dry = false;
  for (int i = 1; i < argc; i++) {
    const char *opt = argv[i];
    if (!strcmp(opt, "--dry-run")) {
      dry = true;
      continue;
    }
    if (++i == argc || !*argv[i] || !strncmp(argv[i], "--", 2))
      return usage();
    if (!strcmp(opt, "--prompt"))
      prompt = argv[i];
    else if (!strcmp(opt, "--model"))
      model = argv[i];
    else if (!strcmp(opt, "--output"))
      out = argv[i];
    else if (!strcmp(opt, "--image"))
      image = argv[i];
    else if (!strcmp(opt, "--width"))
      w = dimension(argv[i]);
    else if (!strcmp(opt, "--height"))
      h = dimension(argv[i]);
    else if (!strcmp(opt, "--seed"))
      seed = number(argv[i]);
    else
      return usage();
  }
  if (!prompt || strlen(prompt) > 8192 || dry == (out != NULL))
    return usage();
  struct stat st;
  if (out && (!lstat(out, &st) || errno != ENOENT))
    fail("supply a fresh output path");
  const char *home = getenv("HOME");
  char directory[4096];
  if (!strcmp(model, "flux2-klein")) {
    if (!home ||
        snprintf(directory, sizeof directory, "%s/models/FLUX.2-klein-4B",
                 home) >= (int)sizeof directory)
      fail("pass --model DIR");
    model = directory;
  }
  model_root = model;
  const char *slot = getenv("QUENCH_SLOT");
  if (router_configured(home) && !dry && (!slot || strcmp(slot, "exclusive")))
    fail("use quench-build gpu in an exclusive window");
  uint32_t ids[TEXT];
  int length = tokenize(prompt, ids);
  float *rgb = NULL;
  if (image) {
    rgb = malloc(w * h * 3 * sizeof(float));
    if (!rgb || image_read(image, w, h, rgb))
      fail("expected an upright PNG or JPEG matching output dimensions");
  }
  if (dry) {
    printf("%dx%d seed %llu prompt tokens %d:", w, h, (unsigned long long)seed,
           length);
    for (int i = 0; i < length; i++)
      printf(" %u", ids[i]);
    puts("");
    free(rgb);
    return 0;
  }
  double start = now();
  mlx_set_error_handler(mlx_error_message, NULL, NULL);
  stream = mlx_default_gpu_stream_new();
  size_t old, peak;
  check(mlx_set_cache_limit(&old, 512u << 20));
  A ref = none;
  if (rgb) {
    ref = encode_rgb(
        hold(mlx_array_new_data(rgb, DIMS(1, h, w, 3), MLX_FLOAT32)));
    free(rgb);
  }
  A context = encode_prompt(ids, length);
  double encoded = now();
  int n = (h / 16) * (w / 16);
  float *noise = malloc(n * 128 * sizeof(float));
  if (!noise)
    fail("noise allocation");
  qf_noise_normal(noise, n * 128, seed);
  A input = hold(mlx_array_new_data(noise, DIMS(n, 128), MLX_FLOAT32));
  free(noise);
  A latent = denoise(input, context, ref, h / 16, w / 16);
  double sampled = now();
  A result = decode_rgb(latent, h / 16, w / 16);
  if (mlx_array_size(result) != (size_t)h * w * 3 ||
      image_write(out, w, h, mlx_array_data_float32(result)))
    fail("could not write output PNG");
  check(mlx_get_peak_memory(&peak));
  fprintf(stderr,
          "%dx%d seed %llu encode %.3fs sample %.3fs decode+save %.3fs peak "
          "MLX %.2f GiB\n",
          w, h, (unsigned long long)seed, encoded - start, sampled - encoded,
          now() - sampled, peak / 1073741824.);
  release_to(0);
  mlx_stream_free(stream);
  return 0;
}
