// build/quench-decode: ACE-Music audio latents to a WAV file.
//
//   quench-decode --model <decoder dir> --latent <latent.npy | raw.f32> -o out.wav
//                 [--pcm16 | --pcm24] [--fast-decoder] [--start-sample N] [--metallib PATH]
//   quench-decode --model <decoder dir> --check
//
// --check validates config.json and every weights.safetensors header entry
// (names, F32, shapes) without Metal or reading tensor payloads.
//
// The latent is [frames, latent_channels] little-endian F32: a .npy file
// ('<f4', C order, 2-D) or raw floats. The WAV is 48 kHz stereo IEEE float32
// unless --pcm16 / --pcm24 is given; samples are the decoder's PCM as is (no
// loudness gain or soft clip).
#include "ace_decoder.h"
#include "audio_io.h"
#include "stage_device.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static void usage_to(FILE *out) {
  fprintf(out,
          "usage: quench-decode --model DIR --latent FILE -o OUT.wav [--pcm16 | --pcm24] [--fast-decoder]\n"
          "                     [--start-sample N] [--metallib build/stages.metallib]\n"
          "       quench-decode --model DIR --check\n");
}

static void usage(void) { usage_to(stderr); }

// Reads a .npy ('<f4', C order, [frames, channels]) or raw F32 file.
static float *read_latent(const char *path, uint32_t channels, uint32_t *frames) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: %s\n", path, strerror(errno));
    return NULL;
  }
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  unsigned char head[10];
  long skip = 0;
  uint64_t rows = 0;
  if (size >= 10 && fread(head, 1, 10, f) == 10 && !memcmp(head, "\x93NUMPY", 6)) {
    uint32_t hlen = head[6] == 1 ? (uint32_t)(head[8] | head[9] << 8) : 0;
    unsigned char extra[2];
    if (head[6] >= 2 && fread(extra, 1, 2, f) == 2)
      hlen = (uint32_t)(head[8] | head[9] << 8 | extra[0] << 16 | extra[1] << 24);
    long at = head[6] >= 2 ? 12 : 10;
    char *dict = calloc(1, (size_t)hlen + 1);
    if (!hlen || !dict || fread(dict, 1, hlen, f) != hlen) {
      fprintf(stderr, "%s: bad .npy header\n", path);
      free(dict);
      fclose(f);
      return NULL;
    }
    unsigned long long r = 0, c = 0;
    const char *shape = strstr(dict, "'shape':");
    int ok = strstr(dict, "'descr': '<f4'") && strstr(dict, "'fortran_order': False") &&
             shape && sscanf(shape, "'shape': (%llu, %llu)", &r, &c) == 2 && c == channels;
    free(dict);
    if (!ok) {
      fprintf(stderr, "%s: expected '<f4' C-order [frames, %u]\n", path, channels);
      fclose(f);
      return NULL;
    }
    rows = r;
    skip = at + (long)hlen;
  } else {
    if (size % (4L * channels)) {
      fprintf(stderr, "%s: %ld bytes is not a whole number of %u-float frames\n", path,
              size, channels);
      fclose(f);
      return NULL;
    }
    rows = (uint64_t)size / (4u * channels);
  }
  if (rows > UINT32_MAX || (uint64_t)size < (uint64_t)skip + rows * channels * 4) {
    fprintf(stderr, "%s: truncated\n", path);
    fclose(f);
    return NULL;
  }
  float *x = malloc(rows ? rows * channels * sizeof(float) : 1);
  if (!x || fseek(f, skip, SEEK_SET) ||
      fread(x, sizeof(float) * channels, rows, f) != rows) {
    fprintf(stderr, "%s: cannot read\n", path);
    free(x);
    fclose(f);
    return NULL;
  }
  fclose(f);
  *frames = (uint32_t)rows;
  return x;
}

static int sink(void *context, const float *stereo, size_t samples) {
  return qa_wav_write(context, stereo, samples);
}

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  const char *model = NULL, *latent_path = NULL, *out = NULL;
  const char *metallib = "build/stages.metallib";
  int fast_decoder = 0;
  qa_wav_format format = QA_WAV_FLOAT32;
  unsigned long long start = 0;
  int check = 0;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    int more = i + 1 < argc;
    if (!strcmp(a, "--model") && more)
      model = argv[++i];
    else if (!strcmp(a, "--latent") && more)
      latent_path = argv[++i];
    else if ((!strcmp(a, "-o") || !strcmp(a, "--output")) && more)
      out = argv[++i];
    else if (!strcmp(a, "--metallib") && more)
      metallib = argv[++i];
    else if (!strcmp(a, "--start-sample") && more) {
      char *end;
      start = strtoull(argv[++i], &end, 10);
      if (*end) {
        usage();
        return 2;
      }
    } else if (!strcmp(a, "--fast-decoder"))
      fast_decoder = 1;
    else if (!strcmp(a, "--pcm16"))
      format = QA_WAV_PCM16;
    else if (!strcmp(a, "--pcm24"))
      format = QA_WAV_PCM24;
    else if (!strcmp(a, "--check"))
      check = 1;
    else {
      usage();
      return 2;
    }
  }
  char error[512];
  if (model && check) {
    if (ace_decoder_check(model, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    fprintf(stderr, "%s: config and 76 tensor headers ok\n", model);
    return 0;
  }
  if (!model || !latent_path || !out) {
    usage();
    return 2;
  }
  ace_decoder_config config;
  if (ace_decoder_config_load(model, &config, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  uint32_t frames = 0;
  float *latent = read_latent(latent_path, config.latent_channels, &frames);
  if (!latent)
    return 1;
  const uint64_t total = (uint64_t)frames * config.samples_per_latent;
  if (start > total) {
    fprintf(stderr, "start sample %llu outside the %llu-sample window\n", start,
            (unsigned long long)total);
    free(latent);
    return 1;
  }
  if (start == total) {
    // Nothing to decode (upstream yields no piece): an empty WAV, no GPU.
    free(latent);
    qa_wav *w = qa_wav_create(out, config.samples_per_latent * 25, 2, format);
    if (!w || qa_wav_close(w)) {
      fprintf(stderr, "%s: write failed\n", out);
      return 1;
    }
    return 0;
  }
  if (stage_open(metallib)) {
    fprintf(stderr, "%s\n", stage_open_error());
    free(latent);
    return 1;
  }
  double t0 = now();
  ace_decoder *d = ace_decoder_open(model, error, sizeof error);
  if (!d) {
    fprintf(stderr, "%s\n", error);
    free(latent);
    stage_close();
    return 1;
  }
  ace_decoder_fast(d, fast_decoder);
  double t1 = now();
  int status = 1;
  // 48 kHz: samples_per_latent at 25 latent frames per second.
  qa_wav *w = qa_wav_create(out, config.samples_per_latent * 25, 2, format);
  if (!w)
    fprintf(stderr, "%s: %s\n", out, strerror(errno));
  else if (ace_decoder_decode(d, latent, frames, start, sink, w)) {
    fprintf(stderr, "%s\n", ace_decoder_error(d));
    qa_wav_close(w);
  } else {
    uint64_t written = qa_wav_frames(w);
    if (qa_wav_close(w))
      fprintf(stderr, "%s: write failed\n", out);
    else {
      double t2 = now();
      fprintf(stderr,
              "decoded %u frames from sample %llu: %llu samples (%.2f s audio); load %.2f s, "
              "decode %.2f s (GPU %.2f s), device memory %.1f MiB\n",
              frames, start, (unsigned long long)written, written / 48000.0, t1 - t0, t2 - t1,
              ace_decoder_gpu_seconds(d), ace_decoder_device_bytes(d) / 1048576.0);
      status = 0;
    }
  }
  ace_decoder_close(d);
  free(latent);
  stage_close();
  return status;
}
