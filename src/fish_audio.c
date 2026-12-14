// Reference FP32 execution of the Fish causal audio stack on Apple Accelerate.
#include "fish.h"
#include "qwen_asr.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { D = FISH_AUDIO, BINS = 128, FFT = 400, FREQ = 201, HOP = 160 };

static double hz(int index) {
  // Uniform on Slaney's linear/log mel scale up to 8 kHz.
  double step = log(6.4) / 27, m = index * (15 + log(8.) / step) / 129;
  return m < 15 ? m * (200. / 3) : 1000 * exp((m - 15) * step);
}

static int mel_power(const float *pcm, int count, float *mel, int frames) {
  if (!pcm || !mel || count <= 0 || count > 16000 * FISH_MAX_SECONDS + FFT ||
      frames <= 0 || frames > 100 * FISH_MAX_SECONDS + 1)
    return -1;
  // Real DFT via a matrix multiply. The periodic Hann is folded into the
  // kernel. A frame starts at t*160, with zero extension only on the right.
  float *basis = malloc(2 * FREQ * FFT * sizeof(float));
  float *frame = calloc(frames * FFT, sizeof(float));
  float *spec = malloc(frames * FREQ * 2 * sizeof(float));
  float *bank = calloc(BINS * FREQ, sizeof(float));
  int rc = -1;
  if (!basis || !frame || !spec || !bank)
    goto done;
  for (int k = 0; k < FREQ; k++)
    for (int i = 0; i < FFT; i++) {
      double angle = 2 * M_PI * i / FFT, window = .5 - .5 * cos(angle);
      basis[k * FFT + i] = (float)(window * cos(angle * k));
      basis[(k + FREQ) * FFT + i] = (float)(window * sin(angle * k));
    }
  for (int t = 0; t < frames && t * HOP < count; t++) {
    int n = count - t * HOP;
    memcpy(frame + t * FFT, pcm + t * HOP, (n < FFT ? n : FFT) * sizeof(float));
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, frames, 2 * FREQ, FFT, 1,
              frame, FFT, basis, FFT, 0, spec, 2 * FREQ);
  for (int t = 0; t < frames; t++)
    for (int k = 0; k < FREQ; k++) {
      float *p = spec + t * 2 * FREQ + k;
      p[0] = p[0] * p[0] + p[FREQ] * p[FREQ];
    }
  for (int i = 0; i < BINS; i++) {
    double l = hz(i), mid = hz(i + 1), r = hz(i + 2);
    for (int k = 0; k < FREQ; k++) {
      double f = 40. * k;
      bank[i * FREQ + k] =
          (float)(2 / (r - l) *
                  fmax(0, fmin((f - l) / (mid - l), (r - f) / (r - mid))));
    }
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, frames, BINS, FREQ, 1,
              spec, 2 * FREQ, bank, FREQ, 0, mel, BINS);
  rc = 0;
done:
  free(basis);
  free(frame);
  free(spec);
  free(bank);
  return rc;
}

int fish_features(const float *pcm, int count, float *mel, int frames) {
  if (count > 16000 * FISH_MAX_SECONDS || frames > 100 * FISH_MAX_SECONDS ||
      mel_power(pcm, count, mel, frames))
    return -1;
  for (int i = 0; i < frames * BINS; i++)
    mel[i] = (fmaxf(-6.55840248f, log10f(fmaxf(mel[i], 1.e-10f))) + 4) * .25f;
  return 0;
}

// Qwen3-ASR uses a centered Whisper frontend. Include the last frame in
// the dynamic floor calculation, then drop it and return [128, time].
int qwen_asr_features(const float *pcm, int count, float *out) {
  if (!pcm || !out || count <= FFT / 2 || count > 16000 * FISH_MAX_SECONDS)
    return -1;
  int frames = count / HOP;
  float *padded = malloc((count + FFT) * sizeof(float));
  float *mel = malloc((frames + 1) * BINS * sizeof(float));
  int rc = -1;
  if (!padded || !mel)
    goto done;
  memcpy(padded + FFT / 2, pcm, count * sizeof(float));
  for (int j = 0; j < FFT / 2; j++) {
    padded[FFT / 2 - 1 - j] = pcm[j + 1];
    padded[count + FFT / 2 + j] = pcm[count - 2 - j];
  }
  if (mel_power(padded, count + FFT, mel, frames + 1))
    goto done;
  float peak = -10;
  for (int i = 0; i < (frames + 1) * BINS; i++) {
    mel[i] = log10f(fmaxf(mel[i], 1.e-10f));
    peak = fmaxf(peak, mel[i]);
  }
  for (int i = 0; i < BINS; i++)
    for (int t = 0; t < frames; t++)
      out[i * frames + t] = .25f * (4 + fmaxf(peak - 8, mel[t * BINS + i]));
  rc = frames;
done:
  free(padded);
  free(mel);
  return rc;
}

static float gelu(float x) { return .5f * x * (1 + erff(x * .7071067812f)); }

static void linear(const float *x, float *y, int rows, int in, int out,
                   fish_affine a, float *weights, int residual, int activate) {
  for (int i = 0; i < out * in; i++)
    weights[i] = fish_float(a.w[i]);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in, 1, x, in,
              weights, in, residual ? 1 : 0, y, out);
  if (a.b)
    for (int r = 0; r < rows; r++)
      for (int i = 0; i < out; i++) {
        float z = y[r * out + i] + fish_float(a.b[i]);
        y[r * out + i] = activate ? gelu(z) : z;
      }
}

// HWC input, output and im2col rows. PyTorch filters are [out,in,3,3].
static void conv(const float *x, float *y, float *patch, float *weights, int h,
                 int w, int c, fish_affine a) {
  int n = ((h + 1) / 2) * ((w + 1) / 2), stride = 9 * c;
  memset(patch, 0, (size_t)n * stride * sizeof(float));
  for (int f = 0, r = 0; f < h; f += 2)
    for (int t = 0; t < w; t += 2, r++)
      for (int k = 0; k < 9; k++) {
        int i = f + k / 3 - 1, j = t + k % 3 - 1;
        if (i >= 0 && i < h && j >= 0 && j < w)
          for (int ch = 0; ch < c; ch++)
            patch[r * stride + 9 * ch + k] = x[(i * w + j) * c + ch];
      }
  linear(patch, y, n, stride, 480, a, weights, 0, 1);
}

static void norm(const float *x, float *y, int n, fish_affine a) {
  for (int r = 0; r < n; r++, x += D, y += D) {
    float mean = 0, var = 0;
    for (int j = 0; j < D; j++)
      mean += x[j];
    mean /= D;
    for (int j = 0; j < D; j++)
      var += (x[j] - mean) * (x[j] - mean);
    float inv = 1 / sqrtf(var / D + 1e-5f);
    for (int j = 0; j < D; j++)
      y[j] = (x[j] - mean) * inv * fish_float(a.w[j]) + fish_float(a.b[j]);
  }
}

static void attention(float *q, float *k, const float *v, float *y, int n) {
  float freq[32];
  for (int j = 0; j < 32; j++)
    freq[j] = powf(10000.f, -j / 32.f);
  for (int t = 0; t < n; t++) {
    for (int i = 0; i < D; i += 2) {
      float theta = t * freq[(i / 2) % 32], c = cosf(theta), s = sinf(theta);
      for (int z = 0; z < 2; z++) {
        float *p = (z ? k : q) + t * D + i, a = p[0], b = p[1];
        p[0] = a * c - b * s;
        p[1] = a * s + b * c;
      }
    }
    int lo = t > 255 ? t - 255 : 0;
    for (int h = 0; h < D; h += 64) {
      float scores[256], max = -INFINITY, sum = 0;
      for (int j = lo; j <= t; j++) {
        float s = cblas_sdot(64, q + t * D + h, 1, k + j * D + h, 1) * .125f;
        scores[j - lo] = s;
        max = fmaxf(s, max);
      }
      for (int j = lo; j <= t; j++)
        sum += (scores[j - lo] = expf(scores[j - lo] - max));
      float *dst = y + t * D + h;
      memset(dst, 0, 64 * sizeof(float));
      for (int j = lo; j <= t; j++)
        cblas_saxpy(64, scores[j - lo] / sum, v + j * D + h, 1, dst, 1);
    }
  }
}

int fish_encode(const fish_model *m, const float *pcm, int count,
                float *output) {
  if (!m || !pcm || !output || count <= 0 || count > 16000 * FISH_MAX_SECONDS)
    return -1;
  int blocks = (count + 15999) / 16000, n = blocks * 13, rc = -1;
  float *mel = malloc(blocks * 100 * 128 * sizeof(float));
  float *cols = malloc(800 * 9 * 480 * sizeof(float));
  float *weights = malloc(7680 * D * sizeof(float));
  float *a = malloc(64 * 50 * 480 * sizeof(float)),
        *b = malloc(32 * 25 * 480 * sizeof(float));
  float *space = malloc(9 * n * D * sizeof(float));
  if (!a || !b || !mel || !cols || !space || !weights ||
      fish_features(pcm, count, mel, blocks * 100))
    goto done;
  float *x = space, *tmp = x + n * D, *q = tmp + n * D, *k = q + n * D,
        *v = k + n * D, *ff = v + n * D;
  for (int block = 0; block < blocks; block++) {
    for (int t = 0; t < 100; t++)
      for (int f = 0; f < 128; f++)
        b[f * 100 + t] = mel[(block * 100 + t) * 128 + f];
    conv(b, a, cols, weights, 128, 100, 1, m->conv[0]);
    conv(a, b, cols, weights, 64, 50, 480, m->conv[1]);
    conv(b, a, cols, weights, 32, 25, 480, m->conv[2]);
    for (int t = 0; t < 13; t++)
      for (int c = 0; c < 480; c++)
        for (int f = 0; f < 16; f++)
          b[(t * 480 + c) * 16 + f] = a[(f * 13 + t) * 480 + c];
    linear(b, x + block * 13 * D, 13, 7680, D, (fish_affine){m->conv_out, NULL},
           weights, 0, 0);
  }
  for (int i = 0; i < 32; i++) {
    const fish_audio_layer *l = m->audio + i;
    norm(x, tmp, n, l->pre);
    linear(tmp, q, n, D, D, l->q, weights, 0, 0);
    linear(tmp, k, n, D, D, l->k, weights, 0, 0);
    linear(tmp, v, n, D, D, l->v, weights, 0, 0);
    attention(q, k, v, tmp, n);
    linear(tmp, x, n, D, D, l->out, weights, 1, 0);
    norm(x, tmp, n, l->post);
    linear(tmp, ff, n, D, 4 * D, l->up, weights, 0, 1);
    linear(ff, x, n, 4 * D, D, l->down, weights, 1, 0);
  }
  norm(x, tmp, n, m->final);
  linear(tmp, x, n, D, D, m->proj1, weights, 0, 1);
  linear(x, output, n, D, FISH_D, m->proj2, weights, 0, 0);
  for (int i = 0; i < n * FISH_D; i++)
    if (!isfinite(output[i]))
      goto done;
  rc = n;
done:
  free(space);
  free(b);
  free(a);
  free(weights);
  free(cols);
  free(mel);
  return rc;
}
