// Generic audio DSP: GPU op recorders (audio_dsp.metal) and the CPU inverse
// STFT. See audio_dsp.h.
#include "audio_dsp.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t count);
uint32_t stage_op_count(void);

#define BIT(n) (uint16_t)(1u << (n))
// Slot counts and writable slots, checked against audio_dsp.metal by
// tests/audio_dsp_test.py.
static const qd_signature qa_signatures[] = {
    {"qa_conv2d_fast", 5, BIT(4), 0},
    {"qa_conv2d_f32", 5, BIT(4), 0},
    {"qa_conv2d_narrow_f32", 5, BIT(4), 0},
    {"qa_activation_f32", 4, BIT(3), 0},
    {"qa_swap_axes_f32", 2, BIT(1), 0},
};

const qd_signature *qa_dsp_signatures(uint32_t *count) {
  if (count)
    *count = sizeof qa_signatures / sizeof *qa_signatures;
  return qa_signatures;
}

int qa_dsp_register(void) {
  return qd_register_signatures(qa_signatures,
                                sizeof qa_signatures / sizeof *qa_signatures);
}

static qd_op *push(qa_ops *list) {
  if (list->count == list->capacity) {
    uint32_t cap = list->capacity ? 2 * list->capacity : 64;
    qd_op *grown = realloc(list->ops, cap * sizeof *grown);
    if (!grown)
      return NULL;
    list->ops = grown;
    list->capacity = cap;
  }
  qd_op *op = &list->ops[list->count++];
  memset(op, 0, sizeof *op);
  return op;
}

void qa_ops_free(qa_ops *list) {
  free(list->ops);
  list->ops = NULL;
  list->count = list->capacity = 0;
}

uint32_t qa_conv_out(uint32_t in, uint32_t kernel, uint32_t pad) {
  int64_t out = (int64_t)in + 2 * (int64_t)pad - kernel + 1;
  return out > 0 ? (uint32_t)out : 0;
}

uint32_t qa_conv_transpose_out(uint32_t in, uint32_t kernel, uint32_t stride,
                               uint32_t pad) {
  if (!in)
    return 0;
  int64_t out = ((int64_t)in - 1) * stride + kernel - 2 * (int64_t)pad;
  return out > 0 ? (uint32_t)out : 0;
}

static int conv_record(qa_ops *list, qa_tensor x, const qa_conv *c,
                       uint32_t residual, qa_tensor out, int transposed) {
  uint32_t sh = transposed ? c->stride_h : 1, sw = transposed ? c->stride_w : 1;
  uint32_t ho = transposed ? qa_conv_transpose_out(x.height, c->kernel_h, sh, c->pad_h)
                           : qa_conv_out(x.height, c->kernel_h, c->pad_h);
  uint32_t wo = transposed ? qa_conv_transpose_out(x.width, c->kernel_w, sw, c->pad_w)
                           : qa_conv_out(x.width, c->kernel_w, c->pad_w);
  if (!x.batch || !ho || !wo || x.channels != c->in_channels ||
      !c->in_channels || !c->out_channels || c->in_channels > 0xffff ||
      c->out_channels > 0xffff || !c->kernel_h || !c->kernel_w ||
      c->kernel_h > 255 || c->kernel_w > 255 || !sh || !sw || sh > 255 ||
      sw > 255 || c->pad_h > 255 || c->pad_w > 255 ||
      (!transposed && (c->pad_h >= c->kernel_h || c->pad_w >= c->kernel_w)) ||
      out.batch != x.batch || out.height != ho || out.width != wo ||
      out.channels != c->out_channels ||
      // Element offsets are 32-bit signed in the kernels.
      qa_tensor_elements(x) > INT32_MAX || qa_tensor_elements(out) > INT32_MAX)
    return -1;
  uint32_t flags = (transposed ? 1u : 0u) | (c->bias != QA_NONE ? 2u : 0u) |
                   (residual != QA_NONE ? 4u : 0u);
  qd_op *op = push(list);
  if (!op)
    return -1;
  uint32_t fill = x.buffer; // any bound buffer for unused slots
  op->buffers[0] = x.buffer;
  op->buffers[1] = c->weight;
  op->buffers[2] = c->bias != QA_NONE ? c->bias : fill;
  op->buffers[3] = residual != QA_NONE ? residual : fill;
  op->buffers[4] = out.buffer;
  op->count = 5;
  op->params[0] = x.batch;
  op->params[1] = x.height;
  op->params[2] = x.width;
  op->params[3] = c->in_channels | c->out_channels << 16;
  op->params[4] = c->kernel_h | c->kernel_w << 8 | sh << 16 | sw << 24;
  op->params[5] = c->pad_h | c->pad_w << 8 | flags << 16;
  op->params[6] = ho;
  op->params[7] = wo;
  if (!transposed && c->out_channels <= 8) {
    uint64_t positions = (uint64_t)x.batch * ho * wo;
    op->kernel = "qa_conv2d_narrow_f32";
    op->groups[0] = (uint32_t)((positions + 255) / 256);
    op->groups[1] = op->groups[2] = 1;
    op->width = 256;
    return 0;
  }
  uint64_t rows = (uint64_t)x.batch * ((ho + sh - 1) / sh) * ((wo + sw - 1) / sw);
  op->kernel = list->fast_conv && c->in_channels % 16 == 0 && c->out_channels % 64 == 0
                   ? "qa_conv2d_fast" : "qa_conv2d_f32";
  op->groups[0] = (c->out_channels + 63) / 64;
  op->groups[1] = (uint32_t)((rows + 63) / 64);
  op->groups[2] = sh * sw;
  op->width = 128;
  return 0;
}

int qa_conv2d(qa_ops *list, qa_tensor x, const qa_conv *conv, uint32_t residual,
              qa_tensor out) {
  return conv_record(list, x, conv, residual, out, 0);
}

int qa_conv_transpose2d(qa_ops *list, qa_tensor x, const qa_conv *conv,
                        uint32_t residual, qa_tensor out) {
  return conv_record(list, x, conv, residual, out, 1);
}

int qa_activation(qa_ops *list, qa_activation_kind kind, uint32_t x, uint32_t y,
                  uint64_t values, uint32_t alpha, uint32_t inverse_beta,
                  uint32_t inner, uint32_t period, float scalar) {
  if (!values || values > UINT32_MAX || (unsigned)kind > QA_ACT_ELU ||
      (kind == QA_ACT_SNAKE &&
       (alpha == QA_NONE || inverse_beta == QA_NONE || !inner || !period)))
    return -1;
  qd_op *op = push(list);
  if (!op)
    return -1;
  op->kernel = "qa_activation_f32";
  op->buffers[0] = x;
  op->buffers[1] = alpha != QA_NONE ? alpha : x;
  op->buffers[2] = inverse_beta != QA_NONE ? inverse_beta : x;
  op->buffers[3] = y;
  op->count = 4;
  uint32_t bits;
  memcpy(&bits, &scalar, sizeof bits);
  op->params[0] = (uint32_t)values;
  op->params[1] = (uint32_t)kind;
  op->params[2] = inner ? inner : 1;
  op->params[3] = period ? period : 1;
  op->params[4] = bits;
  op->groups[0] = (uint32_t)((values + 255) / 256);
  op->groups[1] = op->groups[2] = 1;
  op->width = 256;
  return 0;
}

int qa_swap_axes(qa_ops *list, uint32_t x, uint32_t y, uint32_t a, uint32_t b,
                 uint32_t c, uint32_t d) {
  uint64_t total = (uint64_t)a * b * c * d;
  if (!total || total > UINT32_MAX || x == y)
    return -1;
  qd_op *op = push(list);
  if (!op)
    return -1;
  op->kernel = "qa_swap_axes_f32";
  op->buffers[0] = x;
  op->buffers[1] = y;
  op->count = 2;
  op->params[0] = a;
  op->params[1] = b;
  op->params[2] = c;
  op->params[3] = d;
  op->groups[0] = (uint32_t)((total + 255) / 256);
  op->groups[1] = op->groups[2] = 1;
  op->width = 256;
  return 0;
}

double qa_submit(const qa_ops *list) {
  if (!list->count)
    return 0;
  uint8_t *plan = malloc(list->count);
  if (!plan || qd_plan_ops(list->ops, list->count, plan)) {
    free(plan);
    return -1;
  }
  uint32_t begin = stage_op_count();
  for (uint32_t i = 0; i < list->count; ++i) {
    const qd_op *o = &list->ops[i];
    const qd_signature *sig = qd_lookup(o->kernel);
    // Read-only slots may bind file mappings.
    uint32_t reads = sig ? (~(uint32_t)sig->writes & ((1u << o->count) - 1)) : 0;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, reads)) {
      stage_truncate_ops(begin);
      free(plan);
      return -1;
    }
  }
  double wall = stage_run_mask(begin, begin + list->count, plan);
  stage_truncate_ops(begin);
  free(plan);
  return wall < 0 ? -1 : stage_gpu_seconds();
}

// ---- Inverse STFT ---------------------------------------------------------

struct qa_istft {
  uint32_t n, hop;
  float *window;
  vDSP_DFT_Setup setup;
};

qa_istft *qa_istft_new(uint32_t n_fft, uint32_t hop, const float *window) {
  if (n_fft < 16 || n_fft % 2 || !hop || hop > n_fft)
    return NULL;
  qa_istft *s = calloc(1, sizeof *s);
  if (!s)
    return NULL;
  s->n = n_fft;
  s->hop = hop;
  s->window = malloc(n_fft * sizeof *s->window);
  s->setup = vDSP_DFT_zrop_CreateSetup(NULL, n_fft, vDSP_DFT_INVERSE);
  if (!s->window || !s->setup) {
    qa_istft_free(s);
    return NULL;
  }
  for (uint32_t t = 0; t < n_fft; ++t)
    s->window[t] = window ? window[t]
                          : (float)(0.5 - 0.5 * cos(2.0 * M_PI * t / n_fft));
  return s;
}

void qa_istft_free(qa_istft *s) {
  if (!s)
    return;
  if (s->setup)
    vDSP_DFT_DestroySetup(s->setup);
  free(s->window);
  free(s);
}

uint32_t qa_istft_size(const qa_istft *s) { return s ? s->n : 0; }

int qa_irfft_frames(const qa_istft *s, const float *spectrum, uint32_t frames,
                    uint32_t bins, size_t frame_stride, float *out) {
  const uint32_t n = s->n, half = n / 2;
  if (!bins || bins > half + 1 || frame_stride < 2 * (size_t)bins)
    return -1;
  // Frames are independent; split them over a few workers, each with its own
  // split-complex scratch.
  const uint32_t workers = frames < 64 ? 1 : 8;
  __block int failed = 0;
  dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
    float *buf = malloc(4 * (size_t)half * sizeof *buf);
    if (!buf) {
      failed = 1;
      return;
    }
    float *ir = buf, *ii = buf + half, *ro = buf + 2 * half, *io = buf + 3 * half;
    const float scale = 1.0f / (float)n;
    for (uint32_t f = (uint32_t)worker; f < frames; f += workers) {
      const float *x = spectrum + f * frame_stride;
      uint32_t given = bins < half ? bins : half;
      // Packed format: ir[0] = DC, ii[0] = Nyquist (both real).
      for (uint32_t k = 0; k < given; ++k) {
        ir[k] = x[2 * k];
        ii[k] = x[2 * k + 1];
      }
      for (uint32_t k = given; k < half; ++k)
        ir[k] = ii[k] = 0.0f;
      ii[0] = bins == half + 1 ? x[2 * half] : 0.0f;
      vDSP_DFT_Execute(s->setup, ir, ii, ro, io);
      float *y = out + (size_t)f * n;
      DSPSplitComplex z = {ro, io};
      vDSP_ztoc(&z, 1, (DSPComplex *)y, 2, half);
      vDSP_vsmul(y, 1, &scale, y, 1, n);
    }
    free(buf);
  });
  return failed ? -1 : 0;
}

int qa_overlap_add(const qa_istft *s, const float *blocks, uint32_t frames,
                   size_t first, size_t count, float *out, size_t out_stride) {
  const int64_t n = s->n, hop = s->hop;
  for (size_t i = 0; i < count; ++i) {
    // Sample index within the un-trimmed overlap-add of all frames.
    int64_t sample = (int64_t)(first + i) + n / 2;
    int64_t lo = sample - n + hop, f0 = lo > 0 ? lo / hop : 0;
    int64_t f1 = sample / hop;
    if (f1 > (int64_t)frames - 1)
      f1 = (int64_t)frames - 1;
    float signal = 0.0f, norm = 0.0f;
    for (int64_t f = f0; f <= f1; ++f) {
      int64_t offset = sample - f * hop;
      float w = s->window[offset];
      signal += blocks[f * n + offset] * w;
      norm += w * w;
    }
    out[i * out_stride] = signal / norm;
  }
  return 0;
}
