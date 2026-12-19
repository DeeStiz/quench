// Generic audio DSP: GPU convolution, transposed convolution, activations and
// layout ops over the shared Metal runtime (src/stage_device.m), and a CPU
// inverse STFT with overlap-add (Accelerate vDSP). Nothing here knows a model:
// ACE's decoder (src/ace_decoder.c) and future vocoders and codecs compose it.
//
// Tensors are F32, channels last: [batch, height, width, channels]; a 1-D
// signal [batch, length, channels] is height = length, width = 1. Buffers are
// stage handles (stage_buffer); weights must be 4-byte aligned F32 (copy file
// tensors into stage buffers, as the ACE decoder does).
//
// Recording: each qa_* GPU call appends one qd_op to a caller-owned list; the
// caller plans barriers (qd_plan_ops) and submits (qa_submit or its own
// stage_op / stage_run_mask sequence). Call qa_dsp_register() once before
// planning so qd_lookup knows these kernels.
#ifndef QUENCH_AUDIO_DSP_H
#define QUENCH_AUDIO_DSP_H
#include <stddef.h>
#include <stdint.h>

#include "decode_graph.h"

// Registers the audio kernels' signature table (idempotent). 0 or -1.
int qa_dsp_register(void);
// The table itself, for tests: count entries.
const qd_signature *qa_dsp_signatures(uint32_t *count);

// An op list the qa_* recorders append to.
typedef struct {
  qd_op *ops;
  uint32_t count, capacity;
  int fast_conv; // allow half operands for aligned wide convolutions
} qa_ops;

// A channels-last tensor view: a stage handle and its shape.
typedef struct {
  uint32_t buffer;
  uint32_t batch, height, width, channels;
} qa_tensor;

static inline uint64_t qa_tensor_elements(qa_tensor t) {
  return (uint64_t)t.batch * t.height * t.width * t.channels;
}

// A convolution layer. weight: [out, kernel_h, kernel_w, in] (MLX layout; a
// transposed convolution's weight is PyTorch's ConvTranspose [in, out, kh,
// kw] permuted to [out, kh, kw, in]). bias: a handle, or UINT32_MAX for none.
typedef struct {
  uint32_t weight, bias;
  uint32_t in_channels, out_channels;
  uint32_t kernel_h, kernel_w;
  uint32_t stride_h, stride_w; // transposed only; 1 for ordinary
  uint32_t pad_h, pad_w;       // per side
} qa_conv;

enum { QA_NONE = UINT32_MAX };

// Output size of an ordinary (stride 1) and a transposed convolution.
uint32_t qa_conv_out(uint32_t in, uint32_t kernel, uint32_t pad);
uint32_t qa_conv_transpose_out(uint32_t in, uint32_t kernel, uint32_t stride,
                               uint32_t pad);

// y = conv(x) [+ bias] [+ residual]. Ordinary convolutions are stride 1 and
// cross-correlate like conv2d; out must be [x.batch, qa_conv_out(..), ..,
// out_channels]. residual (QA_NONE for none) has out's shape. Uses a 64x64
// simdgroup-matrix tile, or a per-position kernel when out_channels <= 8.
int qa_conv2d(qa_ops *list, qa_tensor x, const qa_conv *conv,
              uint32_t residual, qa_tensor out);
// y = conv_transpose(x) [+ bias] [+ residual], residual at
// [batch, ceil(H_out / stride_h), ceil(W_out / stride_w), out] and repeated
// over each stride cell (nearest upsampling): the shortcut of an upsampling
// block projected at the input resolution.
int qa_conv_transpose2d(qa_ops *list, qa_tensor x, const qa_conv *conv,
                        uint32_t residual, qa_tensor out);

typedef enum {
  QA_ACT_SNAKE = 0, // x + inverse_beta * sin(alpha * x)^2
  QA_ACT_SILU = 1,
  QA_ACT_GELU_TANH = 2,
  QA_ACT_TANH = 3,
  QA_ACT_LEAKY_RELU = 4, // slope = scalar
  QA_ACT_ELU = 5,        // alpha = scalar
} qa_activation_kind;

// Elementwise activation over elements values of x into y (y may be x).
// Snake parameters (alpha, inverse_beta handles) are indexed by
// (i / inner) % period: per channel of a [.., C] map is inner 1, period C;
// per frequency bin of a [.., F, C] map is inner C, period F.
int qa_activation(qa_ops *list, qa_activation_kind kind, uint32_t x,
                  uint32_t y, uint64_t values, uint32_t alpha,
                  uint32_t inverse_beta, uint32_t inner, uint32_t period,
                  float scalar);
static inline int qa_snake(qa_ops *list, uint32_t x, uint32_t y,
                           uint64_t values, uint32_t alpha,
                           uint32_t inverse_beta, uint32_t inner,
                           uint32_t period) {
  return qa_activation(list, QA_ACT_SNAKE, x, y, values, alpha, inverse_beta,
                       inner, period, 0.0f);
}

// [a, b, c, d] -> [a, c, b, d] (d contiguous) from x into y (distinct).
int qa_swap_axes(qa_ops *list, uint32_t x, uint32_t y, uint32_t a, uint32_t b,
                 uint32_t c, uint32_t d);

// Plans barriers with qd_plan_ops, records the ops after the stage device's
// current op count, runs them in one submission and truncates the op list back.
// Returns GPU seconds, or -1.
double qa_submit(const qa_ops *list);
void qa_ops_free(qa_ops *list);

// ---- Inverse STFT (CPU, Accelerate) --------------------------------------
// torch.istft(center=True) semantics: frame f's inverse real FFT is windowed
// and overlap-added at f * hop - n_fft / 2, and each output sample is divided
// by the summed squared window of the frames covering it. The FFT size must be
// f * 2^k with f in {1, 3, 5, 15} and n_fft >= 16 (vDSP DFT sizes).
typedef struct qa_istft qa_istft;

// window: n_fft values, or NULL for the periodic Hann window
// 0.5 - 0.5 cos(2 pi t / n_fft) (torch.hann_window's default).
qa_istft *qa_istft_new(uint32_t n_fft, uint32_t hop, const float *window);
void qa_istft_free(qa_istft *s);
uint32_t qa_istft_size(const qa_istft *s);

// Inverse real FFTs (numpy irfft normalization) of frames spectra into
// out[frames * n_fft]. Frame f's bins are spectrum[f * frame_stride ..] as
// interleaved (real, imaginary) pairs; bins (<= n_fft / 2 + 1) are given and
// the rest are zero. The imaginary parts of the DC and Nyquist bins are
// ignored, as by irfft.
int qa_irfft_frames(const qa_istft *s, const float *spectrum, uint32_t frames,
                    uint32_t bins, size_t frame_stride, float *out);
// Centered overlap-add of frames time-domain blocks [frames, n_fft]: samples
// [first, first + count) of the output into out[i * out_stride]. A sample no
// frame covers (or whose window norm is 0) is NaN, as the division would be
// in the references.
int qa_overlap_add(const qa_istft *s, const float *blocks, uint32_t frames,
                   size_t first, size_t count, float *out, size_t out_stride);

#endif
