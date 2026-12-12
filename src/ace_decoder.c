// ACE-Music-V1-Flash audio decoder. See ace_decoder.h.
#include "ace_decoder.h"

#include "audio_dsp.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_read_file(uint32_t index, int fd, uint64_t offset, size_t size);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);

enum { STREAMS = 7, ACE_TENSORS = 76 };

// Upstream SpecDecoder: per decoder_stream block, input / output channel
// multipliers of width, (time, frequency) stride and the divisor of
// fft_size / 2 that gives the block's input frequency bins.
static const struct {
  uint32_t in, out, st, sf, divisor;
} stream_specs[STREAMS] = {
    {8, 8, 2, 2, 256}, {8, 4, 2, 2, 128}, {4, 4, 1, 2, 64}, {4, 4, 1, 2, 32},
    {4, 2, 1, 4, 16},  {2, 2, 1, 2, 4},   {2, 1, 1, 2, 2},
};

typedef struct {
  uint32_t alpha, inverse_beta;
} snake_w;

typedef struct {
  snake_w act;
  qa_conv conv1, projection, transposed;
  uint32_t in, out, bins, st, sf;
} block_w;

struct ace_decoder {
  ace_decoder_config c;
  snake_w act, act2;
  qa_conv conv1, conv2, shortcut, head;
  block_w pre, stream[STREAMS];
  // Scratch (stage handles).
  uint32_t latent, latent_act, bn_hidden, bn_shortcut, bn_out;
  uint32_t ping[2], hidden, skip, spectrum;
  qa_istft *istft;
  float *frames_buf, *planar, *stereo;
  uint64_t device_bytes;
  double gpu_seconds;
  qa_ops ops;
  char error[256];
};

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static int read_u32(json_t *root, const char *key, uint32_t *out, char *error,
                    size_t size) {
  json_t *v = json_object_get(root, key);
  if (!json_is_integer(v) || json_integer_value(v) <= 0 ||
      json_integer_value(v) > UINT32_MAX)
    return fail(error, size, "config.json: %s missing or not a positive integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

int ace_decoder_config_load(const char *dir, ace_decoder_config *c, char *error,
                            size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!root)
    return fail(error, size, "%s: %s", path, je.text);
  int status = 0;
  status |= read_u32(root, "width", &c->width, error, size);
  status |= read_u32(root, "latent_channels", &c->latent_channels, error, size);
  status |= read_u32(root, "fft_size", &c->fft_size, error, size);
  status |= read_u32(root, "hop_size", &c->hop_size, error, size);
  status |= read_u32(root, "samples_per_latent", &c->samples_per_latent, error, size);
  status |= read_u32(root, "chunk_frames", &c->chunk_frames, error, size);
  json_t *overlap = json_object_get(root, "chunk_overlap");
  if (!json_is_integer(overlap) || json_integer_value(overlap) < 0)
    status = fail(error, size, "config.json: chunk_overlap missing or negative");
  else
    c->chunk_overlap = (uint32_t)json_integer_value(overlap);
  json_decref(root);
  if (status)
    return -1;
  // The architecture fixes 8 bottleneck frequency bins (2048 = 8 * 256 at the
  // head) and 4 spectrum frames per latent frame.
  if (c->fft_size != 4096)
    return fail(error, size, "config.json: fft_size %u (the model predicts 2048 bins, 4096 only)",
                c->fft_size);
  if (c->samples_per_latent != 4 * c->hop_size)
    return fail(error, size, "config.json: samples_per_latent must be 4 * hop_size");
  if (c->chunk_overlap >= c->chunk_frames)
    return fail(error, size, "config.json: chunk_overlap must be below chunk_frames");
  if (c->width > 1024 || c->latent_channels > 0xffff)
    return fail(error, size, "config.json: width or latent_channels out of range");
  return 0;
}

// ---- Safetensors (one file, header only) -----------------------------------

typedef struct {
  const char *name;
  uint32_t dims, shape[4];
  uint32_t *handle;
  int found;
} expect;

// Checks every header entry against want; with load, copies each payload into
// a new stage buffer. Without load, reads the JSON header only.
static int load_weights(ace_decoder *d, const char *dir, expect *want,
                        uint32_t count, int load) {
  char path[4096];
  snprintf(path, sizeof path, "%s/weights.safetensors", dir);
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return fail(d->error, sizeof d->error, "%s: %s", path, strerror(errno));
  struct stat st;
  unsigned char raw[8];
  int status = -1;
  char *text = NULL;
  json_t *root = NULL;
  if (fstat(fd, &st) || pread(fd, raw, 8, 0) != 8) {
    fail(d->error, sizeof d->error, "%s: cannot read header", path);
    goto done;
  }
  uint64_t n = 0;
  for (int i = 7; i >= 0; --i)
    n = n << 8 | raw[i];
  if (n > 100u << 20 || 8 + n > (uint64_t)st.st_size) {
    fail(d->error, sizeof d->error, "%s: bad header length", path);
    goto done;
  }
  text = malloc(n + 1);
  if (!text || pread(fd, text, n, 8) != (ssize_t)n) {
    fail(d->error, sizeof d->error, "%s: cannot read header", path);
    goto done;
  }
  text[n] = 0;
  json_error_t je;
  root = json_loads(text, 0, &je);
  if (!json_is_object(root)) {
    fail(d->error, sizeof d->error, "%s: header: %s", path, je.text);
    goto done;
  }
  const uint64_t base = 8 + n;
  const char *key;
  json_t *value;
  uint32_t seen = 0;
  json_object_foreach(root, key, value) {
    if (!strcmp(key, "__metadata__"))
      continue;
    expect *e = NULL;
    for (uint32_t i = 0; i < count; ++i)
      if (!strcmp(want[i].name, key))
        e = &want[i];
    if (!e) {
      fail(d->error, sizeof d->error, "unexpected tensor %s", key);
      goto done;
    }
    json_t *dtype = json_object_get(value, "dtype");
    json_t *shape = json_object_get(value, "shape");
    json_t *offsets = json_object_get(value, "data_offsets");
    if (!json_is_string(dtype) || strcmp(json_string_value(dtype), "F32") ||
        !json_is_array(shape) || json_array_size(shape) != e->dims ||
        !json_is_array(offsets) || json_array_size(offsets) != 2) {
      fail(d->error, sizeof d->error, "%s: expected F32 with %u dimensions", key, e->dims);
      goto done;
    }
    uint64_t elements = 1;
    for (uint32_t k = 0; k < e->dims; ++k) {
      json_int_t v = json_integer_value(json_array_get(shape, k));
      if (v != (json_int_t)e->shape[k]) {
        fail(d->error, sizeof d->error, "%s: dimension %u is %lld, expected %u", key,
             k, (long long)v, e->shape[k]);
        goto done;
      }
      elements *= e->shape[k];
    }
    json_int_t a = json_integer_value(json_array_get(offsets, 0));
    json_int_t b = json_integer_value(json_array_get(offsets, 1));
    if (a < 0 || b < a || (uint64_t)(b - a) != 4 * elements ||
        base + (uint64_t)b > (uint64_t)st.st_size) {
      fail(d->error, sizeof d->error, "%s: bad data offsets", key);
      goto done;
    }
    // Copied, so every kernel sees 4-byte (in fact page) aligned F32 whatever
    // the file offset.
    if (e->found) {
      fail(d->error, sizeof d->error, "duplicate tensor %s", key);
      goto done;
    }
    if (load) {
      int h = stage_buffer(4 * elements);
      if (h < 0 || stage_read_file((uint32_t)h, fd, base + (uint64_t)a, 4 * elements)) {
        fail(d->error, sizeof d->error, "%s: cannot load", key);
        goto done;
      }
      d->device_bytes += 4 * elements;
      *e->handle = (uint32_t)h;
    }
    if (!e->found++)
      ++seen;
  }
  if (seen != count) {
    for (uint32_t i = 0; i < count; ++i)
      if (!want[i].found) {
        fail(d->error, sizeof d->error, "missing tensor %s", want[i].name);
        break;
      }
    goto done;
  }
  status = 0;
done:
  json_decref(root);
  free(text);
  close(fd);
  return status;
}

// ---- Model ------------------------------------------------------------------

static void conv_shape(qa_conv *c, uint32_t in, uint32_t out, uint32_t kh,
                       uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph,
                       uint32_t pw) {
  c->in_channels = in, c->out_channels = out;
  c->kernel_h = kh, c->kernel_w = kw;
  c->stride_h = sh, c->stride_w = sw;
  c->pad_h = ph, c->pad_w = pw;
}

static void block_shape(block_w *b, uint32_t in, uint32_t out, uint32_t bins,
                        uint32_t st, uint32_t sf) {
  b->in = in, b->out = out, b->bins = bins, b->st = st, b->sf = sf;
  // Upstream DecoderBlock: kernel max(3, 2s), padding (k - s) / 2 per axis.
  uint32_t kt = st * 2 > 3 ? st * 2 : 3, kf = sf * 2 > 3 ? sf * 2 : 3;
  conv_shape(&b->conv1, in, out, 3, 3, 1, 1, 1, 1);
  conv_shape(&b->projection, in, out, 1, 1, 1, 1, 0, 0);
  conv_shape(&b->transposed, out, out, kt, kf, st, sf, (kt - st) / 2, (kf - sf) / 2);
}

static uint32_t add_block(expect *w, uint32_t n, block_w *b, char names[][64],
                          const char *prefix) {
  static const char *const parts[] = {
      "act.alpha", "act.inverse_beta", "conv1.weight", "conv1.bias",
      "projection.weight", "projection.bias", "transposed_conv.weight",
      "transposed_conv.bias"};
  uint32_t *handles[] = {&b->act.alpha, &b->act.inverse_beta, &b->conv1.weight,
                         &b->conv1.bias, &b->projection.weight,
                         &b->projection.bias, &b->transposed.weight,
                         &b->transposed.bias};
  const qa_conv *t = &b->transposed;
  const uint32_t shapes[8][5] = {
      {1, b->bins},
      {1, b->bins},
      {4, b->out, 3, 3, b->in},
      {1, b->out},
      {2, b->out, b->in},
      {1, b->out},
      {4, b->out, t->kernel_h, t->kernel_w, b->out},
      {1, b->out},
  };
  for (uint32_t i = 0; i < 8; ++i, ++n) {
    snprintf(names[n], 64, "%s.%s", prefix, parts[i]);
    w[n] = (expect){.name = names[n], .dims = shapes[i][0], .handle = handles[i]};
    memcpy(w[n].shape, shapes[i] + 1, 4 * sizeof(uint32_t));
  }
  return n;
}

static int scratch(ace_decoder *d, uint32_t *handle, uint64_t elements) {
  int h = stage_buffer(4 * elements);
  if (h < 0)
    return fail(d->error, sizeof d->error, "cannot allocate %llu bytes of scratch",
                (unsigned long long)(4 * elements));
  *handle = (uint32_t)h;
  d->device_bytes += 4 * elements;
  return 0;
}

// Config, layer shapes and the tensor manifest; with load, the weights too.
static int manifest(ace_decoder *d, const char *dir, int load) {
  ace_decoder_config *c = &d->c;
  if (ace_decoder_config_load(dir, c, d->error, sizeof d->error))
    return -1;
  const uint32_t C0 = c->width, D = c->latent_channels, wide = 64 * C0;
  const uint32_t bins = c->fft_size / 2;

  conv_shape(&d->conv1, D, wide, 1, 1, 1, 1, 0, 0);
  conv_shape(&d->conv2, wide, wide, 1, 1, 1, 1, 0, 0);
  conv_shape(&d->shortcut, D, wide, 1, 1, 1, 1, 0, 0);
  conv_shape(&d->head, C0, 2, 7, 7, 1, 1, 3, 3);
  block_shape(&d->pre, 8 * C0, 16 * C0, bins / 256, 1, 1);
  for (uint32_t i = 0; i < STREAMS; ++i)
    block_shape(&d->stream[i], stream_specs[i].in * C0, stream_specs[i].out * C0,
                bins / stream_specs[i].divisor, stream_specs[i].st,
                stream_specs[i].sf);

  char names[ACE_TENSORS][64];
  expect want[ACE_TENSORS];
  uint32_t n = 0;
  const struct {
    const char *name;
    uint32_t dims, shape[2];
    uint32_t *handle;
  } fixed[] = {
      {"bottleneck_block.act.alpha", 1, {D}, &d->act.alpha},
      {"bottleneck_block.act.inverse_beta", 1, {D}, &d->act.inverse_beta},
      {"bottleneck_block.act2.alpha", 1, {wide}, &d->act2.alpha},
      {"bottleneck_block.act2.inverse_beta", 1, {wide}, &d->act2.inverse_beta},
      {"bottleneck_block.conv1.weight", 2, {wide, D}, &d->conv1.weight},
      {"bottleneck_block.conv1.bias", 1, {wide}, &d->conv1.bias},
      {"bottleneck_block.conv2.weight", 2, {wide, wide}, &d->conv2.weight},
      {"bottleneck_block.conv2.bias", 1, {wide}, &d->conv2.bias},
      {"bottleneck_block.shortcut.weight", 2, {wide, D}, &d->shortcut.weight},
      {"bottleneck_block.shortcut.bias", 1, {wide}, &d->shortcut.bias},
      {"output_conv.bias", 1, {2}, &d->head.bias},
  };
  for (; n < sizeof fixed / sizeof *fixed; ++n)
    want[n] = (expect){.name = fixed[n].name,
                       .dims = fixed[n].dims,
                       .shape = {fixed[n].shape[0], fixed[n].shape[1]},
                       .handle = fixed[n].handle};
  want[n++] = (expect){.name = "output_conv.weight",
                       .dims = 4,
                       .shape = {2, 7, 7, C0},
                       .handle = &d->head.weight};
  n = add_block(want, n, &d->pre, names, "pre_split_block");
  for (uint32_t i = 0; i < STREAMS; ++i) {
    char prefix[32];
    snprintf(prefix, sizeof prefix, "decoder_stream.%u", i);
    n = add_block(want, n, &d->stream[i], names, prefix);
  }
  return n != ACE_TENSORS ? fail(d->error, sizeof d->error, "manifest size")
                          : load_weights(d, dir, want, n, load);
}

int ace_decoder_check(const char *dir, char *error, size_t error_size) {
  ace_decoder *d = calloc(1, sizeof *d);
  if (!d)
    return fail(error, error_size, "out of memory");
  int status = manifest(d, dir, 0);
  if (status)
    fail(error, error_size, "%s", d->error);
  free(d);
  return status;
}

ace_decoder *ace_decoder_open(const char *dir, char *error, size_t error_size) {
  ace_decoder *d = calloc(1, sizeof *d);
  if (!d) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  ace_decoder_config *c = &d->c;
  if (qa_dsp_register() || manifest(d, dir, 1))
    goto failed;
  const uint32_t C0 = c->width, D = c->latent_channels, wide = 64 * C0;
  const uint32_t bins = c->fft_size / 2;

  // Scratch for one full chunk.
  const uint64_t T = c->chunk_frames;
  uint64_t ping = T * wide, inner = 0;
  {
    uint64_t batch = 1, t = T, f = bins / 256;
    const block_w *chain[1 + STREAMS] = {&d->pre};
    for (uint32_t i = 0; i < STREAMS; ++i)
      chain[1 + i] = &d->stream[i];
    for (uint32_t i = 0; i < 1 + STREAMS; ++i) {
      const block_w *b = chain[i];
      uint64_t in = batch * t * f * b->in, mid = batch * t * f * b->out;
      t *= b->st, f *= b->sf;
      uint64_t out = batch * t * f * b->out;
      ping = in > ping ? in : ping;
      ping = out > ping ? out : ping;
      inner = mid > inner ? mid : inner;
      if (i == 0)
        batch = 2; // the channel halves become the left and right streams
    }
  }
  if (scratch(d, &d->latent, T * D) || scratch(d, &d->latent_act, T * D) ||
      scratch(d, &d->bn_hidden, T * wide) || scratch(d, &d->bn_shortcut, T * wide) ||
      scratch(d, &d->bn_out, T * wide) || scratch(d, &d->ping[0], ping) ||
      scratch(d, &d->ping[1], ping) || scratch(d, &d->hidden, inner) ||
      scratch(d, &d->skip, inner) ||
      scratch(d, &d->spectrum, 2 * 4 * T * bins * 2))
    goto failed;
  d->istft = qa_istft_new(c->fft_size, c->hop_size, NULL);
  d->frames_buf = malloc(4 * T * c->fft_size * sizeof(float));
  d->planar = malloc(2 * T * c->samples_per_latent * sizeof(float));
  d->stereo = malloc(2 * T * c->samples_per_latent * sizeof(float));
  if (!d->istft || !d->frames_buf || !d->planar || !d->stereo) {
    fail(d->error, sizeof d->error, "out of memory");
    goto failed;
  }
  static const char *const kernels[] = {"qa_conv2d_f32", "qa_conv2d_narrow_f32",
                                        "qa_activation_f32", "qa_swap_axes_f32"};
  if (stage_compile_pipelines(kernels, sizeof kernels / sizeof *kernels)) {
    fail(d->error, sizeof d->error, "cannot compile the audio kernels");
    goto failed;
  }
  return d;
failed:
  fail(error, error_size, "%s", d->error);
  ace_decoder_close(d);
  return NULL;
}

void ace_decoder_fast(ace_decoder *d, int enabled) {
  d->ops.fast_conv = enabled;
}

void ace_decoder_close(ace_decoder *d) {
  if (!d)
    return;
  qa_istft_free(d->istft);
  free(d->frames_buf);
  free(d->planar);
  free(d->stereo);
  qa_ops_free(&d->ops);
  free(d);
}

const ace_decoder_config *ace_decoder_get_config(const ace_decoder *d) {
  return &d->c;
}
uint64_t ace_decoder_device_bytes(const ace_decoder *d) { return d->device_bytes; }
double ace_decoder_gpu_seconds(const ace_decoder *d) { return d->gpu_seconds; }
const char *ace_decoder_error(const ace_decoder *d) { return d->error; }

static qa_tensor tensor(uint32_t buffer, uint32_t batch, uint32_t h, uint32_t w,
                        uint32_t c) {
  return (qa_tensor){buffer, batch, h, w, c};
}

// Upstream _block: shortcut = projection(x) (+ the transposed convolution's
// bias, added here in that convolution's epilogue) at the input resolution;
// x = snake(x); x = conv1(x); x = snake(x) (the same per-bin factors);
// out = transposed_conv(x) + nearest-upsampled shortcut.
static int record_block(ace_decoder *d, const block_w *b, qa_tensor x,
                        uint32_t out_buffer, qa_tensor *out) {
  qa_ops *ops = &d->ops;
  qa_tensor skip = tensor(d->skip, x.batch, x.height, x.width, b->out);
  qa_tensor hidden = tensor(d->hidden, x.batch, x.height, x.width, b->out);
  *out = tensor(out_buffer, x.batch, x.height * b->st, x.width * b->sf, b->out);
  return qa_conv2d(ops, x, &b->projection, QA_NONE, skip) ||
         qa_snake(ops, x.buffer, x.buffer, qa_tensor_elements(x), b->act.alpha,
                  b->act.inverse_beta, x.channels, x.width) ||
         qa_conv2d(ops, x, &b->conv1, QA_NONE, hidden) ||
         qa_snake(ops, hidden.buffer, hidden.buffer, qa_tensor_elements(hidden),
                  b->act.alpha, b->act.inverse_beta, hidden.channels,
                  hidden.width) ||
         qa_conv_transpose2d(ops, hidden, &b->transposed, skip.buffer, *out)
             ? -1
             : 0;
}

int ace_decoder_decode_chunk(ace_decoder *d, const float *latent, uint32_t T,
                             float *left, float *right) {
  const ace_decoder_config *c = &d->c;
  if (!T || T > c->chunk_frames)
    return fail(d->error, sizeof d->error, "chunk of %u frames (1 to %u)", T,
                c->chunk_frames);
  const uint32_t C0 = c->width, D = c->latent_channels, wide = 64 * C0;
  const uint32_t bins = c->fft_size / 2;
  memcpy(stage_data(d->latent), latent, (size_t)T * D * sizeof(float));
  qa_ops *ops = &d->ops;
  ops->count = 0;

  // Bottleneck over [T, channels] rows (1x1 convolutions on a [1, T, 1, C] map).
  qa_tensor lat = tensor(d->latent, 1, T, 1, D);
  qa_tensor lat_act = tensor(d->latent_act, 1, T, 1, D);
  qa_tensor hid = tensor(d->bn_hidden, 1, T, 1, wide);
  qa_tensor sc = tensor(d->bn_shortcut, 1, T, 1, wide);
  qa_tensor bn = tensor(d->bn_out, 1, T, 1, wide);
  int bad = qa_snake(ops, lat.buffer, lat_act.buffer, (uint64_t)T * D, d->act.alpha,
                     d->act.inverse_beta, 1, D) ||
            qa_conv2d(ops, lat_act, &d->conv1, QA_NONE, hid) ||
            qa_snake(ops, hid.buffer, hid.buffer, (uint64_t)T * wide, d->act2.alpha,
                     d->act2.inverse_beta, 1, wide) ||
            qa_conv2d(ops, lat, &d->shortcut, QA_NONE, sc) ||
            qa_conv2d(ops, hid, &d->conv2, sc.buffer, bn) ||
            // Channels are (8 * width) groups of 8 frequency bins:
            // [T, 8 * width, 8] -> [T, 8, 8 * width].
            qa_swap_axes(ops, bn.buffer, d->ping[0], T, 8 * C0, 8, 1);
  qa_tensor x = tensor(d->ping[0], 1, T, 8, 8 * C0), y;
  bad = bad || record_block(d, &d->pre, x, d->ping[1], &y);
  // Channel halves are the left and right streams: [1, T * 8, 2, 8 * width]
  // -> [2, T, 8, 8 * width].
  bad = bad || qa_swap_axes(ops, d->ping[1], d->ping[0], 1, T * 8, 2, 8 * C0);
  x = tensor(d->ping[0], 2, T, 8, 8 * C0);
  for (uint32_t i = 0; i < STREAMS && !bad; ++i) {
    bad = record_block(d, &d->stream[i], x, d->ping[(i + 1) % 2], &y);
    x = y;
  }
  qa_tensor spec = tensor(d->spectrum, 2, 4 * T, bins, 2);
  bad = bad || x.height != 4 * T || x.width != bins ||
        qa_conv2d(ops, x, &d->head, QA_NONE, spec);
  if (bad)
    return fail(d->error, sizeof d->error, "cannot record the decoder graph");
  double gpu = qa_submit(ops);
  if (gpu < 0)
    return fail(d->error, sizeof d->error, "decoder submission failed");
  d->gpu_seconds += gpu;

  // Spectrum [channel, frame, bin, (real, imaginary)] -> centred iSTFT.
  const float *s = stage_data(d->spectrum);
  const uint32_t frames = 4 * T;
  const size_t samples = (size_t)T * c->samples_per_latent;
  float *outs[2] = {left, right};
  for (uint32_t ch = 0; ch < 2; ++ch) {
    if (qa_irfft_frames(d->istft, s + (size_t)ch * frames * bins * 2, frames, bins,
                        2 * (size_t)bins, d->frames_buf) ||
        qa_overlap_add(d->istft, d->frames_buf, frames, 0, samples, outs[ch], 1))
      return fail(d->error, sizeof d->error, "inverse STFT failed");
  }
  return 0;
}

// Map the PCM interval back to the whole latent frames that can affect it.
// Cropping by whole frames keeps every upsampling phase and FFT hop aligned.
// The original chunk boundaries remain hard limits for zero padding.
static void latent_span(const ace_decoder_config *c, uint32_t frames,
                        uint64_t from, uint64_t end, uint32_t *first,
                        uint32_t *count) {
  uint64_t half = c->fft_size / 2;
  uint64_t lo = from > half ? (from - half) / c->hop_size : 0;
  uint64_t hi = (end - 1 + half) / c->hop_size; // inclusive
  // The 7x7 spectral head sees three neighbouring rows on either side.
  lo = lo > 3 ? lo - 3 : 0;
  hi += 3;
  // A transposed 3x3 (stride 1) or 4x4 (stride 2) reads at most one
  // neighbour of floor(row / stride). The preceding 3x3 adds one more.
  // This also covers the nearest-neighbour shortcut and the pre-split block.
  for (int i = STREAMS - 1; i >= -1; --i) {
    uint32_t stride = i < 0 ? 1 : stream_specs[i].st;
    lo /= stride;
    lo = lo > 2 ? lo - 2 : 0;
    hi = hi / stride + 2;
  }
  *first = (uint32_t)lo;
  *count = (uint32_t)(hi < frames ? hi + 1 : frames) - *first;
}

int ace_decoder_decode(ace_decoder *d, const float *latent, uint32_t total,
                       uint64_t start_sample, ace_pcm_sink sink, void *context) {
  const ace_decoder_config *c = &d->c;
  const uint64_t spl = c->samples_per_latent;
  if (start_sample > (uint64_t)total * spl)
    return fail(d->error, sizeof d->error, "start_sample outside latent window");
  if (start_sample == (uint64_t)total * spl)
    return 0;
  const uint32_t chunk = c->chunk_frames, hop = chunk - c->chunk_overlap;
  // starts = range(0, total - chunk + 1, hop), plus the end-aligned chunk.
  uint32_t count = total >= chunk ? (total - chunk) / hop + 1 : 0;
  uint32_t *starts = malloc(((size_t)count + 1) * sizeof *starts);
  if (!starts)
    return fail(d->error, sizeof d->error, "out of memory");
  for (uint32_t i = 0; i < count; ++i)
    starts[i] = i * hop;
  if (!count || starts[count - 1] + chunk != total)
    starts[count++] = total > chunk ? total - chunk : 0;
  const uint64_t margin = (uint64_t)(c->chunk_overlap / 2) * spl;
  uint64_t position = start_sample;
  int status = 0;
  for (uint32_t i = 0; i < count && !status; ++i) {
    const uint32_t start = starts[i];
    const int last = i + 1 == count;
    const uint32_t frames = total - start < chunk ? total - start : chunk;
    uint64_t group_end = (uint64_t)(start + frames) * spl - (last ? 0 : margin);
    if (group_end <= position)
      continue;
    uint64_t from = position - (uint64_t)start * spl;
    uint64_t end = group_end - (uint64_t)start * spl;
    uint32_t first, needed;
    latent_span(c, frames, from, end, &first, &needed);
    from -= (uint64_t)first * spl;
    end -= (uint64_t)first * spl;
    float *left = d->planar, *right = d->planar + (uint64_t)needed * spl;
    if (ace_decoder_decode_chunk(d, latent + (size_t)(start + first) * c->latent_channels,
                                 needed, left, right)) {
      status = -1;
      break;
    }
    for (uint64_t k = from; k < end; ++k) {
      d->stereo[2 * (k - from)] = left[k];
      d->stereo[2 * (k - from) + 1] = right[k];
    }
    if (sink(context, d->stereo, (size_t)(end - from))) {
      status = fail(d->error, sizeof d->error, "PCM sink stopped decoding");
      break;
    }
    position = group_end;
  }
  free(starts);
  return status;
}
