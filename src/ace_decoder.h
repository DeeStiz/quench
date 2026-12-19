// ACE-Music-V1-Flash audio decoder: audio latents [frames, 128] at 25 Hz to
// 48 kHz stereo PCM. A port of upstream acemusic/backend/mlx/audio_decoder.py
// (the FP32 MLX-convolution path; the trained spectral decoder from EAR_VAE2):
// a 1-D Snake bottleneck, one shared 2-D residual block, then per stereo
// channel seven residual upsampling blocks and a 7x7 head predicting the real
// and imaginary STFT parts (2048 bins, 4 frames per latent frame), followed by
// the centred inverse STFT (4096-point periodic Hann, hop 480).
//
// Long inputs follow upstream's chunking exactly (iter_pcm): chunk_frames
// chunks every chunk_frames - chunk_overlap frames, the last aligned to the
// end, each contributing its samples up to chunk_overlap / 2 frames before its
// end (the last up to its end), starting at start_sample.
//
// Lifecycle: the host opens the shared Metal runtime once (stage_open with a
// metallib that links build/audio_dsp.air) and may host other modules on it.
// ace_decoder_open copies the F32 weights into stage buffers (~0.7 GiB for the
// real checkpoint) and allocates scratch for one chunk_frames chunk (~3 GiB at
// width 128, chunk 128). The runtime cannot free single buffers, so both stay
// until stage_close; ace_decoder_close frees host memory only. Decoding is
// synchronous and single-threaded: each chunk is one submission recorded after
// the device's current op list and truncated back, so it must not run while
// another module holds an encoded or pending submission.
#ifndef QUENCH_ACE_DECODER_H
#define QUENCH_ACE_DECODER_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint32_t width, latent_channels, fft_size, hop_size, samples_per_latent,
      chunk_frames, chunk_overlap;
} ace_decoder_config;

// Reads and checks <dir>/config.json. 0, or -1 with a message.
int ace_decoder_config_load(const char *dir, ace_decoder_config *config,
                            char *error, size_t error_size);

typedef struct ace_decoder ace_decoder;

// Config plus every weights.safetensors header entry (names, F32, shapes the
// width implies, offsets), reading the JSON header only: no Metal, no tensor
// payloads. 0, or -1 with a message.
int ace_decoder_check(const char *dir, char *error, size_t error_size);

// Loads <dir>/config.json and <dir>/weights.safetensors (every tensor checked
// against the shapes width implies) onto the open stage device. NULL on
// failure, with a message.
ace_decoder *ace_decoder_open(const char *dir, char *error, size_t error_size);
// Opt in to half-precision convolution inputs and weights with float accumulation.
void ace_decoder_fast(ace_decoder *d, int enabled);
void ace_decoder_close(ace_decoder *d);
const ace_decoder_config *ace_decoder_get_config(const ace_decoder *d);
// Stage buffer bytes the decoder holds (weights and scratch).
uint64_t ace_decoder_device_bytes(const ace_decoder *d);
// GPU seconds of the chunks decoded so far.
double ace_decoder_gpu_seconds(const ace_decoder *d);

// One chunk (1 to chunk_frames frames) to planar PCM: left and right each get
// frames * samples_per_latent samples. latent is [frames, latent_channels].
int ace_decoder_decode_chunk(ace_decoder *d, const float *latent,
                             uint32_t frames, float *left, float *right);

// Receives consecutive interleaved stereo pieces [samples, 2]; nonzero stops
// decoding (ace_decoder_decode returns -1).
typedef int (*ace_pcm_sink)(void *context, const float *stereo, size_t samples);

// upstream iter_pcm: samples [start_sample, frames * samples_per_latent) of the
// whole window, delivered piece by piece. 0, or -1 on error.
int ace_decoder_decode(ace_decoder *d, const float *latent, uint32_t frames,
                       uint64_t start_sample, ace_pcm_sink sink, void *context);

const char *ace_decoder_error(const ace_decoder *d);

#endif
