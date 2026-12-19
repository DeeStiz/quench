// Dependency-free RIFF/WAVE writer: PCM16, PCM24 or IEEE float32, any channel
// count and sample rate, written in streamed pieces. The header is written up
// front with placeholder sizes and fixed on close; on an unseekable stream (a
// pipe) the sizes stay 0xFFFFFFFF, the usual streaming convention.
#ifndef QUENCH_AUDIO_IO_H
#define QUENCH_AUDIO_IO_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef enum { QA_WAV_PCM16, QA_WAV_PCM24, QA_WAV_FLOAT32 } qa_wav_format;

typedef struct qa_wav qa_wav;

// Creates path (truncating). NULL on failure.
qa_wav *qa_wav_create(const char *path, uint32_t sample_rate,
                      uint16_t channels, qa_wav_format format);
// Writes to an open stream the caller keeps owning (qa_wav_close flushes but
// does not close it).
qa_wav *qa_wav_stream(FILE *stream, uint32_t sample_rate, uint16_t channels,
                      qa_wav_format format);
// Appends frames interleaved frames (frames * channels floats). Integer PCM
// rounds x * 2^(bits - 1) to nearest even and clamps to the integer range
// (np.rint(x * 2**(bits-1)).clip(...), as upstream's 24-bit export). Non-finite
// input is an error. 0, or -1 (also past the 4 GiB RIFF limit).
int qa_wav_write(qa_wav *w, const float *interleaved, size_t frames);
// Frames written so far.
uint64_t qa_wav_frames(const qa_wav *w);
// Fixes the header sizes, flushes and closes (a created file). 0, or -1 if
// any write failed; w is freed either way.
int qa_wav_close(qa_wav *w);

#endif
