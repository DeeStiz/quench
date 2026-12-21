// Qwen3-TTS in the server's voice lane (build/quench_voice_lane.dylib):
// the engine opens on first use after a GPU headroom check, can be unloaded
// to give its Metal memory back, splits long input into sentences and keeps
// x-vectors of the voices it has used (Base) or resolves named speakers
// (CustomVoice). docs/qwen3-tts.md, stage d.
#ifndef QUENCH_QWEN3_TTS_LANE_H
#define QUENCH_QWEN3_TTS_LANE_H

#include "qwen3_tts.h"

#include <stddef.h>
#include <stdint.h>

typedef struct qt_lane qt_lane;

// voice_wav: the default reference clip (Base checkpoints), or an optional
// default speaker name for CustomVoice (paths ending in .wav or containing '/'
// are ignored so a server-wide --tts-voice can sit beside CustomVoice).
// Nothing is loaded on the GPU yet.
qt_lane *qt_lane_open(const char *directory, const char *voice_wav, char *error, size_t size);
void qt_lane_close(qt_lane *l);
const qt_config *qt_lane_config(const qt_lane *l);

enum { QT_LANE_NO_MEMORY = -2, QT_LANE_BAD_REQUEST = -3, QT_LANE_CANCELLED = -4 };

typedef struct {
  uint32_t sample_rate;
  double duration_s;
  double total_s;
  double first_audio_s;
  int stopped;
} qt_lane_stats;

// Called with each decoded block of mono float PCM (in order). Returning
// non-zero cancels synthesis and makes qt_lane_synthesize_stream return
// QT_LANE_CANCELLED.
typedef int (*qt_lane_audio_fn)(const float *pcm, size_t samples, uint32_t rate, void *ctx);

// 24 kHz mono float PCM (malloc'ed) for text, in voice (a NAME or speaker, or
// NULL for the default; OpenAI default names fall back to the default). 0;
// QT_LANE_NO_MEMORY when the engine does not fit beside the process's other
// Metal allocations; QT_LANE_BAD_REQUEST for an invalid voice/speaker name,
// unknown language, a voice clip that cannot be read or text with nothing to
// speak; -1 otherwise.
int qt_lane_synthesize(qt_lane *l, const char *text, const char *voice, float **pcm,
                       size_t *samples, uint32_t *rate, char *error, size_t size);
int qt_lane_synthesize_ex(qt_lane *l, const char *text, const char *voice,
                          const char *language, float **pcm, size_t *samples,
                          uint32_t *rate, char *error, size_t size);
int qt_lane_synthesize_stream(qt_lane *l, const char *text, const char *voice,
                              const char *language, qt_lane_audio_fn on_audio, void *ctx,
                              qt_lane_stats *stats, char *error, size_t size);
// Metal bytes the open engine needs (planned), and holds now (0 unloaded;
// does not wait for a running request).
uint64_t qt_lane_planned_bytes(const qt_lane *l);
uint64_t qt_lane_resident_bytes(qt_lane *l);
// Closes the engine if no request is running. 1 if it freed memory.
int qt_lane_unload(qt_lane *l);

// Split text into pieces of at most max bytes, at sentence ends where
// possible, then spaces, then UTF-8 boundaries. Writes start offsets and
// lengths; returns the piece count (at most cap), skipping blank pieces.
uint32_t qt_lane_split(const char *text, size_t max, size_t *start, size_t *len, uint32_t cap);

#endif
