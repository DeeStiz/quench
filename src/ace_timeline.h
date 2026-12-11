// Absolute music-code (25 Hz) and PCM (48 kHz) coordinates.
#ifndef QUENCH_ACE_TIMELINE_H
#define QUENCH_ACE_TIMELINE_H
#include <stdint.h>

enum { ACE_FRAME_RATE = 25, ACE_SAMPLE_RATE = 48000, ACE_SAMPLES_PER_FRAME = 1920,
       ACE_CONTEXT = 256, ACE_HOP = 512, ACE_WINDOW = 768, ACE_CODEC_TAIL = 480 };

typedef struct {
  uint64_t start, end, overlap, redo, locked, stable_pcm_end;
  bool final;
} ace_window;

// previous is the accepted latent length, available is the music token count.
// Returns 1 for a ready window, 0 to wait (or flush pending PCM at EOS), -1
// for invalid arguments. stable_pcm_end is a ceiling, not a guarantee that
// the decoder output reaches it (the codec can omit a 480-sample tail).
int ace_next_window(uint64_t previous, uint64_t available, bool closed,
                    bool fixed_window, bool retake, unsigned redo, ace_window *out);

// The accepted song (upstream timeline.Timeline without retakes): the latent
// frames accepted so far, the committed PCM count and the pending stereo tail
// the next window cross-fades into. Latent rows are 128 floats; PCM is
// interleaved stereo float32.
typedef struct {
  unsigned redo;
  bool fixed_window;
  float *latent;           // [frames, 128]
  uint64_t frames, latent_cap;
  float *pending;          // [pending_count, 2]
  uint64_t pending_count, pending_cap;
  float *work;             // the last accepted piece
  uint64_t work_cap;
  uint64_t committed;      // PCM samples published
} ace_song;

// 0, or -1 for a redo other than 12, 16 or 32.
int ace_song_init(ace_song *s, unsigned redo, bool fixed_window);
void ace_song_free(ace_song *s);
// The next window over available music tokens (ace_next_window from the
// accepted length); same returns.
int ace_song_next(const ace_song *s, uint64_t available, bool closed, ace_window *w);
// Rows the window re-renders from the accepted latent: w->overlap rows at
// latent + w->start * 128.
const float *ace_song_reference(const ace_song *s, const ace_window *w);
// Timeline.accept: latent [end - start, 128], pcm the decoded samples
// [pcm_start, (end - start) * 1920 - codec_tail) of the window (codec_tail 0
// or 480). Blends the pending tail into the new PCM (linear fade, float32 as
// NumPy computes it), publishes up to stable_pcm_end and keeps the rest
// pending. *begin and *piece/*count receive the published samples (valid
// until the next call). 0, or -1 (stale window, wrong sizes, non-finite
// values, a changed locked prefix, or a decode that misses the next sample).
int ace_song_accept(ace_song *s, const ace_window *w, const float *latent, const float *pcm,
                    uint64_t pcm_samples, uint64_t pcm_start, uint32_t codec_tail,
                    uint64_t *begin, const float **piece, uint64_t *count);
// Timeline.finish: publishes the pending tail.
int ace_song_finish(ace_song *s, uint64_t *begin, const float **piece, uint64_t *count);
#endif
