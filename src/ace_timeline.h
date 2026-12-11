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
#endif
