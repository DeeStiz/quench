#include "ace_timeline.h"

int ace_next_window(uint64_t previous, uint64_t available, bool closed,
                    bool fixed_window, bool retake, unsigned redo, ace_window *out) {
  if (!out || (redo != 12 && redo != 16 && redo != 32))
    return -1;
  if (available <= previous)
    return 0;
  if (available > UINT64_MAX / ACE_SAMPLES_PER_FRAME)
    return -1;
  uint64_t overlap = previous < ACE_CONTEXT ? previous : ACE_CONTEXT;
  uint64_t target = fixed_window ? previous - overlap + ACE_WINDOW
                  : previous || retake ? previous + ACE_HOP : ACE_CONTEXT;
  if (!closed && available < target)
    return 0;
  uint64_t end = available < target ? available : target;
  uint64_t editable = retake ? 0 : overlap < redo ? overlap : redo;
  bool final = closed && end == available;
  uint64_t stable_frames = final ? end : end > ACE_CONTEXT ? end - ACE_CONTEXT : 0;
  *out = (ace_window){previous - overlap, end, overlap, editable, overlap - editable,
                     stable_frames * ACE_SAMPLES_PER_FRAME, final};
  return 1;
}

#include <math.h>
#include <stdlib.h>
#include <string.h>

// NumPy float32 expressions, one rounding per operation.
#pragma STDC FP_CONTRACT OFF

enum { LATENT = 128 };

static int grow(float **p, uint64_t *cap, uint64_t want) {
  if (want <= *cap)
    return 0;
  uint64_t n = *cap ? *cap : 1024;
  while (n < want)
    n *= 2;
  if (n > SIZE_MAX / sizeof(float))
    return -1;
  float *q = realloc(*p, (size_t)n * sizeof *q);
  if (!q)
    return -1;
  *p = q;
  *cap = n;
  return 0;
}

int ace_song_init(ace_song *s, unsigned redo, bool fixed_window) {
  if (!s || (redo != 12 && redo != 16 && redo != 32))
    return -1;
  memset(s, 0, sizeof *s);
  s->redo = redo;
  s->fixed_window = fixed_window;
  return 0;
}

void ace_song_free(ace_song *s) {
  if (!s)
    return;
  free(s->latent);
  free(s->pending);
  free(s->work);
  memset(s, 0, sizeof *s);
}

int ace_song_next(const ace_song *s, uint64_t available, bool closed, ace_window *w) {
  if (!s)
    return -1;
  return ace_next_window(s->frames, available, closed, s->fixed_window, false, s->redo, w);
}

const float *ace_song_reference(const ace_song *s, const ace_window *w) {
  return s->latent ? s->latent + w->start * LATENT : NULL;
}

static bool finite(const float *v, uint64_t n) {
  for (uint64_t i = 0; i < n; ++i)
    if (!isfinite(v[i]))
      return false;
  return true;
}

int ace_song_accept(ace_song *s, const ace_window *w, const float *latent, const float *pcm,
                    uint64_t pcm_samples, uint64_t pcm_start, uint32_t codec_tail,
                    uint64_t *begin, const float **piece, uint64_t *count) {
  if (!s || !w || !latent || (!pcm && pcm_samples) || w->end <= w->start ||
      s->frames != w->start + w->overlap)
    return -1;
  const uint64_t length = w->end - w->start;
  if (codec_tail != 0 && codec_tail != ACE_CODEC_TAIL)
    return -1;
  if (length > UINT64_MAX / ACE_SAMPLES_PER_FRAME || length * ACE_SAMPLES_PER_FRAME < codec_tail)
    return -1;
  const uint64_t expected = length * ACE_SAMPLES_PER_FRAME - codec_tail;
  if (pcm_start > expected || pcm_samples != expected - pcm_start)
    return -1;
  if (!finite(latent, length * LATENT) || !finite(pcm, pcm_samples * 2))
    return -1;
  const uint64_t locked = w->overlap - w->redo;
  const float *ref = ace_song_reference(s, w);
  for (uint64_t i = 0; i < locked * LATENT; ++i)
    if (latent[i] != ref[i])
      return -1;
  // offset = committed - start * 1920 - pcm_start, within [0, pcm_samples].
  const uint64_t origin = w->start * ACE_SAMPLES_PER_FRAME + pcm_start;
  if (s->committed < origin || s->committed - origin > pcm_samples)
    return -1;
  const uint64_t offset = s->committed - origin, n = pcm_samples - offset;
  if (grow(&s->work, &s->work_cap, 2 * n + 2))
    return -1;
  float *c = s->work;
  memcpy(c, pcm + 2 * offset, (size_t)(2 * n) * sizeof *c);
  const uint64_t fade = s->pending_count < n ? s->pending_count : n;
  if (fade) {
    // np.linspace(0, 1, fade, dtype=float32): float64 i * (1 / (fade - 1)),
    // the last exactly 1 (a single value is 0), then float32.
    const double step = fade > 1 ? 1.0 / (double)(fade - 1) : 0.0;
    for (uint64_t i = 0; i < fade; ++i) {
      float wt = fade > 1 && i + 1 == fade ? 1.0f : (float)((double)i * step);
      float keep = 1.0f - wt;
      for (uint64_t k = 0; k < 2; ++k) {
        float a = keep * s->pending[2 * i + k];
        float b = wt * c[2 * i + k];
        c[2 * i + k] = a + b;
      }
    }
  }
  const uint64_t room = w->stable_pcm_end > s->committed ? w->stable_pcm_end - s->committed : 0;
  const uint64_t take = n < room ? n : room;
  if (grow(&s->pending, &s->pending_cap, 2 * (n - take) + 2) ||
      grow(&s->latent, &s->latent_cap, (w->end) * LATENT))
    return -1;
  memmove(s->pending, c + 2 * take, (size_t)(2 * (n - take)) * sizeof *c);
  s->pending_count = n - take;
  memcpy(s->latent + w->start * LATENT, latent, (size_t)(length * LATENT) * sizeof *latent);
  s->frames = w->end;
  *begin = s->committed;
  s->committed += take;
  *piece = c;
  *count = take;
  return 0;
}

int ace_song_finish(ace_song *s, uint64_t *begin, const float **piece, uint64_t *count) {
  if (!s)
    return -1;
  if (grow(&s->work, &s->work_cap, 2 * s->pending_count + 2))
    return -1;
  memcpy(s->work, s->pending, (size_t)(2 * s->pending_count) * sizeof *s->work);
  *begin = s->committed;
  *piece = s->work;
  *count = s->pending_count;
  s->committed += s->pending_count;
  s->pending_count = 0;
  return 0;
}
