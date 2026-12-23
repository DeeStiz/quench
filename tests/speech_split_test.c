// CPU tests for src/speech_split.h: where a long recording is cut.
#include "../src/speech_split.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

enum { RATE = 16000, MAX = 30 * RATE };

// Steady noise, so no place is quiet until a test makes one.
static float *noise(int count) {
  float *pcm = malloc((size_t)count * sizeof *pcm);
  assert(pcm);
  unsigned seed = 1;
  for (int i = 0; i < count; i++) {
    seed = seed * 1103515245u + 12345u;
    pcm[i] = ((float)(seed >> 16 & 0x7fff) / 16384.f - 1.f) * .2f;
  }
  return pcm;
}

static void quiet(float *pcm, double from_s, double to_s, float level) {
  for (int i = (int)(from_s * RATE); i < (int)(to_s * RATE); i++)
    pcm[i] *= level;
}

static double cut_s(const float *pcm, int count) {
  return (double)speech_split(pcm, count, MAX) / RATE;
}

// Every sample goes to exactly one part, and each part fits the recognizer.
static int parts(const float *pcm, int count) {
  int n = 0;
  for (int at = 0, take; at < count; at += take, n++) {
    take = speech_split(pcm + at, count - at, MAX);
    assert(take > 0 && take <= MAX && take <= count - at);
    assert(at + take == count || take >= MAX - SPLIT_SEARCH);
    assert(at + take == count || count - at - take >= RATE);
  }
  return n;
}

int main(void) {
  float *pcm = noise(120 * RATE);

  // A clip that fits is never cut.
  assert(speech_split(pcm, 1, MAX) == 1);
  assert(speech_split(pcm, MAX, MAX) == MAX);

  // The sentence pause wins over a silent gap inside a word, and the cut is
  // inside it. The pause has room noise, the gap has none.
  quiet(pcm, 24.0, 24.6, .02f);
  quiet(pcm, 27.0, 27.08, 0);
  double cut = cut_s(pcm, 60 * RATE);
  assert(cut > 24.1 && cut < 24.5);

  // A quieter pause before the last 10 s is out of reach.
  quiet(pcm, 12.0, 13.0, 0);
  cut = cut_s(pcm, 60 * RATE);
  assert(cut > 24.1 && cut < 24.5);

  // Of two silent pauses the later one gives the longer part.
  quiet(pcm, 21.0, 21.5, 0);
  quiet(pcm, 28.0, 28.5, 0);
  cut = cut_s(pcm, 60 * RATE);
  assert(cut > 28.1 && cut < 28.4);

  // Just over the limit, a pause at the very end would leave next to nothing
  // for the last part, so at least a second is kept for it.
  quiet(pcm, 29.5, 30.0, 0);
  assert(cut_s(pcm, 60 * RATE) > 29.5);
  assert(MAX + 1 - speech_split(pcm, MAX + 1, MAX) >= RATE);

  // Whole recordings with pauses, without any, and silent throughout.
  assert(parts(pcm, 120 * RATE) >= 4);
  free(pcm);
  pcm = noise(120 * RATE);
  for (int count = MAX - 1; count <= 120 * RATE; count += 7919)
    assert(parts(pcm, count) <= 6);
  quiet(pcm, 0, 120, 0);
  assert(parts(pcm, 120 * RATE) <= 6);
  free(pcm);

  puts("speech_split_test: ok");
  return 0;
}
