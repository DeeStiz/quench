// Where to cut a mono 16 kHz recording for a recognizer that takes limited
// clips. A pause between sentences outlasts the gaps inside a word, so the cut
// goes in the middle of the quietest 300 ms near the limit.
#ifndef QUENCH_SPEECH_SPLIT_H
#define QUENCH_SPEECH_SPLIT_H
#include <math.h>

enum {
  SPLIT_BLOCK = 320,         // 20 ms
  SPLIT_PAUSE = 15,          // blocks in 300 ms
  SPLIT_SEARCH = 10 * 16000, // how far before the limit to look
  SPLIT_REST = 16000,        // least to leave for the next part
};

// How many of the count samples to take next: all of them if they fit in max,
// which must be over 11 s. Otherwise from max - 10 s to max.
static inline int speech_split(const float *pcm, int count, int max) {
  if (count <= max)
    return count;
  int start = max - SPLIT_SEARCH;
  int end = count - SPLIT_REST < max ? count - SPLIT_REST : max;
  int blocks = (end - start) / SPLIT_BLOCK, best = 0;
  float power[SPLIT_SEARCH / SPLIT_BLOCK], least = INFINITY;
  for (int i = 0; i < blocks; i++) {
    const float *x = pcm + start + i * SPLIT_BLOCK;
    power[i] = 0;
    for (int j = 0; j < SPLIT_BLOCK; j++)
      power[i] += x[j] * x[j];
  }
  for (int i = 0; i + SPLIT_PAUSE <= blocks; i++) {
    float sum = 0;
    for (int j = 0; j < SPLIT_PAUSE; j++)
      sum += power[i + j];
    if (sum <= least) {
      least = sum;
      best = i;
    }
  }
  return start + best * SPLIT_BLOCK + SPLIT_PAUSE * SPLIT_BLOCK / 2;
}

#endif
