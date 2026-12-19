// The S2 Pro model-specific mask is part of its sampling recipe.
// See fishaudio/fish-speech, inference.py, logits_to_probs at 0f8a12e8.
// It masks ranks whose inclusive cumulative probability exceeds top_p
// and always restores rank zero. This excludes the crossing rank unless
// it is the first. Apply temperature only after selecting these candidates.
#ifndef QUENCH_FISH_SAMPLING_H
#define QUENCH_FISH_SAMPLING_H
#include <math.h>
enum { S2_TOP_K = 30 };
static int s2_candidates(const float *x, int n, int retry, int top[S2_TOP_K]) {
  if (n <= 0)
    return -1;
  int k = 0;
  for (int i = 0; i < n; i++) {
    if (!isfinite(x[i]))
      return -1;
    int j = k;
    while (j && x[i] > x[top[j - 1]]) {
      if (j < S2_TOP_K)
        top[j] = top[j - 1];
      --j;
    }
    if (j < S2_TOP_K)
      top[j] = i;
    if (k < S2_TOP_K)
      k++;
  }
  float best = x[top[0]];
  double total = 0;
  for (int i = 0; i < n; i++)
    total += exp(x[i] - best);
  const double limit = total * (retry ? .9 : .7);
  double cumulative = 1;
  for (int rank = 1; rank < k; rank++) {
    cumulative += exp(x[top[rank]] - best);
    if (cumulative > limit)
      return rank;
  }
  return k;
}

#endif
