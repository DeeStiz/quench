// Pure-CPU unit test for src/copy_draft.h O(1) exact-gram suffix copy drafter.
#include "../src/copy_draft.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t brute_propose(uint32_t gram, uint32_t max_limit,
                              const uint32_t *h, uint32_t n, uint32_t room,
                              uint32_t *out) {
  if (!gram || n <= gram || room < 2u)
    return 0;
  uint32_t limit = max_limit < room - 1u ? max_limit : room - 1u;
  for (uint32_t j = n - 1u; j >= gram; --j) {
    if (h[j - 1u] != h[n - 1u] ||
        memcmp(h + j - gram, h + n - gram, gram * sizeof *h))
      continue;
    if (limit > n - j)
      limit = n - j;
    memcpy(out, h + j, limit * sizeof *h);
    return limit;
  }
  return 0;
}

int main(void) {
  qd_copier c = {.gram = 8, .limit = 7};
  uint32_t out[16] = {0}, ref[16] = {0};

  // 1. Exact newest full-gram match picks the latest occurrence, not the older one.
  uint32_t h1[40] = {
      1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103, 104, 105, 106, 107,
      1, 2, 3, 4, 5, 6, 7, 8, 200, 201, 202, 203, 204, 205, 206, 207,
      1, 2, 3, 4, 5, 6, 7, 8};
  uint32_t n = qd_copy_propose(&c, h1, 40, 16, out);
  assert(n == 7);
  for (uint32_t i = 0; i < 7; ++i)
    assert(out[i] == 200u + i);

  // 2. Partial suffix (5 of 8 tokens) must NOT match: prevents false drafts on
  // repetitive templates ("record XXXX value YYYY").
  uint32_t h2[32] = {
      9,  9,  9, 10, 11, 12, 13, 14, 300, 301, 302, 303, 304, 305, 306, 307,
      88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 10, 11, 12, 13, 14};
  assert(qd_copy_propose(&c, h2, 32, 16, out) == 0);

  // 3. History reset detection: brand-new unrelated history clears stale index.
  uint32_t h3[24] = {
      50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
      62, 63, 64, 65, 66, 67, 68, 1, 2, 3, 4, 5};
  assert(qd_copy_propose(&c, h3, 24, 16, out) == 0);

  // 4. Small gram (gram=2) exact matching.
  qd_copier c2 = {.gram = 2, .limit = 4};
  uint32_t h4[10] = {7, 8, 99, 98, 97, 96, 1, 2, 7, 8};
  n = qd_copy_propose(&c2, h4, 10, 10, out);
  assert(n == 4 && out[0] == 99 && out[1] == 98 && out[2] == 97 && out[3] == 96);
  qd_copy_free(&c2);

  // Only full blocks use the optional two-hit rule. A short match still
  // resets the streak, and pausing uses the existing serializable state.
  qd_copier cost = {0};
  qd_copy_observe_cost(&cost, 7, 1, 0);
  assert(!cost.misses);
  qd_copy_observe_cost(&cost, 7, 1, 1);
  assert(cost.misses == 1);
  qd_copy_observe_cost(&cost, 3, 1, 1);
  assert(!cost.misses);
  qd_copy_observe_cost(&cost, 7, 1, 1);
  qd_copy_observe_cost(&cost, 7, 0, 1);
  assert(!cost.misses && cost.pause == QD_COPY_PAUSE);

  // 5. Miss backoff pauses for QD_COPY_PAUSE steps after QD_COPY_MISSES misses.
  qd_copy_observe(&c, 4, 0);
  qd_copy_observe(&c, 4, 0);
  assert(c.pause == QD_COPY_PAUSE);
  for (uint32_t k = 0; k < QD_COPY_PAUSE; ++k)
    assert(qd_copy_propose(&c, h1, 40, 16, out) == 0);
  assert(qd_copy_propose(&c, h1, 40, 16, out) == 7);

  // 6. Long-context incremental indexing (65,536 tokens) runs in O(1) per step.
  uint32_t cap = 65536;
  uint32_t *big = malloc((size_t)cap * sizeof *big);
  assert(big != NULL);
  for (uint32_t i = 0; i < cap; ++i)
    big[i] = i * 2654435761u;
  for (uint32_t k = 0; k < 8; ++k)
    big[cap - 8 + k] = big[10000 + k];
  n = qd_copy_propose(&c, big, cap, 10, out);
  assert(n == 7);
  for (uint32_t k = 0; k < 7; ++k)
    assert(out[k] == big[10008 + k]);
  free(big);

  // 7. Exact equivalence to brute-force linear scan on repetitive structured
  // text (including shared suffixes and incremental step-by-step appends).
  qd_copier c3 = {.gram = 8, .limit = 7};
  uint32_t rep[512];
  uint32_t len = 0;
  for (uint32_t r = 0; r < 32; ++r) {
    rep[len++] = 1000;
    rep[len++] = 1001;
    rep[len++] = 1002;
    rep[len++] = r % 6u;
    rep[len++] = 2000;
    rep[len++] = 2001;
    rep[len++] = 2002;
    rep[len++] = 2003;
    rep[len++] = 3000 + (r % 6u);
    rep[len++] = 3001;
    rep[len++] = 3002;
    rep[len++] = 3003;
    rep[len++] = 3004;
    rep[len++] = 3005;
    rep[len++] = 3006;
    rep[len++] = 3007;
  }
  for (uint32_t i = 9; i <= len; ++i) {
    uint32_t got_n = qd_copy_propose(&c3, rep, i, 16, out);
    uint32_t ref_n = brute_propose(8, 7, rep, i, 16, ref);
    assert(got_n == ref_n);
    if (got_n)
      assert(!memcmp(out, ref, got_n * sizeof *out));
  }
  // No duplicate positions inside any bucket.
  uint32_t b = qd_copy_hash(rep + len - 8, 8);
  const int32_t *sl = c3.buckets + (size_t)b * QD_COPY_WAYS;
  for (uint32_t i = 0; i < QD_COPY_WAYS; ++i)
    for (uint32_t j = i + 1; j < QD_COPY_WAYS; ++j)
      assert(sl[i] == -1 || sl[i] != sl[j]);
  qd_copy_free(&c3);

  // 8. Prompt-only prefix search matches prompt text but ignores generated self-repeats.
  qd_copier c4 = {.gram = 4, .limit = 8};
  uint32_t h5[24] = {
      10, 11, 12, 13, 50, 51, 52, 53, // prompt (len 8)
      20, 21, 22, 23, 60, 61, 62, 63, // generated boilerplate #1
      20, 21, 22, 23,                 // generated boilerplate #2 (must NOT match)
      10, 11, 12, 13                  // matches prompt[0..4) -> 50,51,52,53
  };
  assert(qd_copy_propose_prefix(&c4, h5, 20, 8, 16, out) == 0);
  n = qd_copy_propose_prefix(&c4, h5, 24, 8, 16, out);
  assert(n == 4 && out[0] == 50 && out[1] == 51 && out[2] == 52 && out[3] == 53);
  qd_copy_free(&c4);

  qd_copy_free(&c);
  puts("copy_draft_test: ok");
  return 0;
}
