// src/bind_layout.c: which file bytes the weight binder maps (no GPU).
#include "../src/bind_layout.h"

#include <stdio.h>
#include <stdlib.h>

enum { PAGE = 16384 };
static int failures;

#define EXPECT(cond)                                                           \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// Records laid back to back from base; zero_copy as given.
static void lay(qd_bind_record *r, uint32_t n, uint64_t base, const uint64_t *bytes,
                const uint8_t *zero_copy) {
  for (uint32_t i = 0; i < n; ++i) {
    r[i] = (qd_bind_record){base, bytes[i], 0, zero_copy[i]};
    base += bytes[i];
  }
}

static uint64_t pages(const qd_bind_span *s, uint32_t n) {
  uint64_t total = 0;
  for (uint32_t i = 0; i < n; ++i)
    total += (s[i].start % PAGE + s[i].end - s[i].start + PAGE - 1) / PAGE * PAGE;
  return total;
}

static void aligned_only(void) {
  uint64_t bytes[] = {65536, 48, 65536, 16};
  uint8_t zc[] = {1, 1, 1, 1};
  qd_bind_record r[4];
  qd_bind_span whole[4], split[4];
  lay(r, 4, 4096, bytes, zc);
  uint32_t a = qd_bind_layout(r, 4, PAGE, QD_BIND_WHOLE_GROUP, whole);
  uint32_t b = qd_bind_layout(r, 4, PAGE, QD_BIND_SPLIT_COPIES, split);
  EXPECT(a == 1 && b == 1);
  EXPECT(whole[0].start == split[0].start && whole[0].end == split[0].end);
  EXPECT(split[0].start == 4096 && split[0].end == 4096 + 65536 + 48 + 65536 + 16);
  EXPECT(split[0].first == 0 && split[0].count == 4);
}

// A copy that holds whole pages splits the span; the two spans are exactly
// the in-place tensors around it.
static void large_hole_splits(void) {
  uint64_t bytes[] = {65536, 6, 65546, 65536};
  uint8_t zc[] = {1, 1, 0, 1};
  qd_bind_record r[4];
  qd_bind_span s[4];
  lay(r, 4, 0, bytes, zc);
  uint32_t n = qd_bind_layout(r, 4, PAGE, QD_BIND_SPLIT_COPIES, s);
  EXPECT(n == 2);
  EXPECT(s[0].start == 0 && s[0].end == 65542 && s[0].first == 0 && s[0].count == 2);
  EXPECT(s[1].start == 131088 && s[1].end == 131088 + 65536 && s[1].first == 3 &&
         s[1].count == 1);
  // The copied tensor shares only the edge pages with the spans.
  uint64_t dup = qd_bind_overlap(&r[2], &s[0], r, PAGE) + qd_bind_overlap(&r[2], &s[1], r, PAGE);
  EXPECT(dup == (81920 - 65542) + (131088 - 131072));
}

// A copy that frees no whole page is bridged: splitting would add a buffer
// and map the same pages.
static void small_hole_bridged(void) {
  uint64_t bytes[] = {65536, 6, 10, 65536};
  uint8_t zc[] = {1, 1, 0, 1};
  qd_bind_record r[4];
  qd_bind_span s[4];
  lay(r, 4, 0, bytes, zc);
  EXPECT(qd_bind_layout(r, 4, PAGE, QD_BIND_SPLIT_COPIES, s) == 1);
  EXPECT(s[0].start == 0 && s[0].end == 65536 + 6 + 10 + 65536 && s[0].count == 4);
  EXPECT(qd_bind_overlap(&r[2], &s[0], r, PAGE) == 10);
  // Wider than a page, but holding no page of its own, frees nothing either.
  uint64_t wide[] = {16000, 16700, 16000};
  uint8_t zc3[] = {1, 0, 1};
  lay(r, 3, 0, wide, zc3);
  EXPECT(qd_bind_layout(r, 3, PAGE, QD_BIND_SPLIT_COPIES, s) == 1);
}

// Copies at either end of a group are left out of its span.
static void copies_at_the_ends(void) {
  uint64_t bytes[] = {65546, 65536, 6, 65536};
  uint8_t zc[] = {0, 1, 1, 0};
  qd_bind_record r[4];
  qd_bind_span s[4], whole[4];
  lay(r, 4, 6, bytes, zc);
  EXPECT(qd_bind_layout(r, 4, PAGE, QD_BIND_SPLIT_COPIES, s) == 1);
  EXPECT(s[0].start == 6 + 65546 && s[0].end == 6 + 65546 + 65536 + 6);
  EXPECT(s[0].first == 1 && s[0].count == 2);
  EXPECT(qd_bind_layout(r, 4, PAGE, QD_BIND_WHOLE_GROUP, whole) == 1);
  EXPECT(whole[0].start == 6 && whole[0].end == 6 + 65546 + 65536 + 6 + 65536);
  // A group with nothing in place has no span.
  uint8_t none[] = {0, 0, 0, 0};
  lay(r, 4, 6, bytes, none);
  EXPECT(qd_bind_layout(r, 4, PAGE, QD_BIND_SPLIT_COPIES, s) == 0);
  EXPECT(qd_bind_layout(r, 4, PAGE, QD_BIND_WHOLE_GROUP, s) == 0);
}

// Alternating tensors: large copies split every time, small ones never.
static void alternating(void) {
  enum { N = 32 };
  qd_bind_record r[N];
  qd_bind_span s[N];
  uint64_t large[N], small[N];
  uint8_t zc[N];
  for (uint32_t i = 0; i < N; ++i) {
    zc[i] = i % 2 == 0;
    large[i] = zc[i] ? 65536 : 65552; // copies start aligned, so pass 16-byte steps
    small[i] = zc[i] ? 65536 : 32;
  }
  lay(r, N, 0, large, zc);
  EXPECT(qd_bind_layout(r, N, PAGE, QD_BIND_SPLIT_COPIES, s) == N / 2);
  for (uint32_t i = 0; i < N / 2; ++i)
    EXPECT(s[i].first == 2 * i && s[i].count == 1);
  lay(r, N, 0, small, zc);
  EXPECT(qd_bind_layout(r, N, PAGE, QD_BIND_SPLIT_COPIES, s) == 1);
  EXPECT(s[0].first == 0 && s[0].count == N - 1); // the last copy is trimmed
}

// Files and the 1 GiB limit bound groups as before.
static void groups(void) {
  qd_bind_record r[3] = {{0, 1024, 0, 1}, {1024, 1024, 1, 1}, {2048, 1024, 1, 1}};
  qd_bind_span s[3];
  EXPECT(qd_bind_layout(r, 3, PAGE, QD_BIND_SPLIT_COPIES, s) == 2);
  uint64_t big[] = {1ull << 29, 1ull << 29, 16};
  uint8_t zc[] = {1, 1, 1};
  lay(r, 3, 4096, big, zc);
  EXPECT(qd_bind_layout(r, 3, PAGE, QD_BIND_WHOLE_GROUP, s) == 2);
  EXPECT(s[0].count == 1 && s[1].first == 1);
  EXPECT(qd_bind_layout(r, 3, PAGE, QD_BIND_SPLIT_COPIES, s) == 2);
}

// Random layouts: every in-place tensor lies in exactly one span, each span
// lies inside the old whole-group span and starts and ends on in-place
// tensors, and the new layout never maps more pages.
static void random_layouts(void) {
  enum { N = 200 };
  qd_bind_record r[N];
  qd_bind_span s[N], w[N];
  uint64_t seed = 12345;
  for (int round = 0; round < 2000; ++round) {
    uint64_t offset = 0;
    uint32_t file = 0;
    for (uint32_t i = 0; i < N; ++i) {
      seed = seed * 6364136223846793005ull + 1442695040888963407ull;
      uint64_t x = seed >> 33;
      if (x % 41 == 0)
        ++file, offset = x % 5000;
      else if (x % 37 == 0)
        offset += 16 + x % 3000; // a gap: a new group
      uint64_t bytes = x % 7 == 0 ? 1 + x % 200000 : x % 3 == 0 ? 1 + x % 40 : 1 + x % 30000;
      r[i] = (qd_bind_record){offset, bytes, file, (uint8_t)(offset % 16 == 0 || x % 5 == 0)};
      offset += bytes;
    }
    uint32_t n = qd_bind_layout(r, N, PAGE, QD_BIND_SPLIT_COPIES, s);
    uint32_t m = qd_bind_layout(r, N, PAGE, QD_BIND_WHOLE_GROUP, w);
    EXPECT(pages(s, n) <= pages(w, m));
    uint32_t held = 0, zero_copy = 0;
    for (uint32_t i = 0; i < N; ++i)
      zero_copy += r[i].zero_copy;
    for (uint32_t k = 0, j = 0; k < n; ++k) {
      const qd_bind_span *x = &s[k];
      EXPECT(x->count && r[x->first].zero_copy && r[x->first + x->count - 1].zero_copy);
      EXPECT(x->start == r[x->first].offset);
      EXPECT(x->end == r[x->first + x->count - 1].offset + r[x->first + x->count - 1].bytes);
      for (uint32_t i = x->first; i < x->first + x->count; ++i)
        held += r[i].zero_copy;
      while (j < m && w[j].first + w[j].count <= x->first)
        ++j;
      EXPECT(j < m && w[j].first <= x->first &&
             x->first + x->count <= w[j].first + w[j].count);
      if (k)
        EXPECT(s[k - 1].first + s[k - 1].count <= x->first);
    }
    EXPECT(held == zero_copy);
  }
}

int main(void) {
  aligned_only();
  large_hole_splits();
  small_hole_bridged();
  copies_at_the_ends();
  alternating();
  groups();
  random_layouts();
  if (failures)
    return 1;
  puts("bind_layout_test: ok");
  return 0;
}
