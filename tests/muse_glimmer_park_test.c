// Synthetic BF16 buffers exercise modulo wrap, branch rejection and score restore.
#include "../src/muse_glimmer_park.h"
#include "../src/park_shed.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { CAP = 600, RING = 63, WIN = 32, VOCAB = 9 };
static uint16_t buffers[4][CAP], scores[VOCAB];
static uint32_t history[CAP];
static mg15_graph g;

static void *data(unsigned h) {
  assert(h < 4);
  return buffers[h];
}

static uint32_t ready = CAP; // positions the global caches have memory for
static int no_memory;

static int reserve(void *ctx, uint32_t end) {
  (void)ctx;
  if (no_memory)
    return -1;
  ready = end > ready ? end : ready;
  return 0;
}

static int copy(unsigned h, void *host, size_t bytes, int to_buffer) {
  assert(h >= 2 || bytes <= ready * sizeof **buffers);
  memcpy(to_buffer ? data(h) : host, to_buffer ? host : data(h), bytes);
  return 0;
}

static mg15_state install(uint32_t base, uint32_t count, uint32_t written) {
  for (uint32_t i = 0; i < count; ++i)
    history[i] = base + i;
  for (uint32_t i = 0; i < written; ++i) {
    for (unsigned h = 0; h < 4; ++h)
      buffers[h][h < 2 ? i : i % RING] = (uint16_t)(base + 1000 * h + i);
  }
  for (unsigned i = 0; i < VOCAB; ++i)
    scores[i] = (uint16_t)(base + i);
  return (mg15_state){.valid = count, .written = written, .history = history,
                      .saved_count = count, .saved_logits = scores, .saved_token = base};
}

static void verify(const mg15_state *s, uint32_t base) {
  for (uint32_t i = 0; i < s->valid; ++i) {
    assert(history[i] == base + i);
    for (unsigned h = 0; h < 4; ++h)
      if (h < 2 || i + RING >= s->written)
        assert(buffers[h][h < 2 ? i : i % RING] == base + 1000 * h + i);
  }
  if (s->saved_count) {
    assert(s->saved_token == base);
    for (unsigned i = 0; i < VOCAB; ++i)
      assert(scores[i] == base + i);
  }
}

int main(void) {
  g.capacity = CAP;
  g.cfg.layers = 2;
  g.cfg.head_dim = g.cfg.kv_heads = 1;
  g.cfg.sliding_window = WIN;
  g.cfg.is_sliding[1] = 1;
  g.cfg.vocab = VOCAB;
  g.layers[0] = (mg15_layer_handles){.kc = 0, .vc = 1, .slots = CAP};
  g.layers[1] = (mg15_layer_handles){.kc = 2, .vc = 3, .slots = RING};
  uint32_t a[CAP], b[CAP], c[CAP];
  for (uint32_t i = 0; i < CAP; ++i) {
    a[i] = 100 + i;
    b[i] = 200 + i;
    c[i] = 300 + i;
  }
  assert(!mg15_park_open(&g, copy, 0, 4096));
  assert(!mg15_park_open(&g, copy, 1, 0));
  mg15_state s = install(100, 300, 311);
  mg15_match m = mg15_park_select(NULL, &g, &s, a, 300);
  assert(m.exact && m.reused == 300 && !m.parked);
  // Oldest retained ring index is 248. Replay 279 rows at most when count=280.
  assert(mg15_park_select(NULL, &g, &s, a, 280).reused == 279);
  assert(!mg15_park_select(NULL, &g, &s, a, 279).reused);
  mg15_park *p = mg15_park_open(&g, copy, 1, 8192);
  assert(p && !mg15_park_select(p, &g, &s, b, 320).reused);
  uint64_t bytes = 300 * 4 + (300 + RING) * 4 + VOCAB * 2;
  assert(mg15_park_count(p) == 1 && mg15_park_bytes(p) == bytes);
  s = install(200, 320, 320);
  assert(!mg15_park_select(p, &g, &s, a, 279).reused);
  // A full miss parked B and evicted A. Recreate A, then alternate in one slot.
  s = install(100, 300, 311);
  m = mg15_park_select(p, &g, &s, b, 321);
  assert(m.parked && m.reused == 320 && !m.exact);
  verify(&s, 200);
  m = mg15_park_select(p, &g, &s, a, 300);
  assert(m.parked && m.exact && m.reused == 300 && s.written == 311);
  verify(&s, 100);
  assert(mg15_park_count(p) == 1 && mg15_park_bytes(p) <= 4096);
  mg15_park_close(p);

  p = mg15_park_open(&g, copy, 4, bytes - 1);
  assert(!mg15_park_select(p, &g, &s, c, 300).reused);
  assert(!mg15_park_count(p));
  mg15_park_close(p);

  // A detached payload still counts while we restore it.
  p = mg15_park_open(&g, copy, 2, bytes);
  assert(!mg15_park_select(p, &g, &s, c, 300).reused);
  s = install(300, 300, 300);
  m = mg15_park_select(p, &g, &s, a, 300);
  assert(m.parked && m.exact && !mg15_park_count(p));
  verify(&s, 100);
  mg15_park_close(p);

  p = mg15_park_open(&g, copy, 3, 12288);
  mg15_park_mark(p, &s, 0, NULL);
  assert(mg15_park_bytes(p) == bytes - VOCAB * 2);
  s = install(200, 400, 400);
  m = mg15_park_select(p, &g, &s, a, 301);
  assert(m.parked && !m.exact && m.reused == 300 && !s.saved_count);
  verify(&s, 100);
  s = install(300, 450, 450);
  m = mg15_park_select(p, &g, &s, a, 300);
  assert(m.parked && !m.exact && m.reused == 299);
  verify(&s, 100);
  mg15_park_close(p);
  // The shallow mark must yield its only slot to a deeper checkpoint.
  p = mg15_park_open(&g, copy, 1, 8192);
  s = install(100, 300, 300);
  mg15_park_mark(p, &s, 1, NULL);
  uint64_t small = mg15_park_bytes(p);
  s = install(100, 400, 400);
  mg15_park_mark(p, &s, 0, NULL);
  assert(small && mg15_park_count(p) == 1 && mg15_park_bytes(p) > small);
  s = install(200, 320, 320);
  mg15_park_mark(p, &s, 1, NULL);
  m = mg15_park_select(p, &g, &s, a, 401);
  assert(m.parked && m.reused == 400 && !m.exact);
  verify(&s, 100);
  mg15_park_close(p);

  // A chat older than the short mark survives eviction by bytes. The
  // second chat fits only after dropping the short checkpoint.
  p = mg15_park_open(&g, copy, 4, bytes * 2u);
  s = install(100, 300, 300);
  assert(!mg15_park_select(p, &g, &s, b, 300).reused);
  s = install(200, 300, 300);
  mg15_park_mark(p, &s, 1, NULL);
  assert(mg15_park_count(p) == 2);
  s = install(300, 300, 300);
  uint32_t another[1] = {999};
  assert(!mg15_park_select(p, &g, &s, another, 1).reused);
  assert(mg15_park_bytes(p) == bytes * 2u);
  s = install(200, 300, 300);
  m = mg15_park_select(p, &g, &s, a, 300);
  assert(m.parked && m.exact && m.reused == 300);
  verify(&s, 100);
  mg15_park_close(p);

  // The incoming prefix would pin enough bytes during the swap to lose
  // the outgoing chat, or a second chat that would otherwise survive.
  for (unsigned prior = 0; prior <= 1; ++prior) {
    p = mg15_park_open(&g, copy, 3, (prior + 1) * bytes);
    if (prior) {
      s = install(300, 300, 300);
      assert(!mg15_park_select(p, &g, &s, a, 301).reused);
    }
    s = install(100, 300, 300);
    mg15_park_mark(p, &s, 1, NULL);
    assert(mg15_park_count(p) == prior + 1);
    s = install(200, 300, 300);
    assert(!mg15_park_select(p, &g, &s, a, 301).reused);
    verify(&s, 200);
    assert(mg15_park_bytes(p) == (prior + 1) * bytes);
    s = install(400, 10, 10);
    m = mg15_park_select(p, &g, &s, b, 300);
    assert(m.parked && m.exact);
    verify(&s, 200);
    if (prior) {
      s = install(400, 10, 10);
      m = mg15_park_select(p, &g, &s, c, 300);
      assert(m.parked && m.exact);
      verify(&s, 300);
    }
    mg15_park_close(p);
  }

  // A saved chat may be longer than the live one: its memory comes before the
  // copy. Without it the request starts over and the live state is empty.
  g.reserve = reserve;
  for (no_memory = 0; no_memory <= 1; ++no_memory) {
    p = mg15_park_open(&g, copy, 3, 12288);
    s = install(100, 300, 300);
    assert(!mg15_park_select(p, &g, &s, b, 300).reused);
    s = install(200, 10, 10);
    ready = 10;
    m = mg15_park_select(p, &g, &s, a, 300);
    if (no_memory) {
      assert(!m.reused && !m.parked && !m.exact && !s.valid && !s.saved_count);
    } else {
      assert(m.parked && m.exact && ready == 300);
      verify(&s, 100);
    }
    mg15_park_close(p);
  }
  g.reserve = NULL;
  ready = CAP;

  // Pressure drops previous snapshots and blocks parking on a miss, but
  // live retries still work. Admission resumes as soon as pressure clears.
  p = mg15_park_open(&g, copy, 3, 12288);
  s = install(100, 300, 311);
  mg15_park_mark(p, &s, 0, NULL);
  s = install(200, 320, 320);
  assert(!mg15_park_select(p, &g, &s, c, 300).reused);
  assert(mg15_park_count(p) == 2);
  // A server warning (park_shed.h) drops the older snapshot, keeps admitting.
  uint64_t before = mg15_park_bytes(p), freed = 0;
  assert(mg15_park_shed(p, QD_SHED_WARN, &freed) >= 1 && mg15_park_count(p) <= 1 &&
         freed == before - mg15_park_bytes(p) && freed);
  mg15_park_pressure(p, 1);
  assert(!mg15_park_count(p) && !mg15_park_bytes(p));
  mg15_park_mark(p, &s, 0, NULL);
  assert(!mg15_park_select(p, &g, &s, a, 300).reused);
  assert(!mg15_park_count(p) && !mg15_park_bytes(p));
  m = mg15_park_select(p, &g, &s, b, 320);
  assert(m.exact && m.reused == 320 && !m.parked);
  verify(&s, 200);
  mg15_park_pressure(p, 0);
  mg15_park_mark(p, &s, 0, NULL);
  assert(mg15_park_count(p) == 1 && mg15_park_bytes(p));
  assert(mg15_park_shed(p, QD_SHED_CRITICAL, &freed) == 1 && !mg15_park_count(p) && freed);
  mg15_park_pressure(p, 0);
  mg15_park_close(p);
  assert(mg15_park_shed(NULL, QD_SHED_WARN, &freed) == 0 && !freed);
  puts("muse_glimmer_park_test: ok");
}
