// Exercise the production parking code on host buffers, without a model or GPU.
// Dead stripping discards unrelated entry points and their Metal dependencies.
#include "../src/engine.c"
#include <assert.h>

enum { N = 2 * PAGE_IDS + 3 };
static uint8_t heads[2][N], pooled[(N + 3) / 4];
static uint32_t ids[N];
static uint16_t carry[8192];

void *stage_data(uint32_t handle) {
  return handle ? (void *)pooled : (void *)heads;
}

static parked *save_before(qwen4_engine *e, uint32_t branch, uint32_t end) {
  ids[N - 1] = branch;
  heads[1][N - 1] = (uint8_t)branch;
  point p = {.ids = ids, .len = N, .carry = carry};
  assert(!park(e, &p, NULL, 0, 0));
  assert(!preserve_pages(e, end, NULL));
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    if (e->parks[i].valid && e->parks[i].ids[N - 1] == branch)
      return &e->parks[i];
  abort();
}

static parked *save(qwen4_engine *e, uint32_t branch) {
  return save_before(e, branch, N);
}

static void test_deferred_pages(qwen4_engine *e) {
  // Reserve two complete pages, but a short request only needs to
  // displace the first. The last, incomplete page is always saved.
  parked *a = save_before(e, 6, PAGE_IDS);
  uint32_t count;
  uint64_t bytes = parked_total(e, NULL, NULL, &count);
  assert(count == 1 && a->host_pages == 1);
  assert(bytes == cache_bytes(e, N) + e->state_bytes);
  uint64_t page = cache_bytes(e, PAGE_IDS);
  memset(a->pages[1]->data, 0, page);
  heads[0][0] = 31;
  heads[1][N - 1] = 42;
  pooled[0] = 19;
  // A restore consuming this slot must ignore the unsaved page.
  assert(!preserve_pages(e, N, a) && a->host_pages == 1);
  assert(!cache_transfer(e, a, N, RESTORE, NULL));
  assert(heads[0][0] == 3 && heads[0][PAGE_IDS] == 3);
  assert(heads[1][N - 1] == 6 && pooled[0] == 7 && pooled[PAGE_IDS / 4] == 7);

  // A second parked entry can share the first page but cannot refer to
  // an unfilled allocation, even if its bytes happen to match.
  memcpy(a->pages[1]->data, a->pages[0]->data, page);
  parked *b = save_before(e, 7, 1);
  assert(a->pages[0] == b->pages[0] && a->pages[1] != b->pages[1]);
  assert(a->host_pages == 1 && b->host_pages == 1);
  assert(parked_total(e, NULL, NULL, &count) == 2 * bytes - page && count == 2);

  // Crossing the boundary by one position must preserve the whole page
  // for both branches, without saving the overwritten first page again.
  heads[0][0] = 33;
  assert(!preserve_pages(e, PAGE_IDS + 1, NULL));
  assert(a->host_pages == 2 && b->host_pages == 2);
  heads[1][PAGE_IDS] = 44;
  pooled[PAGE_IDS / 4] = 37;
  drop_parked(a);
  assert(!cache_transfer(e, b, N, RESTORE, NULL));
  assert(heads[0][0] == 3 && heads[1][PAGE_IDS] == 5);
  assert(heads[1][N - 1] == 7 && pooled[PAGE_IDS / 4] == 7);
  drop_parked(b);
  heads[1][N - 1] = 5;
}

static void test_mark_transfer(qwen4_engine *e) {
  snapshot *m = &e->marks[0];
  uint8_t initial = 87, *state = &initial;
  take_into(e, e->marks, MARKS, ids, PAGE_IDS + 1, 0, 0, carry, &state, 0);
  assert(m->valid);
  uint8_t *data = m->data;
  uint32_t n = m->len;
  ids[N - 1] = 1;
  point p = {.ids = ids, .len = N, .carry = carry};
  // A mark at the incoming branch point must remain resident.
  assert(!park(e, &p, NULL, 0, n));
  uint32_t count;
  assert(parked_total(e, NULL, NULL, &count) && count == 1);
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    if (e->parks[i].valid) {
      snapshot *saved = &e->parks[i].marks[0];
      assert(saved->valid && saved->data != data && *saved->data == initial);
      drop_parked(&e->parks[i]);
    }
  assert(m->valid && m->data == data);

  // A switch can transfer the same allocation in both directions. The
  // partial restore between them has to make an independent copy.
  parked *q = save(e, 1);
  snapshot *k = &q->marks[0];
  assert(k->data == data && k->valid && !m->valid && !m->data);
  assert(!unpark_to(e, q, n, 0));
  assert(m->valid && k->valid && m->data != data && k->data == data);
  *m->data = 21;
  assert(*k->data == initial);
  assert(!unpark_to(e, q, n, 1));
  assert(!k->data && m->valid && m->data == data);
  drop_parked(q);
  assert(*m->data == initial && m->len == n);
  release_snapshot(m);
}

static void test_prompts(qwen4_engine *e) {
  // One owned prompt, plus enough KV to keep a continuation. Use a
  // non-aligned length so the exact retry also needs its index tail.
  uint32_t n = N - 2;
  ids[N - 1] = 1;
  uint8_t rolling = 73, *state = &rolling;
  e->tail_parts[0] = (cache_part){.unit = 1};
  e->tail_part_count = 1;
  e->tail_bytes = 4;
  snapshot *s = &e->snapshots[0];
  take_into(e, s, 1, ids, n, 0, 29, carry, &state, 0);
  assert(s->valid && !s->has_logits);
  // Missing scores prevent only an exact sampled retry. A longer
  // request gets new scores when it prefills the rest of the prompt.
  assert(reusable_prompt(s, ids, n, 0));
  assert(!reusable_prompt(s, ids, n, 1));
  assert(reusable_prompt(s, ids, n + 1, 1));
  assert(!reusable_prompt(s, ids, n - 1, 1));
  s->logits = calloc(VOCAB_IDS, sizeof *s->logits);
  assert(s->logits);
  s->logits[0] = 17;
  s->has_logits = 1;
  assert(reusable_prompt(s, ids, n, 1));
  uint64_t continuation = cache_bytes(e, N) + e->state_bytes + e->tail_bytes;
  uint64_t retry = prompt_bytes(e, s);
  uint64_t full = continuation + retry;
  uint32_t count;

  e->options.park_bytes = full - 1;
  parked *q = save(e, 1);
  assert(!q->prompt.valid && q->bytes == continuation && s->valid);
  drop_parked(q);

  e->options.park_bytes = full;
  point p = {.ids = ids, .len = N, .carry = carry};
  assert(!park(e, &p, NULL, 0, n)); // s is still needed on the device
  assert(s->valid && parked_total(e, NULL, NULL, &count) == continuation);
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  heads[0][n - 1] = 11;
  q = save(e, 1);
  assert(q->bytes == full && q->prompt.valid && q->prompt.first == 29);
  assert(!s->valid && !s->data && !s->ids && !s->logits);
  assert(!reusable_prompt(s, ids, n, 0));
  assert(*q->prompt.data == rolling && *q->prompt.tail == 11);
  assert(q->prompt.logits[0] == 17);
  assert(parked_total(e, NULL, NULL, &count) == full && count == 1);

  // A branched retry must not lose its pinned prompt in order to fit
  // the outgoing conversation. The original suffix stays after restore.
  ids[N - 1] = 2;
  assert(!park(e, &p, q, 0, 0));
  assert(q->prompt.valid && parked_total(e, NULL, NULL, &count) == full);
  assert(count == 1);
  heads[0][n - 1] = 55;
  assert(!unpark_prompt(e, q, 0));
  assert(q->valid && !q->prompt.valid && q->bytes == continuation);
  assert(s->valid && s->len == n && s->first == 29 && s->has_logits);
  assert(s->logits[0] == 17 && heads[0][n - 1] == 11 && !s->tail);
  drop_parked(q);
  q = save(e, 1);
  assert(q->prompt.valid && !s->valid);

  // Adding a second conversation can evict just the prompt. It must
  // not evict the first continuation to keep that prompt.
  parked *b = save(e, 2);
  assert(!q->prompt.valid && q->valid && b->valid && q->bytes == continuation);
  assert(parked_total(e, NULL, NULL, &count) == 2 * continuation -
                                              2 * cache_bytes(e, PAGE_IDS));
  assert(count == 2);
  drop_parked(q);
  drop_parked(b);
  e->tail_part_count = 0;
  e->tail_bytes = 0;
  e->options.park_bytes = 1 << 20;
  memset(heads[0], 3, sizeof heads[0]);
}

int main(void) {
  qwen4_engine *e = calloc(1, sizeof *e);
  assert(e);
  e->options.park_count = MAX_PARKED;
  e->options.park_bytes = 1 << 20;
  e->state_bytes = 1;
  e->parts[0] = (cache_part){.heads = 2, .per = 1, .stride = N, .unit = 1};
  e->parts[1] = (cache_part){.handle = 1, .heads = 1, .per = 4,
                            .stride = sizeof pooled, .unit = 1};
  e->part_count = 2;
  memset(heads[0], 3, N);
  memset(heads[1], 5, N);
  memset(pooled, 7, sizeof pooled);
  test_prompts(e);
  test_mark_transfer(e);
  test_deferred_pages(e);
  parked *a = save(e, 1);
  // Identical tokens, divergent pooled index in the second page.
  pooled[PAGE_IDS / 4] = 9;
  parked *b = save(e, 2);
  assert(a->pages[0] == b->pages[0] && a->pages[1] != b->pages[1]);
  uint32_t count;
  uint64_t page = cache_bytes(e, PAGE_IDS);
  assert(parked_total(e, NULL, NULL, &count) == 2 * a->bytes - page && count == 2);
  assert(parked_total(e, a, NULL, &count) == b->bytes && count == 1);
  drop_parked(a);
  assert(b->pages[0]->refs == 1);
  // Neither a different token history nor a different head may alias.
  ids[0] = 42;
  parked *c = save(e, 3);
  assert(c->pages[0] != b->pages[0]);
  heads[1][0] = 99;
  parked *d = save(e, 4);
  assert(c->pages[0] != d->pages[0]);

  // Restore inside a page and inside the private tail without overwriting
  // the next row. Index storage rounds up to the next four-position group.
  for (uint32_t n = 1; n <= N; ++n) {
    if (n > 5 && n + 5 < N && (n + 2 < PAGE_IDS || n > PAGE_IDS + 2) &&
        n % 127)
      continue;
    memset(heads, 0, sizeof heads);
    memset(pooled, 0, sizeof pooled);
    assert(!cache_transfer(e, b, n, RESTORE, NULL));
    assert(heads[0][n - 1] == 3 && heads[1][0] == 5);
    assert(heads[1][n - 1] == (n == N ? 2 : 5));
    if (n < N)
      assert(!heads[0][n] && !heads[1][n]);
    assert(pooled[(n - 1) / 4] == ((n - 1) / 4 == PAGE_IDS / 4 ? 9 : 7));
    if ((n + 3) / 4 < sizeof pooled)
      assert(!pooled[(n + 3) / 4]);
  }
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  // Force repeated eviction of the initial owner under an exact byte cap.
  e->options.park_bytes = 2 * (cache_bytes(e, N) + 1) - 2 * page;
  for (uint32_t i = 1; i < 40; ++i) {
    save(e, i);
    uint64_t bytes = parked_total(e, NULL, NULL, &count);
    if (i > 1)
      assert(bytes == e->options.park_bytes && count == 2);
  }
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  // A partial restore keeps its original slot. A full exchange can use
  // the temporary slot even at the maximum configured conversation count.
  e->options.park_count = 1;
  parked *keep = save(e, 1);
  ids[N - 1] = 2;
  point p = {.ids = ids, .len = N, .carry = carry};
  assert(!park(e, &p, keep, 0, 0));
  assert(parked_total(e, NULL, NULL, &count) == keep->bytes && count == 1);
  assert(keep->valid && keep->pages[0]->refs == 1);
  e->options.park_count = MAX_PARKED;
  e->options.park_bytes = 1 << 20;
  for (uint32_t i = 2; i <= MAX_PARKED; ++i)
    save(e, i);
  ids[N - 1] = MAX_PARKED + 1;
  assert(!park(e, &p, keep, 1, 0));
  assert(keep->pages[0]->refs == MAX_PARKED + 1);
  drop_parked(keep);
  parked_total(e, NULL, NULL, &count);
  assert(count == MAX_PARKED);
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  free(e);
  puts("Shared page ownership, byte fallback, partial restores and eviction passed");
}
