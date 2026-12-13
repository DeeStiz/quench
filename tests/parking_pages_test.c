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

static parked *save(qwen4_engine *e, uint32_t branch) {
  ids[N - 1] = branch;
  heads[1][N - 1] = (uint8_t)branch;
  point p = {.ids = ids, .len = N, .carry = carry};
  assert(!park(e, &p, NULL, 0));
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    if (e->parks[i].valid && e->parks[i].ids[N - 1] == branch)
      return &e->parks[i];
  abort();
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
  assert(!park(e, &p, keep, 0));
  assert(parked_total(e, NULL, NULL, &count) == keep->bytes && count == 1);
  assert(keep->valid && keep->pages[0]->refs == 1);
  e->options.park_count = MAX_PARKED;
  e->options.park_bytes = 1 << 20;
  for (uint32_t i = 2; i <= MAX_PARKED; ++i)
    save(e, i);
  ids[N - 1] = MAX_PARKED + 1;
  assert(!park(e, &p, keep, 1));
  assert(keep->pages[0]->refs == MAX_PARKED + 1);
  drop_parked(keep);
  parked_total(e, NULL, NULL, &count);
  assert(count == MAX_PARKED);
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  free(e);
  puts("Shared page ownership, byte fallback, partial restores and eviction passed");
}
