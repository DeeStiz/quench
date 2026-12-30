// Exercise the production Qwen4 parking module (src/qwen4_park.c) on host
// buffers, without a model, GPU or dead-stripping workaround.
#include "../src/qwen4_park.h"
#include "../src/park_shed.h"

#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void rm_store(const char *root, const char *sub) {
  char path[512];
  snprintf(path, sizeof path, "%s/%s", root, sub);
  DIR *d = opendir(path);
  if (d) {
    struct dirent *e;
    while ((e = readdir(d))) {
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
        continue;
      char fp[768];
      snprintf(fp, sizeof fp, "%s/%s", path, e->d_name);
      unlink(fp);
    }
    closedir(d);
    rmdir(path);
  }
  rmdir(root);
}

enum { N = 2 * Q4_PAGE_IDS + 3 };
static uint8_t heads[2][N], pooled[(N + 3) / 4], rolling_buf[2];
static uint32_t ids[N];
enum { DEEP = 2 * Q4_MARK_EVERY };
static uint8_t deep[2][DEEP], index_bank[DEEP / 4];
static uint16_t carry[8192];

void *stage_data(uint32_t handle) {
  if (handle == 2)
    return &rolling_buf[0];
  if (handle == 3)
    return &rolling_buf[1];
  return handle ? (void *)pooled : (void *)heads;
}

// The heads come in pieces of one page, and only up to `ready` positions.
static uint32_t ready = N;
void *stage_span(uint32_t handle, size_t offset, size_t *bytes) {
  if (handle == 4 || handle == 5) {
    size_t size = handle == 4 ? sizeof deep : sizeof index_bank;
    if (offset >= size)
      return NULL;
    *bytes = Q4_PAGE_IDS - offset % Q4_PAGE_IDS;
    return (handle == 4 ? (uint8_t *)deep : index_bank) + offset;
  }
  if (handle) {
    *bytes = sizeof pooled - offset;
    return pooled + offset;
  }
  uint32_t at = offset % N, end = (at / Q4_PAGE_IDS + 1) * Q4_PAGE_IDS;
  if (at >= ready)
    return NULL;
  *bytes = (end < ready ? end : ready) - at;
  return (uint8_t *)heads + offset;
}

static int reserve(void *ctx, uint32_t end) {
  if (*(const int *)ctx)
    return -1;
  ready = end > ready ? end : ready;
  return 0;
}

static q4_parked *save_before(qwen4_park_state *e, uint32_t branch, uint32_t end) {
  ids[N - 1] = branch;
  heads[1][N - 1] = (uint8_t)branch;
  q4_point p = {.ids = ids, .len = N, .carry = carry};
  assert(!q4_park(e, &p, NULL, 0, 0));
  assert(!q4_preserve_pages(e, end, NULL));
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    if (e->parks[i].valid && e->parks[i].ids[N - 1] == branch)
      return &e->parks[i];
  abort();
}

static q4_parked *save(qwen4_park_state *e, uint32_t branch) {
  return save_before(e, branch, N);
}

static void test_deferred_pages(qwen4_park_state *e) {
  // Reserve two complete pages, but a short request only needs to
  // displace the first. The last, incomplete page is always saved.
  q4_parked *a = save_before(e, 6, Q4_PAGE_IDS);
  uint32_t count;
  uint64_t bytes = q4_parked_total(e, NULL, NULL, &count);
  assert(count == 1 && a->host_pages == 1);
  // Its second page is only on the device, so that memory has to stay.
  assert(q4_park_needs(e) == 2 * Q4_PAGE_IDS);
  assert(bytes == q4_cache_bytes(e, N) + e->state_bytes);
  uint64_t page = q4_cache_bytes(e, Q4_PAGE_IDS);
  memset(a->pages[1]->data, 0, page);
  heads[0][0] = 31;
  heads[1][N - 1] = 42;
  pooled[0] = 19;
  // A restore consuming this slot must ignore the unsaved page.
  assert(!q4_preserve_pages(e, N, a) && a->host_pages == 1);
  assert(!q4_cache_transfer(e, a, N, Q4_RESTORE, NULL));
  assert(heads[0][0] == 3 && heads[0][Q4_PAGE_IDS] == 3);
  assert(heads[1][N - 1] == 6 && pooled[0] == 7 && pooled[Q4_PAGE_IDS / 4] == 7);

  // A second parked entry can share the first page but cannot refer to
  // an unfilled allocation, even if its bytes happen to match.
  memcpy(a->pages[1]->data, a->pages[0]->data, page);
  q4_parked *b = save_before(e, 7, 1);
  assert(a->pages[0] == b->pages[0] && a->pages[1] != b->pages[1]);
  assert(a->host_pages == 1 && b->host_pages == 1);
  assert(q4_parked_total(e, NULL, NULL, &count) == 2 * bytes - page && count == 2);

  // Appending past the complete pages leaves both branches on the device.
  assert(!q4_preserve_range(e, Q4_PAGE_IDS, Q4_PAGE_IDS, NULL));
  assert(!q4_preserve_range(e, 2 * Q4_PAGE_IDS, N, NULL));
  assert(a->host_pages == 1 && b->host_pages == 1);
  assert(q4_park_needs(e) == 2 * Q4_PAGE_IDS);

  // A later write to the last row of the second page must preserve it
  // for both branches, without saving the overwritten first page again.
  heads[0][0] = 33;
  assert(!q4_preserve_range(e, 2 * Q4_PAGE_IDS - 1, N, NULL));
  assert(a->host_pages == 2 && b->host_pages == 2 && !q4_park_needs(e));
  heads[1][Q4_PAGE_IDS] = 44;
  pooled[Q4_PAGE_IDS / 4] = 37;
  q4_drop_parked(a);
  assert(!q4_cache_transfer(e, b, N, Q4_RESTORE, NULL));
  assert(heads[0][0] == 3 && heads[1][Q4_PAGE_IDS] == 5);
  assert(heads[1][N - 1] == 7 && pooled[Q4_PAGE_IDS / 4] == 7);
  q4_drop_parked(b);
  heads[1][N - 1] = 5;
}

// A resumed turn writes over pages that a parked conversation still has only
// on the device: up to its own length at once, and up to end while it decodes.
static void test_turn_restore(qwen4_park_state *e) {
  static uint8_t before[sizeof heads];
  memcpy(before, heads, sizeof heads);
  e->state_count = 1;
  e->state_sizes[0] = 1;
  e->state_handles[0][0] = 2;
  e->state_handles[1][0] = 3;
  uint32_t len = Q4_PAGE_IDS / 2, end = Q4_PAGE_IDS + 1;
  uint8_t *turn = malloc(q4_park_turn_bytes(e, len));
  assert(turn);
  memset(heads, 0xaa, sizeof heads);
  assert(!q4_park_turn_transfer(e, len, 0, turn, 1));
  memcpy(heads, before, sizeof heads);

  // A resident suffix write left both complete pages on the device.
  // Restoring a different turn must still protect the whole prefix.
  q4_parked *q = save_before(e, 8, 0);
  assert(!q4_preserve_range(e, 2 * Q4_PAGE_IDS, N, NULL));
  assert(!q->host_pages);
  ids[N - 1] = 10;
  e->live = ids;
  e->live_len = N;
  e->live_ok = 1;
  assert(!q4_park_turn_restore(e, len, end, 0, turn, 1));
  assert(!e->live_ok && !e->live_len);
  assert(heads[0][0] == 0xaa && heads[1][len - 1] == 0xaa && heads[0][len] == 3);
  assert(q->host_pages == 2);
  q4_parked *second = NULL;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    if (e->parks[i].valid && &e->parks[i] != q)
      second = &e->parks[i];
  assert(second && second->host_pages == 2 && second->ids[N - 1] == 10);
  memset(heads[0], 0xbb, end); // the rest of the reply
  memset(heads[1], 0xbb, end);
  assert(!q4_cache_transfer(e, second, N, Q4_RESTORE, NULL));
  assert(heads[0][0] == 3 && heads[1][end - 1] == 5);
  q4_drop_parked(second);
  assert(!q4_cache_transfer(e, q, N, Q4_RESTORE, NULL));
  before[2 * N - 1] = 8;
  assert(!memcmp(heads, before, sizeof heads));
  q4_drop_parked(q);
  e->live_len = Q4_PARK_MIN - 1;
  e->live_ok = 1;
  assert(!q4_park_turn_restore(e, len, end, 0, turn, 1));
  uint32_t count;
  assert(q4_parked_total(e, NULL, NULL, &count) && count == 1);
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);
  e->live = NULL;
  memcpy(heads, before, sizeof heads);
  free(turn);
  heads[1][N - 1] = 5;
  e->state_count = 0;
}

static void test_resume_schedule(void) {
  uint32_t grid = 2048, base = 2 * grid, end = base + grid;
  q4_snapshot s = {.len = base + 1661, .regular = 1};
  assert(q4_can_finish_chunk(&s, end, grid, 0));
  assert(!q4_can_finish_chunk(&s, end - 1, grid, 0));
  assert(!q4_can_finish_chunk(&s, end, grid, 1662));
  assert(!q4_can_finish_chunk(&s, end, 1024, 0));
  s.regular = 0;
  assert(!q4_can_finish_chunk(&s, end, grid, 0));
  s.regular = 1;
  s.len = base + 919; // 29 tiles, split reduction
  assert(!q4_can_finish_chunk(&s, end, grid, 0));
  s.len = base + 192;
  assert(!q4_can_finish_chunk(&s, end, grid, 0));
  s.len = end - 192;
  assert(!q4_can_finish_chunk(&s, end, grid, 0));
  s.len = 1024;
  assert(!q4_can_finish_chunk(&s, end, grid, 0));
}

static void test_mark_transfer(qwen4_park_state *e) {
  q4_snapshot *m = &e->marks[0];
  uint8_t initial = 87, *state = &initial;
  q4_take_into(e, e->marks, Q4_MARKS, ids, Q4_PAGE_IDS + 1, 0, 0, carry, &state, 0, 1);
  assert(m->valid && q4_schedule_matches(m, m->len, Q4_PAGE_IDS));
  assert(!q4_schedule_matches(m, N, Q4_PAGE_IDS));
  assert(q4_schedule_matches(m, N, 0));
  uint8_t *data = m->data;
  uint32_t n = m->len;
  ids[N - 1] = 1;
  uint8_t rolling = 42;
  q4_point p = {.ids = ids, .len = N, .carry = carry, .rolling = &rolling};
  // A mark at the incoming branch point must remain resident.
  assert(!q4_park(e, &p, NULL, 0, n));
  uint32_t count;
  assert(q4_parked_total(e, NULL, NULL, &count) && count == 1);
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    if (e->parks[i].valid) {
      q4_snapshot *saved = &e->parks[i].marks[0];
      assert(*e->parks[i].data == rolling);
      assert(saved->valid && saved->regular && saved->data != data && *saved->data == initial);
      q4_drop_parked(&e->parks[i]);
    }
  assert(m->valid && m->data == data);

  // A switch can transfer the same allocation in both directions. The
  // partial restore between them has to make an independent copy.
  q4_parked *q = save(e, 1);
  q4_snapshot *k = &q->marks[0];
  assert(k->data == data && k->valid && !m->valid && !m->data);
  assert(!q4_unpark_to(e, q, n, 0));
  assert(m->valid && m->regular && k->valid && m->data != data && k->data == data);
  *m->data = 21;
  assert(*k->data == initial);
  assert(!q4_unpark_to(e, q, n, 1));
  assert(!k->data && m->valid && m->regular && m->data == data);
  q4_snapshot aligned = {.len = Q4_PAGE_IDS};
  assert(!q4_schedule_matches(&aligned, N, Q4_PAGE_IDS));
  aligned.regular = 1;
  assert(q4_schedule_matches(&aligned, N, Q4_PAGE_IDS));
  q4_drop_parked(q);
  assert(*m->data == initial && m->len == n);
  q4_release_snapshot(m);
}

static void test_turn_prompt(qwen4_park_state *e) {
  // Decode crossed a pool boundary before pausing. The prompt's three
  // trailing index rows are absent from the paused decoder's device copy.
  uint32_t n = Q4_PAGE_IDS + 3;
  uint8_t rolling = 17, *state = &rolling;
  e->tail_parts[0] = (q4_cache_part){.unit = 1};
  e->tail_part_count = 1;
  e->tail_bytes = 4;
  memset(heads[0] + n - 3, 11, 3);
  q4_snapshot *s = &e->snapshots[0];
  q4_take_into(e, s, 1, ids, n, 1, 29, carry, &state, 0, 1);
  assert(s->valid);
  s->logits = calloc(Q4_VOCAB_IDS, sizeof *s->logits);
  assert(s->logits);
  s->logits[0] = 23;
  s->has_logits = 1;
  qd_turn_state *ts = qd_turn_state_new();
  assert(ts && !qd_turn_state_set_ids(ts, ids, n, ids + n, 9));
  ts->pos = n + 8;
  ts->reuse = 1;
  uint64_t cap = qd_turn_state_bytes(ts) + sizeof *s + q4_prompt_bytes(e, s);
  q4_pause_prompt(e, ts, cap - 1);
  assert(!ts->prompt.data && s->valid && !s->tail);
  q4_pause_prompt(e, ts, cap);
  assert(qd_turn_state_bytes(ts) == cap && !s->valid && !s->data);
  memset(heads[0] + n - 3, 99, 3);
  assert(q4_resume_prompt(e, ts));
  qd_turn_state_free(ts);
  assert(s->valid && s->len == n && s->regular && s->bank == 1 && !s->tail);
  assert(*s->data == 17 && s->first == 29 && s->has_logits && s->logits[0] == 23);
  assert(heads[0][n - 3] == 11 && heads[0][n - 2] == 11 && heads[0][n - 1] == 11);
  q4_release_snapshot(s);
  memset(heads[0] + n - 3, 3, 3);
  e->tail_part_count = 0;
  e->tail_bytes = 0;
}

static void test_prompts(qwen4_park_state *e) {
  // One owned prompt, plus enough KV to keep a continuation. Use a
  // non-aligned length so the exact retry also needs its index tail.
  uint32_t n = N - 2;
  ids[N - 1] = 1;
  uint8_t rolling = 73, *state = &rolling;
  e->tail_parts[0] = (q4_cache_part){.unit = 1};
  e->tail_part_count = 1;
  e->tail_bytes = 4;
  q4_snapshot *s = &e->snapshots[0];
  q4_take_into(e, s, 1, ids, n, 0, 29, carry, &state, 0, 0);
  assert(s->valid && !s->has_logits);
  // Missing scores prevent only an exact sampled retry. A longer
  // request gets new scores when it prefills the rest of the prompt.
  assert(q4_reusable_prompt(s, ids, n, 0));
  assert(!q4_reusable_prompt(s, ids, n, 1));
  assert(q4_reusable_prompt(s, ids, n + 1, 1));
  assert(!q4_reusable_prompt(s, ids, n - 1, 1));
  s->logits = calloc(Q4_VOCAB_IDS, sizeof *s->logits);
  assert(s->logits);
  s->logits[0] = 17;
  s->has_logits = 1;
  assert(q4_reusable_prompt(s, ids, n, 1));
  uint64_t continuation = q4_cache_bytes(e, N) + e->state_bytes + e->tail_bytes;
  uint64_t retry = q4_prompt_bytes(e, s);
  uint64_t full = continuation + retry;
  uint32_t count;

  e->park_bytes = full - 1;
  q4_parked *q = save(e, 1);
  assert(!q->prompt.valid && q->bytes == continuation && s->valid);
  q4_drop_parked(q);

  e->park_bytes = full;
  q4_point p = {.ids = ids, .len = N, .carry = carry};
  assert(!q4_park(e, &p, NULL, 0, n)); // s is still needed on the device
  assert(s->valid && q4_parked_total(e, NULL, NULL, &count) == continuation);
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);
  heads[0][n - 1] = 11;
  q = save(e, 1);
  assert(q->bytes == full && q->prompt.valid && q->prompt.first == 29);
  assert(!s->valid && !s->data && !s->ids && !s->logits);
  assert(!q4_reusable_prompt(s, ids, n, 0));
  assert(*q->prompt.data == rolling && *q->prompt.tail == 11);
  assert(q->prompt.logits[0] == 17);
  assert(q4_parked_total(e, NULL, NULL, &count) == full && count == 1);

  // A branched retry must not lose its pinned prompt in order to fit
  // the outgoing conversation. The original suffix stays after restore.
  ids[N - 1] = 2;
  assert(!q4_park(e, &p, q, 0, 0));
  assert(q->prompt.valid && q4_parked_total(e, NULL, NULL, &count) == full);
  assert(count == 1);
  heads[0][n - 1] = 55;
  assert(!q4_unpark_prompt(e, q, 0));
  assert(q->valid && !q->prompt.valid && q->bytes == continuation);
  assert(s->valid && s->len == n && s->first == 29 && s->has_logits);
  assert(s->logits[0] == 17 && heads[0][n - 1] == 11 && !s->tail);
  q4_drop_parked(q);
  q = save(e, 1);
  assert(q->prompt.valid && !s->valid);

  // Adding a second conversation can evict just the prompt. It must
  // not evict the first continuation to keep that prompt.
  q4_parked *b = save(e, 2);
  assert(!q->prompt.valid && q->valid && b->valid && q->bytes == continuation);
  assert(q4_parked_total(e, NULL, NULL, &count) == 2 * continuation -
                                                   2 * q4_cache_bytes(e, Q4_PAGE_IDS));
  assert(count == 2);
  q4_drop_parked(q);
  q4_drop_parked(b);
  e->tail_part_count = 0;
  e->tail_bytes = 0;
  e->park_bytes = 1 << 20;
  memset(heads[0], 3, sizeof heads[0]);
}

// A cache that gave memory back gets it again before a longer conversation is
// restored, from a parked slot and from a saved turn. Without it both fail.
static void test_growing(qwen4_park_state *e) {
  static uint8_t before[sizeof heads];
  int no_memory = 0;
  q4_parked *q = save(e, 9);
  uint8_t *turn = malloc(q4_park_turn_bytes(e, N));
  assert(turn && !q4_park_turn_transfer(e, N, 0, turn, 1));
  memcpy(before, heads, sizeof heads);
  ready = Q4_PAGE_IDS;
  assert(q4_cache_transfer(e, q, N, Q4_RESTORE, NULL)); // nothing to grow it
  assert(q4_park_turn_transfer(e, N, 0, turn, 1));      // nothing to read
  e->reserve = reserve;
  e->reserve_ctx = &no_memory;
  for (int turns = 0; turns <= 1; ++turns) {
    memset(heads, 0, sizeof heads);
    ready = Q4_PAGE_IDS;
    no_memory = 1;
    assert(turns ? q4_park_turn_transfer(e, N, 0, turn, 0)
                 : q4_cache_transfer(e, q, N, Q4_RESTORE, NULL));
    no_memory = 0;
    assert(!(turns ? q4_park_turn_transfer(e, N, 0, turn, 0)
                   : q4_cache_transfer(e, q, N, Q4_RESTORE, NULL)));
    assert(ready == N && !memcmp(heads, before, sizeof heads));
  }
  e->reserve = NULL;
  free(turn);
  q4_drop_parked(q);
  heads[1][N - 1] = 5;
}

// The two increments have different sizes. Corrupt the requested one
// without relying on the directory order or filesystem timestamp resolution.
static void damage_increment(const char *root, uint64_t size) {
  char dir[512];
  snprintf(dir, sizeof dir, "%s/qwen4-v1", root);
  DIR *d = opendir(dir);
  assert(d);
  int count = 0;
  struct dirent *entry;
  while ((entry = readdir(d))) {
    if (!strstr(entry->d_name, ".qpk"))
      continue;
    char path[768];
    snprintf(path, sizeof path, "%s/%s", dir, entry->d_name);
    struct stat st;
    assert(!stat(path, &st));
    if ((uint64_t)st.st_size != size)
      continue;
    FILE *f = fopen(path, "r+b");
    assert(f && !fseek(f, -1, SEEK_END));
    int last = fgetc(f);
    assert(last != EOF && !fseek(f, -1, SEEK_END));
    assert(fputc(last ^ 1, f) != EOF && !fclose(f));
    ++count;
  }
  closedir(d);
  assert(count == 1);
}

static void test_increments(qwen4_park_state *e, const char *root, const uint8_t key[32]) {
  static uint32_t prompt[DEEP];
  for (uint32_t i = 0; i < DEEP; ++i)
    prompt[i] = 2000 + i;
  e->disk_tokens = DEEP;
  e->parts[0] = (q4_cache_part){.handle = 4, .heads = 2, .per = 1, .stride = DEEP, .unit = 1};
  e->parts[1] = (q4_cache_part){.handle = 5, .heads = 1, .per = 4, .unit = 1};
  e->tail_parts[0] = (q4_cache_part){.handle = 4, .unit = 1};
  e->park_bytes = 108000; // Each increment fits. A flat 16K snapshot would not.
  char err[160];
  uint32_t bank = 99;
  memset(deep[0], 3, DEEP);
  memset(deep[1], 5, DEEP);
  memset(index_bank, 7, sizeof index_bank);
  rolling_buf[0] = 0x51;
  carry[0] = 41;
  assert(!q4_park_disk_open(e, root, 1 << 20, key, err, sizeof err));
  assert(!q4_park_disk_save(e, prompt, Q4_MARK_EVERY - 1, 0, carry, 1));
  assert(q4_park_disk_save(e, prompt, Q4_MARK_EVERY, 0, carry, 1536));
  qp_stats first, both;
  qp_store_stats(e->disk.store, &first);
  // The first row in the next chunk completes the preceding MTP block.
  deep[1][Q4_MARK_EVERY - 1] = 55;
  index_bank[Q4_MARK_EVERY / 4 - 1] = 77;
  rolling_buf[1] = 0x62;
  carry[0] = 42;
  assert(q4_park_disk_save(e, prompt, DEEP, 1, carry, 1536));
  qp_store_stats(e->disk.store, &both);
  assert(first.entries == 1 && both.entries == 2);
  q4_park_disk_close(e);
  assert(!q4_park_disk_open(e, root, 1 << 20, key, err, sizeof err));
  memset(deep, 0, sizeof deep);
  memset(index_bank, 0, sizeof index_bank);
  memset(rolling_buf, 0, sizeof rolling_buf);
  prompt[Q4_MARK_EVERY]++;
  assert(q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry) == Q4_MARK_EVERY);
  assert(!bank && rolling_buf[0] == 0x51 && carry[0] == 41);
  assert(deep[1][Q4_MARK_EVERY - 1] == 5 && !deep[1][Q4_MARK_EVERY]);
  prompt[Q4_MARK_EVERY]--;
  assert(q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry) == DEEP);
  assert(bank == 1 && rolling_buf[1] == 0x62 && carry[0] == 42);
  assert(deep[0][0] == 3 && deep[0][DEEP - 1] == 3 && deep[1][DEEP - 1] == 5);
  assert(deep[1][Q4_MARK_EVERY - 1] == 55 && index_bank[Q4_MARK_EVERY / 4 - 1] == 77);
  assert(index_bank[0] == 7 && index_bank[DEEP / 4 - 1] == 7);

  // A bad second record must leave the first one's state and pending row intact.
  damage_increment(root, both.bytes - first.bytes);
  assert(q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry) == Q4_MARK_EVERY);
  assert(!bank && carry[0] == 41 && deep[1][Q4_MARK_EVERY - 1] == 5);
  assert(index_bank[Q4_MARK_EVERY / 4 - 1] == 7);
  assert(q4_park_disk_save(e, prompt, DEEP, 1, carry, 1536));
  damage_increment(root, first.bytes);
  deep[0][0] = 123;
  assert(!q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry));
  assert(deep[0][0] == 123);
  qp_stats st;
  qp_store_stats(e->disk.store, &st);
  assert(st.corruptions == 2 && st.entries == 1);
  q4_park_disk_close(e);

  // An orphaned later segment must never be restored. With a small
  // budget we can repair the first but must not evict it for the second.
  assert(!q4_park_disk_open(e, root, 180000, key, err, sizeof err));
  assert(!q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry));
  assert(q4_park_disk_save(e, prompt, Q4_MARK_EVERY, 0, carry, 1536));
  qp_store_stats(e->disk.store, &st);
  assert(st.entries == 1 && st.evictions == 1);
  assert(!q4_park_disk_save(e, prompt, DEEP, 1, carry, 1536));
  assert(q4_park_disk_resume(e, prompt, DEEP, 1536, &bank, carry) == Q4_MARK_EVERY);
}

int main(void) {
  test_resume_schedule();
  qwen4_park_state *e = calloc(1, sizeof *e);
  assert(e);
  e->park_count = Q4_MAX_PARKED;
  e->park_bytes = 1 << 20;
  e->state_bytes = 1;
  e->parts[0] = (q4_cache_part){.heads = 2, .per = 1, .stride = N, .unit = 1};
  e->parts[1] = (q4_cache_part){.handle = 1, .heads = 1, .per = 4,
                                .stride = sizeof pooled, .unit = 1};
  e->part_count = 2;
  memset(heads[0], 3, N);
  memset(heads[1], 5, N);
  memset(pooled, 7, sizeof pooled);
  test_turn_prompt(e);
  test_prompts(e);
  test_mark_transfer(e);
  test_deferred_pages(e);
  test_turn_restore(e);
  test_growing(e);
  q4_parked *a = save(e, 1);
  // Identical tokens, divergent pooled index in the second page.
  pooled[Q4_PAGE_IDS / 4] = 9;
  q4_parked *b = save(e, 2);
  assert(a->pages[0] == b->pages[0] && a->pages[1] != b->pages[1]);
  uint32_t count;
  uint64_t page = q4_cache_bytes(e, Q4_PAGE_IDS);
  assert(q4_parked_total(e, NULL, NULL, &count) == 2 * a->bytes - page && count == 2);
  assert(q4_parked_total(e, a, NULL, &count) == b->bytes && count == 1);
  q4_drop_parked(a);
  assert(b->pages[0]->refs == 1);
  // Neither a different token history nor a different head may alias.
  ids[0] = 42;
  q4_parked *c = save(e, 3);
  assert(c->pages[0] != b->pages[0]);
  heads[1][0] = 99;
  q4_parked *d = save(e, 4);
  assert(c->pages[0] != d->pages[0]);

  // Restore inside a page and inside the private tail without overwriting
  // the next row. Index storage rounds up to the next four-position group.
  for (uint32_t n = 1; n <= N; ++n) {
    if (n > 5 && n + 5 < N && (n + 2 < Q4_PAGE_IDS || n > Q4_PAGE_IDS + 2) &&
        n % 127)
      continue;
    memset(heads, 0, sizeof heads);
    memset(pooled, 0, sizeof pooled);
    assert(!q4_cache_transfer(e, b, n, Q4_RESTORE, NULL));
    assert(heads[0][n - 1] == 3 && heads[1][0] == 5);
    assert(heads[1][n - 1] == (n == N ? 2 : 5));
    if (n < N)
      assert(!heads[0][n] && !heads[1][n]);
    assert(pooled[(n - 1) / 4] == ((n - 1) / 4 == Q4_PAGE_IDS / 4 ? 9 : 7));
    if ((n + 3) / 4 < sizeof pooled)
      assert(!pooled[(n + 3) / 4]);
  }
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);
  // Force repeated eviction of the initial owner under an exact byte cap.
  e->park_bytes = 2 * (q4_cache_bytes(e, N) + 1) - 2 * page;
  for (uint32_t i = 1; i < 40; ++i) {
    save(e, i);
    uint64_t bytes = q4_parked_total(e, NULL, NULL, &count);
    if (i > 1)
      assert(bytes == e->park_bytes && count == 2);
  }
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);
  // A partial restore keeps its original slot. A full exchange can use
  // the temporary slot even at the maximum configured conversation count.
  e->park_count = 1;
  q4_parked *keep = save(e, 1);
  ids[N - 1] = 2;
  q4_point p = {.ids = ids, .len = N, .carry = carry};
  assert(!q4_park(e, &p, keep, 0, 0));
  assert(q4_parked_total(e, NULL, NULL, &count) == keep->bytes && count == 1);
  assert(keep->valid && keep->pages[0]->refs == 1);
  e->park_count = Q4_MAX_PARKED;
  e->park_bytes = 1 << 20;
  for (uint32_t i = 2; i <= Q4_MAX_PARKED; ++i)
    save(e, i);
  ids[N - 1] = Q4_MAX_PARKED + 1;
  assert(!q4_park(e, &p, keep, 1, 0));
  assert(keep->pages[0]->refs == Q4_MAX_PARKED + 1);
  q4_drop_parked(keep);
  q4_parked_total(e, NULL, NULL, &count);
  assert(count == Q4_MAX_PARKED);
  // Memory pressure (park_shed.h): a warning drops the least recent half of
  // these equal conversations; their shared first page stays for the rest.
  uint64_t newest = 0, before = q4_parked_total(e, NULL, NULL, &count), freed = 0;
  q4_cache_page *shared = NULL;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    if (e->parks[i].valid) {
      newest = e->parks[i].tick > newest ? e->parks[i].tick : newest;
      shared = e->parks[i].pages[0];
    }
  assert(shared && shared->refs == Q4_MAX_PARKED);
  uint32_t dropped = q4_park_shed(e, QD_SHED_WARN, &freed);
  uint64_t after = q4_parked_total(e, NULL, NULL, &count);
  assert(dropped == Q4_MAX_PARKED / 2 && count == Q4_MAX_PARKED - dropped);
  assert(freed == before - after && freed > 0 && shared->refs == count);
  int kept_newest = 0;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    kept_newest |= e->parks[i].valid && e->parks[i].tick == newest;
  assert(kept_newest);
  assert(q4_park_shed(e, QD_SHED_CRITICAL, &freed) == count && freed == after);
  q4_parked_total(e, NULL, NULL, &count);
  assert(!count && q4_park_shed(e, QD_SHED_CRITICAL, &freed) == 0 && !freed);
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);

  // Disk persistence: aligned cold prompt prefix round-trip with bank + carry
  // residual + flat cache parts (including partial page & tail rows).
  e->state_count = 1;
  e->state_sizes[0] = 1;
  e->state_handles[0][0] = 2;
  e->state_handles[1][0] = 3;
  e->state_bytes = 1;
  e->tail_parts[0] = (q4_cache_part){.unit = 1};
  e->tail_part_count = 1;
  e->tail_bytes = 4;
  e->park_bytes = 1 << 20;
  char tmpl[] = "/tmp/quench_q4_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("qwen4", "test", "bf16-plain-d0-b0-v0-m0-p0-sc0", 1, key);
  char derr[160] = "";
  assert(q4_park_disk_open(e, tmpl, 1 << 20, key, derr, sizeof derr) == 0);
  uint32_t len = 513; // non-multiple of 4 to exercise tail_copy
  for (uint32_t i = 0; i < len + 8; ++i)
    ids[i] = 1000 + i;
  rolling_buf[1] = 0x7a;
  carry[0] = 0x1234;
  carry[Q4_STREAMS - 1] = 0x5678;
  memset(heads[0], 0x33, len);
  memset(heads[1], 0x44, len);
  memset(pooled, 0x55, (len + 3) / 4);
  q4_park_disk_save(e, ids, len - 1, 1, carry, len);
  q4_park_disk_save(e, ids, len, 1, carry, len);
  q4_park_disk_close(e);

  rolling_buf[1] = 0;
  memset(carry, 0, sizeof carry);
  memset(heads, 0, sizeof heads);
  memset(pooled, 0, sizeof pooled);
  assert(q4_park_disk_open(e, tmpl, 1 << 20, key, derr, sizeof derr) == 0);
  uint32_t out_bank = 99;
  assert(q4_park_disk_resume(e, ids, len - 1, len, &out_bank, carry) == 0);
  assert(q4_park_disk_resume(e, ids, len + 4, len, &out_bank, carry) == len);
  assert(out_bank == 1 && rolling_buf[1] == 0x7a);
  assert(carry[0] == 0x1234 && carry[Q4_STREAMS - 1] == 0x5678);
  assert(heads[0][len - 1] == 0x33 && heads[1][len - 1] == 0x44);
  assert(pooled[(len - 1) / 4] == 0x55);
  uint8_t bad_key[32];
  qp_namespace_hash("qwen4", "test", "nvfp4-df-d0-b1-v0-m0-p0-sc0", 1, bad_key);
  memcpy(e->disk_key, bad_key, sizeof bad_key);
  assert(q4_park_disk_resume(e, ids, len + 4, len, &out_bank, carry) == 0);
  q4_park_disk_close(e);
  rm_store(tmpl, "qwen4-v1");
  test_increments(e, tmpl, key);
  q4_park_free(e);
  rm_store(tmpl, "qwen4-v1");

  free(e);
  puts("Shared page ownership, byte fallback, partial restores and eviction passed");
}
