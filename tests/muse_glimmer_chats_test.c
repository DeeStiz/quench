// Glimmer conversations on disk (mg15_park_save_chats): when one is saved, and
// what comes back into other buffers. Synthetic caches, no model and no GPU.
#include "../src/muse_glimmer_draft.h"
#include "../src/muse_glimmer_park.h"
#include "../src/park_shed.h"

#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CAP = 8192, RING = 63, WIN = 32, VOCAB = 9, D = RING + MGDF_BLOCK, COUNT = 14, PIECE = 1000 };
enum { ONE = 1700000, MANY = 40000000 }; // bytes for a single conversation here, and for all of them

static uint16_t kv[COUNT][D * MGDF_KV], scores[VOCAB];
static uint32_t history[CAP], a[CAP], b[CAP], branch[CAP], edited[CAP];
static mg15_graph g;
static mg15_draft draft;
static mg15_state live;
static mg15_prefix disk;
static mg15_park *p;
static char root[4096];

static int copy(unsigned h, void *host, size_t bytes, int to_buffer) {
  assert(h < COUNT && bytes <= sizeof kv[h]);
  memcpy(to_buffer ? (void *)kv[h] : host, to_buffer ? host : (void *)kv[h], bytes);
  return 0;
}

// In small pieces, as a cache that grows has them.
static void *span(unsigned h, size_t at, size_t *bytes) {
  assert(h < COUNT && at < sizeof kv[h]);
  *bytes = PIECE - at % PIECE;
  return (uint8_t *)kv[h] + at;
}

static int no_memory;
static int reserve(void *ctx, uint32_t end) {
  (void)ctx;
  return no_memory || end > g.capacity ? -1 : 0;
}

static uint32_t rows(unsigned h) { return h < 2 ? CAP : h < 4 ? RING : D; }
static uint32_t width(unsigned h) { return h < 4 ? 1 : MGDF_KV; }
static uint16_t value(unsigned h, uint32_t i, uint32_t id, uint32_t k) {
  return (uint16_t)(40503u * id + 7u * i + 1021u * h + k);
}

// The caches after reading ids[0..written), of which count still are valid.
static void install(const uint32_t *ids, uint32_t count, uint32_t written) {
  memset(kv, 0xff, sizeof kv);
  for (unsigned h = 0; h < COUNT; ++h)
    for (uint32_t i = written > rows(h) ? written - rows(h) : 0; i < written; ++i)
      for (uint32_t k = 0; k < width(h); ++k)
        kv[h][i % rows(h) * width(h) + k] = value(h, i, ids[i], k);
  memset(history, 0xff, sizeof history);
  memcpy(history, ids, count * sizeof *ids);
  live = (mg15_state){.valid = count, .written = written, .history = history,
                      .saved_count = count, .saved_logits = scores};
}

static void holds(const uint32_t *ids, uint32_t count, uint32_t written) {
  assert(live.valid == count && live.written == written);
  assert(!memcmp(history, ids, count * sizeof *ids));
  for (unsigned h = 0; h < COUNT; ++h)
    for (uint32_t i = written > rows(h) ? written - rows(h) : 0; i < count; ++i)
      for (uint32_t k = 0; k < width(h); ++k)
        assert(kv[h][i % rows(h) * width(h) + k] == value(h, i, ids[i], k));
}

// Another process: nothing is left in memory.
static void start(uint64_t ram, uint64_t ssd) {
  char error[256];
  memset(kv, 0xff, sizeof kv);
  memset(history, 0xff, sizeof history);
  live = (mg15_state){.history = history, .saved_logits = scores};
  assert(!mg15_prefix_open(&disk, root, ssd, error, sizeof error));
  memset(disk.chat_key, 7, sizeof disk.chat_key);
  assert((p = mg15_park_open(&g, copy, 8, ram)));
  mg15_park_save_chats(p, &disk, span);
  assert(mg15_park_saves(p));
}

static void stop(void) {
  mg15_park_close(p);
  mg15_prefix_close(&disk);
}

static uint32_t saved(void) {
  qp_stats s;
  qp_store_stats(disk.store, &s);
  return s.entries;
}

static int has(const uint32_t *ids, uint32_t count) {
  qp_record r;
  for (uint32_t at = 0; qp_store_next(disk.store, disk.chat_key, &at, &r);)
    if (r.id_count == count && !memcmp(r.ids, ids, count * sizeof *ids))
      return 1;
  return 0;
}

static mg15_match ask(const uint32_t *ids, uint32_t count) {
  return mg15_park_select(p, &g, &live, ids, count);
}

// Visit the record of `count` IDs: flip its last byte, or count all with -1.
static uint32_t files(int64_t count) {
  char path[4200];
  snprintf(path, sizeof path, "%s/glimmer-v1", root);
  DIR *d = opendir(path);
  uint32_t n = 0;
  for (struct dirent *e; d && (e = readdir(d));) {
    uint32_t ids;
    uint8_t last;
    struct stat st;
    if (!strstr(e->d_name, ".qpk"))
      continue;
    int fd = openat(dirfd(d), e->d_name, O_RDWR);
    assert(fd >= 0 && pread(fd, &ids, 4, 40) == 4 && !fstat(fd, &st));
    assert((st.st_mode & 0777) == 0600); // only this account may read it
    if (ids == count) {
      assert(pread(fd, &last, 1, st.st_size - 1) == 1);
      last ^= 1;
      assert(pwrite(fd, &last, 1, st.st_size - 1) == 1);
    }
    close(fd);
    n += count < 0 || ids == count;
  }
  if (d)
    closedir(d);
  return n;
}

static void clear(void) {
  char path[4200];
  snprintf(path, sizeof path, "%s/glimmer-v1", root);
  DIR *d = opendir(path);
  for (struct dirent *e; d && (e = readdir(d));)
    if (e->d_name[0] != '.')
      assert(!unlinkat(dirfd(d), e->d_name, 0));
  if (d)
    closedir(d);
  (void)rmdir(path);
}

// Without the option nothing is written: not with a disk cache for prompt
// prefixes, and not when the option is on but no cache is open.
static void test_off(void) {
  for (int on = 0; on < 2; ++on) {
    start(ONE, MANY);
    mg15_park_close(p);
    assert((p = mg15_park_open(&g, copy, 8, ONE)));
    if (on)
      mg15_park_save_chats(p, &(mg15_prefix){0}, span);
    assert(!mg15_park_saves(p));
    install(a, 3000, 3000);
    assert(!ask(b, 3000).reused);
    install(b, 3000, 3000);
    assert(!ask(a, 100).reused && mg15_park_count(p) == 1); // a made room for b
    install(a, 4000, 4000);
    mg15_park_pressure(p, 1);
    assert(!ask(b, 4000).reused);
    mg15_park_save_all(p, &live);
    assert(!saved());
    stop();
    assert(!files(-1));
    clear();
  }
}

// Room for one conversation: the older one goes to disk and comes back when a
// prompt continues it, however far its rings had been written.
static void test_evicted(void) {
  start(ONE, MANY);
  install(a, 3000, 3010);
  assert(!ask(b, 2500).reused && mg15_park_count(p) == 1 && !saved());
  install(b, 2500, 2500);
  assert(!ask(a, 100).reused && mg15_park_count(p) == 1);
  assert(saved() == 1 && has(a, 3000));
  install(b, 2600, 2600);
  mg15_match m = ask(a, 3500);
  assert(m.disk && !m.parked && !m.exact && m.reused == 3000 && m.shared == 3000);
  holds(a, 3000, 3010);
  assert(!live.saved_count);
  // b went to memory, and what it was before that to disk.
  assert(mg15_park_count(p) == 1 && saved() == 2 && has(b, 2500));
  m = ask(b, 2601);
  assert(m.parked && !m.disk && m.reused == 2600);
  holds(b, 2600, 2600);
  assert(!mg15_park_count(p) && saved() == 2); // a was on disk already
  // The whole prompt again: its last ID runs once more for the scores.
  install(b, 10, 10);
  m = ask(a, 3000);
  assert(m.disk && !m.exact && m.reused == 2999);
  // 2,975 shared positions need a row that the ring no longer has.
  install(b, 10, 10);
  assert(!ask(a, 2975).reused && ask(a, 2980).reused == 2979);
  stop();
  clear();
}

// Memory pressure frees host memory and loses no conversation. While it lasts,
// the live one goes straight to disk.
static void test_pressure(void) {
  start(MANY, MANY);
  install(a, 3000, 3000);
  assert(!ask(b, 3000).reused);
  install(b, 3000, 3000);
  assert(!ask(branch, 100).reused && mg15_park_count(p) == 2 && !saved());
  uint64_t freed;
  assert(mg15_park_shed(p, QD_SHED_WARN, &freed) == 1 && freed);
  assert(mg15_park_count(p) == 1 && saved() == 1 && has(a, 3000));
  assert(mg15_park_shed(p, QD_SHED_CRITICAL, &freed) == 1 && freed);
  assert(!mg15_park_count(p) && saved() == 2 && has(b, 3000));
  install(a, 3600, 3600);
  mg15_match m = ask(b, 3100);
  assert(m.disk && m.reused == 3000 && !mg15_park_count(p));
  holds(b, 3000, 3000);
  assert(saved() == 2 && has(a, 3600) && !has(a, 3000)); // it went on since
  stop();
  clear();
}

// The engine closes and opens again, as for another model or another start.
static void test_reopened(void) {
  for (int failed = 0; failed < 2; ++failed) {
    start(MANY, MANY);
    install(a, 3000, 3000);
    mg15_park_mark(p, &live, 0, NULL); // a prompt prefix, which isn't one
    assert(!ask(b, 3000).reused);
    install(b, 4000, 4005);
    mg15_park_save_all(p, failed ? NULL : &live);
    assert(!mg15_park_count(p));
    stop();
    assert(files(-1) == (failed ? 1u : 2u));
    start(MANY, MANY);
    mg15_match m = ask(b, 4100);
    assert(failed ? !m.reused : m.disk && m.reused == 4000);
    if (!failed)
      holds(b, 4000, 4005);
    m = ask(a, 3001);
    assert(m.disk && m.reused == 3000);
    holds(a, 3000, 3000);
    // Nothing new to save: no file is written again.
    install(a, 3000, 3000);
    mg15_park_save_all(p, &live);
    assert(saved() == (failed ? 1u : 2u));
    // Closing without saving leaves the files alone.
    stop();
    assert(files(-1) == (failed ? 1u : 2u));
    clear();
  }
}

// One file per conversation: its newest state. A branch that left it further
// back than it can rewind is another conversation.
static void test_states(void) {
  start(MANY, MANY);
  install(a, 3000, 3000);
  mg15_park_save_all(p, &live);
  install(a, 5000, 5000);
  mg15_park_save_all(p, &live);
  assert(saved() == 1 && has(a, 5000));
  install(branch, 4000, 4000); // as a up to 2,500
  mg15_park_save_all(p, &live);
  assert(saved() == 2 && has(a, 5000) && has(branch, 4000));
  install(edited, 5500, 5500); // the same up to its last 10 IDs
  mg15_park_save_all(p, &live);
  assert(saved() == 2 && has(edited, 5500) && has(branch, 4000));
  stop();
  clear();
}

// The next prompt lacks the reasoning of a long reply. The rings can't go back
// that far, so it starts over, and the conversation has two states. The newer one
// has to stay, whichever is saved first.
static void test_newer(void) {
  for (int live_first = 0; live_first < 2; ++live_first) {
    start(MANY, MANY);
    install(branch, 4000, 4000); // as a up to 2,500
    assert(!ask(a, 2510).reused);
    install(a, 2520, 2520);
    if (live_first) {
      mg15_park_save_all(p, &live);
    } else {
      assert(!ask(b, 3000).reused);
      install(b, 3000, 3000);
      assert(!ask(edited, 100).reused && mg15_park_count(p) == 3);
      assert(mg15_park_shed(p, QD_SHED_WARN, &(uint64_t){0}) == 2);
    }
    assert(saved() == 2 && has(branch, 4000) && has(a, 2520));
    stop();
    start(MANY, MANY);
    assert(ask(a, 2600).reused == 2520);
    holds(a, 2520, 2520);
    stop();
    clear();
  }
}

// Disk space for two conversations. The state that one replaces makes room for
// the new one, not the other conversation, even if that was used less recently.
static void test_replaced_first(void) {
  start(MANY, 2 * ONE);
  install(b, 3000, 3000);
  mg15_park_save_all(p, &live);
  install(a, 3000, 3000);
  mg15_park_save_all(p, &live);
  install(a, 3500, 3500);
  mg15_park_save_all(p, &live);
  assert(saved() == 2 && has(a, 3500) && has(b, 3000));
  install(branch, 4000, 4000); // another conversation: now b has to go
  mg15_park_save_all(p, &live);
  assert(saved() == 2 && has(a, 3500) && has(branch, 4000));
  stop();
  clear();
}

// Reading a file takes time too: short conversations and small gains aren't
// worth it.
static void test_short(void) {
  start(MANY, MANY);
  install(a, 2047, 2047);
  mg15_park_save_all(p, &live);
  assert(!saved());
  install(a, 2048, 2048);
  mg15_park_save_all(p, &live);
  assert(saved() == 1);
  install(a, 3100, 3100);
  mg15_park_save_all(p, &live);
  install(a, 1053, 1053);
  mg15_match m = ask(a, 4000);
  assert(!m.disk && m.reused == 1053); // 2,047 more than that are on disk
  install(a, 1052, 1052);
  m = ask(a, 4000);
  assert(m.disk && m.reused == 3100);
  // Nor is a file read for what memory has.
  install(b, 3000, 3000);
  assert(!ask(branch, 100).reused);
  install(branch, 100, 100);
  mg15_park_save_all(p, NULL);
  assert(has(b, 3000) && !mg15_park_count(p));
  install(b, 3000, 3000);
  assert(!ask(branch, 100).reused);
  install(branch, 100, 100);
  m = ask(b, 3001);
  assert(m.parked && !m.disk && m.reused == 3000);
  stop();
  clear();
}

// A damaged file is deleted, and the next best takes its place.
static void test_damaged(void) {
  start(MANY, MANY);
  install(a, 5000, 5000);
  mg15_park_save_all(p, &live);
  install(a, 3000, 3000);
  mg15_park_save_all(p, &live);
  assert(saved() == 2);
  stop();
  assert(files(5000) == 1);
  start(MANY, MANY);
  install(b, 2500, 2500);
  mg15_match m = ask(a, 6000);
  assert(m.disk && m.reused == 3000);
  holds(a, 3000, 3000);
  assert(saved() == 1 && files(-1) == 1 && mg15_park_count(p) == 1);
  // With none left the prompt starts over, and the live state is empty.
  stop();
  assert(files(3000) == 1);
  start(MANY, MANY);
  m = ask(a, 6000);
  assert(!m.disk && !m.reused && !m.exact && !live.valid && !saved() && !files(-1));
  stop();
  clear();
}

// Disk space for one: closing keeps the live conversation, and restoring one
// never deletes it to save another.
static void test_small_store(void) {
  start(MANY, ONE);
  install(a, 3000, 3000);
  assert(!ask(b, 100).reused);
  install(b, 3000, 3000);
  mg15_park_save_all(p, &live);
  assert(saved() == 1 && has(b, 3000) && !mg15_park_count(p));
  stop();
  start(1000, ONE); // no conversation fits in memory
  install(a, 3000, 3000);
  mg15_match m = ask(b, 3200);
  assert(m.disk && m.reused == 3000 && saved() == 1 && has(b, 3000));
  holds(b, 3000, 3000);
  // Too large for the store altogether.
  stop();
  start(1000, 100000);
  install(a, 3000, 3000);
  assert(!ask(b, 3200).reused && !saved());
  stop();
  clear();
}

// Another context size finds the conversations that fit in it. Without memory
// for the caches the prompt starts over, and the file stays for the next one.
static void test_capacity(void) {
  start(MANY, MANY);
  install(a, 5000, 5000);
  mg15_park_save_all(p, &live);
  stop();
  g.reserve = reserve;
  g.capacity = 4096;
  start(MANY, MANY);
  assert(!ask(a, 4096).reused && saved() == 1);
  stop();
  g.capacity = CAP;
  start(MANY, MANY);
  no_memory = 1;
  mg15_match m = ask(a, 6000);
  assert(!m.disk && !m.reused && !live.valid && saved() == 1);
  no_memory = 0;
  m = ask(a, 6000);
  assert(m.disk && m.reused == 5000);
  holds(a, 5000, 5000);
  stop();
  g.reserve = NULL;
  clear();
}

static uint32_t rnd(uint32_t n) { // 0 to n - 1, the same in every run
  static uint64_t x = 88172645463325252u;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return (uint32_t)((x >> 11) % n);
}

// The device reads ids[from..to).
static void process(const uint32_t *ids, uint32_t from, uint32_t to) {
  for (unsigned h = 0; h < 4; ++h)
    for (uint32_t i = from; i < to; ++i)
      kv[h][i % rows(h)] = value(h, i, ids[i], 0);
  memcpy(history + from, ids + from, (to - from) * sizeof *ids);
  live.valid = to;
  if (to > live.written)
    live.written = to;
}

// Random requests from seven conversations, some with a common beginning, with
// memory pressure, cancelled prompts and restarts. Every row that a prompt
// reuses must be its own, and with room on disk no conversation may be lost.
// What a cancelled prompt leaves may be: if another one begins like it, that
// one's file replaces it.
static void test_random(void) {
  static struct {
    uint32_t ids[CAP], count, written;
    int cancelled;
  } talks[7], *t;
  static uint32_t ids[CAP];
  const uint64_t ram[] = {1000, 60000, MANY}; // for none, for a few, for all
  g.draft = NULL;
  start(ram[1], MANY);
  for (int step = 0; step < 800; ++step) {
    uint32_t n, add = 1 + rnd(600), other = rnd(7);
    t = &talks[rnd(7)];
    if (t->count && rnd(40)) {
      // Goes on near its end: a reply comes back without its reasoning.
      uint32_t cut = rnd(4) ? rnd(40) : rnd(500);
      n = t->count > cut ? t->count - cut : 0;
      memcpy(ids, t->ids, n * sizeof *ids);
    } else {
      n = rnd(talks[other].count / 2 + 1);
      memcpy(ids, talks[other].ids, n * sizeof *ids);
      t->count = t->written = 0;
      add = 1 + rnd(4000);
    }
    if (n + add + 400 > CAP) {
      t->count = 0;
      continue;
    }
    while (add--)
      ids[n++] = rnd(1u << 30);

    uint32_t own = 0; // what its last state offers, if the rings still have it
    while (own < t->count && own < n - 1 && t->ids[own] == ids[own])
      ++own;
    if (t->cancelled || own < 2048 || own - WIN + 1 + RING < t->written)
      own = 0;
    mg15_park_pressure(p, !rnd(25));
    mg15_match m = ask(ids, n);
    assert(m.reused < n && m.reused <= live.valid && m.reused + 2048 > own);
    assert(!memcmp(history, ids, m.reused * sizeof *ids));
    for (unsigned h = 0; h < 4; ++h)
      for (uint32_t i = h < 2 || m.reused < WIN ? 0 : m.reused - WIN + 1; i < m.reused; ++i)
        assert(kv[h][i % rows(h)] == value(h, i, ids[i], 0));

    live.valid = m.reused;
    if (!m.reused)
      live.written = 0;
    t->cancelled = 0;
    while (live.valid < n && !t->cancelled) {
      process(ids, live.valid, live.valid + 2048 < n ? live.valid + 2048 : n);
      t->cancelled = live.valid < n && !rnd(10);
    }
    if (!t->cancelled) { // a reply, and the rows of drafts past its end
      uint32_t reply = rnd(300), past = rnd(16);
      for (uint32_t i = 0; i < reply + past; ++i)
        ids[n + i] = rnd(1u << 30);
      process(ids, n, n + reply + past);
      live.valid = n + reply;
    }
    memcpy(t->ids, history, live.valid * sizeof *ids);
    t->count = live.valid;
    t->written = live.written;
    if (!rnd(30))
      mg15_park_shed(p, rnd(2) ? QD_SHED_WARN : QD_SHED_CRITICAL, &(uint64_t){0});
    if (!rnd(20)) {
      mg15_park_save_all(p, &live);
      stop();
      start(ram[rnd(3)], MANY);
    }
  }
  stop();
  clear();
  g.draft = &draft;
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
  g.draft = &draft;
  draft.slots = D;
  for (unsigned i = 0; i < MGDF_LAYERS; ++i)
    draft.layer[i] = (mgdf_layer){.kc = 4 + 2 * i, .vc = 5 + 2 * i};
  for (uint32_t i = 0; i < CAP; ++i) {
    a[i] = 10000 + i;
    b[i] = 30000 + i;
    branch[i] = i < 2500 ? a[i] : 50000 + i;
    edited[i] = i < 4990 ? a[i] : 70000 + i;
  }
  char dir[] = "build/glimmer-chats-XXXXXX";
  assert(mkdtemp(dir) && realpath(dir, root));
  test_off();
  test_evicted();
  test_pressure();
  test_reopened();
  test_states();
  test_newer();
  test_replaced_first();
  test_short();
  test_damaged();
  test_small_store();
  test_capacity();
  test_random();
  assert(!rmdir(root));
  puts("Glimmer conversations on disk: off by default, saved, restored and replaced as expected");
  return 0;
}
