// src/expert_store.c without a model: experts of three sizes in two files, with
// bytes that name them. Checks what the GPU would read after every load.
#include "../src/expert_store.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { LAYERS = 6, EXPERTS = 32, PARTS = 2, SIZES = 3 };
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                      \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

static char dir[] = "/tmp/quench-expert-store-XXXXXX";
static char names[2][64];
static const char *path[LAYERS * PARTS];
static uint64_t offset[LAYERS * EXPERTS * PARTS];
static uint8_t size[LAYERS * EXPERTS];
static qd_expert_files files = {.layers = LAYERS, .experts = EXPERTS, .parts = PARTS,
                                .sizes = SIZES, .path = path, .offset = offset, .size = size,
                                .bytes = {{700000, 3000}, {1100000, 3000}, {40000, 3000}}};

typedef struct {
  void *data[16];
  uint32_t buffers;
  uint8_t in[LAYERS][EXPERTS];
} host;

static uint8_t byte_of(uint32_t layer, uint32_t expert, uint32_t part, uint64_t i) {
  return (uint8_t)(layer * 41 + expert * 7 + part * 3 + i * 13 + (i >> 8));
}
static int make_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  host *h = context;
  CHECK(h->buffers < 16);
  *data = h->data[h->buffers] = calloc(1, bytes);
  *handle = h->buffers++;
  return *data ? 0 : -1;
}
static void placed(void *context, uint32_t layer, uint32_t expert, const uint64_t *at) {
  host *h = context;
  CHECK(h->in[layer][expert] == !at);
  h->in[layer][expert] = at != NULL;
}

static void write_files(void) {
  CHECK(mkdtemp(dir));
  FILE *f[2];
  uint64_t at[2] = {12345, 1}; // not on a page
  for (int i = 0; i < 2; ++i) {
    snprintf(names[i], sizeof names[i], "%s/%d", dir, i);
    CHECK((f[i] = fopen(names[i], "wb")) && !fseek(f[i], (long)at[i], SEEK_SET));
  }
  for (uint32_t l = 0; l < LAYERS; ++l)
    for (uint32_t p = 0; p < PARTS; ++p) {
      int file = l >= 3;
      path[l * PARTS + p] = names[file];
      for (uint32_t e = 0; e < EXPERTS; ++e) {
        uint32_t cell = l * EXPERTS + e;
        size[cell] = (uint8_t)(e % 7 == 3 ? 2 : (e + l) % 2);
        offset[cell * PARTS + p] = at[file];
        for (uint64_t i = 0; i < files.bytes[size[cell]][p]; ++i, ++at[file])
          putc(byte_of(l, e, p, i), f[file]);
      }
    }
  CHECK(!fclose(f[0]) && !fclose(f[1]));
}

static void check_loaded(const qd_expert_store *s, const host *h, uint32_t layer,
                         const uint32_t *ids, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i)
    for (uint32_t p = 0; p < PARTS; ++p) {
      CHECK(h->in[layer][ids[i]]);
      const uint8_t *got = (const uint8_t *)h->data[qd_expert_store_buffer(s, layer, p)] +
                           qd_expert_store_at(s, layer, ids[i], p);
      uint64_t n = files.bytes[size[layer * EXPERTS + ids[i]]][p];
      for (uint64_t b = 0; b < n; b += b + 200 < n ? 97 : 1)
        CHECK(got[b] == byte_of(layer, ids[i], p, b));
    }
}
static void load(qd_expert_store *s, host *h, uint32_t layer, const uint32_t *ids, uint32_t count,
                 int prompt) {
  CHECK(!qd_expert_store_load(s, layer, ids, count, prompt) && !qd_expert_store_wait(s));
  check_loaded(s, h, layer, ids, count);
}
static uint64_t reads(const qd_expert_store *s) {
  qd_expert_stats t;
  qd_expert_store_stats(s, &t);
  return t.use[0].read + t.use[1].read;
}
static qd_expert_store *open_store(host *h, uint64_t budget) {
  char error[256] = "";
  memset(h, 0, sizeof *h);
  qd_expert_store *s = qd_expert_store_open(
      &files, budget, &(qd_expert_host){h, make_buffer, placed}, error, sizeof error);
  if (!s)
    fprintf(stderr, "%s\n", error);
  return s;
}
static void close_store(qd_expert_store *s, host *h) {
  qd_expert_store_close(s);
  for (uint32_t i = 0; i < h->buffers; ++i)
    free(h->data[i]);
}

// GGUF layers can pack a different number of bytes into each part. The two
// matrices still share the same slot number, even after replacing a full pool.
static void layer_lengths(void) {
  qd_expert_files mixed = files;
  uint8_t one[LAYERS * EXPERTS] = {0};
  uint64_t lengths[LAYERS * PARTS], total = 0;
  mixed.size = one;
  mixed.sizes = 1;
  mixed.bytes[0][0] = 40000;
  mixed.layer_bytes = lengths;
  for (uint32_t l = 0; l < LAYERS; ++l) {
    lengths[l * PARTS] = 40000 - l * 123;
    lengths[l * PARTS + 1] = 2000 + l * 200;
    total += (lengths[l * PARTS] + lengths[l * PARTS + 1]) * EXPERTS;
  }
  uint64_t least = qd_expert_store_least(&mixed);
  CHECK(least == 43000 * EXPERTS && qd_expert_store_all(&mixed) == total);
  char error[256];
  host h = {0};
  qd_expert_host callbacks = {&h, make_buffer, placed};
  ++lengths[0];
  CHECK(!qd_expert_store_open(&mixed, least, &callbacks, error, sizeof error) &&
        strstr(error, "invalid expert read length"));
  --lengths[0];
  qd_expert_store *s = qd_expert_store_open(&mixed, least, &callbacks, error, sizeof error);
  CHECK(s);
  uint32_t ids[EXPERTS];
  for (uint32_t e = 0; e < EXPERTS; ++e)
    ids[e] = EXPERTS - 1 - e;
  for (uint32_t l = 0; l < LAYERS; ++l) {
    CHECK(!qd_expert_store_load(s, l, ids, EXPERTS, 1) && !qd_expert_store_wait(s));
    for (uint32_t e = 0; e < EXPERTS; ++e) {
      uint64_t slot = qd_expert_store_at(s, l, e, 0) / mixed.bytes[0][0];
      CHECK(slot < EXPERTS && h.in[l][e]);
      for (uint32_t p = 0; p < PARTS; ++p) {
        uint64_t at = qd_expert_store_at(s, l, e, p), last = lengths[l * PARTS + p] - 1;
        CHECK(at == slot * mixed.bytes[0][p]);
        const uint8_t *data = h.data[qd_expert_store_buffer(s, l, p)];
        CHECK(data[at] == byte_of(l, e, p, 0));
        CHECK(data[at + last] == byte_of(l, e, p, last));
      }
    }
  }
  qd_expert_stats t;
  qd_expert_store_stats(s, &t);
  CHECK(t.bytes == least && t.use[1].read_bytes == total);
  close_store(s, &h);
}

int main(void) {
  write_files();
  layer_lengths();
  uint64_t least = qd_expert_store_least(&files), all = qd_expert_store_all(&files);
  uint32_t every[EXPERTS];
  for (uint32_t e = 0; e < EXPERTS; ++e)
    every[e] = e;
  host h;
  char error[256];
  CHECK(least < all / 2);
  CHECK(!qd_expert_store_open(&files, least - 1, &(qd_expert_host){&h, make_buffer, placed}, error,
                              sizeof error) &&
        strstr(error, "too little"));

  // The least memory still takes any chunk, and the budget holds.
  for (int half = 0; half < 2; ++half) {
    uint64_t budget = half ? all / 2 : least;
    qd_expert_store *s = open_store(&h, budget);
    CHECK(s);
    qd_expert_stats t;
    qd_expert_store_stats(s, &t);
    CHECK(t.bytes <= budget && t.bytes > budget * 9 / 10 && t.slots < t.experts);
    srand(7);
    for (int i = 0; i < 300; ++i) {
      uint32_t ids[80], count = i % 9 ? 1 + (uint32_t)rand() % 8 : 80;
      for (uint32_t j = 0; j < count; ++j)
        ids[j] = (uint32_t)rand() % EXPERTS;
      load(s, &h, (uint32_t)i % LAYERS, ids, count, count > 8);
    }
    close_store(s, &h);
  }

  // Everything fits: each expert is read once.
  qd_expert_store *s = open_store(&h, 2 * all);
  CHECK(s);
  for (int pass = 0; pass < 2; ++pass)
    for (uint32_t l = 0; l < LAYERS; ++l)
      load(s, &h, l, every, EXPERTS, 1);
  CHECK(reads(s) == LAYERS * EXPERTS);
  close_store(s, &h);

  // What replies use survives a prompt that needs every expert twice, except for
  // the layer's worth of room that the prompt has to take.
  s = open_store(&h, all * 3 / 4);
  CHECK(s);
  for (uint32_t l = 0; l < LAYERS; ++l) // fill the room
    load(s, &h, l, every, EXPERTS, 1);
  for (int pass = 0; pass < 3; ++pass)
    for (uint32_t l = 0; l < LAYERS; ++l)
      load(s, &h, l, (const uint32_t[]){1, 2, 4, 5}, 4, 0);
  uint64_t before = reads(s);
  for (int pass = 0; pass < 2; ++pass)
    for (uint32_t l = 0; l < LAYERS; ++l)
      load(s, &h, l, every, EXPERTS, 1);
  CHECK(reads(s) - before < LAYERS * EXPERTS); // not everything, twice over
  before = reads(s);
  for (uint32_t l = 0; l < LAYERS; ++l)
    load(s, &h, l, (const uint32_t[]){1, 2, 4, 5}, 4, 0);
  CHECK(reads(s) == before);

  // Reading ahead changes no byte, even for a layer that is then not asked for,
  // and spares the experts of the load before, which the GPU may be using.
  for (int k = 0; k < 3; ++k) {
    host g;
    qd_expert_store *a = open_store(&g, k == 0 ? least : k == 1 ? all / 2 : all);
    CHECK(a);
    for (int i = 0; i < 200; ++i) {
      uint32_t ids[80], l = (uint32_t)i % LAYERS, next = (l + (i % 11 ? 1 : 3)) % LAYERS;
      uint32_t count = i % 5 ? 80 : 6;
      for (uint32_t j = 0; j < count; ++j)
        ids[j] = (uint32_t)rand() % EXPERTS;
      load(a, &g, l, ids, count, i % 5 != 0);
      CHECK(!qd_expert_store_ahead(a, next));
      check_loaded(a, &g, l, ids, count);
    }
    CHECK(!qd_expert_store_wait(a));
    qd_expert_stats t;
    qd_expert_store_stats(a, &t);
    if (k == 2)
      CHECK(t.use[1].read + t.use[0].read == LAYERS * EXPERTS);
    CHECK(t.use[1].used > 0);
    CHECK(!qd_expert_store_ahead(a, 0)); // closing with reads under way
    close_store(a, &g);
  }

  // IDs that no expert has, and a file that ends too early.
  CHECK(qd_expert_store_load(s, 0, (const uint32_t[]){EXPERTS}, 1, 0) && errno == EINVAL);
  close_store(s, &h);
  s = open_store(&h, least);
  CHECK(s && !truncate(names[1], 100000));
  CHECK(!qd_expert_store_load(s, 5, every, EXPERTS, 0));
  CHECK(qd_expert_store_wait(s) && errno == EIO);
  for (uint32_t e = 0; e < EXPERTS; ++e)
    CHECK(!h.in[5][e]);
  load(s, &h, 1, every, EXPERTS, 0); // the other file still works
  close_store(s, &h);

  unlink(names[0]);
  unlink(names[1]);
  rmdir(dir);
  puts("expert store: ok");
  return 0;
}
