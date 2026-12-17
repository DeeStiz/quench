// The graph scratch pool (src/scratch_pool.c) on a backend that only counts:
// rounding, reuse by size, save and restore, the limit, backend failures, the
// two per-adapter parameters, Nemotron-H's forward graph request sequence
// against totals worked out by hand, and random sequences against the three
// adapter copies the pool replaced.
#include "../src/scratch_pool.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Counting backend -------------------------------------------------------

typedef struct {
  int next;         // the next handle
  uint32_t fail_at; // refuse this call (counted from 1; 0: never)
  uint32_t calls;
  uint64_t bytes, last;
} backend;

static int count_buffer(void *context, uint64_t bytes) {
  backend *b = context;
  b->last = bytes;
  if (++b->calls == b->fail_at)
    return -1;
  b->bytes += bytes;
  return b->next++;
}

static char error[512];

// A request that must succeed.
static uint32_t take(qd_scratch_pool *s, uint64_t bytes) {
  error[0] = 0;
  uint32_t h = qd_scratch_alloc(s, bytes, error, sizeof error);
  assert(h && !error[0]);
  return h;
}

// A request that must fail with message and change nothing.
static void refuse(qd_scratch_pool *s, uint64_t bytes, const char *message) {
  uint64_t before = s->bytes;
  error[0] = 0;
  assert(!qd_scratch_alloc(s, bytes, error, sizeof error));
  assert(!strcmp(error, message) && s->bytes == before);
}

// ---- Rounding, reuse and cursors ----------------------------------------------

static void rounding_and_reuse(void) {
  backend b = {.next = 7};
  qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1};
  // Sizes round up to a multiple of 64 bytes, at least 64.
  static const struct {
    uint64_t ask, size;
  } cases[] = {{0, 64},   {1, 64},     {63, 64},    {64, 64},
               {65, 128}, {128, 128}, {129, 192}, {4097, 4160}};
  for (uint32_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
    assert(take(&s, cases[i].ask) == 7 + i); // handles in request order
    assert(b.last == cases[i].size && b.calls == i + 1);
  }
  assert(s.size_count == 4 && s.bytes == 4 * 64 + 2 * 128 + 192 + 4160);
  assert(s.bytes == b.bytes);

  // After a reset each size hands its buffers out again, oldest first,
  // whatever the order of the sizes, and creates nothing.
  qd_scratch_reset(&s);
  assert(take(&s, 100) == 11 && take(&s, 40) == 7 && take(&s, 64) == 8);
  assert(take(&s, 128) == 12 && take(&s, 5) == 9 && take(&s, 4100) == 14);
  assert(b.calls == 8 && s.bytes == b.bytes);
  // A size that runs out grows by one buffer.
  assert(take(&s, 127) == 15 && b.calls == 9 && b.last == 128);
  assert(s.size_count == 4 && s.bytes == b.bytes);

  // Save keeps what is taken so far; restore frees what came after it.
  qd_scratch_reset(&s);
  uint32_t keep = take(&s, 64); // 7
  qd_scratch_save(&s);
  for (int visit = 0; visit < 3; ++visit) {
    qd_scratch_restore(&s);
    assert(take(&s, 64) == 8 && take(&s, 64) == 9); // never the kept buffer
    assert(take(&s, 128) == 11);                    // a size untouched at the save
    // A size first seen after the save restores to its first buffer.
    assert(take(&s, 1000) == 16 && b.calls == 10 && b.last == 1024);
  }
  assert(keep == 7);
  // A later save replaces the earlier one.
  qd_scratch_save(&s);
  assert(take(&s, 64) == 10);
  qd_scratch_restore(&s);
  assert(take(&s, 64) == 10 && take(&s, 1000) == 17);
  qd_scratch_reset(&s);
  assert(take(&s, 64) == 7 && take(&s, 1000) == 16);
  // A reset also forgets the save.
  qd_scratch_restore(&s);
  assert(take(&s, 64) == 7);
  qd_scratch_free(&s);
  assert(!s.sizes && !s.size_count);
}

// More sizes than the first table (32) and more buffers than a first list (4).
static void growth(void) {
  backend b = {.next = 1};
  qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1};
  enum { SIZES = 100, EACH = 9 };
  for (uint32_t n = 0; n < EACH; ++n)
    for (uint32_t i = 0; i < SIZES; ++i)
      assert(take(&s, 64 * (i + 1)) == 1 + n * SIZES + i);
  assert(s.size_count == SIZES && b.calls == SIZES * EACH);
  assert(s.bytes == (uint64_t)EACH * 64 * SIZES * (SIZES + 1) / 2);
  qd_scratch_reset(&s);
  for (uint32_t i = SIZES; i-- > 0;)
    for (uint32_t n = 0; n < EACH; ++n)
      assert(take(&s, 64 * (i + 1)) == 1 + n * SIZES + i);
  assert(b.calls == SIZES * EACH);
  qd_scratch_free(&s);
}

// ---- Limit and failures -------------------------------------------------------

static void limit(void) {
  backend b = {.next = 1};
  qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1,
                       .limit = 256};
  for (uint32_t i = 0; i < 4; ++i)
    assert(take(&s, 64) == 1 + i); // the fourth lands exactly on the limit
  assert(s.bytes == 256);
  refuse(&s, 64, "scratch limit exceeded");
  refuse(&s, 1, "scratch limit exceeded");
  // A size that would not fit is not recorded, and the backend is not asked.
  refuse(&s, 4096, "scratch limit exceeded");
  assert(s.size_count == 1 && b.calls == 4);
  // With no room for an error the request still fails.
  assert(!qd_scratch_alloc(&s, 64, NULL, 0));
  // Buffers already created stay usable at the limit.
  qd_scratch_reset(&s);
  for (uint32_t i = 0; i < 4; ++i)
    assert(take(&s, 33) == 1 + i);
  refuse(&s, 64, "scratch limit exceeded");
  // The limit counts rounded bytes: 65 bytes are 128.
  s.limit = 256 + 127;
  refuse(&s, 65, "scratch limit exceeded");
  s.limit = 256 + 128;
  assert(take(&s, 65) == 5 && s.bytes == 384);
  // Limit 0: none.
  s.limit = 0;
  assert(take(&s, 1ull << 40) == 6 && s.bytes == 384 + (1ull << 40));
  qd_scratch_free(&s);
}

static void failures(void) {
  for (int create_first = 0; create_first < 2; ++create_first) {
    backend b = {.next = 1, .fail_at = 1};
    qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1,
                         .create_first = create_first};
    refuse(&s, 200, "cannot allocate scratch buffer");
    // Recording the size first leaves it behind, empty; asking the backend
    // first leaves nothing.
    assert(s.size_count == (create_first ? 0u : 1u));
    assert(create_first || (s.sizes[0].size == 256 && !s.sizes[0].count));
    assert(take(&s, 200) == 1 && take(&s, 200) == 2);
    assert(s.size_count == 1 && s.bytes == 512 && b.calls == 3);
    b.fail_at = 4; // a size that already has buffers
    refuse(&s, 200, "cannot allocate scratch buffer");
    assert(take(&s, 200) == 3 && s.bytes == 768);
    qd_scratch_reset(&s);
    assert(take(&s, 200) == 1 && take(&s, 200) == 2 && take(&s, 200) == 3);
    qd_scratch_free(&s);
  }

  // Handle 0: a failure for Nemotron-H and Qwen3.5, a buffer for Inkling-2.
  backend b = {0};
  qd_scratch_pool strict = {.create = count_buffer, .context = &b, .lowest_handle = 1};
  refuse(&strict, 64, "cannot allocate scratch buffer");
  assert(take(&strict, 64) == 1 && strict.bytes == 64);
  qd_scratch_free(&strict);
  b = (backend){0};
  qd_scratch_pool lax = {.create = count_buffer, .context = &b, .create_first = 1};
  error[0] = 0;
  assert(!qd_scratch_alloc(&lax, 64, error, sizeof error) && !error[0]);
  assert(lax.bytes == 64 && lax.sizes[0].count == 1 && !lax.sizes[0].handles[0]);
  assert(take(&lax, 64) == 1 && lax.bytes == 128);
  b.fail_at = b.calls + 1;
  refuse(&lax, 64, "cannot allocate scratch buffer");
  qd_scratch_free(&lax);
}

// ---- Nemotron-H's build_forward -------------------------------------------------

// Lightning 30B-A3B: hidden, MoE and shared expert widths, experts, top-k,
// Mamba d_inner, conv_dim and in_proj rows, attention Q and KV widths, heads,
// and the 52 layer kinds (Mamba, attention '*', MoE 'E').
enum { H = 2688, I = 1856, SI = 3712, E = 128, K = 6, DI = 4096, CD = 6144,
       IP = 10304, Q = 4096, KV = 256, HEADS = 32 };
static const char kinds[] = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

static uint32_t trace[512], traced;

static int ask(qd_scratch_pool *s, uint64_t bytes) {
  uint32_t h = qd_scratch_alloc(s, bytes, error, sizeof error);
  if (h && traced < sizeof trace / sizeof *trace)
    trace[traced++] = h;
  return h ? 0 : -1;
}

// The scratch requests of nh_graph_forward in src/nemotron_h_graph.c, in its
// order, with a BF16 KV cache. emit_q4 outputs are named by their projection.
// tests/graph_scratch_test.c holds the builder itself to the totals below.
static int nemotron_forward(qd_scratch_pool *s, uint32_t start, uint32_t rows,
                            int logits) {
  uint64_t R = rows, P = rows <= 8 ? rows : (rows + 31u) & ~31u;
  traced = 0;
  error[0] = 0;
  qd_scratch_reset(s);
  if (ask(s, P * H * 2) || ask(s, P * H * 2) || ask(s, P * H * 2) ||
      ask(s, P * H * 2)) // xa, xb, ha, hb
    return -1;
  qd_scratch_save(s);
  for (const char *k = kinds; *k; ++k) {
    qd_scratch_restore(s);
    if (*k == 'M') {
      if (ask(s, P * IP * 2) || ask(s, R * CD * 2) || ask(s, R * DI * 2) ||
          ask(s, P * DI * 2) || ask(s, P * H * 2)) // in_proj, conv, y, gn, out_proj
        return -1;
    } else if (*k == '*') {
      if (ask(s, P * Q * 2) || ask(s, P * KV * 2) || ask(s, P * KV * 2) ||
          ask(s, P * Q * 2)) // q, k, v, att
        return -1;
      if (rows <= 8) {
        uint32_t span = start + rows;
        uint64_t parts = span < 1024u ? 4u : span < 4096u ? 8u : span < 16384u ? 32u : 64u;
        if (ask(s, R * HEADS * parts * 130u * 4u)) // part
          return -1;
      }
      if (ask(s, P * H * 2)) // o
        return -1;
    } else {
      if (ask(s, R * K * 4) || ask(s, R * K * 4) || ask(s, R * H * 2)) // ids, wts, routed
        return -1;
      uint64_t S = R * K;
      if (rows > 8) {
        uint64_t active = S < E ? S : E;
        uint64_t cap = (S + active * 31u + 31u) & ~31ull, bound = cap / 64u + active;
        if (ask(s, S * 4) || ask(s, cap / 32u * 4) || ask(s, (bound + 1u) * 4) ||
            ask(s, cap * H * 2) || ask(s, cap * I * 2) || ask(s, cap * I * 2) ||
            ask(s, cap * H * 2)) // pos, owner, runs, packed, f1, mid, y
          return -1;
      } else if (ask(s, S * I * 2)) { // mid
        return -1;
      }
      if (ask(s, P * SI * 2) || ask(s, P * SI * 2) || ask(s, P * H * 2)) // sh_up, act, sh_down
        return -1;
    }
  }
  if (logits) {
    qd_scratch_restore(s);
    if (ask(s, (uint64_t)H * 2)) // normed
      return -1;
  }
  return 0;
}

// Per size the pool holds the four residual buffers plus the most any one
// layer kind (or the head) takes, since every layer restores the cursors.
//
// One row at position 0, 18 buffers:
//   5,376 x 6   residuals 4 + MoE's routed and sh_down
//   20,608      in_proj          12,288      conv
//   8,192 x 2   y, gn (Mamba) or q, att (attention)
//   512 x 2     k, v             66,560      four attention parts
//   64 x 2      ids, wts         22,272      mid
//   7,424 x 2   sh_up, act
// At position 2,048 the attention splits in eight parts: 133,120 for 66,560.
enum : uint64_t {
  ROW_BYTES = 6 * 5376 + 20608 + 12288 + 2 * 8192 + 2 * 512 + 66560 + 2 * 64 +
              22272 + 2 * 7424,
  ROW_BYTES_AT_2048 = ROW_BYTES + 66560,
  // 40 rows pad to 64 and group experts (cap 4,224 rows, 194 runs), 24 buffers:
  //   344,064 x 5      residuals 4 + one output projection
  //   1,318,912        in_proj       491,520         conv
  //   327,680          y             524,288 x 2     gn (Mamba) or q, att
  //   32,768 x 2       k, v          960 x 3         ids, wts, pos
  //   215,040          routed        576, 832        owner, runs
  //   22,708,224 x 2   packed, y     15,679,488 x 2  f1, mid
  //   475,136 x 2      sh_up, act
  PREFILL_40_BYTES = 5 * 344064 + 1318912 + 491520 + 327680 + 2 * 524288 +
                     2 * 32768 + 3 * 960 + 215040 + 576 + 832 +
                     2 * 22708224ull + 2 * 15679488 + 2 * 475136,
  // 2,048 rows (cap 16,256 rows, 382 runs), 24 buffers with the head's:
  //   11,010,048 x 6   residuals 4 + routed and sh_down
  //   42,205,184       in_proj       25,165,824      conv
  //   16,777,216 x 2   y, gn (Mamba) or q, att
  //   1,048,576 x 2    k, v          49,152 x 3      ids, wts, pos
  //   2,048, 1,536     owner, runs
  //   87,392,256 x 2   packed, y     60,342,272 x 2  f1, mid
  //   15,204,352 x 2   sh_up, act    5,376           normed
  PREFILL_2048_BYTES = 6 * 11010048ull + 42205184 + 25165824 + 2 * 16777216 +
                       2 * 1048576 + 3 * 49152 + 2048 + 1536 +
                       2 * 87392256ull + 2 * 60342272ull + 2 * 15204352 + 5376,
};
static_assert(ROW_BYTES == 186368);
static_assert(PREFILL_40_BYTES == 82917568);
static_assert(PREFILL_2048_BYTES == 495117056);

static void nemotron(void) {
  backend b = {.next = 100}; // weights and state take the first handles
  qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1};
  assert(!nemotron_forward(&s, 0, 1, 1));
  assert(s.bytes == ROW_BYTES && b.bytes == ROW_BYTES && b.calls == 18);
  assert(traced == 4 + 23 * 5 + 6 * 6 + 23 * 7 + 1);
  // Residuals, the first Mamba layer, then the first MoE layer: routed reuses
  // the Mamba output projection's buffer and sh_down is the sixth of its size.
  static const uint32_t head[] = {100, 101, 102, 103, 104, 105, 106, 107, 108,
                                  109, 110, 108, 111, 112, 113, 114};
  assert(!memcmp(trace, head, sizeof head));
  // The first attention layer (after M E M E M): q and att reuse y and gn.
  static const uint32_t attention[] = {106, 115, 116, 107, 117, 108};
  assert(!memcmp(trace + 4 + 3 * 5 + 2 * 7, attention, sizeof attention));
  assert(trace[traced - 1] == 108); // normed

  // The next token's graph takes the same buffers in the same order.
  uint32_t first[sizeof trace / sizeof *trace], count = traced;
  memcpy(first, trace, sizeof first);
  assert(!nemotron_forward(&s, 1, 1, 1));
  assert(traced == count && !memcmp(first, trace, count * sizeof *trace));
  assert(s.bytes == ROW_BYTES && b.calls == 18);
  qd_scratch_free(&s);

  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1};
  assert(!nemotron_forward(&s, 0, 40, 0));
  assert(s.bytes == PREFILL_40_BYTES && b.calls == 24);
  qd_scratch_free(&s);

  // A prefill chunk, then decoding from its end: only the head's buffer has a
  // size both graphs use.
  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1,
                        .limit = PREFILL_2048_BYTES};
  assert(!nemotron_forward(&s, 0, 2048, 1));
  assert(s.bytes == PREFILL_2048_BYTES && b.calls == 24);
  assert(traced == 4 + 23 * 5 + 6 * 5 + 23 * 13 + 1);
  assert(nemotron_forward(&s, 2048, 1, 1) == -1); // at the limit
  assert(!strcmp(error, "scratch limit exceeded") && s.bytes == PREFILL_2048_BYTES);
  s.limit = PREFILL_2048_BYTES + ROW_BYTES_AT_2048 - 5376;
  assert(!nemotron_forward(&s, 2048, 1, 1));
  assert(s.bytes == s.limit && b.bytes == s.limit && b.calls == 24 + 18 - 1);
  assert(!nemotron_forward(&s, 0, 2048, 1) && !nemotron_forward(&s, 2049, 1, 1));
  assert(s.bytes == s.limit && b.calls == 41);
  qd_scratch_free(&s);

  // One byte less than a chunk needs stops the graph.
  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1,
                        .limit = PREFILL_2048_BYTES - 1};
  assert(nemotron_forward(&s, 0, 2048, 1) == -1);
  assert(!strcmp(error, "scratch limit exceeded") && s.bytes < PREFILL_2048_BYTES);
  qd_scratch_free(&s);
}

// ---- The adapter copies the pool replaced ---------------------------------------

// scratch_alloc as src/nemotron_h.c and src/qwen35.c had it, and as
// src/inkling2.c had it, with stage_buffer and the engine's error replaced by
// this test's. They are the oracle for random sequences below.
typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, cap, cursor, saved;
} old_pool;

typedef struct {
  old_pool *pools;
  uint32_t pool_count, pool_cap;
  uint64_t scratch_bytes, scratch_limit;
  backend *b;
  char error[512];
} old_engine;

static void old_fail(old_engine *e, const char *message) {
  snprintf(e->error, sizeof e->error, "%s", message);
}

static uint32_t old_alloc(old_engine *e, uint64_t bytes) {
  bytes = bytes < 64 ? 64 : (bytes + 63u) & ~63ull;
  old_pool *p = NULL;
  for (uint32_t i = 0; i < e->pool_count && !p; ++i)
    if (e->pools[i].size == bytes)
      p = &e->pools[i];
  if (p && p->cursor < p->count)
    return p->handles[p->cursor++];
  if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
    old_fail(e, "scratch limit exceeded");
    return 0;
  }
  if (!p) {
    if (e->pool_count == e->pool_cap) {
      uint32_t nc = e->pool_cap ? 2 * e->pool_cap : 32;
      old_pool *np = realloc(e->pools, nc * sizeof *np);
      assert(np);
      e->pools = np;
      e->pool_cap = nc;
    }
    p = &e->pools[e->pool_count++];
    *p = (old_pool){.size = bytes};
  }
  if (p->count == p->cap) {
    uint32_t nc = p->cap ? 2 * p->cap : 4;
    uint32_t *nh = realloc(p->handles, nc * sizeof *nh);
    assert(nh);
    p->handles = nh;
    p->cap = nc;
  }
  int h = count_buffer(e->b, bytes);
  if (h <= 0) {
    old_fail(e, "cannot allocate scratch buffer");
    return 0;
  }
  p->handles[p->count++] = (uint32_t)h;
  p->cursor = p->count;
  e->scratch_bytes += bytes;
  return (uint32_t)h;
}

static uint32_t old_alloc_inkling(old_engine *e, uint64_t bytes) {
  if (bytes < 64)
    bytes = 64;
  bytes = (bytes + 63u) & ~63ull;
  for (uint32_t i = 0; i < e->pool_count; ++i) {
    if (e->pools[i].size == bytes) {
      old_pool *p = &e->pools[i];
      if (p->cursor < p->count)
        return p->handles[p->cursor++];
      if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
        old_fail(e, "scratch limit exceeded");
        return 0;
      }
      int h = count_buffer(e->b, bytes);
      if (h < 0) {
        old_fail(e, "cannot allocate scratch buffer");
        return 0;
      }
      if (p->count == p->cap) {
        uint32_t nc = p->cap ? p->cap * 2 : 4;
        uint32_t *nh = realloc(p->handles, nc * sizeof *nh);
        assert(nh);
        p->handles = nh;
        p->cap = nc;
      }
      p->handles[p->count++] = (uint32_t)h;
      p->cursor = p->count;
      e->scratch_bytes += bytes;
      return (uint32_t)h;
    }
  }
  if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
    old_fail(e, "scratch limit exceeded");
    return 0;
  }
  if (e->pool_count == e->pool_cap) {
    uint32_t nc = e->pool_cap ? e->pool_cap * 2 : 32;
    old_pool *np = realloc(e->pools, nc * sizeof *np);
    assert(np);
    e->pools = np;
    e->pool_cap = nc;
  }
  int h = count_buffer(e->b, bytes);
  if (h < 0) {
    old_fail(e, "cannot allocate scratch buffer");
    return 0;
  }
  uint32_t *handles = malloc(4 * sizeof *handles);
  assert(handles);
  handles[0] = (uint32_t)h;
  e->pools[e->pool_count++] =
      (old_pool){.size = bytes, .handles = handles, .count = 1, .cap = 4, .cursor = 1};
  e->scratch_bytes += bytes;
  return (uint32_t)h;
}

static uint32_t seed;
static uint32_t pick(uint32_t n) {
  seed = seed * 1664525u + 1013904223u;
  return (seed >> 8) % n;
}

// The same requests, resets, saves and restores through an old copy and the
// pool, each on its own backend: every result, error and count must agree.
static void against_copy(int inkling, uint64_t byte_limit, uint32_t fail_every,
                         int first_handle) {
  backend ob = {.next = first_handle}, nb = ob;
  old_engine old = {.scratch_limit = byte_limit, .b = &ob};
  qd_scratch_pool s = {.create = count_buffer, .context = &nb, .limit = byte_limit,
                       .lowest_handle = inkling ? 0 : 1, .create_first = inkling};
  uint32_t refused = 0;
  for (uint32_t step = 0; step < 40000; ++step) {
    uint32_t op = pick(100);
    if (op < 3) {
      for (uint32_t i = 0; i < old.pool_count; ++i)
        old.pools[i].cursor = old.pools[i].saved = 0;
      qd_scratch_reset(&s);
    } else if (op < 6) {
      for (uint32_t i = 0; i < old.pool_count; ++i)
        old.pools[i].saved = old.pools[i].cursor;
      qd_scratch_save(&s);
    } else if (op < 16) {
      for (uint32_t i = 0; i < old.pool_count; ++i)
        old.pools[i].cursor = old.pools[i].saved;
      qd_scratch_restore(&s);
    } else {
      // 80 sizes around multiples of 64, from 0 bytes up.
      uint64_t bytes = (uint64_t)pick(20) * 64;
      bytes *= 1 + pick(2) * 50;
      bytes += pick(4);
      bytes -= bytes ? 1 : 0;
      if (fail_every)
        ob.fail_at = nb.fail_at = pick(fail_every) ? 0 : ob.calls + 1;
      old.error[0] = error[0] = 0;
      uint32_t want = inkling ? old_alloc_inkling(&old, bytes) : old_alloc(&old, bytes);
      uint32_t got = qd_scratch_alloc(&s, bytes, error, sizeof error);
      assert(got == want && !strcmp(error, old.error));
      refused += error[0] != 0;
    }
    assert(s.bytes == old.scratch_bytes);
    assert(nb.calls == ob.calls && nb.bytes == ob.bytes && nb.last == ob.last &&
           nb.next == ob.next);
  }
  // Each run must reach what it is for. Without a limit or refusals only
  // Nemotron-H's and Qwen3.5's rule for handle 0 can fail a request.
  if (getenv("SCRATCH_POOL_TEST_STATS"))
    printf("copy %d limit %llu refuse 1/%u first %d: %u buffers, %u sizes, %u refused\n",
           inkling, (unsigned long long)byte_limit, fail_every, first_handle,
           nb.calls, s.size_count, refused);
  assert(nb.calls > 100 && s.size_count > 32);
  if (byte_limit || fail_every)
    assert(refused > 30);
  else
    assert(refused == (!inkling && !first_handle ? 1u : 0u));
  for (uint32_t i = 0; i < old.pool_count; ++i)
    free(old.pools[i].handles);
  free(old.pools);
  qd_scratch_free(&s);
}

int main(void) {
  rounding_and_reuse();
  growth();
  limit();
  failures();
  nemotron();
  for (int inkling = 0; inkling < 2; ++inkling) {
    seed = 20261216;
    against_copy(inkling, 0, 0, 1);
    against_copy(inkling, 0, 0, 0);       // the backend's first handle is 0
    against_copy(inkling, 3000000, 0, 1); // the limit stops growth partway
    against_copy(inkling, 0, 5, 0);       // the backend refuses one call in five
    against_copy(inkling, 3000000, 7, 1);
  }
  puts("scratch pool: ok");
  return 0;
}
