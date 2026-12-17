// The graph scratch pool (src/scratch_pool.c) on a backend that only counts:
// rounding, reuse by size, taking a larger buffer an earlier graph created,
// save and restore, the limit, backend failures, the two per-adapter
// parameters, Nemotron-H's forward graph request sequence against totals
// worked out by hand, and random sequences against a model of the rule that
// keeps every buffer's state.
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
  // A size that has run out takes the free buffer of the smallest larger size
  // an earlier graph created: 192 bytes for 127.
  assert(take(&s, 127) == 13 && b.calls == 8);
  // With none left (4,160 bytes is taken) it grows by one buffer.
  assert(take(&s, 127) == 15 && b.calls == 9 && b.last == 128);
  assert(take(&s, 1) == 10 && take(&s, 1) == 16 && b.calls == 10 && b.last == 64);
  assert(s.size_count == 4 && s.bytes == b.bytes);
  // Sizes stay in ascending order.
  for (uint32_t i = 1; i < s.size_count; ++i)
    assert(s.sizes[i - 1].size < s.sizes[i].size);
  qd_scratch_free(&s);

  // Save keeps what is taken so far; restore frees what came after it.
  b = (backend){.next = 1};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1};
  uint32_t keep = take(&s, 64); // 1
  qd_scratch_save(&s);
  for (int visit = 0; visit < 3; ++visit) {
    qd_scratch_restore(&s);
    assert(take(&s, 64) == 2 && take(&s, 64) == 3); // never the kept buffer
    // A size first seen after the save restores to its first buffer.
    assert(take(&s, 1000) == 4 && b.calls == 4 && b.last == 1024);
  }
  assert(keep == 1);
  // A later save replaces the earlier one.
  qd_scratch_save(&s);
  assert(take(&s, 64) == 5);
  qd_scratch_restore(&s);
  assert(take(&s, 64) == 5 && take(&s, 1000) == 6);
  qd_scratch_reset(&s);
  assert(take(&s, 64) == 1 && take(&s, 1000) == 4);
  // A reset also forgets the save.
  qd_scratch_restore(&s);
  assert(take(&s, 64) == 1);
  qd_scratch_free(&s);
  assert(!s.sizes && !s.size_count);
}

// Which larger buffer a request takes when its own size has none free.
static void larger_buffers(void) {
  backend b = {.next = 1};
  qd_scratch_pool s = {.create = count_buffer, .context = &b, .lowest_handle = 1};
  // Within one graph a request does not take a larger buffer that graph
  // created, even when a restore has freed it: a later, larger request of the
  // same graph would need it.
  qd_scratch_save(&s);
  assert(take(&s, 4096) == 1);
  qd_scratch_restore(&s);
  assert(take(&s, 1000) == 2 && b.calls == 2);
  // In the next graph it does, once the request's own size has run out.
  qd_scratch_reset(&s);
  assert(take(&s, 1000) == 2 && take(&s, 1000) == 1 && b.calls == 2);
  assert(take(&s, 1000) == 3 && b.calls == 3); // all taken: a new buffer
  // The smallest larger size first, oldest buffer first: 1,024 bytes before
  // 4,096 for 64.
  qd_scratch_reset(&s);
  assert(take(&s, 64) == 2 && take(&s, 64) == 3 && take(&s, 64) == 1);
  assert(take(&s, 64) == 4 && b.calls == 4 && b.last == 64);
  // Restore frees what a request took from a larger size too.
  qd_scratch_reset(&s);
  qd_scratch_save(&s);
  for (int visit = 0; visit < 2; ++visit) {
    qd_scratch_restore(&s);
    assert(take(&s, 64) == 4 && take(&s, 64) == 2 && take(&s, 2000) == 1);
  }
  assert(b.calls == 4);
  // At the limit, a request a free larger buffer holds still succeeds.
  s.limit = s.bytes;
  qd_scratch_reset(&s);
  assert(take(&s, 2000) == 1);
  refuse(&s, 2000, "scratch limit exceeded");
  // A buffer larger than the request is no use to a larger one: 4,097 bytes
  // takes nothing the pool holds.
  qd_scratch_reset(&s);
  refuse(&s, 4097, "scratch limit exceeded");
  assert(s.bytes == 64 + 2 * 1024 + 4096 && s.bytes == b.bytes);
  qd_scratch_free(&s);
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
enum : uint64_t {
  ROW_BYTES = 6 * 5376 + 20608 + 12288 + 2 * 8192 + 2 * 512 + 66560 + 2 * 64 +
              22272 + 2 * 7424,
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

  // A prefill chunk, then decoding from its end and shorter chunks, with the
  // limit at the chunk's bytes. Only the head's buffer has a size both the
  // chunk and a decode step use; every other request of theirs takes the
  // smallest larger buffer the chunk left free, so nothing is created. Before
  // the pool took larger buffers, decoding at position 2,048 (eight attention
  // parts: 133,120 bytes for 66,560) created 17 buffers of 247,552 bytes.
  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1,
                        .limit = PREFILL_2048_BYTES};
  assert(!nemotron_forward(&s, 0, 2048, 1));
  assert(s.bytes == PREFILL_2048_BYTES && b.calls == 24);
  assert(traced == 4 + 23 * 5 + 6 * 5 + 23 * 13 + 1);
  for (uint32_t rows = 1; rows <= 2048; rows += rows < 9 ? 1 : 37) {
    assert(!nemotron_forward(&s, 2048, rows, 1));
    for (uint32_t i = 0; i < traced; ++i)
      assert(trace[i] >= 100 && trace[i] < 124);
  }
  assert(!nemotron_forward(&s, 0, 2048, 1) && !nemotron_forward(&s, 2049, 1, 1));
  assert(s.bytes == PREFILL_2048_BYTES && b.bytes == s.bytes && b.calls == 24);
  qd_scratch_free(&s);

  // Decoding first, then the chunk: most of the chunk's requests are larger
  // than any of the decode step's buffers, so it creates its own and the pool
  // holds both. Four fit: the head's normed (the decode step's 5,376-byte
  // size), owner and runs (in two residual buffers) and one of ids, wts and
  // pos (in the 66,560-byte attention parts). The engines build the chunk's
  // graph when they open for this reason.
  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1};
  assert(!nemotron_forward(&s, 0, 1, 1) && !nemotron_forward(&s, 0, 2048, 1));
  assert(s.bytes == ROW_BYTES + PREFILL_2048_BYTES - (5376 + 2048 + 1536 + 49152));
  assert(b.calls == 18 + 24 - 4 && s.bytes == b.bytes);
  qd_scratch_free(&s);

  // One byte less than a chunk needs stops the graph.
  b = (backend){.next = 100};
  s = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1,
                        .limit = PREFILL_2048_BYTES - 1};
  assert(nemotron_forward(&s, 0, 2048, 1) == -1);
  assert(!strcmp(error, "scratch limit exceeded") && s.bytes < PREFILL_2048_BYTES);
  qd_scratch_free(&s);
}

// ---- Against a model ------------------------------------------------------------

// The pool's rule kept per buffer: its size, whether it is taken, whether it
// was taken at the save, and the graph that created it. A request takes the
// oldest free buffer of its own size, else the oldest free buffer of the
// smallest larger size that an earlier graph created, else a new buffer.
typedef struct {
  uint64_t size[4096];
  uint32_t handle[4096], graph[4096];
  uint8_t taken[4096], saved[4096];
  uint32_t count, graphs;
  uint64_t bytes, limit;
  int lowest_handle;
  backend *b;
  char error[512];
} model;

static void model_reset(model *m) {
  memset(m->taken, 0, sizeof m->taken);
  memset(m->saved, 0, sizeof m->saved);
  ++m->graphs;
}

static uint32_t model_alloc(model *m, uint64_t bytes) {
  bytes = bytes < 64 ? 64 : (bytes + 63u) & ~63ull;
  uint32_t best = UINT32_MAX;
  for (uint32_t i = 0; i < m->count && best == UINT32_MAX; ++i)
    if (m->size[i] == bytes && !m->taken[i])
      best = i;
  if (best == UINT32_MAX)
    for (uint32_t i = 0; i < m->count; ++i)
      if (m->size[i] > bytes && !m->taken[i] && m->graph[i] < m->graphs &&
          (best == UINT32_MAX || m->size[i] < m->size[best]))
        best = i; // the first found of a size is its oldest
  if (best != UINT32_MAX) {
    m->taken[best] = 1;
    return m->handle[best];
  }
  if (m->limit && m->bytes + bytes > m->limit) {
    snprintf(m->error, sizeof m->error, "scratch limit exceeded");
    return 0;
  }
  int h = count_buffer(m->b, bytes);
  if (h < m->lowest_handle) {
    snprintf(m->error, sizeof m->error, "cannot allocate scratch buffer");
    return 0;
  }
  assert(m->count < 4096);
  m->size[m->count] = bytes;
  m->handle[m->count] = (uint32_t)h;
  m->graph[m->count] = m->graphs;
  m->taken[m->count++] = 1;
  m->bytes += bytes;
  return (uint32_t)h;
}

static uint32_t seed;
static uint32_t pick(uint32_t n) {
  seed = seed * 1664525u + 1013904223u;
  return (seed >> 8) % n;
}

// The same requests, resets, saves and restores through the model and the
// pool, each on its own backend: every result, error and count must agree,
// and no handle may be handed out twice between a reset and a restore that
// frees it.
static void against_model(int inkling, uint64_t byte_limit, uint32_t fail_every,
                          int first_handle) {
  backend mb = {.next = first_handle}, pb = mb;
  static model m;
  m = (model){.limit = byte_limit, .lowest_handle = inkling ? 0 : 1, .b = &mb};
  qd_scratch_pool s = {.create = count_buffer, .context = &pb, .limit = byte_limit,
                       .lowest_handle = inkling ? 0 : 1, .create_first = inkling};
  uint32_t refused = 0, larger = 0;
  for (uint32_t step = 0; step < 40000; ++step) {
    uint32_t op = pick(100);
    if (op < 3) {
      model_reset(&m);
      qd_scratch_reset(&s);
    } else if (op < 6) {
      memcpy(m.saved, m.taken, sizeof m.saved);
      qd_scratch_save(&s);
    } else if (op < 16) {
      memcpy(m.taken, m.saved, sizeof m.taken);
      qd_scratch_restore(&s);
    } else {
      // 80 sizes around multiples of 64, from 0 bytes up.
      uint64_t bytes = (uint64_t)pick(20) * 64;
      bytes *= 1 + pick(2) * 50;
      bytes += pick(4);
      bytes -= bytes ? 1 : 0;
      if (fail_every)
        mb.fail_at = pb.fail_at = pick(fail_every) ? 0 : mb.calls + 1;
      m.error[0] = error[0] = 0;
      uint32_t want = model_alloc(&m, bytes);
      uint32_t got = qd_scratch_alloc(&s, bytes, error, sizeof error);
      assert(got == want && !strcmp(error, m.error));
      refused += error[0] != 0;
      // A buffer at least the request, and no other live use of it.
      if (!error[0]) {
        uint32_t holders = 0;
        for (uint32_t i = 0; i < m.count; ++i)
          if (m.taken[i] && m.handle[i] == got) {
            ++holders;
            assert(m.size[i] >= bytes);
            larger += m.size[i] >= bytes + 64;
          }
        assert(holders == 1);
      }
    }
    assert(s.bytes == m.bytes);
    assert(pb.calls == mb.calls && pb.bytes == mb.bytes && pb.last == mb.last &&
           pb.next == mb.next);
  }
  for (uint32_t i = 1; i < s.size_count; ++i)
    assert(s.sizes[i - 1].size < s.sizes[i].size);
  // Each run must reach what it is for. Without a limit or refusals only
  // Nemotron-H's and Qwen3.5's rule for handle 0 can fail a request.
  if (getenv("SCRATCH_POOL_TEST_STATS"))
    printf("model %d limit %llu refuse 1/%u first %d: %u buffers, %u sizes, %u refused, "
           "%u larger\n",
           inkling, (unsigned long long)byte_limit, fail_every, first_handle, pb.calls,
           s.size_count, refused, larger);
  if (getenv("SCRATCH_POOL_TEST_STATS"))
    return qd_scratch_free(&s);
  assert(pb.calls > 50 && s.size_count > 32 && larger > 1000);
  if (byte_limit || fail_every)
    assert(refused > 30);
  else
    assert(refused == (!inkling && !first_handle ? 1u : 0u));
  qd_scratch_free(&s);
}

int main(void) {
  rounding_and_reuse();
  larger_buffers();
  growth();
  limit();
  failures();
  nemotron();
  for (int inkling = 0; inkling < 2; ++inkling) {
    seed = 20261216;
    against_model(inkling, 0, 0, 1);
    against_model(inkling, 0, 0, 0);       // the backend's first handle is 0
    against_model(inkling, 1000000, 0, 1); // the limit stops growth partway
    against_model(inkling, 0, 3, 0);       // the backend refuses one call in three
    against_model(inkling, 1000000, 7, 1);
  }
  puts("scratch pool: ok");
  return 0;
}
