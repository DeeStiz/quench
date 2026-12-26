// Opt-in host check, not a model run. Include the store so we can independently
// read its anonymous file, including positions no later query would attend to.
#undef NDEBUG
#include "../src/q4_kv_store.c"

#include <assert.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <time.h>

#if defined(__APPLE__) && !defined(F_NOCACHE)
#error This check needs the macOS F_NOCACHE path
#endif

enum { ROW_BYTES = 2048, CHUNK = 8192 };
typedef uint16_t record[4][256];
_Static_assert(sizeof(record) == ROW_BYTES);

static double seconds(void) {
  struct timespec t;
  assert(!clock_gettime(CLOCK_MONOTONIC, &t));
  return t.tv_sec + t.tv_nsec * 1e-9;
}

// Finite BF16 values. High position bits affect even the first channel.
static void pattern(uint16_t *out, uint32_t pos, uint32_t h, uint32_t version) {
  uint32_t seed = pos * 2654435761u + h * 0x73c984a1u + version * 0x956f31ddu;
  for (uint32_t d = 0; d < 256; d++)
    out[d] = 0x2000u | (((seed + d * 0xe9a76531u) >> 16) & 0x9fffu);
}

static void check(const uint16_t *data, uint32_t pos, uint32_t h, uint32_t version) {
  uint16_t expected[256];
  pattern(expected, pos, h, version);
  assert(!memcmp(data, expected, sizeof expected));
}

// Map the full Metal address layout but touch at most 16 MiB per append.
// Unmapping after every call also makes stale stage data impossible to reuse.
static void write_rows(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
                       uint32_t version, const uint32_t *picks) {
  uint32_t n = s->capacity;
  size_t bytes = (size_t)n * ROW_BYTES;
  uint16_t *data = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
  assert(data != MAP_FAILED);
  uint16_t *v = data + 2 * n * WIDTH;
  for (uint32_t h = 0; h < HEADS; h++)
    for (uint32_t r = start; r < start + rows; r++)
      pattern(data + (h * n + r) * WIDTH, r, h, version);
  if (!picks) {
    assert(!q4_kv_append(s, layer, start, rows, data, v));
  } else {
    assert(rows == 1 && !q4_kv_step(s, layer, start, rows, picks, data, v));
    for (uint32_t h = 0; h < HEADS; h++) {
      for (uint32_t i = 0; i < PICKS * BLOCK; i++) {
        uint32_t r = BLOCK * picks[i / BLOCK] + i % BLOCK;
        check(data + (h * n + r) * WIDTH, r, h, r >= n - 9 ? version : 0);
      }
      for (uint32_t r = n - 4; r <= start; r++)
        check(data + (h * n + r) * WIDTH, r, h, version);
    }
  }
  assert(!munmap(data, bytes));
}

static void verify_file(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t end,
                        uint32_t version) {
  record *data = malloc(BATCH * sizeof(record));
  assert(data);
  for (uint32_t first = start; first < end;) {
    uint32_t take = end - first < BATCH ? end - first : BATCH;
    uint64_t at = ((uint64_t)layer * s->capacity + first) * sizeof(record);
    size_t bytes = take * sizeof(record);
    assert(pread(fileno(s->file), data, bytes, (off_t)at) == (ssize_t)bytes);
    for (uint32_t r = 0; r < take; r++)
      for (uint32_t h = 0; h < HEADS; h++)
        check(data[r][h], first + r, h, version);
    first += take;
  }
  free(data);
}

static void run(uint32_t n, uint32_t slots) {
  double begin = seconds();
  // The high layer starts exactly 4 GiB after layer 1. A truncated offset
  // would silently overwrite its four sentinel positions.
  uint32_t layer = 1u + (uint32_t)((1ull << 32) / ((uint64_t)n * ROW_BYTES));
  uint64_t base = (uint64_t)layer * n * ROW_BYTES;
  assert(base > (1ull << 32));
  q4_kv_store *s = q4_kv_open(layer + 1, n, 0, 1, slots);
  assert(s && s->file);
  write_rows(s, 1, 0, 4, 2, NULL);
  for (uint32_t first = 0; first < n - 4; first += CHUNK)
    write_rows(s, layer, first, n - 4 - first < CHUNK ? n - 4 - first : CHUNK, 0, NULL);

  for (uint32_t pass = 0; pass < 2; pass++) {
    if (pass)
      write_rows(s, layer, n - 9, 5, pass, NULL); // rollback across two cached blocks
    for (uint32_t shift = 0; shift < 2; shift++) {
      uint32_t picks[PICKS];
      for (uint32_t i = 0; i < PICKS; i++)
        picks[i] = i < PICKS / 2 ? i + shift : n / BLOCK - PICKS - 1 + i;
      write_rows(s, layer, n - 4 + shift, 1, pass, picks);
    }
    write_rows(s, layer, n - 2, 2, pass, NULL);
    verify_file(s, layer, pass ? n - 9 : 0, n, pass);
  }
  verify_file(s, 1, 0, 4, 2);
  uint16_t dummy = 0;
  assert(q4_kv_append(s, layer, n, 1, &dummy, &dummy));
  assert(q4_kv_append(s, layer, n - 1, UINT32_MAX, &dummy, &dummy));
  q4_kv_stats st = q4_kv_get_stats(s);
  assert(st.hits == (slots ? 2 * (PICKS - 1) : 0));
  assert(st.misses + st.hits == 2 * (2 * PICKS + 1));
  assert(st.write_bytes == (uint64_t)(n + 4 + 9) * ROW_BYTES);
  assert(st.read_bytes == (2 * (2 * PICKS * BLOCK + 1) - st.hits * BLOCK) * ROW_BYTES);
  printf("host BF16 positions=%u slots=%u layer_offset=%" PRIu64
         " written_and_verified=%" PRIu64 " selected_reads=%" PRIu64
         " hits=%" PRIu64 " misses=%" PRIu64 " store_bytes=%" PRIu64
         " check_s=%.3f\n", n, slots, base, st.write_bytes, st.read_bytes,
         st.hits, st.misses, st.resident_bytes, seconds() - begin);
  q4_kv_close(s);
}

int main(void) {
  assert(!q4_kv_open(1, Q4_KV_STORAGE_LIMIT + 1, 0, 1, 0));
  for (uint32_t n = 262144; n <= 1048576; n *= 2) {
    run(n, 0);
    run(n, PICKS);
  }
  return 0;
}
