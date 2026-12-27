// Exercise the actual segmented renderer without a checkpoint or Metal.
#include "../src/chat_internal.h"
#include "../src/tokenizer_internal.h"
#include "../src/unicode_case.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void render(qt_tokenizer *t, qc_segment_cache *cache, const char *data,
                   int special, size_t hits) {
  qc_segments s = {.cache = cache};
  qc_seg_dt(&s, data, 3);
  qc_seg_add(&s, "<x>", 3, special);
  qt_ids ids = {0}, want = {0};
  assert(!qt_ids_push(&ids, 900) && !qt_ids_push(&want, 900));
  assert(!qt_encode(t, data, 3, 0, &want));
  assert(!qt_encode(t, "<x>", 3, special, &want));
  qc_buf text = {0};
  assert(!qc_render_segments(t, &s, &ids, &text));
  assert(ids.count == want.count && !memcmp(ids.ids, want.ids, ids.count * sizeof *ids.ids));
  assert(text.len == 6 && !memcmp(text.data, data, 3) && !memcmp(text.data + 3, "<x>", 3));
  assert(!cache || cache->reused == hits);
  memset(ids.ids, 0, ids.count * sizeof *ids.ids);
  qt_ids_free(&ids);
  qt_ids_free(&want);
  qc_buf_free(&text);
}

static void segments(void) {
  uint32_t empty = 0;
  uint64_t offsets[] = {0, 3};
  qt_tokenizer t = {.table = &empty, .vocab = 1, .pool = (uint8_t *)"<x>", .offsets = offsets};
  for (unsigned i = 0; i < 256; ++i)
    t.byte_id[i] = i + 1;
  qc_segment_cache cache = {0};
  render(&t, NULL, "a\0b", 0, 0);
  render(&t, &cache, "a\0b", 0, 0);
  render(&t, &cache, "a\0b", 0, 6);
  render(&t, &cache, "a\0c", 0, 3);
  render(&t, &cache, "a\0c", 1, 3);
  render(&t, &cache, "a\0c", 1, 4);
  qt_tokenizer other = t;
  other.byte_id['a'] = 500;
  render(&other, &cache, "a\0c", 1, 0);
  qc_segment_cache_clear(&cache);

  // Both limits bypass storage without truncating the result.
  for (int many = 0; many < 2; ++many) {
    size_t count = many ? 4097 : 1, len = many ? 1 : 512 * 1024;
    char *digits = malloc(len);
    assert(digits);
    memset(digits, '7', len);
    for (int pass = 0; pass < 2; ++pass) {
      qc_segments s = {.cache = &cache};
      for (size_t i = 0; i < count; ++i)
        qc_seg_dt(&s, digits, len);
      qt_ids ids = {0};
      assert(!qc_render_segments(&t, &s, &ids, NULL));
      assert(!cache.reused && ids.count == count * len);
      for (size_t i = 0; i < ids.count; ++i)
        assert(ids.ids[i] == t.byte_id['7']);
      qt_ids_free(&ids);
    }
    free(digits);
    qc_segment_cache_clear(&cache);
  }
}

static uint8_t expected[0x110000];

static void classes(void) {
#define MARK(table, bits) \
  for (size_t i = 0; i < sizeof(table) / sizeof *(table); ++i) \
    for (uint32_t c = table[i].first; c <= table[i].last; ++c) \
      expected[c] |= bits
  MARK(qt_letters, QT_LETTER);
  MARK(qt_marks, QT_MARK);
  MARK(qt_numbers, QT_NUMBER);
  MARK(qt_white_space, QT_SPACE);
  MARK(qt_upper, QT_UPPER);
  MARK(qt_lower, QT_LOWER);
#undef MARK
  expected['\r'] |= QT_NEWLINE;
  expected['\n'] |= QT_NEWLINE;
  for (uint32_t c = 0; c < 0x110000; ++c) {
    unsigned want = expected[c];
    if (!(want & QT_LETTER))
      want &= ~(QT_UPPER | QT_LOWER);
    else if (!(want & (QT_UPPER | QT_LOWER)))
      want |= QT_OTHER_L;
    uint8_t bytes[4];
    size_t n = c < 128 ? 1 : c < 2048 ? 2 : c < 65536 ? 3 : 4;
    uint32_t x = c;
    for (size_t i = n - 1; i; --i) {
      bytes[i] = (uint8_t)(128 | (x & 63));
      x >>= 6;
    }
    bytes[0] = (uint8_t)(x | (n == 1 ? 0 : n == 2 ? 192 : n == 3 ? 224 : 240));
    size_t width;
    assert(qt_class_at((qt_text){bytes, n}, 0, &width) == want && width == n);
  }
  size_t width;
  const uint8_t invalid[] = {0xf7, 0xbf, 0xbf, 0xbf};
  assert(!qt_class_at((qt_text){invalid, sizeof invalid}, 0, &width));
}

int main(void) {
  classes();
  segments();
  return 0;
}
