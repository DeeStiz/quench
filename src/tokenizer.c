// Qwen4's tiktoken BPE tokenizer. See tokenizer.h.
#include "tokenizer.h"
#include "unicode_tables.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TABLE_BITS = 19, NO_RANK = UINT32_MAX };

struct qt_tokenizer {
  uint32_t base, vocab;
  uint8_t *pool;     // every token's bytes
  uint64_t *offsets; // vocab + 1 offsets into pool
  uint32_t *table;   // open addressing: rank + 1, or 0 for empty
  uint32_t mask;
};

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

int qt_ids_push(qt_ids *v, uint32_t id) {
  if (v->count == v->capacity) {
    size_t capacity = v->capacity ? v->capacity * 2 : 64;
    uint32_t *ids = realloc(v->ids, capacity * sizeof *ids);
    if (!ids)
      return -1;
    v->ids = ids;
    v->capacity = capacity;
  }
  v->ids[v->count++] = id;
  return 0;
}

void qt_ids_free(qt_ids *v) {
  free(v->ids);
  v->ids = NULL;
  v->count = v->capacity = 0;
}

static uint64_t hash(const uint8_t *s, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ s[i]) * 1099511628211ull;
  return h ^ (h >> 29);
}

// The rank of a byte string among the base tokens, or NO_RANK.
static uint32_t rank(const qt_tokenizer *t, const uint8_t *s, size_t n) {
  for (uint64_t i = hash(s, n) & t->mask;; i = (i + 1) & t->mask) {
    uint32_t entry = t->table[i];
    if (!entry)
      return NO_RANK;
    uint32_t id = entry - 1;
    uint64_t start = t->offsets[id], size = t->offsets[id + 1] - start;
    if (size == n && !memcmp(t->pool + start, s, n))
      return id;
  }
}

static int base64_value(int c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

// Decodes base64 from s up to a space into out; returns the byte count or -1.
static long base64(const char *s, const char **end, uint8_t *out) {
  long n = 0;
  uint32_t bits = 0, held = 0;
  for (; *s && *s != ' ' && *s != '\n'; ++s) {
    if (*s == '=')
      continue;
    int v = base64_value(*s);
    if (v < 0)
      return -1;
    bits = bits << 6 | (uint32_t)v;
    held += 6;
    if (held >= 8) {
      held -= 8;
      out[n++] = (uint8_t)(bits >> held);
    }
  }
  *end = s;
  return n;
}

static char *read_file(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  char *data = NULL;
  if (!fseek(f, 0, SEEK_END)) {
    long n = ftell(f);
    if (n >= 0 && !fseek(f, 0, SEEK_SET) && (data = malloc((size_t)n + 1))) {
      if (fread(data, 1, (size_t)n, f) != (size_t)n) {
        free(data);
        data = NULL;
      } else {
        data[n] = 0;
        *size = (size_t)n;
      }
    }
  }
  fclose(f);
  return data;
}

static int load(qt_tokenizer *t, const char *directory, char *error,
                size_t size) {
  char path[4096];
  size_t bytes;
  snprintf(path, sizeof path, "%s/tiktoken.model", directory);
  char *text = read_file(path, &bytes);
  if (!text)
    return fail(error, size, "cannot read %s", path);
  uint32_t lines = 0;
  for (size_t i = 0; i < bytes; ++i)
    lines += text[i] == '\n';
  t->base = 0;
  t->vocab = lines + QT_SPECIALS + 1;
  t->offsets = calloc((size_t)t->vocab + 1, sizeof *t->offsets);
  t->pool = malloc(bytes + (size_t)QT_SPECIALS * 64);
  t->mask = (1u << TABLE_BITS) - 1;
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  if (!t->offsets || !t->pool || !t->table) {
    free(text);
    return fail(error, size, "out of memory");
  }
  uint64_t used = 0;
  const char *s = text;
  int status = 0;
  while (*s) {
    const char *end;
    long n = base64(s, &end, t->pool + used);
    if (n <= 0 || *end != ' ') {
      status = fail(error, size, "invalid line %u in tiktoken.model", t->base);
      break;
    }
    unsigned long id = strtoul(end + 1, (char **)&end, 10);
    if (id != t->base) {
      status = fail(error, size, "tiktoken.model ranks are not contiguous");
      break;
    }
    t->offsets[t->base] = used;
    used += (uint64_t)n;
    t->offsets[++t->base] = used;
    while (*end == '\n' || *end == '\r')
      ++end;
    s = end;
  }
  free(text);
  if (status)
    return -1;
  for (uint32_t id = 0; id < t->base; ++id) {
    uint64_t start = t->offsets[id];
    const uint8_t *p = t->pool + start;
    size_t n = (size_t)(t->offsets[id + 1] - start);
    if (rank(t, p, n) != NO_RANK)
      return fail(error, size, "duplicate token in tiktoken.model");
    uint64_t i = hash(p, n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }
  // Special tokens: names from added_tokens_decoder, the rest reserved.
  snprintf(path, sizeof path, "%s/tokenizer_config.json", directory);
  json_error_t jerror;
  json_t *config = json_load_file(path, 0, &jerror);
  json_t *added = config ? json_object_get(config, "added_tokens_decoder") : NULL;
  t->vocab = t->base + QT_SPECIALS;
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    char key[32], name[64];
    snprintf(key, sizeof key, "%u", id);
    json_t *content = json_object_get(json_object_get(added, key), "content");
    if (json_is_string(content) && json_string_length(content) < sizeof name)
      snprintf(name, sizeof name, "%s", json_string_value(content));
    else
      snprintf(name, sizeof name, "<|reserved_token_%u|>", id);
    size_t n = strlen(name);
    memcpy(t->pool + used, name, n);
    t->offsets[id] = used;
    used += n;
    t->offsets[id + 1] = used;
  }
  json_decref(config);
  if (!added)
    return fail(error, size, "cannot read added_tokens_decoder from %s", path);
  return 0;
}

qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size) {
  qt_tokenizer *t = calloc(1, sizeof *t);
  if (!t) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  if (load(t, directory, error, error_size)) {
    qt_free(t);
    return NULL;
  }
  return t;
}

void qt_free(qt_tokenizer *t) {
  if (!t)
    return;
  free(t->pool);
  free(t->offsets);
  free(t->table);
  free(t);
}

uint32_t qt_vocab(const qt_tokenizer *t) { return t->vocab; }

const uint8_t *qt_bytes(const qt_tokenizer *t, uint32_t id, size_t *len) {
  if (id >= t->vocab)
    return NULL;
  *len = (size_t)(t->offsets[id + 1] - t->offsets[id]);
  return t->pool + t->offsets[id];
}

int32_t qt_special(const qt_tokenizer *t, const char *name) {
  size_t n = strlen(name);
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    size_t len;
    const uint8_t *p = qt_bytes(t, id, &len);
    if (len == n && !memcmp(p, name, n))
      return (int32_t)id;
  }
  return -1;
}

// ---- Unicode classes ----------------------------------------------------

static int in(const qt_range *r, size_t n, uint32_t c) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c < r[mid].first)
      hi = mid;
    else if (c > r[mid].last)
      lo = mid + 1;
    else
      return 1;
  }
  return 0;
}
#define IN(table, c) in(table, sizeof table / sizeof *table, c)

enum { LETTER = 1, MARK = 2, NUMBER = 4, SPACE = 8, NEWLINE = 16 };

static unsigned classify(uint32_t c) {
  if (c < 128) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
      return LETTER;
    if (c >= '0' && c <= '9')
      return NUMBER;
    if (c == '\r' || c == '\n')
      return SPACE | NEWLINE;
    if (c == ' ' || (c >= 9 && c <= 13))
      return SPACE;
    return 0;
  }
  unsigned k = 0;
  if (IN(qt_letters, c))
    k |= LETTER;
  else if (IN(qt_marks, c))
    k |= MARK;
  else if (IN(qt_numbers, c))
    k |= NUMBER;
  if (IN(qt_white_space, c))
    k |= SPACE;
  return k;
}

// One UTF-8 code point at s[i] (len bytes in total). Invalid bytes read as
// one-byte U+FFFD.
static uint32_t next(const uint8_t *s, size_t len, size_t i, size_t *width) {
  uint8_t b = s[i];
  uint32_t c;
  size_t n;
  if (b < 0x80) {
    *width = 1;
    return b;
  } else if ((b & 0xE0) == 0xC0) {
    c = b & 0x1F;
    n = 2;
  } else if ((b & 0xF0) == 0xE0) {
    c = b & 0x0F;
    n = 3;
  } else if ((b & 0xF8) == 0xF0) {
    c = b & 0x07;
    n = 4;
  } else {
    *width = 1;
    return 0xFFFD;
  }
  if (i + n > len) {
    *width = 1;
    return 0xFFFD;
  }
  for (size_t k = 1; k < n; ++k) {
    if ((s[i + k] & 0xC0) != 0x80) {
      *width = 1;
      return 0xFFFD;
    }
    c = c << 6 | (s[i + k] & 0x3F);
  }
  *width = n;
  return c;
}

typedef struct {
  const uint8_t *s;
  size_t len;
} text;

static unsigned class_at(text t, size_t i, size_t *width) {
  if (i >= t.len) {
    *width = 0;
    return 0;
  }
  return classify(next(t.s, t.len, i, width));
}

static size_t run(text t, size_t i, unsigned want) {
  size_t w;
  while (i < t.len && (class_at(t, i, &w) & want))
    i += w;
  return i;
}

// The end of the pre-tokenizer match at i (pattern in tokenization_qwen4.py):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static size_t piece_end(text t, size_t i) {
  const uint8_t *s = t.s;
  // Contractions; (?i) lets s also match U+017F.
  if (s[i] == '\'' && i + 1 < t.len) {
    size_t w;
    uint32_t c = next(s, t.len, i + 1, &w);
    uint32_t lower = c < 128 && c >= 'A' && c <= 'Z' ? c + 32 : c;
    if (lower == 's' || lower == 't' || lower == 'm' || lower == 'd' ||
        c == 0x17F)
      return i + 1 + w;
    if (i + 2 < t.len) {
      uint32_t d = s[i + 2] >= 'A' && s[i + 2] <= 'Z' ? s[i + 2] + 32u : s[i + 2];
      if ((lower == 'r' && d == 'e') || (lower == 'v' && d == 'e') ||
          (lower == 'l' && d == 'l'))
        return i + 3;
    }
  }
  size_t w0, w1;
  unsigned c0 = class_at(t, i, &w0);
  // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  if (!(c0 & (NEWLINE | LETTER | NUMBER)) &&
      (class_at(t, i + w0, &w1) & (LETTER | MARK)))
    return run(t, i + w0, LETTER | MARK);
  if (c0 & (LETTER | MARK))
    return run(t, i, LETTER | MARK);
  if (c0 & NUMBER)
    return i + w0;
  //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  size_t j = i;
  if (s[j] == ' ')
    ++j;
  size_t w;
  unsigned c = class_at(t, j, &w);
  if (j < t.len && !(c & (SPACE | LETTER | MARK | NUMBER))) {
    while (j < t.len && !(class_at(t, j, &w) & (SPACE | LETTER | MARK | NUMBER)))
      j += w;
    while (j < t.len && (s[j] == '\r' || s[j] == '\n'))
      ++j;
    return j;
  }
  // Whitespace: \s*[\r\n]+, then \s+(?!\S), then \s+.
  size_t end = run(t, i, SPACE), last_newline = 0, last = i;
  for (size_t k = i; k < end; k += w) {
    class_at(t, k, &w);
    if (s[k] == '\r' || s[k] == '\n')
      last_newline = k + 1;
    last = k;
  }
  if (last_newline)
    return last_newline;
  if (end == t.len || last == i)
    return end;
  return last; // leave the last whitespace character for the next word
}

// tiktoken's byte_pair_merge over one piece.
typedef struct {
  size_t start;
  uint32_t rank;
} part;

static int merge(const qt_tokenizer *t, const uint8_t *p, size_t n,
                 qt_ids *out) {
  uint32_t whole = rank(t, p, n);
  if (whole != NO_RANK)
    return qt_ids_push(out, whole);
  part stack[64];
  part *parts = n + 1 <= 64 ? stack : malloc((n + 1) * sizeof *parts);
  if (!parts)
    return -1;
  size_t count = n + 1;
  for (size_t i = 0; i + 1 < n; ++i)
    parts[i] = (part){i, rank(t, p + i, 2)};
  parts[n - 1] = (part){n - 1, NO_RANK};
  parts[n] = (part){n, NO_RANK};
#define PAIR_RANK(i)                                                           \
  ((i) + 3 < count ? rank(t, p + parts[i].start,                               \
                          parts[(i) + 3].start - parts[i].start)               \
                   : NO_RANK)
  for (;;) {
    uint32_t best = NO_RANK;
    size_t at = 0;
    for (size_t i = 0; i + 1 < count; ++i)
      if (parts[i].rank < best) {
        best = parts[i].rank;
        at = i;
      }
    if (best == NO_RANK)
      break;
    if (at > 0)
      parts[at - 1].rank = PAIR_RANK(at - 1);
    parts[at].rank = PAIR_RANK(at);
    memmove(parts + at + 1, parts + at + 2, (count - at - 2) * sizeof *parts);
    --count;
  }
#undef PAIR_RANK
  int status = 0;
  for (size_t i = 0; i + 1 < count && !status; ++i)
    status = qt_ids_push(out, rank(t, p + parts[i].start,
                                   parts[i + 1].start - parts[i].start));
  if (parts != stack)
    free(parts);
  return status;
}

static int encode_ordinary(const qt_tokenizer *t, const uint8_t *s, size_t len,
                           qt_ids *out) {
  text x = {s, len};
  for (size_t i = 0; i < len;) {
    size_t end = piece_end(x, i);
    if (end <= i)
      end = i + 1;
    if (merge(t, s + i, end - i, out))
      return -1;
    i = end;
  }
  return 0;
}

// The longest special token's name at s[i], or -1.
static int32_t special_at(const qt_tokenizer *t, const uint8_t *s, size_t len,
                          size_t i) {
  int32_t found = -1;
  size_t best = 0;
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    size_t n;
    const uint8_t *name = qt_bytes(t, id, &n);
    if (n > best && i + n <= len && name[0] == s[i] &&
        !memcmp(name, s + i, n)) {
      found = (int32_t)id;
      best = n;
    }
  }
  return found;
}

int qt_encode(const qt_tokenizer *t, const char *data, size_t len,
              int allow_special, qt_ids *out) {
  const uint8_t *s = (const uint8_t *)data;
  if (!allow_special)
    return encode_ordinary(t, s, len, out);
  size_t start = 0;
  for (size_t i = 0; i < len; ++i) {
    if (s[i] != '<')
      continue;
    int32_t id = special_at(t, s, len, i);
    if (id < 0)
      continue;
    size_t n;
    qt_bytes(t, (uint32_t)id, &n);
    if (encode_ordinary(t, s + start, i - start, out) ||
        qt_ids_push(out, (uint32_t)id))
      return -1;
    i += n - 1;
    start = i + 1;
  }
  return encode_ordinary(t, s + start, len - start, out);
}
