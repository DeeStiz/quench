// Native chat protocols. See chat.h.
#include "chat_internal.h"

#include <math.h>
#include <stdarg.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

// OpenCode fingerprints cover the complete description, including
// whitespace. Leave custom text, other versions and all schemas untouched.
int qc_compact_tools(json_t *tools, int format) {
  static const struct {
    int format;
    const char *name;
    size_t bytes;
    uint64_t hash;
    const char *brief;
  } known[] = {
    // 2.6.3. Enable these only for the Glimmer prompt measured with this catalog.
    {QT_FORMAT_MUSE_GLIMMER, "question", 754, 0x6b8df9400ed62343ULL,
     "Ask only for decisions or clarification unavailable in context or code. "
     "Free text is automatic. Set multiple for multi-select. Put a recommended "
     "choice first with (Recommended) suffix."},
    {QT_FORMAT_MUSE_GLIMMER, "subagent", 1175, 0xe3fe1a253342a852ULL,
     "Start a background child with full instructions and fresh context or pass sessionID "
     "to resume or join. Returns sessionID immediately and sends a background-result "
     "each time idle. Work independently or announce launch and end turn. Never sleep, poll "
     "or proactively check. Use explore for read-only broad searches by excerpt, not audits. "
     "Use general for complex research and parallel multi-step tasks."},
    {QT_FORMAT_MUSE_GLIMMER, "execute", 1077, 0xfb7b7bb784d7aea0ULL,
     "Send plain JavaScript without wrappers. Fresh Code Mode per call. sessionID is the caller. "
     "Use fetch for HTTP. No imports, direct files, timers or sleep. Otherwise only tools from "
     "Code Mode catalog or search, with exact paths and signatures including bracket notation. "
     "Ignore outside tools. Await calls before exit or pending work is interrupted. Batch "
     "independent calls with Promise.allSettled, dependent ones in order. Prefer explicit "
     "return, else last expression."},
    // 2.5.1
    {QT_FORMAT_QWEN4, "question", 596, 0x7c485a5d42b69f08ULL,
     "Ask the user for clarification, preferences or decisions. Free text is automatic. "
     "Set multiple for multi-select. Put any recommended choice first with (Recommended) suffix."},
    {QT_FORMAT_QWEN4, "subagent", 1380, 0x2a1d4e7e8810e2efULL,
     "Start a background child with full instructions and fresh context or pass sessionID "
     "to resume or join. Returns sessionID immediately and sends a subagent background-result "
     "each time idle. Work independently or announce launch and end turn. Never sleep, poll "
     "or proactively check. Use explore for files, keywords and code questions with quick, "
     "medium or very thorough scope. Use general for complex research and parallel multi-step tasks."},
    {QT_FORMAT_QWEN4, "execute", 1025, 0x3e3d8ea6c99adea9ULL,
     "Send plain JavaScript without wrappers. Fresh Code Mode per call. Use fetch for HTTP. "
     "No imports, direct files, timers or sleep. Otherwise only tools from Code Mode catalog "
     "or search, with exact paths and signatures including bracket notation. Ignore outside "
     "tools. Await calls before exit or pending work is interrupted. Batch independent calls "
     "with Promise.allSettled, dependent ones in order. Prefer explicit return, else last expression."},
  };
  size_t i;
  json_t *tool;
  json_array_foreach(tools, i, tool) {
    json_t *fn = json_object_get(tool, "function");
    json_t *name = json_object_get(fn, "name");
    json_t *desc = json_object_get(fn, "description");
    for (size_t j = 0; j < sizeof known / sizeof *known; ++j) {
      if (format != known[j].format || json_string_length(desc) != known[j].bytes ||
          json_string_length(name) != strlen(known[j].name) ||
          strcmp(json_string_value(name), known[j].name))
        continue;
      const unsigned char *s = (const unsigned char *)json_string_value(desc);
      uint64_t hash = 1469598103934665603ULL;
      for (size_t k = 0; k < known[j].bytes; k++)
        hash = (hash ^ s[k]) * 1099511628211ULL;
      if (hash == known[j].hash &&
          json_object_set_new(fn, "description", json_string(known[j].brief))) return -1;
      break;
    }
  }
  return 0;
}

int qc_fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

int qc_buf_put(qc_buf *b, const void *data, size_t len) {
  if (b->len + len + 1 > b->capacity) {
    size_t capacity = b->capacity ? b->capacity : 256;
    while (capacity < b->len + len + 1)
      capacity *= 2;
    char *p = realloc(b->data, capacity);
    if (!p)
      return -1;
    b->data = p;
    b->capacity = capacity;
  }
  if (len)
    memcpy(b->data + b->len, data, len);
  b->len += len;
  b->data[b->len] = 0;
  return 0;
}

int qc_buf_puts(qc_buf *b, const char *s) { return qc_buf_put(b, s, strlen(s)); }

void qc_buf_free(qc_buf *b) {
  free(b->data);
  b->data = NULL;
  b->len = b->capacity = 0;
}

// ---- json.dumps ---------------------------------------------------------

int qc_dump_string(const char *s, size_t n, qc_buf *out) {
  int status = qc_buf_put(out, "\"", 1);
  size_t start = 0;
  for (size_t i = 0; i < n && !status; ++i) {
    unsigned char c = (unsigned char)s[i];
    const char *escape = NULL;
    char hex[8];
    switch (c) {
    case '"': escape = "\\\""; break;
    case '\\': escape = "\\\\"; break;
    case '\n': escape = "\\n"; break;
    case '\r': escape = "\\r"; break;
    case '\t': escape = "\\t"; break;
    case '\b': escape = "\\b"; break;
    case '\f': escape = "\\f"; break;
    default:
      if (c < 0x20) {
        snprintf(hex, sizeof hex, "\\u%04x", c);
        escape = hex;
      }
    }
    if (escape) {
      status = qc_buf_put(out, s + start, i - start) || qc_buf_puts(out, escape);
      start = i + 1;
    }
  }
  return status || qc_buf_put(out, s + start, n - start) ||
         qc_buf_put(out, "\"", 1);
}

// repr(float): the shortest digits that read back, fixed notation when the
// decimal exponent is in [-4, 16), else d.ddde+XX.
int qc_dump_real(double v, qc_buf *out) {
  if (isnan(v))
    return qc_buf_puts(out, "NaN");
  if (isinf(v))
    return qc_buf_puts(out, v > 0 ? "Infinity" : "-Infinity");
  char e[40];
  for (int p = 0; p < 17; ++p) {
    snprintf(e, sizeof e, "%.*e", p, v);
    if (strtod(e, NULL) == v)
      break;
  }
  // e: [-]d[.ddd]e[+-]XX
  const char *s = e;
  int negative = *s == '-';
  if (negative)
    ++s;
  char digits[24];
  size_t nd = 0;
  for (; *s && *s != 'e'; ++s)
    if (*s != '.')
      digits[nd++] = *s;
  int exponent = atoi(s + 1);
  while (nd > 1 && digits[nd - 1] == '0')
    --nd;
  char text[64];
  size_t k = 0;
  if (negative)
    text[k++] = '-';
  int point = exponent + 1; // digits before the decimal point
  if (point > -4 && point <= 16) {
    if (point <= 0) {
      text[k++] = '0';
      text[k++] = '.';
      for (int i = 0; i < -point; ++i)
        text[k++] = '0';
      for (size_t i = 0; i < nd; ++i)
        text[k++] = digits[i];
    } else {
      for (int i = 0; i < point; ++i)
        text[k++] = (size_t)i < nd ? digits[i] : '0';
      text[k++] = '.';
      if ((size_t)point < nd)
        for (size_t i = (size_t)point; i < nd; ++i)
          text[k++] = digits[i];
      else
        text[k++] = '0';
    }
    text[k] = 0;
  } else {
    text[k++] = digits[0];
    if (nd > 1) {
      text[k++] = '.';
      for (size_t i = 1; i < nd; ++i)
        text[k++] = digits[i];
    }
    snprintf(text + k, sizeof text - k, "e%c%02d", exponent < 0 ? '-' : '+',
             exponent < 0 ? -exponent : exponent);
  }
  return qc_buf_puts(out, text);
}

int qc_cmp_json_kv(const void *a, const void *b) {
  const qc_json_kv *x = a, *y = b;
  size_t n = x->len < y->len ? x->len : y->len;
  int c = n ? memcmp(x->key, y->key, n) : 0;
  if (c)
    return c;
  return x->len < y->len ? -1 : (x->len > y->len ? 1 : 0);
}

int qc_dump_json(const json_t *v, qc_buf *out, int compact, int sort_keys) {
  char number[32];
  const char *comma = compact ? "," : ", ";
  size_t comma_len = compact ? 1 : 2;
  const char *colon = compact ? ":" : ": ";
  size_t colon_len = compact ? 1 : 2;
  switch (json_typeof(v)) {
  case JSON_OBJECT: {
    int status = qc_buf_put(out, "{", 1);
    if (sort_keys) {
      size_t count = json_object_size(v);
      qc_json_kv stack[32];
      qc_json_kv *entries = count <= 32 ? stack : malloc(count * sizeof *entries);
      if (!entries)
        return -1;
      size_t k = 0;
      const char *key;
      size_t key_len;
      json_t *item;
      json_object_keylen_foreach((json_t *)v, key, key_len, item)
        entries[k++] = (qc_json_kv){key, key_len, item};
      if (k > 1)
        qsort(entries, k, sizeof *entries, qc_cmp_json_kv);
      for (size_t i = 0; i < k && !status; ++i)
        status = (i && qc_buf_put(out, comma, comma_len)) ||
                 qc_dump_string(entries[i].key, entries[i].len, out) ||
                 qc_buf_put(out, colon, colon_len) ||
                 qc_dump_json(entries[i].val, out, compact, sort_keys);
      if (entries != stack)
        free(entries);
    } else {
      int first = 1;
      const char *key;
      size_t key_len;
      json_t *item;
      json_object_keylen_foreach((json_t *)v, key, key_len, item) {
        status = status || (!first && qc_buf_put(out, comma, comma_len)) ||
                 qc_dump_string(key, key_len, out) ||
                 qc_buf_put(out, colon, colon_len) ||
                 qc_dump_json(item, out, compact, 0);
        first = 0;
      }
    }
    return status || qc_buf_put(out, "}", 1);
  }
  case JSON_ARRAY: {
    int status = qc_buf_put(out, "[", 1);
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)v, i, item)
      status = status || (i && qc_buf_put(out, comma, comma_len)) ||
               qc_dump_json(item, out, compact, sort_keys);
    return status || qc_buf_put(out, "]", 1);
  }
  case JSON_STRING:
    return qc_dump_string(json_string_value(v), json_string_length(v), out);
  case JSON_INTEGER:
    snprintf(number, sizeof number, "%lld", (long long)json_integer_value(v));
    return qc_buf_puts(out, number);
  case JSON_REAL:
    return qc_dump_real(json_real_value(v), out);
  case JSON_TRUE:
    return qc_buf_puts(out, "true");
  case JSON_FALSE:
    return qc_buf_puts(out, "false");
  case JSON_NULL:
    return qc_buf_puts(out, "null");
  }
  return -1;
}

int qc_dumps(const json_t *v, qc_buf *out) { return qc_dump_json(v, out, 0, 0); }

void qc_seg_add(qc_segments *s, const char *text, size_t len, int special) {
  if (s->failed || !len)
    return;
  if (s->count == s->capacity) {
    size_t capacity = s->capacity ? s->capacity * 2 : 64;
    qc_segment *items = realloc(s->items, capacity * sizeof *items);
    if (!items) {
      s->failed = qc_fail(s->error, s->error_size, "out of memory");
      return;
    }
    s->items = items;
    s->capacity = capacity;
  }
  char *copy = malloc(len + 1);
  if (!copy) {
    s->failed = qc_fail(s->error, s->error_size, "out of memory");
    return;
  }
  memcpy(copy, text, len);
  copy[len] = 0;
  s->items[s->count++] = (qc_segment){copy, len, special};
}

void qc_seg_sp(qc_segments *s, const char *text) { qc_seg_add(s, text, strlen(text), 1); }
void qc_seg_dt(qc_segments *s, const char *text, size_t len) { qc_seg_add(s, text, len, 0); }

int qc_seg_bad(qc_segments *s, const char *format, ...) {
  if (!s->failed) {
    va_list args;
    va_start(args, format);
    vsnprintf(s->error, s->error_size, format, args);
    va_end(args);
  }
  s->failed = -1;
  return -1;
}

// _as_text: strings as they are, anything else as json.dumps.
void qc_seg_as_text(qc_segments *s, const json_t *v, qc_buf *out) {
  if (json_is_string(v)) {
    if (qc_buf_put(out, json_string_value(v), json_string_length(v)))
      qc_seg_bad(s, "out of memory");
  } else if (qc_dumps(v, out)) {
    qc_seg_bad(s, "out of memory");
  }
}

void qc_seg_dt_value(qc_segments *s, const json_t *v) {
  qc_buf b = {0};
  qc_seg_as_text(s, v, &b);
  qc_seg_dt(s, b.data, b.len);
  qc_buf_free(&b);
}

const char *qc_role_of(const json_t *m) {
  return json_string_value(json_object_get(m, "role"));
}

// str.isspace() for the code point starting at p (len bytes left); returns
// its byte width or 0.
size_t qc_space_width(const unsigned char *p, size_t len) {
  if (!len)
    return 0;
  unsigned c = p[0];
  if ((c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20))
    return 1;
  if (c == 0xC2 && len >= 2 && (p[1] == 0x85 || p[1] == 0xA0))
    return 2;
  if (c == 0xE1 && len >= 3 && p[1] == 0x9A && p[2] == 0x80)
    return 3; // U+1680
  if (c == 0xE2 && len >= 3) {
    unsigned v = (unsigned)(p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    unsigned cp = 0x2000 | v;
    if (p[1] == 0x80 && ((cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
                         cp == 0x2029 || cp == 0x202F))
      return 3;
    if (p[1] == 0x81 && p[2] == 0x9F)
      return 3; // U+205F
  }
  if (c == 0xE3 && len >= 3 && p[1] == 0x80 && p[2] == 0x80)
    return 3; // U+3000
  return 0;
}

void qc_lstrip(qc_segment *g) {
  size_t i = 0, w;
  while ((w = qc_space_width((unsigned char *)g->text + i, g->len - i)))
    i += w;
  memmove(g->text, g->text + i, g->len - i + 1);
  g->len -= i;
}

// The length without trailing whitespace.
size_t qc_rstripped(const char *text, size_t len) {
  size_t end = len;
  for (;;) {
    size_t back = 0;
    for (size_t k = 1; k <= 3 && k <= end; ++k) {
      unsigned char c = (unsigned char)text[end - k];
      if ((c & 0xC0) != 0x80) {
        if (qc_space_width((const unsigned char *)text + end - k, k) == k)
          back = k;
        break;
      }
    }
    if (!back)
      return end;
    end -= back;
  }
}

void qc_rstrip(qc_segment *g) {
  g->len = qc_rstripped(g->text, g->len);
  g->text[g->len] = 0;
}

void qc_strip_copy(const char *text, size_t len, qc_buf *out, qc_segments *s) {
  size_t i = 0, w;
  while ((w = qc_space_width((const unsigned char *)text + i, len - i)))
    i += w;
  size_t end = qc_rstripped(text + i, len - i);
  if (qc_buf_put(out, text + i, end))
    qc_seg_bad(s, "out of memory");
}

void qc_reasoning_text(qc_segments *s, const json_t *r, qc_buf *out) {
  if (!r || json_is_null(r))
    return;
  if (json_is_array(r)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)r, i, part) {
      json_t *type = json_object_get(part, "type");
      if (json_is_string(part)) {
        qc_seg_as_text(s, part, out);
      } else if (json_is_object(part) &&
                 (!type || json_is_null(type) ||
                  (json_is_string(type) && !strcmp(json_string_value(type), "text")))) {
        json_t *text = json_object_get(part, "text");
        if (text)
          qc_seg_as_text(s, text, out);
      } else {
        qc_seg_as_text(s, part, out);
      }
    }
    return;
  }
  qc_seg_as_text(s, r, out);
}

int qc_content_parts(qc_segments *s, const json_t *value, qc_buf *b, int images) {
  if (json_is_string(value))
    return qc_buf_put(b, json_string_value(value), json_string_length(value));
  if (!value || json_is_null(value))
    return 0;
  if (!json_is_array(value))
    return qc_seg_bad(s, "message content must be text");
  // Normalize OpenAI text parts to the model's text-only template.
  size_t i;
  json_t *part;
  json_array_foreach((json_t *)value, i, part) {
    const char *type = json_string_value(json_object_get(part, "type"));
    const json_t *text = json_object_get(part, "text");
    if (images && type && (!strcmp(type, "image_url") || !strcmp(type, "image")) &&
        json_object_get(part, type)) {
      if (qc_buf_puts(b, "<|vision_start|><|image_pad|><|vision_end|>")) return -1;
      continue;
    }
    if (!type || strcmp(type, "text") || !json_is_string(text))
      return qc_seg_bad(s, "only text content parts are supported");
    if (qc_buf_put(b, json_string_value(text), json_string_length(text)))
      return -1;
  }
  return 0;
}

static void loop_sentence(qc_loop *l) {
  char words[512];
  size_t n = 0;
  uint32_t count = 0;
  for (size_t i = 0; i < l->len; ++i) {
    unsigned char c = (unsigned char)l->sentence[i];
    if (c < 128 && isalnum(c)) {
      if (!n || words[n - 1] == ' ')
        ++count;
      words[n++] = (char)tolower(c);
    } else if (n && words[n - 1] != ' ') {
      words[n++] = ' ';
    }
  }
  // Detect three or more whole repetitions before the 40-sentence guard.
  // Ignore code, numbers, truncated lines and short phrases.
  if (l->detect_cycles && l->len) {
    if (l->nonprose || count < 5 || l->len >= sizeof l->sentence) {
      l->recent_count = 0;
    } else {
      uint64_t hash = 1469598103934665603ull;
      for (size_t i = 0; i < l->len; ++i)
        hash = (hash ^ (unsigned char)l->sentence[i]) * 1099511628211ull;
      unsigned cap = sizeof l->recent / sizeof *l->recent;
      l->recent[l->recent_count++ % cap] = hash;
      for (unsigned period = 1; period <= 8; period++) {
        unsigned window = period <= 4 ? 12 : 3 * period;
        if (l->recent_count < window) break;
        unsigned j = period;
        for (; j < window; j++) {
          unsigned pos = l->recent_count - window + j;
          if (l->recent[pos % cap] != l->recent[(pos - period) % cap]) break;
        }
        if (j == window) l->cycle = 1;
      }
    }
    l->nonprose = 0;
  }
  l->len = 0;
  if (count < 2)
    return;
  while (n && words[n - 1] == ' ')
    --n;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ (unsigned char)words[i]) * 1099511628211ull;
  h |= 1; // 0 marks an empty slot
  int seen = 0;
  uint32_t slot = (uint32_t)(h >> 40) % QC_LOOP_SET;
  while (l->set[slot] && !(seen = l->set[slot] == h))
    slot = (slot + 1) % QC_LOOP_SET;
  if (!seen && l->set_count < QC_LOOP_SET * 3 / 4)
    l->set[slot] = h, ++l->set_count;
  uint32_t at = l->sentences++ % QC_LOOP_WINDOW;
  if (l->sentences > QC_LOOP_WINDOW)
    l->repeats -= l->ring[at];
  l->ring[at] = (uint8_t)seen;
  l->repeats += (uint32_t)seen;
  if (l->sentences >= QC_LOOP_WINDOW && l->repeats >= QC_LOOP_REPEATS)
    l->looping = 1;
}

int qc_loop_feed(qc_loop *l, const char *text, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    char c = text[i];
    if (c == '\n' || ((c == ' ' || c == '\t' || c == '\r') &&
                      (l->last == '.' || l->last == '!' || l->last == '?'))) {
      loop_sentence(l);
    } else if (l->len < sizeof l->sentence) {
      if (l->detect_cycles && !isalpha((unsigned char)c) &&
          !strchr(" .,!?'-", c)) l->nonprose = 1;
      l->sentence[l->len++] = c;
    }
    l->last = c;
  }
  return l->looping;
}

int qc_loop_feed_id(qc_loop *l, uint32_t id, int in_reasoning) {
  if (!l)
    return 0;
  l->tok_ring[l->tok_count & 511u] = id;
  uint32_t n = ++l->tok_count;
  uint32_t min_win = in_reasoning ? 128u : 384u;
  uint32_t min_reps = in_reasoning ? 6u : 8u;
  if (n < min_win)
    return 0;
  uint32_t last = n - 1u;
  for (uint32_t p = 1u; p <= 64u; ++p) {
    uint32_t w = p * min_reps;
    if (w < min_win)
      w = min_win;
    if (w > 512u || n < w)
      continue;
    if (l->tok_ring[last & 511u] != l->tok_ring[(last - p) & 511u])
      continue;
    uint32_t ok = 1u;
    for (uint32_t k = 1u; k < w - p; ++k) {
      if (l->tok_ring[(last - k) & 511u] !=
          l->tok_ring[(last - k - p) & 511u]) {
        ok = 0u;
        break;
      }
    }
    if (ok) {
      l->tok_loop = 1;
      return 1;
    }
  }
  return 0;
}

// The length of the longest prefix of s that ends on a whole UTF-8 character.
static size_t complete(const char *s, size_t n) {
  size_t i = n;
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    unsigned char c = (unsigned char)s[n - back];
    if ((c & 0xC0) == 0x80)
      continue;
    size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    if (need > back)
      i = n - back;
    break;
  }
  return i;
}

// The bytes of the UTF-8 character at s, or 0. Byte tokens can also spell
// overlong forms, surrogates and code points past U+10FFFF, which a JSON
// writer refuses.
static size_t utf8_width(const char *s, size_t n) {
  const unsigned char *u = (const unsigned char *)s;
  size_t need = u[0] < 0x80 ? 1 : u[0] < 0xC2 ? 0 : u[0] < 0xE0 ? 2 : u[0] < 0xF0 ? 3
                : u[0] < 0xF5 ? 4 : 0;
  if (!need || need > n)
    return 0;
  for (size_t k = 1; k < need; ++k)
    if ((u[k] & 0xC0) != 0x80)
      return 0;
  if ((u[0] == 0xE0 && u[1] < 0xA0) || (u[0] == 0xED && u[1] > 0x9F) ||
      (u[0] == 0xF0 && u[1] < 0x90) || (u[0] == 0xF4 && u[1] > 0x8F))
    return 0;
  return need;
}

// Appends text that goes into JSON, with U+FFFD for each invalid byte.
static int put_text(qc_buf *out, const char *s, size_t n) {
  int status = 0;
  for (size_t i = 0; i < n && !status;) {
    size_t width = utf8_width(s + i, n - i);
    status = width ? qc_buf_put(out, s + i, width) : qc_buf_puts(out, "\xEF\xBF\xBD");
    i += width ? width : 1;
  }
  return status;
}

static void deliver(qc_parser *p, const char *s, size_t n) {
  if (!n)
    return;
  void (*to)(void *, const char *, size_t) =
      p->state == QC_REASONING ? p->sink.reasoning : p->sink.content;
  if (!to)
    return;
  qc_buf clean = {0};
  put_text(&clean, s, n);
  to(p->sink.context, clean.data, clean.len);
  qc_buf_free(&clean);
}

void qc_parser_flush(qc_parser *p, int all) {
  size_t n = all ? p->held.len : complete(p->held.data, p->held.len);
  deliver(p, p->held.data, n);
  memmove(p->held.data, p->held.data + n, p->held.len - n);
  p->held.len -= n;
}

int qc_str_prefix(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  return n >= k && !memcmp(s, word, k);
}

static const char *type_name(const char *name) {
  static const char *const names[] = {"string", "integer", "number", "boolean",
                                      "object", "array",   "null"};
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    if (!strcasecmp(name, names[i]))
      return names[i];
  return "other";
}

// _schema_type
static const char *schema_type(const json_t *schema) {
  if (!json_is_object(schema))
    return NULL;
  const json_t *direct = json_object_get(schema, "type");
  if (json_is_string(direct))
    return type_name(json_string_value(direct));
  if (json_is_array(direct)) {
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)direct, i, item)
      if (json_is_string(item) && strcmp(json_string_value(item), "null"))
        return type_name(json_string_value(item));
    return "null";
  }
  static const char *const unions[] = {"anyOf", "oneOf"};
  for (int u = 0; u < 2; ++u) {
    const json_t *choices = json_object_get(schema, unions[u]);
    if (json_is_array(choices)) {
      size_t i;
      json_t *choice;
      json_array_foreach((json_t *)choices, i, choice) {
        const char *k = schema_type(choice);
        if (k && strcmp(k, "null"))
          return k;
      }
      return NULL;
    }
  }
  if (json_object_get(schema, "properties"))
    return "object";
  if (json_object_get(schema, "items"))
    return "array";
  const json_t *values = json_object_get(schema, "enum");
  if (json_is_array(values)) {
    int any = 0, strings = 1, bools = 1, ints = 1, numbers = 1;
    size_t i;
    json_t *v;
    json_array_foreach((json_t *)values, i, v) {
      if (json_is_null(v))
        continue;
      any = 1;
      strings &= json_is_string(v);
      bools &= json_is_boolean(v);
      ints &= json_is_integer(v);
      numbers &= json_is_number(v);
    }
    if (!any)
      return "null";
    return strings ? "string" : bools ? "boolean" : ints ? "integer"
           : numbers ? "number" : NULL;
  }
  return NULL;
}

// _decode_value: a new reference.
static int allows_null(const json_t *schema) {
  static const char *const unions[] = {"anyOf", "oneOf"};
  const json_t *type = json_object_get(schema, "type"), *one = json_object_get(schema, "const");
  const json_t *values = json_object_get(schema, "enum");
  size_t i;
  json_t *v;
  int listed = 0;
  json_array_foreach((json_t *)values, i, v)
    listed |= json_is_null(v);
  if ((one && !json_is_null(one)) || (values && !listed))
    return 0;
  if (json_is_string(type))
    return !strcmp(json_string_value(type), "null");
  json_array_foreach((json_t *)type, i, v)
    if (json_is_string(v) && !strcmp(json_string_value(v), "null"))
      return 1;
  if (type)
    return 0;
  for (int k = 0; k < 2; ++k)
    json_array_foreach(json_object_get(schema, unions[k]), i, v)
      if (allows_null(v))
        return 1;
  return one || listed;
}

json_t *qc_decode_value_json(const char *raw, size_t n, const json_t *schema) {
  // An optional text argument is left out by writing null.
  if (n == 4 && !memcmp(raw, "null", 4) && allows_null(schema))
    return json_null();
  const char *kind = schema_type(schema);
  if (kind && !strcmp(kind, "string"))
    return json_stringn(raw, n);
  json_error_t e;
  json_t *v = json_loadb(raw, n, JSON_DECODE_ANY | JSON_ALLOW_NUL, &e);
  if (!v)
    return json_stringn(raw, n);
  int keep = 1;
  if (!kind) {
  } else if (!strcmp(kind, "integer")) {
    if (json_is_real(v)) {
      double d = json_real_value(v);
      if (d == floor(d) && fabs(d) < 9.2e18) {
        json_decref(v);
        return json_integer((json_int_t)d);
      }
      keep = 0;
    } else {
      keep = json_is_integer(v);
    }
  } else if (!strcmp(kind, "number")) {
    keep = json_is_number(v);
  } else if (!strcmp(kind, "boolean")) {
    keep = json_is_boolean(v);
  } else if (!strcmp(kind, "object")) {
    keep = json_is_object(v);
  } else if (!strcmp(kind, "array")) {
    keep = json_is_array(v);
  } else if (!strcmp(kind, "null")) {
    keep = json_is_null(v);
  }
  if (keep)
    return v;
  json_decref(v);
  return json_stringn(raw, n);
}

const json_t *qc_tool_properties(const json_t *tools, const char *name) {
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    const char *type = json_string_value(json_object_get(tool, "type"));
    if (!type || strcmp(type, "function"))
      continue;
    json_t *function = json_object_get(tool, "function");
    const char *fname = json_string_value(json_object_get(function, "name"));
    if (!fname || strcmp(fname, name))
      continue;
    json_t *props = json_object_get(json_object_get(function, "parameters"),
                                    "properties");
    return json_is_object(props) ? props : NULL;
  }
  return NULL;
}

const char *qc_str_find(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  for (size_t i = 0; i + k <= n; ++i)
    if (!memcmp(s + i, word, k))
      return s + i;
  return NULL;
}

// Map successive offsets in the LF-normalized markup back to the original
// buffer. A CRLF maps to the start of its CR, so it is excluded when it is
// the separator after a value and preserved when it is inside a value.
static size_t xml_source_offset(const qc_buf *source, size_t target,
                                size_t *normalized, size_t *original) {
  while (*normalized < target && *original < source->len) {
    if (source->data[*original] == '\r' && *original + 1 < source->len &&
        source->data[*original + 1] == '\n')
      ++*original;
    ++*original;
    ++*normalized;
  }
  return *original;
}

// Shared XML tool-call reader used by Qwen4 and Nemotron-H.
int qc_xml_read_call(qc_parser *p,
                     json_t *(*decode_fn)(const char *, size_t, const json_t *),
                     int map_crlf) {
  // Normalize markup for matching, optionally mapping values back to the source.
  qc_buf text = {0};
  for (size_t i = 0; i < p->call.len; ++i) {
    if (p->call.data[i] == '\r' && i + 1 < p->call.len && p->call.data[i + 1] == '\n')
      continue;
    if (qc_buf_put(&text, p->call.data + i, 1)) {
      qc_buf_free(&text);
      return -1;
    }
  }
  size_t normalized = 0, original = 0;
  const char *s = text.data ? text.data : "";
  size_t n = text.len;
  int status = -1;
  if (!qc_str_prefix(s, n, "\n<function=")) {
    qc_buf_free(&text);
    return -1;
  }
  const char *name = s + 11, *name_end = qc_str_find(name, n - 11, ">\n");
  const char *close = NULL;
  if (name_end && n >= 12 && !memcmp(s + n - 12, "</function>\n", 12))
    close = s + n - 12;
  if (name_end && close && close >= name_end + 2) {
    const char *body = name_end + 2;
    size_t body_len = (size_t)(close - body);
    qc_buf nm = {0};
    qc_strip_copy(name, (size_t)(name_end - name), &nm, &(qc_segments){0});
    if (nm.len) {
      const json_t *schemas = qc_tool_properties(p->tools, nm.data);
      json_t *arguments = json_object();
      for (size_t i = 0; i < body_len;) {
        const char *open = qc_str_find(body + i, body_len - i, "<parameter=");
        if (!open)
          break;
        size_t at = (size_t)(open - body);
        if (at && body[at - 1] != '\n') {
          i = at + 1;
          continue;
        }
        const char *key = open + 11;
        const char *key_end = qc_str_find(key, body_len - (size_t)(key - body), ">\n");
        if (!key_end)
          break;
        const char *value = key_end + 2;
        const char *value_end =
            qc_str_find(value, body_len - (size_t)(value - body), "\n</parameter>");
        if (!value_end) {
          i = at + 1;
          continue;
        }
        qc_buf k = {0};
        qc_buf_put(&k, key, (size_t)(key_end - key));
        const char *raw = value;
        size_t raw_len = (size_t)(value_end - value);
        if (map_crlf) {
          size_t begin = xml_source_offset(&p->call, (size_t)(value - s),
                                           &normalized, &original);
          size_t end = xml_source_offset(&p->call, (size_t)(value_end - s),
                                         &normalized, &original);
          raw = p->call.data + begin;
          raw_len = end - begin;
        }
        json_object_set_new(arguments, k.data ? k.data : "",
                            decode_fn(raw, raw_len,
                                      json_object_get(schemas, k.data ? k.data : "")));
        qc_buf_free(&k);
        i = (size_t)(value_end - body) + 13;
      }
      qc_buf args = {0};
      qc_dumps(arguments, &args);
      if (p->sink.tool_call)
        p->sink.tool_call(p->sink.context, nm.data, args.data ? args.data : "{}");
      ++p->calls;
      qc_buf_free(&args);
      json_decref(arguments);
      status = 0;
    }
    qc_buf_free(&nm);
  }
  qc_buf_free(&text);
  return status;
}


// ---- Per-provider chat protocol dispatch ---------------------------------

// One chat protocol per family, indexed by the tokenizer's format (qd_arch).
// A tokenizer with no chat family (QT_FORMAT_PLAIN) has no entry: chat
// refuses it instead of borrowing another family's template.
static const qc_chat_ops *const k_chat_ops[QD_ARCH_COUNT] = {
    [QD_ARCH_QWEN4] = &qc_qwen4_chat_ops,
    [QD_ARCH_INKLING2] = &qc_inkling2_chat_ops,
    [QD_ARCH_NEMOTRON_H] = &qc_nemotron_h_chat_ops,
    [QD_ARCH_QWEN35] = &qc_qwen35_chat_ops,
    [QD_ARCH_GEMMA4] = &qc_gemma4_chat_ops,
    [QD_ARCH_MISTRAL5] = &qc_mistral5_chat_ops,
    [QD_ARCH_MUSE_GLIMMER] = &qc_muse_glimmer_chat_ops,
    [QD_ARCH_LFM3] = &qc_lfm3_chat_ops,
    [QD_ARCH_DORY2] = &qc_dory2_chat_ops,
    [QD_ARCH_QWEN3] = &qc_qwen3_chat_ops,
    [QD_ARCH_LLAMA] = &qc_llama_chat_ops,
    [QD_ARCH_GLM] = &qc_glm_chat_ops,
    [QD_ARCH_GPT_OSS] = &qc_gpt_oss_chat_ops,
    [QD_ARCH_MISTRAL4] = &qc_mistral4_chat_ops,
    [QD_ARCH_QWEN4_EXP] = &qc_qwen4_exp_chat_ops,
};

const qc_chat_ops *qc_chat_ops_for_format(int format) {
  return format > QD_ARCH_UNKNOWN && format < QD_ARCH_COUNT ? k_chat_ops[format]
                                                           : NULL;
}

static const qc_chat_ops *chat_ops_for(const qt_tokenizer *t) {
  if (!t)
    return NULL;
  if (qt_format(t) == QT_FORMAT_QWEN35 && (qt_quirks(t) & QD_TOK_QWEN3_NEXT))
    return &qc_qwen3_chat_ops;
  return qc_chat_ops_for_format(qt_format(t));
}

int qc_has_chat(const qt_tokenizer *t) { return chat_ops_for(t) != NULL; }

int qc_prepare(const qt_tokenizer *t, char *error, size_t size) {
  const qc_chat_ops *ops = chat_ops_for(t);
  return ops && ops->prepare ? ops->prepare(t, error, size) : 0;
}

static int no_chat(char *error, size_t size) {
  return qc_fail(error, size,
                 "this tokenizer has no known chat format (its config.json "
                 "names no supported model family)");
}

uint32_t qc_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  const qc_chat_ops *ops = chat_ops_for(t);
  return ops ? ops->stop_ids(t, stops) : 0;
}

uint32_t qc_reply_start(const qt_tokenizer *t, const uint32_t *ids, uint32_t count) {
  // ChatML (Qwen, LFM), GLM and Harmony. Text that spells one isn't that token. Models whose
  // prompt ends right at the marker (DeepSeek-R1) or without a thought need none.
  const char *const openers[] = {qt_format(t) == QD_ARCH_GPT_OSS ? "<|start|>" : "<|im_start|>",
                                 "<|assistant|>"};
  uint32_t start = 0;
  for (size_t k = 0; k < sizeof openers / sizeof *openers; ++k) {
    int32_t opener = qt_special(t, openers[k]);
    for (uint32_t i = count; opener >= 0 && i-- > start + 1;)
      if (ids[i] == (uint32_t)opener)
        start = i;
  }
  return start;
}

uint32_t qc_reasoning_close_id(const qt_tokenizer *t) {
  const qc_chat_ops *ops = chat_ops_for(t);
  return ops ? ops->reasoning_close_id(t) : UINT32_MAX;
}

// Only independently encoded segments are reusable. Keep a copy of the IDs:
// callers may rewrite the output for media or release it after rendering.
typedef struct qc_cached_segment {
  size_t len, count;
  int special;
  uint32_t ids[]; // followed by len bytes of rendered text
} qc_cached_segment;

enum { CACHE_BYTES = 2 * 1024 * 1024, CACHE_SEGMENTS = 4096 };

void qc_segment_cache_clear(qc_segment_cache *cache) {
  for (size_t i = 0; i < cache->count; ++i)
    free(cache->items[i]);
  free(cache->items);
  *cache = (qc_segment_cache){0};
}

static int append_cached(qt_ids *ids, const qc_cached_segment *old) {
  if (old->count > SIZE_MAX / sizeof(uint32_t) - ids->count)
    return -1;
  size_t end = ids->count + old->count;
  if (end > ids->capacity) {
    size_t capacity = end <= SIZE_MAX / sizeof(uint32_t) / 2 ? end * 2 : end;
    uint32_t *p = realloc(ids->ids, capacity * sizeof *p);
    if (!p)
      return -1;
    ids->ids = p;
    ids->capacity = capacity;
  }
  memcpy(ids->ids + ids->count, old->ids, old->count * sizeof(uint32_t));
  ids->count = end;
  return 0;
}

static qc_cached_segment *remember(const qc_segment *g, const qt_ids *ids,
                                    size_t start, size_t *left) {
  size_t n = ids->count - start;
  if (!n || *left < sizeof(qc_cached_segment) ||
      g->len > *left - sizeof(qc_cached_segment) ||
      n > (*left - sizeof(qc_cached_segment) - g->len) / sizeof(uint32_t))
    return NULL;
  size_t size = sizeof(qc_cached_segment) + g->len + n * sizeof(uint32_t);
  qc_cached_segment *item = malloc(size);
  if (item) {
    *item = (qc_cached_segment){g->len, n, g->special};
    memcpy(item->ids, ids->ids + start, n * sizeof(uint32_t));
    memcpy(item->ids + n, g->text, g->len);
    *left -= size;
  }
  return item;
}

int qc_render_segments(const qt_tokenizer *t, qc_segments *s, qt_ids *ids,
                       qc_buf *text) {
  int status = s->failed;
  qc_segment_cache *cache = s->cache;
  if (cache && cache->tokenizer != t)
    qc_segment_cache_clear(cache);
  qc_segment_cache next = {.tokenizer = t};
  if (cache && !status && s->count && s->count <= CACHE_SEGMENTS) {
    next.items = calloc(s->count, sizeof *next.items);
    if (next.items)
      next.count = s->count;
  }
  size_t left = CACHE_BYTES - next.count * sizeof *next.items;
  for (size_t i = 0; i < s->count; ++i) {
    qc_segment *g = &s->items[i];
    qc_cached_segment *old = cache && i < cache->count ? cache->items[i] : NULL;
    size_t start = ids->count;
    if (!status && old && old->special == g->special && old->len == g->len &&
        !memcmp(old->ids + old->count, g->text, g->len)) {
      if (append_cached(ids, old))
        status = qc_fail(s->error, s->error_size, "out of memory");
      next.reused += old->count;
      size_t size = sizeof *old + old->len + old->count * sizeof(uint32_t);
      if (next.items && size <= left) {
        next.items[i] = old;
        cache->items[i] = NULL;
        left -= size;
      }
    } else if (!status) {
      if (qt_encode(t, g->text, g->len, g->special, ids))
        status = qc_fail(s->error, s->error_size, "out of memory");
      else if (next.items)
        next.items[i] = remember(g, ids, start, &left);
    }
    if (!status && text && qc_buf_put(text, g->text, g->len))
      status = qc_fail(s->error, s->error_size, "out of memory");
    free(g->text);
  }
  if (cache) {
    qc_segment_cache_clear(cache);
    if (status)
      qc_segment_cache_clear(&next);
    *cache = next;
  }
  free(s->items);
  s->items = NULL;
  s->count = s->capacity = 0;
  return status ? -1 : 0;
}

int qc_render_prompt_buf(const qt_tokenizer *t, qc_segments *s, qc_buf *prompt,
                         qt_ids *ids, qc_buf *text) {
  int st = qt_encode(t, prompt->data, prompt->len, 1, ids) ||
           (text && qc_buf_put(text, prompt->data, prompt->len));
  if (st && !s->failed)
    return qc_fail(s->error, s->error_size, "cannot render chat prompt");
  return st ? -1 : 0;
}

int qc_render(const qt_tokenizer *t, const json_t *messages,
              const json_t *tools, const qc_options *o, qt_ids *ids,
              qc_buf *text, char *error, size_t error_size) {
  qc_segments s = {.cache = o->cache, .error = error, .error_size = error_size};
  if (o->effort < QC_EFFORT_OFF || o->effort > QC_EFFORT_XHIGH)
    return qc_fail(error, error_size, "invalid reasoning effort");
  const qc_chat_ops *ops = chat_ops_for(t);
  if (!ops)
    return no_chat(error, error_size);
  int st = ops->render(t, &s, messages, tools, o, ids, text);
  if (st && !s.failed)
    return qc_fail(error, error_size, "cannot render chat prompt");
  return st ? -1 : 0;
}

int qc_read_call(qc_parser *p) {
  // Mistral 5 marks where the arguments start. The mark moves with the text.
  size_t len = p->call.len, split = p->call_split < len ? p->call_split : len;
  qc_buf clean = {0};
  int status = len ? put_text(&clean, p->call.data, split) : 0;
  size_t moved = clean.len;
  if (len && !status)
    status = put_text(&clean, p->call.data + split, len - split);
  if (p->call_split != SIZE_MAX)
    p->call_split = moved;
  qc_buf_free(&p->call);
  p->call = clean;
  return status || !p->ops->read_call ? -1 : p->ops->read_call(p);
}

uint32_t qc_special_id(const qt_tokenizer *t, const char *name) {
  int32_t id = qt_special(t, name);
  return id >= 0 ? (uint32_t)id : UINT32_MAX;
}

void qc_parser_init_xml(qc_parser *p, const qt_tokenizer *t, int in_reasoning,
                        const char *eos_token) {
  p->state = in_reasoning ? QC_REASONING : QC_CONTENT;
  p->think_open = qc_special_id(t, "<think>");
  p->think_close = qc_special_id(t, "</think>");
  p->call_open = qc_special_id(t, "<tool_call>");
  p->call_close = qc_special_id(t, "</tool_call>");
  p->im_end = qc_special_id(t, "<|im_end|>");
  p->eos = qc_special_id(t, eos_token);
}

qc_parser *qc_parser_new(const qt_tokenizer *t, const json_t *tools,
                         int in_reasoning, qc_sink sink) {
  if (!chat_ops_for(t))
    return NULL;
  qc_parser *p = calloc(1, sizeof *p);
  if (!p)
    return NULL;
  p->t = t;
  p->ops = chat_ops_for(t);
  p->tools = tools ? json_incref((json_t *)tools) : NULL;
  p->sink = sink;
  p->ops->parser_init(p, t, in_reasoning);
  return p;
}

void qc_parser_free(qc_parser *p) {
  if (!p)
    return;
  json_decref(p->tools);
  qc_buf_free(&p->held);
  qc_buf_free(&p->call);
  free(p);
}

int qc_parser_in_call(const qc_parser *p) { return p->state == QC_CALL; }

uint32_t qc_parser_reasoning_tokens(const qc_parser *p) {
  return p->reasoning_tokens;
}

int qc_parser_in_reasoning(const qc_parser *p) {
  return p->state == QC_REASONING;
}

int qc_parser_push_default(qc_parser *p, uint32_t id) {
  if (id == p->im_end || id == p->eos)
    return 1;
  if (p->state == QC_REASONING && id == p->think_close) {
    qc_parser_flush(p, 1);
    p->state = QC_CONTENT;
    return 0;
  }
  if ((p->state == QC_CONTENT || p->state == QC_AFTER_CALL) &&
      id == p->call_open) {
    if (p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    p->state = QC_CALL;
    p->call.len = 0;
    return 0;
  }
  if (p->state == QC_CALL && id == p->call_close) {
    if (qc_read_call(p))
      fprintf(stderr, "quench: dropped a malformed tool call\n");
    p->state = QC_AFTER_CALL;
    return 0;
  }
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == QC_CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == QC_AFTER_CALL)
    return 0;
  if (p->state == QC_REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  qc_parser_flush(p, 0);
  return 0;
}

int qc_parser_push(qc_parser *p, uint32_t id) {
  return p->ops->parser_push(p, id);
}

uint32_t qc_parser_finish(qc_parser *p) {
  if (p->ops->parser_finish)
    p->ops->parser_finish(p);
  if (p->state == QC_REASONING || p->state == QC_CONTENT)
    qc_parser_flush(p, 1);
  else if (p->state == QC_CALL)
    fprintf(stderr, "quench: generation ended inside a tool call\n");
  return p->calls;
}

