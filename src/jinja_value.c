// Memory, text and values of the chat template interpreter, with Python's rules
// for truth, equality, order, str(), repr() and json.dumps().
#include "chat_internal.h"
#include "jinja_internal.h"

#include <math.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Tests set a tiny block, so that every object is freed on its own and the
// address sanitizer sees a use after the end of a pass.
#ifndef QJ_BLOCK
#define QJ_BLOCK (1 << 16)
#endif
enum { MAX_DATA_DEPTH = 256, MAX_STEPS = 100000000 };

struct qj_block {
  qj_block *next;
  size_t used, size, bytes; // strings take two bytes for each of size
  alignas(max_align_t) char data[];
};

static bool continues(char c) {
  return (c & 0xc0) == 0x80;
}

int qj_shown(qj_str s) {
  size_t n = s.len < 1000 ? s.len : 1000;
  while (n && n < s.len && continues(s.text[n]))
    --n;
  return (int)n;
}

void qj_fail(qj_arena *a, uint32_t line, const char *format, ...) {
  char where[24] = "";
  if (line)
    snprintf(where, sizeof where, "line %u: ", line);
  int n = a->error_size ? snprintf(a->error, a->error_size, "%s", where) : 0;
  va_list args;
  va_start(args, format);
  if ((size_t)n < a->error_size)
    n += vsnprintf(a->error + n, a->error_size - (size_t)n, format, args);
  va_end(args);
  if (a->error_size && (size_t)n >= a->error_size) { // don't end inside a character
    char *end = a->error + a->error_size - 1;
    while (end > a->error && continues(end[-1]))
      --end;
    if (end > a->error && end[-1] & 0x80)
      end[-1] = 0;
  }
  longjmp(a->trap, 1);
}

void qj_spend(qj_arena *a, uint32_t line, uint64_t steps) {
  a->steps += steps;
  if (a->steps > MAX_STEPS)
    qj_fail(a, line, "the template takes too long");
}

static qj_block *new_block(qj_arena *a, qj_block **list, size_t size, size_t bytes) {
  if (size > a->limit || bytes > a->limit - a->used)
    qj_fail(a, 0, "the chat template needs more than %zu MiB of memory", a->limit >> 20);
  qj_block *b = malloc(sizeof *b + bytes);
  if (!b)
    qj_fail(a, 0, "out of memory");
  a->used += bytes;
  b->next = *list;
  b->used = 0;
  b->size = size;
  b->bytes = bytes;
  return *list = b;
}

void *qj_alloc(qj_arena *a, size_t size) {
  qj_spend(a, 0, size / 64);
  enum { ALIGN = alignof(max_align_t) };
  if (size > SIZE_MAX - ALIGN)
    size = SIZE_MAX - ALIGN; // new_block() refuses it
  size = (size + ALIGN - 1) / ALIGN * ALIGN;
  // A large object gets its own block, which leaves the current one in use.
  qj_block *b = size > QJ_BLOCK / 4 ? new_block(a, &a->large, size, size) : a->small;
  if (!b || size > b->size - b->used)
    b = new_block(a, &a->small, QJ_BLOCK, QJ_BLOCK);
  void *p = b->data + b->used;
  b->used += size;
  return memset(p, 0, size);
}

static void free_until(qj_arena *a, qj_block **list, const qj_block *last, size_t used) {
  while (*list != last) {
    qj_block *b = *list;
    *list = b->next;
    a->used -= b->bytes;
    free(b);
  }
  if (*list)
    (*list)->used = used;
}

qj_mark qj_begin(qj_arena *a) {
  qj_mark m = {a->small,
               a->large,
               a->strings,
               a->small ? a->small->used : 0,
               a->strings ? a->strings->used : 0,
               a->keep};
  ++a->level;
  a->keep = UINT32_MAX;
  return m;
}

void qj_end(qj_arena *a, const qj_mark *m) {
  if (a->keep >= a->level) {
    free_until(a, &a->small, m->small, m->small_used);
    free_until(a, &a->large, m->large, m->large ? m->large->used : 0);
    free_until(a, &a->strings, m->strings, m->strings_used);
  }
  --a->level;
  qj_keep(a, m->keep);
}

void qj_keep(qj_arena *a, uint32_t level) {
  if (level < a->keep)
    a->keep = level;
}

void qj_arena_free(qj_arena *a) {
  free_until(a, &a->small, NULL, 0);
  free_until(a, &a->large, NULL, 0);
  free_until(a, &a->strings, NULL, 0);
  qc_buf_free(&a->scratch);
}

// Text

bool qj_is(qj_str s, const char *word) {
  return s.len == strlen(word) && !memcmp(s.text, word, s.len);
}

bool qj_listed(const char *words, qj_str s) {
  for (size_t n; *words; words += n + (words[n] == ' ')) {
    n = strcspn(words, " ");
    if (n == s.len && !memcmp(words, s.text, n))
      return true;
  }
  return false;
}

bool qj_same(qj_str x, qj_str y) { return x.len == y.len && !memcmp(x.text, y.text, x.len); }

// Byte order is code point order in UTF-8.
int qj_order(qj_str x, qj_str y) {
  int c = memcmp(x.text, y.text, x.len < y.len ? x.len : y.len);
  return c ? c : (x.len > y.len) - (x.len < y.len);
}

// The newest block of strings, with room for len more bytes. Its first half
// holds the text and its second half the marks.
static qj_block *string_room(qj_arena *a, size_t len) {
  qj_spend(a, 0, len / 64);
  qj_block *b = a->strings;
  if (!b || len > b->size - b->used) {
    size_t size = len > a->limit ? len : len > QJ_BLOCK / 4 ? 2 * len : QJ_BLOCK;
    b = new_block(a, &a->strings, size, 2 * size);
  }
  return b;
}

static void append(qj_block *b, qj_str s) {
  memcpy(b->data + b->used, s.text, s.len);
  memcpy(b->data + b->size + b->used, s.mark, s.len);
  b->used += s.len;
}

qj_str qj_borrow(qj_arena *a, const char *text, size_t len, uint8_t mark) {
  struct qj_marks *m = &a->marks[mark];
  if (len >= m->len) {
    size_t room = len < 2048 ? 4096 : 2 * len;
    m->marks = qj_alloc(a, room);
    m->len = room;
    qj_keep(a, 0);
    memset(m->marks, mark, room);
  }
  return (qj_str){text, m->marks, len};
}

qj_str qj_copy(qj_arena *a, const char *text, size_t len, uint8_t mark) {
  qj_block *b = string_room(a, len);
  qj_str s = {b->data + b->used, (const uint8_t *)b->data + b->size + b->used, len};
  memcpy(b->data + b->used, text, len);
  memset(b->data + b->size + b->used, mark, len);
  b->used += len;
  return s;
}

qj_str qj_part(qj_str s, size_t from, size_t to) {
  return (qj_str){s.text + from, s.mark + from, to - from};
}

qj_str qj_concat(qj_arena *a, qj_str x, qj_str y) {
  if (!x.len || !y.len)
    return x.len ? x : y;
  qj_block *b = a->strings;
  // The newest string grows in place, so a template can put a long text
  // together piece by piece.
  if (!b || x.text + x.len != b->data + b->used || y.len > b->size - b->used) {
    size_t len;
    if (ckd_add(&len, x.len, y.len))
      len = SIZE_MAX;
    b = string_room(a, len);
    qj_str copy = {b->data + b->used, (const uint8_t *)b->data + b->size + b->used, x.len};
    append(b, x);
    x = copy;
  }
  append(b, y);
  qj_spend(a, 0, y.len / 64);
  return (qj_str){x.text, x.mark, x.len + y.len};
}

size_t qj_width(const char *s, size_t len) {
  unsigned char c = (unsigned char)*s;
  size_t n = c < 0xc0 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
  return n < len ? n : len;
}

uint32_t qj_code_point(const char *s, size_t width) {
  uint32_t c = (unsigned char)*s;
  if (width > 1)
    c &= 0x7fu >> width;
  for (size_t i = 1; i < width; ++i)
    c = c << 6 | ((unsigned char)s[i] & 0x3f);
  return c;
}

static size_t space_before(qj_str s) {
  size_t n = 1;
  while (n < 4 && n < s.len && (s.text[s.len - n] & 0xc0) == 0x80)
    ++n;
  return s.len && qc_space_width((const unsigned char *)s.text + s.len - n, n) == n ? n : 0;
}

static bool one_of(qj_str chars, const char *c, size_t width) {
  for (size_t i = 0; i < chars.len; i += qj_width(chars.text + i, chars.len - i))
    if (width <= chars.len - i && !memcmp(chars.text + i, c, width))
      return true;
  return false;
}

qj_str qj_strip(qj_arena *a, qj_str s, const qj_str *chars, int sides) {
  size_t from = 0, work = chars ? 1 + chars->len / 4 : 0;
  while (sides & QJ_LEFT && from < s.len) {
    qj_spend(a, 0, work);
    const char *c = s.text + from;
    size_t n = chars ? qj_width(c, s.len - from)
                     : qc_space_width((const unsigned char *)c, s.len - from);
    if (!n || (chars && !one_of(*chars, c, n)))
      break;
    from += n;
  }
  while (sides & QJ_RIGHT && s.len > from) {
    qj_spend(a, 0, work);
    size_t n = 1;
    if (!chars)
      n = space_before((qj_str){s.text + from, NULL, s.len - from});
    else
      while (n < 4 && n < s.len - from && (s.text[s.len - n] & 0xc0) == 0x80)
        ++n;
    if (!n || (chars && !one_of(*chars, s.text + s.len - n, n)))
      break;
    s.len -= n;
  }
  return (qj_str){s.text + from, s.mark ? s.mark + from : NULL, s.len - from};
}

size_t qj_find(qj_str s, qj_str part, size_t from) {
  if (from > s.len || part.len > s.len - from)
    return SIZE_MAX;
  if (!part.len)
    return from;
  const char *at = memmem(s.text + from, s.len - from, part.text, part.len);
  return at ? (size_t)(at - s.text) : SIZE_MAX;
}

void qj_spend_search(qj_arena *a, uint32_t line, qj_str s, qj_str part) {
  qj_spend(a, line, (1 + s.len / 64) * (1 + part.len / 32));
}

size_t qj_characters(qj_str s) {
  size_t n = 0;
  for (size_t i = 0; i < s.len; ++i)
    n += (s.text[i] & 0xc0) != 0x80;
  return n;
}

size_t qj_offset(qj_str s, size_t character) {
  size_t at = 0;
  while (character-- && at < s.len)
    at += qj_width(s.text + at, s.len - at);
  return at;
}

size_t qj_utf8(uint32_t c, char out[4]) {
  if (c < 0x80) {
    out[0] = (char)c;
    return 1;
  }
  size_t n = c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
  for (size_t i = n; --i; c >>= 6)
    out[i] = (char)(0x80 | (c & 0x3f));
  out[0] = (char)((n == 2 ? 0xc0 : n == 3 ? 0xe0 : 0xf0) | c);
  return n;
}

void qj_put(qj_arena *a, qj_builder *b, qj_str s) {
  if (s.len > b->room - b->len) {
    size_t room;
    if (ckd_add(&room, b->len, s.len) || ckd_mul(&room, room, 2))
      room = a->limit;
    char *text = qj_alloc(a, 2 * room);
    qj_keep(a, b->level);
    if (b->len) {
      memcpy(text, b->text, b->len);
      memcpy(text + room, b->mark, b->len);
    }
    b->text = text;
    b->mark = (uint8_t *)text + room;
    b->room = room;
  }
  qj_spend(a, 0, s.len / 64);
  if (s.len) {
    memcpy(b->text + b->len, s.text, s.len);
    memcpy(b->mark + b->len, s.mark, s.len);
    b->len += s.len;
  }
}

qj_str qj_built(const qj_builder *b) {
  return b->len ? (qj_str){b->text, b->mark, b->len} : QJ_EMPTY;
}

// Values

qj_value qj_string(qj_str s) { return (qj_value){.kind = QJ_STRING, .s = s}; }
qj_value qj_bool(bool b) { return (qj_value){.kind = QJ_BOOL, .b = b}; }
qj_value qj_int(int64_t i) { return (qj_value){.kind = QJ_INT, .i = i}; }
qj_value qj_undefined(qj_str name) { return (qj_value){.kind = QJ_UNDEFINED, .s = name}; }

qj_value qj_new_list(qj_arena *a, size_t count, qj_form form) {
  qj_list *l = qj_alloc(a, sizeof *l);
  size_t size;
  if (ckd_mul(&size, count, sizeof *l->items))
    size = SIZE_MAX;
  *l = (qj_list){qj_alloc(a, size), count, count, form, false};
  return (qj_value){.kind = QJ_LIST, .list = l};
}

void qj_append(qj_arena *a, qj_list *l, qj_value v) {
  if (l->count == l->room) {
    l->room = l->room ? 2 * l->room : 4;
    qj_value *grown = qj_alloc(a, l->room * sizeof *grown);
    if (l->count)
      memcpy(grown, l->items, l->count * sizeof *grown);
    l->items = grown;
  }
  l->items[l->count++] = v;
}

qj_value qj_add_lists(qj_arena *a, qj_list *x, const qj_list *y) {
  size_t count;
  if (ckd_add(&count, x->count, y->count) || ckd_mul(&count, count, 2))
    count = SIZE_MAX;
  // The sum takes over the spare room of x, so a template can collect messages
  // one at a time.
  bool grow = x->room >= count / 2;
  qj_value sum = qj_new_list(a, grow ? 0 : count, x->form);
  if (grow) {
    *sum.list = *x;
    x->room = 0;
  } else if (x->count) {
    memcpy(sum.list->items, x->items, x->count * sizeof *x->items);
  }
  if (y->count)
    memcpy(sum.list->items + x->count, y->items, y->count * sizeof *y->items);
  sum.list->count = x->count + y->count;
  return sum;
}

qj_value qj_pair(qj_arena *a, qj_value x, qj_value y) {
  qj_value v = qj_new_list(a, 2, QJ_TUPLE);
  v.list->items[0] = x;
  v.list->items[1] = y;
  return v;
}

qj_value *qj_get(qj_arena *a, const qj_dict *d, qj_str key) {
  size_t i = 0, compared = 0;
  for (; i < d->count; ++i) {
    compared += d->keys[i].len == key.len ? key.len : 0;
    if (qj_same(d->keys[i], key))
      break;
  }
  qj_spend(a, 0, i / 4 + compared / 64);
  return i < d->count ? &d->values[i] : NULL;
}

void qj_set(qj_arena *a, qj_dict *d, qj_str key, qj_value value) {
  qj_value *old = qj_get(a, d, key);
  if (old) {
    *old = value;
    return;
  }
  if (d->count == d->room) {
    size_t room = d->room ? 2 * d->room : 8;
    qj_str *keys = qj_alloc(a, room * sizeof *keys);
    qj_value *values = qj_alloc(a, room * sizeof *values);
    if (d->count) {
      memcpy(keys, d->keys, d->count * sizeof *keys);
      memcpy(values, d->values, d->count * sizeof *values);
    }
    *d = (qj_dict){keys, values, d->count, room, d->level};
  }
  d->keys[d->count] = key;
  d->values[d->count++] = value;
}

static qj_value from_json(qj_arena *a, const json_t *v, uint8_t mark, uint32_t depth) {
  if (depth > MAX_DATA_DEPTH)
    qj_fail(a, 0, "the request nests more than %d levels deep", MAX_DATA_DEPTH);
  switch (json_typeof(v)) {
  case JSON_NULL:
    return (qj_value){.kind = QJ_NONE};
  case JSON_TRUE:
  case JSON_FALSE:
    return qj_bool(json_is_true(v));
  case JSON_INTEGER:
    return qj_int(json_integer_value(v));
  case JSON_REAL:
    return (qj_value){.kind = QJ_FLOAT, .f = json_real_value(v)};
  case JSON_STRING:
    return qj_string(qj_borrow(a, json_string_value(v), json_string_length(v), mark));
  case JSON_ARRAY: {
    qj_value list = qj_new_list(a, json_array_size(v), QJ_ARRAY);
    for (size_t i = 0; i < list.list->count; ++i)
      list.list->items[i] = from_json(a, json_array_get(v, i), mark, depth + 1);
    return list;
  }
  case JSON_OBJECT: {
    size_t room = json_object_size(v);
    qj_dict *d = qj_alloc(a, sizeof *d);
    d->keys = qj_alloc(a, room * sizeof *d->keys);
    d->values = qj_alloc(a, room * sizeof *d->values);
    d->room = room;
    const char *key;
    json_t *item;
    json_object_foreach((json_t *)v, key, item) {
      d->keys[d->count] = qj_borrow(a, key, strlen(key), mark);
      d->values[d->count++] = from_json(a, item, mark, depth + 1);
    }
    return (qj_value){.kind = QJ_DICT, .dict = d};
  }
  }
  return (qj_value){.kind = QJ_NONE};
}

qj_value qj_from_json(qj_arena *a, const json_t *v, uint8_t mark) {
  return from_json(a, v, mark, 0);
}

void qj_fail_undefined(qj_arena *a, uint32_t line, qj_value v) {
  if (v.s.len)
    qj_fail(a, line, "'%.*s' is undefined", QJ_PRINT(v.s));
  qj_fail(a, line, "this uses a value that doesn't exist");
}

bool qj_as_int(qj_value v, int64_t *out) {
  if (v.kind != QJ_INT && v.kind != QJ_BOOL)
    return false;
  *out = v.kind == QJ_BOOL ? v.b : v.i;
  return true;
}

static bool is_number(qj_value v) {
  return v.kind == QJ_INT || v.kind == QJ_BOOL || v.kind == QJ_FLOAT;
}

// The order of two numbers, exactly: a large integer isn't rounded to a float.
// False if one of them is nan.
static bool order_numbers(qj_value x, qj_value y, int *order) {
  int64_t i, j;
  if (!qj_as_int(x, &i)) {
    if (y.kind == QJ_FLOAT) {
      *order = (x.f > y.f) - (x.f < y.f);
      return !isnan(x.f) && !isnan(y.f);
    }
    bool ordered = order_numbers(y, x, order);
    *order = -*order;
    return ordered;
  }
  if (qj_as_int(y, &j)) {
    *order = (i > j) - (i < j);
  } else if (!(y.f >= -0x1p63 && y.f < 0x1p63)) {
    *order = y.f > 0 ? -1 : 1;
  } else {
    j = (int64_t)y.f;
    double rest = y.f - (double)j;
    *order = i != j ? (i > j) - (i < j) : (rest < 0) - (rest > 0);
  }
  return y.kind != QJ_FLOAT || !isnan(y.f);
}

bool qj_truth(qj_value v) {
  switch (v.kind) {
  case QJ_MISSING:
  case QJ_UNDEFINED:
  case QJ_NONE:
    return false;
  case QJ_BOOL:
    return v.b;
  case QJ_INT:
    return v.i;
  case QJ_FLOAT:
    return v.f != 0;
  case QJ_STRING:
    return v.s.len;
  case QJ_LIST:
    return v.list->count || v.list->form == QJ_STREAM;
  case QJ_DICT:
    return v.dict->count;
  default:
    return true;
  }
}

static bool equal(qj_arena *a, uint32_t line, qj_value x, qj_value y, uint32_t depth);

static bool same_items(qj_arena *a, uint32_t line, const qj_list *x, const qj_list *y,
                       uint32_t depth) {
  if (x == y)
    return true;
  if (x->form != y->form || x->form > QJ_VIEW || x->count != y->count)
    return false;
  // Views have no order and no item twice. Most have the same order anyway.
  size_t tries = x->form == QJ_VIEW ? x->count : 1;
  for (size_t i = 0; i < x->count; ++i) {
    size_t t = 0;
    while (t < tries && !equal(a, line, x->items[i], y->items[(i + t) % x->count], depth))
      ++t;
    if (t == tries)
      return false;
  }
  return true;
}

static bool same_pairs(qj_arena *a, uint32_t line, const qj_dict *x, const qj_dict *y,
                       uint32_t depth) {
  if (x == y)
    return true;
  if (x->count != y->count)
    return false;
  for (size_t i = 0; i < x->count; ++i) {
    const qj_value *other = qj_get(a, y, x->keys[i]);
    if (!other || !equal(a, line, x->values[i], *other, depth))
      return false;
  }
  return true;
}

static bool equal(qj_arena *a, uint32_t line, qj_value x, qj_value y, uint32_t depth) {
  int order;
  if (depth > MAX_DATA_DEPTH)
    qj_fail(a, line, "the value nests more than %d levels deep", MAX_DATA_DEPTH);
  qj_spend(a, line, 1);
  if (x.kind == QJ_STRING || x.kind == QJ_DICT)
    qj_spend(a, line, x.kind == QJ_STRING ? x.s.len / 64 : x.dict->count);
  if (is_number(x) && is_number(y))
    return order_numbers(x, y, &order) && !order;
  if (x.kind != y.kind)
    return false;
  switch (x.kind) {
  case QJ_STRING:
    return qj_same(x.s, y.s);
  case QJ_LIST:
    return same_items(a, line, x.list, y.list, depth + 1);
  case QJ_DICT:
    return same_pairs(a, line, x.dict, y.dict, depth + 1);
  case QJ_FUNCTION:
    return x.i == y.i;
  case QJ_NAMESPACE:
  case QJ_LOOP:
  case QJ_MACRO:
    return x.dict == y.dict;
  default:
    return true;
  }
}

bool qj_equal(qj_arena *a, uint32_t line, qj_value x, qj_value y) {
  return equal(a, line, x, y, 0);
}

int qj_compare(qj_arena *a, uint32_t line, qj_value x, qj_value y) {
  int order;
  if (is_number(x) && is_number(y) && order_numbers(x, y, &order))
    return order;
  if (x.kind == QJ_STRING && y.kind == QJ_STRING) {
    qj_spend(a, line, x.s.len / 64);
    return qj_order(x.s, y.s);
  }
  if (x.kind == QJ_UNDEFINED || y.kind == QJ_UNDEFINED)
    qj_fail_undefined(a, line, x.kind == QJ_UNDEFINED ? x : y);
  qj_fail(a, line, "can't compare %s with %s", qj_type(x), qj_type(y));
}

const char *qj_type(qj_value v) {
  static const char *const lists[] = {
      [QJ_ARRAY] = "a list",
      [QJ_TUPLE] = "a tuple",
      [QJ_RANGE] = "a range",
      [QJ_VIEW] = "a view of a mapping",
      [QJ_VALUES] = "a view of a mapping",
      [QJ_STREAM] = "the result of a filter",
  };
  static const char *const names[] = {
      [QJ_MISSING] = "nothing",     [QJ_UNDEFINED] = "an undefined value",
      [QJ_NONE] = "none",           [QJ_BOOL] = "a boolean",
      [QJ_INT] = "an integer",      [QJ_FLOAT] = "a float",
      [QJ_STRING] = "a string",     [QJ_DICT] = "a mapping",
      [QJ_NAMESPACE] = "a namespace", [QJ_LOOP] = "'loop'",
      [QJ_MACRO] = "a macro",       [QJ_FUNCTION] = "a function",
      [QJ_METHOD] = "a method",
  };
  return v.kind == QJ_LIST ? lists[v.list->form] : names[v.kind];
}

// JSON and repr() are written to a->scratch, which qj_arena_free() releases
// after an error too. All of JSON counts as data: none of it can be part of a
// control token.

static void put(qj_arena *a, const char *s, size_t n) {
  if (a->scratch.len > a->limit)
    qj_fail(a, 0, "the chat template needs more than %zu MiB of memory", a->limit >> 20);
  if (qc_buf_put(&a->scratch, s, n))
    qj_fail(a, 0, "out of memory");
}

static void put_word(qj_arena *a, const char *s) { put(a, s, strlen(s)); }

static void put_number(qj_arena *a, qj_value v) {
  char text[24];
  if (v.kind == QJ_INT)
    snprintf(text, sizeof text, "%lld", (long long)v.i);
  if (v.kind == QJ_INT ? qc_buf_puts(&a->scratch, text) : qc_dump_real(v.f, &a->scratch))
    qj_fail(a, 0, "out of memory");
}

static qj_str written(qj_arena *a, uint8_t mark) {
  qj_spend(a, 0, a->scratch.len / 8);
  return a->scratch.len ? qj_copy(a, a->scratch.data, a->scratch.len, mark) : QJ_EMPTY;
}

static int by_key(const void *x, const void *y) {
  return qj_order(**(const qj_str *const *)x, **(const qj_str *const *)y);
}

static void put_line(qj_arena *a, const qj_json_style *style, uint32_t depth) {
  if (style->indent < 0)
    return;
  put(a, "\n", 1);
  for (int64_t i = 0; i < style->indent * depth; ++i)
    put(a, " ", 1);
}

static void put_json(qj_arena *a, uint32_t line, qj_value v, const qj_json_style *style,
                     uint32_t depth) {
  if (depth > MAX_DATA_DEPTH)
    qj_fail(a, line, "the value nests more than %d levels deep", MAX_DATA_DEPTH);
  switch (v.kind) {
  case QJ_NONE:
    put_word(a, "null");
    return;
  case QJ_BOOL:
    put_word(a, v.b ? "true" : "false");
    return;
  case QJ_INT:
  case QJ_FLOAT:
    put_number(a, v);
    return;
  case QJ_STRING:
    if (qc_dump_string(v.s.text, v.s.len, &a->scratch))
      qj_fail(a, 0, "out of memory");
    return;
  case QJ_LIST:
    if (v.list->form > QJ_TUPLE)
      break;
    put(a, "[", 1);
    for (size_t i = 0; i < v.list->count; ++i) {
      if (i)
        put(a, style->item.text, style->item.len);
      put_line(a, style, depth + 1);
      put_json(a, line, v.list->items[i], style, depth + 1);
    }
    if (v.list->count)
      put_line(a, style, depth);
    put(a, "]", 1);
    return;
  case QJ_DICT: {
    size_t n = v.dict->count;
    const qj_str **keys = qj_alloc(a, n * sizeof *keys);
    for (size_t i = 0; i < n; ++i)
      keys[i] = &v.dict->keys[i];
    if (style->sort_keys)
      qsort(keys, n, sizeof *keys, by_key);
    put(a, "{", 1);
    for (size_t i = 0; i < n; ++i) {
      if (i)
        put(a, style->item.text, style->item.len);
      put_line(a, style, depth + 1);
      if (qc_dump_string(keys[i]->text, keys[i]->len, &a->scratch))
        qj_fail(a, 0, "out of memory");
      put(a, style->key.text, style->key.len);
      put_json(a, line, v.dict->values[keys[i] - v.dict->keys], style, depth + 1);
    }
    if (n)
      put_line(a, style, depth);
    put(a, "}", 1);
    return;
  }
  case QJ_UNDEFINED:
    qj_fail_undefined(a, line, v);
  default:
    break;
  }
  qj_fail(a, line, "%s can't be written as JSON", qj_type(v));
}

qj_str qj_json(qj_arena *a, uint32_t line, qj_value v, const qj_json_style *style) {
  a->scratch.len = 0;
  put_json(a, line, v, style, 0);
  return written(a, 1);
}

// Characters that Python's repr() escapes: separators, controls, format
// characters and private use. It also escapes code points without a meaning in
// its version of Unicode. Those are printed as they are here.
static bool printable(uint32_t c) {
  static const uint32_t hidden[][2] = {
      {0x7f, 0xa0},         {0xad, 0xad},         {0x600, 0x605},       {0x61c, 0x61c},
      {0x6dd, 0x6dd},       {0x70f, 0x70f},       {0x890, 0x891},       {0x8e2, 0x8e2},
      {0x1680, 0x1680},     {0x180e, 0x180e},     {0x2000, 0x200f},     {0x2028, 0x202f},
      {0x205f, 0x206f},     {0x3000, 0x3000},     {0xe000, 0xf8ff},     {0xfeff, 0xfeff},
      {0xfff9, 0xfffb},     {0x110bd, 0x110bd},   {0x110cd, 0x110cd},   {0x13430, 0x1343f},
      {0x1bca0, 0x1bca3},   {0x1d173, 0x1d17a},   {0xe0001, 0xe0001},   {0xe0020, 0xe007f},
      {0xf0000, 0x10ffff},
  };
  for (size_t i = 0; i < sizeof hidden / sizeof *hidden; ++i)
    if (c >= hidden[i][0] && c <= hidden[i][1])
      return false;
  return c >= 0x20;
}

static void put_repr_string(qj_arena *a, qj_str s) {
  bool single = memchr(s.text, '\'', s.len), twice = memchr(s.text, '"', s.len);
  char quote = single && !twice ? '"' : '\'';
  put(a, &quote, 1);
  for (size_t i = 0, n; i < s.len; i += n) {
    const char *at = s.text + i;
    n = qj_width(at, s.len - i);
    uint32_t c = qj_code_point(at, n);
    char text[12];
    const char *simple = c && c < 0x20 ? strchr("\nn\rr\tt", (int)c) : NULL;
    if (c == (unsigned char)quote || c == '\\')
      snprintf(text, sizeof text, "\\%c", (int)c);
    else if (simple)
      snprintf(text, sizeof text, "\\%c", simple[1]);
    else if (printable(c)) {
      put(a, at, n);
      continue;
    } else
      snprintf(text, sizeof text, c < 0x100 ? "\\x%02x" : c < 0x10000 ? "\\u%04x" : "\\U%08x", c);
    put_word(a, text);
  }
  put(a, &quote, 1);
}

static void put_repr(qj_arena *a, uint32_t line, qj_value v, uint32_t depth) {
  if (depth > MAX_DATA_DEPTH)
    qj_fail(a, line, "the value nests more than %d levels deep", MAX_DATA_DEPTH);
  switch (v.kind) {
  case QJ_UNDEFINED:
    put_word(a, "Undefined");
    return;
  case QJ_NONE:
    put_word(a, "None");
    return;
  case QJ_BOOL:
    put_word(a, v.b ? "True" : "False");
    return;
  case QJ_FLOAT:
    if (!isfinite(v.f)) {
      put_word(a, isnan(v.f) ? "nan" : v.f > 0 ? "inf" : "-inf");
      return;
    }
    put_number(a, v);
    return;
  case QJ_INT:
    put_number(a, v);
    return;
  case QJ_STRING:
    put_word(a, v.markup ? "Markup(" : "");
    put_repr_string(a, v.s);
    put_word(a, v.markup ? ")" : "");
    return;
  case QJ_LIST: {
    bool tuple = v.list->form == QJ_TUPLE;
    if (v.list->form > QJ_TUPLE)
      break;
    put_word(a, tuple ? "(" : "[");
    for (size_t i = 0; i < v.list->count; ++i) {
      if (i)
        put_word(a, ", ");
      put_repr(a, line, v.list->items[i], depth + 1);
    }
    put_word(a, !tuple ? "]" : v.list->count == 1 ? ",)" : ")");
    return;
  }
  case QJ_DICT:
    put_word(a, "{");
    for (size_t i = 0; i < v.dict->count; ++i) {
      if (i)
        put_word(a, ", ");
      put_repr_string(a, v.dict->keys[i]);
      put_word(a, ": ");
      put_repr(a, line, v.dict->values[i], depth + 1);
    }
    put_word(a, "}");
    return;
  default:
    break;
  }
  qj_fail(a, line, "%s can't be printed", qj_type(v));
}

qj_str qj_text(qj_arena *a, uint32_t line, qj_value v) {
  if (v.kind == QJ_STRING)
    return v.s;
  if (v.kind == QJ_UNDEFINED)
    return QJ_EMPTY;
  a->scratch.len = 0;
  put_repr(a, line, v, 0);
  // Numbers aren't text that someone wrote, and templates do number their
  // tokens, as in <|image_1|>. Lists and mappings hold text.
  return written(a, v.kind > QJ_FLOAT);
}
