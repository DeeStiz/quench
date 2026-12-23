// The filters, tests, methods and functions that chat templates use, with the
// defaults that Jinja2 and transformers give them. A template that uses one
// that isn't in these tables is refused when it is opened.
#include "jinja_case.h"
#include "jinja_internal.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAIL(...) qj_fail(&r->arena, n->line, __VA_ARGS__)

static qj_str text(qj_state *r, const qj_node *n, qj_value v) {
  return qj_text(&r->arena, n->line, v);
}

static bool flag(qj_value v, bool otherwise) {
  return v.kind == QJ_MISSING ? otherwise : qj_truth(v);
}

static int64_t whole(qj_state *r, const qj_node *n, qj_value v) {
  int64_t i;
  if (!qj_as_int(v, &i))
    FAIL("'%s' needs a whole number, not %s", n->builtin->name, qj_type(v));
  return i;
}

static int64_t whole_or(qj_state *r, const qj_node *n, qj_value v, int64_t otherwise) {
  return v.kind == QJ_MISSING || v.kind == QJ_NONE ? otherwise : whole(r, n, v);
}

// Text

static uint32_t changed_case(uint32_t c, bool upper) {
  if (c < 0x80)
    return upper ? c - (c >= 'a' && c <= 'z') * 32u : c + (c >= 'A' && c <= 'Z') * 32u;
  const qj_case_range *ranges = upper ? k_upper : k_lower;
  size_t low = 0, high = upper ? sizeof k_upper / sizeof *k_upper : sizeof k_lower / sizeof *k_lower;
  while (low < high) {
    size_t middle = (low + high) / 2;
    const qj_case_range *m = &ranges[middle];
    if (c > m->last)
      low = middle + 1;
    else if (c < m->first)
      high = middle;
    else
      return (c - m->first) % m->step ? c : (uint32_t)((int32_t)c + m->by);
  }
  return c;
}

enum { LETTER, BREAK, UNSURE };

// What a character next to a capital sigma says about it: a letter with a
// case, something that ends the word, or something that would need more of the
// text or of Unicode's tables to tell, such as an accent or an apostrophe.
static int beside_sigma(uint32_t c) {
  if (c < 0x80 ? (c | 32) >= 'a' && (c | 32) <= 'z'
               : c != 0x345 && (changed_case(c, true) != c || changed_case(c, false) != c))
    return LETTER;
  return c >= 0x80 || (c && strchr("'.:^`", (int)c)) ? UNSURE : BREAK;
}

// A capital sigma at the end of a word has a lower case of its own.
static uint32_t lower_sigma(qj_state *r, const qj_node *n, qj_str s, size_t at) {
  size_t next = at + 2, previous = at;
  while (previous && (s.text[--previous] & 0xC0) == 0x80)
    ;
  int before = at ? beside_sigma(qj_code_point(s.text + previous, at - previous)) : BREAK;
  int after = BREAK;
  if (next < s.len)
    after = beside_sigma(qj_code_point(s.text + next, qj_width(s.text + next, s.len - next)));
  if (before == BREAK || after == LETTER)
    return 0x3C3;
  if (before == UNSURE || after == UNSURE)
    FAIL("'%s' isn't supported for a capital sigma beside an unusual character", n->builtin->name);
  return 0x3C2;
}

// As Python's str.upper() and str.lower().
static qj_str change_case(qj_state *r, const qj_node *n, qj_str s, bool upper) {
  qj_spend(&r->arena, 0, s.len / 2);
  qj_builder out = {.level = r->arena.level};
  for (size_t i = 0, w; i < s.len; i += w) {
    w = qj_width(s.text + i, s.len - i);
    uint32_t c = qj_code_point(s.text + i, w), to[3] = {changed_case(c, upper)};
    if (!upper && c == 0x3A3)
      to[0] = lower_sigma(r, n, s, i);
    else if (!upper && c == 0x130)
      to[0] = 'i', to[1] = 0x307;
    else if (upper && c >= 0x80 && to[0] == c)
      for (size_t k = 0; k < sizeof k_upper_longer / sizeof *k_upper_longer; ++k)
        if (k_upper_longer[k][0] == c)
          for (int x = 0; x < 3; ++x)
            to[x] = k_upper_longer[k][x + 1];
    for (int x = 0; x < 3 && (!x || to[x]); ++x) {
      char changed[4];
      uint8_t marks[4];
      size_t size = qj_utf8(to[x], changed);
      memset(marks, s.mark[i], sizeof marks);
      qj_put(&r->arena, &out, (qj_str){changed, marks, size});
    }
  }
  return qj_built(&out);
}

static qj_value upper(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  return qj_string(change_case(r, n, text(r, n, in), true));
}

static qj_value lower(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  return qj_string(change_case(r, n, text(r, n, in), false));
}

static qj_value strip(qj_state *r, const qj_node *n, qj_value in, qj_value chars, int sides) {
  bool space = chars.kind == QJ_MISSING || chars.kind == QJ_NONE;
  if (!space && chars.kind != QJ_STRING)
    FAIL("'%s' needs a string, not %s", n->builtin->name, qj_type(chars));
  qj_str whole = text(r, n, in), rest = qj_strip(&r->arena, whole, space ? NULL : &chars.s, sides);
  qj_spend(&r->arena, n->line, (whole.len - rest.len) / 4);
  return qj_string(rest);
}

static qj_value trim(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return strip(r, n, in, args[0], QJ_LEFT | QJ_RIGHT);
}

static qj_value left_strip(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return strip(r, n, in, args[0], QJ_LEFT);
}

static qj_value right_strip(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return strip(r, n, in, args[0], QJ_RIGHT);
}

static qj_value replace(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_str s = text(r, n, in), old = text(r, n, args[0]), new = text(r, n, args[1]);
  int64_t left = whole_or(r, n, args[2], -1);
  qj_builder out = {.level = r->arena.level};
  size_t from = 0;
  if (!old.len)
    FAIL("'replace' of an empty string isn't supported");
  qj_spend_search(&r->arena, n->line, s, old);
  for (size_t at; left && (at = qj_find(s, old, from)) != SIZE_MAX; --left, from = at + old.len) {
    qj_spend(&r->arena, n->line, 1);
    qj_put(&r->arena, &out, qj_part(s, from, at));
    qj_put(&r->arena, &out, new);
  }
  if (!from)
    return qj_string(s);
  qj_put(&r->arena, &out, qj_part(s, from, s.len));
  return qj_string(qj_built(&out));
}

static qj_value to_string(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  return in.kind == QJ_STRING ? in : qj_string(text(r, n, in));
}

static qj_value safe(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_value v = to_string(r, n, in, args);
  v.markup = true;
  return v;
}

static qj_value split(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_value separator = args[0];
  int64_t left = whole_or(r, n, args[1], -1);
  bool spaces = separator.kind == QJ_MISSING || separator.kind == QJ_NONE;
  if (!spaces && (separator.kind != QJ_STRING || !separator.s.len))
    FAIL("'split' needs a string that isn't empty");
  qj_spend_search(&r->arena, n->line, in.s, spaces ? QJ_EMPTY : separator.s);
  qj_str s = spaces ? qj_strip(&r->arena, in.s, NULL, QJ_LEFT) : in.s;
  qj_value parts = qj_new_list(&r->arena, 0, QJ_ARRAY);
  for (bool more = !spaces || s.len; more;) {
    size_t end = s.len, next = s.len;
    more = false;
    if (left && spaces) {
      for (end = 0; end < s.len; end += qj_width(s.text + end, s.len - end))
        if (qj_strip(&r->arena, qj_part(s, end, s.len), NULL, QJ_LEFT).len < s.len - end)
          break;
      qj_str rest = qj_strip(&r->arena, qj_part(s, end, s.len), NULL, QJ_LEFT);
      next = s.len - rest.len;
      more = rest.len;
    } else if (left && (end = qj_find(s, separator.s, 0)) != SIZE_MAX) {
      next = end + separator.s.len;
      more = true;
    } else {
      end = s.len;
    }
    qj_spend(&r->arena, n->line, 1);
    qj_append(&r->arena, parts.list, qj_string(qj_part(s, 0, end)));
    s = qj_part(s, next, s.len);
    --left;
  }
  return parts;
}

static bool has_end(qj_state *r, const qj_node *n, qj_str s, qj_value part, bool start) {
  bool tuple = part.kind == QJ_LIST && part.list->form == QJ_TUPLE, found = false;
  for (size_t i = 0; i < (tuple ? part.list->count : 1) && !found; ++i) {
    qj_value v = tuple ? part.list->items[i] : part;
    if (v.kind != QJ_STRING)
      FAIL("'%s' needs a string, not %s", n->builtin->name, qj_type(v));
    size_t len = v.s.len;
    qj_spend(&r->arena, n->line, 1 + len / 64);
    found = len <= s.len &&
            qj_same(v.s, start ? qj_part(s, 0, len) : qj_part(s, s.len - len, s.len));
  }
  return found;
}

static qj_value starts_with(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return qj_bool(has_end(r, n, in.s, args[0], true));
}

static qj_value ends_with(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return qj_bool(has_end(r, n, in.s, args[0], false));
}

static qj_value find(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  if (args[0].kind != QJ_STRING)
    FAIL("'find' needs a string, not %s", qj_type(args[0]));
  qj_spend_search(&r->arena, n->line, in.s, args[0].s);
  size_t at = qj_find(in.s, args[0].s, 0);
  return qj_int(at == SIZE_MAX ? -1 : (int64_t)qj_characters(qj_part(in.s, 0, at)));
}

static qj_value tojson(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_value separators = args[2];
  qj_json_style style = {.indent = whole_or(r, n, args[1], -1), .sort_keys = flag(args[3], false)};
  if (flag(args[0], false))
    FAIL("'tojson' with ensure_ascii isn't supported");
  bool lines = args[1].kind != QJ_MISSING && args[1].kind != QJ_NONE;
  if (lines && (style.indent < 0 || style.indent > 64))
    FAIL("'tojson' needs an indent from 0 to 64");
  style.item = (qj_str){lines ? "," : ", ", NULL, lines ? 1 : 2};
  style.key = (qj_str){": ", NULL, 2};
  if (separators.kind == QJ_LIST && separators.list->count == 2 &&
      separators.list->items[0].kind == QJ_STRING && separators.list->items[1].kind == QJ_STRING) {
    style.item = separators.list->items[0].s;
    style.key = separators.list->items[1].s;
  } else if (separators.kind != QJ_MISSING && separators.kind != QJ_NONE) {
    FAIL("'tojson' needs two strings as its separators");
  }
  return qj_string(qj_json(&r->arena, n->line, in, &style));
}

// Numbers

// The zeros of the decimal digits outside ASCII in Unicode 17. Each is followed
// by its 1 to 9. tests/jinja_test.py checks them.
static const uint32_t k_zeros[] = {
    0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6,
    0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50,
    0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0,
    0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950, 0x11BF0, 0x11C50, 0x11D50,
    0x11DA0, 0x11DE0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE,
    0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
};

// The value of the decimal digit at the start of s, or -1. *width gets its bytes.
static int digit(const char *s, size_t len, size_t *width) {
  const unsigned char *c = (const unsigned char *)s;
  *width = qj_width(s, len);
  if (*width == 1)
    return *c >= '0' && *c <= '9' ? *c - '0' : -1;
  uint32_t code = *c & (0x7f >> *width);
  for (size_t i = 1; i < *width; ++i)
    code = code << 6 | (c[i] & 0x3f);
  for (size_t i = 0; i < sizeof k_zeros / sizeof *k_zeros; ++i)
    if (code >= k_zeros[i] && code < k_zeros[i] + 10)
      return (int)(code - k_zeros[i]);
  return -1;
}

// Text as Python's int() and float() read it: spaces around it, digits of any
// script, and single underscores between digits.
static bool parse_number(qj_state *r, const qj_node *n, qj_str s, bool real, qj_value *out) {
  qj_arena *a = &r->arena;
  char *plain = NULL, *end;
  size_t len = 0;
  bool after_digit = false;
  qj_spend(a, n->line, s.len / 16);
  s = qj_strip(a, s, NULL, QJ_LEFT | QJ_RIGHT);
  for (size_t i = 0, width, next; i < s.len; i += width) {
    int d = digit(s.text + i, s.len - i, &width);
    if (d < 0 && s.text[i] == '_') {
      if (!after_digit || i + 1 == s.len || digit(s.text + i + 1, s.len - i - 1, &next) < 0)
        return false;
      continue;
    }
    // strtod() also reads hexadecimal and nan(...), which Python doesn't.
    if (d < 0 && (!s.text[i] || !strchr("+-.eEinfatyINFATY", s.text[i])))
      return false;
    if (!plain)
      plain = qj_alloc(a, s.len + 1);
    plain[len++] = d < 0 ? s.text[i] : (char)('0' + d);
    after_digit = d >= 0;
  }
  if (!len)
    return false;
  qj_spend(a, n->line, len);
  plain[len] = 0;
  errno = 0;
  *out = real ? (qj_value){.kind = QJ_FLOAT, .f = strtod(plain, &end)}
              : qj_int(strtoll(plain, &end, 10));
  if (end != plain + len)
    return false;
  if (!real && errno)
    FAIL("a number is out of range");
  return true;
}

static qj_value to_float(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  int64_t i;
  qj_value v = in;
  if (in.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, in);
  if (qj_as_int(in, &i))
    v = (qj_value){.kind = QJ_FLOAT, .f = (double)i};
  else if (in.kind != QJ_FLOAT &&
           !(in.kind == QJ_STRING && parse_number(r, n, in.s, true, &v)))
    v = args[0].kind == QJ_MISSING ? (qj_value){.kind = QJ_FLOAT} : args[0];
  return v;
}

static qj_value to_int(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  int64_t i;
  qj_value v;
  if (qj_as_int(in, &i))
    return qj_int(i);
  if (in.kind == QJ_STRING && parse_number(r, n, in.s, false, &v))
    return v;
  v = to_float(r, n, in, (qj_value[1]){{.kind = QJ_NONE}}); // "42.5" becomes 42
  if (v.kind == QJ_FLOAT && v.f >= -0x1p63 && v.f < 0x1p63)
    return qj_int((int64_t)v.f);
  // Python has the integer, or an error for a float that is infinite.
  if (v.kind == QJ_FLOAT && !isnan(v.f) && (in.kind == QJ_FLOAT || !isinf(v.f)))
    FAIL("a number is out of range");
  return args[0].kind == QJ_MISSING ? qj_int(0) : args[0];
}

// Any value

static qj_value default_value(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)n;
  (void)r;
  if (in.kind != QJ_UNDEFINED && (qj_truth(in) || !flag(args[1], false)))
    return in;
  return args[0].kind == QJ_MISSING ? qj_string(QJ_EMPTY) : args[0];
}

static qj_value length(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  if (in.kind == QJ_STRING) {
    qj_spend(&r->arena, n->line, in.s.len / 64);
    return qj_int((int64_t)qj_characters(in.s));
  }
  if (in.kind == QJ_LIST && in.list->form != QJ_STREAM)
    return qj_int((int64_t)in.list->count);
  if (in.kind == QJ_DICT)
    return qj_int((int64_t)in.dict->count);
  if (in.kind != QJ_UNDEFINED)
    FAIL("%s has no length", qj_type(in));
  return qj_int(0);
}

// Lists

static qj_value list_of(qj_state *r, qj_list items, qj_form form) {
  qj_value v = qj_new_list(&r->arena, 0, form);
  *v.list = (qj_list){items.items, items.count, 0, form, false};
  return v;
}

static qj_value to_list(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  return list_of(r, qj_items(r, n, in), QJ_ARRAY);
}

static qj_value first(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  if (in.kind == QJ_STRING)
    return qj_item(r, n, in, qj_int(0));
  qj_list l = qj_items(r, n, in);
  if (l.count)
    qj_put_back(in, l, 1);
  return l.count ? l.items[0] : qj_undefined(QJ_EMPTY);
}

static qj_value last(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  if (in.kind == QJ_LIST && in.list->form == QJ_STREAM)
    FAIL("the result of a filter has no 'last'. Use |list first");
  if (in.kind == QJ_STRING)
    return qj_item(r, n, in, qj_int(-1));
  qj_list l = qj_items(r, n, in);
  return l.count ? l.items[l.count - 1] : qj_undefined(QJ_EMPTY);
}

// Digits in a path are an index. A longer number is never one.
static qj_value path_part(qj_str s) {
  int64_t i = 0;
  for (size_t k = 0; k < s.len; ++k) {
    if (s.text[k] < '0' || s.text[k] > '9')
      return qj_string(s);
    i = i > INT32_MAX ? i : 10 * i + (s.text[k] - '0');
  }
  return s.len ? qj_int(i) : qj_string(s);
}

// The value that attribute='a.b' or attribute=0 names. A missing one is an
// undefined value.
static qj_value by_name(qj_state *r, const qj_node *n, qj_value v, qj_value attribute) {
  qj_spend(&r->arena, n->line, 1 + (attribute.kind == QJ_STRING ? attribute.s.len / 16 : 0));
  if (attribute.kind == QJ_MISSING || attribute.kind == QJ_NONE)
    return v;
  if (attribute.kind == QJ_INT)
    return qj_item(r, n, v, attribute);
  if (attribute.kind != QJ_STRING || memchr(attribute.s.text, ',', attribute.s.len))
    FAIL("'%s' needs the name of one attribute", n->builtin->name);
  for (qj_str rest = attribute.s;;) {
    size_t dot = qj_find(rest, (qj_str){".", NULL, 1}, 0);
    v = qj_item(r, n, v, path_part(qj_part(rest, 0, dot == SIZE_MAX ? rest.len : dot)));
    if (dot == SIZE_MAX)
      return v;
    rest = qj_part(rest, dot + 1, rest.len);
  }
}

static qj_value join(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_list l = qj_items(r, n, in);
  qj_str between = args[0].kind == QJ_MISSING ? QJ_EMPTY : text(r, n, args[0]);
  qj_builder out = {.level = r->arena.level};
  for (size_t i = 0; i < l.count; ++i) {
    if (i)
      qj_put(&r->arena, &out, between);
    qj_put(&r->arena, &out, text(r, n, by_name(r, n, l.items[i], args[1])));
  }
  return qj_string(qj_built(&out));
}

// 'sep'.join(items) takes strings only.
static qj_value join_method(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_value items = to_list(r, n, args[0], NULL);
  for (size_t i = 0; i < items.list->count; ++i)
    if (items.list->items[i].kind != QJ_STRING)
      FAIL("'join' needs strings, not %s", qj_type(items.list->items[i]));
  return join(r, n, items, (qj_value[QJ_MAX_PARAMS]){in});
}

// The input of a filter that in Jinja2 reads an item only when it's asked for
// one. Here it reads them all, so a stream it reads from can't be used again.
static qj_list lazy_items(qj_state *r, const qj_node *n, qj_value in) {
  qj_list l = qj_items(r, n, in);
  qj_share(in);
  return l;
}

// map, select and their kin take none, false and 0 for an empty list.
static qj_list items_or_none(qj_state *r, const qj_node *n, qj_value in) {
  return qj_truth(in) ? lazy_items(r, n, in) : (qj_list){0};
}

// The filter or test inside map, select and their kin. Its arguments are
// evaluated once, before the first item is read.
typedef struct {
  const qj_node *n; // NULL if there is none
  qj_value args[QJ_MAX_PARAMS];
} inner_call;

static inner_call inner_of(qj_state *r, const qj_node *n) {
  inner_call c = {.n = n->b};
  if (c.n)
    qj_arguments(r, c.n, c.args);
  return c;
}

static qj_value run_inner(qj_state *r, const inner_call *c, qj_value in) {
  qj_spend(&r->arena, c->n->line, 1);
  return c->n->builtin->run(r, c->n, in, c->args);
}

static qj_value map(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  inner_call inner = inner_of(r, n);
  qj_list l = items_or_none(r, n, in);
  qj_value out = qj_new_list(&r->arena, l.count, QJ_STREAM);
  bool outer = r->lazy;
  r->lazy = true;
  for (size_t i = 0; i < l.count; ++i) {
    qj_value v = inner.n ? run_inner(r, &inner, l.items[i]) : by_name(r, n, l.items[i], args[0]);
    bool missing = !inner.n && v.kind == QJ_UNDEFINED && args[1].kind != QJ_MISSING;
    out.list->items[i] = missing ? args[1] : v;
  }
  r->lazy = outer;
  return out;
}

// select, reject, selectattr and rejectattr: keep the items that pass a test.
static qj_value keep(qj_state *r, const qj_node *n, qj_value in, qj_value attribute, bool wanted) {
  inner_call inner = inner_of(r, n);
  qj_list l = items_or_none(r, n, in);
  qj_value out = qj_new_list(&r->arena, 0, QJ_STREAM);
  bool outer = r->lazy;
  r->lazy = true;
  for (size_t i = 0; i < l.count; ++i) {
    qj_value v = by_name(r, n, l.items[i], attribute);
    if (qj_truth(inner.n ? run_inner(r, &inner, v) : v) == wanted)
      qj_append(&r->arena, out.list, l.items[i]);
  }
  r->lazy = outer;
  return out;
}

static qj_value select_items(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return keep(r, n, in, args[0], true);
}

static qj_value reject_items(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return keep(r, n, in, args[0], false);
}

typedef struct {
  qj_value key, item;
} keyed;

// A stable merge sort: qsort() can't pass on a state to report errors to.
static void sort_keyed(qj_state *r, const qj_node *n, keyed *items, keyed *spare, size_t count,
                       bool reverse) {
  if (count < 2)
    return;
  size_t half = count / 2, i = 0, j = half;
  sort_keyed(r, n, items, spare, half, reverse);
  sort_keyed(r, n, items + half, spare, count - half, reverse);
  for (size_t k = 0; k < count; ++k) {
    bool right = i == half;
    // Keys that can't be ordered, such as two missing ones, can still be equal.
    if (i < half && j < count && !qj_equal(&r->arena, n->line, items[i].key, items[j].key)) {
      int c = qj_compare(&r->arena, n->line, items[i].key, items[j].key);
      right = reverse ? c < 0 : c > 0;
    }
    spare[k] = right ? items[j++] : items[i++];
  }
  memcpy(items, spare, count * sizeof *items);
}

static qj_value fold(qj_state *r, const qj_node *n, qj_value v, bool case_sensitive) {
  return v.kind == QJ_STRING && !case_sensitive ? qj_string(change_case(r, n, v.s, false)) : v;
}

static qj_value sorted(qj_state *r, const qj_node *n, qj_list l, qj_value attribute, bool sensitive,
                       bool reverse) {
  keyed *items = qj_alloc(&r->arena, 2 * l.count * sizeof *items);
  for (size_t i = 0; i < l.count; ++i)
    items[i] = (keyed){fold(r, n, by_name(r, n, l.items[i], attribute), sensitive), l.items[i]};
  sort_keyed(r, n, items, items + l.count, l.count, reverse);
  qj_value out = qj_new_list(&r->arena, l.count, QJ_ARRAY);
  for (size_t i = 0; i < l.count; ++i)
    out.list->items[i] = items[i].item;
  return out;
}

static qj_value sort(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  return sorted(r, n, qj_items(r, n, in), args[2], flag(args[1], false), flag(args[0], false));
}

static qj_value unique(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  qj_list l = lazy_items(r, n, in), seen = {0};
  qj_value out = qj_new_list(&r->arena, 0, QJ_STREAM);
  bool outer = r->lazy;
  r->lazy = true;
  for (size_t i = 0, k; i < l.count; ++i) {
    qj_value key = fold(r, n, by_name(r, n, l.items[i], args[1]), flag(args[0], false));
    qj_check_key(r, n, key);
    for (k = 0; k < seen.count && !qj_equal(&r->arena, n->line, seen.items[k], key);)
      ++k;
    if (k < seen.count)
      continue;
    qj_append(&r->arena, &seen, key);
    qj_append(&r->arena, out.list, l.items[i]);
  }
  r->lazy = outer;
  return out;
}

// Mappings

static qj_value pairs(qj_state *r, const qj_dict *d, qj_form form) {
  qj_value out = qj_new_list(&r->arena, d->count, form);
  for (size_t i = 0; i < d->count; ++i)
    out.list->items[i] = qj_pair(&r->arena, qj_string(d->keys[i]), d->values[i]);
  return out;
}

static qj_value items(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  if (in.kind == QJ_UNDEFINED)
    return qj_new_list(&r->arena, 0, QJ_STREAM);
  if (in.kind != QJ_DICT)
    FAIL("'items' needs a mapping, not %s", qj_type(in));
  return pairs(r, in.dict, QJ_STREAM);
}

static qj_value items_method(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)n;
  (void)args;
  return pairs(r, in.dict, QJ_VIEW);
}

static qj_value keys(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)args;
  return list_of(r, qj_items(r, n, in), QJ_VIEW);
}

static qj_value values(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  (void)n;
  (void)args;
  return list_of(r, (qj_list){.items = in.dict->values, .count = in.dict->count}, QJ_VALUES);
}

static qj_value get(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  const qj_value *v = NULL;
  if (qj_contains(r, n, in, args[0]))
    v = qj_get(&r->arena, in.dict, args[0].s);
  return v ? *v : args[1].kind == QJ_MISSING ? (qj_value){.kind = QJ_NONE} : args[1];
}

static qj_value dictsort(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  if (in.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, in);
  if (in.kind != QJ_DICT)
    FAIL("'dictsort' needs a mapping, not %s", qj_type(in));
  bool value = args[1].kind == QJ_STRING && qj_is(args[1].s, "value");
  bool key = args[1].kind == QJ_STRING && qj_is(args[1].s, "key");
  if (!key && !value && args[1].kind != QJ_MISSING)
    FAIL("'dictsort' sorts by 'key' or 'value'");
  return sorted(r, n, *pairs(r, in.dict, QJ_ARRAY).list, qj_int(value), flag(args[0], false),
                flag(args[2], false));
}

// Tests

#define TEST(name, condition)                                                                      \
  static qj_value name(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {        \
    (void)r, (void)n, (void)in, (void)args;                                                       \
    return qj_bool(condition);                                                                     \
  }
TEST(is_defined, in.kind != QJ_UNDEFINED)
TEST(is_undefined, in.kind == QJ_UNDEFINED)
TEST(is_none, in.kind == QJ_NONE)
TEST(is_boolean, in.kind == QJ_BOOL)
TEST(is_true, in.kind == QJ_BOOL && in.b)
TEST(is_false, in.kind == QJ_BOOL && !in.b)
TEST(is_integer, in.kind == QJ_INT)
TEST(is_float, in.kind == QJ_FLOAT)
TEST(is_number, in.kind == QJ_INT || in.kind == QJ_FLOAT || in.kind == QJ_BOOL)
TEST(is_string, in.kind == QJ_STRING)
TEST(is_mapping, in.kind == QJ_DICT)
// Jinja2's undefined value has a length and can be looped over and called, if
// only to report the error, so it passes these three.
TEST(is_callable, in.kind == QJ_MACRO || in.kind == QJ_FUNCTION || in.kind == QJ_METHOD ||
                      in.kind == QJ_UNDEFINED)
TEST(is_iterable, in.kind == QJ_STRING || in.kind == QJ_LIST || in.kind == QJ_DICT ||
                      in.kind == QJ_UNDEFINED)
TEST(is_sequence, in.kind == QJ_STRING || in.kind == QJ_DICT || in.kind == QJ_UNDEFINED ||
                      (in.kind == QJ_LIST && in.list->form < QJ_VIEW))
TEST(is_equal, qj_equal(&r->arena, n->line, in, args[0]))
TEST(is_not_equal, !qj_equal(&r->arena, n->line, in, args[0]))
TEST(is_less, qj_compare(&r->arena, n->line, in, args[0]) < 0)
TEST(is_at_most, qj_compare(&r->arena, n->line, in, args[0]) <= 0)
TEST(is_greater, qj_compare(&r->arena, n->line, in, args[0]) > 0)
TEST(is_at_least, qj_compare(&r->arena, n->line, in, args[0]) >= 0)
TEST(is_in, qj_contains(r, n, args[0], in))
TEST(is_odd, whole(r, n, in) % 2 != 0)
TEST(is_even, whole(r, n, in) % 2 == 0)

// Python's 'is'. Only the three constants have a sure answer.
static qj_value is_same(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  if (args[0].kind != QJ_BOOL && args[0].kind != QJ_NONE)
    FAIL("'sameas' works with true, false and none only");
  return qj_bool(in.kind == args[0].kind && (in.kind == QJ_NONE || in.b == args[0].b));
}

static qj_value is_divisible(qj_state *r, const qj_node *n, qj_value in, const qj_value *args) {
  int64_t v = whole(r, n, in), by = whole(r, n, args[0]);
  if (!by)
    FAIL("division by zero");
  return qj_bool(by == -1 || v % by == 0);
}

// Functions

static const char *const functions[] = {"range",           "namespace",    "dict",
                                        "raise_exception", "strftime_now", NULL};

const char *qj_function_name(uint32_t i) { return functions[i]; }

static qj_value range(qj_state *r, const qj_node *n, const qj_argument *args, uint32_t count) {
  int64_t v[3] = {0, 0, 1};
  if (!count || count > 3)
    FAIL("'range' takes one to three numbers");
  for (uint32_t i = 0; i < count; ++i)
    if (args[i].name.len || !qj_as_int(args[i].value, &v[count == 1 ? 1 : i]))
      FAIL("'range' takes whole numbers");
  // The sandbox's limit is 100,000 numbers. These bounds keep the sums below
  // from overflowing.
  for (int i = 0; i < 3; ++i)
    if (v[i] > INT64_MAX / 4 || v[i] < -(INT64_MAX / 4))
      FAIL("a number is out of range");
  if (!v[2])
    FAIL("'range' needs a step other than 0");
  int64_t size = v[2] > 0 ? (v[1] - v[0] + v[2] - 1) / v[2] : (v[0] - v[1] - v[2] - 1) / -v[2];
  if (size > 100000)
    FAIL("'range' gives at most 100000 numbers");
  qj_value out = qj_new_list(&r->arena, size > 0 ? (size_t)size : 0, QJ_RANGE);
  for (size_t i = 0; i < out.list->count; ++i)
    out.list->items[i] = qj_int(v[0] + (int64_t)i * v[2]);
  return out;
}

static qj_value strftime_now(qj_state *r, const qj_node *n, qj_str format) {
  char pattern[256], out[512];
  struct tm now;
  if (format.len >= sizeof pattern - 1 || memchr(format.text, 0, format.len) ||
      !localtime_r(&r->now, &now))
    FAIL("'strftime_now' can't use this format");
  // The space tells an empty result from one that doesn't fit.
  snprintf(pattern, sizeof pattern, "%.*s ", (int)format.len, format.text);
  size_t len = strftime(out, sizeof out, pattern, &now);
  if (!len)
    FAIL("'strftime_now' gives a text that is too long");
  return qj_string(qj_copy(&r->arena, out, len - 1, 0));
}

qj_value qj_call_function(qj_state *r, const qj_node *n, int64_t function, const qj_argument *args,
                          uint32_t count) {
  qj_str name = {functions[function], NULL, strlen(functions[function])};
  if (qj_is(name, "range"))
    return range(r, n, args, count);
  if (qj_is(name, "namespace") || qj_is(name, "dict")) {
    bool space = qj_is(name, "namespace");
    qj_value v = {.kind = space ? QJ_NAMESPACE : QJ_DICT,
                  .dict = qj_alloc(&r->arena, sizeof(qj_dict))};
    v.dict->level = r->arena.level;
    for (uint32_t i = 0; i < count; ++i) {
      if (!args[i].name.len)
        FAIL("'%.*s' takes only name=value here", QJ_PRINT(name));
      if (space && *args[i].name.text == '_')
        FAIL("a namespace's attribute can't start with an underscore");
      qj_set(&r->arena, v.dict, args[i].name, args[i].value);
    }
    return v;
  }
  if (count != 1 || args->name.len || args->value.kind != QJ_STRING)
    FAIL("'%.*s' takes one string", QJ_PRINT(name));
  if (qj_is(name, "strftime_now"))
    return strftime_now(r, n, args->value.s);
  // The template's own words, such as "Conversation roles must alternate".
  qj_fail(&r->arena, 0, "%.*s", QJ_PRINT(args->value.s));
}

// Tables

static const qj_builtin filters[] = {
    {"count", length, "", 0, 0},
    {"d", default_value, "default_value boolean", 0, 0},
    {"default", default_value, "default_value boolean", 0, 0},
    {"dictsort", dictsort, "case_sensitive by reverse", 0, 0},
    {"first", first, "", 0, 0},
    {"float", to_float, "default", 0, 0},
    {"int", to_int, "default", 0, 0},
    {"items", items, "", 0, 0},
    {"join", join, "d attribute", 0, 0},
    {"last", last, "", 0, 0},
    {"length", length, "", 0, 0},
    {"list", to_list, "", 0, 0},
    {"lower", lower, "", 0, 0},
    {"map", map, "!attribute default", QJ_PER_FILTER, 0},
    {"reject", reject_items, "", QJ_PER_TEST, 0},
    {"rejectattr", reject_items, "", QJ_PER_ATTRIBUTE_TEST, 0},
    {"replace", replace, "!old !new count", 0, 0},
    {"safe", safe, "", 0, 0},
    {"select", select_items, "", QJ_PER_TEST, 0},
    {"selectattr", select_items, "", QJ_PER_ATTRIBUTE_TEST, 0},
    {"sort", sort, "reverse case_sensitive attribute", 0, 0},
    {"string", to_string, "", 0, 0},
    {"tojson", tojson, "ensure_ascii indent separators sort_keys", 0, 0},
    {"trim", trim, "chars", 0, 0},
    {"unique", unique, "case_sensitive attribute", 0, 0},
    {"upper", upper, "", 0, 0},
    {0},
};

static const qj_builtin tests[] = {
    {"!=", is_not_equal, "!other", 0, 0},
    {"<", is_less, "!other", 0, 0},
    {"<=", is_at_most, "!other", 0, 0},
    {"==", is_equal, "!other", 0, 0},
    {">", is_greater, "!other", 0, 0},
    {">=", is_at_least, "!other", 0, 0},
    {"boolean", is_boolean, "", 0, 0},
    {"callable", is_callable, "", 0, 0},
    {"defined", is_defined, "", 0, 0},
    {"divisibleby", is_divisible, "!num", 0, 0},
    {"eq", is_equal, "!other", 0, 0},
    {"equalto", is_equal, "!other", 0, 0},
    {"even", is_even, "", 0, 0},
    {"false", is_false, "", 0, 0},
    {"float", is_float, "", 0, 0},
    {"ge", is_at_least, "!other", 0, 0},
    {"greaterthan", is_greater, "!other", 0, 0},
    {"gt", is_greater, "!other", 0, 0},
    {"in", is_in, "!seq", 0, 0},
    {"integer", is_integer, "", 0, 0},
    {"iterable", is_iterable, "", 0, 0},
    {"le", is_at_most, "!other", 0, 0},
    {"lessthan", is_less, "!other", 0, 0},
    {"lt", is_less, "!other", 0, 0},
    {"mapping", is_mapping, "", 0, 0},
    {"ne", is_not_equal, "!other", 0, 0},
    {"none", is_none, "", 0, 0},
    {"number", is_number, "", 0, 0},
    {"odd", is_odd, "", 0, 0},
    {"sameas", is_same, "!other", 0, 0},
    {"sequence", is_sequence, "", 0, 0},
    {"string", is_string, "", 0, 0},
    {"true", is_true, "", 0, 0},
    {"undefined", is_undefined, "", 0, 0},
    {0},
};

static const qj_builtin methods[] = {
    {"endswith", ends_with, "!suffix", 0, QJ_STRING},
    {"find", find, "!sub", 0, QJ_STRING},
    {"get", get, "!key default", 0, QJ_DICT},
    {"items", items_method, "", 0, QJ_DICT},
    {"join", join_method, "!iterable", 0, QJ_STRING},
    {"keys", keys, "", 0, QJ_DICT},
    {"lower", lower, "", 0, QJ_STRING},
    {"lstrip", left_strip, "chars", 0, QJ_STRING},
    {"replace", replace, "!old !new count", 0, QJ_STRING},
    {"rstrip", right_strip, "chars", 0, QJ_STRING},
    {"split", split, "sep maxsplit", 0, QJ_STRING},
    {"startswith", starts_with, "!prefix", 0, QJ_STRING},
    {"strip", trim, "chars", 0, QJ_STRING},
    {"upper", upper, "", 0, QJ_STRING},
    {"values", values, "", 0, QJ_DICT},
    {0},
};

static const qj_builtin *find_builtin(const qj_builtin *table, qj_str name) {
  for (; table->name; ++table)
    if (qj_is(name, table->name))
      return table;
  return NULL;
}

const qj_builtin *qj_find_filter(qj_str name) { return find_builtin(filters, name); }
const qj_builtin *qj_find_test(qj_str name) { return find_builtin(tests, name); }
const qj_builtin *qj_find_method(qj_str name) { return find_builtin(methods, name); }

bool qj_unsupported_method(qj_str name) {
  return qj_listed(
      "append as_integer_ratio bit_count bit_length capitalize casefold center clear conjugate "
      "copy count encode expandtabs extend format format_map from_bytes fromkeys hex index insert "
      "isalnum isalpha isascii isdecimal isdigit isidentifier islower isnumeric isprintable "
      "isspace istitle isupper is_integer ljust maketrans partition pop popitem remove "
      "removeprefix removesuffix reverse rfind rindex rjust rpartition rsplit setdefault sort "
      "splitlines swapcase title to_bytes translate update zfill",
      name);
}
