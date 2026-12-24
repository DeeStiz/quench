// Regular expressions of JSON Schema's "pattern" as grammars for the inside of
// a string. The syntax is ECMA-262's, without look-around, back-references
// and word boundaries, which a grammar of this kind cannot follow.
#include "json_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  LAST_CHAR = 0x10FFFF,
  MAX_GROUPS = 100,
  FOREVER = UINT32_MAX,
  MAX_STEPS = 8 * QG_MAX_PLACES, // of emit, for all patterns of a grammar
};

typedef struct {
  uint32_t lo, hi;
} span; // of code points

typedef struct {
  uint32_t first, count; // spans, sorted and apart
  uint32_t rest;         // the rule for its characters that need more than one byte
  int ready;
} charset;

enum { N_EMPTY, N_SET, N_THEN, N_OR, N_REPEAT };
typedef struct {
  uint32_t a, b, min, max;
  uint8_t kind;
} node;

typedef struct {
  qjs_builder *b;
  qg_grammar *g;
  const unsigned char *s, *end;
  const char *why;
  node *nodes;
  span *spans;
  charset *sets;
  uint32_t node_count, node_cap, span_count, span_cap, set_count, set_cap, groups;
} pattern;

static uint32_t fail(pattern *p, const char *why) {
  if (!p->why)
    p->why = why;
  return QG_NONE;
}

static int room(pattern *p, void **items, uint32_t *capacity, uint32_t count, size_t size) {
  if (count < *capacity)
    return 1;
  uint32_t want = *capacity ? *capacity * 2 : 32;
  void *more = realloc(*items, want * size);
  if (!more) {
    fail(p, "needs too much memory");
    return 0;
  }
  *items = more;
  *capacity = want;
  return 1;
}

static uint32_t add_node(pattern *p, node n) {
  if (p->why || !room(p, (void **)&p->nodes, &p->node_cap, p->node_count, sizeof n))
    return QG_NONE;
  p->nodes[p->node_count] = n;
  return p->node_count++;
}

// ---- Character sets ------------------------------------------------------------

static void add_span(pattern *p, uint32_t lo, uint32_t hi) {
  if (lo <= hi && room(p, (void **)&p->spans, &p->span_cap, p->span_count, sizeof *p->spans))
    p->spans[p->span_count++] = (span){lo, hi};
}

static int by_start(const void *a, const void *b) {
  const span *x = a, *y = b;
  return (x->lo > y->lo) - (x->lo < y->lo);
}

// Makes the spans added since first a set of their own.
static uint32_t close_set(pattern *p, uint32_t first, int negate) {
  span *s = p->spans + first;
  uint32_t n = 0, count = p->span_count - first;
  if (count)
    qsort(s, count, sizeof *s, by_start);
  for (uint32_t i = 0; i < count; ++i) {
    if (n && s[i].lo <= s[n - 1].hi + 1) {
      if (s[i].hi > s[n - 1].hi)
        s[n - 1].hi = s[i].hi;
    } else {
      s[n++] = s[i];
    }
  }
  p->span_count = first + n;
  if (negate) {
    uint32_t from = 0;
    for (uint32_t i = 0; i < n; ++i) { // the gaps, written over the spans
      span one = p->spans[first + i];
      p->spans[first + i] = (span){from, one.lo - 1};
      from = one.hi + 1;
    }
    add_span(p, from, LAST_CHAR);
    if (n && p->spans[first].hi == UINT32_MAX) { // it began at 0: no gap there
      memmove(p->spans + first, p->spans + first + 1,
              (p->span_count - first - 1) * sizeof *p->spans);
      --p->span_count;
    }
  }
  if (p->why || !room(p, (void **)&p->sets, &p->set_cap, p->set_count, sizeof *p->sets))
    return QG_NONE;
  p->sets[p->set_count] = (charset){first, p->span_count - first, QG_NONE, 0};
  return add_node(p, (node){.kind = N_SET, .a = p->set_count++});
}

// \d, \w and \s, and their opposites in upper case.
static void add_class(pattern *p, int name) {
  static const span digit[] = {{'0', '9'}};
  static const span word[] = {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
  static const span space[] = {{9, 13},           {32, 32},         {0xA0, 0xA0},
                               {0x1680, 0x1680},  {0x2000, 0x200A}, {0x2028, 0x2029},
                               {0x202F, 0x202F},  {0x205F, 0x205F}, {0x3000, 0x3000},
                               {0xFEFF, 0xFEFF}};
  const span *of = name == 'd' || name == 'D' ? digit : name == 'w' || name == 'W' ? word : space;
  size_t count = of == digit ? 1 : of == word ? 4 : sizeof space / sizeof *space;
  uint32_t from = 0;
  for (size_t i = 0; i < count; ++i) {
    if (name >= 'a')
      add_span(p, of[i].lo, of[i].hi);
    else
      add_span(p, from, of[i].lo - 1); // no class begins at 0
    from = of[i].hi + 1;
  }
  if (name < 'a')
    add_span(p, from, LAST_CHAR);
}

// ---- Reading ---------------------------------------------------------------------

static uint32_t code_point(pattern *p) { // the text is valid UTF-8
  uint32_t c = *p->s++;
  int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
  if (more)
    c &= 0x3Fu >> more;
  while (more-- && p->s < p->end)
    c = c << 6 | (*p->s++ & 0x3F);
  return c;
}

static int hex_digit(int c) {
  return c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
}

static int hex_value(pattern *p, int count, uint32_t *out) {
  const unsigned char *s = p->s;
  *out = 0;
  while (count--) {
    int d = s < p->end ? hex_digit(*s++) : -1;
    if (d < 0)
      return 0;
    *out = *out << 4 | (uint32_t)d;
  }
  p->s = s;
  return 1;
}

#define NOT_VALID "is not a valid regular expression"

// After a backslash. Returns one character, or QG_NONE after adding a class's
// spans or failing.
static uint32_t escaped(pattern *p, int in_class) {
  uint32_t v = 0;
  if (p->s == p->end)
    return fail(p, NOT_VALID);
  uint32_t c = code_point(p);
  switch (c) {
  case 'd': case 'D': case 'w': case 'W': case 's': case 'S':
    add_class(p, (int)c);
    return QG_NONE;
  case 't': return '\t';
  case 'n': return '\n';
  case 'v': return '\v';
  case 'f': return '\f';
  case 'r': return '\r';
  case '0': return 0;
  case 'x':
    return hex_value(p, 2, &v) ? v : fail(p, NOT_VALID);
  case 'u':
    if (p->s < p->end && *p->s == '{') {
      ++p->s;
      while (p->s < p->end && *p->s != '}') {
        int d = hex_digit(*p->s++);
        if (d < 0 || (v = v << 4 | (uint32_t)d) > LAST_CHAR)
          return fail(p, NOT_VALID);
      }
      if (p->s == p->end)
        return fail(p, NOT_VALID);
      ++p->s;
      return v;
    }
    if (!hex_value(p, 4, &v))
      return fail(p, NOT_VALID);
    if (v >= 0xD800 && v < 0xDC00 && p->end - p->s >= 6 && p->s[0] == '\\' && p->s[1] == 'u') {
      uint32_t low;
      p->s += 2;
      if (!hex_value(p, 4, &low) || low < 0xDC00 || low > 0xDFFF)
        return fail(p, NOT_VALID);
      v = 0x10000 + ((v - 0xD800) << 10) + (low - 0xDC00);
    }
    return v;
  case 'b':
    if (in_class)
      return '\b';
    return fail(p, "uses \\b, which is not supported");
  case 'B': return fail(p, "uses \\B, which is not supported");
  case 'c': return fail(p, "uses \\c, which is not supported");
  case 'k': return fail(p, "uses a back-reference, which is not supported");
  case 'p': case 'P': return fail(p, "uses \\p, which is not supported");
  }
  if (c >= '1' && c <= '9')
    return fail(p, "uses a back-reference, which is not supported");
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
    return fail(p, "uses an unknown escape");
  return c;
}

// After the opening bracket of a class.
static uint32_t char_class(pattern *p) {
  uint32_t first = p->span_count;
  int negate = p->s < p->end && *p->s == '^';
  p->s += negate;
  while (!p->why) {
    if (p->s == p->end)
      return fail(p, NOT_VALID);
    if (*p->s == ']') {
      ++p->s;
      break;
    }
    uint32_t c = code_point(p);
    if (c == '\\' && (c = escaped(p, 1)) == QG_NONE)
      continue; // a class, already added
    uint32_t to = c;
    if (p->end - p->s >= 2 && p->s[0] == '-' && p->s[1] != ']') {
      ++p->s;
      to = code_point(p);
      if (to == '\\' && (to = escaped(p, 1)) == QG_NONE) {
        add_span(p, '-', '-'); // [a-\d]: the dash stands for itself
        to = c;
      }
      if (to < c)
        return fail(p, NOT_VALID);
    }
    add_span(p, c, to);
  }
  return close_set(p, first, negate);
}

static uint32_t either(pattern *p, int nested);

// {n}, {n,} or {n,m}; anything else leaves the brace to stand for itself.
static int counted(pattern *p, uint32_t *min, uint32_t *max) {
  const unsigned char *s = p->s + 1;
  uint32_t value[2] = {0, FOREVER};
  int digits = 0;
  for (; s < p->end && *s >= '0' && *s <= '9'; ++s, ++digits)
    value[0] = value[0] > 100000 ? value[0] : value[0] * 10 + (*s - '0');
  if (!digits || s == p->end)
    return 0;
  if (*s == ',') {
    ++s;
    if (s < p->end && *s >= '0' && *s <= '9')
      for (value[1] = 0; s < p->end && *s >= '0' && *s <= '9'; ++s)
        value[1] = value[1] > 100000 ? value[1] : value[1] * 10 + (*s - '0');
  } else {
    value[1] = value[0];
  }
  if (s == p->end || *s != '}')
    return 0;
  p->s = s + 1;
  *min = value[0];
  *max = value[1];
  return 1;
}

static uint32_t atom(pattern *p) {
  uint32_t first = p->span_count, c = code_point(p), one;
  switch (c) {
  case '(':
    if (p->s < p->end && *p->s == '?') {
      if (p->end - p->s < 2)
        return fail(p, NOT_VALID);
      if (p->s[1] == '=' || p->s[1] == '!')
        return fail(p, "uses look-ahead, which is not supported");
      if (p->s[1] == '<' && p->end - p->s > 2 && (p->s[2] == '=' || p->s[2] == '!'))
        return fail(p, "uses look-behind, which is not supported");
      if (p->s[1] == '<') { // a name says nothing about the text
        while (p->s < p->end && *p->s != '>')
          ++p->s;
        if (p->s == p->end)
          return fail(p, NOT_VALID);
        ++p->s;
      } else if (p->s[1] == ':') {
        p->s += 2;
      } else {
        return fail(p, "uses an unknown kind of group");
      }
    }
    if (++p->groups > MAX_GROUPS)
      return fail(p, "nests too many groups");
    one = either(p, 1);
    --p->groups;
    if (p->why || p->s == p->end || *p->s != ')')
      return fail(p, NOT_VALID);
    ++p->s;
    return one;
  case '[':
    return char_class(p);
  case '.':
    add_span(p, '\n', '\n');
    add_span(p, '\r', '\r');
    add_span(p, 0x2028, 0x2029);
    return close_set(p, first, 1);
  case '^':
  case '$':
    return fail(p, "uses ^ or $ inside the expression, which is not supported");
  case '*':
  case '+':
  case '?':
    return fail(p, NOT_VALID);
  case '\\':
    if ((c = escaped(p, 0)) == QG_NONE)
      return p->why ? QG_NONE : close_set(p, first, 0);
  }
  add_span(p, c, c);
  return close_set(p, first, 0);
}

static uint32_t repeated(pattern *p) {
  uint32_t one = atom(p), min = 1, max = 1;
  if (p->why || p->s == p->end)
    return one;
  switch (*p->s) {
  case '*': min = 0, max = FOREVER; ++p->s; break;
  case '+': max = FOREVER; ++p->s; break;
  case '?': min = 0; ++p->s; break;
  case '{':
    if (!counted(p, &min, &max))
      return one;
    break;
  default: return one;
  }
  if (p->s < p->end && *p->s == '?')
    ++p->s; // lazy or greedy, the text allowed is the same
  if (min > max)
    return fail(p, NOT_VALID);
  if (p->s < p->end && (*p->s == '*' || *p->s == '+' || *p->s == '?'))
    return fail(p, NOT_VALID);
  return add_node(p, (node){.kind = N_REPEAT, .a = one, .min = min, .max = max});
}

static uint32_t sequence(pattern *p, int nested) {
  uint32_t all = add_node(p, (node){.kind = N_EMPTY});
  while (!p->why && p->s < p->end && *p->s != '|' && !(nested && *p->s == ')')) {
    if (!nested && *p->s == '$' && (p->s + 1 == p->end || p->s[1] == '|'))
      break;
    if (!nested && *p->s == ')')
      return fail(p, NOT_VALID);
    uint32_t next = repeated(p);
    all = add_node(p, (node){.kind = N_THEN, .a = all, .b = next});
  }
  return all;
}

static uint32_t either(pattern *p, int nested) {
  uint32_t all = sequence(p, nested);
  while (!p->why && p->s < p->end && *p->s == '|') {
    ++p->s;
    uint32_t next = sequence(p, nested);
    all = add_node(p, (node){.kind = N_OR, .a = all, .b = next});
  }
  return all;
}

// ---- Writing ---------------------------------------------------------------------

static unsigned encode(uint32_t c, uint8_t out[4]) {
  if (c < 0x800) {
    out[0] = (uint8_t)(0xC0 | c >> 6);
    out[1] = (uint8_t)(0x80 | (c & 63));
    return 2;
  }
  if (c < 0x10000) {
    out[0] = (uint8_t)(0xE0 | c >> 12);
    out[1] = (uint8_t)(0x80 | (c >> 6 & 63));
    out[2] = (uint8_t)(0x80 | (c & 63));
    return 3;
  }
  out[0] = (uint8_t)(0xF0 | c >> 18);
  out[1] = (uint8_t)(0x80 | (c >> 12 & 63));
  out[2] = (uint8_t)(0x80 | (c >> 6 & 63));
  out[3] = (uint8_t)(0x80 | (c & 63));
  return 4;
}

// The UTF-8 of every character from lo to hi, all above ASCII: split until
// each part is one range per byte.
static uint32_t utf8(qg_grammar *g, uint32_t lo, uint32_t hi) {
  static const uint32_t steps[] = {0x7FF, 0xD7FF, 0xDFFF, 0xFFFF};
  if (lo > hi)
    return QG_NONE;
  if (lo >= 0xD800 && hi <= 0xDFFF)
    return QG_NONE; // halves of surrogate pairs are not characters
  for (int i = 0; i < 4; ++i)
    if (lo <= steps[i] && hi > steps[i])
      return qg_or(g, utf8(g, lo, steps[i]), utf8(g, steps[i] + 1, hi));
  for (unsigned bits = 6; bits <= 18; bits += 6) {
    uint32_t low = (1u << bits) - 1;
    if ((lo & ~low) == (hi & ~low))
      break;
    if (lo & low)
      return qg_or(g, utf8(g, lo, lo | low), utf8(g, (lo | low) + 1, hi));
    if ((hi & low) != low)
      return qg_or(g, utf8(g, lo, (hi & ~low) - 1), utf8(g, hi & ~low, hi));
  }
  uint8_t from[4], to[4];
  unsigned n = encode(lo, from);
  encode(hi, to);
  uint32_t at = QG_END;
  while (n--)
    at = qg_bytes(g, (const uint8_t[][2]){{from[n], to[n]}}, 1, at);
  return at;
}

static int holds(const pattern *p, const charset *s, uint32_t c) {
  for (uint32_t i = 0; i < s->count && c >= p->spans[s->first + i].lo; ++i)
    if (c <= p->spans[s->first + i].hi)
      return 1;
  return 0;
}

// One character of the set, as it is written inside a string.
static uint32_t one_of(pattern *p, charset *s, uint32_t next) {
  const char *stop = p->b->stop; // without it, JSON's escapes apply
  const unsigned never = !stop && p->b->never ? (uint8_t)*p->b->never : 0;
  uint8_t plain[64][2];
  size_t n = 0;
  for (unsigned c = stop ? 1 : 0x20; c < 0x7F; ++c) {
    if ((stop ? c == '\r' || c == (uint8_t)*stop : c == '"' || c == '\\') || c == never || !holds(p, s, c))
      continue;
    if (n && plain[n - 1][1] == c - 1)
      plain[n - 1][1] = (uint8_t)c;
    else
      plain[n][0] = plain[n][1] = (uint8_t)c, ++n;
  }
  if (!s->ready) {
    char text[34][8];
    qg_word words[34];
    size_t count = 0;
    for (unsigned c = 1; c < 0x20 && !stop; ++c) {
      if (!holds(p, s, c))
        continue;
      const char *shorter = c == '\b' ? "\\b" : c == '\t' ? "\\t" : c == '\n' ? "\\n"
                          : c == '\f' ? "\\f" : c == '\r' ? "\\r" : NULL;
      if (shorter)
        snprintf(text[count], sizeof *text, "%s", shorter);
      else
        snprintf(text[count], sizeof *text, "\\u%04x", c);
      ++count;
    }
    if (!stop && holds(p, s, '"'))
      snprintf(text[count++], sizeof *text, "\\\"");
    if (!stop && holds(p, s, '\\'))
      snprintf(text[count++], sizeof *text, "\\\\");
    if (never && holds(p, s, never))
      snprintf(text[count++], sizeof *text, "\\u%04x", never);
    for (size_t i = 0; i < count; ++i)
      words[i] = (qg_word){text[i], strlen(text[i]), QG_END};
    uint32_t start = qg_words(p->g, words, count);
    for (uint32_t i = 0; i < s->count; ++i) {
      span one = p->spans[s->first + i];
      if (one.lo <= 0x80 && one.hi == LAST_CHAR)
        start = qg_or(p->g, start, qjs_beyond_ascii(p->b, QG_END));
      else if (one.hi >= 0x80)
        start = qg_or(p->g, start, utf8(p->g, one.lo < 0x80 ? 0x80 : one.lo, one.hi));
    }
    if (start != QG_NONE) {
      s->rest = qg_rule(p->g);
      qg_define(p->g, s->rest, start);
    }
    s->ready = 1;
  }
  uint32_t at = n ? qg_bytes(p->g, (const uint8_t(*)[2])plain, n, next) : QG_NONE;
  return s->rest == QG_NONE ? at : qg_or(p->g, at, qg_call(p->g, s->rest, next));
}

static uint32_t emit(pattern *p, uint32_t index, uint32_t next) {
  uint32_t at = QG_NONE;
  for (;;) {
    if (p->why || ++p->b->pattern_steps > MAX_STEPS)
      return fail(p, "takes too many steps");
    node n = p->nodes[index];
    switch (n.kind) {
    case N_EMPTY:
      return qg_or(p->g, at, next);
    case N_SET:
      return qg_or(p->g, at, one_of(p, &p->sets[n.a], next));
    case N_THEN:
      next = emit(p, n.b, next);
      index = n.a;
      continue;
    case N_OR:
      at = qg_or(p->g, at, emit(p, n.b, next));
      index = n.a;
      continue;
    }
    // After the k-th copy the text may go on to next once k reaches min.
    uint32_t after = next, k = n.max;
    if (n.max == FOREVER) {
      after = qg_loop(p->g);
      qg_loop_close(p->g, after, emit(p, n.a, after), next);
      k = n.min;
    }
    for (; k && qg_places(p->g) < QG_MAX_PLACES; --k) {
      uint32_t one = emit(p, n.a, after);
      if (one == after) // the body adds nothing, and neither do further copies
        break;
      uint32_t copies = qg_or(p->g, one, k > n.min ? next : QG_NONE);
      if (copies == after) // the same until the copies that must be there
        k = n.min + 1;
      after = copies;
    }
    return qg_or(p->g, at, after);
  }
}

uint32_t qjs_pattern(qjs_builder *b, const char *text, size_t len, uint32_t next,
                    const char **why) {
  qg_grammar *g = b->g;
  pattern p = {.b = b, .g = g, .s = (const unsigned char *)text};
  p.end = p.s + len;
  // The expression may match anywhere, so each choice without an anchor may
  // have any text before or after it.
  uint32_t end = qjs_close(b, next), start = QG_NONE;
  uint32_t loose = qg_loop(g);
  qg_loop_close(g, loose, qjs_character(b, loose, next), QG_NONE);
  do {
    int from = p.s < p.end && *p.s == '^';
    p.s += from;
    uint32_t root = sequence(&p, 0);
    int to = !p.why && p.s < p.end && *p.s == '$';
    p.s += to;
    if (p.why)
      break;
    uint32_t at = emit(&p, root, to ? end : loose);
    if (!from) {
      uint32_t before = qg_loop(g);
      qg_loop_close(g, before, qjs_character(b, before, QG_NONE), at);
      at = before;
    }
    start = qg_or(g, start, at);
  } while (p.s < p.end && *p.s++ == '|');
  free(p.nodes);
  free(p.spans);
  free(p.sets);
  if (p.why)
    *why = p.why;
  else if (start == QG_NONE)
    *why = "matches nothing that can be written";
  return p.why ? QG_NONE : start;
}
