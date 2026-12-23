// The strings of constrained replies: JSON's, with quotes and escapes, and
// the bare ones that some tool-call formats use.
#include "json_internal.h"

#include <stdlib.h>
#include <string.h>

enum {
  C_BAD, C_PLAIN, C_QUOTE, C_ESCAPE, C_TWO, C_E0, C_THREE, C_ED, C_F0, C_FOUR, C_F4,
  // In bare strings, which have neither quotes nor escapes:
  C_START = C_QUOTE, // the first byte of what ends the string
  C_WANTED = C_ESCAPE, // its next byte
  // In JSON strings that must not contain a text (b->never):
  C_FIRST = C_F4 + 1, // its first byte
  C_NEXT, // the byte that would go on with it
};

static void json_classes(uint8_t c[256]) {
  memset(c, C_BAD, 256);
  memset(c + 0x20, C_PLAIN, 0x7F - 0x20);
  c['"'] = C_QUOTE;
  c['\\'] = C_ESCAPE;
  memset(c + 0xC2, C_TWO, 0xE0 - 0xC2);
  memset(c + 0xE0, C_THREE, 0xF0 - 0xE0);
  c[0xE0] = C_E0;
  c[0xED] = C_ED;
  memset(c + 0xF0, C_FOUR, 0xF4 - 0xF0);
  c[0xF0] = C_F0;
  c[0xF4] = C_F4;
}

// The byte classes of a bare string whose end has matched at bytes so far. A
// counted string has no CR: tool-call readers drop one before a line feed.
static void bare_classes(uint8_t c[256], const char *stop, size_t at, int counted) {
  json_classes(c);
  memset(c + 1, C_PLAIN, 0x7F);
  if (counted)
    c['\r'] = C_BAD;
  c[(uint8_t)stop[0]] = C_START;
  c[(uint8_t)stop[at]] = C_WANTED;
}

uint32_t qjs_range(qg_grammar *g, uint8_t lo, uint8_t hi, uint32_t next) {
  return qg_bytes(g, (const uint8_t[][2]){{lo, hi}}, 1, next);
}

uint32_t qjs_rule_of(qg_grammar *g, uint32_t start) {
  uint32_t rule = qg_rule(g);
  qg_define(g, rule, start);
  return rule;
}

static uint32_t hex(qg_grammar *g, unsigned count, uint32_t next) {
  static const uint8_t digits[][2] = {{'0', '9'}, {'a', 'f'}, {'A', 'F'}};
  while (count--)
    next = qg_bytes(g, digits, 3, next);
  return next;
}

// The rest of an escape after its backslash. \u takes any code unit but a NUL
// or half of a surrogate pair.
static uint32_t escape_rule(qg_grammar *g) {
  static const uint8_t simple[][2] = {{'"', '"'}, {'\\', '\\'}, {'/', '/'}, {'b', 'b'},
                                      {'f', 'f'}, {'n', 'n'}, {'r', 'r'}, {'t', 't'}};
  static const uint8_t above0[][2] = {{'1', '9'}, {'a', 'f'}, {'A', 'F'}};
  static const uint8_t first[][2] = {{'1', '9'}, {'a', 'c'}, {'A', 'C'}, {'e', 'f'}, {'E', 'F'}};
  static const uint8_t d[][2] = {{'d', 'd'}, {'D', 'D'}};
  static const uint8_t high[][2] = {{'8', '9'}, {'a', 'b'}, {'A', 'B'}};
  static const uint8_t low[][2] = {{'c', 'f'}, {'C', 'F'}};
  uint32_t two = hex(g, 2, QG_END), three = hex(g, 1, two);
  uint32_t zeros = qg_bytes(g, above0, 3, QG_END); // 000x
  zeros = qg_or(g, qjs_range(g, '0', '0', zeros), qg_bytes(g, above0, 3, hex(g, 1, QG_END)));
  zeros = qg_or(g, qjs_range(g, '0', '0', zeros), qg_bytes(g, above0, 3, two));
  uint32_t second = qg_text(g, "\\u", 2, qg_bytes(g, d, 2, qg_bytes(g, low, 2, two)));
  uint32_t pair = qg_bytes(g, high, 3, hex(g, 2, second));
  uint32_t unit = qg_or(g, qjs_range(g, '0', '0', zeros), qg_bytes(g, first, 5, three));
  unit = qg_or(g, unit, qg_bytes(g, d, 2, qg_or(g, qjs_range(g, '0', '7', two), pair)));
  return qjs_rule_of(g, qg_or(g, qg_bytes(g, simple, 8, QG_END), qjs_range(g, 'u', 'u', unit)));
}

void qjs_prepare_strings(qjs_builder *b) {
  qg_grammar *g = b->g;
  b->tail1 = qjs_rule_of(g, qjs_range(g, 0x80, 0xBF, QG_END));
  b->tail2 = qjs_rule_of(g, qjs_range(g, 0x80, 0xBF, qjs_range(g, 0x80, 0xBF, QG_END)));
  b->tail3 = qjs_rule_of(g, qjs_range(g, 0x80, 0xBF, qg_call(g, b->tail2, QG_END)));
  b->after_e0 = qjs_rule_of(g, qjs_range(g, 0xA0, 0xBF, qg_call(g, b->tail1, QG_END)));
  b->after_ed = qjs_rule_of(g, qjs_range(g, 0x80, 0x9F, qg_call(g, b->tail1, QG_END)));
  b->after_f0 = qjs_rule_of(g, qjs_range(g, 0x90, 0xBF, qg_call(g, b->tail2, QG_END)));
  b->after_f4 = qjs_rule_of(g, qjs_range(g, 0x80, 0x8F, qg_call(g, b->tail2, QG_END)));
  b->escape = escape_rule(g);
}

// Where the lead byte of a character outside ASCII continues.
static void beyond_ascii(qjs_builder *b, uint32_t to[QG_CLASSES], uint32_t next) {
  to[C_TWO] = qg_call(b->g, b->tail1, next);
  to[C_E0] = qg_call(b->g, b->after_e0, next);
  to[C_THREE] = qg_call(b->g, b->tail2, next);
  to[C_ED] = qg_call(b->g, b->after_ed, next);
  to[C_F0] = qg_call(b->g, b->after_f0, next);
  to[C_FOUR] = qg_call(b->g, b->tail3, next);
  to[C_F4] = qg_call(b->g, b->after_f4, next);
}

static void nowhere(uint32_t to[QG_CLASSES]) {
  for (int i = 0; i < QG_CLASSES; ++i)
    to[i] = QG_NONE;
}

uint32_t qjs_beyond_ascii(qjs_builder *b, uint32_t next) {
  uint32_t to[QG_CLASSES];
  uint8_t classes[256];
  nowhere(to);
  json_classes(classes);
  beyond_ascii(b, to, next);
  return qg_switch(b->g, classes, to);
}

uint32_t qjs_open(qjs_builder *b, uint32_t next) {
  if (b->mark != QG_NONE)
    return qg_token(b->g, b->mark, next);
  return b->stop ? next : qjs_range(b->g, '"', '"', next);
}

uint32_t qjs_close(qjs_builder *b, uint32_t next) {
  if (b->mark != QG_NONE)
    return qg_token(b->g, b->mark, next);
  return b->stop ? qg_text(b->g, b->stop, strlen(b->stop), next) : qjs_range(b->g, '"', '"', next);
}

uint32_t qjs_character(qjs_builder *b, uint32_t next, uint32_t end) {
  uint32_t to[QG_CLASSES];
  uint8_t classes[256];
  nowhere(to);
  beyond_ascii(b, to, next);
  to[C_PLAIN] = next;
  if (!b->stop) {
    json_classes(classes);
    if (b->never) // only as an escape
      classes[(uint8_t)*b->never] = C_BAD;
    to[C_QUOTE] = end;
    to[C_ESCAPE] = qg_call(b->g, b->escape, next);
    return qg_switch(b->g, classes, to);
  }
  bare_classes(classes, b->stop, 0, 1);
  if (qjs_is_plain(b))
    to[C_WANTED] = qg_text(b->g, b->stop + 1, strlen(b->stop) - 1, end);
  uint32_t at = qg_switch(b->g, classes, to);
  return qjs_is_plain(b) ? at : qg_or(b->g, at, qg_token(b->g, b->mark, end));
}

uint32_t qjs_longest(const qjs_builder *b) {
  return QG_MAX_PLACES / 16 / (b->stop ? (uint32_t)strlen(b->stop) : 1);
}

static uint32_t quoted_rest(qjs_builder *b, uint32_t min, uint32_t max, uint32_t next) {
  uint32_t at;
  if (max == UINT32_MAX) {
    at = qg_loop(b->g);
    qg_loop_close(b->g, at, qjs_character(b, at, next), QG_NONE);
    max = min;
  } else {
    at = qjs_character(b, QG_NONE, next);
  }
  while (max--)
    at = qjs_character(b, at, max >= min ? next : QG_NONE);
  return at;
}

// The same without the text b->never, whose first byte occurs in it once. Place
// (n, k) is after n characters, the last k of which are the beginning of that
// text. Long counted strings leave out its first two bytes, which takes fewer
// places. An escape can stand for any of them.
static uint32_t guarded_rest(qjs_builder *b, uint32_t min, uint32_t max, uint32_t next) {
  enum { FEW = 4096 };
  qg_grammar *g = b->g;
  const int endless = max == UINT32_MAX;
  const uint32_t rows = (endless ? min : max) + 1; // endless: the last row is "or more"
  uint32_t length = (uint32_t)strlen(b->never);
  if (rows > FEW / length)
    length = 2;
  uint32_t *at = calloc((size_t)rows * length, sizeof *at);
  if (!at)
    return QG_NONE;
  for (uint32_t k = 0; k < length; ++k)
    at[(rows - 1) * length + k] = endless ? qg_loop(g) : QG_NONE;
  for (uint32_t n = rows; n-- && qg_places(g) < QG_MAX_PLACES;) {
    const uint32_t *after = n + 1 < rows ? at + (n + 1) * length : endless ? at + n * length : NULL;
    for (uint32_t k = length; k--;) {
      uint32_t to[QG_CLASSES], other = after ? after[0] : QG_NONE;
      uint8_t classes[256];
      nowhere(to);
      json_classes(classes);
      classes[(uint8_t)b->never[0]] = C_FIRST;
      classes[(uint8_t)b->never[k]] = C_NEXT;
      beyond_ascii(b, to, other);
      to[C_PLAIN] = other;
      to[C_QUOTE] = n >= min ? next : QG_NONE;
      to[C_ESCAPE] = qg_call(g, b->escape, other);
      to[C_FIRST] = after ? after[1] : QG_NONE;
      to[C_NEXT] = after && k + 1 < length ? after[k + 1] : QG_NONE;
      uint32_t here = qg_switch(g, classes, to);
      if (endless && n + 1 == rows)
        qg_loop_close(g, at[n * length + k], here, QG_NONE);
      else
        at[n * length + k] = here;
    }
  }
  uint32_t start = at[0];
  free(at);
  return start;
}

// A bare string ends where stop first appears in full; until then, what
// matches of it so far still belongs to the string. Place (n, k) is after n
// characters and then the first k bytes of stop. stop's first byte appears in
// it once, so a match that breaks off starts over at 0, or at 1 on that byte.
static uint32_t bare_rest(qjs_builder *b, uint32_t min, uint32_t max, uint32_t next) {
  enum { LONGEST_STOP = 32 };
  qg_grammar *g = b->g;
  const uint32_t length = (uint32_t)strlen(b->stop);
  const int endless = max == UINT32_MAX, counted = min || !endless;
  const uint32_t rows = (endless ? min : max) + 1; // endless: the last row is "or more"
  uint8_t classes[LONGEST_STOP][256];
  uint32_t *at = calloc((size_t)rows * length, sizeof *at);
  if (!at || length > LONGEST_STOP) {
    free(at);
    return QG_NONE;
  }
  for (uint32_t k = 0; k < length; ++k)
    bare_classes(classes[k], b->stop, k, counted);
  if (endless)
    for (uint32_t k = 0; k < length; ++k)
      at[(rows - 1) * length + k] = qg_loop(g);
  for (uint32_t n = rows; n-- && qg_places(g) < QG_MAX_PLACES;) {
    for (uint32_t k = length; k--;) {
      // The place after more further characters.
#define AFTER(more, k)                                                               \
  (n + (more) < rows ? at[(n + (more)) * length + (k)]                               \
                     : endless ? at[(rows - 1) * length + (k)] : QG_NONE)
      uint32_t to[QG_CLASSES], other = AFTER(k + 1, 0);
      nowhere(to);
      beyond_ascii(b, to, other);
      to[C_PLAIN] = other;
      if (k)
        to[C_START] = AFTER(k, 1);
      to[C_WANTED] = k + 1 < length ? AFTER(0, k + 1) : n >= min ? next : QG_NONE;
      uint32_t here = qg_switch(g, classes[k], to);
      if (b->mark != QG_NONE && n + k >= min && n + k <= max)
        here = qg_or(g, here, qg_token(g, b->mark, next));
      if (endless && n + 1 == rows)
        qg_loop_close(g, at[n * length + k], here, QG_NONE);
      else
        at[n * length + k] = here;
#undef AFTER
    }
  }
  uint32_t start = at[0];
  free(at);
  return start;
}

uint32_t qjs_string_rest(qjs_builder *b, uint32_t min, uint32_t max, uint32_t next) {
  return b->stop    ? bare_rest(b, min, max, next)
         : b->never ? guarded_rest(b, min, max, next)
                    : quoted_rest(b, min, max, next);
}
