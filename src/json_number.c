// JSON numbers between two bounds.
#include "json_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  DIGITS = 16,   // of an unbounded integer part
  FRACTION = 15, // digits after the point
};

// Zero to count digits.
static uint32_t up_to(qg_grammar *g, unsigned count, uint32_t next) {
  uint32_t at = next;
  while (count--)
    at = qg_or(g, next, qjs_range(g, '0', '9', at));
  return at;
}

static uint32_t digits_before(qg_grammar *g, uint32_t next) {
  return qg_or(g, qjs_range(g, '0', '0', next), qjs_range(g, '1', '9', up_to(g, DIGITS - 1, next)));
}

static uint32_t integer(qg_grammar *g, uint32_t next) {
  uint32_t n = digits_before(g, next);
  return qg_or(g, n, qjs_range(g, '-', '-', n));
}

static uint32_t number(qg_grammar *g, uint32_t next) {
  static const uint8_t e[][2] = {{'e', 'e'}, {'E', 'E'}}, sign[][2] = {{'+', '+'}, {'-', '-'}};
  uint32_t power = qjs_range(g, '0', '9', up_to(g, 1, next));
  uint32_t end = qg_or(g, next, qg_bytes(g, e, 2, qg_or(g, power, qg_bytes(g, sign, 2, power))));
  uint32_t fraction = qjs_range(g, '.', '.', qjs_range(g, '0', '9', up_to(g, FRACTION - 1, end)));
  return integer(g, qg_or(g, end, fraction));
}

// A bound as decimal digits: whole part, then FRACTION digits, zero-filled.
typedef struct {
  int set, open; // open: the bound itself is excluded
  char whole[DIGITS + 1], fraction[FRACTION + 1];
} bound;

typedef struct {
  qg_grammar *g;
  bound lo, hi;
  int integer;
  uint32_t next;
} span;

static int zeros(const char *s) { return !s[strspn(s, "0")]; }

// After j digits of the fraction. tight_lo and tight_hi: every digit so far
// equals the bound's.
static uint32_t fraction_from(span *s, unsigned j, int tight_lo, int tight_hi) {
  int ends = (!tight_lo || (zeros(s->lo.fraction + j) && !s->lo.open)) &&
             (!tight_hi || !(zeros(s->hi.fraction + j) && s->hi.open));
  uint32_t at = ends ? s->next : QG_NONE;
  if (s->integer || j == FRACTION)
    return at;
  uint32_t more = QG_NONE;
  if (!tight_lo && !tight_hi) {
    if (!j)
      more = qjs_range(s->g, '0', '9', up_to(s->g, FRACTION - 1, s->next));
    else
      return up_to(s->g, FRACTION - j, s->next);
  } else {
    char lo = tight_lo ? s->lo.fraction[j] : '0', hi = tight_hi ? s->hi.fraction[j] : '9';
    if (lo == hi && tight_lo && tight_hi) {
      more = qjs_range(s->g, (uint8_t)lo, (uint8_t)lo, fraction_from(s, j + 1, 1, 1));
    } else {
      if (tight_lo && lo <= hi) {
        more = qjs_range(s->g, (uint8_t)lo, (uint8_t)lo, fraction_from(s, j + 1, 1, 0));
        ++lo;
      }
      if (tight_hi && lo <= hi) {
        more = qg_or(s->g, more,
                     qjs_range(s->g, (uint8_t)hi, (uint8_t)hi, fraction_from(s, j + 1, 0, 1)));
        --hi;
      }
      if (lo <= hi)
        more = qg_or(s->g, more, qjs_range(s->g, (uint8_t)lo, (uint8_t)hi,
                                       up_to(s->g, FRACTION - j - 1, s->next)));
    }
  }
  if (!j)
    more = qjs_range(s->g, '.', '.', more);
  return qg_or(s->g, at, more);
}

// Digit i of an n-digit whole part.
static uint32_t whole_from(span *s, unsigned i, unsigned n, int tight_lo, int tight_hi) {
  if (i == n)
    return fraction_from(s, 0, tight_lo, tight_hi);
  char lo = tight_lo ? s->lo.whole[i] : i || n == 1 ? '0' : '1';
  char hi = tight_hi ? s->hi.whole[i] : '9';
  if (lo > hi)
    return QG_NONE;
  if (tight_lo && tight_hi && lo == hi)
    return qjs_range(s->g, (uint8_t)lo, (uint8_t)lo, whole_from(s, i + 1, n, 1, 1));
  uint32_t at = QG_NONE;
  if (tight_lo) {
    at = qjs_range(s->g, (uint8_t)lo, (uint8_t)lo, whole_from(s, i + 1, n, 1, 0));
    ++lo;
  }
  if (tight_hi && lo <= hi) {
    at = qg_or(s->g, at, qjs_range(s->g, (uint8_t)hi, (uint8_t)hi, whole_from(s, i + 1, n, 0, 1)));
    --hi;
  }
  if (lo <= hi)
    at = qg_or(s->g, at, qjs_range(s->g, (uint8_t)lo, (uint8_t)hi, whole_from(s, i + 1, n, 0, 0)));
  return at;
}

// Numbers of 0 or more between two bounds of 0 or more.
static uint32_t positive(span *s) {
  unsigned from = s->lo.set ? (unsigned)strlen(s->lo.whole) : 1;
  unsigned to = s->hi.set ? (unsigned)strlen(s->hi.whole) : DIGITS;
  uint32_t at = QG_NONE;
  for (unsigned n = to; n >= from && n; --n)
    at = qg_or(s->g, whole_from(s, 0, n, s->lo.set && n == from, s->hi.set && n == to), at);
  return at;
}

// Writes |v| as a bound. Returns -1 when it does not fit.
static int digits(double v, bound *out) {
  char s[64];
  v = fabs(v);
  if (!(v < 0x1p53)) // past it a double can stand for several integers
    return -1;
  // The shortest text that reads back as v, so 0.1 stays 0.1.
  int places = 0;
  do
    snprintf(s, sizeof s, "%.*f", places, v);
  while (strtod(s, NULL) != v && ++places <= FRACTION);
  if (places > FRACTION)
    return -1;
  char *point = strchr(s, '.');
  if (point)
    *point = 0;
  snprintf(out->whole, sizeof out->whole, "%s", s);
  memset(out->fraction, '0', FRACTION);
  out->fraction[FRACTION] = 0;
  if (point)
    memcpy(out->fraction, point + 1, strlen(point + 1));
  return 0;
}

uint32_t qjs_number(qg_grammar *g, const double *lo, int lo_open, const double *hi, int hi_open,
                   int whole, uint32_t next, const char **why) {
  uint32_t at = QG_NONE;
  if (!lo && !hi)
    return whole ? integer(g, next) : number(g, next);
  *why = "a bound must be at most 9007199254740991 with at most 15 decimal places";
  if (!hi || *hi >= 0) { // zero and up
    span s = {.g = g, .integer = whole, .next = next};
    if (lo && *lo >= 0) {
      s.lo.set = 1;
      s.lo.open = lo_open;
      if (digits(*lo, &s.lo))
        return QG_NONE;
    }
    if (hi) {
      s.hi.set = 1;
      s.hi.open = hi_open;
      if (digits(*hi, &s.hi))
        return QG_NONE;
    }
    at = positive(&s);
  }
  if (!lo || *lo < 0) { // below zero: the mirror image, without -0
    span s = {.g = g, .integer = whole, .next = next};
    s.lo.set = 1;
    s.lo.open = 1;
    digits(0, &s.lo);
    if (hi && *hi < 0) {
      s.lo.open = hi_open;
      if (digits(*hi, &s.lo))
        return QG_NONE;
    }
    if (lo) {
      s.hi.set = 1;
      s.hi.open = lo_open;
      if (digits(*lo, &s.hi))
        return QG_NONE;
    }
    at = qg_or(g, at, qjs_range(g, '-', '-', positive(&s)));
  }
  *why = "no number is between its bounds";
  return at;
}
