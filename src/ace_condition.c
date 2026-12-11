// ACE-Music plan YAML subset and DiT condition text. See ace_condition.h.
#include "ace_condition.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const field_names[ACE_FIELDS] = {"caption", "bpm", "keyscale", "timesignature",
                                                    "duration", "language"};

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(error, size, format, ap);
    va_end(ap);
  }
  return -1;
}

static char *dup_n(const char *s, size_t n) {
  char *o = malloc(n + 1);
  if (o) {
    memcpy(o, s, n);
    o[n] = 0;
  }
  return o;
}

// ---- Python str.strip() whitespace ------------------------------------------------

// Length of the UTF-8 whitespace character at s (Python's str.isspace), or 0.
static size_t space_at(const char *s, const char *end) {
  const unsigned char *u = (const unsigned char *)s;
  if (s >= end)
    return 0;
  if (*u == ' ' || (*u >= 0x09 && *u <= 0x0d) || (*u >= 0x1c && *u <= 0x1f))
    return 1;
  if (end - s >= 2 && u[0] == 0xc2 && (u[1] == 0x85 || u[1] == 0xa0))
    return 2;
  if (end - s >= 3) {
    uint32_t c = (uint32_t)(u[0] & 0x0f) << 12 | (uint32_t)(u[1] & 0x3f) << 6 | (u[2] & 0x3f);
    if ((u[0] & 0xf0) == 0xe0 &&
        (c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
         c == 0x202f || c == 0x205f || c == 0x3000))
      return 3;
  }
  return 0;
}

// The previous character is whitespace: its length, or 0.
static size_t space_before(const char *begin, const char *end) {
  for (size_t n = 1; n <= 3 && end - n >= begin; ++n)
    if (((unsigned char)end[-(ptrdiff_t)n] & 0xc0) != 0x80 && space_at(end - n, end) == n)
      return n;
  return 0;
}

static void strip(const char **a, const char **b) {
  size_t n;
  while ((n = space_at(*a, *b)))
    *a += n;
  while (*b > *a && (n = space_before(*a, *b)))
    *b -= n;
}

static char *strip_dup(const char *s) {
  const char *a = s, *b = s + strlen(s);
  strip(&a, &b);
  return dup_n(a, (size_t)(b - a));
}

char *ace_strip(const char *text) { return text ? strip_dup(text) : NULL; }

// ---- Python float repr -----------------------------------------------------------

static void py_float(double v, char *out, size_t size) {
  if (isnan(v)) {
    snprintf(out, size, "nan");
    return;
  }
  if (isinf(v)) {
    snprintf(out, size, v < 0 ? "-inf" : "inf");
    return;
  }
  char buf[40];
  int p = 1;
  for (; p <= 17; ++p) {
    snprintf(buf, sizeof buf, "%.*e", p - 1, v);
    if (strtod(buf, NULL) == v)
      break;
  }
  // buf: [-]d[.ddd]e[+-]XX
  const char *s = buf;
  int neg = *s == '-';
  if (neg)
    ++s;
  char digits[24];
  size_t n = 0;
  for (; *s && *s != 'e'; ++s)
    if (*s != '.')
      digits[n++] = *s;
  digits[n] = 0;
  while (n > 1 && digits[n - 1] == '0')
    digits[--n] = 0;
  int exponent = atoi(s + 1), decpt = exponent + 1;
  char *o = out;
  size_t left = size;
#define PUT(...)                                                                          \
  do {                                                                                     \
    int k = snprintf(o, left, __VA_ARGS__);                                                \
    if (k < 0 || (size_t)k >= left)                                                        \
      return;                                                                              \
    o += k, left -= (size_t)k;                                                             \
  } while (0)
  if (neg)
    PUT("-");
  if (v == 0) {
    PUT("0.0");
  } else if (decpt <= -4 || decpt > 16) {
    PUT("%c", digits[0]);
    if (n > 1)
      PUT(".%s", digits + 1);
    PUT("e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
  } else if (decpt <= 0) {
    PUT("0.");
    for (int i = 0; i < -decpt; ++i)
      PUT("0");
    PUT("%s", digits);
  } else if ((size_t)decpt >= n) {
    PUT("%s", digits);
    for (size_t i = n; i < (size_t)decpt; ++i)
      PUT("0");
    PUT(".0");
  } else {
    PUT("%.*s.%s", decpt, digits, digits + decpt);
  }
#undef PUT
}

// ---- YAML 1.1 scalar resolution (PyYAML SafeLoader) --------------------------------

typedef enum { Y_NULL, Y_BOOL, Y_INT, Y_FLOAT, Y_STR, Y_UNSUPPORTED } ykind;

static bool all_of(const char *s, size_t n, const char *set) {
  for (size_t i = 0; i < n; ++i)
    if (!strchr(set, s[i]))
      return false;
  return n > 0;
}

static bool one_of(const char *s, size_t n, const char *const *list) {
  for (; *list; ++list)
    if (strlen(*list) == n && !memcmp(*list, s, n))
      return true;
  return false;
}

// Sexagesimal digits after the first: (":" [0-5]?[0-9])+.
static bool sexagesimal_tail(const char *s, size_t n) {
  size_t i = 0;
  if (!n)
    return false;
  while (i < n) {
    if (s[i] != ':')
      return false;
    ++i;
    size_t d = 0;
    while (i + d < n && s[i + d] >= '0' && s[i + d] <= '9')
      ++d;
    if (d < 1 || d > 2 || (d == 2 && s[i] > '5'))
      return false;
    i += d;
  }
  return true;
}

// Python str() of the plain scalar's value into *out (malloc'ed; NULL for null).
static ykind resolve(const char *s, size_t n, char **out, bool *nan_value) {
  static const char *const nulls[] = {"~", "null", "Null", "NULL", NULL};
  static const char *const trues[] = {"yes", "Yes", "YES", "true", "True", "TRUE", "on", "On", "ON",
                                      NULL};
  static const char *const falses[] = {"no", "No", "NO", "false", "False", "FALSE", "off", "Off",
                                       "OFF", NULL};
  *out = NULL;
  *nan_value = false;
  if (!n || one_of(s, n, nulls))
    return Y_NULL;
  if (one_of(s, n, trues) || one_of(s, n, falses)) {
    *out = strdup(one_of(s, n, trues) ? "True" : "False");
    return Y_BOOL;
  }
  // Timestamps, merge keys and the value indicator have constructors upstream
  // does not expect from a plan; refuse rather than guess.
  if ((n >= 8 && all_of(s, 4, "0123456789") && s[4] == '-') || (n == 1 && *s == '=') ||
      (n == 2 && !memcmp(s, "<<", 2)))
    return Y_UNSUPPORTED;
  size_t i = 0;
  int sign = 1;
  if (s[0] == '-' || s[0] == '+')
    sign = s[0] == '-' ? -1 : 1, ++i;
  const char *b = s + i;
  size_t m = n - i;
  // Integers.
  {
    int base = 0;
    const char *digits = NULL;
    size_t dn = 0;
    if (m > 2 && b[0] == '0' && b[1] == 'b' && all_of(b + 2, m - 2, "01_"))
      base = 2, digits = b + 2, dn = m - 2;
    else if (m > 2 && b[0] == '0' && b[1] == 'x' && all_of(b + 2, m - 2, "0123456789abcdefABCDEF_"))
      base = 16, digits = b + 2, dn = m - 2;
    else if (m > 1 && b[0] == '0' && all_of(b + 1, m - 1, "01234567_"))
      base = 8, digits = b + 1, dn = m - 1;
    else if ((m == 1 && b[0] == '0') ||
             (m >= 1 && b[0] >= '1' && b[0] <= '9' && all_of(b, m, "0123456789_")))
      base = 10, digits = b, dn = m;
    if (base) {
      unsigned __int128 v = 0;
      for (size_t k = 0; k < dn; ++k) {
        if (digits[k] == '_')
          continue;
        int d = digits[k] <= '9' ? digits[k] - '0' : (digits[k] | 0x20) - 'a' + 10;
        v = v * (unsigned)base + (unsigned)d;
        if (v > (unsigned __int128)INT64_MAX)
          return Y_UNSUPPORTED;
      }
      char buf[32];
      snprintf(buf, sizeof buf, "%lld", (long long)sign * (long long)v);
      *out = strdup(buf);
      return Y_INT;
    }
    // Sexagesimal integer: [1-9][0-9_]*(:[0-5]?[0-9])+.
    size_t head = 0;
    while (head < m && ((b[head] >= '0' && b[head] <= '9') || b[head] == '_'))
      ++head;
    if (head && b[0] >= '1' && b[0] <= '9' && sexagesimal_tail(b + head, m - head)) {
      long long v = 0;
      size_t k = 0;
      while (k < m) {
        long long part = 0;
        for (; k < m && b[k] != ':'; ++k)
          if (b[k] != '_')
            part = part * 10 + (b[k] - '0');
        if (v > (INT64_MAX - part) / 60)
          return Y_UNSUPPORTED;
        v = v * 60 + part;
        if (k < m)
          ++k;
      }
      char buf[32];
      snprintf(buf, sizeof buf, "%lld", sign * v);
      *out = strdup(buf);
      return Y_INT;
    }
  }
  // Floats: [0-9][0-9_]*\.[0-9_]*([eE][-+][0-9]+)?, \.[0-9][0-9_]*(exp)?, .inf, .nan.
  if (m == 4 && b[0] == '.' && (!memcmp(b, ".inf", 4) || !memcmp(b, ".Inf", 4) ||
                                !memcmp(b, ".INF", 4))) {
    *out = strdup(sign < 0 ? "-inf" : "inf");
    return Y_FLOAT;
  }
  if (n == 4 && (!memcmp(s, ".nan", 4) || !memcmp(s, ".NaN", 4) || !memcmp(s, ".NAN", 4))) {
    *out = strdup("nan");
    *nan_value = true;
    return Y_FLOAT;
  }
  {
    size_t k = 0;
    bool lead = k < m && b[k] >= '0' && b[k] <= '9';
    if (lead) {
      while (k < m && ((b[k] >= '0' && b[k] <= '9') || b[k] == '_'))
        ++k;
    }
    bool ok = k < m && b[k] == '.';
    if (ok) {
      ++k;
      size_t frac = k;
      while (k < m && ((b[k] >= '0' && b[k] <= '9') || b[k] == '_'))
        ++k;
      if (!lead && (frac == k || b[frac] == '_' || i))
        ok = false; // \.[0-9][0-9_]* has no sign and needs a digit
      if (ok && k < m && (b[k] == 'e' || b[k] == 'E')) {
        ++k;
        if (k < m && (b[k] == '-' || b[k] == '+'))
          ++k;
        else
          ok = false;
        size_t e = k;
        while (k < m && b[k] >= '0' && b[k] <= '9')
          ++k;
        if (k == e)
          ok = false;
      }
      ok = ok && k == m;
    }
    if (ok) {
      char *clean = malloc(n + 1);
      if (!clean)
        return Y_UNSUPPORTED;
      size_t c = 0;
      for (size_t j = 0; j < n; ++j)
        if (s[j] != '_')
          clean[c++] = s[j];
      clean[c] = 0;
      double v = strtod(clean, NULL);
      free(clean);
      char buf[40];
      py_float(v, buf, sizeof buf);
      *out = strdup(buf);
      return Y_FLOAT;
    }
  }
  *out = dup_n(s, n);
  return Y_STR;
}

// ---- Plan YAML subset -------------------------------------------------------------

typedef struct {
  const char *key;
  size_t key_len;
  char *value;  // Python str(), NULL for null
  ykind kind;
  bool nan_value;
  size_t span[2]; // value node in the body
} entry;

typedef struct {
  entry *e;
  size_t n, cap;
} entries;

static void free_entries(entries *es) {
  for (size_t i = 0; i < es->n; ++i)
    free(es->e[i].value);
  free(es->e);
  memset(es, 0, sizeof *es);
}

static size_t indent_of(const char *line, const char *end) {
  size_t k = 0;
  while (line + k < end && line[k] == ' ')
    ++k;
  return k;
}

static const char *line_end(const char *s, const char *end) {
  const char *e = memchr(s, '\n', (size_t)(end - s));
  return e ? e : end;
}

static bool blank_or_comment(const char *a, const char *b) {
  while (a < b && (*a == ' ' || *a == '\t' || *a == '\r'))
    ++a;
  return a == b || *a == '#';
}

// Content of a plain-scalar line: up to " #", without trailing blanks; NULL
// when it holds a ": " mapping indicator or a tab-led oddity we do not model.
static const char *plain_end(const char *a, const char *b) {
  const char *e = a;
  for (const char *p = a; p < b; ++p) {
    if (*p == '#' && p > a && (p[-1] == ' ' || p[-1] == '\t'))
      break;
    if (*p == ':' && (p + 1 == b || p[1] == ' ' || p[1] == '\t'))
      return NULL;
    e = p + 1;
  }
  while (e > a && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r'))
    --e;
  return e;
}

static int append_utf8(char *o, size_t *n, uint32_t c) {
  if (c < 0x80)
    o[(*n)++] = (char)c;
  else if (c < 0x800)
    o[(*n)++] = (char)(0xc0 | c >> 6), o[(*n)++] = (char)(0x80 | (c & 0x3f));
  else if (c < 0x10000) {
    if (c >= 0xd800 && c <= 0xdfff)
      return -1;
    o[(*n)++] = (char)(0xe0 | c >> 12), o[(*n)++] = (char)(0x80 | ((c >> 6) & 0x3f)),
    o[(*n)++] = (char)(0x80 | (c & 0x3f));
  } else if (c < 0x110000)
    o[(*n)++] = (char)(0xf0 | c >> 18), o[(*n)++] = (char)(0x80 | ((c >> 12) & 0x3f)),
    o[(*n)++] = (char)(0x80 | ((c >> 6) & 0x3f)), o[(*n)++] = (char)(0x80 | (c & 0x3f));
  else
    return -1;
  return 0;
}

// A one-line quoted scalar starting at a (quote char *a). *end receives the
// position after the closing quote. NULL when unsupported or unterminated.
static char *quoted(const char *a, const char *b, const char **end) {
  char q = *a;
  char *o = malloc((size_t)(b - a) * 4 + 1);
  size_t n = 0;
  if (!o)
    return NULL;
  for (const char *p = a + 1; p < b; ++p) {
    if (q == '\'' && *p == '\'') {
      if (p + 1 < b && p[1] == '\'') {
        o[n++] = '\'', ++p;
        continue;
      }
      *end = p + 1;
      o[n] = 0;
      return o;
    }
    if (q == '"' && *p == '"') {
      *end = p + 1;
      o[n] = 0;
      return o;
    }
    if (q == '"' && *p == '\\') {
      if (++p >= b)
        break;
      uint32_t c = 0;
      int hex = 0;
      switch (*p) {
      case '0': c = 0; break;
      case 'a': c = 7; break;
      case 'b': c = 8; break;
      case 't': case '\t': c = 9; break;
      case 'n': c = 10; break;
      case 'v': c = 11; break;
      case 'f': c = 12; break;
      case 'r': c = 13; break;
      case 'e': c = 27; break;
      case ' ': c = ' '; break;
      case '"': c = '"'; break;
      case '/': c = '/'; break;
      case '\\': c = '\\'; break;
      case 'N': c = 0x85; break;
      case '_': c = 0xa0; break;
      case 'L': c = 0x2028; break;
      case 'P': c = 0x2029; break;
      case 'x': hex = 2; break;
      case 'u': hex = 4; break;
      case 'U': hex = 8; break;
      default: free(o); return NULL;
      }
      for (int k = 0; k < hex; ++k) {
        if (++p >= b)
          goto bad;
        char h = *p;
        int d = h >= '0' && h <= '9' ? h - '0'
                : (h | 0x20) >= 'a' && (h | 0x20) <= 'f' ? (h | 0x20) - 'a' + 10
                                                        : -1;
        if (d < 0)
          goto bad;
        c = c << 4 | (uint32_t)d;
      }
      if (append_utf8(o, &n, c))
        goto bad;
      continue;
    }
    o[n++] = *p;
  }
bad:
  free(o);
  return NULL;
}

// Parses body (the text between <think> and </think>) into entries.
static int parse_body(const char *body, size_t len, entries *es, char *error, size_t size) {
  const char *p = body, *end = body + len;
  size_t base = SIZE_MAX;
  memset(es, 0, sizeof *es);
  while (p < end) {
    const char *le = line_end(p, end);
    if (blank_or_comment(p, le)) {
      p = le < end ? le + 1 : end;
      continue;
    }
    size_t ind = indent_of(p, le);
    if (p[ind] == '\t')
      return fail(error, size, "unsupported plan YAML (tab indentation)");
    if (base == SIZE_MAX)
      base = ind;
    if (ind != base)
      return fail(error, size, "unsupported plan YAML (indentation)");
    const char *k = p + ind;
    if (le - k >= 3 && (!memcmp(k, "---", 3) || !memcmp(k, "...", 3)))
      return fail(error, size, "unsupported plan YAML (document marker)");
    if (strchr("-?[]{}&*!|>'\"%@`,#", *k))
      return fail(error, size, "unsupported plan YAML (indicator %c)", *k);
    const char *colon = NULL;
    for (const char *c = k; c < le; ++c)
      if (*c == ':' && (c + 1 == le || c[1] == ' ' || c[1] == '\t' || c[1] == '\r')) {
        colon = c;
        break;
      }
    if (!colon)
      return fail(error, size, "plan YAML is not a mapping");
    const char *ke = colon;
    while (ke > k && (ke[-1] == ' ' || ke[-1] == '\t'))
      --ke;
    if (ke == k)
      return fail(error, size, "unsupported plan YAML (empty key)");
    if (es->n == es->cap) {
      size_t cap = es->cap ? 2 * es->cap : 16;
      entry *g = realloc(es->e, cap * sizeof *g);
      if (!g)
        return fail(error, size, "out of memory");
      es->e = g, es->cap = cap;
    }
    entry *e = &es->e[es->n];
    memset(e, 0, sizeof *e);
    e->key = k, e->key_len = (size_t)(ke - k);
    const char *v = colon + 1;
    while (v < le && (*v == ' ' || *v == '\t'))
      ++v;
    const char *next = le < end ? le + 1 : end;
    if (v < le && (*v == '\'' || *v == '"')) {
      const char *qe = NULL;
      char *text = quoted(v, le, &qe);
      if (!text)
        return fail(error, size, "unsupported plan YAML (quoted scalar)");
      if (!blank_or_comment(qe, le) || (qe < le && *qe != ' ' && *qe != '\t' && *qe != '\r')) {
        free(text);
        return fail(error, size, "unsupported plan YAML (text after a quoted scalar)");
      }
      e->value = text, e->kind = Y_STR;
      e->span[0] = (size_t)(v - body), e->span[1] = (size_t)(qe - body);
      ++es->n;
      p = next;
      // A quoted scalar must not continue on the next line.
      if (p < end) {
        const char *ne = line_end(p, end);
        if (!blank_or_comment(p, ne) && indent_of(p, ne) > base)
          return fail(error, size, "unsupported plan YAML (multi-line quoted scalar)");
      }
      continue;
    }
    if (v < le && *v != '#' && strchr("[]{}&*!|>%@`", *v))
      return fail(error, size, "unsupported plan YAML (indicator %c)", *v);
    if (v < le && (*v == '-' || *v == '?' || *v == ':') &&
        (v + 1 == le || v[1] == ' ' || v[1] == '\t'))
      return fail(error, size, "unsupported plan YAML (nested collection)");
    // Plain scalar: this line's text, then more-indented continuation lines,
    // folded (a line break becomes a space, each blank line a newline).
    size_t cap = (size_t)(end - v) + 1, n = 0;
    char *text = malloc(cap);
    if (!text)
      return fail(error, size, "out of memory");
    const char *ve = v < le && *v != '#' ? plain_end(v, le) : v;
    if (!ve) {
      free(text);
      return fail(error, size, "mapping values are not allowed here");
    }
    memcpy(text, v, (size_t)(ve - v));
    n = (size_t)(ve - v);
    size_t span_end = (size_t)(ve - body), span_start = n ? (size_t)(v - body) : SIZE_MAX;
    bool started = n > 0, comment_seen = v < le && ve < le && blank_or_comment(ve, le) &&
                                         memchr(ve, '#', (size_t)(le - ve));
    size_t blanks = 0;
    p = next;
    while (p < end) {
      const char *ne = line_end(p, end);
      if (blank_or_comment(p, ne)) {
        const char *q = p;
        while (q < ne && (*q == ' ' || *q == '\t' || *q == '\r'))
          ++q;
        if (q < ne) { // a comment line ends the scalar
          comment_seen = true;
          break;
        }
        ++blanks;
        p = ne < end ? ne + 1 : end;
        continue;
      }
      size_t ci = indent_of(p, ne);
      if (ci <= base)
        break;
      if (comment_seen) {
        free(text);
        return fail(error, size, "unsupported plan YAML (text after a comment)");
      }
      const char *a = p + ci;
      if (*a == '\t') {
        free(text);
        return fail(error, size, "unsupported plan YAML (tab)");
      }
      const char *b = plain_end(a, ne);
      if (!b) {
        free(text);
        return fail(error, size, "mapping values are not allowed here");
      }
      if (!started) {
        if (*a && strchr("[]{}&*!|>'\"%@`#", *a)) {
          free(text);
          return fail(error, size, "unsupported plan YAML (indicator %c)", *a);
        }
        if ((*a == '-' || *a == '?' || *a == ':') && (a + 1 == b || a[1] == ' ')) {
          free(text);
          return fail(error, size, "unsupported plan YAML (nested collection)");
        }
        if (span_start == SIZE_MAX)
          span_start = (size_t)(a - body);
      } else {
        if (blanks)
          for (size_t i = 0; i < blanks; ++i)
            text[n++] = '\n';
        else
          text[n++] = ' ';
      }
      memcpy(text + n, a, (size_t)(b - a));
      n += (size_t)(b - a);
      started = true;
      span_end = (size_t)(b - body);
      blanks = 0;
      if (b < ne && memchr(b, '#', (size_t)(ne - b)))
        comment_seen = true;
      p = ne < end ? ne + 1 : end;
    }
    text[n] = 0;
    e->span[0] = span_start == SIZE_MAX ? (size_t)(v - body) : span_start;
    e->span[1] = started ? span_end : e->span[0];
    e->kind = resolve(text, n, &e->value, &e->nan_value);
    free(text);
    if (e->kind == Y_UNSUPPORTED)
      return fail(error, size, "unsupported plan YAML scalar");
    ++es->n;
  }
  if (!es->n)
    return fail(error, size, "plan YAML is not a mapping");
  return 0;
}

static const char *think_body(const char *plan, size_t *len) {
  const char *a = strstr(plan, "<think>");
  if (!a)
    return NULL;
  a += 7;
  const char *b = strstr(a, "</think>");
  if (!b)
    return NULL;
  *len = (size_t)(b - a);
  return a;
}

int ace_extract_plan(const char *text, char **plan, bool *complete) {
  const char *m = strstr(text, "</think>");
  *complete = m != NULL;
  *plan = m ? dup_n(text, (size_t)(m - text) + 8) : strdup(text);
  return *plan ? 0 : -1;
}

void ace_plan_meta_free(ace_plan_meta *meta) {
  if (!meta)
    return;
  for (int i = 0; i < ACE_FIELDS; ++i)
    free(meta->field[i]);
  memset(meta, 0, sizeof *meta);
}

int ace_parse_plan(const char *plan, ace_plan_meta *meta, char *error, size_t size) {
  memset(meta, 0, sizeof *meta);
  // parse_cot_metadata: body = text without the markers, stripped.
  size_t len = strlen(plan);
  char *body = malloc(len + 1);
  if (!body)
    return fail(error, size, "out of memory");
  size_t n = 0;
  for (size_t i = 0; i < len;) {
    if (!strncmp(plan + i, "<think>", 7))
      i += 7;
    else if (!strncmp(plan + i, "</think>", 8))
      i += 8;
    else
      body[n++] = plan[i++];
  }
  body[n] = 0;
  const char *a = body, *b = body + n;
  strip(&a, &b);
  entries es;
  int st = parse_body(a, (size_t)(b - a), &es, error, size);
  if (st) {
    free_entries(&es);
    free(body);
    return -1;
  }
  for (int f = 0; f < ACE_FIELDS; ++f) {
    const entry *last = NULL;
    for (size_t i = 0; i < es.n; ++i) // duplicate keys: the last wins (PyYAML)
      if (es.e[i].key_len == strlen(field_names[f]) &&
          !memcmp(es.e[i].key, field_names[f], es.e[i].key_len))
        last = &es.e[i];
    if (!last || last->kind == Y_NULL)
      continue;
    if (f == ACE_FIELD_CAPTION) {
      if (last->kind != Y_STR)
        continue;
      char *c = strip_dup(last->value);
      if (!c) {
        free_entries(&es);
        free(body);
        return fail(error, size, "out of memory");
      }
      // usable_caption: empty or n/a, none, null (casefolded) is no caption.
      bool unusable = !*c;
      if (!unusable) {
        char low[8];
        size_t cl = strlen(c);
        if (cl <= 4) {
          for (size_t i = 0; i <= cl; ++i)
            low[i] = (char)(c[i] >= 'A' && c[i] <= 'Z' ? c[i] | 0x20 : c[i]);
          unusable = !strcmp(low, "n/a") || !strcmp(low, "none") || !strcmp(low, "null");
        }
      }
      if (unusable) {
        free(c);
        continue;
      }
      meta->field[f] = c;
    } else {
      if (last->kind == Y_STR && (!*last->value || !strcmp(last->value, "N/A")))
        continue;
      meta->field[f] = strdup(last->value);
      if (!meta->field[f]) {
        free_entries(&es);
        free(body);
        return fail(error, size, "out of memory");
      }
    }
    meta->is_string[f] = last->kind == Y_STR;
    meta->is_bool[f] = last->kind == Y_BOOL;
    meta->is_nan[f] = last->nan_value;
    if (f == ACE_FIELD_TIMESIGNATURE) // parse_cot_metadata keeps str(value)
      meta->is_string[f] = true, meta->is_bool[f] = meta->is_nan[f] = false;
  }
  free_entries(&es);
  free(body);
  return 0;
}

int ace_plan_duration(const ace_plan_meta *meta, double *seconds) {
  const char *v = meta->field[ACE_FIELD_DURATION];
  if (!v || meta->is_bool[ACE_FIELD_DURATION])
    return -1;
  const char *a = v, *b = v + strlen(v);
  strip(&a, &b);
  if (a == b || memchr(a, '_', (size_t)(b - a)) || (b - a > 1 && a[0] == '0' && (a[1] | 0x20) == 'x') ||
      (b - a > 2 && (a[0] == '-' || a[0] == '+') && a[1] == '0' && (a[2] | 0x20) == 'x'))
    return -1;
  char *t = dup_n(a, (size_t)(b - a)), *e = NULL;
  if (!t)
    return -1;
  errno = 0;
  double d = strtod(t, &e);
  bool ok = e && !*e && isfinite(d);
  free(t);
  if (!ok)
    return -1;
  *seconds = d;
  return 0;
}

int ace_condition_duration(const ace_plan_meta *meta, double maximum, unsigned configured_max,
                           double *seconds) {
  double d;
  if (ace_plan_duration(meta, &d) || !(maximum > 0))
    return -1;
  double ceiling = (double)configured_max / 25.0;
  if (ceiling > 600)
    ceiling = 600;
  double resolved = d < ceiling ? d : ceiling;
  if (resolved < 30)
    resolved = 30;
  *seconds = resolved < maximum ? resolved : maximum;
  return 0;
}

char *ace_replace_plan_duration(const char *plan, double seconds) {
  size_t len;
  const char *body = think_body(plan, &len);
  if (!body || !isfinite(seconds) || seconds <= 0 || seconds > 600 || floor(seconds * 25) < 2)
    return NULL;
  char value[40];
  snprintf(value, sizeof value, "%.15g", seconds);
  entries es;
  char error[128];
  if (parse_body(body, len, &es, error, sizeof error)) {
    free_entries(&es);
    return NULL;
  }
  const entry *hit = NULL;
  int hits = 0;
  for (size_t i = 0; i < es.n; ++i)
    if (es.e[i].key_len == 8 && !memcmp(es.e[i].key, "duration", 8))
      hit = &es.e[i], ++hits;
  char *out = NULL;
  size_t plan_len = strlen(plan), v = strlen(value);
  if (hits == 1) {
    size_t a = (size_t)(body - plan) + hit->span[0], b = (size_t)(body - plan) + hit->span[1];
    out = malloc(plan_len - (b - a) + v + 1);
    if (out) {
      memcpy(out, plan, a);
      memcpy(out + a, value, v);
      memcpy(out + a + v, plan + b, plan_len - b + 1);
    }
  } else if (!hits) {
    // cot_text[:end].rstrip() + "\nduration: X\n" + cot_text[end:]
    const char *a = plan, *b = body + len;
    while (b > a && space_before(a, b))
      b -= space_before(a, b);
    size_t head = (size_t)(b - plan), tail = plan_len - (size_t)(body + len - plan);
    out = malloc(head + v + 13 + tail + 1);
    if (out) {
      memcpy(out, plan, head);
      int k = snprintf(out + head, v + 14, "\nduration: %s\n", value);
      memcpy(out + head + (size_t)k, body + len, tail + 1);
    }
  }
  free_entries(&es);
  return out;
}

// ---- Condition text ---------------------------------------------------------------

// _meta_text: "N/A" for a missing or NaN value or an empty/-1/None/null text.
static char *meta_text(const ace_plan_meta *meta, int f) {
  const char *v = meta ? meta->field[f] : NULL;
  if (!v || meta->is_nan[f])
    return strdup("N/A");
  char *t = strip_dup(v);
  if (t && (!*t || !strcmp(t, "-1") || !strcmp(t, "None") || !strcmp(t, "none") ||
            !strcmp(t, "null") || !strcmp(t, "N/A"))) {
    free(t);
    return strdup("N/A");
  }
  return t;
}

char *ace_format_caption(const char *caption, const ace_plan_meta *meta, double duration_seconds) {
  char *bpm = meta_text(meta, ACE_FIELD_BPM), *key = meta_text(meta, ACE_FIELD_KEYSCALE);
  char *sig = meta_text(meta, ACE_FIELD_TIMESIGNATURE), *out = NULL;
  if (!bpm || !key || !sig || !caption || !isfinite(duration_seconds))
    goto done;
  if (strcmp(sig, "N/A")) {
    // .replace("time signature", "").strip() or "N/A"
    size_t n = strlen(sig);
    char *r = malloc(n + 1);
    if (!r)
      goto done;
    size_t o = 0;
    for (size_t i = 0; i < n;) {
      if (!strncmp(sig + i, "time signature", 14))
        i += 14;
      else
        r[o++] = sig[i++];
    }
    r[o] = 0;
    char *s = strip_dup(r);
    free(r);
    if (!s)
      goto done;
    free(sig);
    sig = *s ? s : (free(s), strdup("N/A"));
    if (!sig)
      goto done;
  }
  static const char instruction[] =
      "Generate audio semantic tokens based on the given conditions:";
  double c = ceil(duration_seconds);
  size_t size = strlen(caption) + strlen(bpm) + strlen(key) + strlen(sig) + 256;
  out = malloc(size);
  if (out)
    snprintf(out, size,
             "# Instruction\n%s\n\n# Caption\n%s\n\n# Metas\n- bpm: %s\n- timesignature: %s\n"
             "- keyscale: %s\n- duration: %.0f seconds\n<|endoftext|>\n",
             instruction, caption, bpm, sig, key, c);
done:
  free(bpm);
  free(key);
  free(sig);
  return out;
}

char *ace_format_lyrics(const char *language, const char *lyrics) {
  if (!language || !lyrics)
    return NULL;
  size_t size = strlen(language) + strlen(lyrics) + 64;
  char *out = malloc(size);
  if (out)
    snprintf(out, size, "# Languages\n%s\n\n# Lyric\n%s<|endoftext|>\n", language, lyrics);
  return out;
}

const char *ace_dit_language(const ace_plan_meta *meta, const char *lyrics, char *out,
                             size_t size) {
  // words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
  bool words = false;
  const char *p = lyrics ? lyrics : "", *end = p + strlen(p);
  while (p < end && !words) {
    if (*p == '[') {
      const char *c = memchr(p + 1, ']', (size_t)(end - p - 1));
      if (c) {
        p = c + 1;
        continue;
      }
    }
    size_t s = space_at(p, end);
    if (s)
      p += s;
    else
      words = true;
  }
  if (!words) {
    snprintf(out, size, "zxx");
    return out;
  }
  // str(planned or "").split(",")[0].strip()
  const char *v = meta ? meta->field[ACE_FIELD_LANGUAGE] : NULL;
  if (v && (meta->is_bool[ACE_FIELD_LANGUAGE]
                ? !strcmp(v, "False")
                : !meta->is_string[ACE_FIELD_LANGUAGE] && !meta->is_nan[ACE_FIELD_LANGUAGE] &&
                      strtod(v, NULL) == 0.0))
    v = NULL; // a falsy value (False, 0, 0.0)
  if (!v)
    return NULL;
  const char *comma = strchr(v, ',');
  const char *a = v, *b = comma ? comma : v + strlen(v);
  strip(&a, &b);
  static const char *const skip[] = {"unknown", "und", "zxx", "None", "none", "null", "N/A", NULL};
  if (a == b || one_of(a, (size_t)(b - a), skip) || (size_t)(b - a) >= size)
    return NULL;
  memcpy(out, a, (size_t)(b - a));
  out[b - a] = 0;
  return out;
}
