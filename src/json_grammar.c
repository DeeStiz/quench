#include "json_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

enum {
  INDENT = 40,         // spaces or tabs after a new line
  SHOWN_PATH = 200,    // of the place named in an error
  LONGEST_NAME = 1024, // of a declared property when others are allowed
  NESTED = 256,        // schemas inside schemas
  REF_STEPS = 1 << 24, // characters of "$ref", and LOOK per schema, that takes_all reads
  LOOK = 16,
};

static uint32_t range(qg_grammar *g, uint8_t lo, uint8_t hi, uint32_t next) {
  return qjs_range(g, lo, hi, next);
}

static uint32_t text(qjs_builder *b, const char *s, uint32_t next) {
  return qg_text(b->g, s, strlen(s), next);
}

static uint32_t blank(qjs_builder *b, uint32_t next) {
  return b->mark == QG_NONE ? qg_call(b->g, b->space, next) : next;
}

// ---- Names ---------------------------------------------------------------------

// A name is quoted as JSON does it when close is NULL. Otherwise it stands as
// it is, up to the text close, and a name the schema does not declare is made
// of letters, digits, "_", "-" and ".".

static int in_bare_name(unsigned c) { return isalnum((int)c) || c == '_' || c == '-' || c == '.'; }

// One more ASCII character of a name, except those taken.
static uint32_t name_character(qg_grammar *g, int bare, const uint32_t taken[4], uint32_t next) {
  uint8_t ranges[64][2];
  size_t n = 0;
  for (unsigned c = 0x20; c < 0x7F; ++c) {
    if (c == '"' || c == '\\' || (bare && !in_bare_name(c)) || (taken[c >> 5] >> (c & 31) & 1u))
      continue;
    if (n && ranges[n - 1][1] == c - 1)
      ranges[n - 1][1] = (uint8_t)c;
    else
      ranges[n][0] = ranges[n][1] = (uint8_t)c, ++n;
  }
  return n ? qg_bytes(g, (const uint8_t(*)[2])ranges, n, next) : QG_NONE;
}

static uint32_t name_end(qjs_builder *b, const char *close, uint32_t next) {
  return close ? text(b, close, next) : range(b->g, '"', '"', next);
}

// The rest of any name after its first character.
static uint32_t name_rest(qjs_builder *b, const char *close, uint32_t next) {
  static const uint32_t none[4];
  if (!close)
    return qjs_string_rest(b, 0, UINT32_MAX, next);
  uint32_t more = qg_loop(b->g);
  qg_loop_close(b->g, more, name_character(b->g, 1, none, more), name_end(b, close, next));
  return more;
}

typedef struct {
  const char *name;
  size_t len;
} spelled;

static int by_name(const void *a, const void *b) {
  const spelled *x = a, *y = b;
  int order = memcmp(x->name, y->name, x->len < y->len ? x->len : y->len);
  return order ? order : (x->len > y->len) - (x->len < y->len);
}

// The rest of a property name that is none of names[0..count), which are
// sorted and agree on their first depth bytes; other takes any longer name.
// Where a declared name goes on with an escape or a character outside ASCII,
// names that go on so too are left out altogether.
static uint32_t other_name(qjs_builder *b, const char *close, const spelled *names, size_t count,
                           size_t depth, uint32_t other, uint32_t next) {
  uint32_t taken[4] = {0}, at = QG_NONE;
  int special = 0, declared = count && names->len == depth;
  // Names have no part of the text that strings must not contain.
  const uint8_t never = b->never && !close ? (uint8_t)*b->never : 0;
  if (never)
    taken[never >> 5] |= 1u << (never & 31);
  while (count && names->len == depth)
    ++names, --count;
  while (count && qg_places(b->g) < QG_MAX_PLACES) {
    size_t same = 1;
    uint8_t c = (uint8_t)names->name[depth];
    while (same < count && (uint8_t)names[same].name[depth] == c)
      ++same;
    if (c >= 0x80 || c == '\\' || c == never) {
      special = 1;
    } else {
      taken[c >> 5] |= 1u << (c & 31);
      at = qg_or(b->g, at,
                 range(b->g, c, c, other_name(b, close, names, same, depth + 1, other, next)));
    }
    names += same;
    count -= same;
  }
  at = qg_or(b->g, at, name_character(b->g, close != NULL, taken, other));
  if (!special && !close)
    at = qg_or(b->g, at, qjs_beyond_ascii(b, other));
  return declared || !depth ? at : qg_or(b->g, at, name_end(b, close, next));
}

// ---- Rules shared by every schema ------------------------------------------------

static void prepare(qjs_builder *b) {
  qg_grammar *g = b->g;
  const char *close = b->mark == QG_NONE ? NULL : ":", *why;
  qjs_prepare_strings(b);

  static const uint8_t indent[][2] = {{' ', ' '}, {'\t', '\t'}};
  uint32_t at = QG_END;
  for (int i = 0; i < INDENT; ++i)
    at = qg_or(g, QG_END, qg_bytes(g, indent, 2, at));
  // A space, LF and CRLF have different first bytes. Share one waiting
  // parse for them or whitespace alone can exhaust QG_MAX_PARSES.
  static const uint8_t classes[256] = {[' '] = 1, ['\n'] = 2, ['\r'] = 3};
  uint32_t to[QG_CLASSES];
  for (int i = 0; i < QG_CLASSES; ++i)
    to[i] = QG_NONE;
  to[1] = QG_END;
  to[2] = at;
  to[3] = range(g, '\n', '\n', at);
  b->space = qjs_rule_of(g, qg_or(g, QG_END, qg_switch(g, classes, to)));

  b->string = qjs_rule_of(g, qjs_open(b, qjs_string_rest(b, 0, UINT32_MAX, QG_END)));
  b->any = qg_rule(g);
  uint32_t end = blank(b, range(g, ']', ']', QG_END)), more = qg_loop(g);
  qg_loop_close(g, more, range(g, ',', ',', blank(b, qg_call(g, b->any, more))), end);
  b->any_array = qjs_rule_of(g, range(g, '[', '[', blank(b, qg_or(g, qg_call(g, b->any, more),
                                                              range(g, ']', ']', QG_END)))));
  end = blank(b, range(g, '}', '}', QG_END));
  more = qg_loop(g);
  uint32_t value = blank(b, qg_call(g, b->any, more)), member;
  if (close)
    member = other_name(b, close, NULL, 0, 0, name_rest(b, close, value), value);
  else
    member = qg_call(g, b->string, range(g, ':', ':', value));
  qg_loop_close(g, more, range(g, ',', ',', blank(b, member)), end);
  b->any_object = qjs_rule_of(g, range(g, '{', '{', blank(b, qg_or(g, member,
                                                               range(g, '}', '}', QG_END)))));
  at = qg_or(g, qg_call(g, b->string, QG_END), qjs_number(g, NULL, 0, NULL, 0, 0, QG_END, &why));
  at = qg_or(g, at, qg_or(g, qg_call(g, b->any_object, QG_END), qg_call(g, b->any_array, QG_END)));
  at = qg_or(g, at, qg_or(g, text(b, "true", QG_END),
                          qg_or(g, text(b, "false", QG_END), text(b, "null", QG_END))));
  qg_define(g, b->any, at);
}

qjs_builder *qjs_new(qg_grammar *g, uint32_t mark, const char *spelled) {
  qjs_builder *b = calloc(1, sizeof *b);
  if (!b)
    return NULL;
  b->g = g;
  b->mark = mark;
  b->stop = mark == QG_NONE ? NULL : spelled;
  b->never = mark == QG_NONE ? spelled : NULL;
  b->no_members = json_pack("{s:{}}", "properties");
  b->anything = json_object();
  prepare(b);
  return b;
}

void qjs_free(qjs_builder *b) {
  if (!b)
    return;
  json_decref(b->no_members);
  json_decref(b->anything);
  free(b->path);
  qjs_clear_index(b);
  free(b);
}

uint32_t qjs_any_object(qjs_builder *b) { return b->any_object; }
void qjs_no_call(qjs_builder *b, int on) { b->no_call = on; }
uint32_t qjs_space(qjs_builder *b) { return b->space; }

// ---- Schemas -------------------------------------------------------------------

static uint32_t compile(qjs_builder *b, const json_t *schema);

// Records the first problem. With relax it is ignored and the caller goes on
// with something wider; returns whether to go on.
[[gnu::format(printf, 2, 3)]]
static int lacking(qjs_builder *b, const char *format, ...) {
  if (b->relax)
    return 1;
  if (!b->failed) {
    char what[160];
    va_list args;
    va_start(args, format);
    vsnprintf(what, sizeof what, format, args);
    va_end(args);
    size_t skip = b->path_len > SHOWN_PATH ? b->path_len - SHOWN_PATH : 0;
    snprintf(b->error, b->error_size, "%s (at %s%s)", what, skip ? "..." : "#",
             b->path ? b->path + skip : "");
  }
  b->failed = 1;
  return 0;
}

static size_t enter(qjs_builder *b, const char *part, size_t len) {
  size_t before = b->path_len, want = before + len + 2;
  if (want > b->path_cap) {
    char *more = realloc(b->path, want * 2);
    if (!more)
      return before; // the error then names the parent
    b->path = more;
    b->path_cap = want * 2;
  }
  b->path[b->path_len++] = '/';
  for (size_t i = 0; i < len; ++i) // the path is shown in an error message
    b->path[b->path_len++] = (unsigned char)part[i] < 0x20 ? '?' : part[i];
  b->path[b->path_len] = 0;
  return before;
}

static void leave(qjs_builder *b, size_t before) {
  b->path_len = before;
  if (b->path)
    b->path[before] = 0;
}

static uint32_t compile_at(qjs_builder *b, const char *part, size_t len, const json_t *schema) {
  size_t before = enter(b, part, len);
  uint32_t rule = compile(b, schema);
  leave(b, before);
  return rule;
}

static int is(const char *key, const char *const *list) {
  for (; *list; ++list)
    if (!strcmp(key, *list))
      return 1;
  return 0;
}

// JSON Schema's constraints. Any other keyword is a note to the reader
// (title, description, default, examples) or unknown, and is ignored.
static const char *const k_constraints[] = {
    "$ref", "$dynamicRef", "$recursiveRef", "type", "enum", "const", "anyOf", "oneOf", "allOf",
    "not", "if", "then", "else", "properties", "required", "additionalProperties",
    "patternProperties", "propertyNames", "minProperties", "maxProperties",
    "dependentRequired", "dependentSchemas", "dependencies", "unevaluatedProperties", "items",
    "prefixItems", "additionalItems", "contains", "minContains", "maxContains", "minItems",
    "maxItems", "uniqueItems", "unevaluatedItems", "minLength", "maxLength", "pattern",
    "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", NULL};

// Reports a constraint outside allowed. Returns whether to go on.
static int only(qjs_builder *b, const json_t *schema, const char *with,
                const char *const *allowed) {
  const char *key;
  json_t *value;
  json_object_foreach((json_t *)schema, key, value) {
    if (!is(key, k_constraints) || is(key, allowed))
      continue;
    if (with ? !lacking(b, "\"%s\" next to \"%s\" is not supported", key, with)
             : !lacking(b, "\"%s\" is not supported", key))
      return 0;
  }
  return 1;
}

// A keyword that must be a whole number of 0 or more; missing leaves *out.
static int count_of(qjs_builder *b, const json_t *schema, const char *key, uint32_t *out) {
  const json_t *v = json_object_get(schema, key);
  if (!v)
    return 1;
  double n = json_number_value(v);
  if (!json_is_number(v) || n < 0 || n != floor(n))
    return lacking(b, "\"%s\" must be a whole number of 0 or more", key);
  *out = n >= UINT32_MAX ? UINT32_MAX : (uint32_t)n;
  return 1;
}

// A string as JSON writes it, with only the escapes JSON requires.
static char *quoted(const char *s, size_t n, size_t *len) {
  char *out = malloc(n * 6 + 3), *p = out;
  if (!out)
    return NULL;
  *p++ = '"';
  for (size_t i = 0; i < n; ++i) {
    unsigned char c = (unsigned char)s[i];
    const char *short_form = strchr("\"\"\\\\\bb\ff\nn\rr\tt", c);
    if (c && (c == '"' || c == '\\' || c < 0x20) && short_form) {
      *p++ = '\\';
      *p++ = c == '"' || c == '\\' ? (char)c : short_form[1];
    } else if (c < 0x20) {
      p += snprintf(p, 7, "\\u%04x", c);
    } else {
      *p++ = (char)c;
    }
  }
  *p++ = '"';
  *len = (size_t)(p - out);
  *p = 0;
  return out;
}

static int contains(const char *s, size_t n, const char *part) {
  size_t k = strlen(part);
  for (size_t i = 0; i + k <= n; ++i)
    if (!memcmp(s + i, part, k))
      return 1;
  return 0;
}

// JSON text without b->never, by a needless escape: "<\/a>" is "</a>".
static char *guarded(const qjs_builder *b, char *json, size_t *len) {
  size_t k = b->never ? strlen(b->never) : 0, n = 0;
  if (!json || !k || !contains(json, *len, b->never))
    return json;
  char *out = malloc(*len + *len / k + 1);
  for (size_t i = 0; out && i < *len; ++i) {
    out[n++] = json[i];
    if (*len - i >= k && !memcmp(json + i, b->never, k))
      out[n++] = '\\';
  }
  free(json);
  if (out)
    out[*len = n] = 0;
  return out;
}

// A string's text between what opens and closes it, or NULL when that cannot
// hold it.
static char *inside(const qjs_builder *b, const json_t *v, size_t *len) {
  const char *s = json_string_value(v);
  size_t n = json_string_length(v);
  if (b->stop) {
    // The readers of plain values may drop a carriage return.
    if (memchr(s, 0, n) || contains(s, n, b->stop) || (qjs_is_plain(b) && memchr(s, '\r', n)))
      return NULL;
    char *copy = strdup(s);
    *len = n;
    return copy;
  }
  char *out = guarded(b, quoted(s, n, len), len);
  if (out) {
    *len -= 2;
    memmove(out, out + 1, *len);
  }
  return out;
}

// Compact JSON text of a value, numbers in their shortest form.
static char *literal(const json_t *v, size_t *len) {
  char *s = NULL;
  if (json_is_real(v)) {
    char number[40];
    for (int digits = 1; digits <= 17; ++digits) {
      snprintf(number, sizeof number, "%.*g", digits, json_real_value(v));
      if (strtod(number, NULL) == json_real_value(v))
        break;
    }
    s = strdup(number);
  } else {
    s = json_dumps(v, JSON_COMPACT | JSON_ENCODE_ANY);
  }
  *len = s ? strlen(s) : 0;
  return s;
}

static int has_type(const json_t *v, const char *type) {
  if (!strcmp(type, "string"))
    return json_is_string(v);
  if (!strcmp(type, "number"))
    return json_is_number(v);
  if (!strcmp(type, "integer"))
    return json_is_integer(v) || (json_is_real(v) && json_real_value(v) == floor(json_real_value(v)));
  if (!strcmp(type, "boolean"))
    return json_is_boolean(v);
  if (!strcmp(type, "null"))
    return json_is_null(v);
  if (!strcmp(type, "object"))
    return json_is_object(v);
  return !strcmp(type, "array") && json_is_array(v);
}

int qjs_type_allows(const json_t *schema, const json_t *v) {
  const json_t *type = json_object_get(schema, "type");
  if (!type)
    return 1;
  if (json_is_string(type))
    return has_type(v, json_string_value(type));
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)type, i, t)
    if (json_is_string(t) && has_type(v, json_string_value(t)))
      return 1;
  return 0;
}

// Whether the reader of a plain value makes v of this text.
static int reads_back(const qjs_builder *b, const char *text, size_t len, const json_t *v) {
  json_t *got = b->read ? b->read(text, len, b->member) : NULL;
  int same = !b->read || qjs_same_value(got, v);
  json_decref(got);
  return same;
}

// One plain text for each type that is written without quotes.
static const struct {
  const char *type, *text;
} k_bare[] = {{"null", "null"}, {"boolean", "true"}, {"integer", "1"},
              {"number", "0.5"}, {"object", "{}"}, {"array", "[]"}};
enum { BARE = sizeof k_bare / sizeof *k_bare };

// Whether the reader of a plain value can make a value of this type.
static int writable(const qjs_builder *b, const char *type) {
  int is = 1;
  for (size_t i = 0; i < BARE && b->read; ++i)
    if (!strcmp(type, k_bare[i].type)) {
      json_t *got = b->read(k_bare[i].text, strlen(k_bare[i].text), b->member);
      is = has_type(got, type);
      json_decref(got);
    }
  return is;
}

// Any text up to stop, in a plain value.
static uint32_t any_text(qjs_builder *b) {
  if (b->plain_stop != b->stop) {
    b->plain_stop = b->stop;
    b->plain = qjs_rule_of(b->g, qjs_string_rest(b, 0, UINT32_MAX, QG_END));
  }
  return b->plain;
}

static uint32_t typed(qjs_builder *b, const json_t *schema, const char *type);

static uint32_t anything(qjs_builder *b) {
  static const char *const types[] = {"null", "boolean", "number", "string", "array", "object"};
  uint32_t at = QG_NONE;
  for (size_t i = 0; b->outermost && i < sizeof types / sizeof *types; ++i)
    at = qg_or(b->g, typed(b, b->anything, types[i]), at);
  if (b->outermost)
    return at;
  return qg_call(b->g, qjs_is_plain(b) ? any_text(b) : b->any, QG_END);
}

static int is_one_of(const json_t *values, const json_t *v) {
  size_t i;
  json_t *one;
  json_array_foreach((json_t *)values, i, one)
    if (qjs_same_value(one, v))
      return 1;
  return 0;
}

// A union of finite sets can use the same two word trees as an enum.
// Keep the branch boundaries while checking the values. A branch that
// cannot write anything must still be diagnosed at its own schema path.
typedef struct {
  qg_word *words;
  size_t front, back; // strings grow forward, other spellings backward
  uint32_t close;
} choice_set;

static void add_choices(qjs_builder *b, const json_t *schema, choice_set *set) {
  static const char *const with[] = {"type", "enum", "const", NULL};
  const json_t *one = json_object_get(schema, "const"), *listed = json_object_get(schema, "enum");
  const char *key = one ? "const" : "enum";
  if (!only(b, schema, key, with))
    return;
  size_t before = set->back - set->front;
  int plain = qjs_is_plain(b), lost = 0;
  for (size_t i = 0, n = qjs_value_count(schema); i < n; ++i) {
    const json_t *v = one ? one : json_array_get(listed, i);
    if (!qjs_type_allows(schema, v) || (one && listed && !is_one_of(listed, v)))
      continue;
    if (b->outermost && json_object_get(v, "name") &&
        (json_object_get(v, "parameters") || json_object_get(v, "arguments")))
      continue;
    if (json_is_string(v)) {
      if (!plain || reads_back(b, json_string_value(v), json_string_length(v), v)) {
        qg_word *w = &set->words[set->front];
        w->next = set->close;
        w->text = inside(b, v, &w->len);
        lost += !w->text;
        set->front += w->text != NULL;
      } else {
        ++lost;
      }
      if (!(plain && b->quotes))
        continue;
    }
    if (b->mark != QG_NONE && (json_is_array(v) || json_is_object(v))) {
      if (!lacking(b, "a list or an object in \"%s\" is not supported for this model", key))
        return;
      continue;
    }
    qg_word *w = &set->words[set->back - 1];
    w->next = plain ? set->close : QG_END;
    w->text = guarded(b, literal(v, &w->len), &w->len);
    if (w->text && plain && !reads_back(b, w->text, w->len, v)) {
      free((char *)w->text);
      w->text = NULL;
      ++lost;
    }
    set->back -= w->text != NULL;
  }
  if (before == set->back - set->front)
    lacking(b, lost ? "\"%s\" has no value that this model's tool calls can write"
                    : "\"%s\" leaves no value to choose", key);
}

// Compile one const/enum or a list of such schemas. Plain tool readers
// can take two spellings of the same string.
static uint32_t choices(qjs_builder *b, const json_t *schema, size_t count) {
  size_t slots = 2 * count + 1;
  choice_set set = {.words = calloc(slots, sizeof *set.words), .back = slots};
  if (!set.words)
    return QG_NONE;
  set.close = qjs_close(b, QG_END);
  if (json_is_array(schema)) {
    for (size_t i = json_array_size(schema); i-- && !b->failed;) {
      char index[24];
      int len = snprintf(index, sizeof index, "%zu", i);
      size_t before = enter(b, index, (size_t)len);
      add_choices(b, json_array_get(schema, i), &set);
      leave(b, before);
    }
  } else {
    add_choices(b, schema, &set);
  }
  uint32_t at = QG_NONE;
  if (!b->failed && set.front)
    at = qjs_open(b, qg_words(b->g, set.words, set.front));
  if (!b->failed && set.back < slots)
    at = qg_or(b->g, at, qg_words(b->g, set.words + set.back, slots - set.back));
  for (size_t i = 0; i < slots; ++i)
    free((char *)set.words[i].text);
  free(set.words);
  if (b->failed)
    return QG_NONE;
  return set.front || set.back < slots ? at : anything(b);
}

typedef struct {
  char *key; // as it is written, quotes included
  size_t key_len;
  uint32_t value; // the rule for its value
  uint32_t rank;  // members are written in this order
  int required;
  int barred; // never written, only kept out of the undeclared names
} member;

typedef struct {
  member *m;
  size_t count;
  uint32_t extra; // the rule for the value of an undeclared member, or QG_NONE
} members;

enum { MORE_NAMES = 2 }; // that object may add

static void free_members(members *all) {
  for (size_t i = 0; all->m && i < all->count; ++i)
    free(all->m[i].key);
  free(all->m);
}

static int by_rank(const void *a, const void *b) {
  const member *x = a, *y = b;
  return (x->rank > y->rank) - (x->rank < y->rank);
}

// Gemma 4's template sorts names, whatever their case.
static int by_key(const void *a, const void *b) {
  const member *x = a, *y = b;
  int order = strcasecmp(x->key, y->key);
  return order ? order : strcmp(x->key, y->key);
}

static int by_name_of(const void *a, const void *b) {
  return strcmp(((const member *)a)->key, ((const member *)b)->key);
}

// The rule for a member's value. A plain one ends with its stop.
static uint32_t member_value(qjs_builder *b, const qjs_tags *tags, int declared, const char *key,
                             const json_t *schema) {
  if (!tags)
    return compile_at(b, key, strlen(key), schema);
  b->stop = tags->stop;
  b->read = tags->read;
  b->member = declared && !b->unseen ? schema : NULL;
  json_t *got = b->read ? b->read("\"x\"", 3, b->member) : NULL;
  b->quotes = json_string_length(got) == 1;
  json_decref(got);
  b->text = ++b->texts;
  uint32_t rule = compile_at(b, key, strlen(key), schema);
  b->stop = NULL;
  b->read = NULL;
  b->member = NULL;
  b->quotes = 0;
  b->text = 0;
  return rule;
}

static uint32_t any_member(qjs_builder *b, const qjs_tags *tags) {
  if (!tags)
    return b->any;
  b->stop = tags->stop;
  uint32_t rule = any_text(b);
  b->stop = NULL;
  return rule;
}

// A member's name as it is written, or NULL when the format has no way to.
static char *written(const qjs_builder *b, const qjs_tags *tags, const char *name, size_t *len) {
  char *out = NULL;
  if (tags && tags->name) {
    out = tags->name(name);
  } else if (tags) {
    if (*name && !strpbrk(name, "\r\n") && !strstr(name, tags->after))
      out = strdup(name);
  } else if (b->mark != QG_NONE) {
    size_t n = 0;
    while (in_bare_name((uint8_t)name[n]))
      ++n;
    if (n && !name[n])
      out = strdup(name);
  } else {
    return guarded(b, quoted(name, strlen(name), len), len);
  }
  *len = out ? strlen(out) : 0;
  return out;
}

static int add_member(qjs_builder *b, const qjs_tags *tags, members *all, const char *name,
                      uint32_t value, uint32_t rank, int required) {
  member *m = &all->m[all->count];
  if (b->failed)
    return 0;
  m->key = written(b, tags, name, &m->key_len);
  if (!m->key)
    return lacking(b, "this model's tool calls cannot name a property \"%.60s\"", name);
  m->value = value;
  m->rank = rank;
  m->required = required;
  ++all->count;
  return 1;
}

// Reads an object schema's members. Returns whether to go on.
static int read_members(qjs_builder *b, const json_t *schema, const qjs_tags *tags, int sorted,
                        members *all) {
  const json_t *properties = json_object_get(schema, "properties");
  const json_t *required = json_object_get(schema, "required");
  const json_t *extra = json_object_get(schema, "additionalProperties");
  const json_t *order = json_object_get(schema, "x-order"); // Apple's FoundationModels
  const char *key;
  json_t *value;
  size_t i, before;
  *all = (members){.extra = QG_NONE};
  if (properties && !json_is_object(properties)) {
    if (!lacking(b, "\"properties\" must be an object"))
      return 0;
    properties = NULL;
  }
  if (required && !json_is_array(required)) {
    if (!lacking(b, "\"required\" must be an array of names"))
      return 0;
    required = NULL;
  }
  // Undeclared names: any value when the schema says so, or declares none.
  if (json_is_object(extra))
    all->extra = member_value(b, tags, 0, "additionalProperties", extra);
  else if (json_is_true(extra) || (!extra && !properties))
    all->extra = any_member(b, tags);
  else if (extra && !json_is_false(extra))
    lacking(b, "\"additionalProperties\" must be true, false or a schema");
  size_t room = json_object_size(properties) + json_array_size(required);
  all->m = calloc(room + MORE_NAMES, sizeof *all->m);
  if (b->failed || !all->m)
    return 0;

  before = enter(b, "properties", 10);
  json_object_foreach((json_t *)properties, key, value) {
    if (json_is_false(value)) {
      member *m = &all->m[all->count];
      if (all->extra != QG_NONE && (m->key = written(b, tags, key, &m->key_len))) {
        m->barred = 1;
        ++all->count;
      }
      continue; // a name that cannot be written needs no bar
    }
    uint32_t rank = (uint32_t)qjs_names_it(order, key);
    if (!add_member(b, tags, all, key, member_value(b, tags, 1, key, value),
                    rank ? rank : (uint32_t)(json_array_size(order) + all->count + 1),
                    qjs_names_it(required, key)))
      return 0;
  }
  leave(b, before);
  json_array_foreach((json_t *)required, i, value) {
    const char *name = json_string_value(value);
    if (!name) {
      if (!lacking(b, "\"required\" must be an array of names"))
        return 0;
      continue;
    }
    const json_t *declared = json_object_get(properties, name);
    if ((declared && !json_is_false(declared)) || (size_t)qjs_names_it(required, name) != i + 1)
      continue; // declared above, or listed twice
    if (declared || (extra && all->extra == QG_NONE)) {
      if (!lacking(b, "required property \"%.60s\" is not allowed by the schema", name))
        return 0;
      continue;
    }
    if (!add_member(b, tags, all, name,
                    all->extra == QG_NONE ? any_member(b, tags) : all->extra,
                    (uint32_t)(json_array_size(order) + all->count + 1), 1))
      return 0;
  }
  qsort(all->m, all->count, sizeof *all->m,
        b->mark != QG_NONE ? by_key : sorted ? by_name_of : by_rank);
  for (i = 0; i < all->count && all->extra != QG_NONE; ++i) {
    if (all->m[i].key_len > LONGEST_NAME) {
      if (!lacking(b, "a property name above %d bytes next to \"additionalProperties\" is not "
                      "supported", LONGEST_NAME))
        return 0;
      all->extra = QG_NONE;
    }
  }
  return 1;
}

// A name that the schema does not declare, then next.
static uint32_t undeclared(qjs_builder *b, const char *close, const members *all, uint32_t next) {
  spelled *names = calloc(all->count ? all->count : 1, sizeof *names);
  if (!names)
    return QG_NONE;
  for (size_t i = 0; i < all->count; ++i)
    names[i] = close ? (spelled){all->m[i].key, all->m[i].key_len}
                     : (spelled){all->m[i].key + 1, all->m[i].key_len - 2};
  qsort(names, all->count, sizeof *names, by_name);
  uint32_t at = other_name(b, close, names, all->count, 0, name_rest(b, close, next), next);
  free(names);
  return close ? at : range(b->g, '"', '"', at);
}

// Whether an object may be written with a member of this name and JSON type.
static int may_have(qjs_builder *b, const json_t *schema, const members *all, const char *name,
                    const char *type) {
  static const char *const other[] = {"anyOf", "oneOf", "allOf", "enum", "const", NULL};
  const json_t *own = json_object_get(json_object_get(schema, "properties"), name), *types;
  const char *key;
  json_t *v;
  size_t i;
  if (!own)
    return all->extra != QG_NONE || qjs_names_it(json_object_get(schema, "required"), name);
  own = qjs_follow_refs(b, own);
  types = json_object_get(own, "type");
  json_object_foreach((json_t *)own, key, v)
    if (is(key, other))
      types = NULL;
  int found = !types || (json_is_string(types) && !strcmp(json_string_value(types), type));
  json_array_foreach((json_t *)types, i, v)
    found |= json_is_string(v) && !strcmp(json_string_value(v), type);
  return found && !json_is_false(own);
}

// Keeps a name out of an object's members. Returns whether to go on.
static int leave_out(qjs_builder *b, members *all, const char *name) {
  size_t i = 0, len;
  char *key = written(b, NULL, name, &len);
  if (!key)
    return 0;
  while (i < all->count && strcmp(all->m[i].key, key))
    ++i;
  if (i == all->count)
    all->m[all->count++] = (member){.key = key, .key_len = len};
  else
    free(key);
  all->m[i].barred = 1;
  return 1;
}

// See qjs_no_call. Of the names that make a call, one that is not required is left out.
static int unlike_a_call(qjs_builder *b, const json_t *schema, members *all) {
  static const char *const second[] = {"parameters", "arguments"};
  const json_t *required = json_object_get(schema, "required");
  if (!may_have(b, schema, all, "name", "string"))
    return 1;
  for (int i = 0; i < 2; ++i)
    if (qjs_names_it(required, second[i]) && may_have(b, schema, all, second[i], "object")) {
      if (qjs_names_it(required, "name")) {
        snprintf(b->error, b->error_size, "with \"tools\", this model cannot tell an object with "
                 "\"name\" and \"%s\" from a tool call", second[i]);
        b->failed = 1;
        return 0;
      }
      return leave_out(b, all, "name");
    }
  for (int i = 0; i < 2; ++i)
    if (may_have(b, schema, all, second[i], "object") && !leave_out(b, all, second[i]))
      return 0;
  return 1;
}

static uint32_t object(qjs_builder *b, const json_t *schema, int sorted) {
  qg_grammar *g = b->g;
  members all;
  const int outermost = b->outermost;
  b->outermost = 0; // the members' values are parts
  int go_on = read_members(b, schema, NULL, sorted, &all) &&
              (!outermost || unlike_a_call(b, schema, &all));
  b->outermost = outermost;
  if (!go_on) {
    free_members(&all);
    return QG_NONE;
  }
  // Back to front. had: after a member. pick: a member is next.
  uint32_t end = blank(b, range(g, '}', '}', QG_END)), had = end, pick = QG_NONE;
  if (all.extra != QG_NONE) {
    had = qg_loop(g);
    uint32_t value = blank(b, qg_call(g, all.extra, had));
    pick = b->mark == QG_NONE ? undeclared(b, NULL, &all, range(g, ':', ':', value))
                              : undeclared(b, ":", &all, value);
    qg_loop_close(g, had, range(g, ',', ',', blank(b, pick)), end);
  }
  int optional = 1; // everything from here on may be left out
  for (size_t i = all.count; i--;) {
    const member *m = &all.m[i];
    if (m->barred)
      continue;
    uint32_t one = qg_call(g, m->value, had);
    one = qg_text(g, m->key, m->key_len, range(g, ':', ':', blank(b, one)));
    pick = m->required ? one : qg_or(g, one, pick);
    optional &= !m->required;
    had = qg_or(g, range(g, ',', ',', blank(b, pick)), optional ? end : QG_NONE);
  }
  free_members(&all);
  return range(g, '{', '{',
               blank(b, qg_or(g, pick, optional ? range(g, '}', '}', QG_END) : QG_NONE)));
}

static uint32_t array(qjs_builder *b, const json_t *schema) {
  qg_grammar *g = b->g;
  const json_t *items = json_object_get(schema, "items");
  const json_t *prefix = json_object_get(schema, "prefixItems");
  uint32_t min = 0, max = UINT32_MAX, fixed = 0, rest = b->any, at = QG_NONE;
  uint32_t *first = NULL;
  if (json_is_array(items)) { // the older spelling of prefixItems
    prefix = items;
    items = json_object_get(schema, "additionalItems");
  }
  if (!count_of(b, schema, "minItems", &min) || !count_of(b, schema, "maxItems", &max))
    return QG_NONE;
  if (json_is_true(json_object_get(schema, "uniqueItems")) &&
      !lacking(b, "\"uniqueItems\" is not supported"))
    return QG_NONE;
  if (json_is_false(items))
    rest = QG_NONE;
  else if (json_is_object(items))
    rest = compile_at(b, "items", 5, items);
  else if (items && !json_is_true(items) && !lacking(b, "\"items\" must be a schema"))
    return QG_NONE;
  if (prefix) {
    fixed = (uint32_t)json_array_size(prefix);
    first = calloc(fixed ? fixed : 1, sizeof *first);
    if (!first)
      return QG_NONE;
    size_t before = enter(b, "prefixItems", 11);
    for (uint32_t i = 0; i < fixed && !b->failed; ++i) {
      char index[12];
      int len = snprintf(index, sizeof index, "%u", i);
      first[i] = compile_at(b, index, (size_t)len, json_array_get(prefix, i));
    }
    leave(b, before);
  }
  if (b->failed)
    goto done;
  if (rest == QG_NONE && max > fixed)
    max = fixed;
  if (min > max) {
    if (!lacking(b, "no list has %u or more and %u or fewer items", min, max))
      goto done;
    min = max;
  }
  uint32_t end = blank(b, range(g, ']', ']', QG_END));
  // after: the place once k items are read.
  uint32_t k = max, after = end;
  if (max == UINT32_MAX) {
    k = min > fixed ? min : fixed;
    k = k ? k : 1;
    after = qg_loop(g);
    qg_loop_close(g, after, range(g, ',', ',', blank(b, qg_call(g, rest, after))), end);
  }
  for (; k > 1 && qg_places(g) < QG_MAX_PLACES; --k) {
    uint32_t item = qg_call(g, k - 1 < fixed ? first[k - 1] : rest, after);
    after = qg_or(g, range(g, ',', ',', blank(b, item)), k - 1 >= min ? end : QG_NONE);
  }
  uint32_t some = max ? qg_call(g, fixed ? first[0] : rest, after) : QG_NONE;
  at = range(g, '[', '[',
             blank(b, qg_or(g, some, min ? QG_NONE : range(g, ']', ']', QG_END))));
done:
  free(first);
  return at;
}

// The shapes of the string formats OpenAI's strict mode lists.
static const struct {
  const char *name, *pattern;
} k_formats[] = {
// Every month's days, and February 29 in leap years only.
#define DATE "(\\d{4}-((0[13578]|1[02])-(0[1-9]|[12]\\d|3[01])|(0[469]|11)-(0[1-9]|[12]\\d|30)" \
             "|02-(0[1-9]|1\\d|2[0-8]))" \
             "|(\\d\\d(0[48]|[2468][048]|[13579][26])|([02468][048]|[13579][26])00)-02-29)"
#define TIME "([01]\\d|2[0-3]):[0-5]\\d:[0-5]\\d(\\.\\d{1,9})?(Z|[+-]([01]\\d|2[0-3]):[0-5]\\d)"
#define BYTE4 "(25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)"
// A host is at most 253 characters: three labels of any length, or ten of up to 24.
#define LABEL(inner) "[A-Za-z0-9]([A-Za-z0-9-]{0," inner "}[A-Za-z0-9])?"
#define HOST(dots) "(" LABEL("61") "(\\." LABEL("61") "){" dots ",2}|" \
                   LABEL("22") "(\\." LABEL("22") "){" dots ",9})"
// What stands before the @ is at most 64.
#define ATOM "[A-Za-z0-9_+-]"
#define LOCAL "(" ATOM "{1,64}|" ATOM "{1,16}(\\." ATOM "{1,15}){1,3})"
    {"date", "^" DATE "$"},
    {"time", "^" TIME "$"},
    {"date-time", "^" DATE "T" TIME "$"},
    {"duration", "^P(\\d+W|(\\d+Y)?(\\d+M)?\\d+D(T\\d+H(\\d+M)?(\\d+S)?)?|(\\d+Y)?\\d+M|\\d+Y"
                 "|(\\d+D)?T(\\d+H(\\d+M(\\d+S)?)?|\\d+M(\\d+S)?|\\d+S))$"},
    {"email", "^" LOCAL "@" HOST("1") "$"},
    {"hostname", "^" HOST("0") "$"},
    {"ipv4", "^" BYTE4 "(\\." BYTE4 "){3}$"},
    {"ipv6", "^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$"},
    {"uuid", "^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"},
};

static uint32_t string(qjs_builder *b, const json_t *schema) {
  uint32_t min = 0, max = UINT32_MAX;
  const json_t *pattern = json_object_get(schema, "pattern");
  const char *format = json_string_value(json_object_get(schema, "format"));
  const char *shape = NULL, *source = "pattern";
  size_t shape_len = 0;
  if (!count_of(b, schema, "minLength", &min) || !count_of(b, schema, "maxLength", &max))
    return QG_NONE;
  if (pattern) {
    if (json_is_string(pattern)) {
      shape = json_string_value(pattern);
      shape_len = json_string_length(pattern);
    } else if (!lacking(b, "\"pattern\" must be a string")) {
      return QG_NONE;
    }
  }
  if (format) {
    const char *found = NULL;
    for (size_t i = 0; i < sizeof k_formats / sizeof *k_formats; ++i)
      if (!strcmp(format, k_formats[i].name))
        found = k_formats[i].pattern;
    if (!found && !lacking(b, "the string format \"%.40s\" is not supported", format))
      return QG_NONE;
    if (found && shape && !lacking(b, "\"pattern\" next to \"format\" is not supported"))
      return QG_NONE;
    if (found && !shape) {
      shape = found;
      shape_len = strlen(found);
      source = "format";
    }
  }
  if (shape) {
    if ((min || max != UINT32_MAX) &&
        !lacking(b, "\"minLength\" or \"maxLength\" next to \"%s\" is not supported", source))
      return QG_NONE;
    const char *why = "";
    uint32_t at = qjs_pattern(b, shape, shape_len, QG_END, &why);
    if (at != QG_NONE)
      return qjs_open(b, at);
    if (!lacking(b, "\"pattern\" %s", why))
      return QG_NONE;
  }
  if (min > max) {
    if (!lacking(b, "\"minLength\" is above \"maxLength\""))
      return QG_NONE;
    min = 0;
  }
  uint32_t longest = qjs_longest(b);
  if ((max == UINT32_MAX ? min : max) > longest) {
    if (!lacking(b, "a string length above %u is not supported", longest))
      return QG_NONE;
    min = 0;
    max = UINT32_MAX;
  }
  if (!min && max == UINT32_MAX)
    return qg_call(b->g, qjs_is_plain(b) ? any_text(b) : b->string, QG_END);
  return qjs_open(b, qjs_string_rest(b, min, max, QG_END));
}

static int bound_of(qjs_builder *b, const json_t *schema, const char *key, double *out, int *set) {
  const json_t *v = json_object_get(schema, key);
  *set = 0;
  if (!v)
    return 1;
  if (!json_is_number(v))
    return lacking(b, "\"%s\" must be a number", key);
  *out = json_number_value(v);
  *set = 1;
  return 1;
}

static uint32_t numeric(qjs_builder *b, const json_t *schema, int whole_only) {
  double lo = 0, hi = 0, above = 0, below = 0;
  int has_lo, has_hi, has_above, has_below;
  const json_t *step = json_object_get(schema, "multipleOf");
  if (!bound_of(b, schema, "minimum", &lo, &has_lo) ||
      !bound_of(b, schema, "maximum", &hi, &has_hi) ||
      !bound_of(b, schema, "exclusiveMinimum", &above, &has_above) ||
      !bound_of(b, schema, "exclusiveMaximum", &below, &has_below))
    return QG_NONE;
  if (step && !(whole_only && json_number_value(step) == 1) &&
      !lacking(b, "\"multipleOf\" is not supported"))
    return QG_NONE;
  int lo_open = has_above && (!has_lo || above >= lo);
  int hi_open = has_below && (!has_hi || below <= hi);
  if (lo_open)
    lo = above;
  if (hi_open)
    hi = below;
  has_lo |= has_above;
  has_hi |= has_below;
  if (whole_only) {
    lo = lo_open ? floor(lo) + 1 : ceil(lo);
    hi = hi_open ? ceil(hi) - 1 : floor(hi);
    lo_open = hi_open = 0;
  }
  const char *why = "no number is between its bounds";
  uint32_t at = has_lo && has_hi && lo > hi
                    ? QG_NONE
                    : qjs_number(b->g, has_lo ? &lo : NULL, lo_open, has_hi ? &hi : NULL, hi_open,
                                whole_only, QG_END, &why);
  if (at == QG_NONE && lacking(b, "%s", why))
    return qjs_number(b->g, NULL, 0, NULL, 0, whole_only, QG_END, &why);
  return at;
}

// Anything but a string without quotes in a plain value: JSON, then stop.
static uint32_t as_json(qjs_builder *b, const json_t *schema, const char *type) {
  const char *stop = b->stop;
  uint32_t text_value = b->text;
  if (!writable(b, type))
    return QG_NONE;
  b->stop = NULL;
  b->text = 0;
  uint32_t rule = qjs_rule_of(b->g, typed(b, schema, type));
  b->stop = stop;
  b->text = text_value;
  return qg_call(b->g, rule, qjs_close(b, QG_END));
}

// Whether a schema inside another is a document of its own: "#" in it then
// means that schema and not the whole one. "$id": "#x" only gives it a name.
static int own_document(const json_t *schema) {
  const char *id = json_string_value(json_object_get(schema, "$id"));
  return id && *id && *id != '#';
}

// The next character of a URI fragment, or 0 at its end.
static char fragment_char(const char **at) {
  const char *s = *at;
  if (*s == '%' && strspn(s + 1, "0123456789abcdefABCDEF") >= 2) {
    *at += 3;
    return (char)strtol((char[]){s[1], s[2], 0}, NULL, 16);
  }
  *at += *s != 0;
  return *s;
}

// Entry number name of a list. A JSON Pointer writes it without leading zeros.
static const json_t *entry(const json_t *list, const char *name) {
  size_t digits = strspn(name, "0123456789");
  if (!digits || digits > 9 || name[digits] || (*name == '0' && digits > 1))
    return NULL;
  return json_array_get(list, strtoul(name, NULL, 10));
}

// The schema a local "$ref" names, or NULL. The fragment is decoded first, so
// "%7E1" is "~1" and stands for a slash inside a name, while "%2F" ends one.
static const json_t *resolve(const json_t *root, const char *ref) {
  const json_t *at = root;
  if (*ref++ != '#' || strstr(ref, "%00"))
    return NULL;
  for (char c = fragment_char(&ref); at && c;) {
    char part[256];
    size_t n = 0;
    if (c != '/' || (at != root && own_document(at)))
      return NULL;
    while ((c = fragment_char(&ref)) && c != '/') {
      if (c == '~') {
        c = fragment_char(&ref);
        if (c != '0' && c != '1')
          return NULL;
        c = c == '0' ? '~' : '/';
      }
      if (n + 1 >= sizeof part)
        return NULL;
      part[n++] = c;
    }
    part[n] = 0;
    at = json_is_array(at) ? entry(at, part) : json_object_get(at, part);
  }
  return at;
}

static void spend(qjs_builder *b, size_t steps) {
  b->ref_steps = steps < REF_STEPS - b->ref_steps ? b->ref_steps + (uint32_t)steps : REF_STEPS;
}

const json_t *qjs_follow_refs(qjs_builder *b, const json_t *schema) {
  for (int hops = 0; schema && hops < 64; ++hops) {
    const char *ref = json_string_value(json_object_get(schema, "$ref"));
    if (!ref)
      return schema;
    spend(b, strlen(ref));
    schema = resolve(b->root, ref);
  }
  return NULL;
}

static int is_a(const char *type, const char *name) {
  return !strcmp(type, name) || (!strcmp(type, "integer") && !strcmp(name, "number"));
}

// Whether a schema accepts every value of a type. Unions that refer to
// themselves branch at every level, so past REF_STEPS the answer is no.
static int takes_all(qjs_builder *b, const json_t *schema, const char *type, int depth) {
  static const char *const unions[] = {"anyOf", "oneOf"};
  static const struct {
    const char *type, *keys[6];
  } limits[] = {{"integer", {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}},
                {"number", {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}},
                {"array", {"items", "prefixItems", "minItems", "maxItems", "uniqueItems"}},
                {"object", {"properties", "required", "additionalProperties"}}};
  const json_t *types;
  size_t i;
  json_t *v;
  spend(b, LOOK);
  schema = qjs_follow_refs(b, schema);
  if (b->ref_steps == REF_STEPS)
    return 0;
  if (json_is_true(schema))
    return 1;
  if (!json_is_object(schema) || depth > 16 || json_object_get(schema, "const") ||
      json_object_get(schema, "enum") || json_object_get(schema, "allOf"))
    return 0;
  for (int k = 0; k < 2; ++k)
    if (json_object_get(schema, unions[k])) {
      json_array_foreach(json_object_get(schema, unions[k]), i, v)
        if (takes_all(b, v, type, depth + 1))
          return 1;
      return 0;
    }
  int named = !(types = json_object_get(schema, "type"));
  if (json_is_string(types))
    named = is_a(type, json_string_value(types));
  json_array_foreach((json_t *)types, i, v)
    named |= json_is_string(v) && is_a(type, json_string_value(v));
  for (size_t k = 0; named && k < sizeof limits / sizeof *limits; ++k)
    for (size_t n = 0; !strcmp(type, limits[k].type) && limits[k].keys[n]; ++n)
      if (json_object_get(schema, limits[k].keys[n]))
        return 0;
  return named;
}

// A string without quotes can look like another type to the reader, such as 12
// where a number may stand too. Then every value of that type must be allowed.
static int tells_apart(qjs_builder *b) {
  if (b->apart == b->text)
    return 1; // looked at, for another string of the same member
  b->apart = b->text;
  for (size_t i = 0; i < BARE && b->read; ++i)
    if (writable(b, k_bare[i].type) && !takes_all(b, b->member, k_bare[i].type, 0))
      return lacking(b, "this model's tool calls cannot tell a string from this schema's other "
                        "values");
  return 1;
}

static uint32_t typed(qjs_builder *b, const json_t *schema, const char *type) {
  if (qjs_is_plain(b) && (strcmp(type, "string") || b->quotes))
    return as_json(b, schema, type);
  if (qjs_is_plain(b) && !tells_apart(b))
    return QG_NONE;
  if (!strcmp(type, "object"))
    return object(b, schema, 0);
  if (!strcmp(type, "array")) {
    const int outermost = b->outermost;
    b->outermost = 0; // the items are parts
    uint32_t at = array(b, schema);
    b->outermost = outermost;
    return at;
  }
  if (!strcmp(type, "string"))
    return string(b, schema);
  if (!strcmp(type, "integer") || !strcmp(type, "number"))
    return numeric(b, schema, *type == 'i');
  if (!strcmp(type, "boolean"))
    return qg_or(b->g, text(b, "true", QG_END), text(b, "false", QG_END));
  if (!strcmp(type, "null"))
    return text(b, "null", QG_END);
  return lacking(b, "unknown type \"%.40s\"", type) ? anything(b) : QG_NONE;
}

enum { OBJECT_BIT = 1 << 4 };

// The JSON types a schema accepts, one bit each, or all when unknown.
static unsigned accepted(const json_t *schema) {
  static const char *const names[] = {"string", "number", "boolean", "null", "object", "array"};
  const json_t *type = json_object_get(schema, "type"), *only_value = json_object_get(schema, "const");
  const json_t *values = json_object_get(schema, "enum");
  unsigned bits = 0;
  for (unsigned i = 0; i < 6; ++i) {
    if (json_is_string(type) && (!strcmp(json_string_value(type), names[i]) ||
                                 (i == 1 && !strcmp(json_string_value(type), "integer"))))
      bits |= 1u << i;
    size_t k;
    json_t *v;
    json_array_foreach((json_t *)type, k, v)
      if (json_is_string(v) && (!strcmp(json_string_value(v), names[i]) ||
                                (i == 1 && !strcmp(json_string_value(v), "integer"))))
        bits |= 1u << i;
    if (!type && only_value && has_type(only_value, names[i]))
      bits |= 1u << i;
    if (!type)
      json_array_foreach((json_t *)values, k, v)
        if (has_type(v, names[i]))
          bits |= 1u << i;
  }
  return bits ? bits : 63;
}

// The JSON types written for it: "properties" without a type means an object,
// although any other value satisfies such a schema too.
static unsigned written_types(const json_t *schema) {
  unsigned bits = accepted(schema);
  return bits == 63 && json_object_get(schema, "properties") ? OBJECT_BIT : bits;
}

static qjs_group *choice_groups(qjs_builder *b, const json_t *list, size_t n) {
  if (n < 16 || n > QG_MAX_PLACES)
    return NULL;
  qjs_group *rows = calloc(n, sizeof *rows);
  if (!rows)
    return NULL;
  for (size_t i = 0; i < n; ++i) {
    const json_t *x = qjs_follow_refs(b, json_array_get(list, i));
    if (!x || (!qjs_value_count(x) && written_types(x) != OBJECT_BIT)) {
      free(rows);
      return NULL;
    }
    rows[i].schema = x;
  }
  qjs_group_choices(b, rows, (uint32_t)n);
  return rows;
}

// 1 if no value written for one can satisfy the other, -1 on failure.
static int exclusive(qjs_builder *b, const json_t *x, const json_t *y) {
  if (qjs_value_count(x) && qjs_value_count(y))
    return qjs_disjoint(b, x, y);
  if (!(written_types(x) & accepted(y)) && !(accepted(x) & written_types(y)))
    return 1;
  if (written_types(x) != OBJECT_BIT || written_types(y) != OBJECT_BIT)
    return 0;
  const char *key;
  json_t *p;
  json_object_foreach(json_object_get(x, "properties"), key, p) {
    const json_t *a = qjs_follow_refs(b, p);
    const json_t *c = qjs_follow_refs(b, json_object_get(json_object_get(y, "properties"), key));
    if (!a || !c || !qjs_names_it(json_object_get(x, "required"), key) ||
        !qjs_names_it(json_object_get(y, "required"), key))
      continue;
    int apart = qjs_disjoint(b, a, c);
    if (apart)
      return apart;
  }
  return 0;
}

static int exclusive_choices(qjs_builder *b, const json_t *list, size_t n) {
  qjs_group *rows = choice_groups(b, list, n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = rows ? rows[i].first : 0; j < i; j = rows ? rows[j].next : j + 1) {
      const json_t *x = rows ? rows[i].schema : qjs_follow_refs(b, json_array_get(list, i));
      const json_t *y = rows ? rows[j].schema : qjs_follow_refs(b, json_array_get(list, j));
      int apart = x && y ? exclusive(b, x, y) : 0;
      if (apart > 0)
        continue;
      free(rows);
      if (apart < 0)
        return lacking(b, "out of memory");
      return lacking(b, "\"oneOf\" choices %zu and %zu can both match; give them different types "
                        "or a required property with different \"const\" values, or use \"anyOf\"",
                     j, i);
    }
  free(rows);
  return 1;
}

// A reference needs its own target rule. Keep relaxed unions on the
// ordinary path too: a branch with no spellings can widen to any value.
static size_t finite_union(const json_t *list) {
  size_t count = 0, i;
  json_t *part;
  json_array_foreach((json_t *)list, i, part) {
    size_t n = qjs_value_count(part);
    if (!n || n > QG_MAX_PLACES - count || json_object_get(part, "$ref"))
      return 0;
    count += n;
  }
  return count;
}

static uint32_t any_of(qjs_builder *b, const json_t *schema, const char *key) {
  const char *const with[] = {key, NULL};
  const json_t *list = json_object_get(schema, key);
  if (!only(b, schema, key, with))
    return QG_NONE;
  size_t n = json_array_size(list);
  if (!json_is_array(list) || !n) {
    lacking(b, "\"%s\" must be a list of schemas", key);
    return b->relax ? anything(b) : QG_NONE;
  }
  if (!b->relax && !strcmp(key, "oneOf") && !exclusive_choices(b, list, n))
    return QG_NONE;
  size_t before = enter(b, key, strlen(key));
  size_t count = !b->relax && b->depth < NESTED ? finite_union(list) : 0;
  if (count) {
    uint32_t at = choices(b, list, count);
    leave(b, before);
    return at;
  }
  uint32_t at = QG_NONE;
  for (size_t i = n; i-- && !b->failed;) {
    char index[24];
    int len = snprintf(index, sizeof index, "%zu", i);
    uint32_t rule = compile_at(b, index, (size_t)len, json_array_get(list, i));
    if (!b->failed)
      at = qg_or(b->g, qg_call(b->g, rule, QG_END), at);
  }
  // Without shared prefixes every object waits separately at the first
  // optional space, exhausting QG_MAX_PARSES before reaching its tag.
  if (!b->failed && !b->stop && n >= 256)
    qg_share_prefixes(b->g, at, b->space);
  leave(b, before);
  return b->failed ? QG_NONE : at;
}

static uint32_t body_of(qjs_builder *b, const json_t *schema) {
  static const char *const ref_only[] = {"$ref", NULL}, *const all_only[] = {"allOf", NULL};
  static const char *const plain[] = {
      "type", "properties", "required", "additionalProperties", "items", "prefixItems",
      "additionalItems", "minItems", "maxItems", "uniqueItems", "minLength", "maxLength",
      "pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
      "multipleOf", NULL};
  qg_grammar *g = b->g;
  uint32_t any = anything(b);
  if (json_is_true(schema))
    return any;
  if (!json_is_object(schema)) {
    lacking(b, json_is_false(schema) ? "the schema \"false\" allows nothing"
                                     : "a schema must be an object");
    return b->relax ? any : QG_NONE;
  }
  const json_t *v = json_object_get(schema, "$ref");
  if (v) {
    const char *ref = json_string_value(v);
    const json_t *target = ref ? resolve(b->root, ref) : NULL;
    if (!only(b, schema, "$ref", ref_only))
      return QG_NONE;
    if (b->own_document && target)
      return lacking(b, "\"$ref\" inside a schema with its own \"$id\" is not supported") ? any : QG_NONE;
    if (!target)
      return lacking(b, "\"$ref\" to \"%.80s\" is not in this schema", ref ? ref : "?") ? any : QG_NONE;
    return qg_call(g, compile(b, target), QG_END);
  }
  if (json_object_get(schema, "const"))
    return choices(b, schema, 1);
  if ((v = json_object_get(schema, "enum"))) {
    if (!json_is_array(v))
      return lacking(b, "\"enum\" must be a list") ? any : QG_NONE;
    return choices(b, schema, json_array_size(v));
  }
  if (json_object_get(schema, "anyOf"))
    return any_of(b, schema, "anyOf");
  if (json_object_get(schema, "oneOf"))
    return any_of(b, schema, "oneOf");
  if ((v = json_object_get(schema, "allOf"))) {
    if (!only(b, schema, "allOf", all_only))
      return QG_NONE;
    if (json_array_size(v) != 1)
      return lacking(b, "\"allOf\" with more than one schema is not supported") ? any : QG_NONE;
    return qg_call(g, compile_at(b, "allOf/0", 7, json_array_get(v, 0)), QG_END);
  }
  if (!only(b, schema, NULL, plain))
    return QG_NONE;
  v = json_object_get(schema, "type");
  if (json_is_string(v))
    return typed(b, schema, json_string_value(v));
  if (json_is_array(v) && json_array_size(v)) {
    uint32_t at = QG_NONE;
    for (size_t i = json_array_size(v); i-- && !b->failed;) {
      const char *type = json_string_value(json_array_get(v, i));
      // Every number an "integer" allows is a "number" too.
      at = qg_or(g, typed(b, schema, type ? type : "?"), at);
    }
    return b->failed ? QG_NONE : at;
  }
  if (v)
    return lacking(b, "\"type\" must be a type name or a list of them") ? any : QG_NONE;
  // Without a type, the constraints present say which one is meant.
  static const struct {
    const char *key, *type;
  } hints[] = {{"properties", "object"}, {"required", "object"}, {"additionalProperties", "object"},
               {"items", "array"}, {"prefixItems", "array"}, {"minItems", "array"},
               {"maxItems", "array"}, {"pattern", "string"}, {"format", "string"},
               {"minLength", "string"}, {"maxLength", "string"}, {"minimum", "number"},
               {"maximum", "number"}, {"exclusiveMinimum", "number"},
               {"exclusiveMaximum", "number"}, {"multipleOf", "number"}};
  for (size_t i = 0; i < sizeof hints / sizeof *hints; ++i)
    if (json_object_get(schema, hints[i].key))
      return typed(b, schema, hints[i].type);
  return any;
}

// One rule per schema object, so a schema may refer to itself.
static uint32_t compile(qjs_builder *b, const json_t *schema) {
  if (b->failed)
    return QG_NONE;
  uint32_t rule, start = QG_NONE;
  int added = qjs_index_rule(b, schema, &rule);
  if (added < 0) {
    lacking(b, "out of memory");
    b->failed = 1;
    return QG_NONE;
  }
  if (!added)
    return rule;
  if (b->depth == NESTED) {
    if (lacking(b, "schemas nested more than %d deep are not supported", NESTED))
      start = anything(b);
  } else {
    int own = schema != b->root && own_document(schema);
    ++b->depth;
    b->own_document += own;
    start = body_of(b, schema);
    b->own_document -= own;
    --b->depth;
  }
  qg_define(b->g, rule, start);
  return b->failed ? QG_NONE : rule;
}

static void begin(qjs_builder *b, const json_t *root, int relax, char *error, size_t error_size) {
  b->root = root;
  b->relax = relax;
  b->failed = b->depth = b->own_document = b->outermost = 0;
  b->error = error;
  b->error_size = error_size;
  qjs_clear_index(b);
  leave(b, 0);
}

uint32_t qjs_schema(qjs_builder *b, const json_t *schema, int relax, char *error,
                   size_t error_size) {
  begin(b, schema, relax, error, error_size);
  b->outermost = b->no_call;
  uint32_t rule = compile(b, schema);
  b->outermost = 0;
  return rule;
}

// The schema that says what an object's members are, or NULL when it is none.
static const json_t *object_schema(qjs_builder *b, const json_t *schema) {
  static const char *const ref_only[] = {"$ref", NULL};
  static const char *const with[] = {"type", "properties", "required", "additionalProperties",
                                     NULL};
  if (!schema || json_is_null(schema))
    return b->no_members;
  for (int hops = 0; json_object_get(schema, "$ref") && hops < 64; ++hops) {
    const char *ref = json_string_value(json_object_get(schema, "$ref"));
    if (!only(b, schema, "$ref", ref_only))
      return NULL;
    schema = ref ? resolve(b->root, ref) : NULL;
  }
  const json_t *type = json_object_get(schema, "type");
  if (!json_is_object(schema) || (type && !(json_is_string(type)
                                                ? !strcmp(json_string_value(type), "object")
                                                : qjs_names_it(type, "object"))))
    return lacking(b, "the parameters of a function must be an object schema") ? b->anything : NULL;
  return only(b, schema, NULL, with) ? schema : NULL;
}

uint32_t qjs_object(qjs_builder *b, const json_t *schema, int sorted, int relax, char *error,
                   size_t error_size) {
  begin(b, schema, relax, error, error_size);
  schema = object_schema(b, schema);
  uint32_t start = schema ? object(b, schema, sorted) : QG_NONE;
  return start == QG_NONE ? QG_NONE : qjs_rule_of(b->g, start);
}

uint32_t qjs_members(qjs_builder *b, const json_t *schema, const qjs_tags *tags, int relax,
                    uint32_t next, char *error, size_t error_size) {
  qg_grammar *g = b->g;
  members all = {0};
  begin(b, schema, relax, error, error_size);
  const json_t *given = schema;
  schema = object_schema(b, schema);
  b->unseen = schema != given; // the readers do not follow a "$ref" there
  uint32_t at = next;
  if (!schema || !read_members(b, schema, tags, 0, &all)) {
    at = QG_NONE;
  } else {
    if (all.extra != QG_NONE) {
      at = qg_loop(g);
      uint32_t value = qg_call(g, all.extra, text(b, tags->end, at));
      qg_loop_close(g, at, text(b, tags->before, undeclared(b, tags->after, &all, value)), next);
    }
    for (size_t i = all.count; i--;) {
      const member *m = &all.m[i];
      if (m->barred)
        continue;
      uint32_t one = qg_call(g, m->value, text(b, tags->end, at));
      one = qg_text(g, m->key, m->key_len, text(b, tags->after, one));
      one = text(b, tags->before, one);
      at = m->required ? one : qg_or(g, one, at);
    }
  }
  b->unseen = 0;
  free_members(&all);
  return at;
}
