// Per-document indexes used while compiling JSON Schema. Entries borrow their
// schema and enum values. A builder may compile several independent tools.
#include "json_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const json_t *value;
  uint64_t key;
} ranked;

struct qjs_known {
  const json_t *schema;
  ranked *sorted;
  uint32_t text, rule, next;
  int outermost;
};

void qjs_clear_index(qjs_builder *b) {
  for (uint32_t i = 0; i < b->seen_count; ++i)
    if (b->seen[i].sorted)
      free(b->seen[i].sorted);
  free(b->seen);
  free(b->buckets);
  b->seen = NULL;
  b->buckets = NULL;
  b->seen_cap = b->seen_count = 0;
}

// As in the grammar's frame table, take the high bits of the product.
// The low bits of schema addresses are usually the same.
static uint32_t bucket(const json_t *schema, uint32_t text, int outermost, uint32_t cap) {
  uint64_t key = (uintptr_t)schema ^ ((uint64_t)text << 32) ^ (unsigned)outermost;
  return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 32) & (cap - 1);
}

// Rule identity includes the reader of a plain tool argument and whether
// the value may be taken for a tool call. Links are one-based, zero ends a list.
static struct qjs_known *lookup(qjs_builder *b, const json_t *schema, uint32_t text, int outermost) {
  if (b->seen_cap) {
    uint32_t h = bucket(schema, text, outermost, b->seen_cap);
    uint32_t link = b->buckets[h];
    while (link) {
      struct qjs_known *p = &b->seen[link - 1];
      if (p->schema == schema && p->text == text && p->outermost == outermost)
        return p;
      link = p->next;
    }
  }
  if (b->seen_count == b->seen_cap) {
    uint32_t cap = b->seen_cap ? 2 * b->seen_cap : 32;
    if (!cap)
      return NULL;
    uint32_t *buckets = calloc(cap, sizeof *buckets);
    if (!buckets)
      return NULL;
    struct qjs_known *more = realloc(b->seen, cap * sizeof *more);
    if (!more) {
      free(buckets);
      return NULL;
    }
    for (uint32_t i = 0; i < b->seen_count; ++i) {
      uint32_t h = bucket(more[i].schema, more[i].text, more[i].outermost, cap);
      more[i].next = buckets[h];
      buckets[h] = i + 1;
    }
    free(b->buckets);
    b->seen = more;
    b->buckets = buckets;
    b->seen_cap = cap;
  }
  uint32_t h = bucket(schema, text, outermost, b->seen_cap);
  struct qjs_known *p = &b->seen[b->seen_count++];
  *p = (struct qjs_known){.schema = schema, .text = text, .outermost = outermost,
                          .rule = QG_NONE, .next = b->buckets[h]};
  b->buckets[h] = b->seen_count;
  return p;
}

int qjs_index_rule(qjs_builder *b, const json_t *schema, uint32_t *rule) {
  struct qjs_known *p = lookup(b, schema, b->text, b->outermost);
  if (!p)
    return -1;
  if (p->rule != QG_NONE) {
    *rule = p->rule;
    return 0;
  }
  // Reserve it before descending, so a recursive reference sees this rule.
  *rule = p->rule = qg_rule(b->g);
  return 1;
}

// Without rounding: neighbouring integers above 2^53 are the same double.
static int same_number(const json_t *x, const json_t *y) {
  if (json_is_real(x) == json_is_real(y))
    return json_is_real(x) ? json_real_value(x) == json_real_value(y)
                           : json_integer_value(x) == json_integer_value(y);
  double real = json_real_value(json_is_real(x) ? x : y);
  return real >= -0x1p63 && real < 0x1p63 && real == floor(real) &&
         (json_int_t)real == json_integer_value(json_is_real(x) ? y : x);
}

// Equal as JSON Schema counts it: 1 and 1.0 are the same number.
int qjs_same_value(const json_t *x, const json_t *y) {
  const char *key;
  json_t *v;
  size_t i;
  if (json_is_number(x) && json_is_number(y))
    return same_number(x, y);
  if (json_is_array(x) && json_is_array(y) && json_array_size(x) == json_array_size(y)) {
    json_array_foreach((json_t *)x, i, v)
      if (!qjs_same_value(v, json_array_get(y, i)))
        return 0;
    return 1;
  }
  if (json_is_object(x) && json_is_object(y) && json_object_size(x) == json_object_size(y)) {
    json_object_foreach((json_t *)x, key, v)
      if (!qjs_same_value(v, json_object_get(y, key)))
        return 0;
    return 1;
  }
  return json_equal(x, y);
}

// Only the order is approximate. Every tie still goes through qjs_same_value.
// Compute keys once per enum, including for nested values. A depth limit keeps
// the extra recursion bounded. Deep ties merely cost more comparisons.
static uint64_t bytes_key(const char *s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
  return h;
}

// Equal JSON Schema values always have the same key. Ties need an exact check.
static uint64_t value_key(const json_t *v, int depth) {
  if (json_is_number(v)) {
    double d = json_number_value(v);
    uint64_t bits = 0;
    if (d != 0) // +0 and -0 are the same number
      memcpy(&bits, &d, sizeof bits);
    return bits;
  }
  if (json_is_string(v))
    return bytes_key(json_string_value(v), json_string_length(v));
  uint64_t h = json_typeof(v);
  if (depth < 16) {
    size_t i;
    const char *key;
    json_t *part;
    json_array_foreach((json_t *)v, i, part)
      h = (h ^ value_key(part, depth + 1)) * 1099511628211ull;
    // Addition makes object order immaterial.
    json_object_foreach((json_t *)v, key, part)
      h += bytes_key(key, strlen(key)) ^ value_key(part, depth + 1);
  }
  return h;
}

static int by_value(const void *a, const void *b) {
  const ranked *x = a, *y = b;
  return (x->key > y->key) - (x->key < y->key);
}

// Sort a private copy once, even when several choices refer to the same
// property. Never reorder an enum in the request or in the emitted grammar.
static const ranked *sorted(qjs_builder *b, const json_t *values, size_t n) {
  struct qjs_known *p = lookup(b, values, 0, 0);
  if (!p || p->sorted)
    return p ? p->sorted : NULL;
  p->sorted = calloc(n, sizeof *p->sorted);
  if (!p->sorted)
    return NULL;
  for (size_t i = 0; i < n; ++i) {
    const json_t *v = json_array_get(values, i);
    p->sorted[i] = (ranked){v, value_key(v, 0)};
  }
  qsort(p->sorted, n, sizeof *p->sorted, by_value);
  return p->sorted;
}

// A listed value outside the branch's type is never written.
static int shared(const json_t *x, const json_t *y, const json_t *a, const json_t *c) {
  return qjs_same_value(a, c) && qjs_type_allows(x, a) && qjs_type_allows(y, c);
}

int qjs_disjoint(qjs_builder *b, const json_t *x, const json_t *y) {
  const json_t *left = json_object_get(x, "const"), *right = json_object_get(y, "const");
  const json_t *many = json_object_get(x, "enum"), *others = json_object_get(y, "enum");
  size_t n = left ? 1 : json_array_size(many), k = right ? 1 : json_array_size(others);
  if (!n || !k)
    return 0; // no fixed values to tell the choices apart
  if (n == 1 || k == 1 || (n <= 8 && k <= 8)) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < k; ++j)
        if (shared(x, y, left ? left : json_array_get(many, i),
                   right ? right : json_array_get(others, j)))
          return 0;
    return 1;
  }
  const ranked *a = sorted(b, many, n);
  const ranked *c = sorted(b, others, k);
  if (!a || !c)
    return -1;
  // Intersect sorted lists. Test every tie. For example, 1 and 1.0 are
  // equal, while 2^53 and 2^53 + 1 merely share a key.
  size_t j = 0;
  for (size_t i = 0; i < n && j < k; ++i) {
    while (j < k && c[j].key < a[i].key)
      ++j;
    for (size_t t = j; t < k && c[t].key == a[i].key; ++t)
      if (shared(x, y, a[i].value, c[t].value))
        return 0;
  }
  return 1;
}

int qjs_names_it(const json_t *list, const char *name) {
  size_t i;
  json_t *v;
  json_array_foreach((json_t *)list, i, v)
    if (json_is_string(v) && !strcmp(json_string_value(v), name))
      return (int)i + 1;
  return 0;
}

typedef struct {
  uint64_t key;
  uint32_t group, row;
} tag;

static int by_tag(const void *a, const void *b) {
  const tag *x = a, *y = b;
  if (x->group != y->group)
    return x->group < y->group ? -1 : 1;
  return (x->key > y->key) - (x->key < y->key);
}

static uint32_t group_root(qjs_group *rows, uint32_t i) {
  while (rows[i].first != i) {
    rows[i].first = rows[rows[i].first].first;
    i = rows[i].first;
  }
  return i;
}

// Overlapping alternatives must share a value of every common required
// tag. With no tag name, group by the choices' own fixed values instead.
// Keep collisions and transitive ties together for the exact check.
static int refine(qjs_builder *b, qjs_group *rows, uint32_t n, const char *name) {
  tag *tags = NULL;
  size_t count = 0, cap = 0;
  int done = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const json_t *p = rows[i].schema;
    if (name) {
      if (!qjs_names_it(json_object_get(p, "required"), name))
        goto out;
      p = qjs_follow_refs(b, json_object_get(json_object_get(p, "properties"), name));
    }
    size_t k = qjs_value_count(p);
    const json_t *v = json_object_get(p, "const"), *values = json_object_get(p, "enum");
    if (!k || k > QG_MAX_PLACES - count)
      goto out;
    if (count + k > cap) {
      if (!cap)
        cap = n;
      while (cap < count + k)
        cap *= 2;
      tag *more = realloc(tags, cap * sizeof *more);
      if (!more)
        goto out;
      tags = more;
    }
    for (size_t j = 0; j < k; ++j) {
      const json_t *value = v ? v : json_array_get(values, j);
      if (qjs_type_allows(p, value))
        tags[count++] = (tag){value_key(value, 0), rows[i].first, i};
    }
  }
  qsort(tags, count, sizeof *tags, by_tag);
  for (uint32_t i = 0; i < n; ++i)
    rows[i].first = i;
  done = 1;
  for (size_t j = 1; j < count; ++j) {
    if (by_tag(tags + j - 1, tags + j))
      continue;
    uint32_t a = group_root(rows, tags[j - 1].row), c = group_root(rows, tags[j].row);
    if (a != c) {
      rows[a > c ? a : c].first = a < c ? a : c;
      done = 0;
    }
  }
  for (uint32_t i = 0; i < n; ++i)
    rows[i].first = group_root(rows, i);
out:
  free(tags);
  return done;
}

void qjs_group_choices(qjs_builder *b, qjs_group *rows, uint32_t n) {
  if (qjs_value_count(rows[0].schema)) {
    refine(b, rows, n, NULL);
  } else {
    json_t *props = json_object_get(rows[0].schema, "properties");
    int tried = 0; // bound the number of sorts even for very wide schemas
    for (void *it = json_object_iter(props); it; it = json_object_iter_next(props, it))
      if (++tried > 8 || refine(b, rows, n, json_object_iter_key(it)))
        break;
  }
  // Visit earlier candidates in the same order as the pairwise check.
  for (uint32_t i = 0; i < n; ++i)
    rows[i].next = n;
  for (uint32_t i = n; i--;) {
    uint32_t first = rows[i].first;
    if (first != i) {
      rows[i].next = rows[first].next;
      rows[first].next = i;
    }
  }
}
