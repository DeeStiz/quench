#include "grammar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OP_END, OP_BYTE, OP_SET, OP_SWITCH, OP_TOKEN, OP_OTHER, OP_OR, OP_LOOP, OP_CALL };
#define UNDEFINED (QG_NONE - 1) // a rule with no qg_define yet

typedef struct {
  uint32_t a, b;
  uint8_t op;
} place;

typedef struct {
  uint32_t bits[8];
} byte_set;

typedef struct {
  uint8_t of[256];
} byte_classes;

typedef struct {
  uint32_t classes, next[QG_CLASSES];
} byte_switch;

typedef struct {
  uint32_t count, ids[QG_EXCEPT];
} id_list;

typedef struct {
  uint32_t at, space;
} choice_site;

struct qg_grammar {
  place *places;
  byte_set *sets;
  byte_classes *classes;
  byte_switch *switches;
  id_list *lists;
  choice_site *choices;
  uint32_t choice_count, choice_cap;
  uint32_t *rules; // each rule's first place; QG_NONE matches nothing
  uint32_t place_count, place_cap, set_count, set_cap, switch_count, switch_cap;
  uint32_t class_count, class_cap, list_count, list_cap;
  uint32_t rule_count, rule_cap, root;
  int failed, too_large;
};

// ---- Building ----------------------------------------------------------------

static int grow(void **items, uint32_t *capacity, uint32_t count, size_t size) {
  if (count < *capacity)
    return 0;
  uint32_t want = *capacity ? *capacity * 2 : 64;
  void *more = realloc(*items, want * size);
  if (!more)
    return -1;
  *items = more;
  *capacity = want;
  return 0;
}

static uint32_t add(qg_grammar *g, uint8_t op, uint32_t a, uint32_t b) {
  if (g->failed)
    return QG_END;
  if (g->place_count >= QG_MAX_PLACES) {
    g->failed = g->too_large = 1;
    return QG_END;
  }
  if (grow((void **)&g->places, &g->place_cap, g->place_count, sizeof *g->places)) {
    g->failed = 1;
    return QG_END;
  }
  g->places[g->place_count] = (place){a, b, op};
  return g->place_count++;
}

qg_grammar *qg_new(void) {
  qg_grammar *g = calloc(1, sizeof *g);
  if (!g)
    return NULL;
  g->root = QG_NONE;
  add(g, OP_END, 0, 0);
  if (g->failed) {
    qg_free(g);
    return NULL;
  }
  return g;
}

void qg_free(qg_grammar *g) {
  if (!g)
    return;
  free(g->places);
  free(g->sets);
  free(g->classes);
  free(g->switches);
  free(g->lists);
  free(g->choices);
  free(g->rules);
  free(g);
}

uint32_t qg_places(const qg_grammar *g) { return g->failed ? QG_MAX_PLACES : g->place_count; }

uint32_t qg_text(qg_grammar *g, const char *s, size_t n, uint32_t next) {
  while (n && next != QG_NONE)
    next = add(g, OP_BYTE, (uint8_t)s[--n], next);
  return next;
}

uint32_t qg_bytes(qg_grammar *g, const uint8_t (*ranges)[2], size_t count, uint32_t next) {
  if (next == QG_NONE)
    return QG_NONE;
  if (count == 1 && ranges[0][0] == ranges[0][1])
    return add(g, OP_BYTE, ranges[0][0], next);
  byte_set set = {0};
  for (size_t i = 0; i < count; ++i)
    for (unsigned c = ranges[i][0]; c <= ranges[i][1]; ++c)
      set.bits[c >> 5] |= 1u << (c & 31);
  uint32_t at = 0;
  while (at < g->set_count && memcmp(&g->sets[at], &set, sizeof set))
    ++at;
  if (at == g->set_count) {
    if (g->failed || grow((void **)&g->sets, &g->set_cap, g->set_count, sizeof *g->sets)) {
      g->failed = 1;
      return QG_END;
    }
    g->sets[g->set_count++] = set;
  }
  return add(g, OP_SET, at, next);
}

uint32_t qg_switch(qg_grammar *g, const uint8_t classes[256], const uint32_t next[QG_CLASSES]) {
  uint32_t at = 0;
  while (at < g->class_count && memcmp(&g->classes[at], classes, 256))
    ++at;
  if (g->failed ||
      grow((void **)&g->classes, &g->class_cap, at, sizeof *g->classes) ||
      grow((void **)&g->switches, &g->switch_cap, g->switch_count, sizeof *g->switches)) {
    g->failed = 1;
    return QG_END;
  }
  if (at == g->class_count)
    memcpy(&g->classes[g->class_count++], classes, 256);
  byte_switch *s = &g->switches[g->switch_count];
  s->classes = at;
  memcpy(s->next, next, sizeof s->next);
  return add(g, OP_SWITCH, g->switch_count++, 0);
}

uint32_t qg_token(qg_grammar *g, uint32_t id, uint32_t next) {
  return next == QG_NONE ? QG_NONE : add(g, OP_TOKEN, id, next);
}

uint32_t qg_free_tokens(qg_grammar *g, const uint32_t *except, size_t count, uint32_t next) {
  if (g->failed || count > QG_EXCEPT ||
      grow((void **)&g->lists, &g->list_cap, g->list_count, sizeof *g->lists)) {
    g->failed = 1;
    return QG_END;
  }
  id_list *list = &g->lists[g->list_count];
  list->count = (uint32_t)count;
  for (size_t i = 0; i < count; ++i)
    list->ids[i] = except[i];
  uint32_t more = qg_loop(g);
  qg_loop_close(g, more, add(g, OP_OTHER, g->list_count++, more), next);
  return more;
}

uint32_t qg_or(qg_grammar *g, uint32_t a, uint32_t b) {
  return a == QG_NONE ? b : b == QG_NONE ? a : add(g, OP_OR, a, b);
}

uint32_t qg_loop(qg_grammar *g) { return add(g, OP_LOOP, QG_NONE, QG_NONE); }

void qg_loop_close(qg_grammar *g, uint32_t loop, uint32_t body, uint32_t next) {
  if (g->failed)
    return;
  g->places[loop].a = body;
  g->places[loop].b = next;
}

uint32_t qg_rule(qg_grammar *g) {
  if (g->failed || grow((void **)&g->rules, &g->rule_cap, g->rule_count, sizeof *g->rules)) {
    g->failed = 1;
    return 0;
  }
  g->rules[g->rule_count] = UNDEFINED;
  return g->rule_count++;
}

void qg_define(qg_grammar *g, uint32_t rule, uint32_t start) {
  if (!g->failed)
    g->rules[rule] = start;
}

uint32_t qg_call(qg_grammar *g, uint32_t rule, uint32_t next) {
  return next == QG_NONE || rule == QG_NONE ? QG_NONE : add(g, OP_CALL, rule, next);
}

static int by_text(const void *a, const void *b) {
  const qg_word *x = a, *y = b;
  int order = memcmp(x->text, y->text, x->len < y->len ? x->len : y->len);
  return order ? order : (x->len > y->len) - (x->len < y->len);
}

// words[0..count) are sorted and agree on their first depth bytes.
static uint32_t word_tree(qg_grammar *g, const qg_word *words, size_t count, size_t depth,
                          uint32_t space) {
  const char *text = words->text;
  const qg_word *last = &words[count - 1];
  size_t end = depth;
  while (end < words->len && end < last->len && text[end] == last->text[end])
    ++end;
  uint32_t start = QG_NONE;
  while (count && words->len == end) {
    start = qg_or(g, start, words->next);
    ++words, --count;
  }
  while (count && !g->failed) {
    size_t same = 1;
    while (same < count && words[same].text[end] == words->text[end])
      ++same;
    start = qg_or(g, start, word_tree(g, words, same, end, space));
    words += same;
    count -= same;
  }
  if (space == QG_NONE)
    return qg_text(g, text + depth, end - depth, start);
  while (end > depth) {
    --end;
    start = text[end] ? qg_text(g, text + end, 1, start) : qg_call(g, space, start);
  }
  return start;
}

uint32_t qg_words(qg_grammar *g, qg_word *words, size_t count) {
  if (!count)
    return QG_NONE;
  qsort(words, count, sizeof *words, by_text);
  return word_tree(g, words, count, 0, QG_NONE);
}

// Collect the deterministic beginnings of a large choice. Inline complete
// literal calls only. Leave every other rule (including recursive calls)
// as a continuation of the prefix, just as the grammar was built.
enum { PREFIX = 512, SPLITS = 32 };

typedef struct {
  qg_word *words;
  uint32_t count, capacity, room, space;
  char text[PREFIX];
} prefixes;

static void discard_prefixes(prefixes *p, uint32_t to) {
  while (p->count > to) {
    qg_word *w = &p->words[--p->count];
    p->room += (uint32_t)w->len + 1;
    free((char *)w->text);
  }
}

static int save_prefix(prefixes *p, size_t len, uint32_t next) {
  // At most one place per byte and one OR per word, even without sharing.
  if (len + 1 > p->room ||
      grow((void **)&p->words, &p->capacity, p->count, sizeof *p->words))
    return 0;
  char *s = malloc(len);
  if (!s)
    return 0;
  memcpy(s, p->text, len);
  p->words[p->count++] = (qg_word){s, len, next};
  p->room -= (uint32_t)len + 1;
  return 1;
}

// A short list of literal spellings (e.g. an enum). Stop at the return,
// so a string of such calls never expands into their Cartesian product.
static int spellings(const qg_grammar *g, prefixes *p, uint32_t at, size_t len, uint32_t next,
                     int *splits) {
  while (at < g->place_count && len < PREFIX) {
    const place *q = g->places + at;
    if (q->op == OP_END)
      return save_prefix(p, len, next);
    if (q->op == OP_OR && --*splits >= 0)
      return spellings(g, p, q->a, len, next, splits) &&
             spellings(g, p, q->b, len, next, splits);
    if (q->op != OP_BYTE || !q->a)
      break;
    p->text[len++] = (char)q->a;
    at = q->b;
  }
  return 0;
}

// A reference can be a chain of tail calls. Leave unresolved rules and
// cycles to the ordinary builder and its checks.
static uint32_t rule_start(const qg_grammar *g, uint32_t rule) {
  uint32_t at = g->rules[rule];
  for (int hops = 0; hops < 64 && at < g->place_count; ++hops) {
    const place *q = g->places + at;
    if (q->op != OP_CALL || q->b != QG_END)
      break;
    at = g->rules[q->a];
  }
  return at;
}

static int collect_prefix(const qg_grammar *g, prefixes *p, uint32_t at) {
  size_t len = 0;
  while (at < g->place_count && len < PREFIX) {
    const place *q = g->places + at;
    if (q->op == OP_BYTE && q->a) {
      p->text[len++] = (char)q->a;
    } else if (q->op == OP_CALL && q->a == p->space) {
      p->text[len++] = 0; // a literal zero ends the scan instead
    } else if (q->op == OP_CALL && len) {
      uint32_t value = rule_start(g, q->a);
      size_t end = len;
      while (value < g->place_count && end < PREFIX &&
             g->places[value].op == OP_BYTE && g->places[value].a) {
        p->text[end++] = (char)g->places[value].a;
        value = g->places[value].b;
      }
      if (value != QG_END) {
        if (value < g->place_count && g->places[value].op == OP_OR) {
          uint32_t before = p->count;
          int splits = SPLITS;
          if (spellings(g, p, value, end, q->b, &splits))
            return 1;
          discard_prefixes(p, before);
        }
        break;
      }
      len = end;
    } else {
      break;
    }
    at = q->b;
  }
  return len && save_prefix(p, len, at);
}

// Wait until the entire grammar fits. Sharing a prefix is optional and
// must never consume a later rule's share of the place budget.
void qg_share_prefixes(qg_grammar *g, uint32_t choice, uint32_t space) {
  if (g->failed || choice >= g->place_count || g->places[choice].op != OP_OR ||
      grow((void **)&g->choices, &g->choice_cap, g->choice_count, sizeof *g->choices))
    return;
  g->choices[g->choice_count++] = (choice_site){choice, space};
}

static void share_prefixes(qg_grammar *g, choice_site site) {
  prefixes p = {.room = QG_MAX_PLACES - g->place_count, .space = site.space};
  uint32_t at = site.at;
  while (at < g->place_count) {
    const place *q = g->places + at;
    uint32_t part = q->op == OP_OR ? q->a : at;
    if (part >= g->place_count)
      break;
    const place *call = g->places + part;
    if (call->op != OP_CALL || call->b != QG_END || !collect_prefix(g, &p, rule_start(g, call->a)))
      break;
    if (q->op != OP_OR) {
      qsort(p.words, p.count, sizeof *p.words, by_text);
      uint32_t tree = word_tree(g, p.words, p.count, 0, site.space);
      if (!g->failed && tree != QG_NONE)
        g->places[site.at] = g->places[tree];
      break;
    }
    at = q->b;
  }
  discard_prefixes(&p, 0);
  free(p.words);
}

// ---- Checks ------------------------------------------------------------------

// Marks the places from which a rule can return: by any input, or with
// reading 0 only those that need none. Works backwards from QG_END, so a long
// chain of rules costs no more than a short one.
static int mark_ends(const qg_grammar *g, int reading, uint8_t *ends) {
  uint32_t n = g->place_count, edges = 0, count = 0;
  uint32_t *first = calloc((size_t)n + 1, sizeof *first); // into from
  uint32_t *from = NULL, *work = malloc((size_t)n * sizeof *work);
  // Callers of each rule wait for the rule's first place.
  int ok = first && work;
  for (int pass = 0; ok && pass < 2; ++pass) {
    for (uint32_t i = 1; i < n; ++i) {
      const place *p = &g->places[i];
      uint32_t to[QG_CLASSES], k = 0;
      if (p->op == OP_OR || p->op == OP_LOOP) {
        to[k++] = p->a;
        to[k++] = p->b;
      } else if (p->op == OP_CALL) {
        to[k++] = g->rules[p->a];
        to[k++] = p->b;
      } else if (reading && p->op == OP_SWITCH) {
        for (; k < QG_CLASSES; ++k)
          to[k] = g->switches[p->a].next[k];
      } else if (reading) {
        to[k++] = p->b;
      }
      while (k--) {
        if (to[k] == QG_NONE)
          continue;
        if (pass)
          from[--first[to[k]]] = i;
        else
          ++first[to[k]], ++edges;
      }
    }
    if (!pass) {
      for (uint32_t i = 1; i <= n; ++i)
        first[i] += first[i - 1];
      from = malloc(((size_t)edges + 1) * sizeof *from);
      ok = from != NULL;
    }
  }
  if (ok) {
    ends[QG_END] = 1;
    work[count++] = QG_END;
  }
  while (count) {
    uint32_t to = work[--count];
    for (uint32_t e = first[to]; e < first[to + 1]; ++e) {
      const place *p = &g->places[from[e]];
      uint32_t start = p->op == OP_CALL ? g->rules[p->a] : QG_END;
      if (ends[from[e]] || start == QG_NONE ||
          (p->op == OP_CALL && !(ends[start] && ends[p->b])))
        continue;
      ends[from[e]] = 1;
      work[count++] = from[e];
    }
  }
  free(first);
  free(from);
  free(work);
  return ok ? 0 : -1;
}

// Adds the rules that a rule may call before it reads anything.
typedef struct {
  const qg_grammar *g;
  const uint8_t *empty; // places from which a rule returns without reading
  uint32_t *seen;       // per place: the last rule that reached it, plus one
  uint32_t *work;
  uint32_t *calls;
  uint32_t call_count, call_cap;
} visitor;

static int first_calls(visitor *v, uint32_t rule) {
  uint32_t n = 0, start = v->g->rules[rule];
  if (start == QG_NONE)
    return 0;
  v->work[n++] = start;
  v->seen[start] = rule + 1;
  while (n) {
    const place *p = &v->g->places[v->work[--n]];
    uint32_t next[2] = {QG_NONE, QG_NONE};
    if (p->op == OP_OR || p->op == OP_LOOP) {
      next[0] = p->a;
      next[1] = p->b;
    } else if (p->op == OP_CALL) {
      if (grow((void **)&v->calls, &v->call_cap, v->call_count, sizeof *v->calls))
        return -1;
      v->calls[v->call_count++] = p->a;
      if (v->g->rules[p->a] != QG_NONE && v->empty[v->g->rules[p->a]])
        next[0] = p->b;
    }
    for (int i = 0; i < 2; ++i)
      if (next[i] != QG_NONE && v->seen[next[i]] != rule + 1) {
        v->seen[next[i]] = rule + 1;
        v->work[n++] = next[i];
      }
  }
  return 0;
}

// Whether a rule reaches itself through the first calls of other rules.
// first[i] to first[i + 1] are rule i's entries in calls.
static int circular(const uint32_t *first, const uint32_t *calls, uint32_t rules,
                    uint8_t *color, uint32_t *path, uint32_t *next) {
  for (uint32_t start = 0; start < rules; ++start) {
    uint32_t n = 0;
    if (color[start])
      continue;
    color[start] = 1;
    path[n] = start;
    next[n++] = first[start];
    while (n) {
      uint32_t rule = path[n - 1];
      if (next[n - 1] == first[rule + 1]) {
        color[rule] = 2;
        --n;
        continue;
      }
      uint32_t to = calls[next[n - 1]++];
      if (color[to] == 1)
        return 1;
      if (!color[to]) {
        color[to] = 1;
        path[n] = to;
        next[n++] = first[to];
      }
    }
  }
  return 0;
}

// Removes the choices that can never be completed, such as a list whose items
// must contain another such list, so that a run cannot enter one.
static void prune(qg_grammar *g, const uint8_t *ends) {
  for (uint32_t i = 1; i < g->place_count; ++i) {
    place *p = &g->places[i];
    if (p->op == OP_OR || p->op == OP_LOOP) {
      if (p->a != QG_NONE && !ends[p->a])
        p->a = QG_NONE;
      if (p->b != QG_NONE && !ends[p->b])
        p->b = QG_NONE;
    } else if (p->op == OP_SWITCH) {
      for (int k = 0; k < QG_CLASSES; ++k) {
        uint32_t *to = &g->switches[p->a].next[k];
        if (*to != QG_NONE && !ends[*to])
          *to = QG_NONE;
      }
    }
  }
}

int qg_finish(qg_grammar *g, uint32_t root, char *error, size_t size) {
  const char *why = NULL;
  uint32_t n = g->rule_count;
  visitor v = {.g = g};
  uint32_t *first = NULL, *path = NULL, *next = NULL;
  uint8_t *color = NULL, *ends = NULL, *empty = NULL;
  for (uint32_t i = 0; !g->failed && i < g->choice_count; ++i)
    share_prefixes(g, g->choices[i]);
  g->choice_count = 0;
  if (g->failed) {
    why = g->too_large ? "it is too large" : "out of memory";
    goto done;
  }
  for (uint32_t i = 0; i < n; ++i)
    if (g->rules[i] == UNDEFINED) {
      why = "it uses an undefined rule";
      goto done;
    }
  empty = calloc(g->place_count, 1);
  ends = calloc(g->place_count, 1);
  v.empty = empty;
  v.seen = calloc(g->place_count, sizeof *v.seen);
  v.work = malloc(((size_t)g->place_count + 1) * sizeof *v.work);
  color = calloc((size_t)n + 1, 1);
  first = calloc((size_t)n + 1, sizeof *first);
  path = malloc(((size_t)n + 1) * sizeof *path);
  next = malloc(((size_t)n + 1) * sizeof *next);
  int ok = empty && ends && v.seen && v.work && color && first && path && next &&
           !mark_ends(g, 0, empty) && !mark_ends(g, 1, ends);
  for (uint32_t i = 0; ok && i < n; ++i) {
    first[i] = v.call_count;
    ok = !first_calls(&v, i);
  }
  if (!ok) {
    why = "out of memory";
    goto done;
  }
  first[n] = v.call_count;
  if (circular(first, v.calls, n, color, path, next))
    why = "it refers to itself without reading anything";
  else if (g->rules[root] == QG_NONE || !ends[g->rules[root]])
    why = "nothing can match it";
  prune(g, ends);
  g->root = root;
done:
  free(empty);
  free(ends);
  free(v.seen);
  free(v.work);
  free(v.calls);
  free(color);
  free(first);
  free(path);
  free(next);
  if (why && error && size)
    snprintf(error, size, "%s", why);
  return why ? -1 : 0;
}

// ---- Running -----------------------------------------------------------------

typedef struct {
  uint32_t parent, back, depth;
} frame;

typedef struct {
  uint32_t place, stack, step;
} visit;

struct qg_run {
  const qg_grammar *g;
  frame *frames; // frames[0] is the empty stack; equal stacks share one entry
  uint32_t *table;
  uint32_t count, capacity, mask;
  uint32_t *work; // pairs of place and stack still to follow
  uint32_t work_capacity;
  visit *visits; // the parses this step has reached, by hash
  uint32_t visit_mask, visit_count, step;
  int failed;
  // Reused by qg_accept and qg_mask, one state per byte of a token.
  qg_state *levels;
  uint32_t level_count;
};

void qg_state_free(qg_state *s) {
  free(s->threads);
  *s = (qg_state){0};
}

int qg_state_copy(qg_state *to, const qg_state *from) {
  if (to->capacity < from->count) {
    qg_thread *more = realloc(to->threads, from->count * sizeof *more);
    if (!more)
      return -1;
    to->threads = more;
    to->capacity = from->count;
  }
  if (from->count)
    memcpy(to->threads, from->threads, from->count * sizeof *to->threads);
  to->count = from->count;
  return 0;
}

qg_run *qg_run_new(const qg_grammar *g) {
  qg_run *r = calloc(1, sizeof *r);
  if (!r)
    return NULL;
  r->g = g;
  r->capacity = 256;
  r->mask = 1023;
  r->count = 1;
  r->work_capacity = 256;
  r->frames = calloc(r->capacity, sizeof *r->frames);
  r->table = calloc(r->mask + 1, sizeof *r->table);
  r->work = malloc(r->work_capacity * sizeof *r->work);
  r->visit_mask = 255;
  r->visits = calloc(r->visit_mask + 1, sizeof *r->visits);
  if (!r->frames || !r->table || !r->work || !r->visits) {
    qg_run_free(r);
    return NULL;
  }
  return r;
}

void qg_run_free(qg_run *r) {
  if (!r)
    return;
  for (uint32_t i = 0; i < r->level_count; ++i)
    qg_state_free(&r->levels[i]);
  free(r->levels);
  free(r->frames);
  free(r->table);
  free(r->work);
  free(r->visits);
  free(r);
}

int qg_failed(const qg_run *r) { return r->failed; }

static uint32_t frame_hash(uint32_t parent, uint32_t back) {
  uint64_t h = ((uint64_t)parent << 32 | back) * 0x9E3779B97F4A7C15ull;
  return (uint32_t)(h >> 32);
}

// The stack parent + back, or QG_NONE when it is too deep or memory runs out.
static uint32_t push(qg_run *r, uint32_t parent, uint32_t back) {
  uint32_t depth = r->frames[parent].depth + 1;
  if (depth > QG_MAX_DEPTH)
    return QG_NONE;
  uint32_t h = frame_hash(parent, back) & r->mask;
  for (; r->table[h]; h = (h + 1) & r->mask) {
    const frame *f = &r->frames[r->table[h]];
    if (f->parent == parent && f->back == back)
      return r->table[h];
  }
  if (r->count == r->capacity) {
    frame *more = realloc(r->frames, (size_t)r->capacity * 2 * sizeof *more);
    uint32_t *table = calloc((size_t)(r->mask + 1) * 2, sizeof *table);
    if (more)
      r->frames = more;
    if (!more || !table) {
      free(table);
      r->failed = 1;
      return QG_NONE;
    }
    r->capacity *= 2;
    r->mask = r->mask * 2 + 1;
    free(r->table);
    r->table = table;
    for (uint32_t i = 1; i < r->count; ++i) {
      h = frame_hash(more[i].parent, more[i].back) & r->mask;
      while (table[h])
        h = (h + 1) & r->mask;
      table[h] = i;
    }
    h = frame_hash(parent, back) & r->mask;
    while (r->table[h])
      h = (h + 1) & r->mask;
  }
  r->frames[r->count] = (frame){parent, back, depth};
  r->table[h] = r->count;
  return r->count++;
}

static void new_step(qg_run *r) {
  r->visit_count = 0;
  if (!++r->step) { // wrapped: forget the marks of old steps
    memset(r->visits, 0, ((size_t)r->visit_mask + 1) * sizeof *r->visits);
    r->step = 1;
  }
}

// 1 the first time a step reaches a parse. Repeats of something empty and
// choices that lead to the same place therefore cost nothing extra.
static int reach(qg_run *r, uint32_t at, uint32_t stack) {
  uint32_t h = frame_hash(at, stack) & r->visit_mask;
  for (; r->visits[h].step == r->step; h = (h + 1) & r->visit_mask)
    if (r->visits[h].place == at && r->visits[h].stack == stack)
      return 0;
  r->visits[h] = (visit){at, stack, r->step};
  if (++r->visit_count * 2 <= r->visit_mask)
    return 1;
  uint32_t mask = r->visit_mask * 2 + 1;
  visit *more = calloc((size_t)mask + 1, sizeof *more);
  if (!more) {
    r->failed = 1;
    return 0;
  }
  for (uint32_t i = 0; i <= r->visit_mask; ++i) {
    if (r->visits[i].step != r->step)
      continue;
    h = frame_hash(r->visits[i].place, r->visits[i].stack) & mask;
    while (more[h].step)
      h = (h + 1) & mask;
    more[h] = r->visits[i];
  }
  free(r->visits);
  r->visits = more;
  r->visit_mask = mask;
  return 1;
}

static void keep(qg_run *r, qg_state *s, uint32_t at, uint32_t stack) {
  if (s->count == QG_MAX_PARSES)
    return;
  if (s->count == s->capacity) {
    uint32_t want = s->capacity ? s->capacity * 2 : 16;
    qg_thread *more = realloc(s->threads, want * sizeof *more);
    if (!more) {
      r->failed = 1;
      return;
    }
    s->threads = more;
    s->capacity = want;
  }
  s->threads[s->count++] = (qg_thread){at, stack};
}

// Follows choices, calls and returns from a place until each parse waits for
// input or is complete, and adds those parses to s.
static void follow(qg_run *r, qg_state *s, uint32_t at, uint32_t stack) {
  const place *places = r->g->places;
  uint32_t n = 0;
  for (;;) {
    const place *p = &places[at];
    if (p->op == OP_END && stack) {
      at = r->frames[stack].back;
      stack = r->frames[stack].parent;
      continue;
    }
    uint32_t next = QG_NONE;
    if (reach(r, at, stack)) {
      if (p->op == OP_OR || p->op == OP_LOOP) {
        next = p->a == QG_NONE ? p->b : p->a;
        if (p->a != QG_NONE && p->b != QG_NONE) {
          if (n + 2 > r->work_capacity) {
            uint32_t *more = realloc(r->work, (size_t)r->work_capacity * 2 * sizeof *more);
            if (!more) {
              r->failed = 1;
              return;
            }
            r->work = more;
            r->work_capacity *= 2;
          }
          r->work[n++] = p->b;
          r->work[n++] = stack;
        }
      } else if (p->op == OP_CALL) {
        // A call in last position needs no frame, so lists of any length run
        // at a constant depth.
        uint32_t into = p->b == QG_END ? stack : push(r, stack, p->b);
        if (into != QG_NONE) {
          stack = into;
          next = r->g->rules[p->a];
        }
      } else {
        keep(r, s, at, stack);
      }
    }
    if (next == QG_NONE) {
      if (!n)
        return;
      stack = r->work[--n];
      next = r->work[--n];
    }
    at = next;
  }
}

void qg_start(qg_run *r, qg_state *s) {
  s->count = 0;
  new_step(r);
  follow(r, s, r->g->rules[r->g->root], 0);
}

int qg_step(qg_run *r, const qg_state *from, uint8_t byte, qg_state *to) {
  const qg_grammar *g = r->g;
  to->count = 0;
  new_step(r);
  for (uint32_t i = 0; i < from->count; ++i) {
    qg_thread t = from->threads[i];
    const place *p = &g->places[t.place];
    uint32_t next = QG_NONE;
    if (p->op == OP_BYTE) {
      if (p->a == byte)
        next = p->b;
    } else if (p->op == OP_SET) {
      if (g->sets[p->a].bits[byte >> 5] >> (byte & 31) & 1u)
        next = p->b;
    } else if (p->op == OP_SWITCH) {
      const byte_switch *w = &g->switches[p->a];
      next = w->next[g->classes[w->classes].of[byte]];
    }
    if (next != QG_NONE)
      follow(r, to, next, t.stack);
  }
  return to->count != 0;
}

static int excluded(const qg_grammar *g, uint32_t list, uint32_t id) {
  for (uint32_t i = 0; i < g->lists[list].count; ++i)
    if (g->lists[list].ids[i] == id)
      return 1;
  return 0;
}

// Adds the parses after one whole token to those of the current step in to.
static int whole_token(qg_run *r, const qg_state *from, uint32_t id, qg_state *to) {
  for (uint32_t i = 0; i < from->count; ++i) {
    const place *p = &r->g->places[from->threads[i].place];
    if ((p->op == OP_TOKEN && p->a == id) ||
        (p->op == OP_OTHER && !excluded(r->g, p->a, id)))
      follow(r, to, p->b, from->threads[i].stack);
  }
  return to->count != 0;
}

int qg_step_token(qg_run *r, const qg_state *from, uint32_t id, qg_state *to) {
  to->count = 0;
  new_step(r);
  return whole_token(r, from, id, to);
}

int qg_complete(const qg_state *s) {
  for (uint32_t i = 0; i < s->count; ++i)
    if (s->threads[i].place == QG_END)
      return 1;
  return 0;
}

// ---- Masks -------------------------------------------------------------------

typedef struct {
  const uint8_t *bytes;
  uint32_t len, id;
} entry;

// Sorted tokens sharing a rejected prefix form a contiguous range. Jump
// to the first shorter common prefix, stopping early on very long runs.
// len fits because qg_vocab_new limits a token to UINT16_MAX bytes.
typedef struct {
  uint16_t len, skip;
} prefix;

struct qg_vocab {
  entry *sorted;   // ordinary tokens by bytes
  prefix *shared;  // common bytes with the previous token and the run to skip
  entry *by_id;
  uint8_t *special; // one bit per ID
  uint32_t count, vocab, longest;
};

static int by_bytes(const void *a, const void *b) {
  const entry *x = a, *y = b;
  int order = memcmp(x->bytes, y->bytes, x->len < y->len ? x->len : y->len);
  return order ? order : (x->len > y->len) - (x->len < y->len);
}

qg_vocab *qg_vocab_new(uint32_t count, qg_token_bytes bytes, void *context) {
  qg_vocab *v = calloc(1, sizeof *v);
  if (!v)
    return NULL;
  v->vocab = count;
  size_t slots = count ? count : 1;
  v->sorted = malloc(slots * sizeof *v->sorted);
  v->shared = calloc(slots, sizeof *v->shared);
  v->by_id = calloc(slots, sizeof *v->by_id);
  v->special = calloc(slots / 8 + 1, 1);
  if (!v->sorted || !v->shared || !v->by_id || !v->special) {
    qg_vocab_free(v);
    return NULL;
  }
  for (uint32_t id = 0; id < count; ++id) {
    size_t len = 0;
    int special = 0;
    const uint8_t *b = bytes(context, id, &len, &special);
    if (special)
      v->special[id >> 3] |= (uint8_t)(1u << (id & 7));
    if (!b || !len || len > UINT16_MAX || special)
      continue;
    entry e = {b, (uint32_t)len, id};
    v->by_id[id] = v->sorted[v->count++] = e;
    if (e.len > v->longest)
      v->longest = e.len;
  }
  qsort(v->sorted, v->count, sizeof *v->sorted, by_bytes);
  for (uint32_t i = 1; i < v->count; ++i) {
    const entry *a = &v->sorted[i - 1], *b = &v->sorted[i];
    uint32_t n = a->len < b->len ? a->len : b->len, k = 0;
    while (k < n && a->bytes[k] == b->bytes[k])
      ++k;
    v->shared[i].len = (uint16_t)k;
  }
  // A run at least this deep can be crossed in a single step. Process
  // right to left so the next entry already knows how far that is.
  for (uint32_t i = v->count; i > 1;) {
    --i;
    uint32_t j = i + 1;
    while (j < v->count && j - i < UINT16_MAX && v->shared[j].len >= v->shared[i].len)
      j += v->shared[j].skip;
    v->shared[i].skip = (uint16_t)(j - i > UINT16_MAX ? UINT16_MAX : j - i);
  }
  return v;
}

void qg_vocab_free(qg_vocab *v) {
  if (!v)
    return;
  free(v->sorted);
  free(v->shared);
  free(v->by_id);
  free(v->special);
  free(v);
}

int qg_vocab_special(const qg_vocab *v, uint32_t id) {
  return id < v->vocab && (v->special[id >> 3] >> (id & 7) & 1);
}

uint32_t qg_vocab_ids(const qg_vocab *v) { return v->vocab; }

static qg_state *levels(qg_run *r, uint32_t want) {
  if (want > r->level_count) {
    qg_state *more = realloc(r->levels, want * sizeof *more);
    if (!more) {
      r->failed = 1;
      return NULL;
    }
    memset(more + r->level_count, 0, (want - r->level_count) * sizeof *more);
    r->levels = more;
    r->level_count = want;
  }
  return r->levels;
}

int qg_accept(qg_run *r, const qg_vocab *v, const qg_state *from, uint32_t id, qg_state *to) {
  to->count = 0;
  if (id >= v->vocab || !levels(r, 2))
    return 0;
  const entry *e = &v->by_id[id]; // no bytes when it is special
  uint32_t i = 0;
  for (; i < e->len; ++i) {
    qg_state *into = i + 1 == e->len ? to : &r->levels[i & 1];
    if (!qg_step(r, i ? &r->levels[(i - 1) & 1] : from, e->bytes[i], into))
      break;
  }
  if (!i || i < e->len) { // to holds nothing of this step yet
    to->count = 0;
    new_step(r);
  }
  return whole_token(r, from, id, to) && !r->failed;
}

uint32_t qg_mask(qg_run *r, const qg_vocab *v, const qg_state *s, uint32_t *allowed) {
  const size_t words = ((size_t)v->vocab + 31) / 32;
  memset(allowed, 0, words * sizeof *allowed);
  int bytes = 0; // whether text can match at all
  for (uint32_t i = 0; i < s->count; ++i) {
    const place *p = &r->g->places[s->threads[i].place];
    if (p->op == OP_TOKEN && p->a < v->vocab) {
      allowed[p->a >> 5] |= 1u << (p->a & 31);
    } else if (p->op == OP_OTHER) {
      const id_list *l = &r->g->lists[p->a];
      uint32_t had[QG_EXCEPT] = {0};
      for (uint32_t k = 0; k < l->count; ++k)
        if (l->ids[k] < v->vocab)
          had[k] = allowed[l->ids[k] >> 5] >> (l->ids[k] & 31) & 1u;
      memset(allowed, 0xff, words * sizeof *allowed);
      if (v->vocab & 31)
        allowed[words - 1] = (1u << (v->vocab & 31)) - 1;
      for (uint32_t k = 0; k < l->count; ++k)
        if (l->ids[k] < v->vocab && !had[k])
          allowed[l->ids[k] >> 5] &= ~(1u << (l->ids[k] & 31));
    } else if (p->op != OP_END) {
      bytes = 1;
    }
  }
  qg_state *at = bytes ? levels(r, v->longest + 1) : NULL;
  // Walk the sorted tokens as a tree: at[k] is the state after k bytes, and
  // alive is how many bytes of the current path the grammar accepts.
  uint32_t alive = 0;
  for (uint32_t i = 0; at && i < v->count;) {
    prefix common = v->shared[i];
    if (common.len > alive) {
      i += common.skip; // every intervening token failed at byte alive
      continue;
    }
    const entry *e = &v->sorted[i++];
    uint32_t k = common.len;
    alive = k;
    while (k < e->len && qg_step(r, k ? &at[k - 1] : s, e->bytes[k], &at[k]))
      alive = ++k;
    if (k == e->len)
      allowed[e->id >> 5] |= 1u << (e->id & 31);
  }
  uint32_t total = 0;
  for (size_t i = 0; i < words; ++i)
    total += (uint32_t)__builtin_popcount(allowed[i]);
  return total;
}
