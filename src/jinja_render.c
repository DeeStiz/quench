// Runs a parsed chat template. Scopes, loops and lookups follow Jinja2's
// ImmutableSandboxedEnvironment: templates can read messages, not change them.
#include "jinja_internal.h"

#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// A template is code from the internet, so nesting, memory and work (see
// qj_spend) are bounded, far above what a long conversation needs.
enum { MAX_DEPTH = 1500, MEMORY = 256 << 20 };

typedef enum { NEXT, BREAK, CONTINUE } flow;
static flow run(qj_state *r, const qj_node *n);

#define FAIL(...) qj_fail(&r->arena, n->line, __VA_ARGS__)

static qj_scope *new_scope(qj_state *r, qj_scope *outer, const qj_own *own) {
  qj_scope *s = qj_alloc(&r->arena, sizeof *s);
  s->outer = outer;
  for (; own; own = own->next) {
    qj_spend(&r->arena, 0, 1);
    if (!own->hides)
      continue;
    qj_variable *v = qj_alloc(&r->arena, sizeof *v);
    *v = (qj_variable){s->variables, own->symbol, qj_undefined(r->t->names[own->symbol])};
    s->variables = v;
  }
  return s;
}

static void define(qj_state *r, qj_scope *s, uint32_t symbol, qj_value value) {
  qj_variable *v = s->variables;
  size_t passed = 0;
  for (; v && v->symbol != symbol; v = v->next)
    ++passed;
  qj_spend(&r->arena, 0, passed / 4);
  if (!v) {
    v = qj_alloc(&r->arena, sizeof *v);
    v->next = s->variables;
    v->symbol = symbol;
    s->variables = v;
  }
  v->value = value;
}

static qj_value look_up(qj_state *r, uint32_t symbol) {
  size_t passed = 0;
  const qj_variable *found = NULL;
  for (const qj_scope *s = r->scope; s && !found; s = s->outer, ++passed)
    for (found = s->variables; found && found->symbol != symbol; found = found->next)
      ++passed;
  qj_spend(&r->arena, 0, passed / 4);
  return found ? found->value : qj_undefined(r->t->names[symbol]);
}

// What a body prints, as one string.
static qj_str capture(qj_state *r, const qj_node *body, qj_scope *scope) {
  qj_builder out = {.level = r->arena.level}, *old_out = r->out;
  qj_scope *old_scope = r->scope;
  r->out = &out;
  r->scope = scope;
  run(r, body);
  r->out = old_out;
  r->scope = old_scope;
  return qj_built(&out);
}

// Loops

// With a condition, an item is checked only when the loop gets to it or looks
// ahead, because the body can change what the condition reads.
typedef struct qj_loop {
  const qj_node *node;
  qj_scope *outer;
  qj_list source, items; // everything, and what passed so far
  size_t next;           // the first item of source that hasn't been checked
  size_t index;
  uint32_t level;
} qj_loop;

static void assign(qj_state *r, const qj_node *n, qj_scope *s, qj_value value);

static bool has_item(qj_state *r, qj_loop *l, size_t index) {
  while (l->items.count <= index && l->next < l->source.count) {
    qj_value v = l->source.items[l->next++];
    qj_scope *body = r->scope;
    r->scope = new_scope(r, l->outer, NULL);
    assign(r, l->node, r->scope, v);
    if (qj_truth(qj_eval(r, l->node->d))) {
      qj_append(&r->arena, &l->items, v);
      qj_keep(&r->arena, l->level);
    }
    r->scope = body;
  }
  return index < l->items.count;
}

static qj_value loop_attribute(qj_state *r, qj_loop *l, qj_str name) {
  size_t i = l->index;
  if (qj_is(name, "index"))
    return qj_int((int64_t)i + 1);
  if (qj_is(name, "index0"))
    return qj_int((int64_t)i);
  if (qj_is(name, "first"))
    return qj_bool(!i);
  if (qj_is(name, "last"))
    return qj_bool(!has_item(r, l, i + 1));
  if (qj_is(name, "previtem"))
    return i ? l->items.items[i - 1] : qj_undefined(name);
  if (qj_is(name, "nextitem"))
    return has_item(r, l, i + 1) ? l->items.items[i + 1] : qj_undefined(name);
  if (qj_is(name, "depth") || qj_is(name, "depth0"))
    return qj_int(name.len == 5);
  if (!qj_listed("length revindex revindex0", name))
    return qj_undefined(name);
  has_item(r, l, SIZE_MAX - 1);
  int64_t left = (int64_t)(l->items.count - i);
  return qj_int(qj_is(name, "length") ? (int64_t)l->items.count : left - qj_is(name, "revindex0"));
}

static flow run_for(qj_state *r, const qj_node *n) {
  qj_loop *l = qj_alloc(&r->arena, sizeof *l);
  qj_value over = qj_eval(r, n->a);
  *l = (qj_loop){.node = n,
                 .outer = r->scope,
                 .source = qj_items(r, n, over),
                 .level = r->arena.level};
  if (!n->d) {
    l->items = l->source;
    l->next = l->source.count;
  }
  bool finished = false, stream = qj_share(over);
  flow f = NEXT;
  for (size_t i = 0; f != BREAK && has_item(r, l, i); ++i) {
    qj_mark mark = qj_begin(&r->arena);
    qj_scope *body = new_scope(r, l->outer, n->own);
    l->index = i;
    assign(r, n, body, l->items.items[i]);
    define(r, body, QJ_LOOP_SYMBOL, (qj_value){.kind = QJ_LOOP, .loop = l});
    r->scope = body;
    f = run(r, n->b);
    r->scope = l->outer;
    body->over = true;
    finished |= f == NEXT;
    qj_end(&r->arena, &mark);
  }
  if (stream && f != BREAK)
    over.list->shared = false; // read to its end
  // As in Jinja2, 'else' also runs when break or continue cut every pass short.
  if (!finished) {
    r->scope = new_scope(r, l->outer, n->own_else);
    f = run(r, n->c);
    r->scope = l->outer;
  }
  return finished ? NEXT : f;
}

static void assign_one(qj_state *r, const qj_node *n, qj_scope *s, qj_value value) {
  if (n->kind == N_NAME) {
    define(r, s, n->symbol, value);
    return;
  }
  qj_value space = look_up(r, n->a->symbol);
  if (space.kind != QJ_NAMESPACE)
    FAIL("only a namespace's attributes can be set, and '%.*s' is %s", QJ_PRINT(n->a->value.s),
         qj_type(space));
  if (*n->value.s.text == '_')
    FAIL("a namespace's attribute can't start with an underscore");
  // A number refers to no memory, so it can replace another value as it is.
  if (value.kind > QJ_FLOAT || value.kind == QJ_UNDEFINED ||
      !qj_get(&r->arena, space.dict, n->value.s))
    qj_keep(&r->arena, space.dict->level);
  qj_set(&r->arena, space.dict, n->value.s, value);
}

static void assign(qj_state *r, const qj_node *n, qj_scope *s, qj_value value) {
  if (n->arg_count == 1) {
    assign_one(r, n->args[0], s, value);
    return;
  }
  qj_list items = qj_items(r, n, value);
  if (items.count != n->arg_count)
    FAIL("%u variables can't take %zu value%s", n->arg_count, items.count,
         items.count == 1 ? "" : "s");
  for (uint32_t i = 0; i < n->arg_count; ++i)
    assign_one(r, n->args[i], s, items.items[i]);
}

static flow run(qj_state *r, const qj_node *n) {
  flow f = NEXT;
  if (!n)
    return f;
  if (++r->depth > MAX_DEPTH)
    FAIL("the template nests too deeply");
  for (; n && f == NEXT; n = n->next) {
    qj_spend(&r->arena, n->line, 1);
    switch (n->kind) {
    case N_TEXT:
      qj_put(&r->arena, r->out, n->value.s);
      break;
    case N_PRINT:
      qj_put(&r->arena, r->out, qj_text(&r->arena, n->line, qj_eval(r, n->a)));
      break;
    case N_IF:
      f = run(r, qj_truth(qj_eval(r, n->a)) ? n->b : n->c);
      break;
    case N_FOR:
      f = run_for(r, n);
      break;
    case N_SET:
      assign(r, n, r->scope, qj_eval(r, n->a));
      break;
    case N_SET_BLOCK:
      assign(r, n, r->scope, qj_string(capture(r, n->b, new_scope(r, r->scope, n->own))));
      break;
    case N_MACRO: {
      qj_macro *m = qj_alloc(&r->arena, sizeof *m);
      *m = (qj_macro){n, r->scope};
      define(r, r->scope, n->symbol, (qj_value){.kind = QJ_MACRO, .macro = m});
      break;
    }
    case N_SCOPE:
      qj_put(&r->arena, r->out, capture(r, n->b, new_scope(r, r->scope, n->own)));
      break;
    case N_BREAK:
      f = BREAK;
      break;
    default:
      f = CONTINUE;
    }
  }
  --r->depth;
  return f;
}

// Lookups

// Python finds a method before a key of the same name when a template writes
// x.name, and after it for x['name']. The sandbox hides the ones that would
// change the value.
static qj_value method_or_undefined(qj_state *r, qj_value v, qj_str name) {
  static const char number[] = "as_integer_ratio bit_count bit_length conjugate denominator "
                               "from_bytes fromhex hex imag is_integer numerator real to_bytes";
  static const char *const methods[QJ_METHOD + 1] = {
      [QJ_BOOL] = number,
      [QJ_INT] = number,
      [QJ_FLOAT] = number,
      [QJ_DICT] = "copy fromkeys get items keys values",
      [QJ_MACRO] = "arguments caller catch_kwargs catch_varargs explicit_caller name",
      [QJ_STRING] =
          "capitalize casefold center count encode endswith expandtabs find format format_map "
          "index isalnum isalpha isascii isdecimal isdigit isidentifier islower isnumeric "
          "isprintable isspace istitle isupper join ljust lower lstrip maketrans partition "
          "removeprefix removesuffix replace rfind rindex rjust rpartition rsplit rstrip split "
          "splitlines startswith strip swapcase title translate upper zfill",
  };
  static const char *const lists[] = {
      [QJ_ARRAY] = "copy count index",
      [QJ_TUPLE] = "count index",
      [QJ_RANGE] = "count index start step stop",
      [QJ_VIEW] = "isdisjoint mapping",
      [QJ_VALUES] = "mapping",
      [QJ_STREAM] = "close send throw",
  };
  qj_spend(&r->arena, 0, 8);
  const char *names = v.kind == QJ_LIST ? lists[v.list->form] : methods[v.kind];
  bool method = names && qj_listed(names, name);
  return method ? (qj_value){.kind = QJ_METHOD} : qj_undefined(name);
}

qj_value qj_attribute(qj_state *r, const qj_node *n, qj_value v, qj_str name) {
  if (v.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, v);
  if (v.kind == QJ_LOOP || v.kind == QJ_NAMESPACE)
    qj_check_lazy(r, n, v);
  if (v.kind == QJ_LOOP)
    return loop_attribute(r, v.loop, name);
  qj_value *item =
      v.kind == QJ_DICT || v.kind == QJ_NAMESPACE ? qj_get(&r->arena, v.dict, name) : NULL;
  if (item && !(v.kind == QJ_DICT &&
                qj_listed("clear copy fromkeys get items keys pop popitem setdefault update values",
                          name)))
    return *item;
  return method_or_undefined(r, v, name);
}

qj_value qj_item(qj_state *r, const qj_node *n, qj_value v, qj_value key) {
  int64_t i;
  if (v.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, v);
  if (key.kind == QJ_STRING) {
    qj_value *item = v.kind == QJ_DICT ? qj_get(&r->arena, v.dict, key.s) : NULL;
    return item                  ? *item
           : v.kind == QJ_DICT ? method_or_undefined(r, v, key.s)
                                 : qj_attribute(r, n, v, key.s);
  }
  if (!qj_as_int(key, &i))
    return qj_undefined(QJ_EMPTY);
  if (v.kind == QJ_LIST && v.list->form < QJ_VIEW) {
    i += i < 0 ? (int64_t)v.list->count : 0;
    if (i >= 0 && (uint64_t)i < v.list->count)
      return v.list->items[i];
  } else if (v.kind == QJ_STRING) {
    qj_spend(&r->arena, n->line, v.s.len / 8);
    i += i < 0 ? (int64_t)qj_characters(v.s) : 0;
    size_t at = i >= 0 && (uint64_t)i < v.s.len ? qj_offset(v.s, (size_t)i) : v.s.len;
    if (at < v.s.len)
      return qj_string(qj_part(v.s, at, at + qj_width(v.s.text + at, v.s.len - at)));
  }
  return qj_undefined(QJ_EMPTY);
}

// One end of a slice, moved into range the way Python does it.
static int64_t slice_end(qj_state *r, const qj_node *n, qj_value v, int64_t count, int64_t step,
                         int64_t missing) {
  int64_t i, low = step < 0 ? -1 : 0, high = step < 0 ? count - 1 : count;
  if (v.kind == QJ_NONE)
    return missing;
  if (!qj_as_int(v, &i))
    FAIL("%s can't be used in a slice", qj_type(v));
  i = i < -count ? low : i < 0 ? i + count : i;
  return i < low ? low : i > high ? high : i;
}

static qj_value slice(qj_state *r, const qj_node *n, qj_value v) {
  bool list = v.kind == QJ_LIST && v.list->form < QJ_VIEW;
  if (v.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, v);
  if (!list && v.kind != QJ_STRING)
    FAIL("%s can't be sliced", qj_type(v));
  if (!list)
    qj_spend(&r->arena, n->line, v.s.len / 8);
  const qj_node *const parts[] = {n->b, n->c, n->d};
  qj_value bounds[3], by;
  for (int i = 0; i < 3; ++i)
    bounds[i] = parts[i] ? qj_eval(r, parts[i]) : (qj_value){.kind = QJ_NONE};
  by = bounds[2];
  int64_t step = 1, count = (int64_t)(list ? v.list->count : qj_characters(v.s));
  if (by.kind != QJ_NONE && (!qj_as_int(by, &step) || !step))
    FAIL("a slice needs a whole number other than 0 as its step");
  // Any longer step also takes just the first item, and could overflow below.
  step = step > count + 1 ? count + 1 : step < -count - 1 ? -count - 1 : step;
  int64_t from = slice_end(r, n, bounds[0], count, step, step < 0 ? count - 1 : 0);
  int64_t to = slice_end(r, n, bounds[1], count, step, step < 0 ? -1 : count);
  int64_t size = step > 0 ? (to > from ? (to - from - 1) / step + 1 : 0)
                          : (from > to ? (from - to - 1) / -step + 1 : 0);
  if (!size)
    return list ? qj_new_list(&r->arena, 0, v.list->form) : qj_string(QJ_EMPTY);
  if (!list && step == 1) {
    qj_str rest = qj_part(v.s, qj_offset(v.s, (size_t)from), v.s.len);
    return qj_string(qj_part(rest, 0, qj_offset(rest, (size_t)size)));
  }
  qj_list all = qj_items(r, n, v);
  if (list && step == 1) { // shares the items
    qj_value part = qj_new_list(&r->arena, 0, all.form);
    *part.list = (qj_list){all.items + from, (size_t)size, 0, all.form, false};
    return part;
  }
  qj_value part = qj_new_list(&r->arena, (size_t)size, all.form);
  qj_str text = QJ_EMPTY;
  for (int64_t i = 0; i < size; ++i) {
    part.list->items[i] = all.items[from + i * step];
    if (!list)
      text = qj_concat(&r->arena, text, part.list->items[i].s);
  }
  return list ? part : qj_string(text);
}

// Jinja2 runs filters like map and select when their result is read, and here
// they run at once. So they can't read what may change in between.
void qj_check_lazy(qj_state *r, const qj_node *n, qj_value v) {
  if (r->lazy)
    FAIL("a filter like map or select can't read %s here", qj_type(v));
}

qj_list qj_items(qj_state *r, const qj_node *n, qj_value v) {
  if (v.kind == QJ_LIST) {
    qj_list l = *v.list;
    if (l.shared)
      FAIL("the result of a filter can't be read again after a loop or filter took part of it. "
           "Use |list first");
    if (l.form == QJ_STREAM) {
      qj_check_lazy(r, n, v);
      v.list->count = 0; // can be read once
    }
    return l;
  }
  if (v.kind == QJ_DICT) {
    qj_value keys = qj_new_list(&r->arena, v.dict->count, QJ_VIEW);
    for (size_t i = 0; i < v.dict->count; ++i)
      keys.list->items[i] = qj_string(v.dict->keys[i]);
    return *keys.list;
  }
  if (v.kind == QJ_STRING) {
    qj_value characters = qj_new_list(&r->arena, qj_characters(v.s), QJ_ARRAY);
    for (size_t i = 0, at = 0, w; at < v.s.len && i < characters.list->count; ++i, at += w) {
      w = qj_width(v.s.text + at, v.s.len - at);
      characters.list->items[i] = qj_string(qj_part(v.s, at, at + w));
    }
    return *characters.list;
  }
  if (v.kind != QJ_UNDEFINED)
    FAIL("%s can't be looped over", qj_type(v));
  return (qj_list){0};
}

static bool is_stream(qj_value v) { return v.kind == QJ_LIST && v.list->form == QJ_STREAM; }

void qj_put_back(qj_value v, qj_list items, size_t taken) {
  if (is_stream(v))
    *v.list = (qj_list){items.items + taken, items.count - taken, 0, QJ_STREAM, false};
}

bool qj_share(qj_value v) {
  if (is_stream(v))
    v.list->shared = true;
  return is_stream(v);
}

void qj_check_key(qj_state *r, const qj_node *n, qj_value v) {
  if (v.kind == QJ_DICT || (v.kind == QJ_LIST && v.list->form == QJ_ARRAY))
    FAIL("%s can't be the key of a mapping", qj_type(v));
}

bool qj_contains(qj_state *r, const qj_node *n, qj_value v, qj_value item) {
  if (v.kind == QJ_STRING) {
    if (item.kind != QJ_STRING)
      FAIL("only a string can be 'in' a string, not %s", qj_type(item));
    qj_spend_search(&r->arena, n->line, v.s, item.s);
    return qj_find(v.s, item.s, 0) != SIZE_MAX;
  }
  if (v.kind == QJ_DICT) {
    qj_check_key(r, n, item);
    return item.kind == QJ_STRING && qj_get(&r->arena, v.dict, item.s);
  }
  qj_list l = qj_items(r, n, v);
  for (size_t i = 0; i < l.count; ++i)
    if (qj_equal(&r->arena, n->line, l.items[i], item)) {
      qj_put_back(v, l, i + 1);
      return true;
    }
  return false;
}

// Expressions

static qj_value number(qj_state *r, const qj_node *n, qj_value x, qj_value y) {
  int64_t i = 0, j = 0, k = 0;
  bool whole = qj_as_int(x, &i), both = qj_as_int(y, &j) && whole, over = false;
  if (both && n->op != '/') {
    if ((n->op == 'd' || n->op == '%') && !j)
      FAIL("division by zero");
    if (n->op == '+')
      over = ckd_add(&k, i, j);
    else if (n->op == '-')
      over = ckd_sub(&k, i, j);
    else if (n->op == '*')
      over = ckd_mul(&k, i, j);
    else if (j == -1)
      over = n->op == 'd' && ckd_sub(&k, 0, i);
    else // Python rounds down, and a remainder has the sign of the divisor
      k = n->op == 'd' ? i / j - (i % j && (i < 0) != (j < 0))
                       : i % j + (i % j && (i < 0) != (j < 0) ? j : 0);
    if (over)
      FAIL("a number is out of range");
    return qj_int(k);
  }
  double f = x.kind == QJ_FLOAT ? x.f : (double)i, g = y.kind == QJ_FLOAT ? y.f : (double)j;
  if (n->op == 'd' || n->op == '%')
    FAIL("'//' and '%%' need whole numbers here");
  if (n->op == '/' && g == 0)
    FAIL("division by zero");
  f = n->op == '+' ? f + g : n->op == '-' ? f - g : n->op == '*' ? f * g : f / g;
  return (qj_value){.kind = QJ_FLOAT, .f = f};
}

static qj_value sign(qj_state *r, const qj_node *n, qj_value v) {
  int64_t i;
  if (v.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, v);
  if (v.kind == QJ_FLOAT)
    return (qj_value){.kind = QJ_FLOAT, .f = n->op == '-' ? -v.f : v.f};
  if (!qj_as_int(v, &i))
    FAIL("'%c' doesn't work on %s", (int)n->op, qj_type(v));
  if (n->op == '-' && ckd_sub(&i, 0, i))
    FAIL("a number is out of range");
  return qj_int(i);
}

static bool is_number(qj_value v) {
  return v.kind == QJ_INT || v.kind == QJ_BOOL || v.kind == QJ_FLOAT;
}

static qj_value binary(qj_state *r, const qj_node *n) {
  qj_value x = qj_eval(r, n->a), y = qj_eval(r, n->b);
  int64_t times;
  if (x.kind == QJ_UNDEFINED || y.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, x.kind == QJ_UNDEFINED ? x : y);
  if (is_number(x) && is_number(y))
    return number(r, n, x, y);
  if (n->op == '+' && x.kind == QJ_STRING && y.kind == QJ_STRING) {
    // Adding to the result of |safe escapes HTML, even with autoescape off.
    qj_str plain = x.markup ? y.s : x.s;
    if (x.markup != y.markup)
      for (size_t i = 0; i < plain.len; ++i)
        if (strchr("&<>'\"", plain.text[i]) && plain.text[i])
          FAIL("'+' next to |safe would escape HTML. Use '~'");
    qj_value sum = qj_string(qj_concat(&r->arena, x.s, y.s));
    sum.markup = x.markup || y.markup;
    return sum;
  }
  if (n->op == '+' && x.kind == QJ_LIST && y.kind == QJ_LIST && x.list->form == y.list->form &&
      x.list->form <= QJ_TUPLE)
    return qj_add_lists(&r->arena, x.list, y.list);
  if (n->op == '*' && (x.kind == QJ_STRING || y.kind == QJ_STRING) &&
      qj_as_int(x.kind == QJ_STRING ? y : x, &times)) {
    qj_str s = x.kind == QJ_STRING ? x.s : y.s, all = QJ_EMPTY;
    if (times > 0 && s.len && (uint64_t)times > MEMORY / s.len)
      FAIL("the repeated string is too long");
    qj_spend(&r->arena, n->line, times > 0 ? (uint64_t)times : 0);
    for (; s.len && times > 0; --times)
      all = qj_concat(&r->arena, all, s);
    return qj_string(all);
  }
  char op[3] = {(char)n->op, 0};
  FAIL("'%s' doesn't work on %s and %s", n->op == 'd' ? "//" : op, qj_type(x), qj_type(y));
}

static bool comparison(qj_state *r, const qj_node *n, qj_value x, qj_value y) {
  switch (n->op) {
  case QJ_EQ:
    return qj_equal(&r->arena, n->line, x, y);
  case QJ_NE:
    return !qj_equal(&r->arena, n->line, x, y);
  case QJ_IN:
    return qj_contains(r, n, y, x);
  case QJ_NOT_IN:
    return !qj_contains(r, n, y, x);
  }
  int c = qj_compare(&r->arena, n->line, x, y);
  return n->op == QJ_LT ? c < 0 : n->op == QJ_LE ? c <= 0 : n->op == QJ_GT ? c > 0 : c >= 0;
}

static qj_value call_macro(qj_state *r, const qj_node *n, const qj_macro *m,
                           const qj_argument *args, uint32_t count) {
  const qj_node *def = m->node;
  uint32_t position = 0, used = 0;
  bool missing[QJ_MAX_ARGUMENTS];
  for (const qj_scope *s = m->scope; s; s = s->outer)
    if (s->over)
      FAIL("the macro '%.*s' belongs to a loop that has moved on", QJ_PRINT(def->value.s));
  qj_scope *scope = new_scope(r, m->scope, def->own), *caller = r->scope;
  while (position < count && !args[position].name.len)
    ++position;
  if (position > def->arg_count)
    FAIL("too many arguments for the macro '%.*s'", QJ_PRINT(def->value.s));
  for (uint32_t i = 0; i < def->arg_count; ++i) {
    qj_str name = def->args[i]->value.s;
    const qj_argument *given = i < position ? &args[i] : NULL;
    for (uint32_t k = position; k < count && i >= position; ++k) {
      qj_spend(&r->arena, n->line, name.len / 64);
      if (qj_same(args[k].name, name))
        given = &args[k];
    }
    used += given != NULL;
    define(r, scope, def->args[i]->symbol, given ? given->value : qj_undefined(name));
    missing[i] = !given;
  }
  if (used < count)
    FAIL("the macro '%.*s' gets an argument it doesn't have", QJ_PRINT(def->value.s));
  r->scope = scope; // a default can use the other parameters
  for (uint32_t i = 0; i < def->arg_count; ++i)
    if (missing[i] && def->args[i]->a)
      define(r, scope, def->args[i]->symbol, qj_eval(r, def->args[i]->a));
  r->scope = caller;
  return qj_string(capture(r, def->b, scope));
}

static qj_value call(qj_state *r, const qj_node *n) {
  qj_value callee = qj_eval(r, n->a);
  // On the heap, since macros that call themselves are limited by the stack.
  qj_argument *args = qj_alloc(&r->arena, QJ_MAX_ARGUMENTS * sizeof *args);
  uint32_t count = 0;
  for (const qj_node *arg = n->b; arg; arg = arg->next)
    args[count++] = (qj_argument){arg->value.s, qj_eval(r, arg->a)};
  if (callee.kind == QJ_MACRO)
    return call_macro(r, n, callee.macro, args, count);
  if (callee.kind == QJ_FUNCTION)
    return qj_call_function(r, n, callee.i, args, count);
  if (callee.kind == QJ_UNDEFINED)
    qj_fail_undefined(&r->arena, n->line, callee);
  FAIL("%s can't be called here", qj_type(callee));
}

void qj_arguments(qj_state *r, const qj_node *n, qj_value args[QJ_MAX_PARAMS]) {
  for (uint32_t i = 0; i < n->arg_count; ++i)
    args[n->args[i]->symbol] = qj_eval(r, n->args[i]->a);
}

qj_value qj_apply(qj_state *r, const qj_node *n, qj_value in) {
  qj_spend(&r->arena, n->line, 1);
  qj_value args[QJ_MAX_PARAMS] = {0};
  qj_arguments(r, n, args);
  return n->builtin->run(r, n, in, args);
}

static qj_value evaluate(qj_state *r, const qj_node *n) {
  size_t i = 0;
  qj_value v;
  switch (n->kind) {
  case N_CONST:
    return n->value;
  case N_NAME:
    return look_up(r, n->symbol);
  case N_LIST:
  case N_TUPLE:
    for (const qj_node *item = n->a; item; item = item->next)
      ++i;
    v = qj_new_list(&r->arena, i, n->kind == N_LIST ? QJ_ARRAY : QJ_TUPLE);
    i = 0;
    for (const qj_node *item = n->a; item; item = item->next)
      v.list->items[i++] = qj_eval(r, item);
    return v;
  case N_DICT:
    v = (qj_value){.kind = QJ_DICT, .dict = qj_alloc(&r->arena, sizeof *v.dict)};
    for (const qj_node *pair = n->a; pair; pair = pair->next) {
      qj_value key = qj_eval(r, pair->a);
      if (key.kind != QJ_STRING)
        FAIL("a mapping's keys have to be strings here, not %s", qj_type(key));
      qj_set(&r->arena, v.dict, key.s, qj_eval(r, pair->b));
    }
    return v;
  case N_ATTRIBUTE:
    return qj_attribute(r, n, qj_eval(r, n->a), n->value.s);
  case N_ITEM:
    v = qj_eval(r, n->a);
    return qj_item(r, n, v, qj_eval(r, n->b));
  case N_SLICE:
    return slice(r, n, qj_eval(r, n->a));
  case N_CALL:
    return call(r, n);
  case N_METHOD:
    v = qj_eval(r, n->a);
    if (v.kind != n->builtin->of) {
      v = qj_attribute(r, n, v, n->value.s);
      if (v.kind == QJ_UNDEFINED)
        qj_fail_undefined(&r->arena, n->line, v);
      FAIL("%s can't be called here", qj_type(v));
    }
    return qj_apply(r, n, v);
  case N_FILTER:
  case N_TEST:
    return qj_apply(r, n, qj_eval(r, n->a));
  case N_NOT:
    return qj_bool(!qj_truth(qj_eval(r, n->a)));
  case N_SIGN:
    return sign(r, n, qj_eval(r, n->a));
  case N_AND:
  case N_OR:
    v = qj_eval(r, n->a);
    return qj_truth(v) == (n->kind == N_OR) ? v : qj_eval(r, n->b);
  case N_BINARY:
    return binary(r, n);
  case N_CONCAT: {
    qj_str s = QJ_EMPTY;
    for (const qj_node *part = n->a; part; part = part->next)
      s = qj_concat(&r->arena, s, qj_text(&r->arena, n->line, qj_eval(r, part)));
    return qj_string(s);
  }
  case N_COMPARE:
    v = qj_eval(r, n->a);
    for (const qj_node *part = n->b; part; part = part->next) {
      qj_value right = qj_eval(r, part->a);
      if (!comparison(r, part, v, right))
        return qj_bool(false);
      v = right;
    }
    return qj_bool(true);
  case N_IF_ELSE: {
    const qj_node *chosen = qj_truth(qj_eval(r, n->a)) ? n->b : n->c;
    return chosen ? qj_eval(r, chosen) : qj_undefined(QJ_EMPTY);
  }
  default:
    FAIL("internal error: not an expression");
  }
}

qj_value qj_eval(qj_state *r, const qj_node *n) {
  qj_spend(&r->arena, n->line, 1);
  if (++r->depth > MAX_DEPTH)
    FAIL("the template nests too deeply");
  qj_value v = evaluate(r, n);
  --r->depth;
  return v;
}

static bool plain_word(qj_str s) {
  for (size_t i = 0; i < s.len; ++i)
    if (!(s.text[i] >= 'a' && s.text[i] <= 'z') && !(s.text[i] >= 'A' && s.text[i] <= 'Z') &&
        !(s.text[i] >= '0' && s.text[i] <= '9') && s.text[i] != '_' && s.text[i] != '-')
      return false;
  return true;
}

// Defines the variables that the template mentions.
static void define_all(qj_state *r, const json_t *variables, uint8_t mark) {
  for (uint32_t i = 0; i < r->t->name_count; ++i) {
    qj_str name = r->t->names[i];
    json_t *v = json_object_getn(variables, name.text, name.len);
    if (!v)
      continue;
    qj_value value = qj_from_json(&r->arena, v, mark);
    // The role of a message is structure when it is a plain word. Phi-4-mini's
    // template, for one, builds the token <|user|> from it.
    if (mark && value.kind == QJ_LIST && qj_is(name, "messages"))
      for (size_t k = 0; k < value.list->count; ++k) {
        qj_value m = value.list->items[k];
        if (m.kind != QJ_DICT)
          continue;
        qj_value *role = qj_get(&r->arena, m.dict, (qj_str){"role", NULL, 4});
        if (role && role->kind == QJ_STRING && plain_word(role->s))
          role->s = qj_borrow(&r->arena, role->s.text, role->s.len, 0);
      }
    define(r, r->scope, i, value);
  }
}

static void render(qj_state *r, const qj_input *in, qj_output *out) {
  qj_builder text = {0};
  r->out = &text;
  r->scope = new_scope(r, NULL, NULL);
  const char *function;
  for (uint32_t k = 0; (function = qj_function_name(k)); ++k)
    for (uint32_t i = 0; i < r->t->name_count; ++i)
      if (qj_is(r->t->names[i], function))
        define(r, r->scope, i, (qj_value){.kind = QJ_FUNCTION, .i = k});
  define_all(r, in->data, 1);
  define_all(r, in->settings, 0);
  r->scope = new_scope(r, r->scope, r->t->own);
  run(r, r->t->body);
  out->text = malloc(text.len + 1);
  out->from_data = malloc(text.len + 1);
  if (!out->text || !out->from_data)
    qj_fail(&r->arena, 0, "out of memory");
  if (text.len) {
    memcpy(out->text, text.text, text.len);
    memcpy(out->from_data, text.mark, text.len);
  }
  out->text[text.len] = 0;
  out->len = text.len;
  r->done = true;
}

int qj_render(const qj_template *t, const qj_input *in, qj_output *out, char *error,
              size_t error_size) {
  *out = (qj_output){0};
  qj_state *r = calloc(1, sizeof *r);
  if (!r) {
    snprintf(error, error_size, "out of memory");
    return -1;
  }
  r->t = t;
  r->now = in->now;
  r->arena.limit = MEMORY;
  r->arena.error = error;
  r->arena.error_size = error_size;
  if (!setjmp(r->arena.trap))
    render(r, in, out);
  int status = r->done ? 0 : -1;
  if (status)
    qj_output_free(out);
  qj_arena_free(&r->arena);
  free(r);
  return status;
}

void qj_output_free(qj_output *out) {
  free(out->text);
  free(out->from_data);
  *out = (qj_output){0};
}
