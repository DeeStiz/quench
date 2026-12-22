// Turns a chat template into a tree of qj_node. The lexer follows Jinja2 with
// trim_blocks and lstrip_blocks on, which is how transformers opens templates.
#include "chat_internal.h"
#include "jinja_internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_NESTING = 100, MAX_TARGETS = 8 };

typedef enum {
  T_END,
  T_TEXT,
  T_PRINT,     // {{
  T_PRINT_END, // }}
  T_TAG,       // {%
  T_TAG_END,   // %}
  T_NAME,
  T_STRING,
  T_NUMBER,
  T_SYMBOL,
} token_kind;

typedef struct {
  token_kind kind;
  uint32_t line;
  qj_str text;
  qj_value number;
} token;

typedef struct {
  qj_arena *a;
  const char *s;
  size_t len, at;
  uint32_t line;
  token *tokens;
  size_t count, room;
} lexer;

static token *add_token(lexer *x, token_kind kind, qj_str text) {
  if (x->count == x->room) {
    x->room = x->room ? 2 * x->room : 256;
    token *grown = qj_alloc(x->a, x->room * sizeof *grown);
    if (x->count)
      memcpy(grown, x->tokens, x->count * sizeof *grown);
    x->tokens = grown;
  }
  token *t = &x->tokens[x->count++];
  *t = (token){.kind = kind, .line = x->line, .text = text};
  return t;
}

static qj_str source_text(lexer *x, size_t from, size_t to) {
  return qj_borrow(x->a, x->s + from, to - from, 0);
}

static void advance(lexer *x, size_t to) {
  for (; x->at < to; ++x->at)
    x->line += x->s[x->at] == '\n';
}

static size_t space_at(const lexer *x, size_t at) {
  return at < x->len ? qc_space_width((const unsigned char *)x->s + at, x->len - at) : 0;
}

static void skip_space(lexer *x) {
  for (size_t n; (n = space_at(x, x->at));)
    advance(x, x->at + n);
}

// Adds the text before the next tag and moves into that tag. Returns the tag's
// second character, or 0 at the end of the template.
static char lex_text(lexer *x) {
  const char *s = x->s;
  size_t from = x->at, open = from;
  while (open + 1 < x->len &&
         !(s[open] == '{' && (s[open + 1] == '{' || s[open + 1] == '%' || s[open + 1] == '#')))
    ++open;
  if (open + 1 >= x->len) {
    if (from < x->len)
      add_token(x, T_TEXT, source_text(x, from, x->len));
    advance(x, x->len);
    return 0;
  }
  char kind = s[open + 1], sign = open + 2 < x->len ? s[open + 2] : 0;
  size_t end = open;
  if (sign == '-') {
    end = from + qj_strip(x->a, (qj_str){s + from, NULL, open - from}, NULL, QJ_RIGHT).len;
  } else if (sign != '+' && kind != '{') {
    // lstrip_blocks: a tag that comes first on its line takes the spaces
    // before it along.
    size_t line = open, at;
    while (line > from && s[line - 1] != '\n')
      --line;
    for (at = line; at < open && space_at(x, at);)
      at += space_at(x, at);
    if (at == open && (line > from || !from || s[from - 1] == '\n'))
      end = line;
  }
  if (end > from)
    add_token(x, T_TEXT, source_text(x, from, end));
  advance(x, open + 2 + (sign == '-' || sign == '+'));
  return kind;
}

static void skip_comment(lexer *x) {
  uint32_t line = x->line;
  size_t from = x->at, end = from;
  while (end + 1 < x->len && !(x->s[end] == '#' && x->s[end + 1] == '}'))
    ++end;
  if (end + 1 >= x->len)
    qj_fail(x->a, line, "the comment isn't closed");
  char sign = end > from ? x->s[end - 1] : 0;
  advance(x, end + 2);
  if (sign == '-')
    skip_space(x);
  else if (sign != '+' && x->at < x->len && x->s[x->at] == '\n')
    advance(x, x->at + 1);
}

static bool digit(const lexer *x, size_t at) {
  return at < x->len && x->s[at] >= '0' && x->s[at] <= '9';
}

static bool name_character(const lexer *x, size_t at) {
  char c = at < x->len ? x->s[at] : 0;
  return digit(x, at) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static void lex_number(lexer *x) {
  size_t from = x->at, end = from;
  bool real = false;
  while (digit(x, end))
    ++end;
  if (digit(x, end + 1) && x->s[end] == '.')
    for (real = true, ++end; digit(x, end);)
      ++end;
  if (end < x->len && (x->s[end] == 'e' || x->s[end] == 'E')) {
    size_t at = end + 1;
    at += at < x->len && (x->s[at] == '+' || x->s[at] == '-');
    if (digit(x, at))
      for (real = true, end = at; digit(x, end);)
        ++end;
  }
  char text[64];
  bool octal = !real && end - from > 1 && x->s[from] == '0';
  if (octal || name_character(x, end) || end - from >= sizeof text)
    qj_fail(x->a, x->line, "unsupported number");
  memcpy(text, x->s + from, end - from);
  text[end - from] = 0;
  errno = 0;
  qj_value v = real ? (qj_value){.kind = QJ_FLOAT, .f = strtod(text, NULL)}
                    : qj_int(strtoll(text, NULL, 10));
  if (errno)
    qj_fail(x->a, x->line, "the number %s is out of range", text);
  add_token(x, T_NUMBER, source_text(x, from, end))->number = v;
  advance(x, end);
}

// Reads n hexadecimal digits of an escape.
static uint32_t escape_code(lexer *x, size_t at, size_t n, size_t end) {
  uint32_t c = 0;
  for (size_t i = 0; i < n; ++i) {
    static const char digits[] = "0123456789abcdef0123456789ABCDEF";
    const char *digit = at + i < end && x->s[at + i] ? strchr(digits, x->s[at + i]) : NULL;
    if (!digit)
      qj_fail(x->a, x->line, "malformed escape in a string");
    c = c << 4 | (uint32_t)((digit - digits) % 16);
  }
  if (c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff))
    qj_fail(x->a, x->line, "unsupported escape in a string");
  return c;
}

static void lex_string(lexer *x) {
  const char *s = x->s;
  size_t at = x->at + 1, end = at, n = 0;
  while (end < x->len && s[end] != s[x->at])
    end += s[end] == '\\' ? 2 : 1;
  if (end >= x->len)
    qj_fail(x->a, x->line, "the string isn't closed");
  // No escape is shorter than what it stands for.
  char *out = qj_alloc(x->a, 2 * (end - at) + 1);
  while (at < end) {
    if (s[at] != '\\') {
      out[n++] = s[at++];
      continue;
    }
    static const char from[] = "ntr\\'\"abfv", to[] = "\n\t\r\\'\"\a\b\f\v";
    char c = s[at + 1];
    const char *simple = c ? strchr(from, c) : NULL;
    at += 2;
    if (simple) {
      out[n++] = to[simple - from];
    } else if (c == 'x' || c == 'u' || c == 'U') {
      size_t digits = c == 'x' ? 2 : c == 'u' ? 4 : 8;
      n += qj_utf8(escape_code(x, at, digits, end), out + n);
      at += digits;
    } else if (c >= '0' && c <= '7') {
      uint32_t code = (uint32_t)(c - '0');
      for (int i = 0; i < 2 && at < end && s[at] >= '0' && s[at] <= '7'; ++i)
        code = code << 3 | (uint32_t)(s[at++] - '0');
      n += qj_utf8(code, out + n);
    } else if (c == 'N') {
      qj_fail(x->a, x->line, "\\N{...} in a string isn't supported");
    } else if (c != '\n') { // Python keeps the backslash of an unknown escape
      out[n++] = '\\';
      out[n++] = c;
    }
  }
  add_token(x, T_STRING, (qj_str){out, (const uint8_t *)out + (end - x->at - 1), n});
  advance(x, end + 1);
}

// The inside of {{ }} or {% %}, up to and including the end.
static void lex_tag(lexer *x, char kind) {
  const char *s = x->s, last = kind == '%' ? '%' : '}';
  char closing[MAX_NESTING];
  size_t open = 0;
  uint32_t line = x->line;
  add_token(x, kind == '%' ? T_TAG : T_PRINT, QJ_EMPTY);
  for (;;) {
    skip_space(x);
    size_t at = x->at;
    if (at >= x->len)
      qj_fail(x->a, line, "the tag isn't closed");
    char c = s[at], next = at + 1 < x->len ? s[at + 1] : 0;
    size_t end = at + (c == '-' || (c == '+' && kind == '%'));
    if (!open && end + 1 < x->len && s[end] == last && s[end + 1] == '}') {
      add_token(x, kind == '%' ? T_TAG_END : T_PRINT_END, QJ_EMPTY);
      advance(x, end + 2);
      if (c == '-')
        skip_space(x);
      else if (kind == '%' && c != '+' && x->at < x->len && s[x->at] == '\n')
        advance(x, x->at + 1); // trim_blocks
      return;
    }
    if (digit(x, at)) {
      lex_number(x);
    } else if (name_character(x, at)) {
      for (end = at; name_character(x, end);)
        ++end;
      add_token(x, T_NAME, source_text(x, at, end));
      advance(x, end);
    } else if (c == '"' || c == '\'') {
      lex_string(x);
    } else {
      static const char pairs[][3] = {"**", "//", "==", "!=", "<=", ">="};
      size_t n = 1;
      for (size_t i = 0; i < sizeof pairs / sizeof *pairs; ++i)
        n += c == pairs[i][0] && next == pairs[i][1];
      if (n == 1 && (!c || !strchr("+-*/%~[](){}<>=.:|,;", c)))
        qj_fail(x->a, x->line, "unexpected character in a tag");
      if (c == '(' || c == '[' || c == '{') {
        if (open == sizeof closing)
          qj_fail(x->a, x->line, "the brackets nest too deeply");
        closing[open++] = c == '(' ? ')' : c == '[' ? ']' : '}';
      } else if (c == ')' || c == ']' || c == '}') {
        if (!open || closing[--open] != c)
          qj_fail(x->a, x->line, "unexpected '%c'", c);
      }
      add_token(x, T_SYMBOL, source_text(x, at, at + n));
      advance(x, at + n);
    }
  }
}

static const token *lex(qj_arena *a, const char *source, size_t len) {
  // Every line ends with '\n', and one line end at the very end is dropped.
  char *s = qj_alloc(a, len + 1);
  size_t n = 0;
  for (size_t i = 0; i < len; ++i)
    if (source[i] != '\r')
      s[n++] = source[i];
    else if (i + 1 == len || source[i + 1] != '\n')
      s[n++] = '\n';
  n -= n && s[n - 1] == '\n';
  lexer x = {.a = a, .s = s, .len = n, .line = 1};
  for (char kind; (kind = lex_text(&x));)
    if (kind == '#')
      skip_comment(&x);
    else
      lex_tag(&x, kind);
  add_token(&x, T_END, QJ_EMPTY);
  return x.tokens;
}

// The first mention of a variable in a block that hasn't ended.
typedef struct mention {
  struct mention *next, *outer; // in this block; of this name, in the blocks around it
  uint32_t symbol, block;
} mention;

// What sets variables of its own: a template, a pass of a loop, a macro's body
// or a set block, but not an if.
typedef struct block {
  struct block *outer;
  mention *mentions;
  qj_own **own;
  uint32_t number, branches; // counted from 1; the ifs that are open
} block;

typedef struct {
  mention *open;
  qj_own *own; // with the latest block first
} name_use;

typedef struct {
  qj_arena *a;
  qj_template *template;
  const token *t; // the next one
  uint32_t depth, loops, macros;
  block *block;
  uint32_t blocks;
  name_use *uses; // by symbol
} parser;

static bool is(const parser *p, const char *symbol) {
  return p->t->kind == T_SYMBOL && qj_is(p->t->text, symbol);
}

static bool is_word(const parser *p, const char *word) {
  return p->t->kind == T_NAME && qj_is(p->t->text, word);
}

static bool take(parser *p, const char *symbol) {
  bool yes = is(p, symbol);
  p->t += yes;
  return yes;
}

static bool take_word(parser *p, const char *word) {
  bool yes = is_word(p, word);
  p->t += yes;
  return yes;
}

[[noreturn]] static void unexpected(const parser *p, const char *wanted) {
  const token *t = p->t;
  if (t->kind == T_NAME || t->kind == T_SYMBOL || t->kind == T_NUMBER)
    qj_fail(p->a, t->line, "expected %s, not '%.*s'", wanted, QJ_PRINT(t->text));
  qj_fail(p->a, t->line, "expected %s, not %s", wanted,
          t->kind == T_STRING ? "a string"
          : t->kind == T_END  ? "the end of the template"
                              : "the end of the tag");
}

static void need(parser *p, const char *symbol) {
  char wanted[8] = {'\'', symbol[0], '\''};
  if (!take(p, symbol))
    unexpected(p, wanted);
}

static void need_end(parser *p, token_kind kind) {
  if (p->t->kind != kind)
    unexpected(p, "the end of the tag");
  ++p->t;
}

static qj_str need_name(parser *p, const char *wanted) {
  if (p->t->kind != T_NAME)
    unexpected(p, wanted);
  return p->t++->text;
}

static void enter(parser *p) {
  if (++p->depth > MAX_NESTING)
    qj_fail(p->a, p->t->line, "the template nests too deeply");
}

static qj_node *new_node(parser *p, qj_node_kind kind) {
  qj_node *n = qj_alloc(p->a, sizeof *n);
  n->kind = kind;
  n->line = p->t->line;
  return n;
}

static uint32_t symbol_of(parser *p, qj_str name) {
  qj_template *t = p->template;
  for (uint32_t i = 0; i < t->name_count; ++i)
    if (qj_same(t->names[i], name))
      return i;
  if (t->name_count == t->name_room) {
    t->name_room = t->name_room ? 2 * t->name_room : 64;
    qj_str *grown = qj_alloc(p->a, t->name_room * sizeof *grown);
    if (t->name_count)
      memcpy(grown, t->names, t->name_count * sizeof *grown);
    t->names = grown;
    name_use *uses = qj_alloc(p->a, t->name_room * sizeof *uses);
    if (t->name_count)
      memcpy(uses, p->uses, t->name_count * sizeof *uses);
    p->uses = uses;
  }
  t->names[t->name_count] = name;
  return t->name_count++;
}

static void open_block(parser *p, block *b, qj_own **own) {
  *b = (block){.outer = p->block, .own = own, .number = ++p->blocks};
  p->block = b;
}

static void close_block(parser *p) {
  for (const mention *m = p->block->mentions; m; m = m->next)
    p->uses[m->symbol].open = m->outer;
  p->block = p->block->outer;
}

static void use_name(parser *p, const qj_node *name, bool assigns) {
  name_use *u = &p->uses[name->symbol];
  block *b = p->block;
  if (u->open && u->open->block == b->number)
    return;
  // The blocks in this one share its variable, whatever it holds.
  for (; u->own && u->own->block > b->number; u->own = u->own->before)
    u->own->hides = false;
  if (assigns && !b->branches && !u->open) {
    qj_own *own = qj_alloc(p->a, sizeof *own);
    *own = (qj_own){*b->own, u->own, name->symbol, b->number, true};
    *b->own = u->own = own;
  }
  mention *m = qj_alloc(p->a, sizeof *m);
  *m = (mention){b->mentions, u->open, name->symbol, b->number};
  b->mentions = u->open = m;
}

static void use_targets(parser *p, const qj_node *n, bool assigns) {
  for (uint32_t i = 0; i < n->arg_count; ++i) {
    bool whole = n->args[i]->kind == N_NAME;
    use_name(p, whole ? n->args[i] : n->args[i]->a, whole && assigns);
  }
}

static qj_node *new_name(parser *p) {
  static const char constants[] = "true false none True False None";
  qj_node *n = new_node(p, N_NAME);
  qj_str name = need_name(p, "a name");
  if (qj_listed(constants, name))
    qj_fail(p->a, n->line, "'%.*s' can't be assigned to", QJ_PRINT(name));
  n->value = qj_string(name);
  n->symbol = symbol_of(p, name);
  return n;
}

static qj_node *parse_expression(parser *p);
static qj_node *parse_or(parser *p);
static qj_node *parse_unary(parser *p, bool filters);

// One expression, or a tuple of them when commas follow.
static qj_node *parse_list(parser *p, bool if_else) {
  qj_node *first = if_else ? parse_expression(p) : parse_or(p), *last = first;
  if (!is(p, ","))
    return first;
  qj_node *n = new_node(p, N_TUPLE);
  n->a = first;
  while (take(p, ",")) {
    if (is(p, ")") || is(p, "=") || p->t->kind == T_TAG_END || p->t->kind == T_PRINT_END)
      break;
    last = last->next = if_else ? parse_expression(p) : parse_or(p);
  }
  return n;
}

// (1, x=2): arguments linked by next.
static qj_node *parse_arguments(parser *p) {
  qj_node *first = NULL, **last = &first;
  uint32_t count = 0;
  bool keywords = false;
  need(p, "(");
  while (!take(p, ")")) {
    if (first)
      need(p, ",");
    if (take(p, ")"))
      break;
    if (is(p, "*") || is(p, "**"))
      qj_fail(p->a, p->t->line, "passing on arguments with '*' isn't supported");
    if (++count > QJ_MAX_ARGUMENTS)
      qj_fail(p->a, p->t->line, "too many arguments");
    qj_node *n = new_node(p, N_CONST);
    n->value = qj_string(QJ_EMPTY);
    if (p->t->kind == T_NAME && p->t[1].kind == T_SYMBOL && qj_is(p->t[1].text, "=")) {
      n->value = qj_string(p->t->text);
      p->t += 2;
      keywords = true;
    } else if (keywords) {
      qj_fail(p->a, p->t->line, "a positional argument comes after a keyword argument");
    }
    n->a = parse_expression(p);
    *last = n;
    last = &n->next;
  }
  return first;
}

static bool is_given(const qj_node *n, uint32_t parameter) {
  for (uint32_t i = 0; i < n->arg_count; ++i)
    if (n->args[i]->symbol == parameter)
      return true;
  return false;
}

// Finds the parameter of the built-in that n uses for each argument.
static void bind_arguments(parser *p, qj_node *n, qj_node *arguments) {
  const qj_builtin *b = n->builtin;
  n->args = qj_alloc(p->a, QJ_MAX_PARAMS * sizeof *n->args);
  for (qj_node *arg = arguments; arg; arg = arg->next) {
    uint32_t i = 0;
    const char *param = b->params;
    qj_str name = {0};
    for (; *param; ++i) {
      param += *param == '!';
      name = (qj_str){param, NULL, strcspn(param, " ")};
      if (arg->value.s.len ? qj_same(name, arg->value.s) : i == n->arg_count)
        break;
      param += name.len;
      param += *param == ' ';
    }
    if (!*param && arg->value.s.len)
      qj_fail(p->a, n->line, "'%s' has no argument '%.*s' here", b->name, QJ_PRINT(arg->value.s));
    if (!*param)
      qj_fail(p->a, n->line, "too many arguments for '%s'", b->name);
    if (is_given(n, i))
      qj_fail(p->a, n->line, "'%s' gets its argument '%.*s' twice", b->name, QJ_PRINT(name));
    arg->symbol = i;
    n->args[n->arg_count++] = arg;
  }
  const char *param = b->params;
  for (uint32_t i = 0; *param; ++i) {
    if (*param == '!' && !is_given(n, i))
      qj_fail(p->a, n->line, "'%s' needs its argument '%.*s'", b->name,
              (int)strcspn(param + 1, " "), param + 1);
    param += strcspn(param, " ");
    param += *param == ' ';
  }
}

static const qj_builtin *need_filter(parser *p, uint32_t line, qj_str name) {
  const qj_builtin *b = qj_find_filter(name);
  if (!b)
    qj_fail(p->a, line, "the filter '%.*s' isn't supported", QJ_PRINT(name));
  return b;
}

static const qj_builtin *need_test(parser *p, uint32_t line, qj_str name) {
  const qj_builtin *b = qj_find_test(name);
  if (!b)
    qj_fail(p->a, line, "the test '%.*s' isn't supported", QJ_PRINT(name));
  return b;
}

// map('upper'), select('string'), selectattr('role', 'equalto', 'user'): the
// arguments name another filter or test, which gets the rest of them.
static void bind_inner(parser *p, qj_node *n, qj_node *arguments) {
  const qj_builtin *b = n->builtin;
  qj_node *rest = arguments;
  if (b->style == QJ_PER_ATTRIBUTE_TEST) {
    if (!rest || rest->value.s.len)
      qj_fail(p->a, n->line, "'%s' needs the name of an attribute", b->name);
    n->args = qj_alloc(p->a, QJ_MAX_PARAMS * sizeof *n->args);
    rest->symbol = 0;
    n->args[n->arg_count++] = rest;
    rest = rest->next;
  } else if (b->style == QJ_PER_FILTER && (!rest || rest->value.s.len)) {
    bind_arguments(p, n, arguments); // map(attribute='name')
    return;
  }
  if (!rest)
    return;
  if (rest->value.s.len || rest->a->kind != N_CONST || rest->a->value.kind != QJ_STRING)
    qj_fail(p->a, n->line, "'%s' needs the name of a %s, written out", b->name,
            b->style == QJ_PER_FILTER ? "filter" : "test");
  qj_node *inner = new_node(p, b->style == QJ_PER_FILTER ? N_FILTER : N_TEST);
  qj_str name = rest->a->value.s;
  inner->line = n->line;
  inner->builtin =
      inner->kind == N_FILTER ? need_filter(p, n->line, name) : need_test(p, n->line, name);
  if (inner->builtin->style != QJ_PLAIN)
    qj_fail(p->a, n->line, "'%s' inside '%s' isn't supported", inner->builtin->name, b->name);
  bind_arguments(p, inner, rest->next);
  n->b = inner;
}

static qj_node *parse_filter(parser *p, qj_node *input) {
  qj_node *n = new_node(p, N_FILTER);
  n->a = input;
  n->builtin = need_filter(p, n->line, need_name(p, "the name of a filter"));
  qj_node *arguments = is(p, "(") ? parse_arguments(p) : NULL;
  (n->builtin->style == QJ_PLAIN ? bind_arguments : bind_inner)(p, n, arguments);
  return n;
}

static qj_node *parse_primary(parser *p);
static qj_node *parse_postfix(parser *p, qj_node *n);

static qj_node *parse_test(parser *p, qj_node *input) {
  bool negate = take_word(p, "not");
  qj_node *n = new_node(p, N_TEST), *arguments = NULL;
  n->a = input;
  n->builtin = need_test(p, n->line, need_name(p, "the name of a test"));
  token_kind kind = p->t->kind;
  if (is(p, "(")) {
    arguments = parse_arguments(p);
  } else if (kind == T_STRING || kind == T_NUMBER || is(p, "[") || is(p, "{") ||
             (kind == T_NAME && !qj_listed("else or and", p->t->text))) {
    // "is divisibleby 3": one argument can do without parentheses.
    if (is_word(p, "is"))
      qj_fail(p->a, n->line, "tests can't be chained with 'is'");
    arguments = new_node(p, N_CONST);
    arguments->value = qj_string(QJ_EMPTY);
    arguments->a = parse_postfix(p, parse_primary(p));
  }
  bind_arguments(p, n, arguments);
  if (!negate)
    return n;
  qj_node *not = new_node(p, N_NOT);
  not->a = n;
  return not;
}

static qj_node *parse_call(parser *p, qj_node *callee) {
  uint32_t line = p->t->line;
  qj_node *arguments = parse_arguments(p);
  if (callee->kind == N_ATTRIBUTE) {
    qj_str name = callee->value.s;
    const qj_builtin *method = qj_find_method(name);
    if (method) {
      callee->kind = N_METHOD;
      callee->builtin = method;
      bind_arguments(p, callee, arguments);
      return callee;
    }
    if (qj_unsupported_method(name))
      qj_fail(p->a, line, "the method '%.*s' isn't supported", QJ_PRINT(name));
  }
  if (callee->kind == N_NAME && qj_listed("cycler joiner lipsum super", callee->value.s))
    qj_fail(p->a, line, "the function '%.*s' isn't supported", QJ_PRINT(callee->value.s));
  qj_node *n = new_node(p, N_CALL);
  n->line = line;
  n->a = callee;
  n->b = arguments;
  return n;
}

static qj_node *parse_subscript(parser *p, qj_node *value) {
  qj_node *n = new_node(p, N_ITEM);
  n->a = value;
  need(p, "[");
  if (!is(p, ":"))
    n->b = parse_expression(p);
  if (take(p, ":")) {
    n->kind = N_SLICE;
    if (!is(p, ":") && !is(p, "]"))
      n->c = parse_expression(p);
    if (take(p, ":") && !is(p, "]"))
      n->d = parse_expression(p);
  }
  need(p, "]");
  return n;
}

static qj_node *parse_postfix(parser *p, qj_node *n) {
  for (;;) {
    if (take(p, ".")) {
      qj_node *attribute = new_node(p, N_ATTRIBUTE);
      attribute->a = n;
      attribute->value = qj_string(need_name(p, "the name of an attribute"));
      if (n->kind == N_NAME && qj_is(n->value.s, "loop") &&
          qj_listed("changed cycle", attribute->value.s))
        qj_fail(p->a, n->line, "'loop.%.*s' isn't supported", QJ_PRINT(attribute->value.s));
      n = attribute;
    } else if (is(p, "[")) {
      n = parse_subscript(p, n);
    } else if (is(p, "(")) {
      n = parse_call(p, n);
    } else {
      return n;
    }
  }
}

static qj_node *parse_items(parser *p, const char *end) {
  qj_node *first = NULL, **last = &first;
  while (!take(p, end)) {
    if (first)
      need(p, ",");
    if (take(p, end))
      break;
    *last = parse_expression(p);
    last = &(*last)->next;
  }
  return first;
}

static qj_node *parse_dict(parser *p) {
  qj_node *n = new_node(p, N_DICT), **last = &n->a;
  while (!take(p, "}")) {
    if (n->a)
      need(p, ",");
    if (take(p, "}"))
      break;
    qj_node *pair = new_node(p, N_CONST);
    pair->a = parse_expression(p);
    need(p, ":");
    pair->b = parse_expression(p);
    *last = pair;
    last = &pair->next;
  }
  return n;
}

static qj_node *parse_primary(parser *p) {
  const token *t = p->t;
  qj_node *n = new_node(p, N_CONST);
  if (t->kind == T_NUMBER) {
    n->value = t->number;
    ++p->t;
  } else if (t->kind == T_STRING) {
    qj_str s = QJ_EMPTY; // strings side by side are one string
    for (; p->t->kind == T_STRING; ++p->t)
      s = qj_concat(p->a, s, p->t->text);
    n->value = qj_string(s);
  } else if (take_word(p, "true") || take_word(p, "True")) {
    n->value = qj_bool(true);
  } else if (take_word(p, "false") || take_word(p, "False")) {
    n->value = qj_bool(false);
  } else if (take_word(p, "none") || take_word(p, "None")) {
    n->value = (qj_value){.kind = QJ_NONE};
  } else if (t->kind == T_NAME) {
    if (p->macros && qj_listed("caller kwargs varargs", t->text))
      qj_fail(p->a, t->line, "'%.*s' in a macro isn't supported", QJ_PRINT(t->text));
    n = new_name(p);
    use_name(p, n, false);
    return n;
  } else if (take(p, "(")) {
    n = is(p, ")") ? new_node(p, N_TUPLE) : parse_list(p, true);
    need(p, ")");
  } else if (take(p, "[")) {
    n->kind = N_LIST;
    n->a = parse_items(p, "]");
  } else if (take(p, "{")) {
    n = parse_dict(p);
  } else {
    unexpected(p, "a value");
  }
  return n;
}

static qj_node *parse_unary(parser *p, bool filters) {
  enter(p);
  qj_node *n;
  if (is(p, "-") || is(p, "+")) {
    n = new_node(p, N_SIGN);
    n->op = (uint32_t)*p->t++->text.text;
    n->a = parse_unary(p, false);
  } else {
    n = parse_postfix(p, parse_primary(p));
  }
  while (filters)
    if (take(p, "|"))
      n = parse_filter(p, n);
    else if (take_word(p, "is"))
      n = parse_test(p, n);
    else if (is(p, "("))
      n = parse_call(p, n);
    else
      break;
  if (is(p, "**"))
    qj_fail(p->a, p->t->line, "the operator '**' isn't supported");
  --p->depth;
  return n;
}

static qj_node *new_binary(parser *p, qj_node *left, uint32_t op) {
  qj_node *n = new_node(p, N_BINARY);
  n->a = left;
  n->op = op;
  return n;
}

static qj_node *parse_product(parser *p) {
  qj_node *n = parse_unary(p, true);
  while (is(p, "*") || is(p, "/") || is(p, "//") || is(p, "%")) {
    n = new_binary(p, n, is(p, "//") ? 'd' : (uint32_t)*p->t->text.text);
    ++p->t;
    n->b = parse_unary(p, true);
  }
  return n;
}

static qj_node *parse_concat(parser *p) {
  qj_node *first = parse_product(p), *last = first;
  if (!is(p, "~"))
    return first;
  qj_node *n = new_node(p, N_CONCAT);
  n->a = first;
  while (take(p, "~"))
    last = last->next = parse_product(p);
  return n;
}

static qj_node *parse_sum(parser *p) {
  qj_node *n = parse_concat(p);
  while (is(p, "+") || is(p, "-")) {
    n = new_binary(p, n, (uint32_t)*p->t->text.text);
    ++p->t;
    n->b = parse_concat(p);
  }
  return n;
}

static uint32_t take_comparison(parser *p) {
  static const char symbols[][3] = {"==", "!=", "<", "<=", ">", ">="};
  for (uint32_t i = 0; i < sizeof symbols / sizeof *symbols; ++i)
    if (take(p, symbols[i]))
      return QJ_EQ + i;
  if (take_word(p, "in"))
    return QJ_IN;
  if (is_word(p, "not") && p->t[1].kind == T_NAME && qj_is(p->t[1].text, "in")) {
    p->t += 2;
    return QJ_NOT_IN;
  }
  return 0;
}

static qj_node *parse_comparison(parser *p) {
  qj_node *left = parse_sum(p), *n = NULL, **last = NULL;
  for (uint32_t op; (op = take_comparison(p));) {
    if (!n) {
      n = new_node(p, N_COMPARE);
      n->a = left;
      last = &n->b;
    }
    qj_node *right = new_node(p, N_COMPARE);
    right->op = op;
    right->a = parse_sum(p);
    *last = right;
    last = &right->next;
  }
  return n ? n : left;
}

static qj_node *parse_not(parser *p) {
  if (!is_word(p, "not"))
    return parse_comparison(p);
  enter(p);
  qj_node *n = new_node(p, N_NOT);
  ++p->t;
  n->a = parse_not(p);
  --p->depth;
  return n;
}

static qj_node *parse_and(parser *p) {
  qj_node *left = parse_not(p);
  while (take_word(p, "and")) {
    qj_node *n = new_node(p, N_AND);
    n->a = left;
    n->b = parse_not(p);
    left = n;
  }
  return left;
}

static qj_node *parse_or(parser *p) {
  qj_node *left = parse_and(p);
  while (take_word(p, "or")) {
    qj_node *n = new_node(p, N_OR);
    n->a = left;
    n->b = parse_and(p);
    left = n;
  }
  return left;
}

static qj_node *parse_expression(parser *p) {
  enter(p);
  qj_node *value = parse_or(p);
  while (take_word(p, "if")) {
    qj_node *n = new_node(p, N_IF_ELSE);
    n->b = value;
    n->a = parse_or(p);
    n->c = take_word(p, "else") ? parse_expression(p) : NULL;
    value = n;
  }
  --p->depth;
  return value;
}

static qj_node *parse_statement(parser *p);

// Statements up to a tag named in ends, which is left unread. A NULL ends
// means the whole template.
static qj_node *parse_body(parser *p, const char *ends) {
  qj_node *first = NULL, **last = &first;
  uint32_t line = p->t->line;
  enter(p);
  for (; p->t->kind != T_END; last = &(*last)->next) {
    if (p->t->kind == T_TEXT) {
      *last = new_node(p, N_TEXT);
      (*last)->value = qj_string(p->t++->text);
    } else if (p->t->kind == T_PRINT) {
      ++p->t;
      qj_node *n = *last = new_node(p, N_PRINT);
      n->a = parse_list(p, true);
      need_end(p, T_PRINT_END);
    } else {
      if (ends && p->t[1].kind == T_NAME && qj_listed(ends, p->t[1].text))
        break;
      ++p->t;
      *last = parse_statement(p);
    }
  }
  if (ends && p->t->kind == T_END) {
    const char *space = strrchr(ends, ' ');
    qj_fail(p->a, line, "'%s' is missing", space ? space + 1 : ends);
  }
  --p->depth;
  return first;
}

// The tag that ended a body. The parser stands after its name.
static bool take_tag(parser *p, const char *name) {
  if (!qj_is(p->t[1].text, name))
    return false;
  p->t += 2;
  return true;
}

static qj_node *parse_if(parser *p) {
  qj_node *first = new_node(p, N_IF), *n = first;
  ++p->block->branches;
  for (;;) {
    n->a = parse_list(p, false);
    need_end(p, T_TAG_END);
    n->b = parse_body(p, "elif else endif");
    if (!take_tag(p, "elif"))
      break;
    n = n->c = new_node(p, N_IF);
  }
  if (take_tag(p, "else")) {
    need_end(p, T_TAG_END);
    n->c = parse_body(p, "endif");
  }
  --p->block->branches;
  take_tag(p, "endif");
  need_end(p, T_TAG_END);
  return first;
}

// x, or x, y, with or without parentheses. set also takes a namespace's ns.x.
static void parse_targets(parser *p, qj_node *n) {
  bool brackets = take(p, "(");
  n->args = qj_alloc(p->a, MAX_TARGETS * sizeof *n->args);
  do {
    if (n->arg_count && p->t->kind != T_NAME)
      break;
    if (n->arg_count == MAX_TARGETS)
      qj_fail(p->a, n->line, "too many variables to assign to");
    qj_node *target = new_name(p);
    if (target->symbol == QJ_LOOP_SYMBOL)
      qj_fail(p->a, target->line, "'loop' can't be assigned to");
    if (n->kind == N_SET && take(p, ".")) {
      qj_node *attribute = new_node(p, N_ATTRIBUTE);
      attribute->a = target;
      attribute->value = qj_string(need_name(p, "the name of an attribute"));
      target = attribute;
    }
    n->args[n->arg_count++] = target;
  } while (take(p, ","));
  if (brackets)
    need(p, ")");
}

static qj_node *parse_for(parser *p) {
  qj_node *n = new_node(p, N_FOR);
  parse_targets(p, n);
  if (!take_word(p, "in"))
    unexpected(p, "'in'");
  n->a = parse_list(p, false);
  block b;
  if (take_word(p, "if")) {
    open_block(p, &b, NULL);
    use_targets(p, n, false);
    n->d = parse_expression(p);
    close_block(p);
  }
  if (is_word(p, "recursive"))
    qj_fail(p->a, n->line, "recursive loops aren't supported");
  need_end(p, T_TAG_END);
  ++p->loops;
  open_block(p, &b, &n->own);
  use_targets(p, n, false);
  n->b = parse_body(p, "else endfor");
  close_block(p);
  --p->loops;
  if (take_tag(p, "else")) {
    need_end(p, T_TAG_END);
    open_block(p, &b, &n->own_else);
    n->c = parse_body(p, "endfor");
    close_block(p);
  }
  take_tag(p, "endfor");
  need_end(p, T_TAG_END);
  return n;
}

// A block whose output is captured, so break and continue can't leave it.
static qj_node *parse_captured(parser *p, const char *end) {
  uint32_t loops = p->loops;
  p->loops = 0;
  need_end(p, T_TAG_END);
  qj_node *body = parse_body(p, end);
  p->loops = loops;
  take_tag(p, end);
  need_end(p, T_TAG_END);
  return body;
}

static qj_node *parse_set(parser *p) {
  qj_node *n = new_node(p, N_SET);
  parse_targets(p, n);
  if (take(p, "=")) {
    n->a = parse_list(p, true);
    need_end(p, T_TAG_END);
    use_targets(p, n, true);
    return n;
  }
  if (is(p, "|"))
    qj_fail(p->a, n->line, "'set' with a filter isn't supported");
  n->kind = N_SET_BLOCK;
  use_targets(p, n, true);
  block b;
  open_block(p, &b, &n->own);
  n->b = parse_captured(p, "endset");
  close_block(p);
  return n;
}

static qj_node *parse_macro(parser *p) {
  qj_node *n = new_name(p);
  n->kind = N_MACRO;
  use_name(p, n, true);
  block b;
  open_block(p, &b, &n->own);
  n->args = qj_alloc(p->a, QJ_MAX_ARGUMENTS * sizeof *n->args);
  need(p, "(");
  while (!take(p, ")")) {
    if (n->arg_count)
      need(p, ",");
    if (n->arg_count == QJ_MAX_ARGUMENTS)
      qj_fail(p->a, n->line, "too many parameters");
    qj_node *param = n->args[n->arg_count++] = new_name(p);
    use_name(p, param, false);
    if (take(p, "="))
      param->a = parse_expression(p);
  }
  ++p->macros;
  n->b = parse_captured(p, "endmacro");
  close_block(p);
  --p->macros;
  return n;
}

static qj_node *parse_statement(parser *p) {
  uint32_t line = p->t->line;
  qj_str tag = need_name(p, "the name of a tag");
  if (qj_is(tag, "if"))
    return parse_if(p);
  if (qj_is(tag, "for"))
    return parse_for(p);
  if (qj_is(tag, "set"))
    return parse_set(p);
  if (qj_is(tag, "macro"))
    return parse_macro(p);
  if (qj_is(tag, "generation")) {
    qj_node *n = new_node(p, N_SCOPE);
    block b;
    open_block(p, &b, &n->own);
    n->b = parse_captured(p, "endgeneration");
    close_block(p);
    return n;
  }
  if (!qj_listed("break continue", tag))
    qj_fail(p->a, line, "the tag '%.*s' isn't supported", QJ_PRINT(tag));
  if (!p->loops)
    qj_fail(p->a, line, "'%.*s' outside a loop", QJ_PRINT(tag));
  qj_node *n = new_node(p, qj_is(tag, "break") ? N_BREAK : N_CONTINUE);
  need_end(p, T_TAG_END);
  return n;
}

static void parse(qj_template *t, const char *source, size_t len) {
  json_t *text = json_stringn(source, len); // checks the UTF-8
  json_decref(text);
  if (!text)
    qj_fail(&t->arena, 0, "the template isn't UTF-8 text");
  parser p = {.a = &t->arena, .template = t, .t = lex(&t->arena, source, len)};
  symbol_of(&p, (qj_str){"loop", NULL, 4}); // QJ_LOOP_SYMBOL
  block b;
  open_block(&p, &b, &t->own);
  t->body = parse_body(&p, NULL);
}

qj_template *qj_parse(const char *source, size_t len, char *error, size_t error_size) {
  qj_template *t = calloc(1, sizeof *t);
  if (!t) {
    snprintf(error, error_size, "out of memory");
    return NULL;
  }
  t->arena.limit = (size_t)64 << 20;
  t->arena.error = error;
  t->arena.error_size = error_size;
  if (setjmp(t->arena.trap)) {
    qj_free(t);
    return NULL;
  }
  parse(t, source, len);
  return t;
}

void qj_free(qj_template *t) {
  if (t)
    qj_arena_free(&t->arena);
  free(t);
}

int qj_mentions(const qj_template *t, const char *variable) {
  for (uint32_t i = 0; i < t->name_count; ++i)
    if (qj_is(t->names[i], variable))
      return 1;
  return 0;
}
