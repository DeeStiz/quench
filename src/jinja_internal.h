// Shared by the parser, the evaluator and the built-ins behind src/jinja.h.
#ifndef QUENCH_JINJA_INTERNAL_H
#define QUENCH_JINJA_INTERNAL_H

#include "chat.h"
#include "jinja.h"

#include <setjmp.h>
#include <stdbool.h>

// The memory of one parse or one render, freed in one go. Every error, running
// out of memory included, goes through qj_fail(), which jumps back to the entry
// point. So none of the functions below return a failure.
typedef struct qj_block qj_block;
typedef struct {
  qj_block *small, *large, *strings;
  size_t used, limit;
  uint32_t level, keep; // see qj_begin()
  struct qj_marks {
    uint8_t *marks;
    size_t len;
  } marks[2]; // runs of 0 and of 1 for borrowed text
  uint64_t steps; // work done so far
  qc_buf scratch; // text being written as JSON or repr()
  char *error;
  size_t error_size;
  jmp_buf trap;
} qj_arena;

void *qj_alloc(qj_arena *a, size_t size); // zeroed
void qj_arena_free(qj_arena *a);

// Templates go through the whole conversation for every message, so each pass
// of a loop frees what it allocated. A pass is between qj_begin() and qj_end().
// Memory that something older starts to refer to has to stay: qj_keep() takes
// the level, which is the number of running loops, at which that was made.
typedef struct {
  qj_block *small, *large, *strings;
  size_t small_used, strings_used;
  uint32_t keep;
} qj_mark;
qj_mark qj_begin(qj_arena *a);
void qj_end(qj_arena *a, const qj_mark *m);
void qj_keep(qj_arena *a, uint32_t level);
// Counts work and fails when a render does too much of it. One step is an
// expression, a comparison, or 64 bytes allocated or copied.
void qj_spend(qj_arena *a, uint32_t line, uint64_t steps);
// Line 0 leaves the "line N: " out.
[[noreturn, gnu::format(printf, 3, 4)]] void qj_fail(qj_arena *a, uint32_t line,
                                                     const char *format, ...);

// UTF-8 text with a mark for each byte: 1 when it came from qj_input.data.
// Strings never change, so parts of them share memory.
typedef struct {
  const char *text;
  const uint8_t *mark;
  size_t len;
} qj_str;
#define QJ_EMPTY ((qj_str){"", (const uint8_t *)"", 0})
// For "%.*s" in a message, cut between two characters when s is long.
int qj_shown(qj_str s);
#define QJ_PRINT(s) qj_shown(s), (s).text

typedef enum {
  QJ_MISSING,   // an argument that wasn't given
  QJ_UNDEFINED, // s: the name that was looked up, if it was one
  QJ_NONE,
  QJ_BOOL,
  QJ_INT,
  QJ_FLOAT,
  QJ_STRING,
  QJ_LIST,
  QJ_DICT,
  QJ_NAMESPACE, // dict: its attributes
  QJ_LOOP,
  QJ_MACRO,
  QJ_FUNCTION, // i: which one
  QJ_METHOD,   // a method that is looked at, not called: always true
} qj_kind;

typedef struct {
  qj_kind kind;
  bool markup; // the result of |safe
  union {
    bool b;
    int64_t i;
    double f;
    qj_str s;
    struct qj_list *list;
    struct qj_dict *dict;
    struct qj_loop *loop;
    struct qj_macro *macro;
  };
} qj_value;

typedef enum {
  QJ_ARRAY,
  QJ_TUPLE,
  QJ_RANGE,
  QJ_VIEW,   // dict.keys() and items(): can't be indexed, compare as sets
  QJ_VALUES, // dict.values(): can't be indexed, only equal to itself
  QJ_STREAM, // what map, select and the like return: has no length, read once
} qj_form;
typedef struct qj_list {
  qj_value *items;
  size_t count, room; // room above count is for this list alone to grow into
  qj_form form;
  bool shared; // a stream that a loop or another stream may have read part of
} qj_list;

typedef struct qj_dict {
  qj_str *keys;
  qj_value *values;
  size_t count, room;
  uint32_t level; // of a namespace, the only kind that changes
} qj_dict;

typedef enum {
  // Expressions
  N_CONST,     // value
  N_NAME,      // symbol
  N_LIST,      // a: items, linked by next
  N_TUPLE,     // a: items
  N_DICT,      // a: pairs, each with key a and value b
  N_ATTRIBUTE, // a.value
  N_ITEM,      // a[b]
  N_SLICE,     // a[b:c:d], where b, c and d can be NULL
  N_CALL,      // a(b), with arguments linked by next: expression a, keyword value
  N_METHOD,    // a.builtin(args)
  N_FILTER,    // a|builtin(args); b: the filter or test that map and select apply
  N_TEST,      // a is builtin(args)
  N_NOT,
  N_SIGN, // op is '-' or '+'
  N_AND,
  N_OR,
  N_BINARY,  // op is '+', '-', '*', '/', '%', or 'd' for //
  N_CONCAT,  // a ~ next ~ ...
  N_COMPARE, // a, then b linked by next: op, right side a
  N_IF_ELSE, // b if a else c
  // Statements, linked by next
  N_TEXT,      // value
  N_PRINT,     // {{ a }}
  N_IF,        // a: condition, b: body, c: else
  N_FOR,       // args: targets, a: items, d: condition, b: body, c: else
  N_SET,       // args: targets, a: value
  N_SET_BLOCK, // args: target, b: body
  N_MACRO,     // symbol, value: name, args: parameters with default a, b: body
  N_SCOPE,     // b: body of {% generation %}
  N_BREAK,
  N_CONTINUE,
} qj_node_kind;

typedef enum { QJ_EQ = 1, QJ_NE, QJ_LT, QJ_LE, QJ_GT, QJ_GE, QJ_IN, QJ_NOT_IN } qj_comparison;

// A variable that a block assigns before anything else mentions it. Inner blocks
// that run before the assignment find it undefined. When no outer block mentions
// the name, that hides a value of the request.
typedef struct qj_own {
  struct qj_own *next, *before; // of the block; the last one of this name
  uint32_t symbol, block;
  bool hides;
} qj_own;

typedef struct qj_node qj_node;
struct qj_node {
  qj_node_kind kind;
  uint32_t line, op, symbol;
  qj_value value;
  qj_node *a, *b, *c, *d, *next;
  const struct qj_builtin *builtin;
  // arg_count arguments as written, each with its parameter's place as its
  // symbol and the expression in a; or targets.
  qj_node **args;
  uint32_t arg_count;
  qj_own *own, *own_else; // of b and c, when they are blocks
};

enum { QJ_LOOP_SYMBOL = 0 }; // "loop" is the first name of every template
struct qj_template {
  qj_arena arena;
  qj_node *body;
  qj_own *own;
  qj_str *names; // of variables, by symbol
  uint32_t name_count, name_room;
};

typedef struct qj_variable {
  struct qj_variable *next;
  uint32_t symbol;
  qj_value value;
} qj_variable;
typedef struct qj_scope {
  struct qj_scope *outer;
  qj_variable *variables;
  bool over; // the pass of a loop that has ended
} qj_scope;
typedef struct qj_macro {
  const qj_node *node;
  qj_scope *scope; // where it was defined
} qj_macro;

typedef struct {
  uint32_t level;
  char *text;
  uint8_t *mark;
  size_t len, room;
} qj_builder;

typedef struct {
  qj_arena arena;
  const qj_template *t;
  qj_scope *scope;
  qj_builder *out;
  time_t now;
  uint32_t depth;
  bool lazy; // running a filter that Jinja2 runs only when its result is read
  bool done;
} qj_state;

// A filter, test or method. in is the value on its left.
enum { QJ_MAX_PARAMS = 4 };
typedef qj_value qj_function(qj_state *r, const qj_node *n, qj_value in, const qj_value *args);
typedef struct qj_builtin {
  const char *name;
  qj_function *run;
  const char *params; // in order, the required ones after a '!'
  enum { QJ_PLAIN, QJ_PER_FILTER, QJ_PER_TEST, QJ_PER_ATTRIBUTE_TEST } style;
  qj_kind of; // methods: the type that has it
} qj_builtin;
const qj_builtin *qj_find_filter(qj_str name);
const qj_builtin *qj_find_test(qj_str name);
const qj_builtin *qj_find_method(qj_str name);
// A Python method of a JSON type that templates can't call here.
bool qj_unsupported_method(qj_str name);
// range, namespace and the like, by number; NULL after the last.
const char *qj_function_name(uint32_t i);
typedef struct {
  qj_str name; // empty for a positional argument
  qj_value value;
} qj_argument;
enum { QJ_MAX_ARGUMENTS = 16 };
qj_value qj_call_function(qj_state *r, const qj_node *n, int64_t function, const qj_argument *args,
                          uint32_t count);

// Text
bool qj_is(qj_str s, const char *word);
bool qj_listed(const char *words, qj_str s); // words are separated by spaces
bool qj_same(qj_str x, qj_str y);
int qj_order(qj_str x, qj_str y);
qj_str qj_copy(qj_arena *a, const char *text, size_t len, uint8_t mark);
qj_str qj_borrow(qj_arena *a, const char *text, size_t len, uint8_t mark); // text has to stay
qj_str qj_part(qj_str s, size_t from, size_t to);
qj_str qj_concat(qj_arena *a, qj_str x, qj_str y);
enum { QJ_LEFT = 1, QJ_RIGHT = 2 };
// Without the characters in chars at the given ends; NULL means whitespace.
// Only a search in chars is charged for.
qj_str qj_strip(qj_arena *a, qj_str s, const qj_str *chars, int sides);
size_t qj_find(qj_str s, qj_str part, size_t from); // SIZE_MAX when it isn't there
// Charges for finding part anywhere in s. A C library may compare all of part
// at every place.
void qj_spend_search(qj_arena *a, uint32_t line, qj_str s, qj_str part);
size_t qj_width(const char *s, size_t len);         // bytes in the character at s
uint32_t qj_code_point(const char *s, size_t width);
size_t qj_characters(qj_str s);
size_t qj_offset(qj_str s, size_t character);
size_t qj_utf8(uint32_t c, char out[4]);
void qj_put(qj_arena *a, qj_builder *b, qj_str s);
qj_str qj_built(const qj_builder *b);

// Values
qj_value qj_string(qj_str s);
qj_value qj_bool(bool b);
qj_value qj_int(int64_t i);
qj_value qj_undefined(qj_str name);
qj_value qj_new_list(qj_arena *a, size_t count, qj_form form); // items to be filled in
void qj_append(qj_arena *a, qj_list *l, qj_value v); // to a list that is being made
qj_value qj_add_lists(qj_arena *a, qj_list *x, const qj_list *y);
qj_value qj_pair(qj_arena *a, qj_value x, qj_value y);
qj_value qj_from_json(qj_arena *a, const json_t *v, uint8_t mark);
qj_value *qj_get(qj_arena *a, const qj_dict *d, qj_str key); // NULL when it isn't there
void qj_set(qj_arena *a, qj_dict *d, qj_str key, qj_value value);
[[noreturn]] void qj_fail_undefined(qj_arena *a, uint32_t line, qj_value v);
bool qj_as_int(qj_value v, int64_t *out); // int or bool
bool qj_truth(qj_value v);
bool qj_equal(qj_arena *a, uint32_t line, qj_value x, qj_value y);
int qj_compare(qj_arena *a, uint32_t line, qj_value x, qj_value y);
const char *qj_type(qj_value v);
qj_str qj_text(qj_arena *a, uint32_t line, qj_value v); // Python's str()
typedef struct {
  int64_t indent; // -1 for one line
  qj_str item, key;
  bool sort_keys;
} qj_json_style;
qj_str qj_json(qj_arena *a, uint32_t line, qj_value v, const qj_json_style *style);

// Evaluation
qj_value qj_eval(qj_state *r, const qj_node *n);
qj_value qj_apply(qj_state *r, const qj_node *n, qj_value in); // a filter or test on in
void qj_check_lazy(qj_state *r, const qj_node *n, qj_value v);
void qj_arguments(qj_state *r, const qj_node *n, qj_value args[QJ_MAX_PARAMS]);
qj_value qj_attribute(qj_state *r, const qj_node *n, qj_value v, qj_str name);
qj_value qj_item(qj_state *r, const qj_node *n, qj_value v, qj_value key);
qj_list qj_items(qj_state *r, const qj_node *n, qj_value v); // what a for loop visits
// qj_items() empties a stream. When only some of its items were taken:
void qj_put_back(qj_value v, qj_list items, size_t taken);
void qj_check_key(qj_state *r, const qj_node *n, qj_value v); // as Python's hash()
bool qj_share(qj_value v); // it's read bit by bit from now on. False if v is no stream
bool qj_contains(qj_state *r, const qj_node *n, qj_value v, qj_value item);

#endif
