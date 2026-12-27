// Shared by the files of the JSON Schema compiler: json_grammar.c (schemas),
// json_index.c, json_string.c, json_number.c and json_pattern.c.
#ifndef QUENCH_JSON_INTERNAL_H
#define QUENCH_JSON_INTERNAL_H

#include "json_grammar.h"

struct qjs_builder {
  qg_grammar *g;
  // Strings are written in one of three ways:
  //   JSON     stop is NULL: quoted, with escapes.
  //   marked   mark is a token, which opens and closes a string without
  //            escapes; stop is its spelling (Gemma 4).
  //   plain    only while qjs_members compiles a value: no quotes or escapes,
  //            up to the text stop, which also ends every other value.
  const char *stop;
  uint32_t mark;
  const char *never; // JSON: text that no string contains as it stands, or NULL
  // plain: the reader of qjs_tags and the schema it knows, and whether it takes
  // quotes off a string.
  json_t *(*read)(const char *text, size_t len, const json_t *schema);
  const json_t *member;
  int quotes, unseen; // unseen: the reader does not find the members' schemas
  uint32_t text, texts;
  uint32_t space, any, any_object, any_array, string, plain;
  const char *plain_stop; // the stop of the rule plain
  uint32_t tail1, tail2, tail3, after_e0, after_ed, after_f0, after_f4, escape;
  // The schema being compiled.
  const json_t *root;
  json_t *no_members, *anything; // schemas of an object
  int relax, failed, depth;
  int own_document; // inside a schema with its own "$id"
  int no_call; // see qjs_no_call
  int outermost; // no_call, and the schema describes the whole value, not a part of it
  char *error;
  size_t error_size;
  char *path;
  size_t path_len, path_cap;
  struct qjs_known *seen;
  uint32_t *buckets;
  uint32_t seen_count, seen_cap;
  // Work that adds no places, which QG_MAX_PLACES therefore does not limit.
  uint32_t pattern_steps, ref_steps;
  uint32_t apart; // the last text that tells_apart looked at
};

static inline int qjs_is_plain(const qjs_builder *b) { return b->stop && b->mark == QG_NONE; }

const json_t *qjs_follow_refs(qjs_builder *b, const json_t *schema);
int qjs_type_allows(const json_t *schema, const json_t *v);

// ---- json_index.c -----------------------------------------------------------

// Reserve a new rule (1), return the one already reserved (0), or -1 on failure.
int qjs_index_rule(qjs_builder *b, const json_t *schema, uint32_t *rule);
void qjs_clear_index(qjs_builder *b);
int qjs_names_it(const json_t *list, const char *name);
// On entry first is zero for all rows. On return first and next form
// ordered lists of choices that may overlap.
typedef struct {
  const json_t *schema;
  uint32_t first, next;
} qjs_group;
void qjs_group_choices(qjs_builder *b, qjs_group *rows, uint32_t n);
// A const takes precedence over an enum. Both may be present.
static inline size_t qjs_value_count(const json_t *schema) {
  return json_object_get(schema, "const") ? 1 : json_array_size(json_object_get(schema, "enum"));
}
int qjs_same_value(const json_t *x, const json_t *y);
// True if the const/enum constraints have no common value, -1 on failure.
int qjs_disjoint(qjs_builder *b, const json_t *x, const json_t *y);

// ---- json_string.c -----------------------------------------------------------

void qjs_prepare_strings(qjs_builder *b); // the rules other strings share
uint32_t qjs_range(qg_grammar *g, uint8_t lo, uint8_t hi, uint32_t next);
uint32_t qjs_rule_of(qg_grammar *g, uint32_t start);
// What opens and what closes a string.
uint32_t qjs_open(qjs_builder *b, uint32_t next);
uint32_t qjs_close(qjs_builder *b, uint32_t next);
// One character of a string, continuing at next, or what closes the string,
// continuing at end. Either may be QG_NONE. Without quotes, the first byte of
// what closes the string stands for nothing else.
uint32_t qjs_character(qjs_builder *b, uint32_t next, uint32_t end);
// One character outside ASCII.
uint32_t qjs_beyond_ascii(qjs_builder *b, uint32_t next);
// The rest of a string of min to max characters, from after what opens it.
// max is at most qjs_longest, or UINT32_MAX for any length.
uint32_t qjs_string_rest(qjs_builder *b, uint32_t min, uint32_t max, uint32_t next);
uint32_t qjs_longest(const qjs_builder *b);

// ---- json_number.c -----------------------------------------------------------

// Any number between the bounds, NULL for none. open leaves the bound itself
// out. QG_NONE with a reason when there is none or a bound cannot be written.
uint32_t qjs_number(qg_grammar *g, const double *lo, int lo_open, const double *hi, int hi_open,
                   int whole, uint32_t next, const char **why);

// ---- json_pattern.c ----------------------------------------------------------

// The inside of a string that matches an ECMA-262 regular expression, from
// after what opens it to after what closes it. QG_NONE with a reason when the
// expression uses something unsupported.
uint32_t qjs_pattern(qjs_builder *b, const char *pattern, size_t len, uint32_t next,
                    const char **why);

#endif
