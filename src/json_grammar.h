// JSON Schema to grammar rules, for constrained decoding (src/json_grammar.c).
//
// The text a rule accepts is always valid under the schema, but a rule may
// accept less than the schema allows: properties come in the order they are
// declared, names the schema does not declare appear only when it sets
// additionalProperties, blank space is limited, and numbers are at most 16
// digits long. docs/server-api.md lists the supported keywords.
#ifndef QUENCH_JSON_GRAMMAR_H
#define QUENCH_JSON_GRAMMAR_H

#include "grammar.h"

#include <jansson.h>

typedef struct qjs_builder qjs_builder;

// Shares common rules (strings, blank space) between the schemas of one
// grammar. mark is QG_NONE for JSON. Gemma 4 writes values with bare names and
// with strings between two tokens instead: mark is that token, spelled its text.
// Without a mark, spelled is NULL or a text that no JSON string contains as it
// stands, because the reader takes it for the end of the value.
// The builder and every schema must outlive their use, not the run.
qjs_builder *qjs_new(qg_grammar *g, uint32_t mark, const char *spelled);
void qjs_free(qjs_builder *b);

// The rule for one JSON value that satisfies schema, or QG_NONE with a reason
// such as `"not" is not supported (at #/properties/name)`. With relax, a part
// that cannot be enforced accepts more than it should instead of failing.
uint32_t qjs_schema(qjs_builder *b, const json_t *schema, int relax, char *error,
                   size_t error_size);
uint32_t qjs_any_object(qjs_builder *b);
// With on, the value of qjs_schema is never an object that has both a "name" and
// "parameters" or "arguments", which Llama's reader would take for a tool call.
void qjs_no_call(qjs_builder *b, int on);
// The rule for a function's arguments as one JSON object. schema is its
// "parameters"; without one there are no arguments. sorted puts the object's
// own members in the order of their names.
uint32_t qjs_object(qjs_builder *b, const json_t *schema, int sorted, int relax, char *error,
                   size_t error_size);
// Nothing, one space, or a new line and its indentation.
uint32_t qjs_space(qjs_builder *b);

// How a reply writes an object one member at a time, as XML-like tool calls
// do: before NAME after VALUE stop end. Strings stand as they are, without
// quotes or escapes, and other values as JSON. The first stop after a value's
// beginning ends it.
typedef struct {
  const char *before, *after, *stop, *end;
  // A name as it is written, for the caller to free, or NULL if it cannot be.
  // Without this function a name stands as it is.
  char *(*name)(const char *name);
  // What the reader of the reply makes of a member's text: a new reference.
  // schema is the member's own, or NULL when the reader cannot find it. Text
  // that it would take for something else is never written.
  json_t *(*read)(const char *text, size_t len, const json_t *schema);
} qjs_tags;

// A function's arguments (as in qjs_object) one by one, then next. QG_NONE with
// a reason as in qjs_schema.
uint32_t qjs_members(qjs_builder *b, const json_t *schema, const qjs_tags *tags, int relax,
                    uint32_t next, char *error, size_t error_size);

#endif
