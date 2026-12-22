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

typedef struct qj_builder qj_builder;

// Shares common rules (strings, blank space) between the schemas of one
// grammar. mark is QG_NONE for JSON. Gemma 4 writes values with bare names and
// with strings between two tokens instead: mark is that token, spelled its text.
// The builder and every schema must outlive their use, not the run.
qj_builder *qj_new(qg_grammar *g, uint32_t mark, const char *spelled);
void qj_free(qj_builder *b);

// The rule for one JSON value that satisfies schema, or QG_NONE with a reason
// such as `"not" is not supported (at #/properties/name)`. With relax, a part
// that cannot be enforced accepts more than it should instead of failing.
uint32_t qj_schema(qj_builder *b, const json_t *schema, int relax, char *error,
                   size_t error_size);
uint32_t qj_any_object(qj_builder *b);
// The rule for a function's arguments as one JSON object. schema is its
// "parameters"; without one there are no arguments. sorted puts the object's
// own members in the order of their names.
uint32_t qj_object(qj_builder *b, const json_t *schema, int sorted, int relax, char *error,
                   size_t error_size);
// Nothing, one space, or a new line and its indentation.
uint32_t qj_space(qj_builder *b);

// How a reply writes an object one member at a time, as XML-like tool calls
// do: before NAME after VALUE stop end. Strings stand as they are, without
// quotes or escapes, and other values as JSON. The first stop after a value's
// beginning ends it.
typedef struct {
  const char *before, *after, *stop, *end;
  // A name as it is written, for the caller to free, or NULL if it cannot be.
  // Without this function a name stands as it is.
  char *(*name)(const char *name);
  // What the reader of the reply makes of a declared member's text, whose
  // schema this is. A type: only that type, null and strings can be written.
  // "": any type the schema lists. NULL: it reads any JSON value and takes the
  // rest as text, so most strings need quotes. Undeclared members are read
  // that way too.
  const char *(*kind)(const json_t *schema);
} qj_tags;

// A function's arguments (as in qj_object) one by one, then next. QG_NONE with
// a reason as in qj_schema.
uint32_t qj_members(qj_builder *b, const json_t *schema, const qj_tags *tags, int relax,
                    uint32_t next, char *error, size_t error_size);

#endif
