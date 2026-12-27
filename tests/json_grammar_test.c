// The grammar machine and the JSON Schema compiler, without a model. With
// "sample COUNT", reads one schema per line and prints COUNT random texts that
// each one accepts, for tests/json_grammar_test.py to check on its own terms.
#include "../src/json_grammar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_checks, g_failures;

static void check(int ok, const char *what, const char *detail) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    fprintf(stderr, "FAIL %s: %s\n", what, detail);
  }
}

typedef struct {
  qg_grammar *g;
  qg_run *r;
  qg_state at, next;
  char error[256];
} machine;

static void close_machine(machine *m) {
  qg_state_free(&m->at);
  qg_state_free(&m->next);
  qg_run_free(m->r);
  qg_free(m->g);
}

enum { MARKER = 7 }; // a special token of the test vocabulary, \7 in texts

typedef enum {
  JSON,
  TAGGED, // the members of an object, between tags
  MARKED, // Gemma 4's: bare names, and strings between two MARKERs
  SORTED, // a function's arguments as JSON, by name
  GUARDED, // JSON whose strings never contain "</p>" as it stands
} form;

// What the shared tool-call reader makes of a value (chat.c).
static const char *kind_of(const json_t *schema) {
  const json_t *type = json_object_get(schema, "type"), *v;
  size_t i;
  if (json_is_string(type))
    return json_string_value(type);
  json_array_foreach((json_t *)type, i, v)
    if (strcmp(json_string_value(v), "null"))
      return json_string_value(v);
  json_array_foreach(json_object_get(schema, "anyOf"), i, v) {
    const char *kind = kind_of(v);
    if (kind && strcmp(kind, "null"))
      return kind;
  }
  return json_is_string(json_array_get(json_object_get(schema, "enum"), 0)) ? "string" : NULL;
}

static json_t *read_value(const char *text, size_t len, const json_t *schema) {
  const char *kind = schema ? kind_of(schema) : NULL;
  char *spelled = schema ? json_dumps(schema, JSON_ENCODE_ANY) : NULL;
  int nullable = spelled && strstr(spelled, "null");
  json_t *v = json_loadb(text, len, JSON_DECODE_ANY, NULL);
  free(spelled);
  if (v && (!kind || (json_is_null(v) && nullable) || (json_is_integer(v) && !strcmp(kind, "integer")) ||
            (json_is_number(v) && !strcmp(kind, "number")) || (json_is_boolean(v) && !strcmp(kind, "boolean")) ||
            (json_is_array(v) && !strcmp(kind, "array")) || (json_is_object(v) && !strcmp(kind, "object"))))
    return v;
  json_decref(v);
  return json_stringn(text, len);
}

static int open_as(machine *m, form as, const char *schema, int relax) {
  static const qjs_tags tags = {"<p=", ">\n", "\n</p>", "\n", NULL, read_value};
  *m = (machine){.g = qg_new()};
  json_error_t e;
  json_t *json = json_loads(schema, JSON_DECODE_ANY, &e);
  if (!json) {
    fprintf(stderr, "bad test schema: %s\n%s\n", e.text, schema);
    exit(2);
  }
  qjs_builder *b = as == MARKED ? qjs_new(m->g, MARKER, "<|\"|>")
                              : qjs_new(m->g, QG_NONE, as == GUARDED ? "</p>" : NULL);
  uint32_t rule = QG_NONE;
  if (as == TAGGED) {
    uint32_t start = qjs_members(b, json, &tags, relax, QG_END, m->error, sizeof m->error);
    if (start != QG_NONE)
      qg_define(m->g, rule = qg_rule(m->g), start);
  } else if (as == SORTED) {
    rule = qjs_object(b, json, 1, relax, m->error, sizeof m->error);
  } else {
    rule = qjs_schema(b, json, relax, m->error, sizeof m->error);
  }
  qjs_free(b);
  json_decref(json);
  if (rule == QG_NONE || qg_finish(m->g, rule, m->error, sizeof m->error))
    return 0;
  m->r = qg_run_new(m->g);
  qg_start(m->r, &m->at);
  return 1;
}

static int open_schema(machine *m, const char *schema, int relax) {
  return open_as(m, JSON, schema, relax);
}

static int feed(machine *m, const char *text, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    if (!(text[i] == MARKER ? qg_step_token(m->r, &m->at, MARKER, &m->next)
                            : qg_step(m->r, &m->at, (uint8_t)text[i], &m->next)))
      return 0;
    qg_state swap = m->at;
    m->at = m->next;
    m->next = swap;
  }
  return 1;
}

static int accepts(form as, const char *schema, const char *text) {
  machine m;
  int ok = open_as(&m, as, schema, 0);
  if (!ok)
    fprintf(stderr, "schema refused: %s\n  %s\n", m.error, schema);
  ok = ok && feed(&m, text, strlen(text)) && qg_complete(&m.at);
  close_machine(&m);
  return ok;
}

enum { TEXTS = 14 };
typedef struct {
  const char *schema;
  const char *good[TEXTS], *bad[TEXTS];
} example;

static const example k_examples[] = {
    {"{\"type\":\"boolean\"}", {"true", "false"}, {"True", "tru", "true ", "null", "\"true\"", "1"}},
    {"{\"type\":\"null\"}", {"null"}, {"nul", "0"}},
    {"{\"type\":\"string\"}",
     {"\"\"", "\"a\"", "\"\\n\\u00e9\\\\\"", "\"\xc3\xa9\"", "\"\xf0\x9f\x98\x80\"", "\"\\ud83d\\ude00\"",
      "\"/\""},
     {"a", "\"", "\"\n\"", "\"\\x\"", "\"\xc3\"", "\"\xed\xa0\x80\"", "\"\\ud83d\"", "\"\\udc00\"",
      "\"\\u0000\"", "\"a\"b", "'a'"}},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}",
     {"\"ab\"", "\"abc\"", "\"\xc3\xa9\xc3\xa9\"", "\"\\n\\n\\n\"", "\"\\ud83d\\ude00\\ud83d\\ude00\""},
     {"\"\"", "\"a\"", "\"abcd\"", "\"\xc3\xa9\"", "\"\\ud83d\\ude00\""}},
    {"{\"type\":\"string\",\"minLength\":2}", {"\"ab\"", "\"abcdefgh\""}, {"\"\"", "\"a\""}},
    {"{\"type\":\"integer\"}",
     {"0", "-0", "7", "-12", "1234567890123456"},
     {"01", "+1", "1.0", "1e3", "-", "", "12345678901234567"}},
    {"{\"type\":\"number\"}",
     {"0", "1.5", "-0.25", "1e9", "1E+10", "2.5e-3", "10"},
     {".5", "1.", "1.5.2", "1e", "00", "NaN", "Infinity", "1e999"}},
    {"{\"type\":\"integer\",\"minimum\":1,\"maximum\":5}", {"1", "3", "5"},
     {"0", "6", "10", "-1", "1.5", "01"}},
    {"{\"type\":\"integer\",\"minimum\":-3,\"maximum\":12}",
     {"-3", "-1", "0", "9", "10", "12"},
     {"-4", "13", "-0", "-10", "20", "120"}},
    {"{\"type\":\"integer\",\"exclusiveMinimum\":9,\"exclusiveMaximum\":101}", {"10", "99", "100"},
     {"9", "101", "1", "1000"}},
    {"{\"type\":\"integer\",\"minimum\":0}", {"0", "5", "1234567890123456"}, {"-1", "-0"}},
    {"{\"type\":\"integer\",\"maximum\":-5}", {"-5", "-6", "-10", "-49"}, {"-4", "0", "4", "5"}},
    {"{\"type\":\"integer\",\"minimum\":0.5,\"maximum\":2.5}", {"1", "2"}, {"0", "3"}},
    {"{\"type\":\"number\",\"minimum\":0,\"maximum\":1}",
     {"0", "1", "0.5", "1.0", "0.0", "0.999", "1.000"},
     {"1.1", "1.01", "2", "-0.1", "1.0001", "10"}},
    {"{\"type\":\"number\",\"exclusiveMinimum\":0,\"exclusiveMaximum\":1}", {"0.5", "0.001", "0.99"},
     {"0", "1", "0.0", "1.0", "0.000", "2"}},
    {"{\"type\":\"number\",\"minimum\":-1.5,\"maximum\":2.25}",
     {"-1.5", "-1.50", "-1.49", "-1", "0", "2.25", "2.2", "2", "2.249"},
     {"-1.51", "-2", "2.26", "2.3", "3", "-1.500001", "2.2500001"}},
    {"{\"type\":\"integer\",\"minimum\":-9007199254740991,\"maximum\":9007199254740991}",
     {"0", "9007199254740991", "-9007199254740991", "12"}, {"9007199254740992", "-9007199254740992", "1.5"}},
    {"{\"type\":\"number\",\"minimum\":99.5}", {"99.5", "99.51", "100", "123456"}, {"99", "99.4", "9", "99.49"}},
    {"{\"enum\":[\"red\",\"green\",\"re\",3,null,true,1.5]}",
     {"\"red\"", "\"re\"", "\"green\"", "3", "null", "true", "1.5"},
     {"\"r\"", "\"blue\"", "red", "false", "1", "30"}},
    {"{\"const\":{\"a\":[1,2]}}", {"{\"a\":[1,2]}"}, {"{\"a\":[1]}", "{}"}},
    {"{\"type\":\"string\",\"enum\":[\"a\\\"b\",\"\xc3\xa9\",5]}", {"\"a\\\"b\"", "\"\xc3\xa9\""}, {"5", "\"a\""}},
    {"{\"type\":[\"string\",\"null\"]}", {"\"x\"", "null"}, {"1", "true"}},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}",
     {"[]", "[1]", "[1,2,3]", "[1, 2, 3]", "[\n  1,\n  2\n]", "[ ]"},
     {"[1,]", "[,1]", "[\"a\"]", "[1 2]", "[1"}},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":2,\"maxItems\":3}",
     {"[1,2]", "[1,2,3]"}, {"[]", "[1]", "[1,2,3,4]"}},
    {"{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"null\"}}", {"[null]", "[null,null,null]"}, {"[]"}},
    {"{\"type\":\"array\",\"maxItems\":0}", {"[]"}, {"[1]"}},
    {"{\"type\":\"array\",\"prefixItems\":[{\"type\":\"integer\"},{\"type\":\"string\"}],\"items\":false}",
     {"[1,\"a\"]", "[1]", "[]"}, {"[\"a\"]", "[1,\"a\",2]", "[1,2]"}},
    {"{\"type\":\"array\",\"prefixItems\":[{\"type\":\"integer\"}],\"items\":{\"type\":\"null\"},\"minItems\":2}",
     {"[1,null]", "[1,null,null]"}, {"[1]", "[1,1]", "[null,null]"}},
    {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"string\"}},"
     "\"required\":[\"a\",\"b\"],\"additionalProperties\":false}",
     {"{\"a\":1,\"b\":\"x\"}", "{\"a\": 1, \"b\": \"x\"}", "{\n  \"a\": 1,\n  \"b\": \"x\"\n}"},
     {"{}", "{\"a\":1}", "{\"b\":\"x\",\"a\":1}", "{\"a\":1,\"b\":\"x\",}", "{\"a\":1,\"b\":\"x\",\"c\":1}",
      "{\"a\":\"1\",\"b\":\"x\"}", "{\"a\" :1,\"b\":\"x\"}"}},
    {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"},"
     "\"c\":{\"type\":\"integer\"}},\"required\":[\"b\"]}",
     {"{\"b\":1}", "{\"a\":1,\"b\":1}", "{\"b\":1,\"c\":1}", "{\"a\":1,\"b\":1,\"c\":1}"},
     {"{}", "{\"a\":1}", "{\"c\":1}", "{\"a\":1,\"c\":1}", "{\"b\":1,\"a\":1}", "{\"b\":1,\"d\":1}"}},
    {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"}}}",
     {"{}", "{ }", "{\"a\":1}", "{\"b\":1}", "{\"a\":1,\"b\":1}"}, {"{,}", "{\"c\":1}", "{\"b\":1,\"a\":1}"}},
    {"{\"type\":\"object\",\"properties\":{\"ab\":{\"type\":\"integer\"},\"ac\":{\"type\":\"null\"}},"
     "\"required\":[\"ab\"],\"additionalProperties\":{\"type\":\"boolean\"}}",
     {"{\"ab\":1}", "{\"ab\":1,\"x\":true}", "{\"ab\":1,\"a\":true,\"abc\":false}", "{\"ab\":1,\"\xc3\xa9\":true}",
      "{\"ab\":1,\"ac\":null,\"ad\":true}"},
     {"{\"x\":true}", "{\"ab\":1,\"ac\":true}", "{\"ab\":1,\"ab\":true}", "{\"ab\":1,\"x\":1}",
      "{\"ab\":1,\"\":true}"}},
    {"{\"type\":\"object\",\"properties\":{\"no\":false},\"additionalProperties\":true}",
     {"{}", "{\"n\":1}", "{\"nob\":1,\"x\":2}"}, {"{\"no\":1}", "{\"x\":1,\"no\":1}"}},
    {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"null\"},\"no\":false},\"required\":[\"a\"],"
     "\"additionalProperties\":{\"type\":\"integer\"}}",
     {"{\"a\":null}", "{\"a\":null,\"n\":1}"}, {"{\"a\":null,\"no\":1}", "{\"no\":1}"}},
    {"{\"type\":\"object\"}", {"{}", "{\"a\":1}", "{\"a\":{\"b\":[1,null]}, \"c\":\"d\"}"}, {"[]", "{a:1}", "{\"a\"}"}},
    {"{\"type\":\"object\",\"additionalProperties\":{\"type\":\"integer\"}}", {"{}", "{\"x\":1,\"y\":2}"},
     {"{\"x\":\"1\"}"}},
    {"{\"type\":\"object\",\"required\":[\"k\"]}", {"{\"k\":1}", "{\"k\":[],\"z\":0}"}, {"{}", "{\"z\":0}"}},
    {"true", {"1", "\"a\"", "[{}]", "null"}, {"", "x"}},
    {"{}", {"1", "{\"a\":[true,false]}"}, {"[1,]"}},
    {"{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"null\"}},"
     "\"required\":[\"a\"]}]}",
     {"5", "{\"a\":null}"}, {"{}", "\"5\""}},
    {"{\"oneOf\":[{\"type\":\"integer\"},{\"type\":\"string\"}]}", {"5", "\"5\""}, {"true"}},
    {"{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"},\"x\":{\"type\":\"integer\"}},"
     "\"required\":[\"kind\",\"x\"]},{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"b\"}},"
     "\"required\":[\"kind\"]}]}",
     {"{\"kind\":\"a\",\"x\":1}", "{\"kind\":\"b\"}"}, {"{\"kind\":\"a\"}", "{\"kind\":\"c\"}"}},
    {"{\"oneOf\":[{\"properties\":{\"k\":{\"const\":1}},\"required\":[\"k\"]},"
     "{\"properties\":{\"k\":{\"const\":2}},\"required\":[\"k\"]}]}",
     {"{\"k\":1}", "{\"k\":2}"}, {"{\"k\":3}", "{}", "null"}},
    {"{\"allOf\":[{\"type\":\"integer\"}],\"description\":\"x\"}", {"1"}, {"\"1\""}},
    {"{\"$ref\":\"#/$defs/n\",\"$defs\":{\"n\":{\"type\":\"integer\"}}}", {"1"}, {"\"1\""}},
    {"{\"$defs\":{\"t\":{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"integer\"},\"next\":"
     "{\"anyOf\":[{\"$ref\":\"#/$defs/t\"},{\"type\":\"null\"}]}},\"required\":[\"v\",\"next\"]}},"
     "\"$ref\":\"#/$defs/t\"}",
     {"{\"v\":1,\"next\":null}", "{\"v\":1,\"next\":{\"v\":2,\"next\":null}}"},
     {"{\"v\":1}", "{\"v\":1,\"next\":{}}"}},
    {"{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}", {"[]", "[[],[[]]]"}, {"[1]"}},
    {"{\"definitions\":{\"a/b~c\":{\"type\":\"null\"}},\"$ref\":\"#/definitions/a~1b~0c\"}", {"null"}, {"1"}},
    // The fragment is decoded before "~1", "~0" and "/" are read.
    {"{\"$defs\":{\"x/y\":{\"const\":1},\"x~1y\":{\"const\":2}},\"$ref\":\"#/$defs/x%7E1y\"}", {"1"}, {"2"}},
    {"{\"$defs\":{\"x/y\":{\"const\":1},\"x~1y\":{\"const\":2}},\"$ref\":\"#/$defs/x~01y\"}", {"2"}, {"1"}},
    {"{\"$defs\":{\"x/y\":{\"const\":1},\"x\":{\"y\":{\"const\":2}}},\"$ref\":\"#/$defs/x%2Fy\"}", {"2"}, {"1"}},
    {"{\"$defs\":{\"a b\":{\"const\":1},\"a%20b\":{\"const\":2}},\"$ref\":\"#/$defs/a%20b\"}", {"1"}, {"2"}},
    {"{\"$defs\":{\"a b\":{\"const\":1},\"a%20b\":{\"const\":2}},\"$ref\":\"#/$defs/a%2520b\"}", {"2"}, {"1"}},
    {"{\"type\":\"array\",\"prefixItems\":[{\"const\":1},{\"$ref\":\"#/prefixItems/0\"}],\"minItems\":2,"
     "\"items\":false}", {"[1,1]"}, {"[1,2]"}},
    // A schema with its own "$id" is fine as long as nothing in it refers.
    {"{\"$id\":\"https://example.com/s\",\"$defs\":{\"n\":{\"$id\":\"n\",\"type\":\"integer\"}},"
     "\"$ref\":\"#/$defs/n\"}", {"1"}, {"\"1\""}},
    {"{\"type\":\"string\",\"pattern\":\"^[a-z]{2,3}$\"}", {"\"ab\"", "\"abc\""},
     {"\"a\"", "\"abcd\"", "\"aB\"", "\"\""}},
    {"{\"type\":\"string\",\"pattern\":\"b+\"}", {"\"b\"", "\"abba\"", "\"\\nb\""}, {"\"\"", "\"aca\""}},
    {"{\"type\":\"string\",\"pattern\":\"^a|b$\"}", {"\"a\"", "\"axx\"", "\"xxb\""}, {"\"xax\"", "\"bx\""}},
    {"{\"type\":\"string\",\"pattern\":\"^(foo|bar(baz)?)*$\"}", {"\"\"", "\"foobarbaz\"", "\"barfoo\""},
     {"\"fo\"", "\"baz\""}},
    {"{\"type\":\"string\",\"pattern\":\"^(a*)*$\"}", {"\"\"", "\"aaa\""}, {"\"b\""}},
    {"{\"type\":\"string\",\"pattern\":\"^\\\\d{3}-\\\\w\\\\s\\\\.$\"}", {"\"123-a .\"", "\"000-_\\t.\""},
     {"\"12-a .\"", "\"123-- .\"", "\"123-a x\""}},
    {"{\"type\":\"string\",\"pattern\":\"^[^a\\\"]$\"}", {"\"b\"", "\"\xc3\xa9\"", "\"\\\\\"", "\"\\n\""},
     {"\"a\"", "\"\\\"\"", "\"\""}},
    {"{\"type\":\"string\",\"pattern\":\"^.$\"}", {"\"b\"", "\"\xe2\x82\xac\"", "\"\\\"\""},
     {"\"\\n\"", "\"\xe2\x80\xa8\"", "\"ab\""}},
    {"{\"type\":\"string\",\"pattern\":\"^[\\\\u00e0-\\\\u00ff\\\\]-]+?$\"}", {"\"\xc3\xa9]-\""}, {"\"e\"", "\"\xc4\x80\""}},
    {"{\"type\":\"string\",\"pattern\":\"^[\xf0\x9f\x98\x80-\xf0\x9f\x98\x8f]$\"}", {"\"\xf0\x9f\x98\x8a\""},
     {"\"\xf0\x9f\x98\x90\"", "\"a\""}},
    {"{\"type\":\"string\",\"pattern\":\"^a{2}{$\"}", {"\"aa{\""}, {"\"aa\""}},
    {"{\"type\":\"object\",\"required\":[\"a\",\"a\"]}", {"{\"a\":1}"}, {"{\"a\":1,\"a\":2}", "{}"}},
    {"{\"enum\":[9007199254740992.0,7],\"type\":\"integer\"}", {"9007199254740992", "7"}, {"9007199254740993"}},
    {"{\"type\":\"string\",\"format\":\"date\"}", {"\"2026-12-22\""}, {"\"2026-13-01\"", "\"2026-1-1\"", "\"\""}},
    {"{\"type\":\"string\",\"format\":\"date-time\"}", {"\"2026-12-22T10:00:00Z\"", "\"2026-12-22T10:00:00.5+01:00\""},
     {"\"2026-12-22\"", "\"2026-12-22T25:00:00Z\"", "\"2026-12-22T10:00:00\""}},
    {"{\"type\":\"string\",\"format\":\"uuid\"}", {"\"123e4567-e89b-12d3-a456-426614174000\""},
     {"\"123e4567e89b12d3a456426614174000\""}},
    {"{\"type\":\"string\",\"format\":\"email\"}", {"\"a.b@example.com\""}, {"\"a@b\"", "\"@x.com\"", "\"a b@x.com\""}},
    {"{\"type\":\"string\",\"format\":\"ipv4\"}", {"\"10.0.255.1\""}, {"\"256.1.1.1\"", "\"1.1.1\""}},
    {"{\"type\":\"string\",\"format\":\"duration\"}", {"\"P3D\"", "\"PT5M\"", "\"P1Y2M3DT4H5M6S\""}, {"\"P\"", "\"3D\"", "\"PT\""}},
};

#define ONE_OF                                                                          \
  "\"oneOf\" choices 0 and 1 can both match; give them different types or a required "    \
  "property with different \"const\" values, or use \"anyOf\" (at #)"

static const struct {
  const char *schema, *error;
} k_refused[] = {
    {"{\"not\":{}}", "\"not\" is not supported (at #)"},
    {"false", "the schema \"false\" allows nothing (at #)"},
    {"{\"const\":9007199254740993,\"enum\":[9007199254740992]}", "\"const\" leaves no value to choose (at #)"},
    {"{\"const\":9007199254740993,\"enum\":[9007199254740992.0]}", "\"const\" leaves no value to choose (at #)"},
    {"3", "a schema must be an object (at #)"},
    {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"patternProperties\":{}}}}",
     "\"patternProperties\" is not supported (at #/properties/a)"},
    {"{\"type\":\"array\",\"uniqueItems\":true}", "\"uniqueItems\" is not supported (at #)"},
    {"{\"type\":\"array\",\"items\":{\"type\":\"number\",\"multipleOf\":0.5}}",
     "\"multipleOf\" is not supported (at #/items)"},
    {"{\"type\":\"thing\"}", "unknown type \"thing\" (at #)"},
    {"{\"$ref\":\"#/$defs/x\"}", "\"$ref\" to \"#/$defs/x\" is not in this schema (at #)"},
    {"{\"$ref\":\"https://example.com/s\"}", "\"$ref\" to \"https://example.com/s\" is not in this schema (at #)"},
    {"{\"$ref\":\"#/$defs/x%00y\",\"$defs\":{\"x\":{}}}",
     "\"$ref\" to \"#/$defs/x%00y\" is not in this schema (at #)"},
    {"{\"$ref\":\"#/$defs/x~2\",\"$defs\":{\"x~2\":{}}}",
     "\"$ref\" to \"#/$defs/x~2\" is not in this schema (at #)"},
    {"{\"type\":\"array\",\"prefixItems\":[{\"const\":1},{\"$ref\":\"#/prefixItems/x\"}]}",
     "\"$ref\" to \"#/prefixItems/x\" is not in this schema (at #/prefixItems/1)"},
    {"{\"type\":\"array\",\"prefixItems\":[{\"const\":1},{\"$ref\":\"#/prefixItems/00\"}]}",
     "\"$ref\" to \"#/prefixItems/00\" is not in this schema (at #/prefixItems/1)"},
    {"{\"$defs\":{\"n\":{\"const\":1}},\"type\":\"array\",\"items\":{\"$id\":\"inner\",\"type\":\"array\","
     "\"$defs\":{\"n\":{\"const\":2}},\"items\":{\"$ref\":\"#/$defs/n\"}}}",
     "\"$ref\" inside a schema with its own \"$id\" is not supported (at #/items/items)"},
    {"{\"$defs\":{\"n\":{\"$id\":\"inner\",\"$defs\":{\"m\":{\"const\":1}}}},\"$ref\":\"#/$defs/n/$defs/m\"}",
     "\"$ref\" to \"#/$defs/n/$defs/m\" is not in this schema (at #)"},
    {"{\"$ref\":\"#\"}", "it refers to itself without reading anything"},
    {"{\"allOf\":[{},{}]}", "\"allOf\" with more than one schema is not supported (at #)"},
    {"{\"anyOf\":[{\"type\":\"null\"}],\"type\":\"object\"}", "\"type\" next to \"anyOf\" is not supported (at #)"},
    {"{\"anyOf\":[]}", "\"anyOf\" must be a list of schemas (at #)"},
    {"{\"oneOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}",
     ONE_OF},
    {"{\"type\":\"string\",\"const\":\"blocked\",\"enum\":[\"allowed\"]}", "\"const\" leaves no value to choose (at #)"},
    {"{\"oneOf\":[{\"properties\":{\"k\":{\"type\":\"string\"}},\"required\":[\"k\"]},{\"type\":\"null\"}]}",
     ONE_OF},
    {"{\"oneOf\":[{\"properties\":{\"k\":{\"const\":1}},\"required\":[\"k\"]},"
     "{\"properties\":{\"k\":{\"const\":1.0}},\"required\":[\"k\"]}]}",
     ONE_OF},
    {"{\"type\":\"integer\",\"minimum\":5,\"maximum\":1}", "no number is between its bounds (at #)"},
    {"{\"type\":\"integer\",\"maximum\":9007199254740992}",
     "a bound must be at most 9007199254740991 with at most 15 decimal places (at #)"},
    {"{\"type\":\"integer\",\"minimum\":1.2,\"maximum\":1.8}", "no number is between its bounds (at #)"},
    {"{\"type\":\"string\",\"minLength\":3,\"maxLength\":1}", "\"minLength\" is above \"maxLength\" (at #)"},
    {"{\"type\":\"string\",\"minLength\":-1}", "\"minLength\" must be a whole number of 0 or more (at #)"},
    {"{\"type\":\"string\",\"format\":\"iri\"}", "the string format \"iri\" is not supported (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"(?=a)\"}", "\"pattern\" uses look-ahead, which is not supported (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"(a)\\\\1\"}",
     "\"pattern\" uses a back-reference, which is not supported (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"a(\"}", "\"pattern\" is not a valid regular expression (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"a)\"}", "\"pattern\" is not a valid regular expression (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"[a\"}", "\"pattern\" is not a valid regular expression (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"*a\"}", "\"pattern\" is not a valid regular expression (at #)"},
    {"{\"type\":\"string\",\"pattern\":\"(^a)\"}",
     "\"pattern\" uses ^ or $ inside the expression, which is not supported (at #)"},
    {"{\"type\":\"object\",\"properties\":{\"a\":{}},\"required\":[\"b\"],\"additionalProperties\":false}",
     "required property \"b\" is not allowed by the schema (at #)"},
    {"{\"type\":\"array\",\"minItems\":2,\"maxItems\":1}", "no list has 2 or more and 1 or fewer items (at #)"},
    {"{\"type\":\"array\",\"minItems\":1,\"items\":{\"$ref\":\"#\"}}", "nothing can match it"},
    {"{\"type\":\"string\",\"pattern\":\"^((a{1000}){1000}){1000}$\"}", "it is too large"},
};

#define OBJECT(properties, required)                                                   \
  "{\"type\":\"object\",\"properties\":{" properties "},\"required\":[" required "]}"
#define P(name, text) "<p=" name ">\n" text "\n</p>\n"

// Members between tags. A value is plain text up to "\n</p>\n".
static const example k_tagged[] = {
    {"{\"type\":\"object\",\"properties\":{\"no\":false},\"additionalProperties\":{\"type\":\"integer\"}}",
     {"", P("n", "1"), P("nob", "1") P("x", "2")}, {P("no", "1"), P("x", "1") P("no", "1")}},
    {OBJECT("\"a\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}", "\"a\""),
     {P("a", "hello"), P("a", ""), P("a", "\n"), P("a", "x\n</p\n</q>"), P("a", "\"q\" \\n \t{}"),
      P("a", "\xc3\xa9\n\n<\xf0\x9f\x98\x80") P("n", "-5"), P("a", "1"), P("a", "a\r\nb")},
     {"", P("n", "5"), P("n", "5") P("a", "x"), P("a", "x") P("n", "five"), P("a", "x") P("n", ""),
      "<p=a>x\n</p>\n", "<p=a>\nx\n</p>", P("b", "x"), P("a", "x") P("a", "y"), P("a", "\xc3"),
      P("a", "x") " ", "<p=a>\nx\n</p>\ny\n</p>\n", P("a", "x\n</p>y")}},
    {OBJECT("\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":4}", "\"a\""),
     {P("a", "ab"), P("a", "abcd"), P("a", "a\n"), P("a", "\n</p"), P("a", "\n\n\n\n"),
      P("a", "\n<\xc3\xa9\n"), P("a", "\xc3\xa9\xc3\xa9")},
     {P("a", ""), P("a", "a"), P("a", "abcde"), P("a", "\n"), P("a", "\n</p\n"), P("a", "a\n</p"),
      P("a", "\xc3\xa9"), P("a", "a\r")}},
    {OBJECT("\"a\":{\"type\":\"string\",\"minLength\":1}", ""),
     {"", P("a", "x"), P("a", "\n</p"), P("a", "\n"), P("a", "long\ntext\n</p\n")}, {P("a", "")}},
    {OBJECT("\"a\":{\"oneOf\":[{\"const\":\"ab\"},{\"enum\":[\"abc\",4]}]}", "\"a\""),
     {P("a", "ab"), P("a", "abc"), P("a", "4")}, {P("a", "a"), P("a", "5"), P("a", "abcd")}},
    {OBJECT("\"m\":{\"enum\":[\"fast\",\"a \\\"b\\\"\",null]},\"k\":{\"const\":3}", "\"m\",\"k\""),
     {P("m", "fast") P("k", "3"), P("m", "a \"b\"") P("k", "3"), P("m", "null") P("k", "3")},
     {P("m", "\"fast\"") P("k", "3"), P("m", "fas") P("k", "3"), P("m", "fast") P("k", "4"),
      P("m", "fast")}},
    {OBJECT("\"p\":{\"type\":\"string\",\"pattern\":\"^[^b]+$\"},\"q\":{\"type\":\"string\",\"pattern\":\"o\"},"
            "\"d\":{\"type\":\"string\",\"format\":\"date\"}", ""),
     {P("p", "a\"\\</p>"), P("q", "zoo"), P("q", "o"), P("d", "2026-12-22")},
     {P("p", "abc"), P("p", ""), P("q", "z"), P("d", "2026-13-22"), P("d", "\"2026-12-22\"")}},
    {OBJECT("\"x\":{\"description\":\"free\"}", ""),
     {P("x", "any {text"), P("x", "12")}, {P("x2", "1")}},
    {"{\"type\":\"object\",\"properties\":{\"r\":{\"$ref\":\"#/$defs/c\"},\"s\":{\"$ref\":\"#/$defs/s\"}},"
     "\"$defs\":{\"c\":{\"enum\":[\"red\",\"12\",\"true\",3]},\"s\":{\"type\":\"string\"}}}",
     {P("r", "\"red\""), P("r", "red"), P("r", "\"12\""), P("r", "3"), P("s", "\"12\"")},
     {P("r", "blue"), P("r", "12"), P("r", "true"), P("s", "12"), P("s", "red")}},
    {OBJECT("\"i\":{\"type\":[\"integer\",\"string\"]},\"b\":{\"type\":[\"integer\",\"boolean\"]},"
            "\"n\":{\"type\":[\"number\",\"null\"]},\"s\":{\"anyOf\":[{\"type\":\"string\",\"maxLength\":3},"
            "{\"type\":\"null\"},{\"type\":\"array\"}]}", ""),
     {P("i", "5"), P("i", "five"), P("b", "5"), P("n", "1.5"), P("n", "null"), P("s", "abc"),
      P("s", "null"), P("s", "[1]")},
     {P("b", "true"), P("n", "x"), P("s", "abcd"), P("s", "[1,2]")}},
    {OBJECT("\"o\":{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\"}},\"required\":[\"s\"]},"
            "\"l\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"b\":{\"type\":\"boolean\"}", "\"o\""),
     {P("o", "{\"s\": \"a\\nb\"}") P("l", "[\"x\", \"\"]") P("b", "false"), P("o", "{\n  \"s\": \"\"\n}")},
     {P("o", "{\"s\":\"a\nb\"}"), P("o", "{}"), P("o", "{\"s\":\"\"}") P("l", "[x]"),
      P("o", "{\"s\":\"\"}") P("b", "\"true\"")}},
    {"{\"type\":\"object\"}", {"", P("any.name-1", "text"), P("a", "1") P("b", "2")},
     {P("", "x"), P("a b", "x"), P("a>", "x")}},
    {"{\"type\":\"object\",\"properties\":{\"ab\":{\"type\":\"null\"}},\"additionalProperties\":{\"type\":\"string\"}}",
     {P("ab", "null"), P("abc", "\"x\""), P("a", "\"x\"") P("b", "\"\""), P("ab", "null") P("c", "\"1\"")},
     {P("abc", "x"), P("a", "1"), P("a", "\"x\"") P("ab", "null")}},
    {OBJECT("\"a\":{\"enum\":[\"x\\r\\ny\",\"\\r\",\"x\\ny\"]}", ""), {P("a", "x\ny")},
     {P("a", "x\r\ny"), P("a", "\r")}},
    {"{}", {"", P("a", "x")}, {"x"}},
    {OBJECT("", ""), {""}, {P("a", "x")}},
    {"{\"type\":\"object\",\"x-order\":[\"b\",\"a\"],\"properties\":{\"a\":{\"type\":\"null\"},"
     "\"c\":{\"type\":\"null\"},\"b\":{\"type\":\"null\"}}}",
     {P("b", "null") P("a", "null") P("c", "null")}, {P("a", "null") P("b", "null")}},
};

// Gemma 4's values. \7 stands for the token around strings.
static const example k_marked[] = {
    {"{\"type\":\"string\"}", {"\7\7", "\7a \"b\" \\ \n{,\7", "\7<|\"|\7", "\7<<|\7"},
     {"", "\"a\"", "a", "\7a", "\7a\7b"}},
    {OBJECT("\"b\":{\"type\":\"integer\"},\"A\":{\"type\":\"string\"},\"c.d-e\":{\"type\":\"boolean\"}", "\"b\""),
     {"{b:1}", "{A:\7x\7,b:1}", "{A:\7\7,b:1,c.d-e:true}"},
     {"{}", "{b: 1}", "{b:1,A:\7x\7}", "{\"b\":1}", "{b:1,}", "{b:1,x:2}", "{ b:1}"}},
    {"{\"type\":\"object\"}", {"{}", "{a:{b:[1,\7x\7,null,{}]},c_1:-2.5e3}"}, {"{:1}", "{a b:1}", "{a:x}"}},
    {"{\"oneOf\":[{\"const\":\"red\"},{\"enum\":[\"redder\",false]}]}",
     {"\7red\7", "\7redder\7", "false"}, {"red", "\7red", "\7red\7der", "true"}},
    {"{\"enum\":[\"a\",\"b\\\"\",2,true,null]}", {"\7a\7", "\7b\"\7", "2", "true", "null"}, {"a", "\7c\7", "3"}},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", {"\7ab\7", "\7<|\7", "\7<|\"\7", "\7\xc3\xa9<<\7"},
     {"\7a\7", "\7abcd\7", "\7\7"}},
    {"{\"type\":\"string\",\"pattern\":\"^a+\\\"?$\"}", {"\7a\7", "\7aa\"\7"}, {"\7\7", "\7b\7"}},
    {"{\"type\":\"object\",\"properties\":{\"ab\":{\"type\":\"null\"}},\"additionalProperties\":{\"type\":\"integer\"}}",
     {"{}", "{ab:null}", "{abc:1,a:2}", "{ab:null,b:1}"}, {"{abc:null}", "{ab:1}", "{b:1,ab:null}"}},
};

static const example k_sorted[] = {
    {OBJECT("\"b\":{\"type\":\"object\",\"properties\":{\"z\":{},\"y\":{}}},\"a\":{\"type\":\"null\"}", ""),
     {"{}", "{\"a\":null,\"b\":{\"z\":1,\"y\":2}}", "{\"b\":{}}"}, {"{\"b\":{},\"a\":null}", "{\"b\":{\"y\":1,\"z\":2}}"}},
    {"null", {"{}", "{ }"}, {"{\"a\":1}", "null", ""}},
    {"{}", {"{}", "{\"a\":[1]}"}, {"1"}},
};

// As JSON, but the reader takes "</p>" for the end even inside a string.
static const example k_guarded[] = {
    {"{\"const\":\"</p>\"}", {"\"<\\/p>\""}, {"\"</p>\""}},
    {"{\"type\":\"string\"}",
     {"\"<p></b><</\"", "\"<\\/p>\"", "\"\\u003c/p>\"", "\"é</\""},
     {"\"</p>\"", "\"<</p>\"", "\"a</p>b\""}},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":5}",
     {"\"<</b\"", "\"</\"", "\"<\\/p>\""},
     {"\"</p>\"", "\"a</p>\"", "\"<\"", "\"<</b>b\""}},
    {"{\"type\":\"string\",\"maxLength\":5000}", {"\"a<b<<\"", "\"<\\/p>\""}, {"\"</p>\""}},
    {"{\"type\":\"string\",\"pattern\":\"^<[a-z/]+>$\"}", {"\"\\u003c/p>\""}, {"\"</p>\""}},
    {"{\"enum\":[[\"</p>\"],{\"x\":\"a</p>\"}]}",
     {"[\"<\\/p>\"]", "{\"x\":\"a<\\/p>\"}"},
     {"[\"</p>\"]", "{\"x\":\"a</p>\"}"}},
    {"{\"type\":\"object\",\"properties\":{\"</p>\":{}},\"additionalProperties\":{}}",
     {"{\"<\\/p>\":1}", "{\"a\":\"<\"}"},
     {"{\"</p>\":1}", "{\"a\":\"</p>\"}", "{\"a</p>\":1}"}},
    {"{}", {"{\"a\":[\"</b>\"]}"}, {"{\"a\":[\"</p>\"]}", "{\"</p>\":1}"}},
};

static const struct {
  form as;
  const char *schema, *error;
} k_refused_forms[] = {
    {SORTED, "{\"type\":\"string\"}", "the parameters of a function must be an object schema (at #)"},
    {TAGGED, "{\"type\":\"string\"}", "the parameters of a function must be an object schema (at #)"},
    {TAGGED, "{\"anyOf\":[{\"type\":\"object\"}]}", "\"anyOf\" is not supported (at #)"},
    {TAGGED, OBJECT("\"a\\nb\":{}", ""),
     "this model's tool calls cannot name a property \"a\nb\" (at #/properties)"},
    {TAGGED, OBJECT("\"a\":{\"type\":\"string\",\"not\":{}}", ""),
     "\"not\" is not supported (at #/properties/a)"},
    {TAGGED, OBJECT("\"a\":{\"type\":\"string\",\"maxLength\":20000}", ""),
     "a string length above 13107 is not supported (at #/properties/a)"},
    {MARKED, OBJECT("\"a b\":{}", ""),
     "this model's tool calls cannot name a property \"a b\" (at #/properties)"},
    {MARKED, "{\"anyOf\":[{\"const\":1},{\"const\":[2]}]}",
     "a list or an object in \"const\" is not supported for this model (at #/anyOf/1)"},
    {MARKED, "{\"enum\":[[1]]}", "a list or an object in \"enum\" is not supported for this model (at #)"},
};

// A vocabulary of single bytes, short random strings and two special tokens.
enum { WORDS = 3000 };
static uint8_t g_words[WORDS][5];
static size_t g_lengths[WORDS];

static const uint8_t *word_bytes(void *context, uint32_t id, size_t *len, int *special) {
  (void)context;
  *special = id == MARKER || id == MARKER + 1;
  *len = g_lengths[id];
  return id == 11 ? NULL : g_words[id];
}

static uint64_t g_random = 1;
static uint32_t dice(uint32_t sides) {
  g_random = g_random * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)((g_random >> 33) % sides);
}

static void make_words(void) {
  static const char common[] = "{}[]\":, \n0123456789.-eabcdefnrstu\\truefalsenull";
  for (uint32_t id = 0; id < WORDS; ++id) {
    g_lengths[id] = id < 256 ? 1 : 1 + dice(5);
    for (size_t i = 0; i < g_lengths[id]; ++i)
      g_words[id][i] = id < 256 ? (uint8_t)id : dice(12) ? (uint8_t)common[dice(sizeof common - 1)]
                                                         : (uint8_t)dice(256);
  }
}

// The mask must hold exactly the tokens that are accepted one by one.
static void check_masks(form as, const char *schema) {
  machine m;
  uint32_t allowed[(WORDS + 31) / 32];
  if (!open_as(&m, as, schema, 0)) {
    check(0, "mask schema", m.error);
    close_machine(&m);
    return;
  }
  qg_vocab *v = qg_vocab_new(WORDS, word_bytes, NULL);
  for (int steps = 0; steps < 40; ++steps) {
    uint32_t count = qg_mask(m.r, v, &m.at, allowed), seen = 0, pick = QG_NONE;
    int same = 1;
    for (uint32_t id = 0; id < WORDS; ++id) {
      int one = qg_accept(m.r, v, &m.at, id, &m.next);
      same &= one == (int)(allowed[id >> 5] >> (id & 31) & 1u);
      if (one && !dice(++seen))
        pick = id;
    }
    check(same && count == seen, "mask", schema);
    if (pick == QG_NONE)
      break;
    qg_accept(m.r, v, &m.at, pick, &m.next);
    qg_state swap = m.at;
    m.at = m.next;
    m.next = swap;
  }
  check(!qg_failed(m.r), "mask memory", schema);
  qg_vocab_free(v);
  close_machine(&m);
}

// More than a 16-bit jump's worth of tokens that share a failed prefix.
// Insert the survivors out of order, including two IDs with the same bytes.
static const uint8_t *run_bytes(void *context, uint32_t id, size_t *len, int *special) {
  (void)context;
  *special = 0;
  const char *s = id < 2 ? "match" : id == 2 ? "z" : id == 3 ? "ma" : "many";
  *len = strlen(s);
  return (const uint8_t *)s;
}

// A literal zero still consumes a zero, even though the temporary word
// tree uses zero for a call. A marker must remain a whole token.
static void check_alternatives(void) {
  machine m = {.g = qg_new()};
  qg_grammar *g = m.g;
  uint32_t space = qg_rule(g), root = qg_rule(g), rules[3];
  qg_define(g, space, qg_or(g, QG_END, qg_text(g, " ", 1, QG_END)));
  for (int i = 0; i < 3; ++i)
    rules[i] = qg_rule(g);
  qg_define(g, rules[0], qg_text(g, "x\0a", 3, QG_END));
  qg_define(g, rules[1], qg_text(g, "x", 1, qg_call(g, space, qg_text(g, "b", 1, QG_END))));
  qg_define(g, rules[2], qg_text(g, "x", 1, qg_token(g, MARKER, QG_END)));
  uint32_t at = QG_NONE;
  for (int i = 3; i--;)
    at = qg_or(g, qg_call(g, rules[i], QG_END), at);
  uint32_t places = qg_places(g);
  qg_share_prefixes(g, at, space);
  check(places == qg_places(g), "sharing leaves room for later rules", "choice");
  qg_define(g, root, at);
  check(!qg_finish(g, root, m.error, sizeof m.error), "alternative prefixes", m.error);
  check(qg_places(g) > places, "shared prefixes", "choice was not factored");
  m.r = qg_run_new(g);
  static const struct {
    const char *text;
    size_t len;
    int want;
  } tests[] = {{"x\0a", 3, 1}, {"xb", 2, 1}, {"x b", 3, 1}, {"x\7", 2, 1}, {"xa", 2, 0},
               {"x a", 3, 0}, {"x\0b", 3, 0}, {"x  b", 4, 0}, {"x", 1, 0}};
  for (size_t i = 0; i < sizeof tests / sizeof *tests; ++i) {
    qg_start(m.r, &m.at);
    int matched = feed(&m, tests[i].text, tests[i].len) && qg_complete(&m.at);
    check(matched == tests[i].want, "literal byte, space, or token", tests[i].text);
  }
  close_machine(&m);
}

static void check_long_run(void) {
  enum { N = 70007 };
  qg_vocab *v = qg_vocab_new(N, run_bytes, NULL);
  qg_grammar *g = qg_new();
  uint32_t rule = qg_rule(g);
  qg_define(g, rule, qg_or(g, qg_text(g, "match", 5, QG_END),
                           qg_text(g, "z", 1, QG_END)));
  char error[100] = "";
  check(v && !qg_finish(g, rule, error, sizeof error), "prefix run", error);
  qg_run *run = qg_run_new(g);
  qg_state state = {0};
  uint32_t mask[(N + 31) / 32];
  qg_start(run, &state);
  check(qg_mask(run, v, &state, mask) == 4 && mask[0] == 15 && !qg_failed(run),
        "after jumping over a long rejected prefix", "duplicates, shorter word and sibling");
  qg_state_free(&state);
  qg_run_free(run);
  qg_vocab_free(v);
  qg_free(g);
}

// Free tokens up to a marker, beside text that may begin at any time.
static void check_free(void) {
  enum { END = MARKER + 1, OPEN = 300 };
  qg_grammar *g = qg_new();
  uint32_t end = qg_token(g, END, QG_END);
  uint32_t body = qg_or(g, qg_text(g, "ok", 2, end),
                        qg_token(g, OPEN, qg_free_tokens(g, (uint32_t[]){END}, 1, end)));
  uint32_t rule = qg_rule(g);
  char error[100];
  qg_define(g, rule, qg_free_tokens(g, (uint32_t[]){MARKER, END}, 2, qg_token(g, MARKER, body)));
  check(!qg_finish(g, rule, error, sizeof error), "free", error);
  qg_vocab *v = qg_vocab_new(WORDS, word_bytes, NULL);
  qg_run *r = qg_run_new(g);
  qg_state a = {0}, b = {0};
  uint32_t allowed[(WORDS + 31) / 32];
  qg_start(r, &a);
  for (uint32_t id = 0; id < WORDS; ++id) {
    int same = qg_accept(r, v, &a, id, &b) == (id != END);
    check(same && b.count == (id == END ? 0u : 2u), "free", "before the marker");
  }
  check(qg_mask(r, v, &a, allowed) == WORDS - 1 && !(allowed[0] >> END & 1u) &&
            !(allowed[WORDS >> 5] >> (WORDS & 31) & 1u), "free", "mask before the marker");
  check(qg_accept(r, v, &a, MARKER, &b) && !qg_accept(r, v, &b, END, &a) &&
            qg_accept(r, v, &b, OPEN, &a), "free", "the marker");
  check(qg_mask(r, v, &a, allowed) == WORDS && !qg_complete(&a), "free", "mask at the end");
  check(qg_accept(r, v, &a, MARKER, &b) && qg_accept(r, v, &b, END, &a) && qg_complete(&a) &&
            qg_mask(r, v, &a, allowed) == 0, "free", "the end");
  qg_state_free(&a);
  qg_state_free(&b);
  qg_run_free(r);
  qg_vocab_free(v);
  qg_free(g);
}

// Whole tokens, words with shared beginnings, and limits.
static void check_machine(void) {
  qg_grammar *g = qg_new();
  uint32_t body = qg_text(g, "ok", 2, qg_token(g, MARKER, QG_END));
  uint32_t rule = qg_rule(g);
  qg_define(g, rule, qg_token(g, MARKER + 1, body));
  char error[100];
  check(!qg_finish(g, rule, error, sizeof error), "tokens", error);
  qg_vocab *v = qg_vocab_new(WORDS, word_bytes, NULL);
  qg_run *r = qg_run_new(g);
  qg_state a = {0}, b = {0};
  qg_start(r, &a);
  check(!qg_accept(r, v, &a, 'o', &b) && !qg_accept(r, v, &a, MARKER, &b), "tokens", "wrong start");
  check(qg_accept(r, v, &a, MARKER + 1, &b) && qg_accept(r, v, &b, 'o', &a) &&
            qg_accept(r, v, &a, 'k', &b) && !qg_complete(&b) && !qg_accept(r, v, &b, 7 + 256, &a) &&
            qg_accept(r, v, &b, MARKER, &a) && qg_complete(&a),
        "tokens", "right order");
  check(!qg_accept(r, v, &a, WORDS + 5, &b), "tokens", "an ID past the vocabulary");
  qg_state_free(&a);
  qg_state_free(&b);
  qg_run_free(r);
  qg_vocab_free(v);
  qg_free(g);

  // A choice between two paths of the same shape doubles the open parses at
  // every level; the run must stay small, and still finish.
  machine m;
  const char *twice = "{\"anyOf\":[{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}},"
                      "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"},\"maxItems\":3}]}";
  check(open_schema(&m, twice, 0), "ambiguous", m.error);
  char deep[401];
  memset(deep, '[', 200);
  memset(deep + 200, ']', 200);
  check(feed(&m, deep, 400) && qg_complete(&m.at), "ambiguous", "200 lists deep");
  close_machine(&m);

  // Nesting past the limit is refused, not followed.
  check(open_schema(&m, "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}", 0), "deep", m.error);
  char *much = malloc(5000);
  memset(much, '[', 5000);
  check(!feed(&m, much, 5000), "deep", "5000 lists deep");
  free(much);
  close_machine(&m);
}

typedef struct {
  char *s;
  size_t n, cap;
} buffer;

static void put(buffer *b, size_t repeat, const char *text) {
  size_t len = strlen(text);
  if (b->n + len * repeat + 1 > b->cap) {
    b->cap = (b->n + len * repeat + 1) * 2;
    b->s = realloc(b->s, b->cap);
  }
  for (; repeat; --repeat, b->n += len)
    memcpy(b->s + b->n, text, len);
  b->s[b->n] = 0;
}

static void hostile(buffer *b, int relax, const char *error, const char *what) {
  machine m;
  int ok = open_schema(&m, b->s, relax);
  check(error ? !ok && strstr(m.error, error) : ok, what, m.error);
  close_machine(&m);
}

// Long inputs must neither overflow the stack nor take quadratic time.
static void check_hostile(void) {
  enum { N = 60000 };
  buffer b = {0};
  char part[80];
  put(&b, 1, "{\"enum\":[\"\"");
  for (size_t i = 1; i <= 900; ++i) { // each value begins with the one before
    put(&b, 1, ",\"");
    put(&b, i, "a");
    put(&b, 1, "\"");
  }
  put(&b, 1, "]}");
  hostile(&b, 0, NULL, "nested enum");

  b.n = 0;
  put(&b, 1, "{\"$ref\":\"#/$defs/d0\",\"$defs\":{");
  for (int i = 0; i < 20000; ++i) {
    snprintf(part, sizeof part, "\"d%d\":{\"$ref\":\"#/$defs/d%d\"},", i, i + 1);
    put(&b, 1, part);
  }
  put(&b, 1, "\"d20000\":{\"type\":\"null\"}}}");
  hostile(&b, 0, "nested more than", "chain of references");
  hostile(&b, 1, NULL, "chain of references, relaxed");

  b.n = 0;
  put(&b, 1, "{\"type\":\"object\",\"additionalProperties\":true,\"properties\":{\"");
  put(&b, N, "k");
  put(&b, 1, "\":{}}}");
  hostile(&b, 0, "a property name above", "long name");

  b.n = 0;
  put(&b, 1, "{\"type\":\"string\",\"pattern\":\"");
  put(&b, N, "a");
  put(&b, 1, "\"}");
  hostile(&b, 0, NULL, "long pattern");

  b.n = 0;
  put(&b, 1, "{\"type\":\"string\",\"pattern\":\"");
  put(&b, N, "(a|");
  put(&b, 1, "\"}");
  hostile(&b, 0, "nests too many groups", "deep pattern");
  free(b.s);
}

// Repeats that add nothing, and unions that refer to themselves: a few dozen
// bytes that used to run for hours. A run that takes a minute is stopped.
static void check_endless(void) {
  static const struct {
    const char *pattern, *good, *bad; // good is NULL when nothing matches
  } empty[] = {
      {"^(((){999999}){999999}){999999}$", "\"\"", "\"a\""},
      {"^(([]){9999}){9999}$", NULL, NULL},
      {"^(([]){0,9999}){9999}b$", "\"b\"", "\"\""},
      {"^x([]){5,10}$|^y$", "\"y\"", "\"x\""}, // no repeat of nothing is long enough
      {"^x([]|a){2,3}$", "\"xaa\"", "\"xa\""},
      {"^x(a|){2,3}$", "\"x\"", "\"xaaaa\""},
  };
  alarm(60);
  for (size_t i = 0; i < sizeof empty / sizeof *empty; ++i) {
    char schema[120];
    snprintf(schema, sizeof schema, "{\"type\":\"string\",\"pattern\":\"%s\"}", empty[i].pattern);
    machine m;
    if (empty[i].good) {
      check(accepts(JSON, schema, empty[i].good), "must accept", schema);
      check(!accepts(JSON, schema, empty[i].bad), "must refuse", schema);
      continue;
    }
    check(!open_schema(&m, schema, 0) && strstr(m.error, "matches nothing"), schema, m.error);
    close_machine(&m);
  }

  // Every level tries its body three times, and none of them adds a place.
  buffer b = {0};
  put(&b, 1, "{\"type\":\"string\",\"pattern\":\"^");
  put(&b, 60, "(");
  put(&b, 1, "[]");
  put(&b, 60, "){2,9}");
  put(&b, 1, "$|a\"}");
  hostile(&b, 0, "takes too many steps", "nested empty repeats");
  hostile(&b, 1, NULL, "nested empty repeats, relaxed");
  free(b.s);

  // A string that the reader may take for a number, so every choice is asked
  // whether it allows them all.
#define AGAIN "{\"$ref\":\"#/properties/a\"},"
  static const char *const unions[] = {
      OBJECT("\"a\":{\"anyOf\":[" AGAIN AGAIN AGAIN AGAIN AGAIN AGAIN "{\"type\":\"integer\",\"minimum\":1},{\"type\":\"string\"}]}", ""),
      OBJECT("\"a\":{\"anyOf\":[" AGAIN "{\"anyOf\":[" AGAIN AGAIN "{\"type\":\"null\"}]},"
             "{\"type\":\"integer\",\"minimum\":1},{\"type\":\"string\"}]}", ""),
  };
#undef AGAIN
  for (size_t i = 0; i < sizeof unions / sizeof *unions; ++i)
    for (int relax = 0; relax < 2; ++relax) {
      machine m; // relaxed, it only has to end
      int ok = open_as(&m, TAGGED, unions[i], relax);
      check(relax || (!ok && strstr(m.error, "cannot tell a string")), unions[i], m.error);
      close_machine(&m);
    }
  alarm(0);
}

// A random text the schema accepts, or 0 when none ended in time.
static int sample(machine *m, char *out, size_t size) {
  size_t n = 0;
  for (;;) {
    uint8_t can[256];
    uint32_t count = 0;
    for (unsigned c = 0; c < 256; ++c)
      if (qg_step(m->r, &m->at, (uint8_t)c, &m->next))
        can[count++] = (uint8_t)c;
    int done = qg_complete(&m->at);
    if (!count || (done && !dice(4))) {
      out[n] = 0;
      return done;
    }
    if (n + 1 == size)
      return 0;
    uint8_t c = can[dice(count)];
    // Close strings, lists and objects often, or most texts never end.
    for (uint32_t i = 0; i < count; ++i)
      if ((can[i] == '"' || can[i] == ']' || can[i] == '}') && !dice(n > size / 2 ? 2 : 8))
        c = can[i];
    out[n++] = (char)c;
    feed(m, (const char *)&c, 1);
  }
}

// For each line [schema, [text, ...]]: a 1 or 0 for every text, or the reason
// the schema is refused.
static int acceptance(void) {
  char *line = NULL;
  size_t cap = 0, i;
  while (getline(&line, &cap, stdin) > 0) {
    json_t *in = json_loads(line, 0, NULL), *text;
    char *schema = json_dumps(json_array_get(in, 0), JSON_ENCODE_ANY);
    machine m;
    if (!open_schema(&m, schema, 0)) {
      printf("refused: %s", m.error);
    } else {
      json_array_foreach(json_array_get(in, 1), i, text) {
        qg_start(m.r, &m.at);
        putchar('0' + (feed(&m, json_string_value(text), json_string_length(text)) &&
                       qg_complete(&m.at)));
      }
    }
    putchar('\n');
    close_machine(&m);
    free(schema);
    json_decref(in);
  }
  free(line);
  return 0;
}

static int samples(uint32_t count) {
  char *line = NULL;
  size_t cap = 0;
  static char text[4000];
  while (getline(&line, &cap, stdin) > 0) {
    machine m;
    if (!open_schema(&m, line, 0)) {
      printf("! %s\n", m.error);
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        qg_start(m.r, &m.at);
        if (sample(&m, text, sizeof text)) {
          json_t *one = json_string(text); // one line each
          json_dumpf(one, stdout, JSON_ENCODE_ANY | JSON_ENSURE_ASCII);
          putchar('\n');
          json_decref(one);
        }
      }
    }
    puts(".");
    close_machine(&m);
  }
  free(line);
  return 0;
}

static void check_examples(form as, const example *list, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const example *e = &list[i];
    char what[700];
    for (int k = 0; k < TEXTS && e->good[k]; ++k) {
      snprintf(what, sizeof what, "%s for %s", e->good[k], e->schema);
      check(accepts(as, e->schema, e->good[k]), "must accept", what);
    }
    for (int k = 0; k < TEXTS && e->bad[k]; ++k) {
      snprintf(what, sizeof what, "%s for %s", e->bad[k], e->schema);
      check(!accepts(as, e->schema, e->bad[k]), "must refuse", what);
    }
    check_masks(as, e->schema);
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "accept"))
    return acceptance();
  if (argc == 3 && !strcmp(argv[1], "sample"))
    return samples((uint32_t)strtoul(argv[2], NULL, 10));
  make_words();
  check_machine();
  check_free();
  check_long_run();
  check_alternatives();
  check_hostile();
  check_endless();
  check_examples(JSON, k_examples, sizeof k_examples / sizeof *k_examples);
  check_examples(TAGGED, k_tagged, sizeof k_tagged / sizeof *k_tagged);
  check_examples(MARKED, k_marked, sizeof k_marked / sizeof *k_marked);
  check_examples(SORTED, k_sorted, sizeof k_sorted / sizeof *k_sorted);
  check_examples(GUARDED, k_guarded, sizeof k_guarded / sizeof *k_guarded);
  for (size_t i = 0; i < sizeof k_refused_forms / sizeof *k_refused_forms; ++i) {
    machine m;
    int ok = open_as(&m, k_refused_forms[i].as, k_refused_forms[i].schema, 0);
    check(!ok, "must be refused", k_refused_forms[i].schema);
    check(ok || !strcmp(m.error, k_refused_forms[i].error), k_refused_forms[i].schema, m.error);
    close_machine(&m);
    ok = open_as(&m, k_refused_forms[i].as, k_refused_forms[i].schema, 1);
    check(ok, "must do its best", m.error);
    close_machine(&m);
  }
  for (size_t i = 0; i < sizeof k_refused / sizeof *k_refused; ++i) {
    machine m;
    int ok = open_schema(&m, k_refused[i].schema, 0);
    check(!ok, "must be refused", k_refused[i].schema);
    check(ok || !strcmp(m.error, k_refused[i].error), k_refused[i].schema, m.error);
    close_machine(&m);
  }
  printf("json_grammar_test: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures != 0;
}
