// Gemma 4 chat template, channel parser and bare-key tool call decoder.
#include "chat_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Gemma's template uses bare keys and a reserved string delimiter. JSON
// strings from OpenAI call history must be parsed before formatting.
#define GQUOTE "<|\"|>"
static int gem_key(const char *p) {
  if (!p || !*p)
    return 0;
  for (; *p; p++)
    if (!isalnum((unsigned char)*p) && !strchr("_-.", *p))
      return 0;
  return 1;
}
static int gem_compare(const void *a, const void *b) {
  const char *x = *(const char *const *)a, *y = *(const char *const *)b;
  return strcasecmp(x, y) ? strcasecmp(x, y) : strcmp(x, y);
}
static int gem_string(qc_buf *b, const char *s) {
  return !s || strstr(s, GQUOTE) || qc_buf_puts(b, GQUOTE) ||
         qc_buf_puts(b, s) || qc_buf_puts(b, GQUOTE);
}

enum gem_style { VALUE, PROPERTIES, TYPE, ITEMS, SCHEMA, DEFINITIONS };
typedef struct {
  qc_buf *out;
  int refs;
} gem_writer;

// The declaration template assumes a single type per property. Use its
// array-item notation when a property has several types or none. Keep the
// schema itself untouched for argument validation.
static int gem_type_list(json_t *types) {
  static const char *const names[] = {
      "array", "boolean", "integer", "null", "number", "object", "string"};
  const size_t count = sizeof names / sizeof *names;
  unsigned seen = 0;
  size_t i;
  json_t *v;
  json_array_foreach(types, i, v) {
    const char *s = json_string_value(v);
    if (!s)
      return 0;
    size_t j = 0;
    while (j < count && strcmp(s, names[j]))
      j++;
    if (j == count || (seen & (1u << j)))
      return 0;
    seen |= 1u << j;
  }
  return seen != 0;
}

static int gem_value(gem_writer *w, json_t *v, enum gem_style style, int depth);
static int gem_schema(gem_writer *w, json_t *v, int depth) {
  qc_buf *b = w->out;
  if (!json_is_object(v))
    return -1;
  json_t *kind = json_object_get(v, "type");
  if (!kind || json_is_array(kind))
    return gem_value(w, v, SCHEMA, depth);
  const char *type = json_string_value(kind);
  if (!type || !*type || qc_buf_puts(b, "{"))
    return -1;
  const char *fields[] = {"description", "enum",     "items", "nullable",
                          "properties",  "required", "type"};
  int comma = 0;
  for (size_t i = 0; i < 7; i++) {
    json_t *x = json_object_get(v, fields[i]);
    if ((i == 0 && !json_string_length(x)) ||
        (i == 1 && (strcasecmp(type, "string") || !json_array_size(x))) ||
        (i == 2 && (strcasecmp(type, "array") || !json_object_size(x))) ||
        (i == 3 && !json_is_true(x)) ||
        (i == 4 && strcasecmp(type, "object")) ||
        (i == 5 && (strcasecmp(type, "object") || !json_array_size(x))))
      continue;
    if ((comma && qc_buf_puts(b, ",")) || qc_buf_puts(b, fields[i]) ||
        qc_buf_puts(b, ":"))
      return -1;
    comma = 1;
    if (i == 4 && !x) {
      if (qc_buf_puts(b, "{}"))
        return -1;
    } else if (gem_value(w, x,
                         i == 2   ? ITEMS
                         : i == 4 ? PROPERTIES
                         : i == 6 ? TYPE
                                  : VALUE,
                         depth + 1))
      return -1;
  }
  return qc_buf_puts(b, "}");
}

// Only schema keywords determine how to write nested types. A property
// or a literal object can itself have a field named "type".
static enum gem_style gem_child(enum gem_style style, const char *key) {
  if (style == DEFINITIONS)
    return SCHEMA;
  if (style != ITEMS && style != SCHEMA)
    return VALUE;
  if (!strcmp(key, "type"))
    return TYPE;
  if (!strcmp(key, "properties"))
    return PROPERTIES;
  if (!strcmp(key, "$defs") || (style == SCHEMA && !strcmp(key, "definitions")))
    return DEFINITIONS;
  if (style == SCHEMA && (!strcmp(key, "anyOf") || !strcmp(key, "oneOf") ||
                          !strcmp(key, "allOf") || !strcmp(key, "items") ||
                          !strcmp(key, "prefixItems") || !strcmp(key, "additionalProperties")))
    return SCHEMA;
  return VALUE;
}

static int gem_value(gem_writer *w, json_t *v, enum gem_style style, int depth) {
  qc_buf *b = w->out;
  if (!v || depth > 40 ||
      ((style == PROPERTIES || style == DEFINITIONS) && !json_is_object(v)))
    return -1;
  if (json_is_string(v)) {
    const char *s = json_string_value(v);
    if (strlen(s) != json_string_length(v))
      return -1;
    if (style != TYPE)
      return gem_string(b, s);
    char name[32];
    if (strlen(s) >= sizeof name)
      return -1;
    size_t i = 0;
    for (; s[i]; i++)
      name[i] = toupper((unsigned char)s[i]);
    name[i] = 0;
    return gem_string(b, name);
  }
  if (json_is_array(v)) {
    if (qc_buf_puts(b, "["))
      return -1;
    size_t i;
    json_t *x;
    json_array_foreach(v, i,
                       x) if ((i && qc_buf_puts(b, ",")) ||
                              gem_value(w, x, style, depth + 1)) return -1;
    return qc_buf_puts(b, "]");
  }
  if (!json_is_object(v))
    return qc_dumps(v, b);
  if (style == SCHEMA) {
    json_t *kind = json_object_get(v, "type");
    if (kind && !json_string_length(kind) && !gem_type_list(kind))
      return -1;
  }
  if (qc_buf_puts(b, "{"))
    return -1;
  size_t n = 0;
  const char **keys = calloc(json_object_size(v) + 1, sizeof *keys);
  if (!keys)
    return -1;
  const char *k;
  json_t *x;
  json_object_foreach(v, k, x) if (style != ITEMS || !json_is_null(x))
      keys[n++] = k;
  qsort(keys, n, sizeof *keys, gem_compare);
  int rc = 0;
  for (size_t i = 0; !rc && i < n; i++) {
    k = keys[i];
    x = json_object_get(v, k);
    enum gem_style sub = gem_child(style, k);
    int ref = (style == ITEMS || style == SCHEMA) && !strcmp(k, "$ref");
    if (ref)
      w->refs = 1;
    // '$' is only legal on a schema keyword, never in a property or tool name.
    rc = (ref && !json_is_string(x)) || (!ref && sub != DEFINITIONS && !gem_key(k)) ||
         (i && qc_buf_puts(b, ",")) || qc_buf_puts(b, k) ||
         qc_buf_puts(b, ":") ||
         (style == PROPERTIES ? gem_schema(w, x, depth + 1)
                              : gem_value(w, x, sub, depth + 1));
  }
  free(keys);
  return rc || qc_buf_puts(b, "}");
}

static int gem_literal(qc_buf *b, json_t *v) {
  return gem_value(&(gem_writer){.out = b}, v, VALUE, 0);
}

static int gem_parameters(qc_buf *b, json_t *params) {
  if (params && !json_is_object(params))
    return -1;
  if (!json_object_size(params))
    return 0;
  json_t *props = json_object_get(params, "properties"),
         *required = json_object_get(params, "required");
  const char *type = json_string_value(json_object_get(params, "type"));
  if ((type && strcasecmp(type, "object")) || (props && !json_is_object(props)) ||
      (required && !json_is_array(required)) || qc_buf_puts(b, ",parameters:{"))
    return -1;

  gem_writer w = {.out = b};
  if (json_object_size(props) &&
      (qc_buf_puts(b, "properties:") || gem_value(&w, props, PROPERTIES, 0) ||
       qc_buf_puts(b, ",")))
    return -1;
  // Write definitions once. Recursive references cannot be expanded in place.
  if (w.refs) {
    const char *defs[] = {"$defs", "definitions"};
    for (int i = 0; i < 2; i++) {
      json_t *d = json_object_get(params, defs[i]);
      if (d && (!json_is_object(d) || qc_buf_puts(b, defs[i]) || qc_buf_puts(b, ":") ||
                gem_value(&w, d, DEFINITIONS, 0) || qc_buf_puts(b, ",")))
        return -1;
    }
  }
  if (json_array_size(required) &&
      (qc_buf_puts(b, "required:") || gem_literal(b, required) || qc_buf_puts(b, ",")))
    return -1;
  return qc_buf_puts(b, "type:" GQUOTE "OBJECT" GQUOTE "}");
}

static int gem_tools(qc_buf *b, const json_t *tools) {
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    json_t *fn = json_object_get(tool, "function"),
           *params = json_object_get(fn, "parameters");
    const char *name = json_string_value(json_object_get(fn, "name"));
    const char *description =
        json_string_value(json_object_get(fn, "description"));
    json_t *kind = json_object_get(tool, "type");
    if ((kind && (!json_is_string(kind) || strcmp(json_string_value(kind), "function"))) ||
        !gem_key(name) || qc_buf_puts(b, "<|tool>declaration:") ||
        qc_buf_puts(b, name) || qc_buf_puts(b, "{description:") ||
        gem_string(b, description ? description : "") || gem_parameters(b, params) ||
        qc_buf_puts(b, "}<tool|>"))
      return -1;
  }
  return 0;
}
static int gem_history(qc_buf *b, json_t *calls) {
  size_t i;
  json_t *call;
  json_array_foreach(calls, i, call) {
    json_t *fn = json_object_get(call, "function"),
           *args = json_object_get(fn, "arguments");
    const char *name = json_string_value(json_object_get(fn, "name"));
    json_t *obj =
        json_is_string(args)
            ? json_loads(json_string_value(args), JSON_REJECT_DUPLICATES, NULL)
            : json_incref(args);
    int rc = !gem_key(name) || !json_is_object(obj) ||
             qc_buf_puts(b, "<|tool_call>call:") || qc_buf_puts(b, name) ||
             gem_literal(b, obj) || qc_buf_puts(b, "<tool_call|>");
    json_decref(obj);
    if (rc)
      return -1;
  }
  return 0;
}
static int gem_response(qc_buf *b, json_t *calls, json_t *result) {
  size_t i;
  json_t *call, *content = json_object_get(result, "content");
  const char *name = NULL;
  json_t *id = json_object_get(result, "tool_call_id");
  if (!json_string_length(id))
    return -1;
  json_array_foreach(calls, i, call) {
    if (json_equal(json_object_get(call, "id"), id))
      name = json_string_value(json_object_get(json_object_get(call, "function"), "name"));
  }
  if (!gem_key(name) || qc_buf_puts(b, "<|tool_response>response:") ||
      qc_buf_puts(b, name))
    return -1;
  if (json_is_object(content)) {
    if (gem_literal(b, content))
      return -1;
  } else {
    if (qc_buf_puts(b, "{value:"))
      return -1;
    if (json_is_array(content)) {
      size_t j;
      json_t *item;
      if (qc_buf_puts(b, GQUOTE))
        return -1;
      json_array_foreach(content, j, item) {
        const char *text = json_string_value(json_object_get(item, "text"));
        if (!text || strstr(text, GQUOTE) || qc_buf_puts(b, text))
          return -1;
      }
      if (qc_buf_puts(b, GQUOTE))
        return -1;
    } else if (gem_literal(b, content))
      return -1;
    if (qc_buf_puts(b, "}"))
      return -1;
  }
  return qc_buf_puts(b, "<tool_response|>");
}
enum { NOT_SYSTEM, LEADING_SYSTEM, LATER_SYSTEM };
static int gemma_text(qc_segments *s, qc_buf *out, json_t *value, int model,
                      int system) {
  int parts = json_is_array(value);
  for (size_t i = 0; i < (parts ? json_array_size(value) : 1); ++i) {
    json_t *v = parts ? json_array_get(value, i) : value;
    if (parts) {
      const char *type = json_string_value(json_object_get(v, "type"));
      if (!type)
        return qc_seg_bad(s, "missing part type");
      if (strcmp(type, "text") && strcmp(type, "input_text")) {
        if (model || system)
          return qc_seg_bad(s, "Gemma media requires a user message");
        const char *marker =
            (!strcmp(type, "image_url") || !strcmp(type, "image")) ? "<|image|>"
            : (!strcmp(type, "input_audio") || !strcmp(type, "audio"))
                ? "<|audio|>"
            : (!strcmp(type, "video_url") || !strcmp(type, "video"))
                ? "<|video|>"
                : NULL;
        if (!marker || !json_object_get(v, type))
          return qc_seg_bad(s, "unsupported or missing Gemma attachment");
        if (qc_buf_puts(out, marker))
          return -1;
        continue;
      }
      v = json_object_get(v, "text");
    }
    const char *p = json_string_value(v);
    if (!p || strlen(p) != json_string_length(v))
      return qc_seg_bad(s, "expected Gemma 4 message text without embedded NUL");
    qc_buf clean = {0};
    if (model) {
      // Drop prior thought channels, including an unfinished final one.
      for (;;) {
        const char *end = strstr(p, "<channel|>");
        const char *open = strstr(p, "<|channel>");
        const char *until = end ? end : p + strlen(p);
        if (open && open < until)
          until = open;
        if (qc_buf_put(&clean, p, (size_t)(until - p))) {
          qc_buf_free(&clean);
          return -1;
        }
        if (!end)
          break;
        p = end + strlen("<channel|>");
      }
      p = clean.data ? clean.data : "";
    }
    qc_strip_copy(p, strlen(p), out, s);
    qc_buf_free(&clean);
    if (s->failed || (parts && system == LEADING_SYSTEM && qc_buf_puts(out, " ")))
      return -1;
  }
  return 0;
}

// plain: the small models' template, which starts a reply without thinking right
// after the turn marker instead of after an empty thought.
static int encode_gemma(qc_segments *s, const json_t *messages,
                        const json_t *tools, const qc_options *o, int plain,
                        qc_buf *b) {
  if (tools && !json_is_null(tools) && !json_is_array(tools))
    return qc_seg_bad(s, "expected a tools array");
  int pending = 0;
  size_t last_user = 0;
  for (size_t j = 0; j < json_array_size(messages); j++) {
    const char *r = qc_role_of(json_array_get(messages, j));
    if (r && !strcmp(r, "user"))
      last_user = j;
  }
  int thinking = o->effort != QC_EFFORT_OFF;
  if (qc_buf_puts(b, "<bos>"))
    return -1;
  int user = 0, previous_model = 0;
  size_t i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = qc_role_of(m);
    if (!role)
      return qc_seg_bad(s, "missing Gemma 4 role");
    int system = !i && (!strcmp(role, "system") || !strcmp(role, "developer")) ? LEADING_SYSTEM
                 : i && !strcmp(role, "system")                                ? LATER_SYSTEM
                                                                               : NOT_SYSTEM;
    int model = !strcmp(role, "assistant");
    if (!system && !model && strcmp(role, "user"))
      return qc_seg_bad(s, "expected optional leading system or developer, system, user and "
                    "assistant text");
    json_t *calls = json_object_get(m, "tool_calls");
    if ((calls && !json_is_null(calls) && (!model || !json_is_array(calls))) ||
        json_object_get(m, "tool_responses"))
      return qc_seg_bad(s, "invalid Gemma tool history");
    if (!i && (system || thinking || json_array_size(tools))) {
      if (qc_buf_puts(b, "<|turn>system\n") ||
          (thinking && qc_buf_puts(b, "<|think|>\n")) ||
          (system && gemma_text(s, b, json_object_get(m, "content"), 0, LEADING_SYSTEM)) ||
          gem_tools(b, tools) || qc_buf_puts(b, "<turn|>\n"))
        return qc_seg_bad(s, "invalid Gemma system message or function declaration");
      if (system)
        continue;
    }
    if (!model && !system)
      user = 1;
    if ((!(model && previous_model) &&
         qc_buf_puts(b, model    ? "<|turn>model\n"
                        : system ? "<|turn>system\n"
                                 : "<|turn>user\n")))
      return -1;
    pending = json_array_size(calls) > 0;
    json_t *content = json_object_get(m, "content");
    if (pending) {
      const char *thought = json_string_value(json_object_get(m, "reasoning"));
      if (!thought)
        thought = json_string_value(json_object_get(m, "reasoning_content"));
      if (i > last_user && thought && *thought &&
          (qc_buf_puts(b, "<|channel>thought\n") || qc_buf_puts(b, thought) ||
           qc_buf_puts(b, "\n<channel|>")))
        return -1;
      if (gem_history(b, calls))
        return qc_seg_bad(s, "invalid Gemma function call");
      int replies = 0;
      while (i + 1 < json_array_size(messages)) {
        json_t *result = json_array_get(messages, i + 1);
        const char *next = qc_role_of(result);
        if (!next || strcmp(next, "tool"))
          break;
        if (gem_response(b, calls, result))
          return qc_seg_bad(s, "invalid or unmatched tool result");
        replies++;
        i++;
      }
      if (!replies && qc_buf_puts(b, "<|tool_response>"))
        return -1;
    }
    size_t start = b->len;
    if ((!pending || (content && !json_is_null(content))) &&
        gemma_text(s, b, content, model, system))
      return -1;
    if ((!pending || b->len > start) && qc_buf_puts(b, "<turn|>\n"))
      return -1;
    previous_model = model;
  }
  if (!user)
    return qc_seg_bad(s, "Gemma 4 requires a user query");
  return o->generation_prompt && !pending &&
         (qc_buf_puts(b, "<|turn>model\n") ||
          (!thinking && !plain && qc_buf_puts(b, "<|channel>thought\n<channel|>")));
}

// One call's text between the control IDs, as _CALL_RE and _decode_call read
// it. Returns 0 and calls the sink, or -1 when the markup does not match.
// Convert Gemma's bare object keys and delimiter-quoted strings to JSON.
// Jansson then validates nesting, numbers, booleans and duplicate keys.
static int gem_read_call(qc_parser *p) {
  char *s = p->call.data;
  if (!s || strncmp(s, "call:", 5) || strlen(s) != p->call.len)
    return -1;
  char *start = strchr(s + 5, '{');
  if (!start)
    return -1;
  *start = 0;
  const char *name = s + 5;
  int known = 0;
  size_t i;
  json_t *tool;
  json_array_foreach(p->tools, i, tool) {
    const char *fn = json_string_value(
        json_object_get(json_object_get(tool, "function"), "name"));
    if (fn && !strcmp(fn, name))
      known = 1;
  }
  if (!known || !gem_key(name))
    return -1;
  *start = '{';
  qc_buf json = {0};
  int rc = -1;
  for (const char *c = start; *c;) {
    if (!strncmp(c, GQUOTE, 5)) {
      c += 5;
      const char *end = strstr(c, GQUOTE);
      if (!end)
        goto done;
      json_t *v = json_stringn(c, end - c);
      if (!v)
        goto done;
      int st = qc_dumps(v, &json);
      json_decref(v);
      if (st)
        goto done;
      c = end + 5;
    } else if (isalnum((unsigned char)*c) || *c == '_' || *c == '-' ||
               *c == '.') {
      const char *a = c;
      while (*c && (isalnum((unsigned char)*c) || strchr("_-.", *c)))
        ++c;
      const char *z = c;
      while (isspace((unsigned char)*z))
        ++z;
      if ((*z == ':' && qc_buf_puts(&json, "\"")) ||
          qc_buf_put(&json, a, c - a) ||
          (*z == ':' && qc_buf_puts(&json, "\"")))
        goto done;
    } else if (*c == '"' || qc_buf_put(&json, c++, 1))
      goto done;
  }
  json_t *obj = json_loadb(json.data, json.len, JSON_REJECT_DUPLICATES, NULL);
  if (json_is_object(obj)) {
    *start = 0;
    if (p->sink.tool_call)
      p->sink.tool_call(p->sink.context, name, json.data);
    ++p->calls;
    rc = 0;
  }
  json_decref(obj);
done:
  qc_buf_free(&json);
  return rc;
}
#undef GQUOTE

static uint32_t gemma4_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  (void)t;
  stops[0] = 1;
  stops[1] = 106;
  stops[2] = 50;
  return 3;
}

static uint32_t gemma4_reasoning_close_id(const qt_tokenizer *t) {
  (void)t;
  return 101;
}

static int gemma4_render(const qt_tokenizer *t, qc_segments *s,
                         const json_t *messages, const json_t *tools,
                         const qc_options *o, qt_ids *ids, qc_buf *text) {
  qc_buf prompt = {0};
  int st = encode_gemma(s, messages, tools, o,
                        (qt_quirks(t) & QD_TOK_GEMMA_PLAIN_REPLY) != 0, &prompt) ||
           qc_render_prompt_buf(t, s, &prompt, ids, text);
  qc_buf_free(&prompt);
  return st ? -1 : 0;
}

static void gemma4_parser_init(qc_parser *p, const qt_tokenizer *t,
                               int in_reasoning) {
  (void)t;
  (void)in_reasoning;
  p->state = QC_CONTENT;
  p->think_open = 100;
  p->think_close = 101;
  p->im_end = 106;
  p->eos = 1;
  p->call_open = 48;
  p->call_close = 49;
}

static int gemma4_parser_push(qc_parser *p, uint32_t id) {
  if (id == p->im_end || id == p->eos)
    return 1;
  if (p->state != QC_CALL) {
    if (id == 50)
      return 1;
    if (id == p->think_open || id == p->think_close) {
      if (p->held.len)
        qc_parser_flush(p, 1);
      p->gemma_header = id == p->think_open;
      p->state = p->gemma_header ? QC_REASONING : QC_CONTENT;
      return 0;
    }
    if (p->gemma_header) {
      size_t len;
      const uint8_t *b = qt_bytes(p->t, id, &len);
      if (!b || qc_buf_put(&p->held, b, len))
        return -1;
      ++p->reasoning_tokens;
      if (p->held.len < 8 && !memcmp(p->held.data, "thought\n", p->held.len))
        return 0;
      if (p->held.len >= 8 && !memcmp(p->held.data, "thought\n", 8)) {
        p->held.len -= 8;
        memmove(p->held.data, p->held.data + 8, p->held.len);
      }
      p->gemma_header = 0;
      qc_parser_flush(p, 0);
      return 0;
    }
  }
  return qc_parser_push_default(p, id);
}

const qc_chat_ops qc_gemma4_chat_ops = {
    .format = QT_FORMAT_GEMMA4,
    .stop_ids = gemma4_stop_ids,
    .reasoning_close_id = gemma4_reasoning_close_id,
    .render = gemma4_render,
    .parser_init = gemma4_parser_init,
    .parser_push = gemma4_parser_push,
    .read_call = gem_read_call,
};
