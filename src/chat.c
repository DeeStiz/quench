// Qwen4's chat protocol. See chat.h.
#include "chat.h"

#include <math.h>
#include <stdarg.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

int qc_buf_put(qc_buf *b, const void *data, size_t len) {
  if (b->len + len + 1 > b->capacity) {
    size_t capacity = b->capacity ? b->capacity : 256;
    while (capacity < b->len + len + 1)
      capacity *= 2;
    char *p = realloc(b->data, capacity);
    if (!p)
      return -1;
    b->data = p;
    b->capacity = capacity;
  }
  if (len)
    memcpy(b->data + b->len, data, len);
  b->len += len;
  b->data[b->len] = 0;
  return 0;
}

int qc_buf_puts(qc_buf *b, const char *s) { return qc_buf_put(b, s, strlen(s)); }

void qc_buf_free(qc_buf *b) {
  free(b->data);
  b->data = NULL;
  b->len = b->capacity = 0;
}

// ---- json.dumps ---------------------------------------------------------

static int dump_string(const char *s, size_t n, qc_buf *out) {
  int status = qc_buf_put(out, "\"", 1);
  size_t start = 0;
  for (size_t i = 0; i < n && !status; ++i) {
    unsigned char c = (unsigned char)s[i];
    const char *escape = NULL;
    char hex[8];
    switch (c) {
    case '"': escape = "\\\""; break;
    case '\\': escape = "\\\\"; break;
    case '\n': escape = "\\n"; break;
    case '\r': escape = "\\r"; break;
    case '\t': escape = "\\t"; break;
    case '\b': escape = "\\b"; break;
    case '\f': escape = "\\f"; break;
    default:
      if (c < 0x20) {
        snprintf(hex, sizeof hex, "\\u%04x", c);
        escape = hex;
      }
    }
    if (escape) {
      status = qc_buf_put(out, s + start, i - start) || qc_buf_puts(out, escape);
      start = i + 1;
    }
  }
  return status || qc_buf_put(out, s + start, n - start) ||
         qc_buf_put(out, "\"", 1);
}

// repr(float): the shortest digits that read back, fixed notation when the
// decimal exponent is in [-4, 16), else d.ddde+XX.
static int dump_real(double v, qc_buf *out) {
  if (isnan(v))
    return qc_buf_puts(out, "NaN");
  if (isinf(v))
    return qc_buf_puts(out, v > 0 ? "Infinity" : "-Infinity");
  char e[40];
  for (int p = 0; p < 17; ++p) {
    snprintf(e, sizeof e, "%.*e", p, v);
    if (strtod(e, NULL) == v)
      break;
  }
  // e: [-]d[.ddd]e[+-]XX
  const char *s = e;
  int negative = *s == '-';
  if (negative)
    ++s;
  char digits[24];
  size_t nd = 0;
  for (; *s && *s != 'e'; ++s)
    if (*s != '.')
      digits[nd++] = *s;
  int exponent = atoi(s + 1);
  while (nd > 1 && digits[nd - 1] == '0')
    --nd;
  char text[64];
  size_t k = 0;
  if (negative)
    text[k++] = '-';
  int point = exponent + 1; // digits before the decimal point
  if (point > -4 && point <= 16) {
    if (point <= 0) {
      text[k++] = '0';
      text[k++] = '.';
      for (int i = 0; i < -point; ++i)
        text[k++] = '0';
      for (size_t i = 0; i < nd; ++i)
        text[k++] = digits[i];
    } else {
      for (int i = 0; i < point; ++i)
        text[k++] = (size_t)i < nd ? digits[i] : '0';
      text[k++] = '.';
      if ((size_t)point < nd)
        for (size_t i = (size_t)point; i < nd; ++i)
          text[k++] = digits[i];
      else
        text[k++] = '0';
    }
    text[k] = 0;
  } else {
    text[k++] = digits[0];
    if (nd > 1) {
      text[k++] = '.';
      for (size_t i = 1; i < nd; ++i)
        text[k++] = digits[i];
    }
    snprintf(text + k, sizeof text - k, "e%c%02d", exponent < 0 ? '-' : '+',
             exponent < 0 ? -exponent : exponent);
  }
  return qc_buf_puts(out, text);
}

int qc_dumps(const json_t *v, qc_buf *out) {
  char number[32];
  switch (json_typeof(v)) {
  case JSON_OBJECT: {
    int status = qc_buf_put(out, "{", 1), first = 1;
    const char *key;
    size_t key_len;
    json_t *item;
    json_object_keylen_foreach((json_t *)v, key, key_len, item) {
      status = status || (!first && qc_buf_put(out, ", ", 2)) ||
               dump_string(key, key_len, out) || qc_buf_put(out, ": ", 2) ||
               qc_dumps(item, out);
      first = 0;
    }
    return status || qc_buf_put(out, "}", 1);
  }
  case JSON_ARRAY: {
    int status = qc_buf_put(out, "[", 1);
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)v, i, item)
      status = status || (i && qc_buf_put(out, ", ", 2)) || qc_dumps(item, out);
    return status || qc_buf_put(out, "]", 1);
  }
  case JSON_STRING:
    return dump_string(json_string_value(v), json_string_length(v), out);
  case JSON_INTEGER:
    snprintf(number, sizeof number, "%lld", (long long)json_integer_value(v));
    return qc_buf_puts(out, number);
  case JSON_REAL:
    return dump_real(json_real_value(v), out);
  case JSON_TRUE:
    return qc_buf_puts(out, "true");
  case JSON_FALSE:
    return qc_buf_puts(out, "false");
  case JSON_NULL:
    return qc_buf_puts(out, "null");
  }
  return -1;
}

// ---- Rendering ----------------------------------------------------------

int qc_effort(int enable_thinking, const char *effort, int *out, char *error,
              size_t size) {
  int level = -1;
  if (effort) {
    static const char *const names[] = {"off", "low", "high", "xhigh"};
    for (int i = 0; i < 4; ++i)
      if (!strcmp(effort, names[i]))
        level = i;
    if (level < 0)
      return fail(error, size,
                  "unsupported reasoning_effort value: '%s', expected one of "
                  "xhigh, high, low, off",
                  effort);
  }
  // THINKING_MAPPING
  if (enable_thinking < 0)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else if (!enable_thinking && (level < 0 || level == QC_EFFORT_OFF))
    *out = QC_EFFORT_OFF;
  else if (enable_thinking && level != QC_EFFORT_OFF)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else
    return fail(error, size, "conflicting thinking settings: enable_thinking=%s "
                "reasoning_effort=%s",
                enable_thinking ? "True" : "False", effort ? effort : "None");
  return 0;
}

typedef struct {
  char *text;
  size_t len;
  int special;
} segment;

typedef struct {
  segment *items;
  size_t count, capacity;
  char *error;
  size_t error_size;
  int failed;
} segments;

static void add(segments *s, const char *text, size_t len, int special) {
  if (s->failed || !len)
    return;
  if (s->count == s->capacity) {
    size_t capacity = s->capacity ? s->capacity * 2 : 64;
    segment *items = realloc(s->items, capacity * sizeof *items);
    if (!items) {
      s->failed = fail(s->error, s->error_size, "out of memory");
      return;
    }
    s->items = items;
    s->capacity = capacity;
  }
  char *copy = malloc(len + 1);
  if (!copy) {
    s->failed = fail(s->error, s->error_size, "out of memory");
    return;
  }
  memcpy(copy, text, len);
  copy[len] = 0;
  s->items[s->count++] = (segment){copy, len, special};
}

static void sp(segments *s, const char *text) { add(s, text, strlen(text), 1); }
static void dt(segments *s, const char *text, size_t len) { add(s, text, len, 0); }

static int bad(segments *s, const char *format, ...) {
  if (!s->failed) {
    va_list args;
    va_start(args, format);
    vsnprintf(s->error, s->error_size, format, args);
    va_end(args);
  }
  s->failed = -1;
  return -1;
}

// _as_text: strings as they are, anything else as json.dumps.
static void as_text(segments *s, const json_t *v, qc_buf *out) {
  if (json_is_string(v)) {
    if (qc_buf_put(out, json_string_value(v), json_string_length(v)))
      bad(s, "out of memory");
  } else if (qc_dumps(v, out)) {
    bad(s, "out of memory");
  }
}

static void dt_value(segments *s, const json_t *v) {
  qc_buf b = {0};
  as_text(s, v, &b);
  dt(s, b.data, b.len);
  qc_buf_free(&b);
}

static const char *role_of(const json_t *m) {
  return json_string_value(json_object_get(m, "role"));
}

static void render_content(segments *s, const json_t *content) {
  if (!content || json_is_null(content))
    return;
  if (json_is_string(content)) {
    dt(s, json_string_value(content), json_string_length(content));
    return;
  }
  if (json_is_array(content)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)content, i, part) {
      if (json_is_string(part)) {
        dt(s, json_string_value(part), json_string_length(part));
        continue;
      }
      if (!json_is_object(part)) {
        bad(s, "unsupported content part");
        return;
      }
      const char *type = json_string_value(json_object_get(part, "type"));
      if (type && !strcmp(type, "text")) {
        json_t *text = json_object_get(part, "text");
        if (text && !json_is_string(text)) {
          bad(s, "a text part's text must be a string");
          return;
        }
        if (text)
          dt(s, json_string_value(text), json_string_length(text));
      } else if (type && (!strcmp(type, "image") || !strcmp(type, "image_url"))) {
        sp(s, "<|vision_start|><|image_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "video") || !strcmp(type, "video_url"))) {
        sp(s, "<|vision_start|><|video_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "audio") || !strcmp(type, "audio_url"))) {
        sp(s, "<|audio_start|><|audio_pad|><|audio_end|>");
      } else {
        bad(s, "unsupported content part type: '%s'", type ? type : "None");
        return;
      }
    }
    return;
  }
  dt_value(s, content);
}

// str.isspace() for the code point starting at p (len bytes left); returns
// its byte width or 0.
static size_t space_width(const unsigned char *p, size_t len) {
  if (!len)
    return 0;
  unsigned c = p[0];
  if ((c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20))
    return 1;
  if (c == 0xC2 && len >= 2 && (p[1] == 0x85 || p[1] == 0xA0))
    return 2;
  if (c == 0xE1 && len >= 3 && p[1] == 0x9A && p[2] == 0x80)
    return 3; // U+1680
  if (c == 0xE2 && len >= 3) {
    unsigned v = (unsigned)(p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    unsigned cp = 0x2000 | v;
    if (p[1] == 0x80 && ((cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
                         cp == 0x2029 || cp == 0x202F))
      return 3;
    if (p[1] == 0x81 && p[2] == 0x9F)
      return 3; // U+205F
  }
  if (c == 0xE3 && len >= 3 && p[1] == 0x80 && p[2] == 0x80)
    return 3; // U+3000
  return 0;
}

static void lstrip(segment *g) {
  size_t i = 0, w;
  while ((w = space_width((unsigned char *)g->text + i, g->len - i)))
    i += w;
  memmove(g->text, g->text + i, g->len - i + 1);
  g->len -= i;
}

// The length without trailing whitespace.
static size_t rstripped(const char *text, size_t len) {
  size_t end = len;
  for (;;) {
    size_t back = 0;
    for (size_t k = 1; k <= 3 && k <= end; ++k) {
      unsigned char c = (unsigned char)text[end - k];
      if ((c & 0xC0) != 0x80) {
        if (space_width((const unsigned char *)text + end - k, k) == k)
          back = k;
        break;
      }
    }
    if (!back)
      return end;
    end -= back;
  }
}

static void rstrip(segment *g) {
  g->len = rstripped(g->text, g->len);
  g->text[g->len] = 0;
}

static void strip_copy(const char *text, size_t len, qc_buf *out, segments *s) {
  size_t i = 0, w;
  while ((w = space_width((const unsigned char *)text + i, len - i)))
    i += w;
  size_t end = rstripped(text + i, len - i);
  if (qc_buf_put(out, text + i, end))
    bad(s, "out of memory");
}

static void reasoning_text(segments *s, const json_t *r, qc_buf *out) {
  if (!r || json_is_null(r))
    return;
  if (json_is_array(r)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)r, i, part) {
      json_t *type = json_object_get(part, "type");
      if (json_is_string(part)) {
        as_text(s, part, out);
      } else if (json_is_object(part) &&
                 (!type || json_is_null(type) ||
                  (json_is_string(type) && !strcmp(json_string_value(type), "text")))) {
        json_t *text = json_object_get(part, "text");
        if (text)
          as_text(s, text, out);
      } else {
        as_text(s, part, out);
      }
    }
    return;
  }
  as_text(s, r, out);
}

// _normalize_arguments, appending "<parameter=k>\nv\n</parameter>\n" pairs.
static void tool_arguments(segments *s, const json_t *arguments, qc_buf *body) {
  json_t *parsed = NULL;
  if (!arguments || json_is_null(arguments))
    return;
  if (json_is_string(arguments)) {
    qc_buf trimmed = {0};
    strip_copy(json_string_value(arguments), json_string_length(arguments),
               &trimmed, s);
    if (!trimmed.len) {
      qc_buf_free(&trimmed);
      return;
    }
    json_error_t e;
    parsed = json_loadb(trimmed.data, trimmed.len,
                        JSON_DECODE_ANY | JSON_ALLOW_NUL, &e);
    qc_buf_free(&trimmed);
    if (!parsed) {
      bad(s, "tool arguments not valid JSON: %s", json_string_value(arguments));
      return;
    }
    arguments = parsed;
  }
  const json_t *objects[1] = {arguments};
  const json_t *const *list = objects;
  size_t count = 1;
  if (json_is_array(arguments)) {
    count = json_array_size(arguments);
    list = NULL;
  } else if (!json_is_object(arguments)) {
    bad(s, "unsupported arguments type");
  }
  for (size_t i = 0; i < count && !s->failed; ++i) {
    const json_t *object = list ? list[i] : json_array_get(arguments, i);
    if (!json_is_object(object)) {
      bad(s, "list argument element must be dict");
      break;
    }
    const char *key;
    size_t key_len;
    json_t *value;
    json_object_keylen_foreach((json_t *)object, key, key_len, value) {
      if (qc_buf_puts(body, "<parameter=") || qc_buf_put(body, key, key_len) ||
          qc_buf_puts(body, ">\n"))
        bad(s, "out of memory");
      as_text(s, value, body);
      if (qc_buf_puts(body, "\n</parameter>\n"))
        bad(s, "out of memory");
    }
  }
  json_decref(parsed);
}

static void tool_call(segments *s, const json_t *tc) {
  const json_t *source = tc, *function = json_object_get(tc, "function");
  if (json_is_object(function))
    source = function;
  const json_t *name = json_object_get(source, "name");
  if (name && !json_is_string(name)) {
    bad(s, "a tool call's name must be a string");
    return;
  }
  qc_buf body = {0};
  if (qc_buf_puts(&body, "<function=") ||
      (name && qc_buf_put(&body, json_string_value(name), json_string_length(name))) ||
      qc_buf_puts(&body, ">\n"))
    bad(s, "out of memory");
  tool_arguments(s, json_object_get(source, "arguments"), &body);
  if (qc_buf_puts(&body, "</function>\n"))
    bad(s, "out of memory");
  sp(s, "<tool_call>\n");
  dt(s, body.data, body.len);
  sp(s, "</tool_call>");
  qc_buf_free(&body);
}

static void render_assistant(segments *s, const json_t *m, int thinking_off) {
  (void)thinking_off;
  sp(s, "<|im_start|>assistant\n");
  size_t start = s->count;
  render_content(s, json_object_get(m, "content"));
  size_t end = s->count;
  if (s->failed)
    return;
  for (size_t i = start; i < end; ++i) {
    segment *g = &s->items[i];
    if (g->special)
      break;
    lstrip(g);
    if (g->len)
      break;
  }
  for (size_t i = end; i-- > start;) {
    segment *g = &s->items[i];
    if (g->special)
      break;
    rstrip(g);
    if (g->len)
      break;
  }
  // The content segments move after the think block.
  size_t moved = end - start;
  segment *content = malloc((moved ? moved : 1) * sizeof *content);
  if (!content) {
    bad(s, "out of memory");
    return;
  }
  memcpy(content, s->items + start, moved * sizeof *content);
  s->count = start;
  qc_buf r = {0}, stripped = {0};
  reasoning_text(s, json_object_get(m, "reasoning_content"), &r);
  if (r.len)
    strip_copy(r.data, r.len, &stripped, s);
  sp(s, "<think>");
  dt(s, stripped.data, stripped.len);
  sp(s, "</think>");
  qc_buf_free(&r);
  qc_buf_free(&stripped);
  for (size_t i = 0; i < moved; ++i) {
    // Emptied segments render nothing.
    if (content[i].len)
      add(s, content[i].text, content[i].len, content[i].special);
    free(content[i].text);
  }
  free(content);
  json_t *calls = json_object_get(m, "tool_calls");
  if (json_is_array(calls)) {
    size_t i;
    json_t *tc;
    json_array_foreach(calls, i, tc) tool_call(s, tc);
  } else if (calls && !json_is_null(calls) &&
             !(json_is_array(calls) && !json_array_size(calls))) {
    bad(s, "tool_calls must be a list");
  }
  sp(s, "<|im_end|>");
  sp(s, "\n");
}

static void render_tools(segments *s, const json_t *tools) {
  sp(s, "# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n");
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    qc_buf b = {0};
    if (qc_dumps(t, &b))
      bad(s, "out of memory");
    dt(s, b.data, b.len);
    qc_buf_free(&b);
    sp(s, "\n");
  }
  sp(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  sp(s, "<tool_call>\n");
  const char *example = "<function={function-name}>\n<parameter={parameter-name}>\n"
                        "{parameter-value}\n</parameter>\n</function>\n";
  dt(s, example, strlen(example));
  sp(s, "</tool_call>");
}

// _normalize_tools: a new array of {"type": "function", "function": ...}.
static json_t *normalize_tools(segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools) || !json_array_size(tools))
    return NULL;
  json_t *out = json_array();
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    if (!json_is_object(t)) {
      bad(s, "unsupported tool spec");
      break;
    }
    json_t *function = json_object_get(t, "function");
    const char *type = json_string_value(json_object_get(t, "type"));
    if (type && !strcmp(type, "function") && function) {
      json_array_append(out, t);
    } else if (function) {
      json_array_append_new(out, json_pack("{s:s,s:O}", "type", "function",
                                           "function", function));
    } else {
      json_array_append_new(out, json_pack("{s:s,s:O}", "type", "function",
                                           "function", t));
    }
  }
  return out;
}

// _tool_call_id_index: call id -> (1-based position, function name).
static json_t *call_index(const json_t *calls) {
  json_t *index = json_object();
  if (!json_is_array(calls))
    return index;
  size_t i;
  json_t *tc;
  json_array_foreach((json_t *)calls, i, tc) {
    if (!json_is_object(tc))
      continue;
    json_t *id = json_object_get(tc, "id");
    if (!id || json_is_null(id))
      continue;
    qc_buf key = {0};
    if (json_is_string(id))
      qc_buf_put(&key, json_string_value(id), json_string_length(id));
    else
      qc_dumps(id, &key); // str() of a non-string id
    if (key.data && !json_object_getn(index, key.data, key.len)) {
      json_t *function = json_object_get(tc, "function");
      json_t *name = json_is_object(function) ? json_object_get(function, "name")
                                              : json_object_get(tc, "name");
      json_object_setn_new(index, key.data, key.len,
                           json_pack("[I,O]", (json_int_t)(i + 1),
                                     name ? name : json_null()));
    }
    qc_buf_free(&key);
  }
  return index;
}

static int position_order(const void *a, const void *b) {
  const json_int_t *x = a, *y = b;
  return x[0] != y[0] ? (x[0] < y[0] ? -1 : 1) : (x[1] < y[1] ? -1 : x[1] > y[1]);
}

// _reorder_tool_results on a deep copy (messages is modified in place).
static void reorder_tools(json_t *messages) {
  json_t *index = json_object();
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n;) {
    json_t *m = json_array_get(messages, i);
    const char *role = role_of(m);
    if (role && !strcmp(role, "assistant")) {
      json_decref(index);
      index = call_index(json_object_get(m, "tool_calls"));
      ++i;
      continue;
    }
    if (!role || strcmp(role, "tool")) {
      ++i;
      continue;
    }
    size_t first = i;
    int unresolved = 0;
    for (; i < n; ++i) {
      json_t *tm = json_array_get(messages, i);
      const char *r = role_of(tm);
      if (!r || strcmp(r, "tool"))
        break;
      json_t *cid = json_object_get(tm, "tool_call_id");
      if (!cid)
        cid = json_object_get(tm, "id");
      json_t *matched = NULL;
      if (cid && !json_is_null(cid)) {
        qc_buf key = {0};
        if (json_is_string(cid))
          qc_buf_put(&key, json_string_value(cid), json_string_length(cid));
        else
          qc_dumps(cid, &key);
        if (key.data)
          matched = json_object_getn(index, key.data, key.len);
        qc_buf_free(&key);
      }
      if (!matched)
        unresolved = 1;
    }
    if (unresolved || i - first < 1)
      continue;
    size_t run = i - first;
    json_int_t (*order)[3] = malloc(run * sizeof *order);
    json_t **copies = malloc(run * sizeof *copies);
    if (!order || !copies) {
      free(order);
      free(copies);
      continue;
    }
    for (size_t k = 0; k < run; ++k) {
      json_t *tm = json_array_get(messages, first + k);
      json_t *cid = json_object_get(tm, "tool_call_id");
      if (!cid)
        cid = json_object_get(tm, "id");
      qc_buf key = {0};
      if (json_is_string(cid))
        qc_buf_put(&key, json_string_value(cid), json_string_length(cid));
      else
        qc_dumps(cid, &key);
      json_t *matched = json_object_getn(index, key.data, key.len);
      qc_buf_free(&key);
      order[k][0] = json_integer_value(json_array_get(matched, 0));
      order[k][1] = (json_int_t)k;
      order[k][2] = (json_int_t)k;
      json_t *copy = json_copy(tm);
      json_t *name = json_array_get(matched, 1);
      if (!json_is_null(name)) {
        json_object_set(copy, "tool", name);
        if (json_object_get(copy, "name"))
          json_object_set(copy, "name", name);
      }
      copies[k] = copy;
    }
    qsort(order, run, sizeof *order, position_order);
    for (size_t k = 0; k < run; ++k)
      json_array_set(messages, first + k, copies[order[k][2]]);
    for (size_t k = 0; k < run; ++k)
      json_decref(copies[k]);
    free(order);
    free(copies);
  }
  json_decref(index);
}

static void encode(segments *s, const json_t *input, const json_t *tools,
                   const qc_options *o) {
  if (!json_is_array(input)) {
    bad(s, "messages must be a list");
    return;
  }
  json_t *messages = json_deep_copy(input);
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = json_is_object(m) ? role_of(m) : NULL;
    if (role && !strcmp(role, "developer")) {
      json_object_set_new(m, "role", json_string("system"));
      role = "system";
    }
    if (!role || (strcmp(role, "system") && strcmp(role, "user") &&
                  strcmp(role, "assistant") && strcmp(role, "tool"))) {
      bad(s, "unsupported message role: '%s', expected ('system', 'user', "
             "'assistant', 'tool')",
          role ? role : "None");
      json_decref(messages);
      return;
    }
    if (!json_object_get(m, "reasoning_content") && json_object_get(m, "reasoning")) {
      json_object_set(m, "reasoning_content", json_object_get(m, "reasoning"));
      json_object_del(m, "reasoning");
    }
  }
  if (!o->preserve_thinking) {
    size_t last_user = SIZE_MAX;
    for (size_t i = n; i-- > 0;)
      if (!strcmp(role_of(json_array_get(messages, i)), "user")) {
        last_user = i;
        break;
      }
    for (size_t i = 0; last_user != SIZE_MAX && i < last_user; ++i) {
      json_t *m = json_array_get(messages, i);
      if (!strcmp(role_of(m), "assistant"))
        json_object_set_new(m, "reasoning_content", json_array());
    }
  }
  reorder_tools(messages);
  json_t *normalized = normalize_tools(s, tools);
  static const char *const efforts[] = {"off", "low", "high", "xhigh"};
  char instruction[64];
  snprintf(instruction, sizeof instruction, "Reasoning effort is set to %s.",
           efforts[o->effort]);
  json_array_insert_new(messages, 0,
                        json_pack("{s:s,s:s}", "role", "system", "content",
                                  instruction));
  // The tools join the leading system turn, which is always the effort's.
  n = json_array_size(messages);
  for (size_t i = 0; i < n && !s->failed; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = role_of(m);
    if (!strcmp(role, "system")) {
      sp(s, "<|im_start|>system\n");
      size_t before = s->count;
      render_content(s, json_object_get(m, "content"));
      int has_text = 0;
      for (size_t k = before; k < s->count; ++k)
        has_text |= s->items[k].len > 0;
      if (i == 0 && normalized) {
        if (has_text)
          sp(s, "\n\n");
        render_tools(s, normalized);
      }
      sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "user")) {
      sp(s, "<|im_start|>user\n");
      render_content(s, json_object_get(m, "content"));
      sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "assistant")) {
      render_assistant(s, m, o->effort == QC_EFFORT_OFF);
    } else {
      sp(s, "<|im_start|>tool\n");
      render_content(s, json_object_get(m, "content"));
      sp(s, "\n<|im_end|>\n");
    }
  }
  if (o->generation_prompt) {
    sp(s, "<|im_start|>assistant\n");
    sp(s, "<think>");
    if (o->effort == QC_EFFORT_OFF)
      sp(s, "</think>");
  }
  json_decref(normalized);
  json_decref(messages);
}

int qc_render(const qt_tokenizer *t, const json_t *messages,
              const json_t *tools, const qc_options *o, qt_ids *ids,
              qc_buf *text, char *error, size_t error_size) {
  segments s = {.error = error, .error_size = error_size};
  if (o->effort < QC_EFFORT_OFF || o->effort > QC_EFFORT_XHIGH)
    return fail(error, error_size, "invalid reasoning effort");
  encode(&s, messages, tools, o);
  int status = s.failed;
  for (size_t i = 0; i < s.count; ++i) {
    segment *g = &s.items[i];
    if (!status && qt_encode(t, g->text, g->len, g->special, ids))
      status = fail(error, error_size, "out of memory");
    if (!status && text && qc_buf_put(text, g->text, g->len))
      status = fail(error, error_size, "out of memory");
    free(g->text);
  }
  free(s.items);
  return status ? -1 : 0;
}

// ---- Reading generated IDs ----------------------------------------------

enum { REASONING, CONTENT, CALL, AFTER_CALL };

struct qc_parser {
  const qt_tokenizer *t;
  json_t *tools;
  qc_sink sink;
  int state;
  uint32_t think_open, think_close, call_open, call_close, im_end, eos;
  qc_buf held; // undelivered bytes of the current channel
  qc_buf call; // the current tool call's text
  uint32_t calls;
};

qc_parser *qc_parser_new(const qt_tokenizer *t, const json_t *tools,
                         int in_reasoning, qc_sink sink) {
  qc_parser *p = calloc(1, sizeof *p);
  if (!p)
    return NULL;
  p->t = t;
  p->tools = tools ? json_incref((json_t *)tools) : NULL;
  p->sink = sink;
  p->state = in_reasoning ? REASONING : CONTENT;
  p->think_open = (uint32_t)qt_special(t, "<think>");
  p->think_close = (uint32_t)qt_special(t, "</think>");
  p->call_open = (uint32_t)qt_special(t, "<tool_call>");
  p->call_close = (uint32_t)qt_special(t, "</tool_call>");
  p->im_end = (uint32_t)qt_special(t, "<|im_end|>");
  p->eos = (uint32_t)qt_special(t, "<|endoftext|>");
  return p;
}

void qc_parser_free(qc_parser *p) {
  if (!p)
    return;
  json_decref(p->tools);
  qc_buf_free(&p->held);
  qc_buf_free(&p->call);
  free(p);
}

int qc_parser_in_call(const qc_parser *p) { return p->state == CALL; }

int qc_parser_in_reasoning(const qc_parser *p) { return p->state == REASONING; }

static void loop_sentence(qc_loop *l) {
  char words[512];
  size_t n = 0;
  uint32_t count = 0;
  for (size_t i = 0; i < l->len; ++i) {
    unsigned char c = (unsigned char)l->sentence[i];
    if (c < 128 && isalnum(c)) {
      if (!n || words[n - 1] == ' ')
        ++count;
      words[n++] = (char)tolower(c);
    } else if (n && words[n - 1] != ' ') {
      words[n++] = ' ';
    }
  }
  l->len = 0;
  if (count < 2)
    return;
  while (n && words[n - 1] == ' ')
    --n;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ (unsigned char)words[i]) * 1099511628211ull;
  h |= 1; // 0 marks an empty slot
  int seen = 0;
  uint32_t slot = (uint32_t)(h >> 40) % QC_LOOP_SET;
  while (l->set[slot] && !(seen = l->set[slot] == h))
    slot = (slot + 1) % QC_LOOP_SET;
  if (!seen && l->set_count < QC_LOOP_SET * 3 / 4)
    l->set[slot] = h, ++l->set_count;
  uint32_t at = l->sentences++ % QC_LOOP_WINDOW;
  if (l->sentences > QC_LOOP_WINDOW)
    l->repeats -= l->ring[at];
  l->ring[at] = (uint8_t)seen;
  l->repeats += (uint32_t)seen;
  if (l->sentences >= QC_LOOP_WINDOW && l->repeats >= QC_LOOP_REPEATS)
    l->looping = 1;
}

int qc_loop_feed(qc_loop *l, const char *text, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    char c = text[i];
    if (c == '\n' || ((c == ' ' || c == '\t' || c == '\r') &&
                      (l->last == '.' || l->last == '!' || l->last == '?'))) {
      loop_sentence(l);
    } else if (l->len < sizeof l->sentence) {
      l->sentence[l->len++] = c;
    }
    l->last = c;
  }
  return l->looping;
}

// The length of the longest prefix of s that ends on a whole UTF-8 character.
static size_t complete(const char *s, size_t n) {
  size_t i = n;
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    unsigned char c = (unsigned char)s[n - back];
    if ((c & 0xC0) == 0x80)
      continue;
    size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    if (need > back)
      i = n - back;
    break;
  }
  return i;
}

// Replaces invalid UTF-8 with U+FFFD so the text can go into JSON.
static void deliver(qc_parser *p, const char *s, size_t n) {
  if (!n)
    return;
  void (*to)(void *, const char *, size_t) =
      p->state == REASONING ? p->sink.reasoning : p->sink.content;
  if (!to)
    return;
  qc_buf clean = {0};
  for (size_t i = 0; i < n;) {
    unsigned char c = (unsigned char)s[i];
    size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
                 : (c & 0xF8) == 0xF0 ? 4 : 0;
    int ok = need && i + need <= n;
    for (size_t k = 1; ok && k < need; ++k)
      ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
    if (ok && need > 1 && c < 0xC2)
      ok = 0;
    if (ok) {
      qc_buf_put(&clean, s + i, need);
      i += need;
    } else {
      qc_buf_puts(&clean, "\xEF\xBF\xBD");
      ++i;
    }
  }
  to(p->sink.context, clean.data, clean.len);
  qc_buf_free(&clean);
}

static void flush(qc_parser *p, int all) {
  size_t n = all ? p->held.len : complete(p->held.data, p->held.len);
  deliver(p, p->held.data, n);
  memmove(p->held.data, p->held.data + n, p->held.len - n);
  p->held.len -= n;
}

static int prefix(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  return n >= k && !memcmp(s, word, k);
}

// _schema_type
static const char *schema_type(const json_t *schema) {
  if (!json_is_object(schema))
    return NULL;
  static char lowered[32];
  const json_t *direct = json_object_get(schema, "type");
  if (json_is_string(direct)) {
    snprintf(lowered, sizeof lowered, "%s", json_string_value(direct));
    for (char *c = lowered; *c; ++c)
      if (*c >= 'A' && *c <= 'Z')
        *c = (char)(*c + 32);
    return lowered;
  }
  if (json_is_array(direct)) {
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)direct, i, item) {
      if (json_is_string(item) && strcmp(json_string_value(item), "null")) {
        snprintf(lowered, sizeof lowered, "%s", json_string_value(item));
        for (char *c = lowered; *c; ++c)
          if (*c >= 'A' && *c <= 'Z')
            *c = (char)(*c + 32);
        return lowered;
      }
    }
    return "null";
  }
  static const char *const unions[] = {"anyOf", "oneOf"};
  for (int u = 0; u < 2; ++u) {
    const json_t *choices = json_object_get(schema, unions[u]);
    if (json_is_array(choices)) {
      size_t i;
      json_t *choice;
      json_array_foreach((json_t *)choices, i, choice) {
        const char *k = schema_type(choice);
        if (k && strcmp(k, "null"))
          return k;
      }
      return NULL;
    }
  }
  if (json_object_get(schema, "properties"))
    return "object";
  if (json_object_get(schema, "items"))
    return "array";
  const json_t *values = json_object_get(schema, "enum");
  if (json_is_array(values)) {
    int any = 0, strings = 1, bools = 1, ints = 1, numbers = 1;
    size_t i;
    json_t *v;
    json_array_foreach((json_t *)values, i, v) {
      if (json_is_null(v))
        continue;
      any = 1;
      strings &= json_is_string(v);
      bools &= json_is_boolean(v);
      ints &= json_is_integer(v);
      numbers &= json_is_number(v);
    }
    if (!any)
      return "null";
    return strings ? "string" : bools ? "boolean" : ints ? "integer"
           : numbers ? "number" : NULL;
  }
  return NULL;
}

// _decode_value: a new reference.
static json_t *decode_value(const char *raw, size_t n, const json_t *schema) {
  const char *kind = schema_type(schema);
  if (kind && !strcmp(kind, "string"))
    return json_stringn(raw, n);
  json_error_t e;
  json_t *v = json_loadb(raw, n, JSON_DECODE_ANY | JSON_ALLOW_NUL, &e);
  if (!v)
    return json_stringn(raw, n);
  int keep = 1;
  if (!kind) {
  } else if (!strcmp(kind, "integer")) {
    if (json_is_real(v)) {
      double d = json_real_value(v);
      if (d == floor(d) && fabs(d) < 9.2e18) {
        json_decref(v);
        return json_integer((json_int_t)d);
      }
      keep = 0;
    } else {
      keep = json_is_integer(v);
    }
  } else if (!strcmp(kind, "number")) {
    keep = json_is_number(v);
  } else if (!strcmp(kind, "boolean")) {
    keep = json_is_boolean(v);
  } else if (!strcmp(kind, "object")) {
    keep = json_is_object(v);
  } else if (!strcmp(kind, "array")) {
    keep = json_is_array(v);
  } else if (!strcmp(kind, "null")) {
    keep = json_is_null(v);
  }
  if (keep)
    return v;
  json_decref(v);
  return json_stringn(raw, n);
}

static const json_t *properties(const json_t *tools, const char *name) {
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    const char *type = json_string_value(json_object_get(tool, "type"));
    if (!type || strcmp(type, "function"))
      continue;
    json_t *function = json_object_get(tool, "function");
    const char *fname = json_string_value(json_object_get(function, "name"));
    if (!fname || strcmp(fname, name))
      continue;
    json_t *props = json_object_get(json_object_get(function, "parameters"),
                                    "properties");
    return json_is_object(props) ? props : NULL;
  }
  return NULL;
}

static const char *find(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  for (size_t i = 0; i + k <= n; ++i)
    if (!memcmp(s + i, word, k))
      return s + i;
  return NULL;
}

// One call's text between the control IDs, as _CALL_RE and _decode_call read
// it. Returns 0 and calls the sink, or -1 when the markup does not match.
static int read_call(qc_parser *p) {
  // body.replace("\r\n", "\n")
  qc_buf text = {0};
  for (size_t i = 0; i < p->call.len; ++i)
    if (!(p->call.data[i] == '\r' && i + 1 < p->call.len && p->call.data[i + 1] == '\n'))
      qc_buf_put(&text, p->call.data + i, 1);
  const char *s = text.data ? text.data : "";
  size_t n = text.len;
  int status = -1;
  // \r?\n<function=NAME>\r?\nBODY</function>\r?\n
  if (!prefix(s, n, "\n<function=")) {
    qc_buf_free(&text);
    return -1;
  }
  const char *name = s + 11, *name_end = find(name, n - 11, ">\n");
  const char *close = NULL;
  if (name_end) {
    // The last "</function>\n" that ends the text.
    if (n >= 12 && !memcmp(s + n - 12, "</function>\n", 12))
      close = s + n - 12;
  }
  if (name_end && close && close >= name_end + 2) {
    const char *body = name_end + 2;
    size_t body_len = (size_t)(close - body);
    qc_buf nm = {0};
    strip_copy(name, (size_t)(name_end - name), &nm, &(segments){0});
    if (nm.len) {
      const json_t *schemas = properties(p->tools, nm.data);
      json_t *arguments = json_object();
      // (?:^|\n)<parameter=KEY>\nVALUE\n</parameter>
      for (size_t i = 0; i < body_len;) {
        const char *open = find(body + i, body_len - i, "<parameter=");
        if (!open)
          break;
        size_t at = (size_t)(open - body);
        if (at && body[at - 1] != '\n') {
          i = at + 1;
          continue;
        }
        const char *key = open + 11;
        const char *key_end = find(key, body_len - (size_t)(key - body), ">\n");
        if (!key_end)
          break;
        const char *value = key_end + 2;
        const char *value_end =
            find(value, body_len - (size_t)(value - body), "\n</parameter>");
        if (!value_end) {
          i = at + 1;
          continue;
        }
        qc_buf k = {0};
        qc_buf_put(&k, key, (size_t)(key_end - key));
        json_object_set_new(arguments, k.data ? k.data : "",
                            decode_value(value, (size_t)(value_end - value),
                                         json_object_get(schemas, k.data ? k.data : "")));
        qc_buf_free(&k);
        i = (size_t)(value_end - body) + 13;
      }
      qc_buf args = {0};
      qc_dumps(arguments, &args);
      if (p->sink.tool_call)
        p->sink.tool_call(p->sink.context, nm.data, args.data ? args.data : "{}");
      ++p->calls;
      qc_buf_free(&args);
      json_decref(arguments);
      status = 0;
    }
    qc_buf_free(&nm);
  }
  qc_buf_free(&text);
  return status;
}

int qc_parser_push(qc_parser *p, uint32_t id) {
  if (id == p->im_end || id == p->eos)
    return 1;
  if (p->state == REASONING && id == p->think_close) {
    flush(p, 1);
    p->state = CONTENT;
    return 0;
  }
  if ((p->state == CONTENT || p->state == AFTER_CALL) && id == p->call_open) {
    if (p->state == CONTENT)
      flush(p, 1);
    p->state = CALL;
    p->call.len = 0;
    return 0;
  }
  if (p->state == CALL && id == p->call_close) {
    if (read_call(p))
      fprintf(stderr, "quench: dropped a malformed tool call\n");
    p->state = AFTER_CALL;
    return 0;
  }
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == AFTER_CALL)
    return 0;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  flush(p, 0);
  return 0;
}

uint32_t qc_parser_finish(qc_parser *p) {
  if (p->state == REASONING || p->state == CONTENT)
    flush(p, 1);
  else if (p->state == CALL)
    fprintf(stderr, "quench: generation ended inside a tool call\n");
  return p->calls;
}
