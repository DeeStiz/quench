// System messages after the start of a conversation (qc_place_system).
//
// Most chat formats write one wherever it stands. Some take one only at the
// start, and a checkpoint's own template may refuse it, drop it or move it to
// the front. So the format is asked: it renders a short conversation, and what
// comes out shows whether it keeps the place.
#include "chat.h"

#include <string.h>

#define FIRST "quench-first"
#define LATER "quench-later"

static json_t *example(const char *role, int after_tool) {
  json_t *m = json_pack("[{s:s,s:s}]", "role", "user", "content", FIRST);
  if (after_tool) {
    json_array_append_new(
        m, json_pack("{s:s,s:s,s:[{s:s,s:s,s:{s:s,s:s}}]}", "role", "assistant", "content", "",
                     "tool_calls", "id", "call00001", "type", "function", "function", "name",
                     "look", "arguments", "{}"));
    json_array_append_new(m, json_pack("{s:s,s:s,s:s,s:s}", "role", "tool", "tool_call_id",
                                       "call00001", "name", "look", "content", FIRST));
  }
  json_array_append_new(m, json_pack("{s:s,s:s}", "role", role, "content", LATER));
  return m;
}

static int render(const qt_tokenizer *t, const char *role, int after_tool, qc_buf *text) {
  json_t *messages = example(role, after_tool);
  char why[512];
  qt_ids ids = {0};
  int status = qc_render(t, messages, NULL,
                         &(qc_options){.effort = QC_EFFORT_HIGH, .generation_prompt = 1}, &ids,
                         text, why, sizeof why) ||
               qc_buf_put(text, "", 1);
  qt_ids_free(&ids);
  json_decref(messages);
  return status;
}

// 1 when the format writes a system message after a user turn, or after a tool
// result, in that place and not as if the user had written it.
static int keeps_place(const qt_tokenizer *t, int after_tool) {
  qc_buf system = {0}, user = {0};
  int keeps = 0;
  if (!render(t, "system", after_tool, &system)) {
    const char *first = system.data, *next;
    while (first && (next = strstr(first + 1, FIRST)))
      first = next;
    keeps = first != system.data && strstr(first, LATER) &&
            (render(t, "user", after_tool, &user) || strcmp(system.data, user.data));
  }
  qc_buf_free(&system);
  qc_buf_free(&user);
  return keeps;
}

static int is(const json_t *message, const char *role) {
  const char *r = json_string_value(json_object_get(message, "role"));
  return r && !strcmp(r, role);
}

static int put(qc_buf *b, const json_t *string) {
  return qc_buf_put(b, json_string_value(string), json_string_length(string));
}

// Moves the system message at place into the user turn before it, or into a
// user turn of its own after a tool result.
static int remind(json_t *messages, size_t place) {
  const json_t *text = json_object_get(json_array_get(messages, place), "content");
  json_t *before = json_array_get(messages, place - 1), *given = json_object_get(before, "content");
  int joins = is(before, "user"), parts = joins && json_is_array(given);
  qc_buf b = {0};
  json_t *block = NULL;
  if (!(joins && !parts && put(&b, given)) && !(joins && qc_buf_puts(&b, "\n\n")) &&
      !qc_buf_puts(&b, "<system-reminder>\n") && !put(&b, text) &&
      !qc_buf_puts(&b, "\n</system-reminder>"))
    block = json_stringn(b.data, b.len);
  qc_buf_free(&b);
  if (!block)
    return -1;
  if (!joins)
    return json_array_set_new(messages, place,
                              json_pack("{s:s,s:o}", "role", "user", "content", block));
  return (parts ? json_array_append_new(given, json_pack("{s:s,s:o}", "type", "text", "text", block))
                : json_object_set_new(before, "content", block)) ||
         json_array_remove(messages, place);
}

int qc_place_system(const qt_tokenizer *t, json_t *messages) {
  int keeps[2] = {-1, -1};
  for (size_t i = 1; i < json_array_size(messages);) {
    if (!is(json_array_get(messages, i), "system")) {
      ++i;
      continue;
    }
    size_t turn = i - 1;
    while (turn && is(json_array_get(messages, turn), "system"))
      --turn;
    int after_tool = is(json_array_get(messages, turn), "tool");
    if (keeps[after_tool] < 0)
      keeps[after_tool] = keeps_place(t, after_tool);
    if (keeps[after_tool]) {
      ++i;
      continue;
    }
    if (remind(messages, i))
      return -1;
  }
  return 0;
}
