// qc_loop: a reasoning that keeps restating the same few lines is found;
// varied reasoning, lists and repeated code lines are not. With files as
// arguments, prints for each whether (and after how many bytes) it loops.
#include "../src/chat.h"
#include <assert.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long loops_at(const char *text, size_t len) {
  qc_loop *l = calloc(1, sizeof *l);
  long at = -1;
  for (size_t i = 0; i < len && at < 0; i += 64)
    if (qc_loop_feed(l, text + i, len - i < 64 ? len - i : 64))
      at = (long)(i + 64 < len ? i + 64 : len);
  free(l);
  return at;
}

/* Reasoning budgets share the stream loop guard. */
static void budget_tests(void) {
  json_t *messages = json_pack("[{s:s,s:s}]", "role", "user", "content", "What is 19 plus 23?");
  json_t *user = json_array_get(messages, 0);
  assert(qc_auto_budget(messages, NULL) == 32);
  json_t *tools = json_loads("[{\"function\":{\"name\":\"read\",\"parameters\":{\"properties\":{\"path\":{}}}}}]", 0, NULL);
  const char *full[] = {"Review the kernel", "Fix it", "1+1 then edit", "Reply only with a patch",
                        "Read file kernel.c and fix it", "What is 1234+56?", "Read file ../config.json"};
  for (size_t i = 0; i < sizeof full / sizeof full[0]; ++i) {
    json_object_set_new(user, "content", json_string(full[i]));
    assert(!qc_auto_budget(messages, tools));
  }
  json_object_set_new(user, "content", json_string("Read file src/chat.c"));
  assert(!qc_auto_budget(messages, NULL));
  assert(qc_auto_budget(messages, tools) == 96);
  json_array_insert_new(messages, 0, json_pack("{s:s}", "role", "system"));
  assert(qc_auto_budget(messages, tools) == 96);
  json_array_insert_new(messages, 1, json_pack("{s:s}", "role", "tool"));
  assert(!qc_auto_budget(messages, tools));
  json_decref(messages);
  json_decref(tools);
}

int main(int argc, char **argv) {
  budget_tests();
  if (argc > 1) {
    for (int a = 1; a < argc; ++a) {
      FILE *f = fopen(argv[a], "rb");
      if (!f)
        return 2;
      fseek(f, 0, SEEK_END);
      long n = ftell(f);
      fseek(f, 0, SEEK_SET);
      char *t = malloc((size_t)n + 1);
      size_t got = fread(t, 1, (size_t)n, f);
      fclose(f);
      printf("%s %ld %ld\n", argv[a], n, loops_at(t, got));
      free(t);
    }
    return 0;
  }
  static const char *const stuck[] = {
      "OK, executing now.", "Alright, I'm going to execute now.", "Executing.",
      "Actually, let me just check the git status and continue.",
      "OK, I'm going to execute now. Let me check the git status."};
  static const char *const varied =
      "The parser reads the header first. Then it checks the length field. "
      "If the length is too large we reject the request. Otherwise the body "
      "is read in chunks of 4 KiB. ";
  char *loop = calloc(1, 1 << 16), *ok = calloc(1, 1 << 17);
  strcat(loop, "Let me think about the plan. First I will read the file. ");
  for (int i = 0; i < 60; ++i) {
    strcat(loop, stuck[(i * 7) % 5]);
    strcat(loop, "\n\n");
  }
  // Varied sentences, a numbered list and repeated code lines.
  for (int i = 0; i < 200; ++i) {
    char line[160];
    snprintf(line, sizeof line, "Step %d: the value at offset 0x%x is %d. ", i,
             i * 16, i * i);
    strcat(ok, line);
    if (i % 10 == 0)
      strcat(ok, varied);
    strcat(ok, "\n1.\n2.\n    x = x + 1;\n");
  }
  int failures = 0;
  long a = loops_at(loop, strlen(loop)), b = loops_at(ok, strlen(ok));
  printf("%s restated lines found as a loop (after %ld bytes)\n", a > 0 ? "ok  " : "FAIL", a);
  printf("%s varied reasoning not a loop\n", b < 0 ? "ok  " : "FAIL");
  failures = (a <= 0) + (b >= 0);
  free(loop);
  free(ok);
  return failures ? 1 : 0;
}
