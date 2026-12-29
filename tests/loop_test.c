// qc_loop: a reasoning that keeps restating the same few lines is found;
// varied reasoning, lists and repeated code lines are not. With files as
// arguments, prints for each whether (and after how many bytes) it loops.
#include "../src/chat.h"
#include "../src/chat_budget.h"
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
static void budget_plan_tests(void) {
  json_t *msg = json_pack("[{s:s,s:s}]", "role", "user", "content", "hello");
  json_t *limit = json_integer(96), *steps = json_string("steps");
  json_t *automatic = json_string("auto"), *full = json_string("unlimited");
  qc_budget plan;
  qc_budget_options o = {.supported = 1, .thinking = 1};
  o.default_limit = 32;
  assert(!qc_plan_budget(o, NULL, msg, NULL, &plan) && plan.report && plan.limit == 32);
  assert(!qc_plan_budget(o, limit, msg, NULL, &plan) && plan.limit == 96);
  assert(!qc_plan_budget(o, full, msg, NULL, &plan) && plan.report && !plan.limit);
  o.explicit_effort = 1;
  assert(!qc_plan_budget(o, NULL, msg, NULL, &plan) && !plan.report && !plan.limit);
  o.explicit_effort = 0;
  o.default_limit = 0;
  assert(!qc_plan_budget(o, NULL, msg, NULL, &plan) && !plan.report && !plan.limit);
  assert(!qc_plan_budget(o, automatic, msg, NULL, &plan) && plan.report &&
         plan.limit == 16 && !plan.step);
  o.steps = 1;
  assert(!qc_plan_budget(o, NULL, msg, NULL, &plan) && plan.limit == 16 &&
         !strcmp(plan.step, "routine"));
  assert(!qc_plan_budget(o, full, msg, NULL, &plan) && plan.report && !plan.limit);
  o.explicit_effort = 1;
  assert(!qc_plan_budget(o, steps, msg, NULL, &plan) && plan.report && !plan.limit);
  assert(!qc_plan_budget(o, limit, msg, NULL, &plan) && plan.limit == 96);
  o.thinking = 0;
  assert(!qc_plan_budget(o, limit, msg, NULL, &plan) && !plan.limit);
  json_t *bad = json_stringn("unlimited\0x", 11);
  assert(bad && qc_plan_budget(o, bad, msg, NULL, &plan));
  json_decref(bad);
  o = (qc_budget_options){.adaptive = 1, .steps = 1, .thinking = 1};
  assert(!qc_plan_budget(o, NULL, msg, NULL, &plan) && !plan.report && !plan.limit);
  assert(qc_plan_budget(o, limit, msg, NULL, &plan));
  assert(qc_plan_budget(o, full, msg, NULL, &plan));
  o.messages_api = 1;
  assert(!qc_plan_budget(o, limit, msg, NULL, &plan) && !plan.report && !plan.limit);
  o.supported = 1;
  assert(!qc_plan_budget(o, limit, msg, NULL, &plan) && plan.report && plan.limit == 96);
  json_decref(automatic);
  json_decref(full);
  json_decref(steps);
  json_decref(limit);
  json_decref(msg);
}

static void step_tests(void) {
  const char *step;
  json_t *messages = json_loads(
      "[{\"role\":\"user\",\"content\":\"Fix the scheduler\"},"
      "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"glob\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"boot/sched.S\\nkernel/main.c\\n\"}]", 0, NULL);
  json_t *tools = json_loads("[{\"function\":{\"name\":\"read\"}}]", 0, NULL);
  assert(messages && tools);
  json_t *last = json_array_get(messages, 2);
  json_t *calls = json_object_get(json_array_get(messages, 1), "tool_calls");
  json_t *fn = json_object_get(json_array_get(calls, 0), "function");
  assert(qc_step_budget(messages, tools, &step) == 96 && !strcmp(step, "navigation"));
  json_object_set_new(last, "is_error", json_true());
  assert(!qc_step_budget(messages, tools, &step) && !strcmp(step, "full"));
  json_object_del(last, "is_error");
  json_array_append_new(tools, json_pack("{s:{s:s}}", "function", "name", "edit"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(json_array_get(messages, 0), "content", json_string("Fix sched.S. Run tests."));
  json_object_set_new(json_object_get(json_array_get(tools, 0), "function"), "parameters",
                      json_pack("{s:{s:{}}}", "properties", "path"));
  json_object_set_new(fn, "arguments", json_string("{\"pattern\":\"**/sched.S\"}"));
  assert(!qc_step_budget(messages, tools, &step)); // two paths
  json_object_set_new(last, "content", json_string("/work/boot/sched.S\n"));
  assert(qc_step_budget(messages, tools, &step) == 96 && !strcmp(step, "lookup"));
  json_object_set_new(fn, "name", json_string("shell"));
  json_object_set_new(fn, "arguments", json_pack("{s:s}", "command", "rg --files -g sched.S"));
  assert(qc_step_budget(messages, tools, &step) == 96);
  json_object_set_new(fn, "arguments", json_pack("{s:s}", "command", "rg --files -g sched.S && make"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(fn, "arguments", json_pack("{s:s}", "command", "rg --files -g sched.S"));
  json_array_insert_new(messages, 0, json_pack("{s:s}", "role", "assistant"));
  assert(!qc_step_budget(messages, tools, &step));
  json_array_remove(messages, 0);
  json_object_set_new(json_array_get(messages, 0), "content", json_string("Fix other_sched.S"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(last, "content", json_string("PASS"));
  json_object_set_new(fn, "name", json_string("run_tests"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(fn, "name", json_string("glob"));
  json_array_remove(tools, 1);
  json_object_set_new(last, "content", json_string("src/foo.c:42: check bounds"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(fn, "name", json_string("shell"));
  json_object_set_new(fn, "arguments", json_string("{\"command\":\"pytest -q\"}"));
  json_object_set_new(last, "content", json_string("42 passed in 1.30s\n"));
  assert(qc_step_budget(messages, NULL, &step) == 256 && !strcmp(step, "tests_passed"));
  json_object_set_new(last, "exit_code", json_integer(1));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_del(last, "exit_code");
  json_object_set_new(last, "tool_call_id", json_string("b"));
  assert(!qc_step_budget(messages, tools, &step));
  json_object_set_new(last, "tool_call_id", json_string("a"));
  const char *failed[] = {"0 passed", "1 failed, 42 passed", "42 passed\nERROR",
                          "PASS\nwarning", "42 passed in 1.2s (skipped 1)", "timed out"};
  for (unsigned i = 0; i < sizeof failed / sizeof *failed; i++) {
    json_object_set_new(last, "content", json_string(failed[i]));
    assert(!qc_step_budget(messages, NULL, &step) && !strcmp(step, "full"));
  }
  json_object_set_new(last, "content", json_string("PASS"));
  json_object_set_new(fn, "arguments", json_pack("{s:s}", "command", "make test || echo PASS"));
  assert(!qc_step_budget(messages, NULL, &step));
  json_object_set_new(fn, "name", json_string("run_tests"));
  assert(qc_step_budget(messages, NULL, &step) == 256);
  json_array_append(calls, json_array_get(calls, 0));
  assert(!qc_step_budget(messages, NULL, &step));
  json_decref(messages);
  json_decref(tools);

  qc_loop loop = {.detect_cycles = 1};
  const char *cycle = "Let me check this point again. I should check this point again. ";
  for (int i = 0; i < 6; ++i) {
    assert(!loop.cycle);
    for (size_t j = 0; cycle[j]; ++j) qc_loop_feed(&loop, cycle+j, 1);
  }
  assert(loop.cycle && !loop.looping);
  qc_loop longer = {.detect_cycles = 1};
  const char *paragraph =
      "Let us examine the first argument. This seems like a plausible solution. "
      "There may be another interesting alternative. I should check the other case. "
      "The original solution could still work. ";
  for (int i = 0; i < 3; i++) {
    assert(!longer.cycle);
    qc_loop_feed(&longer, paragraph, strlen(paragraph));
  }
  assert(longer.cycle && !longer.looping);
  qc_loop changing = {.detect_cycles = 1};
  for (int i = 0; i < 3; i++) {
    qc_loop_feed(&changing, paragraph, strlen(paragraph));
    qc_loop_feed(&changing, "Step 42. ", 9);
  }
  assert(!changing.cycle);
  json_t *catalog = json_pack("[{s:{s:s,s:s}}]", "function", "name", "edit",
                               "description", "Preserve custom instructions.");
  json_t *before = json_deep_copy(catalog);
  assert(!qc_compact_tools(catalog, QT_FORMAT_QWEN4) && json_equal(before, catalog));
  assert(!qc_compact_tools(catalog, QT_FORMAT_MUSE_GLIMMER) && json_equal(before, catalog));
  json_decref(before);
  json_decref(catalog);
  qc_loop code = {.detect_cycles = 1};
  const char *line = "if (x == y) return x + z;\n";
  for (int i = 0; i < 20; ++i) qc_loop_feed(&code, line, strlen(line));
  assert(!code.cycle && !code.looping);

  // Token-level verbatim periodic repetition detector
  qc_loop tok_r = {0};
  int hit_r = 0;
  for (uint32_t i = 0; i < 200 && !hit_r; ++i)
    hit_r = qc_loop_feed_id(&tok_r, 1000u + (i % 7u), 1);
  assert(hit_r && tok_r.tok_count == 128u);

  qc_loop tok_c = {0};
  int hit_c = 0;
  for (uint32_t i = 0; i < 450 && !hit_c; ++i)
    hit_c = qc_loop_feed_id(&tok_c, 2000u + (i % 13u), 0);
  assert(hit_c && tok_c.tok_count == 384u);

  // Varied token stream (incrementing numbers/IDs) must never trip
  qc_loop tok_ok = {0};
  for (uint32_t i = 0; i < 600; ++i)
    assert(!qc_loop_feed_id(&tok_ok, (i % 5u == 4u) ? (5000u + i) : (3000u + (i % 5u)), 0));
}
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
  budget_plan_tests();
  step_tests();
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
