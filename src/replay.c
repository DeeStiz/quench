// quench replay: sends the chats that quench-server --record wrote to a new
// server with the same options, which records too, and compares the two files.
// So templates, tool rules, budgets and drafts all take their real path.
#include "replay.h"

#include "cli.h"
#include "program_path.h"
#include "version.h"

#include <dirent.h>
#include <errno.h>
#include <jansson.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { SERVER_PORT = 8090 };

static int usage(FILE *out, int status) {
  fputs("usage: quench replay FILE [--out DIR] [--force] [-- SERVER OPTIONS]\n\n"
        "       quench replay FILE --cache-report [--show-diff]\n\n"
        "Runs the chats that quench serve MODEL --record DIR saved again, and reports\n"
        "the first token that differs in each reply. Stop Quench first.\n\n"
        "  --cache-report     Explain recorded prompt reuse offline, without a server\n"
        "  --show-diff        Include private text near changed fields in the report\n"
        "  --out DIR          Keep the recording of this run in a folder\n"
        "  --force            Start although something listens on port 8090\n"
        "  -- OPTIONS         Change quench-server options, for example\n"
        "                     -- --dflash-max-rows 16\n\n"
        "Exits with 0 when every reply is the same and 1 when one is not.\n",
        out);
  return status;
}

// The next turn, which the caller releases, or NULL at the end (check_lines
// has read the recording before). "model" lines on the way replace *model and set
// *changed.
static json_t *next_turn(FILE *f, json_t **model, int *changed) {
  char *line = NULL;
  size_t room = 0;
  json_t *turn = NULL;
  for (ssize_t n; !turn && (n = getline(&line, &room, f)) > 0;) {
    json_t *v = json_loadb(line, (size_t)n, JSON_ALLOW_NUL, NULL);
    json_t *m = json_object_get(v, "model");
    if (json_is_object(m)) {
      json_decref(*model);
      *model = json_incref(m);
      *changed = 1;
    }
    turn = json_incref(json_object_get(v, "turn"));
    json_decref(v);
  }
  free(line);
  return turn;
}

static json_t *read_head(FILE *f) {
  char *line = NULL;
  size_t room = 0;
  ssize_t n = getline(&line, &room, f);
  json_t *head = n > 0 ? json_loadb(line, (size_t)n, 0, NULL) : NULL;
  free(line);
  const json_t *args = json_object_get(head, "args");
  size_t i;
  const json_t *arg;
  int valid = json_integer_value(json_object_get(head, "quench_recording")) == 1 &&
              json_array_size(args) > 0;
  json_array_foreach(args, i, arg)
    valid &= json_is_string(arg);
  if (!valid) {
    json_decref(head);
    return NULL;
  }
  return head;
}

// Reads the lines after the head and goes back to them. A line that is not a
// turn or a model would leave a chat out unnoticed, so it is an error, except a
// last line that the server did not finish.
static int check_lines(FILE *f, const char *file) {
  long start = ftell(f);
  char *line = NULL;
  size_t room = 0;
  int bad = 0;
  long at = 1;
  for (ssize_t n; !bad && (n = getline(&line, &room, f)) > 0;) {
    ++at;
    json_error_t e;
    json_t *v = json_loadb(line, (size_t)n, JSON_ALLOW_NUL, &e);
    const json_t *turn = json_object_get(v, "turn");
    if (!v && line[n - 1] != '\n') {
      fprintf(stderr, "Line %ld of %s was cut short and is left out.\n", at, file);
    } else if (!v) {
      fprintf(stderr, "Line %ld of %s is not valid JSON: %s (column %d).\n", at, file, e.text,
              e.column);
      bad = 1;
    } else if (!json_is_object(json_object_get(v, "model")) &&
               (!json_is_object(json_object_get(turn, "request")) ||
                !json_is_array(json_object_get(turn, "output")))) {
      fprintf(stderr, "Line %ld of %s is not a chat with a request and an output.\n", at, file);
      bad = 1;
    }
    json_decref(v);
  }
  free(line);
  return bad || ferror(f) || start < 0 || fseek(f, start, SEEK_SET) ? -1 : 0;
}

static const char *text(const json_t *object, const char *key) {
  const char *value = json_string_value(json_object_get(object, key));
  return value ? value : "";
}

static json_int_t number(const json_t *object, const char *key) {
  return json_integer_value(json_object_get(object, key));
}

// JSON object order can affect the rendered tool schema even when json_equal
// reports equality. Never print a key from the request as a diagnostic label.
static int same_input(json_t *a, json_t *b) {
  if (a == b)
    return 1;
  if (!a || !b || json_typeof(a) != json_typeof(b))
    return 0;
  if (json_is_array(a)) {
    if (json_array_size(a) != json_array_size(b))
      return 0;
    for (size_t i = 0; i < json_array_size(a); ++i)
      if (!same_input(json_array_get(a, i), json_array_get(b, i)))
        return 0;
    return 1;
  }
  if (!json_is_object(a))
    return json_equal(a, b);
  if (json_object_size(a) != json_object_size(b))
    return 0;
  void *other = json_object_iter(b);
  const char *key;
  json_t *value;
  json_object_foreach(a, key, value) {
    if (strcmp(key, json_object_iter_key(other)) ||
        !same_input(value, json_object_iter_value(other)))
      return 0;
    other = json_object_iter_next(b, other);
  }
  return 1;
}

static void excerpt(const char *s, size_t n, size_t offset) {
  putchar('"');
  for (size_t i = offset > 16 ? offset - 16 : 0; i < n && i < offset + 24; ++i) {
    unsigned char c = (unsigned char)s[i];
    if (c >= ' ' && c <= '~' && c != '"' && c != '\\')
      putchar(c);
    else
      printf("\\x%02x", c);
  }
  putchar('"');
}

static void field_difference(json_t *a, json_t *b, const char *const *fields, int show) {
  if (a && b && json_equal(a, b)) {
    printf(" (key order)");
    return;
  }
  for (; *fields; ++fields) {
    json_t *v = json_object_get(a, *fields), *w = json_object_get(b, *fields);
    if (same_input(v, w))
      continue;
    printf(" (%s", *fields);
    if (json_is_string(v) && json_is_string(w)) {
      size_t i = 0, m = json_string_length(v), n = json_string_length(w);
      const char *x = json_string_value(v), *y = json_string_value(w);
      while (i < m && i < n && x[i] == y[i])
        ++i;
      printf(", byte offset %zu", i);
      if (show) {
        printf(", ");
        excerpt(x, m, i);
        printf(" -> ");
        excerpt(y, n, i);
      }
    }
    putchar(')');
    return;
  }
}

static size_t first_change(json_t *a, json_t *b) {
  size_t i = 0;
  while (i < json_array_size(a) && i < json_array_size(b) &&
         same_input(json_array_get(a, i), json_array_get(b, i)))
    ++i;
  return i;
}

// Compare adjacent requests, not inferred conversations: recordings can
// interleave several clients and contain no stable conversation identifier.
static void request_changes(json_t *before, json_t *after, int show) {
  json_t *a = json_object_get(before, "tools"), *b = json_object_get(after, "tools");
  size_t i = first_change(a, b);
  if (i < json_array_size(a) || i < json_array_size(b)) {
    json_t *x = json_array_get(a, i), *y = json_array_get(b, i);
    printf("; tools changed at tool %zu", i + 1);
    if (!x || !y)
      printf(" (%s)", x ? "removed" : "added");
    else {
      static const char *const fields[] = {"name", "description", "parameters", "strict", NULL};
      if (json_equal(x, y))
        printf(" (key order)");
      else
        field_difference(json_object_get(x, "function"), json_object_get(y, "function"),
                         fields, show);
    }
  } else if (!i && !same_input(a, b))
    printf("; tools changed");
  static const char *const settings[] = {"chat_template_kwargs", "enable_thinking",
                                         "reasoning_effort", "response_format", "tool_choice", NULL};
  for (size_t j = 0; settings[j]; ++j)
    if (!same_input(json_object_get(before, settings[j]), json_object_get(after, settings[j])))
      printf("; %s changed", settings[j]);
  a = json_object_get(before, "messages");
  b = json_object_get(after, "messages");
  i = first_change(a, b);
  if (i < json_array_size(a)) {
    static const char *const fields[] = {"role", "content", "tool_calls", "tool_call_id",
                                         "reasoning_content", "reasoning", NULL};
    printf("; history changed at message %zu", i + 1);
    if (i == json_array_size(b))
      printf(" (removed)");
    else
      field_difference(json_array_get(a, i), json_array_get(b, i), fields, show);
  }
  // Only flag new, large, byte-identical tool output in a bounded lookback.
  // Repeated output alone does not mean that it is safe to remove.
  for (; i < json_array_size(b); ++i) {
    json_t *msg = json_array_get(b, i), *content = json_object_get(msg, "content");
    if (strcmp(text(msg, "role"), "tool") || json_string_length(content) < 4096)
      continue;
    for (size_t j = i; j && i - j < 64;) {
      json_t *prior = json_array_get(b, --j);
      if (!strcmp(text(prior, "role"), "tool") &&
          json_equal(content, json_object_get(prior, "content"))) {
        printf("; message %zu repeats %zu tool bytes from message %zu", i + 1,
               json_string_length(content), j + 1);
        break;
      }
    }
  }
}

static int cache_report(FILE *recording, int show) {
  json_t *model = NULL, *prev = NULL, *turn;
  int changed = 0, status = 1;
  size_t at = 0;
  long long total = 0, hits = 0, missed = 0;
  while ((turn = next_turn(recording, &model, &changed))) {
    ++at;
    const json_t *cache = json_object_get(turn, "cache"), *last = json_object_get(prev, "cache");
    long long count = number(turn, "prompt_tokens"), reused = number(turn, "reused");
    if (!json_is_integer(json_object_get(turn, "prompt_tokens")) ||
        !json_is_integer(json_object_get(turn, "reused")) ||
        count < 0 || count > UINT32_MAX || reused < 0 || reused > count) {
      fprintf(stderr, "Invalid prompt or reuse count on turn %zu.\n", at);
      json_decref(turn);
      goto done;
    }
    total += count;
    hits += reused;
    printf("%4zu  reused %lld/%lld, uncached %lld", at, reused, count, count - reused);
    if (cache) {
      const char *source = text(cache, "source");
      static const char *const known[] = {"none", "snapshot", "live", "exact", "parked",
                                          "disk prefix", "disabled", "media", "NemoChonk MTP",
                                          "unsupported"};
      const char *label = "unknown";
      for (size_t i = 0; i < sizeof known / sizeof *known; ++i)
        if (!strcmp(source, known[i]))
          label = known[i];
      printf("; source: %s", label);
      long long shared = number(cache, "shared");
      if (shared > reused && shared <= count) {
        printf("; %lld shared tokens not reused (tokens %lld-%lld)", shared - reused,
               reused + 1, shared);
        missed += shared - reused;
      }
      if (number(cache, "fork"))
        printf("; save point %lld", (long long)number(cache, "fork"));
      if (last && number(cache, "engine") != number(last, "engine"))
        printf("; engine reloaded");
      if (last && number(cache, "pressure_drops") > number(last, "pressure_drops"))
        printf("; memory pressure dropped parked conversations");
    }
    if (prev) {
      if (changed)
        printf("; model settings changed");
      request_changes(json_object_get(prev, "request"), json_object_get(turn, "request"), show);
    }
    putchar('\n');
    changed = 0;
    json_decref(prev);
    prev = turn;
  }
  if (ferror(recording) || !at) {
    fputs("Cannot read recorded turns.\n", stderr);
    goto done;
  }
  printf("%zu turns: %lld of %lld prompt tokens reused, %lld uncached.\n", at, hits, total,
         total - hits);
  if (missed)
    printf("%lld uncached tokens matched a recorded prefix.\n", missed);
  status = 0;
done:
  json_decref(prev);
  json_decref(model);
  return status;
}

static int is_option(const char *arg) { return !strncmp(arg, "--", 2); }

// The length of NAME= in a value that names a model, or 0.
static size_t named(const char *value) {
  const char *equals = value ? strchr(value, '=') : NULL;
  return equals ? (size_t)(equals - value) + 1 : 0;
}

// Whether the user's options set the same thing for the same model.
static int replaced(const char *option, const char *value, int count, char **own) {
  for (int i = 0; i < count; ++i) {
    if (strcmp(own[i], option))
      continue;
    const char *other = i + 1 < count && !is_option(own[i + 1]) ? own[i + 1] : NULL;
    size_t n = named(value);
    if (n == named(other) && (!n || !strncmp(value, other, n)))
      return 1;
  }
  return 0;
}

// What a chat's output does not depend on, and state the first run left on disk.
static int is_left_out(const char *option) {
  static const char *const names[] = {
      "--park-dir", "--park-disk-gib", "--glimmer-prefix-dir", "--glimmer-prefix-gib",
      "--save-conversations",
      "--image-model", "--image-staged", "--image-lane-lib", "--tts-model", "--tts-voice",
      "--asr-model", "--voice-lane-lib", "--video-model", "--media-bin", "--embedding-model",
      "--embedding-lane-lib", "--decision-model", "--decision-device", "--record", "--port",
      "--host", "--kv-profile"};
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    if (!strcmp(option, names[i]))
      return 1;
  return 0;
}

// Starts the server that repeats the recording. Its port, or -1.
static int start(const json_t *head, const char *out, int count, char **own, long *pid) {
  const json_t *recorded = json_object_get(head, "args");
  size_t total = json_array_size(recorded);
  const char **args = calloc(total + (size_t)count + 8, sizeof *args);
  char server[PATH_MAX], number_text[16];
  int port = cli_free_port(), n = 0;
  if (!args || port < 0 || qd_beside_program("quench-server", server, sizeof server)) {
    fputs("cannot start quench-server\n", stderr);
    free(args);
    return -1;
  }
  snprintf(number_text, sizeof number_text, "%d", port);
  args[n++] = server;
  args[n++] = json_string_value(json_array_get(recorded, 0));
  for (size_t i = 1; i < total; ++i) {
    const char *option = json_string_value(json_array_get(recorded, i));
    const char *value = json_string_value(json_array_get(recorded, i + 1));
    if (value && is_option(value))
      value = NULL;
    i += value != NULL;
    if (is_left_out(option) || replaced(option, value, count, own))
      continue;
    args[n++] = option;
    if (value)
      args[n++] = value;
  }
  for (int i = 0; i < count; ++i)
    args[n++] = own[i];
  args[n++] = "--port";
  args[n++] = number_text;
  args[n++] = "--record";
  args[n++] = out;
  int ready = cli_start_server(args, port, text(head, "folder"), pid);
  free(args);
  return ready ? -1 : port;
}

// The recording that the server with this process ID makes in dir.
static FILE *open_recording(const char *dir, long pid, char *path, size_t size) {
  char end[32];
  int n = snprintf(end, sizeof end, "-%ld.jsonl", pid);
  DIR *d = opendir(dir);
  FILE *f = NULL;
  for (struct dirent *e; d && !f && (e = readdir(d));) {
    size_t length = strlen(e->d_name);
    if (length > (size_t)n && !strcmp(e->d_name + length - (size_t)n, end) &&
        snprintf(path, size, "%s/%s", dir, e->d_name) < (int)size)
      f = fopen(path, "r");
  }
  if (d)
    closedir(d);
  return f;
}

static void print_value(const json_t *v) {
  char *s = json_dumps(v, JSON_ENCODE_ANY);
  fputs(s ? s : "missing", stdout);
  free(s);
}

static void compare_models(const json_t *before, const json_t *after) {
  const char *key;
  json_t *value;
  json_object_foreach((json_t *)(uintptr_t)before, key, value) {
    const json_t *other = json_object_get(after, key);
    if (json_equal(value, other))
      continue;
    printf("  setting %s: ", key);
    print_value(value);
    fputs(", now ", stdout);
    print_value(other);
    putchar('\n');
  }
}

// Prints how a reply compares and returns 1 when it is the same.
static int compare(const json_t *before, const json_t *after) {
  const json_t *a = json_object_get(before, "output"), *b = json_object_get(after, "output");
  size_t count = json_array_size(a), again = json_array_size(b), at = 0;
  while (at < count && at < again && json_equal(json_array_get(a, at), json_array_get(b, at)))
    ++at;
  int same = at == count && at == again;
  if (same)
    printf("%zu tokens, the same", count);
  else if (at < count && at < again)
    printf("differs at token %zu of %zu: ID %lld, now %lld", at + 1, count,
           (long long)json_integer_value(json_array_get(a, at)),
           (long long)json_integer_value(json_array_get(b, at)));
  else
    printf("the same for %zu tokens, then one ends: %zu tokens, now %zu", at, count, again);
  if (strcmp(text(before, "prompt_hash"), text(after, "prompt_hash")))
    printf("; the prompt changed (%lld tokens, now %lld)", (long long)number(before, "prompt_tokens"),
           (long long)number(after, "prompt_tokens"));
  if (number(before, "reused") != number(after, "reused"))
    printf("; reused %lld prompt tokens, now %lld", (long long)number(before, "reused"),
           (long long)number(after, "reused"));
  if (number(before, "preempted"))
    printf("; it was paused for another client");
  putchar('\n');
  return same;
}

// Sends every turn and compares it at once. The exit status.
static int run(FILE *recording, int port, const char *dir, int keep, long pid) {
  json_t *old_model = NULL, *new_model = NULL, *turn;
  FILE *again = NULL;
  char path[PATH_MAX];
  int at = 0, sent = 0, same = 0, lost = 0, changed = 0;
  while (!lost && (turn = next_turn(recording, &old_model, &changed))) {
    json_t *request = json_object_get(turn, "request");
    size_t count = json_array_size(json_object_get(turn, "output"));
    int left = !strcmp(text(turn, "finish"), "client left");
    printf("%4d  %lld prompt tokens: ", ++at, (long long)number(turn, "prompt_tokens"));
    fflush(stdout);
    if (left && !count) {
      puts("skipped, the client left before the first token");
      json_decref(turn);
      continue;
    }
    if (left) { // end where the client did
      json_object_del(request, "max_completion_tokens");
      json_object_set_new(request, "max_tokens", json_integer((json_int_t)count));
    }
    char why[512] = "the server recorded none";
    int status = cli_post(port, "/v1/chat/completions", request, why, sizeof why);
    json_object_del(turn, "request"); // a long session's prompts add up
    ++sent;
    if (!again && (again = open_recording(dir, pid, path, sizeof path))) {
      json_decref(read_head(again));
      if (!keep) // both sides have it open, so an interrupted replay leaves no prompts
        unlink(path);
    }
    if (again)
      clearerr(again);
    json_t *now = again ? next_turn(again, &new_model, &changed) : NULL;
    if (now) {
      same += compare(turn, now);
      if (changed)
        compare_models(old_model, new_model);
      changed = 0;
    } else {
      printf("no reply: %s\n", status < 0 ? "the server did not answer" : why);
      lost = status < 0;
    }
    json_decref(now);
    json_decref(turn);
  }
  if (again)
    fclose(again);
  json_decref(old_model);
  json_decref(new_model);
  if (!sent) {
    fputs("The recording has no replies to compare.\n", stderr);
    return 1;
  }
  printf("%d of %d replies are the same.\n", same, sent);
  return lost || same != sent;
}

// Also when the server wrote one that run did not open.
static void remove_recording(const char *dir, long pid) {
  char path[PATH_MAX];
  FILE *f = open_recording(dir, pid, path, sizeof path);
  if (f) {
    fclose(f);
    unlink(path);
  }
  rmdir(dir);
}

int quench_replay_main(int argc, char **argv) {
  const char *file = NULL, *out = NULL;
  int force = 0, report = 0, show = 0, own = argc;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
      return usage(stdout, 0);
    if (!strcmp(argv[i], "--")) {
      own = i + 1;
      break;
    }
    if (!strcmp(argv[i], "--force"))
      force = 1;
    else if (!strcmp(argv[i], "--cache-report"))
      report = 1;
    else if (!strcmp(argv[i], "--show-diff"))
      show = 1;
    else if (!strcmp(argv[i], "--out") && i + 1 < argc)
      out = argv[++i];
    else if (argv[i][0] != '-' && !file)
      file = argv[i];
    else
      return usage(stderr, 2);
  }
  if (!file || (show && !report) || (report && (force || out || own < argc)))
    return usage(stderr, 2);
  if (own < argc && !is_option(argv[own]))
    return usage(stderr, 2);
  FILE *recording = fopen(file, "r");
  if (!recording) {
    fprintf(stderr, "cannot open %s: %s\n", file, strerror(errno));
    return 1;
  }
  json_t *head = read_head(recording);
  char dir[PATH_MAX];
  int status = 1, made = 0;
  long pid = 0;
  if (!head) {
    fprintf(stderr, "%s is not a recording of quench-server --record.\n", file);
    goto done;
  }
  if (check_lines(recording, file))
    goto done;
  if (report) {
    status = cache_report(recording, show);
    goto done;
  }
  if (!force && cli_port_in_use(SERVER_PORT)) {
    fprintf(stderr, "Stop the server on port %d first: two models rarely fit in memory together.\n"
                    "--force starts anyway.\n", SERVER_PORT);
    goto done;
  }
  if (out) {
    if ((mkdir(out, 0700) && errno != EEXIST) || !realpath(out, dir)) {
      fprintf(stderr, "cannot use %s: %s\n", out, strerror(errno));
      goto done;
    }
  } else {
    const char *temp = getenv("TMPDIR");
    char name[PATH_MAX];
    snprintf(name, sizeof name, "%s/quench-replay-XXXXXX", temp && temp[0] ? temp : "/tmp");
    if (!mkdtemp(name) || !realpath(name, dir)) {
      fprintf(stderr, "cannot create %s: %s\n", name, strerror(errno));
      goto done;
    }
    made = 1;
  }
  if (strcmp(text(head, "version"), QUENCH_VERSION) || strcmp(text(head, "commit"), QUENCH_GIT_SHA))
    printf("Recorded with Quench %s (%s). This is %s (%s).\n", text(head, "version"),
           text(head, "commit"), QUENCH_VERSION, QUENCH_GIT_SHA);
  int port = start(head, dir, argc - own, argv + own, &pid);
  if (port > 0)
    status = run(recording, port, dir, !made, pid);
  cli_stop_server();
  if (made)
    remove_recording(dir, pid);
done:
  json_decref(head);
  fclose(recording);
  return status;
}
