#include "server_record.h"

#include "server_internal.h"
#include "version.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct sr_recorder {
  char dir[PATH_MAX];
  json_t *head;  // until the file has it
  json_t *model; // the engine that answers now
  int model_written, stopped, fd;
  off_t size; // of the lines written whole
  pthread_mutex_t lock;
};

// Options with a value that a recording must not or need not keep.
static int is_private(const char *option) {
  static const char *const names[] = {"--api-key", "--api-key-file", "--allow-origin",
                                      "--host", "--port", "--record"};
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    if (!strcmp(option, names[i]))
      return 1;
  return 0;
}

sr_recorder *sr_open(const char *dir, int count, char *const *args, const char *resolved_kv,
                     char *error, size_t size) {
  struct stat st;
  int failed = (mkdir(dir, 0700) && errno != EEXIST) || stat(dir, &st);
  if (!failed && !S_ISDIR(st.st_mode)) {
    errno = ENOTDIR;
    failed = 1;
  }
  if (failed || access(dir, W_OK | X_OK)) {
    snprintf(error, size, "cannot record to %s: %s", dir, strerror(errno));
    return NULL;
  }
  sr_recorder *r = calloc(1, sizeof *r);
  json_t *kept = json_array();
  char cwd[PATH_MAX];
  if (r && kept && getcwd(cwd, sizeof cwd) &&
      snprintf(r->dir, sizeof r->dir, "%s", dir) < (int)sizeof r->dir) {
    for (int i = 0; i < count; ++i)
      if (i && is_private(args[i]))
        ++i;
      else if (i && resolved_kv && !strcmp(args[i], "--kv-profile")) {
        json_array_append_new(kept, json_string("--kv-cache"));
        json_array_append_new(kept, json_string(resolved_kv));
        ++i;
      } else
        json_array_append_new(kept, json_string(args[i]));
    r->head = json_pack("{s:i,s:s,s:s,s:s,s:O}", "quench_recording", 1, "version", QUENCH_VERSION,
                        "commit", QUENCH_GIT_SHA, "folder", cwd, "args", kept);
  }
  json_decref(kept);
  if (!r || !r->head) {
    snprintf(error, size, "cannot record the server's options");
    free(r);
    return NULL;
  }
  r->fd = -1;
  pthread_mutex_init(&r->lock, NULL);
  return r;
}

static int create(sr_recorder *r) {
  char stamp[32], path[PATH_MAX + 64];
  time_t t = time(NULL);
  struct tm local;
  localtime_r(&t, &local);
  strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &local);
  // quench replay finds its own server's file by the process ID.
  snprintf(path, sizeof path, "%s/quench-%s-%ld.jsonl", r->dir, stamp, (long)getpid());
  r->fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (r->fd >= 0)
    say("recording to %s", path);
  return r->fd >= 0 ? 0 : -1;
}

static int write_line(sr_recorder *r, const json_t *line) {
  char *text = json_dumps(line, JSON_COMPACT);
  if (!text) {
    errno = ENOMEM;
    return -1;
  }
  size_t length = strlen(text), sent = 0;
  text[length++] = '\n';
  while (sent < length) {
    ssize_t n = write(r->fd, text + sent, length - sent);
    if (n > 0)
      sent += (size_t)n;
    else if (!n || errno != EINTR)
      break;
  }
  free(text);
  if (sent == length) {
    r->size += (off_t)length;
    return 0;
  }
  int why = errno;
  if (ftruncate(r->fd, r->size)) // a reader also skips a last line cut short
    say("the recording ends in the middle of a line");
  errno = why;
  return -1;
}

void sr_model(sr_recorder *r, json_t *settings) {
  if (!r || !settings) {
    json_decref(settings);
    return;
  }
  pthread_mutex_lock(&r->lock);
  if (json_equal(r->model, settings)) {
    json_decref(settings);
  } else {
    json_decref(r->model);
    r->model = settings;
    r->model_written = 0;
  }
  pthread_mutex_unlock(&r->lock);
}

void sr_turn(sr_recorder *r, json_t *turn) {
  if (!r) {
    json_decref(turn);
    return;
  }
  pthread_mutex_lock(&r->lock);
  if (!r->stopped) {
    json_t *model = r->model_written ? NULL : json_pack("{s:O}", "model", r->model);
    json_t *line = json_pack("{s:O}", "turn", turn);
    errno = ENOMEM;
    int failed = !line || (!r->model_written && !model);
    if (!failed && r->fd < 0)
      failed = create(r) || write_line(r, r->head);
    if (!failed && model)
      failed = write_line(r, model);
    if (!failed) {
      r->model_written = 1;
      failed = write_line(r, line);
    }
    if (failed) {
      say("recording stopped: %s", strerror(errno));
      r->stopped = 1;
    }
    json_decref(model);
    json_decref(line);
  }
  pthread_mutex_unlock(&r->lock);
  json_decref(turn);
}

void sr_close(sr_recorder *r) {
  if (!r)
    return;
  if (r->fd >= 0)
    close(r->fd);
  json_decref(r->head);
  json_decref(r->model);
  pthread_mutex_destroy(&r->lock);
  free(r);
}
