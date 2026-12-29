// On-demand discovery for the chat server. No directory names come from HTTP.
#include "server_catalog.h"
#include "chat.h"
#include "gemma4_draft.h"
#include "gguf_model.h"
#include "nemochonk_mtp.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
  char path[PATH_MAX];
  uint64_t stamp;
} candidate;

struct qs_catalog {
  char root[PATH_MAX];
  const char *const *names;
  size_t n_names, n_dirs;
  char (*dirs)[PATH_MAX];
  qs_model defaults;
  const qd_hardware *hw;
  pthread_mutex_t lock;
  qs_entry *entries;
  int count;
};

static int join(char *path, const char *base, const char *name) {
  int n = snprintf(path, PATH_MAX, "%s/%s", base, name);
  return n > 0 && n < PATH_MAX;
}

// Directory timestamps alone miss a shard still being written in place.
// Include the files' identity and size as well as nanosecond timestamps.
static uint64_t mix(uint64_t h, uint64_t x) {
  return (h ^ x) * 1099511628211ull;
}

static uint64_t stamp(const char *dir, int sidecar) {
  struct stat st;
  if (lstat(dir, &st) || !S_ISDIR(st.st_mode))
    return 0;
  DIR *d = opendir(dir);
  if (!d)
    return 0;
  uint64_t h = st.st_ino;
  int config = 0, tokenizer = 0, weights = 0, gguf = 0;
  for (struct dirent *e; (errno = 0, e = readdir(d));) {
    const char *n = e->d_name;
    if (!strcmp(n, ".") || !strcmp(n, ".."))
      continue;
    if (fstatat(dirfd(d), n, &st, AT_SYMLINK_NOFOLLOW) ||
        (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode)) || !strcmp(n, "loop")) {
      closedir(d);
      return 0;
    }
    if (S_ISDIR(st.st_mode)) {
      if (!sidecar && (!strcmp(n, "loopres_adapter") || !strcmp(n, "companions"))) {
        char path[PATH_MAX];
        uint64_t extra = join(path, dir, n) ? stamp(path, 1) : 0;
        if (!extra) {
          closedir(d);
          return 0;
        }
        h ^= mix(extra, 1);
      }
      continue;
    }
    size_t len = strlen(n);
    config |= !strcmp(n, "config.json") || !strcmp(n, "params.json");
    tokenizer |= !strcmp(n, "tokenizer.json") || !strcmp(n, "tiktoken.model") ||
                 !strcmp(n, "tekken.json");
    weights |= len > 12 && !strcmp(n + len - 12, ".safetensors");
    gguf |= len > 5 && !strcmp(n + len - 5, ".gguf"); // has all three
    uint64_t f = mix(st.st_ino, st.st_size);
    for (const unsigned char *p = (const unsigned char *)n; *p; ++p)
      f = mix(f, *p);
#ifdef __APPLE__
    f = mix(mix(f, st.st_mtimespec.tv_sec), st.st_mtimespec.tv_nsec);
#else
    f = mix(mix(f, st.st_mtim.tv_sec), st.st_mtim.tv_nsec);
#endif
    h ^= f;
  }
  int failed = errno;
  closedir(d);
  if (failed)
    return 0;
  return sidecar || (config && tokenizer && weights) || gguf ? h : 0;
}

int qs_checkpoint_current(const char *dir, uint64_t signature) {
  char path[PATH_MAX];
  return signature && realpath(dir, path) && !strcmp(path, dir) &&
         stamp(path, 0) == signature;
}

static int reserved(qs_catalog *c, const char *name, const char *dir) {
  for (size_t i = 0; i < c->n_names; ++i)
    if (!strcmp(name, c->names[i]))
      return 1;
  for (size_t i = 0; i < c->n_dirs; ++i)
    if (!strcmp(dir, c->dirs[i]))
      return 1;
  return 0;
}

// Accept flat checkpoints and one publisher folder (e.g. mlx-community).
// Never descend through a model to register its encoder or drafter.
static int collect(qs_catalog *c, const char *dir, int nested, candidate **items,
                   int *count) {
  char canonical[PATH_MAX];
  if (!realpath(dir, canonical) || strcmp(canonical, dir))
    return nested ? 0 : -1;
  DIR *d = opendir(dir);
  if (!d)
    return nested ? 0 : -1;
  for (struct dirent *e; (errno = 0, e = readdir(d));) {
    const char *name = e->d_name;
    struct stat st;
    char path[PATH_MAX];
    if (name[0] == '.' || !join(path, dir, name) || lstat(path, &st) ||
        !S_ISDIR(st.st_mode))
      continue;
    // By name only: inspect() reads the header, once for each version of the file.
    char file[PATH_MAX], gguf[NAME_MAX + 1];
    if (join(file, path, "config.json") && lstat(file, &st) &&
        join(file, path, "params.json") && lstat(file, &st) &&
        !qd_gguf_find(path, gguf, NULL, 0)) {
      if (!nested && collect(c, path, 1, items, count)) {
        closedir(d);
        return -1;
      }
      continue;
    }
    if (strlen(name) >= sizeof ((qs_model_plan *)0)->name ||
        strpbrk(name, "#?\\\t\r\n") || reserved(c, name, path))
      continue;
    json_t *id = json_string(name);
    if (!id)
      continue;
    json_decref(id);
    uint64_t signature = stamp(path, 0);
    if (!signature)
      continue;
    candidate *more = realloc(*items, ((size_t)*count + 1) * sizeof *more);
    if (!more) {
      closedir(d);
      return -1;
    }
    *items = more;
    candidate *item = &more[(*count)++];
    strcpy(item->path, path);
    item->stamp = signature;
  }
  int failed = errno;
  closedir(d);
  return failed ? -1 : 0;
}

static int by_path(const void *a, const void *b) {
  const candidate *x = a, *y = b;
  return strcmp(x->path, y->path);
}

int qs_nemo_head(qd_arch arch, const char *directory, char *error, size_t size) {
  if (arch != QD_ARCH_MISTRAL5)
    return 0;
  return nk_mtp_head(directory, error, size) ? -1 : 1;
}

// The draft in a Gemma 4 model's companions folder, where `quench serve` would
// use it unasked too. Leaves the row alone when there is none or it does not fit.
static void companion_draft(const qs_catalog *c, qs_model m, qs_entry *row) {
  char path[PATH_MAX], settings[PATH_MAX];
  struct stat st;
  if (m.arch != QD_ARCH_GEMMA4 || !join(settings, m.directory, "config.json") ||
      !join(path, m.directory, "companions") || lstat(path, &st) || !S_ISDIR(st.st_mode))
    return;
  json_t *config = qd_load_model_json(settings, 0, NULL);
  const json_t *text = json_object_get(config, "text_config");
  json_int_t hidden = json_integer_value(json_object_get(text ? text : config, "hidden_size"));
  json_decref(config);
  if (hidden <= 0 || hidden > UINT32_MAX ||
      !gemma4_draft_by_default((uint32_t)hidden, qd_gguf_known(m.directory)))
    return;
  qs_model_plan plan;
  qs_decision fit;
  m.dflash_dir = path;
  qs_plan_model(&m, c->hw, &plan);
  if (!plan.planned)
    return;
  qs_decide(&plan, c->hw, 0, 0, 0, &fit);
  if (fit.action != QS_LOAD)
    return;
  row->plan = plan;
  strcpy(row->draft, path);
}

static int inspect(qs_catalog *c, const candidate *item, qs_entry *row) {
  qs_model m = c->defaults;
  m.directory = item->path;
  m.name = strrchr(item->path, '/') + 1;
  char error[512];
  m.arch = qd_detect_arch(m.directory, error, sizeof error);
  if (!(qd_capabilities(m.arch) & QD_CAP_CHAT))
    return 0;
  qs_plan_model(&m, c->hw, &row->plan);
  if (!row->plan.planned)
    return 0;
  qs_decision fit;
  qs_decide(&row->plan, c->hw, 0, 0, 0, &fit);
  if (fit.action != QS_LOAD)
    return 0;
  qt_tokenizer *t = qt_open(m.directory, error, sizeof error);
  if (!t)
    return 0;
  int chat = qt_format(t) == (int)m.arch && qc_has_chat(t) &&
             !qc_prepare(t, error, sizeof error) &&
             !qc_thinking_for(t, &row->thinking, error, sizeof error);
  qt_free(t);
  if (!chat)
    return 0;
  row->arch = m.arch;
  row->vision = qv_probe(m.arch, m.directory);
  row->nemo_head = qs_nemo_head(m.arch, m.directory, error, sizeof error) > 0;
  const char *backend = getenv("QUENCH_VISION_BACKEND");
  row->vision.metal = !backend || strcmp(backend, "cpu");
  strcpy(row->dir, m.directory);
  companion_draft(c, m, row);
  row->stamp = item->stamp;
  return qs_checkpoint_current(row->dir, row->stamp);
}

// NAME directly in the folder comes before PUBLISHER/NAME, as quench run finds
// them, then the first path.
static int preferred(const qs_catalog *c, const qs_entry *a, const qs_entry *b) {
  size_t root = strlen(c->root) + 1;
  int nested = !!strchr(a->dir + root, '/') - !!strchr(b->dir + root, '/');
  return nested ? nested < 0 : strcmp(a->dir, b->dir) < 0;
}

// Offers one folder for each ID. Says so once for each folder it leaves out.
static void hide_copies(const qs_catalog *c, qs_entry *entries, int count) {
  for (int i = 0; i < count; ++i) {
    const qs_entry *best = &entries[i];
    int before = best->hidden;
    for (int j = 0; j < count && best->arch != QD_ARCH_UNKNOWN; ++j)
      if (entries[j].arch != QD_ARCH_UNKNOWN && !strcmp(entries[j].plan.name, best->plan.name) &&
          preferred(c, &entries[j], best))
        best = &entries[j];
    entries[i].hidden = best != &entries[i];
    if (entries[i].hidden && !before)
      fprintf(stderr, "two folders are named %s: offering %s, not %s\n", best->plan.name,
              best->dir, entries[i].dir);
  }
}

// A catalog read never opens a Metal engine. Reuse positive and negative
// results until a file changes, and publish only one version of each ID.
static int refresh(qs_catalog *c) {
  candidate *items = NULL;
  int count = 0;
  if (collect(c, c->root, 0, &items, &count)) {
    free(items);
    return -1;
  }
  if (count)
    qsort(items, count, sizeof *items, by_path);
  qs_entry *next = calloc((size_t)count + 1, sizeof *next);
  if (!next) {
    free(items);
    return -1;
  }
  for (int i = 0; i < count; ++i) {
    candidate *item = &items[i];
    qs_entry *row = &next[i];
    for (int j = 0; j < c->count; ++j) {
      qs_entry *old = &c->entries[j];
      if (old->stamp == item->stamp && !strcmp(old->dir, item->path)) {
        *row = *old;
        break;
      }
    }
    if (!row->stamp && !inspect(c, item, row)) {
      strcpy(row->dir, item->path);
      row->stamp = item->stamp;
      row->arch = QD_ARCH_UNKNOWN;
    }
  }
  free(items);
  hide_copies(c, next, count);
  free(c->entries);
  c->entries = next;
  c->count = count;
  return 0;
}

static int offered(const qs_entry *entry) {
  return entry->arch != QD_ARCH_UNKNOWN && !entry->hidden;
}

int qs_catalog_list(qs_catalog *c, qs_entry **entries) {
  *entries = NULL;
  if (!c)
    return 0;
  int n = -1;
  pthread_mutex_lock(&c->lock);
  if (!refresh(c) && (*entries = calloc((size_t)c->count + 1, sizeof **entries))) {
    n = 0;
    for (int i = 0; i < c->count; ++i)
      if (offered(&c->entries[i]))
        (*entries)[n++] = c->entries[i];
  }
  pthread_mutex_unlock(&c->lock);
  return n;
}

int qs_catalog_find(qs_catalog *c, const char *id, qs_entry *out) {
  if (!c || !id || !*id)
    return 0;
  if (!strncmp(id, "quench/", 7))
    id += 7;
  int found = 0;
  pthread_mutex_lock(&c->lock);
  if (!refresh(c))
    for (int i = 0; i < c->count; ++i)
      if (!strcmp(c->entries[i].plan.name, id) && offered(&c->entries[i])) {
        *out = c->entries[i];
        found = 1;
        break;
      }
  pthread_mutex_unlock(&c->lock);
  return found;
}

qs_catalog *qs_catalog_open(const char *root, const char *const *names, size_t count,
                            const char *const *dirs, size_t n_dirs,
                            qs_model defaults, const qd_hardware *hw) {
  qs_catalog *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  struct stat st;
  if (!realpath(root, c->root) || stat(c->root, &st) || !S_ISDIR(st.st_mode) ||
      !(c->dirs = calloc(n_dirs + 1, sizeof *c->dirs)) ||
      pthread_mutex_init(&c->lock, NULL)) {
    free(c->dirs);
    free(c);
    return NULL;
  }
  c->names = names;
  c->n_names = count;
  for (size_t i = 0; i < n_dirs; ++i)
    if (realpath(dirs[i], c->dirs[c->n_dirs]))
      ++c->n_dirs;
  c->defaults = defaults;
  c->hw = hw;
  return c;
}

void qs_catalog_close(qs_catalog *c) {
  if (!c)
    return;
  pthread_mutex_destroy(&c->lock);
  free(c->dirs);
  free(c->entries);
  free(c);
}

json_t *qs_opencode_model(const char *id, uint32_t capacity, uint32_t flags,
                          const qc_thinking *thinking) {
  if (!(flags & QD_CAP_CHAT))
    return NULL;
  json_t *input = json_pack("[s]", "text");
  if (flags & QD_CAP_IMAGE) json_array_append_new(input, json_string("image"));
  if (flags & QD_CAP_AUDIO) json_array_append_new(input, json_string("audio"));
  if (flags & QD_CAP_VIDEO) json_array_append_new(input, json_string("video"));
  json_t *params = json_pack("[s]", "max_tokens"), *reasoning = qc_thinking_json(thinking);
  if (reasoning) json_array_append_new(params, json_string("reasoning"));
  if (json_object_get(reasoning, "default_effort"))
    json_array_append_new(params, json_string("reasoning_effort"));
  if (flags & QD_CAP_TOOLS) json_array_append_new(params, json_string("tools"));
  if (flags & QD_CAP_SAMPLING) json_array_append_new(params, json_string("temperature"));
  uint32_t output = capacity / 4 < 16384 ? capacity / 4 : 16384;
  return json_pack("{s:s,s:s,s:i,s:{s:o,s:[s]},s:{s:i},s:o,s:o*,s:{s:s,s:s,s:s,s:s}}",
                   "id", id, "name", id, "context_length", (int)capacity,
                   "architecture", "input_modalities", input, "output_modalities", "text",
                   "top_provider", "max_completion_tokens", (int)output,
                   "supported_parameters", params, "reasoning", reasoning, "pricing", "prompt", "0",
                   "completion", "0", "input_cache_read", "0", "input_cache_write", "0");
}
