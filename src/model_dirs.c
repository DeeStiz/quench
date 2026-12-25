// Finding installed models. See model_dirs.h.
#include "model_dirs.h"
#include "gguf_model.h"

#include <dirent.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
  qd_found_model *items;
  uint32_t count, room;
} found_list;

static int join(char *out, const char *dir, const char *name) {
  int n = snprintf(out, PATH_MAX, "%s/%s", dir, name);
  return n > 0 && n < PATH_MAX;
}

static int is_dir(const char *path) {
  struct stat st;
  return !stat(path, &st) && S_ISDIR(st.st_mode);
}

static int has_file(const char *dir, const char *name) {
  char path[PATH_MAX];
  struct stat st;
  return join(path, dir, name) && !stat(path, &st) && S_ISREG(st.st_mode);
}

static int is_checkpoint(const char *dir) {
  return has_file(dir, "config.json") || has_file(dir, "params.json") || qd_gguf_known(dir);
}

// Another app may still be downloading, or have fetched only the config.
static int has_weights(const char *dir) {
  static const char *const k_indexes[] = {"model.safetensors.index.json",
                                          "consolidated.safetensors.index.json"};
  for (int i = 0; i < 2; ++i) {
    char path[PATH_MAX];
    if (!has_file(dir, k_indexes[i]) || !join(path, dir, k_indexes[i]))
      continue;
    json_t *index = json_load_file(path, 0, NULL), *shard;
    json_t *map = json_object_get(index, "weight_map");
    const char *tensor, *last = "";
    int complete = json_object_size(map) > 0;
    json_object_foreach(map, tensor, shard) {
      const char *file = json_string_value(shard);
      if (!file || strchr(file, '/')) {
        complete = 0;
      } else if (strcmp(file, last)) { // most neighbours share a shard
        complete = has_file(dir, file);
        last = file;
      }
      if (!complete)
        break;
    }
    json_decref(index);
    return complete;
  }
  return has_file(dir, "model.safetensors") || qd_gguf_known(dir);
}

static void add(found_list *l, const char *name, const char *dir, const char *app) {
  if (app && !has_weights(dir))
    return;
  if (l->count == l->room) {
    uint32_t room = l->room ? 2 * l->room : 32;
    qd_found_model *more = realloc(l->items, room * sizeof *more);
    if (!more)
      return;
    l->items = more;
    l->room = room;
  }
  qd_found_model *m = &l->items[l->count];
  *m = (qd_found_model){.app = app};
  if (snprintf(m->name, sizeof m->name, "%s", name) < (int)sizeof m->name &&
      snprintf(m->dir, sizeof m->dir, "%s", dir) < (int)sizeof m->dir)
    ++l->count;
}

// NAME and PUBLISHER/NAME folders.
static void find_plain(found_list *l, const char *root, const char *publisher, const char *app) {
  char parent[PATH_MAX];
  if (publisher ? !join(parent, root, publisher)
                : snprintf(parent, sizeof parent, "%s", root) >= (int)sizeof parent)
    return;
  DIR *d = opendir(parent);
  for (struct dirent *e; d && (e = readdir(d));) {
    char dir[PATH_MAX], name[PATH_MAX];
    if (e->d_name[0] == '.' || !join(dir, parent, e->d_name) || !is_dir(dir))
      continue;
    if (publisher ? !join(name, publisher, e->d_name)
                  : snprintf(name, sizeof name, "%s", e->d_name) >= (int)sizeof name)
      continue;
    if (is_checkpoint(dir))
      add(l, name, dir, app);
    else if (!publisher)
      find_plain(l, root, e->d_name, app);
  }
  if (d)
    closedir(d);
}

static const char k_hub_prefix[] = "models--";

// The repository in a models--PUBLISHER--NAME folder name.
static int hub_name(const char *folder, size_t n, char *out, size_t size) {
  size_t prefix = sizeof k_hub_prefix - 1;
  if (n <= prefix || strncmp(folder, k_hub_prefix, prefix) ||
      (size_t)snprintf(out, size, "%.*s", (int)(n - prefix), folder + prefix) >= size)
    return 0;
  char *gap = strstr(out, "--");
  if (gap) {
    *gap = '/';
    memmove(gap + 1, gap + 2, strlen(gap + 2) + 1);
  }
  return 1;
}

// The snapshot that refs/main names, or the newest complete one.
static int hub_snapshot(const char *repo, char *out) {
  char path[PATH_MAX], snapshots[PATH_MAX], commit[128] = "";
  if (!join(path, repo, "refs/main") || !join(snapshots, repo, "snapshots"))
    return 0;
  FILE *f = fopen(path, "r");
  if (f) {
    if (!fgets(commit, sizeof commit, f))
      commit[0] = 0;
    fclose(f);
  }
  commit[strcspn(commit, " \r\n")] = 0;
  if (commit[0] && commit[0] != '.' && !strchr(commit, '/') && join(out, snapshots, commit) &&
      is_checkpoint(out) && has_weights(out))
    return 1;
  int found = 0;
  time_t newest = 0;
  DIR *d = opendir(snapshots);
  for (struct dirent *e; d && (e = readdir(d));) {
    struct stat st;
    if (e->d_name[0] == '.' || !join(path, snapshots, e->d_name) || stat(path, &st) ||
        (found && st.st_mtime <= newest) || !is_checkpoint(path) || !has_weights(path))
      continue;
    snprintf(out, PATH_MAX, "%s", path);
    newest = st.st_mtime;
    found = 1;
  }
  if (d)
    closedir(d);
  return found;
}

static void find_hub(found_list *l, const char *root, const char *app) {
  DIR *d = opendir(root);
  for (struct dirent *e; d && (e = readdir(d));) {
    char repo[PATH_MAX], dir[PATH_MAX], name[512];
    if (hub_name(e->d_name, strlen(e->d_name), name, sizeof name) && join(repo, root, e->d_name) &&
        hub_snapshot(repo, dir))
      add(l, name, dir, app);
  }
  if (d)
    closedir(d);
}

// A plain NAME before the ones in publisher folders, so that it wins.
static int by_name(const void *a, const void *b) {
  const qd_found_model *x = a, *y = b;
  int nested = !!strchr(x->name, '/') - !!strchr(y->name, '/');
  return nested ? nested : strcmp(x->name, y->name);
}

static const char *last_name(const char *name) {
  const char *slash = strrchr(name, '/');
  return slash ? slash + 1 : name;
}

// Sorts what one folder added, drops what an earlier one had through a link
// and notes names seen before.
static void settle(found_list *l, uint32_t from) {
  if (l->count > from)
    qsort(l->items + from, l->count - from, sizeof *l->items, by_name);
  uint32_t kept = from;
  for (uint32_t i = from; i < l->count; ++i) {
    struct stat a, b;
    int seen = stat(l->items[i].dir, &a) != 0;
    uint32_t copy = 0;
    for (uint32_t j = 0; j < kept && !seen; ++j) {
      seen = !stat(l->items[j].dir, &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
      if (!copy && !strcmp(last_name(l->items[j].name), last_name(l->items[i].name)))
        copy = j + 1;
    }
    if (seen)
      continue;
    if (kept != i)
      l->items[kept] = l->items[i];
    l->items[kept++].copy = (int)copy;
  }
  l->count = kept;
}

// $variable/rest, with a leading ~ as other apps accept it. 0 when unset.
static int from_env(char *out, const char *variable, const char *rest) {
  const char *value = getenv(variable), *home = getenv("HOME");
  if (!value || !value[0])
    return 0;
  int tilde = value[0] == '~' && (value[1] == '/' || !value[1]) && home;
  int n = snprintf(out, PATH_MAX, "%s%s%s", tilde ? home : "", value + tilde, rest);
  return n > 0 && n < PATH_MAX;
}

void qd_models_root(char *out, size_t size) {
  const char *base = getenv("QUENCH_MODELS"), *home = getenv("HOME");
  if (base && base[0])
    snprintf(out, size, "%s", base);
  else
    snprintf(out, size, "%s/.quench/models", home ? home : "");
}

// ---- Other apps ----

static int in_home(char *out, const char *rest) {
  return from_env(out, "HOME", rest);
}

static void first_line(const char *path, char *out) {
  FILE *f = fopen(path, "r");
  out[0] = 0;
  if (!f)
    return;
  if (!fgets(out, PATH_MAX, f))
    out[0] = 0;
  fclose(f);
  out[strcspn(out, "\r\n")] = 0;
}

static void find_in(found_list *l, const char *root, const char *app) {
  uint32_t from = l->count;
  find_plain(l, root, NULL, app);
  settle(l, from);
}

// Where huggingface_hub, and so mlx-lm and transformers, keep downloads.
static void find_hugging_face(found_list *l) {
  char root[PATH_MAX];
  uint32_t from = l->count;
  if (from_env(root, "HF_HUB_CACHE", "") || from_env(root, "HUGGINGFACE_HUB_CACHE", "") ||
      from_env(root, "HF_HOME", "/hub") || from_env(root, "XDG_CACHE_HOME", "/huggingface/hub") ||
      in_home(root, "/.cache/huggingface/hub"))
    find_hub(l, root, "Hugging Face");
  settle(l, from);
}

// LM Studio: a pointer file can move its home, and a setting its models.
static void find_lm_studio(found_list *l) {
  char home[PATH_MAX], path[PATH_MAX];
  if (!in_home(path, "/.lmstudio-home-pointer"))
    return;
  first_line(path, home);
  if (home[0] != '/' && (!in_home(home, "/.cache/lm-studio") || !is_dir(home)) &&
      !in_home(home, "/.lmstudio"))
    return;
  json_t *settings = join(path, home, "settings.json") ? json_load_file(path, 0, NULL) : NULL;
  const char *moved = json_string_value(json_object_get(settings, "downloadsFolder"));
  if (moved && moved[0] == '/')
    find_in(l, moved, "LM Studio");
  else if (join(path, home, "models"))
    find_in(l, path, "LM Studio");
  json_decref(settings);
}

// oMLX: a file can move its home, and a setting lists its model folders.
static void find_omlx(found_list *l) {
  char base[PATH_MAX], path[PATH_MAX];
  if (!from_env(base, "OMLX_BASE_PATH", "")) {
    if (!in_home(path, "/Library/Application Support/oMLX/base-path"))
      return;
    first_line(path, base);
    if (base[0] != '/' && !in_home(base, "/.omlx"))
      return;
  }
  json_t *settings = join(path, base, "settings.json") ? json_load_file(path, 0, NULL) : NULL, *dir;
  json_t *model = json_object_get(settings, "model"), *dirs = json_object_get(model, "model_dirs");
  const char *older = json_string_value(json_object_get(model, "model_dir"));
  size_t i;
  int moved = 0;
  json_array_foreach(dirs, i, dir) {
    const char *root = json_string_value(dir);
    if (root && root[0] == '/') {
      find_in(l, root, "oMLX");
      moved = 1;
    }
  }
  if (!moved && older && older[0] == '/')
    find_in(l, older, "oMLX");
  else if (!moved && join(path, base, "models"))
    find_in(l, path, "oMLX");
  json_decref(settings);
}

static void find_osaurus(found_list *l) {
  char root[PATH_MAX];
  if (from_env(root, "OSU_MODELS_DIR", "") || in_home(root, "/MLXModels"))
    find_in(l, root, "Osaurus");
}

// ---- Lookup ----

uint32_t qd_find_models_in(const char *root, qd_found_model **out) {
  found_list l = {0};
  find_in(&l, root, NULL);
  *out = l.items;
  return l.count;
}

uint32_t qd_find_models(qd_found_model **out) {
  char root[PATH_MAX];
  found_list l = {0};
  qd_models_root(root, sizeof root);
  find_in(&l, root, NULL);
  find_hugging_face(&l);
  find_lm_studio(&l);
  find_omlx(&l);
  find_osaurus(&l);
  *out = l.items;
  return l.count;
}

const char *qd_model_dir(const char *arg, char *out, size_t size) {
  char root[PATH_MAX];
  if (is_dir(arg) || arg[0] == '/' || arg[0] == '.') {
    snprintf(out, size, "%s", arg);
    return out;
  }
  qd_models_root(root, sizeof root);
  snprintf(out, size, "%s/%s", root, arg);
  if (is_dir(out))
    return out;
  size_t n = strlen(arg);
  while (n > 1 && arg[n - 1] == '/')
    --n;
  int nested = memchr(arg, '/', n) != NULL;
  qd_found_model *models;
  uint32_t count = qd_find_models(&models), i = 0;
  for (; i < count; ++i) {
    const char *name = nested ? models[i].name : last_name(models[i].name);
    if (strlen(name) == n && !memcmp(name, arg, n))
      break;
  }
  if (i < count)
    snprintf(out, size, "%s", models[i].dir);
  else if (nested) // a path that does not exist stays as given
    snprintf(out, size, "%s", arg);
  free(models);
  return out;
}

void qd_model_name(const char *dir, char *out, size_t size) {
  size_t n = strlen(dir);
  while (n > 1 && dir[n - 1] == '/')
    --n;
  const char *end = dir + n, *base = end;
  while (base > dir && base[-1] != '/')
    --base;
  // .../models--PUBLISHER--NAME/snapshots/COMMIT
  static const char k_snapshots[] = "/snapshots/";
  size_t gap = sizeof k_snapshots - 1;
  if ((size_t)(base - dir) > gap && !memcmp(base - gap, k_snapshots, gap)) {
    const char *repo_end = base - gap, *repo = repo_end;
    while (repo > dir && repo[-1] != '/')
      --repo;
    char name[512];
    if (hub_name(repo, (size_t)(repo_end - repo), name, sizeof name)) {
      snprintf(out, size, "%s", last_name(name));
      return;
    }
  }
  snprintf(out, size, "%.*s", (int)(end - base), base);
}
