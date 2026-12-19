// Use a private store per operator. The model directories and the store
// must be trusted, local and stable while an engine is open.
#include "muse_glimmer_prefix.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

// Identify an immutable local file generation without reading the weights
// again at startup. Follow model symlinks just as the binder does.
static int generation(json_t *files, const char *name, const struct stat *st) {
#ifdef __APPLE__
  struct timespec m = st->st_mtimespec, c = st->st_ctimespec;
#else
  struct timespec m = st->st_mtim, c = st->st_ctim;
#endif
  return json_object_set_new(files, name,
      json_pack("[I,I,I,I,I,I,I]", (json_int_t)st->st_dev,
                (json_int_t)st->st_ino, (json_int_t)st->st_size,
                (json_int_t)m.tv_sec, (json_int_t)m.tv_nsec,
                (json_int_t)c.tv_sec, (json_int_t)c.tv_nsec));
}

// Checkpoint shard names are single filenames. Include the config, index,
// single-file assistant and any custom shard names. Extra files can cause
// a conservative miss. The store should live outside the model directory.
static int directory(json_t *root, const char *role, const char *path) {
  json_t *files = json_object();
  if (json_object_set_new(root, role, files))
    return -1;
  DIR *dir = opendir(path);
  if (!dir)
    return -1;
  int ok = 0;
  for (;;) {
    errno = 0;
    struct dirent *e = readdir(dir);
    if (!e) {
      ok = !errno && json_object_size(files);
      break;
    }
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
      continue;
    struct stat st;
    if (fstatat(dirfd(dir), e->d_name, &st, 0) ||
        (S_ISREG(st.st_mode) && generation(files, e->d_name, &st)))
      break;
  }
  closedir(dir);
  return ok ? 0 : -1;
}

int mg15_prefix_key(const char *target, const char *assistant, const char *library,
                    uint32_t capacity, uint32_t chunk, uint8_t key[32]) {
  struct utsname os;
  struct stat st;
  if (!target || !library || uname(&os) || stat(library, &st) || !S_ISREG(st.st_mode))
    return -1;
  json_t *root = json_pack("{s:s,s:s,s:s,s:I,s:I}", "system", os.sysname,
                           "build", os.version, "machine", os.machine,
                           "capacity", (json_int_t)capacity, "chunk", (json_int_t)chunk);
  if (!root)
    return -1;
  char *data = NULL;
  if (!generation(root, "kernels", &st) && !directory(root, "target", target) &&
      (!assistant || !*assistant || !directory(root, "assistant", assistant)))
    data = json_dumps(root, JSON_SORT_KEYS | JSON_COMPACT);
  json_decref(root);
  if (!data)
    return -1;
  // Bump for any incompatible layout or change in prefix arithmetic.
  qp_namespace_hash("muse_glimmer", data, "bf16", 1, key);
  free(data);
  return 0;
}

static int private_dir(const char *path) {
  struct stat st;
  if (mkdir(path, 0700) && errno != EEXIST)
    return -1;
  return lstat(path, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
         (st.st_mode & 0077) ? -1 : 0;
}

int mg15_prefix_open(mg15_prefix *d, const char *root, uint64_t budget,
                     char *error, size_t size) {
  if (!d || !root || !root[0]) {
    snprintf(error, size, "missing Glimmer prefix directory");
    return -1;
  }
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/glimmer-v1", root);
  if (!budget || root[0] != '/' || n < 0 || (size_t)n + 80 >= sizeof path ||
      private_dir(root) || private_dir(path)) {
    snprintf(error, size, "Glimmer prefix cache requires a private absolute directory");
    return -1;
  }
  int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) {
    if (fd >= 0)
      close(fd);
    snprintf(error, size, "cannot lock Glimmer prefix cache");
    return -1;
  }
  d->store = qp_store_open(path, budget, error, size);
  if (!d->store) {
    close(fd);
    return -1;
  }
  d->lock = fd;
  return 0;
}

void mg15_prefix_close(mg15_prefix *d) {
  if (d->store) {
    qp_store_close(d->store);
    d->store = NULL;
    close(d->lock);
  }
}
