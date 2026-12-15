// Single-entry, local cache for the pinned LTX-2.5 video and audio connectors.
#include "ltx_cache.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef unsigned char digest[CC_SHA256_DIGEST_LENGTH];

static void hash(const char *s, digest out) {
  CC_SHA256(s, (CC_LONG)strlen(s), out);
}

bool ltx_cache_init(ltx_cache *cache, const char *home, const char *graph,
                    const char *prompt, const char *model, const char *text) {
  if (!home || *home != '/')
    return false;
  // Explicit fields avoid hashing indeterminate padding from struct stat.
  struct {
    int64_t files[2][7];
    digest version, program, input;
  } key = {0};
  struct stat st;
  for (int i = 0; i < 2; i++) {
    if (stat(i ? text : model, &st) || !S_ISREG(st.st_mode))
      return false;
    int64_t *f = key.files[i];
    f[0] = st.st_dev;
    f[1] = (int64_t)st.st_ino;
    f[2] = st.st_size;
    f[3] = st.st_mtimespec.tv_sec;
    f[4] = st.st_mtimespec.tv_nsec;
    f[5] = st.st_ctimespec.tv_sec;
    f[6] = st.st_ctimespec.tv_nsec;
  }
  hash("quench-ltx-2.5-bb5af6a8-v1", key.version);
  hash(graph, key.program);
  hash(prompt, key.input);
  CC_SHA256(&key, sizeof key, cache->key);
  char dir[PATH_MAX];
  int n = snprintf(dir, sizeof dir, "%s/Library/Caches/com.deestiz.quench.ltx",
                   home);
  if (n < 0 || n >= PATH_MAX || (mkdir(dir, 0700) && errno != EEXIST) ||
      lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077))
    return false;
  n = snprintf(cache->path, sizeof cache->path, "%s/prompt.bin", dir);
  return n > 0 && n < PATH_MAX;
}

// Store only the normal 1024-token connector shape. Longer sequences still
// run directly. Never allocate based on dimensions from a file.
static const int64_t shape[2][2] = {{4096, 1024}, {2048, 1024}};
typedef struct {
  digest key;
  float video[4096 * 1024], audio[2048 * 1024];
  digest checksum;
} entry;

static bool valid(const entry *e) {
  digest sum;
  CC_SHA256(e, offsetof(entry, checksum), sum);
  return !memcmp(sum, e->checksum, sizeof sum);
}

bool ltx_cache_read(const ltx_cache *cache, sd_tensor_t *pair[2]) {
  int fd = open(cache->path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0)
    return false;
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077) || st.st_size != sizeof(entry)) {
    close(fd);
    return false;
  }
  FILE *file = fdopen(fd, "rb");
  if (!file) {
    close(fd);
    return false;
  }
  entry *e = malloc(sizeof *e);
  bool ok = e && fread(e, sizeof *e, 1, file) == 1 &&
            !memcmp(e->key, cache->key, sizeof e->key) && valid(e);
  fclose(file);
  if (ok) {
    sd_tensor_t *v =
        sd_tensor_create(SD_TENSOR_F32, 2, shape[0], e->video, sizeof e->video);
    sd_tensor_t *a =
        sd_tensor_create(SD_TENSOR_F32, 2, shape[1], e->audio, sizeof e->audio);
    if (v && a) {
      pair[0] = v;
      pair[1] = a;
    } else {
      sd_tensor_free(v);
      sd_tensor_free(a);
      ok = false;
    }
  }
  free(e);
  return ok;
}

bool ltx_cache_write(const ltx_cache *cache, sd_tensor_t *const pair[2]) {
  for (int i = 0; i < 2; i++)
    if (!pair[i] || sd_tensor_type(pair[i]) != SD_TENSOR_F32 ||
        sd_tensor_rank(pair[i]) != 2 ||
        sd_tensor_dim(pair[i], 0) != shape[i][0] ||
        sd_tensor_dim(pair[i], 1) != shape[i][1])
      return false;
  char tmp[PATH_MAX];
  int n = snprintf(tmp, sizeof tmp, "%s.XXXXXX", cache->path);
  if (n < 0 || n >= PATH_MAX)
    return false;
  entry *e = malloc(sizeof *e);
  if (!e)
    return false;
  memcpy(e->key, cache->key, sizeof e->key);
  memcpy(e->video, sd_tensor_data(pair[0]), sizeof e->video);
  memcpy(e->audio, sd_tensor_data(pair[1]), sizeof e->audio);
  CC_SHA256(e, offsetof(entry, checksum), e->checksum);
  int fd = mkstemp(tmp);
  FILE *file = fd < 0 ? NULL : fdopen(fd, "wb");
  bool ok = file && fwrite(e, sizeof *e, 1, file) == 1;
  free(e);
  if (file)
    ok = fclose(file) == 0 && ok;
  else if (fd >= 0)
    close(fd);
  if (ok && rename(tmp, cache->path) == 0)
    return true;
  if (fd >= 0)
    unlink(tmp);
  return false;
}
