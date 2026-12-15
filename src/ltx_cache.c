// Single-entry local caches for LTX-2.5 prompt and image conditioning.
#include "ltx_cache.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef unsigned char digest[CC_SHA256_DIGEST_LENGTH];

static void hash(const char *s, digest out) {
  CC_SHA256(s, (CC_LONG)strlen(s), out);
}

static bool init(ltx_cache *cache, const char *home, const char *graph,
                 const digest input, const char *model, const char *text,
                 const char *file) {
  if (!home || *home != '/')
    return false;
  // Explicit fields avoid hashing indeterminate padding from struct stat.
  struct {
    int64_t files[2][7];
    digest version, program, input;
  } key = {0};
  struct stat st;
  for (int i = 0; i < (text ? 2 : 1); i++) {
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
  memcpy(key.input, input, sizeof key.input);
  CC_SHA256(&key, sizeof key, cache->key);
  char dir[PATH_MAX];
  int n = snprintf(dir, sizeof dir, "%s/Library/Caches/com.deestiz.quench.ltx",
                   home);
  if (n < 0 || n >= PATH_MAX || (mkdir(dir, 0700) && errno != EEXIST) ||
      lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077))
    return false;
  n = snprintf(cache->path, sizeof cache->path, "%s/%s", dir, file);
  return n > 0 && n < PATH_MAX;
}

bool ltx_cache_init(ltx_cache *cache, const char *home, const char *graph,
                    const char *prompt, const char *model, const char *text) {
  digest input;
  hash(prompt, input);
  return init(cache, home, graph, input, model, text, "prompt.bin");
}

// Store only the normal 1024-token connector shape. Longer sequences still
// run directly. Never allocate based on dimensions from a file.
static const int64_t shape[2][2] = {{4096, 1024}, {2048, 1024}};
typedef struct {
  digest key;
  float video[4096 * 1024], audio[2048 * 1024];
  digest checksum;
} entry;

// Both formats store key, fixed-length payload and SHA-256. Only the
// caller's validated dimensions determine how much to read or allocate.
static bool read_entry(const ltx_cache *cache, unsigned char *data, size_t size) {
  int fd = open(cache->path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0)
    return false;
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077) || st.st_size != (off_t)size) {
    close(fd);
    return false;
  }
  FILE *file = fdopen(fd, "rb");
  if (!file) {
    close(fd);
    return false;
  }
  bool ok = fread(data, size, 1, file) == 1 &&
            !memcmp(data, cache->key, sizeof cache->key);
  fclose(file);
  if (!ok)
    return false;
  digest sum;
  CC_SHA256(data, (CC_LONG)(size - sizeof sum), sum);
  return !memcmp(sum, data + size - sizeof sum, sizeof sum);
}

// Takes ownership of data even on failure.
static bool write_entry(const ltx_cache *cache, unsigned char *data, size_t size) {
  size_t end = size - sizeof(digest);
  CC_SHA256(data, (CC_LONG)end, data + end);
  char tmp[PATH_MAX];
  int n = snprintf(tmp, sizeof tmp, "%s.XXXXXX", cache->path);
  if (n < 0 || n >= PATH_MAX) {
    free(data);
    return false;
  }
  int fd = mkstemp(tmp);
  FILE *file = fd < 0 ? NULL : fdopen(fd, "wb");
  bool ok = file && fwrite(data, size, 1, file) == 1;
  free(data);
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

bool ltx_cache_read(const ltx_cache *cache, sd_tensor_t *pair[2]) {
  entry *e = malloc(sizeof *e);
  if (!e)
    return false;
  bool ok = read_entry(cache, (unsigned char *)e, sizeof *e);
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
  entry *e = malloc(sizeof *e);
  if (!e)
    return false;
  memcpy(e->key, cache->key, sizeof e->key);
  memcpy(e->video, sd_tensor_data(pair[0]), sizeof e->video);
  memcpy(e->audio, sd_tensor_data(pair[1]), sizeof e->audio);
  return write_entry(cache, (unsigned char *)e, sizeof *e);
}

bool ltx_image_init(ltx_image_cache *cache, const char *home, const char *graph,
                    const char *vae, const sd_tensor_t *pixels, int w, int h) {
  if (w < 256 || h < 256 || w > 768 || h > 768 || w % 32 || h % 32 ||
      !pixels || sd_tensor_type(pixels) != SD_TENSOR_U8 ||
      sd_tensor_rank(pixels) != 3 || sd_tensor_dim(pixels, 0) != 3 ||
      sd_tensor_dim(pixels, 1) != w || sd_tensor_dim(pixels, 2) != h ||
      sd_tensor_byte_size(pixels) != (size_t)w * h * 3)
    return false;
  cache->dims[0] = w / 32;
  cache->dims[1] = h / 32;
  cache->dims[2] = 1;
  cache->dims[3] = 128;
  cache->dims[4] = 1;
  // Pixel bytes alone do not distinguish transposed dimensions.
  digest parts[2], input;
  CC_SHA256(cache->dims, sizeof cache->dims, parts[0]);
  CC_SHA256(sd_tensor_data(pixels), (CC_LONG)sd_tensor_byte_size(pixels),
            parts[1]);
  CC_SHA256(parts, sizeof parts, input);
  return init(&cache->slot, home, graph, input, vae, NULL, "image.bin");
}

static size_t image_bytes(const ltx_image_cache *cache) {
  return cache->dims[0] * cache->dims[1] * 128 * sizeof(float);
}

sd_tensor_t *ltx_image_read(const ltx_image_cache *cache) {
  size_t bytes = image_bytes(cache), size = bytes + 2 * sizeof(digest);
  unsigned char *data = malloc(size);
  sd_tensor_t *key = NULL;
  if (data && read_entry(&cache->slot, data, size))
    key = sd_tensor_create(SD_TENSOR_F32, 5, cache->dims,
                           data + sizeof(digest), bytes);
  free(data);
  return key;
}

bool ltx_image_write(const ltx_image_cache *cache, const sd_tensor_t *latent) {
  size_t bytes = image_bytes(cache), size = bytes + 2 * sizeof(digest);
  if (!latent || sd_tensor_type(latent) != SD_TENSOR_F32 ||
      sd_tensor_rank(latent) != 5 || sd_tensor_byte_size(latent) != bytes)
    return false;
  for (int i = 0; i < 5; i++)
    if (sd_tensor_dim(latent, i) != cache->dims[i])
      return false;
  unsigned char *data = malloc(size);
  if (!data)
    return false;
  memcpy(data, cache->slot.key, sizeof(digest));
  memcpy(data + sizeof(digest), sd_tensor_data(latent), bytes);
  return write_entry(&cache->slot, data, size);
}
