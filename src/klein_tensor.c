#include "klein.h"
#include "weight_read.h"
#include <string.h>
mlx_stream stream;
const A none = {0};
const char *model_root;
static mlx_map_string_to_array weights[2];
static int weights_owned[2];
static A handles[4096];
int used;

enum { KLEIN_MAX_CACHED_FILES = 6 };
typedef struct {
  char path[4096];
  mlx_map_string_to_array arrays;
} cached_stage_file;
static cached_stage_file stage_cache[KLEIN_MAX_CACHED_FILES];
static int stage_cache_count;
static int keep_loaded;

static jmp_buf *error_trap;
static char *error_buf;
static size_t error_buf_size;

void klein_set_error_trap(jmp_buf *env, char *error, size_t error_size) {
  error_trap = env;
  error_buf = error;
  error_buf_size = error_size;
}

void klein_set_keep_loaded(int keep) { keep_loaded = keep ? 1 : 0; }

_Noreturn void fail(const char *message) {
  if (error_trap) {
    jmp_buf *trap = error_trap;
    if (error_buf && error_buf_size)
      snprintf(error_buf, error_buf_size, "%s", message ? message : "image error");
    error_trap = NULL;
    release_to(0);
    for (int i = 0; i < 2; i++) {
      if (weights[i].ctx && weights_owned[i])
        mlx_map_string_to_array_free(weights[i]);
      weights[i].ctx = NULL;
      weights_owned[i] = 0;
    }
    mlx_clear_cache();
    longjmp(*trap, 1);
  }
  fprintf(stderr, "quench-image: %s\n", message);
  exit(1);
}
void check(int code) {
  if (code)
    fail("MLX operation failed");
}

A hold(A x) {
  if (!x.ctx || used >= (int)(sizeof handles / sizeof *handles))
    fail("array allocation failed");
  handles[used++] = x;
  return x;
}
void release_to(int mark) {
  while (used > mark)
    mlx_array_free(handles[--used]);
}
A finish(int mark, A x) {
  check(mlx_array_eval(x));
  A copy = mlx_array_new();
  check(mlx_array_set(&copy, x));
  release_to(mark);
  return hold(copy);
}

static mlx_map_string_to_array load_path(const char *path) {
  mlx_map_string_to_array arrays = mlx_map_string_to_array_new();
  mlx_map_string_to_string metadata = mlx_map_string_to_string_new();
  mlx_stream cpu = mlx_default_cpu_stream_new();
  check(mlx_load_safetensors(&arrays, &metadata, path, cpu));
  mlx_stream_free(cpu);
  mlx_map_string_to_string_free(metadata);
  return arrays;
}

static mlx_map_string_to_array load_file(const char *file, int *owned) {
  char path[4096];
  if (snprintf(path, sizeof path, "%s/%s", model_root, file) >=
      (int)sizeof path)
    fail("model path too long");
  if (keep_loaded) {
    for (int i = 0; i < stage_cache_count; ++i) {
      if (!strcmp(stage_cache[i].path, path)) {
        *owned = 0;
        return stage_cache[i].arrays;
      }
    }
    if (stage_cache_count < KLEIN_MAX_CACHED_FILES) {
      mlx_map_string_to_array arrays = load_path(path);
      cached_stage_file *slot = &stage_cache[stage_cache_count++];
      snprintf(slot->path, sizeof slot->path, "%s", path);
      slot->arrays = arrays;
      *owned = 0;
      return arrays;
    }
  }
  *owned = 1;
  return load_path(path);
}

void open_stage(const char *file, const char *other) {
  weights[0] = load_file(file, &weights_owned[0]);
  if (other)
    weights[1] = load_file(other, &weights_owned[1]);
}
void close_stage(void) {
  for (int i = 0; i < 2; i++) {
    if (weights[i].ctx && weights_owned[i])
      mlx_map_string_to_array_free(weights[i]);
    weights[i].ctx = NULL;
    weights_owned[i] = 0;
  }
  // Kept arrays are in memory by now, so the copy that MLX left in the file cache
  // is a second one.
  for (int i = 0; i < stage_cache_count; i++)
    qd_file_cache_drop(stage_cache[i].path);
  check(mlx_clear_cache());
}
void klein_unload_all(void) {
  release_to(0);
  for (int i = 0; i < 2; i++) {
    if (weights[i].ctx && weights_owned[i])
      mlx_map_string_to_array_free(weights[i]);
    weights[i].ctx = NULL;
    weights_owned[i] = 0;
  }
  for (int i = 0; i < stage_cache_count; ++i) {
    if (stage_cache[i].arrays.ctx)
      mlx_map_string_to_array_free(stage_cache[i].arrays);
    stage_cache[i].arrays.ctx = NULL;
    stage_cache[i].path[0] = 0;
  }
  stage_cache_count = 0;
  mlx_clear_cache();
}
A weight(const char *prefix, const char *suffix) {
  char name[256];
  if (snprintf(name, sizeof name, "%s%s", prefix, suffix) >= (int)sizeof name)
    fail("tensor key too long");
  A w = mlx_array_new();
  for (int i = 0; i < 2; i++)
    if (weights[i].ctx && !mlx_map_string_to_array_get(&w, weights[i], name))
      return hold(w);
  fail(name);
}

A slice(A x, int axis, int start, int count) {
  int n = (int)mlx_array_ndim(x);
  int lo[6] = {0}, hi[6], strides[6] = {1, 1, 1, 1, 1, 1};
  if (n > 6 || axis < 0 || axis >= n || start < 0 || count <= 0 ||
      start > dim(x, axis) - count)
    fail("unexpected tensor dimensions");
  memcpy(hi, mlx_array_shape(x), n * sizeof *hi);
  lo[axis] = start;
  hi[axis] = start + count;
  return OP(slice, x, lo, n, hi, n, strides, n);
}
A cat(A x, A y, int axis) {
  mlx_vector_array pair = mlx_vector_array_new_data((A[]){x, y}, 2);
  A result = OP(concatenate_axis, pair, axis);
  mlx_vector_array_free(pair);
  return result;
}
A linear(A x, const char *prefix, const char *name) {
  A w = weight(prefix, name);
  return OP(matmul, x, OP(transpose, w));
}
A heads(A x, int d) {
  return permute(reshape(x, 1, dim(x, 0), -1, d), 0, 2, 1, 3);
}
// Homebrew ships both signatures as mlx-c 0.8.0. Dispatch on the declaration
// so a different ABI fails at compile time instead of shifting mask arguments.
typedef int (*legacy_sdpa)(A *, A, A, A, float, const char *, A, A, bool,
                           mlx_stream);
typedef int (*window_sdpa)(A *, A, A, A, float, int, const char *, A, A, bool,
                           mlx_stream);

static int legacy_attention(legacy_sdpa fn, A *out, A q, A k, A v, float scale,
                            A mask, bool fused) {
  return fn(out, q, k, v, scale, mask.ctx ? "array" : "", mask, none, fused,
            stream);
}

static int window_attention(window_sdpa fn, A *out, A q, A k, A v, float scale,
                            A mask, bool fused) {
  // MLX uses -1 for unrestricted attention.
  return fn(out, q, k, v, scale, -1, mask.ctx ? "array" : "", mask, none, fused,
            stream);
}

A full_attention(A q, A k, A v, float scale, A mask, bool force_fused) {
  A out = mlx_array_new();
  auto fn = &mlx_fast_scaled_dot_product_attention;
  auto call = _Generic(fn, legacy_sdpa: legacy_attention,
                       window_sdpa: window_attention);
  check(call(fn, &out, q, k, v, scale, mask, force_fused));
  return hold(out);
}

A attend(A q, A k, A v, A mask) {
  A a = full_attention(q, k, v, 1.f / sqrtf(dim(q, 3)), mask, false);
  return reshape(permute(a, 0, 2, 1, 3), dim(a, 2), -1);
}
