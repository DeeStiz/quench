#ifndef QUENCH_KLEIN_H
#define QUENCH_KLEIN_H
// Internal to the one-shot image CLI. All arrays use one stream. A scope
// retains temporary C handles until its outputs have been materialized.
#include <math.h>
#include <mlx/c/mlx.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>

typedef mlx_array A;
enum { TEXT = 512, WIDTH = 3072, HEAD = 128, STEPS = 4 };
extern mlx_stream stream;
extern const A none;
extern const char *model_root;
extern int used;
_Noreturn void fail(const char *message);
void klein_set_error_trap(jmp_buf *env, char *error, size_t error_size);
typedef void (*klein_progress_fn)(const char *stage, int step, int total_steps,
                                  float fraction, void *user);
void klein_set_progress_cb(klein_progress_fn cb, void *user);
void klein_set_keep_loaded(int keep);
void klein_unload_all(void);
void check(int code);
A hold(A x);
void release_to(int mark);
A finish(int mark, A result);
void open_stage(const char *file, const char *other);
void close_stage(void);
A weight(const char *prefix, const char *suffix);
A slice(A x, int axis, int start, int count);
A cat(A x, A y, int axis);
A linear(A x, const char *prefix, const char *name);
A heads(A x, int d);
A full_attention(A q, A k, A v, float scale, A mask, bool force_fused);
A attend(A q, A k, A v, A mask);
A encode_prompt(const uint32_t *ids, int length);
A denoise(A latent, A condition, A reference, int h, int w);
A encode_rgb(A rgb);
A decode_rgb(A latent, int h, int w);

#define OP(name, ...)                                                          \
  ({                                                                           \
    A result_ = mlx_array_new();                                               \
    check(mlx_##name(&result_, __VA_ARGS__, stream));                          \
    hold(result_);                                                             \
  })
#define DIMS(...)                                                              \
  (int[]){__VA_ARGS__}, sizeof((int[]){__VA_ARGS__}) / sizeof(int)
#define reshape(x, ...) OP(reshape, x, DIMS(__VA_ARGS__))
#define permute(x, ...) OP(transpose_axes, x, DIMS(__VA_ARGS__))
static inline A scalar(float n) { return hold(mlx_array_new_float32(n)); }
static inline int dim(A x, int i) { return mlx_array_dim(x, i); }
static inline A cast(A x, mlx_dtype t) { return OP(astype, x, t); }
static inline A add(A x, A y) { return OP(add, x, y); }
static inline A mul(A x, A y) { return OP(multiply, x, y); }
static inline A sub(A x, A y) { return OP(subtract, x, y); }
static inline A silu(A x) { return mul(x, OP(sigmoid, x)); }
static inline A rms(A x, A w) { return OP(fast_rms_norm, x, w, 1e-6f); }

#endif
