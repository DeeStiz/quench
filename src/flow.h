// Model-agnostic descending-time flow matching; no tensor allocation.
#ifndef QUENCH_FLOW_H
#define QUENCH_FLOW_H
#include <stddef.h>
#include <stdint.h>

typedef enum { QF_EULER, QF_AB3 } qf_method;
// Writes steps + 1 nodes, computed in fp32 and promoted to double for the solver.
int qf_times(double *grid, size_t steps, float shift);

// Write the prediction into dst. Midpoint reuses step 0 and must not commit
// guidance history. Context can hold conditions, locked tokens, mask, etc.
typedef int (*qf_velocity)(void *ctx, void *dst, const void *state,
                           double time, size_t step, bool midpoint);
typedef struct {
  // dst = state - h * value. dst may alias state.
  int (*update)(void *ctx, void *dst, const void *state, const void *value,
                size_t n, float h);
  // dst = ordered sum of weight[i] * values[i], newest first.
  int (*mix)(void *ctx, void *dst, const void *const *values,
             const float *weights, size_t count, size_t n);
} qf_buffer_ops;

// state is updated in place; caller supplies distinct buffers (n elements
// each): scratch[0] for Euler, scratch[0..4] for AB3. NULL ops selects CPU
// float buffers; other backends can use opaque handles and ordered enqueue.
// Returns -1 on invalid arguments or propagates a callback's nonzero status.
int qf_solve(qf_method method, const double *grid, size_t steps, size_t n,
             void *state, void *const *scratch, qf_velocity velocity,
             void *velocity_ctx, const qf_buffer_ops *ops, void *ops_ctx);

bool qf_guidance_active(size_t step, size_t steps, double start, double end, float scale);
// CPU contiguous [positions, channels], valid = per-position 0/1 float mask
// (NULL means all valid). Reduction is over positions, independently per channel.
void qf_cfg(float *out, const float *cond, const float *uncond, const float *valid,
            size_t positions, size_t channels, float scale);
// previous=NULL starts at zero; next may equal previous for an in-place commit.
// Pass next=NULL for a midpoint evaluation (no commit). Output and other inputs
// must not overlap. next stores the unclipped, masked momentum delta.
void qf_apg(float *out, float *next, const float *cond, const float *uncond,
            const float *previous, const float *valid, size_t positions,
            size_t channels, float momentum, float eta, float threshold, float scale);

// SplitMix64 + Box-Muller. Seeded independently of MLX/PyTorch.
void qf_noise_normal(float *out, size_t n, uint64_t seed);
// Exact count of raw little-endian float32 values; rejects nonfinite/trailing data.
int qf_noise_read(const char *path, float *out, size_t n);
#endif
