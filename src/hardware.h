// What this Mac offers a model: memory, Metal limits and the GPU's
// capabilities, and whether the engine runs on it (docs/hardware.md).
// Pure C; src/hardware_apple.m reads it from Metal, src/hardware_portable.c
// from the OS where Metal is absent, and qd_hardware_assume describes a Mac
// that is not this one (planning for another machine, CPU tests).
#ifndef QUENCH_HARDWARE_H
#define QUENCH_HARDWARE_H

#include <stdint.h>

// A capability that may not have been read: zero is "unknown", so a zeroed or
// assumed qd_hardware claims nothing.
enum { QD_HW_UNKNOWN = 0, QD_HW_YES = 1, QD_HW_NO = 2 };

typedef struct {
  char gpu[96];          // device name; empty when unknown
  uint64_t memory;       // physical memory, bytes
  uint64_t working_set;  // Metal's recommended working set; 0 when unknown
  uint64_t max_buffer;   // largest single Metal buffer; 0 when unknown
  // Highest MTLGPUFamilyAppleN the GPU supports (7 = M1, 8 = M2, 9 = M3 and
  // M4, 10 = M5, 11 = M6), probed past the SDK's last named family so a newer
  // GPU reports its own number. 0 when unknown or not Apple silicon.
  uint32_t apple_family;
  uint8_t unified;       // CPU and GPU share memory
  uint8_t measured;      // 1: read from this machine; 0: assumed
  // The family is not the measured device's own: QUENCH_GPU_FAMILY lowered
  // it, or quench check --gpu-family replaced it.
  uint8_t simulated;
  uint8_t metal4;        // QD_HW_*: supportsFamily:MTLGPUFamilyMetal4
  uint16_t os_major, os_minor; // macOS version; 0.0 when unknown
  uint32_t max_threads;        // maxThreadsPerThreadgroup.width; 0 unknown
  uint32_t threadgroup_memory; // maxThreadgroupMemoryLength; 0 unknown
  uint32_t gpu_cores;          // GPU core count (IOKit AGXAccelerator); 0 unknown
} qd_hardware;

// What the engine needs from a GPU. The sources are in docs/hardware.md.
// The first Apple GPU family with the Metal 4 programming model, tensors and
// every shading-language feature the kernels use (M1).
#define QD_MIN_APPLE_FAMILY 7
// The only family the engine has been run on (a 48 GiB M5 Max). Its measured
// defaults (the 131,072-position Qwen4 default, Qwen3.5's matrix-unit prompt
// kernels) apply from this family up.
#define QD_VERIFIED_APPLE_FAMILY 10
// GPU core count of the verified 48 GiB M5 Max. Split-K partition budgets and
// reference draft-cost curves were measured at this width.
#define QD_REF_GPU_CORES 40u
// The oldest macOS the 8-bit prompt kernels (src/int8_prefill.h) have been run
// on. They compile for QD_MIN_MACOS_MAJOR too, so --prefill int8 takes them
// there, but no Mac chooses them by itself until they have been tested on it.
#define QD_INT8_MACOS_MAJOR 27
// The newest family Apple's feature tables name (M6); a larger number is a
// GPU this build does not know.
#define QD_NEWEST_KNOWN_APPLE_FAMILY 11
// The shader library's deployment target (-mmacosx-version-min in the
// Makefile), which selects the tensor-operation entry points it links.
#define QD_MIN_MACOS_MAJOR 26
#define QD_MIN_MACOS_MINOR 2
// The widest thread group a kernel is dispatched with.
#define QD_KERNEL_MAX_THREADS 1024
// Kernels lay their thread groups out in SIMD groups of this many threads
// (MTLComputePipelineState.threadExecutionWidth), checked per pipeline.
#define QD_KERNEL_SIMD_WIDTH 32

typedef enum {
  QD_GPU_VERIFIED = 0,   // runs; the engine has been validated on this family
  QD_GPU_UNVERIFIED,     // every capability is present; output not verified there
  QD_GPU_UNSUPPORTED,    // a capability is missing: the engine refuses it
  QD_GPU_UNCHECKED       // assumed hardware with no GPU family given
} qd_gpu_status;

typedef struct {
  qd_gpu_status status;
  // The defaults measured on the verified family apply: the 131,072-position
  // Qwen4 default (src/tuning.h) and Qwen3.5's matrix-unit prompt kernels.
  uint8_t tuned;
  // The matrix units multiply integers faster than BF16 (family 10 and up).
  uint8_t integer_units;
  // ...and the 8-bit prompt kernels have been run on this macOS, so
  // --prefill auto takes them. An assumed Mac with no macOS version counts as
  // one that has, which plans the larger scratch.
  uint8_t int8_prefill;
  // The chip generation: "M5" from the device name, else from the family
  // ("M3 or M4"), "future" past the newest known family, "" when unknown.
  char generation[24];
  // One line for people: the family, the verdict and, unless verified, the
  // capability that is missing or the reason it is unverified.
  char summary[320];
} qd_gpu_support;

// The engine's go/no-go for a GPU. The stage device (stage_open) and
// quench check both take their verdict here.
void qd_hardware_support(const qd_hardware *h, qd_gpu_support *out);

// "supported", "unverified", "unsupported" or "unchecked".
const char *qd_gpu_status_name(qd_gpu_status status);

// 1 when the engine runs on this GPU (verified or not), 0 when it refuses it
// (including a measured GPU of no Apple family, or no Metal device), -1 when
// the family is unknown (not measured and not given).
int qd_hardware_runs_engine(const qd_hardware *h);

// This machine. Returns 0 with measured set, or -1 when nothing could be
// read (memory is then 0). Applies qd_hardware_apply_override.
int qd_hardware_probe(qd_hardware *h);

// As qd_hardware_probe for a Metal device the caller already holds
// (an id<MTLDevice> as a bridged pointer). macOS only.
int qd_hardware_probe_device(qd_hardware *h, void *metal_device);

// For tests: QUENCH_GPU_FAMILY=N makes a measured Apple GPU report the lower
// family N (and sets simulated), so one Mac can exercise the verdict for an
// older one. QUENCH_MACOS=N[.M] does the same for the macOS version. Both only
// lower: a value at or above the measured one, or on a GPU of no Apple family,
// changes nothing, so neither can carry a Mac past a refusal. Returns 1 when
// either changed something.
int qd_hardware_apply_override(qd_hardware *h);

// A hypothetical Apple silicon Mac with memory bytes of unified memory, with
// Metal's limits assumed from the memory size (measured = 0): two thirds of
// memory for the working set below 36 GiB and three quarters from there (an
// M5 Max with 48 GiB reports 0.78), and half of memory for one buffer (0.585
// measured). The family is 0 (unknown) unless the caller sets it; the Metal
// and macOS capabilities stay unknown and are not held against it.
void qd_hardware_assume(qd_hardware *h, uint64_t memory);

// The bytes a model's GPU allocations may use: the working set when known,
// else the estimate qd_hardware_assume would make.
uint64_t qd_hardware_gpu_limit(const qd_hardware *h);

// Bytes of memory that the other processes on this machine hold now, compressed
// memory included and what is swapped out not. 0 when unknown.
// QUENCH_OTHER_APPS_GIB replaces the measured value, for tests.
uint64_t qd_memory_elsewhere(void);
// macOS only. Distinguish a measured zero from failure (-1) when making a
// recommendation. The server keeps qd_memory_elsewhere's best-effort policy.
int qd_memory_elsewhere_checked(uint64_t *bytes);

// Lowers h's working set to what is left beside `elsewhere` bytes, less an
// eighth of memory for the system and its file cache. 0 changes nothing.
void qd_hardware_beside(qd_hardware *h, uint64_t elsewhere);

// Scale a split-K partition budget calibrated at QD_REF_GPU_CORES (40 cores)
// to another Mac's GPU core count. Unknown (0) or 40 cores returns base_parts
// verbatim so the reference M5 Max and assumed hardware keep identical plans.
static inline uint32_t qd_hardware_scale_parts(uint32_t base_parts, uint32_t min_parts,
                                               uint32_t max_parts, uint32_t gpu_cores) {
  if (!gpu_cores || gpu_cores == QD_REF_GPU_CORES)
    return base_parts;
  uint64_t scaled =
      ((uint64_t)base_parts * (uint64_t)gpu_cores + QD_REF_GPU_CORES / 2u) / QD_REF_GPU_CORES;
  if (min_parts < 1u)
    min_parts = 1u;
  if (scaled < min_parts)
    return min_parts;
  if (max_parts && scaled > max_parts)
    return max_parts;
  return (uint32_t)scaled;
}

// Nearest power-of-two partition count scaled from QD_REF_GPU_CORES. Keeps
// saved graph counts small and respects SIMD-group alignment (e.g. 8).
static inline uint32_t qd_hardware_scale_parts_pow2(uint32_t base_parts, uint32_t min_parts,
                                                    uint32_t max_parts, uint32_t gpu_cores) {
  if (!gpu_cores || gpu_cores == QD_REF_GPU_CORES)
    return base_parts;
  uint32_t scaled = qd_hardware_scale_parts(base_parts, min_parts, max_parts, gpu_cores);
  uint32_t lo = 1u;
  while (lo <= scaled / 2u)
    lo *= 2u;
  if (lo < min_parts)
    lo = min_parts;
  uint32_t hi = lo <= UINT32_MAX / 2u ? lo * 2u : lo;
  if ((!max_parts || hi <= max_parts) && scaled > lo && (scaled - lo) >= (hi - scaled))
    return hi;
  return lo;
}

// Cap the default prompt chunk to 512 on low-core pre-M5 GPUs (<= 12 cores,
// family < 10) to avoid multi-second Metal command buffers and watchdog resets
// on M1-M4 base chips. Explicit --chunk overrides bypass this helper.
static inline uint32_t qd_hardware_default_chunk(uint32_t base_chunk, const qd_hardware *h) {
  if (h && h->apple_family && h->apple_family < QD_VERIFIED_APPLE_FAMILY &&
      h->gpu_cores && h->gpu_cores <= 12u && base_chunk > 512u)
    return 512u;
  return base_chunk;
}

// 1 when h matches the reference 40-core M5 Max that static draft-cost tables
// were timed on. Other chips or core counts calibrate and cache their own.
static inline int qd_hardware_is_reference_m5_max(const qd_hardware *h) {
  return h && h->measured && !h->simulated && h->apple_family == QD_VERIFIED_APPLE_FAMILY &&
         (!h->gpu_cores || h->gpu_cores == QD_REF_GPU_CORES);
}

#endif
