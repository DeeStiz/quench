// Metal 4 compute execution stage (src/stage_device.m): unified memory buffers,
// zero-copy file mappings, argument tables, residency sets, saved dispatch
// lists and two-slot pipelined command buffers.
#ifndef QUENCH_STAGE_DEVICE_H
#define QUENCH_STAGE_DEVICE_H

#include <stddef.h>
#include <stdint.h>

typedef struct qd_stage_ctx qd_stage_ctx;

// Create, switch or destroy an isolated stage context. Callers that never touch
// contexts use the default process context via stage_open / stage_close.
// Opt-in, serial use only. Binding waits for pending submissions and returns
// the previous context. NULL selects the default. stage_session.c and the
// adapters never create or bind a context; new code includes this header
// instead of redeclaring stage_* prototypes.
qd_stage_ctx *stage_ctx_create(const char *library_path, char *error,
                               size_t error_size);
qd_stage_ctx *stage_ctx_current(void);
qd_stage_ctx *stage_ctx_bind(qd_stage_ctx *ctx);
void stage_ctx_destroy(qd_stage_ctx *ctx);

const char *stage_open_error(void);
int stage_open(const char *path);
// The fallback kernels that the last stage_open chose, as in tile_policy.h.
// 0 means native ones only.
unsigned stage_routes(void);
// Fingerprint the open stock plan without reading a saved record.
int stage_live_tile_identity(const char *path, char *key, size_t size);
int stage_tile_identity(const char *path, char *key, size_t size);
int stage_prepare_tiles(const char *path);
int stage_tile_report(const char *path);
int stage_check_kernels(const char *path);
void stage_close(void);

int stage_buffer(size_t bytes);
// qd_scratch_create backend. Each pool sets its own lowest valid handle.
static inline int stage_scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer((size_t)bytes);
}

// Equal buffers for state that fills from the front, or each of its `parts` (such
// as attention heads) from its own front. They keep their address and
// length, and get their memory as stage_grow asks for it. Returns the first
// of `count` consecutive handles. stage_data is NULL for them, so the CPU
// uses stage_span. Before macOS 26.4, on GPUs without placement sparse buffers,
// with QUENCH_GROWING_KV=off and when parts do not end at a 16 KiB page, they are
// ordinary buffers with all their memory.
int stage_growing_buffers(size_t bytes, uint32_t parts, uint32_t count);
// Back the first `bytes` of each part of each buffer in the group. The GPU ignores writes past
// that and reads zeros, without an error, so call it before encoding them.
// Returns 1 if it added memory, 0 if there was enough and -1 on failure.
int stage_grow(unsigned first, size_t bytes);
// Give back the steps of stage_grow that lie wholly past `bytes`.
int stage_trim(unsigned first, size_t bytes);
// The CPU's pointer to `offset` in any buffer but a mapped file, and how many
// bytes follow it there. NULL without memory. Valid until the next stage_trim.
void *stage_span(unsigned index, size_t offset, size_t *bytes);
// Copy the first `bytes` of a buffer to the host or back.
int stage_transfer(unsigned index, void *host, size_t bytes, int to_buffer);
void *stage_data(unsigned index);
size_t stage_length(unsigned index);
const void *stage_mapped_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_seal_buffer(unsigned index);
uint64_t stage_footprint(void);
// Pins every buffer allocated so far. Call it before weights are read into new
// buffers: until they are pinned, macOS compresses them to make room, and keeps
// the pages that the last model left in the file cache.
void stage_pin_buffers(void);
int stage_read_file(uint32_t index, int fd, uint64_t offset, size_t size);

int stage_pread_gather(const int32_t *fds, const uint64_t *offsets,
                       const uint32_t *sizes, const uint64_t *targets,
                       uint32_t count, void *dst);
const char *stage_map_ple_fd(int32_t fd, uint64_t *size);
int stage_ple_gather_mapped(const char *const *srcs, const uint32_t *sizes,
                            const uint64_t *targets, uint32_t count,
                            void *dst);

uint64_t stage_bytes(void);
const char *stage_architecture(void);
int stage_thermal(void);

int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params,
                            uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t width, uint32_t read_mask);
int stage_op(const char *kernel, const uint32_t *ids, uint32_t count,
             const uint32_t *params, uint32_t gx, uint32_t gy, uint32_t gz,
             uint32_t width);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);
double stage_warm_residency(void);

double stage_gpu_seconds(void);
double stage_phase_seconds(uint32_t i);
typedef void (*stage_sample_fn)(const char *kernel, double seconds);
void stage_profile_observer(stage_sample_fn observer);
int stage_profile_dispatches(uint32_t mode);
void stage_profile_filter(const char *csv);
void stage_profile_skip(const char *csv);
int stage_profiling(void);
uint32_t stage_stamp_count(void);
uint32_t stage_stamp_op(uint32_t k);
double stage_stamp_seconds(uint32_t k);
const char *stage_stamp_kernel(uint32_t k);
const char *stage_op_kernel(uint32_t i);

double stage_run_mask_then(uint32_t begin, uint32_t end, const uint8_t *barrier,
                           int (*ready)(void *), void *context);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
double stage_run_range(uint32_t begin, uint32_t end);
double stage_run(void);

// Direct saved-graph execution without copying or truncating the live op array.
double stage_run_saved(uint32_t saved_index, const uint8_t *barrier);
int stage_encode_saved_slot(uint32_t slot, uint32_t saved_index,
                            const uint8_t *barrier);

// Several saved graphs as one submission. barrier covers all their ops in
// order. The live op list must be empty.
double stage_run_saved_list(const uint32_t *saved, uint32_t graphs,
                            const uint8_t *barrier, int (*ready)(void *),
                            void *context);
int stage_encode_saved_list(uint32_t slot, const uint32_t *saved,
                            uint32_t graphs, const uint8_t *barrier);

int stage_encode_slot(uint32_t slot, uint32_t begin, uint32_t end,
                      const uint8_t *barrier);
// While on, a slot encoded from now starts after everything committed before it, so
// one may be committed while the other, which it depends on, still runs.
void stage_order_slots(int on);
void stage_discard_slot(uint32_t slot);
int stage_commit_slot(uint32_t slot);
double stage_wait_slot(uint32_t slot);
int stage_slots_busy(void);

uint32_t stage_op_count(void);
int stage_save_range(uint32_t begin, uint32_t end);
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end);
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value);
int stage_replay_saved(uint32_t index);
void stage_truncate_ops(uint32_t count);
uint64_t stage_constant_slots(int live);

#endif
