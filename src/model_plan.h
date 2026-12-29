// Memory planning: what a model needs on this Mac before it is opened.
// Pure C23 over config.json and safetensors headers (no Metal, no weights
// read). Each family's planner (src/plan_<family>.c) mirrors how its adapter
// allocates; tests/plan_gpu_test.py holds the plans to measured allocations.
#ifndef QUENCH_MODEL_PLAN_H
#define QUENCH_MODEL_PLAN_H

#include "hardware.h"
#include "kv_cache.h"
#include "model_family.h"

#include <stddef.h>
#include <stdint.h>

// Engine settings to plan for. Zero (or -1 where noted) means the default
// quench-server uses for the family (src/provider_policy.c).
// A requantised variant of a checkpoint (Mistral 5 NemoChonk only): routed
// experts and the other large matrices at the given effective bits per
// weight, scales included (0 keeps them as stored), and the vision encoder
// and MTP head dropped. All zero plans the checkpoint as stored.
typedef struct {
  double expert_bits, rest_bits;
  int no_vision, no_mtp;
} qd_plan_requant;

typedef struct {
  uint32_t capacity;      // positions held: prompt plus output
  uint32_t chunk;         // prefill rows per step
  int kv_nvfp4;           // -1 default (BF16), else qd_kv_mode (0 BF16, 1 NVFP4, 2 Q8, 3 K8V4)
  int mtp_depth;          // -1 family default, 0 off
  const char *dflash_dir; // DFlash2 draft checkpoint (Qwen4 or Muse Glimmer)
  int no_dspark;          // ignore Inkling's DSpark sidecar
  int plain;              // no drafts and one row per decode step (quench-generate --mtp 0)
  int prefill;            // qd_prefill (src/int8_prefill.h)
  // The Mac whose server defaults apply (Qwen4 with NVFP4 KV defaults to
  // 131,072 positions where tune_context allows; 8-bit prompt projections);
  // NULL for 65,536 and BF16.
  const qd_hardware *hardware;
  // Scratch for one request on a fresh engine: prompt IDs prefilled in chunks,
  // then tokens output IDs (0 for 1). With prompt 0, scratch is for whole
  // chunks and every decode step up to capacity (docs/memory-planning.md).
  uint32_t prompt, tokens;
  // Memory for the experts of a model that can read them from the SSD: 0 to keep
  // all in memory if that fits hardware, and otherwise give them what is left of
  // its comfortable share; QD_EXPERTS_ALL to keep all; or this many bytes.
  uint64_t expert_bytes;
  int nonauto; // retain hardware verification when optimizing a specific objective
  const char *metallib; // NULL selects the library beside the executable
  qd_plan_requant requant;
} qd_plan_options;

#define QD_EXPERTS_ALL UINT64_MAX
// "auto", "all" or a number of GiB for expert_bytes. 0, or -1.
int qd_expert_memory_parse(const char *s, uint64_t *out);

// Bytes as Metal counts them (MTLDevice.currentAllocatedSize): file-mapped
// weights count in full, and a copied tensor counts again.
typedef struct {
  qd_arch arch;
  uint32_t capacity, chunk, mtp_depth;
  uint8_t kv_nvfp4;
  char drafts[24];          // "mtp", "dflash2", "dspark", "copy" or "none"
  uint64_t weights;         // backbone weights, mapped and copied
  uint64_t weight_copies;   // part of weights the binder copies
  uint64_t weight_duplicates; // copied bytes that a mapped span's pages also cover
  uint64_t weight_buffers;  // Metal buffers the weights take (mappings and copies)
  uint64_t draft_weights;   // MTP head, DSpark or DFlash2 checkpoint
  uint64_t state;           // fixed caches, recurrent state, I/O buffers
  uint64_t kv;              // caches that grow with capacity
  uint64_t scratch;         // graph scratch at full chunk and capacity
  uint64_t media;           // buffers while a picture or sound is read, freed before the reply
  uint64_t experts;         // memory for experts when others stay on the SSD, else 0
  uint64_t expert_all;      // what all experts take, when experts is set
  uint64_t total;           // sum of the above, without expert_all
  uint64_t per_position;    // marginal bytes per position at this capacity
  uint64_t largest_buffer;  // largest single Metal allocation
  uint64_t disk_bytes;      // checkpoint shards on disk
  uint64_t host_bytes;      // memory-mapped outside Metal (Qwen4 PLE tables)
  uint32_t max_capacity;    // positions the engine allows for this model
  uint32_t model_positions; // the model's own maximum (max_position_embeddings); 0 unknown
} qd_memory_plan;

typedef struct qd_plan_context qd_plan_context;

// Whether arch has a registered memory planner in src/model_plan.c.
int qd_plan_has_arch(qd_arch arch);

// Reads config.json and every safetensors header in directory. NULL with a
// message for an unreadable checkpoint or a family without a planner;
// qd_detect_arch's message explains an unsupported family.
qd_plan_context *qd_plan_open(const char *directory, char *error, size_t size);
void qd_plan_close(qd_plan_context *c);
qd_arch qd_plan_arch(const qd_plan_context *c);

// Plans the engine with options (NULL for defaults). Returns 0, or -1 with
// a message for options the family rejects.
int qd_plan_eval(qd_plan_context *c, const qd_plan_options *options,
                 qd_memory_plan *plan, char *error, size_t size);

typedef enum { QD_FIT_YES = 0, QD_FIT_TIGHT = 1, QD_FIT_NO = 2 } qd_fit;

// The capacity quench-server gives a model when --capacity is omitted (the
// one copy of that rule): the family's policy default, or for a tuned family
// (Qwen4) with NVFP4 KV on a unified GPU where the verified family's measured
// defaults apply (qd_hardware_support's tuned) what tune_context allows
// for the safetensors sizes in directory plus dflash_dir (NULL or empty for
// none). A NULL hw, as for --no-autotune and --optimize memory, keeps the
// policy default. Reads file sizes only, so it also answers for a
// checkpoint the planner cannot open, and it does not stop at the model's
// position limit as a plan's own default does.
uint32_t qd_plan_default_capacity(qd_arch arch, const char *directory,
                                  const char *dflash_dir, int nvfp4,
                                  const qd_hardware *hw);

// How a plan fits Metal's working set, which already leaves a quarter to a
// third of memory to macOS: YES within seven eighths of it, TIGHT in the
// last eighth (little room for other GPU work such as the image lane), NO
// past it or past the largest buffer Metal allows. The memory verdict does
// not cover the GPU's capabilities (qd_hardware_support). With experts on the
// SSD, YES also needs memory for half of them, so that most replies find theirs.
// QD_FIT_NO also when graph scratch passes the engines' limit (6 GiB).
qd_fit qd_plan_fit(const qd_memory_plan *plan, const qd_hardware *hw);
uint64_t qd_plan_scratch_limit(void);
const char *qd_fit_name(qd_fit fit);

// The context to suggest for a model on this machine, given the longest that
// fits with room to spare and at all: what reads in reasonable time
// (qd_provider_policy.long_context) or less memory allows. 0 when none fits.
uint32_t qd_plan_recommended(qd_arch arch, uint32_t fits, uint32_t tight, const qd_hardware *hw);

// The positions the engine allows for this model, and in *model (when not NULL)
// the model's own maximum, 0 when its configuration has none. An adapter can
// stop earlier for a rarer reason (a Qwen3.5 loop's initial state), which only
// a plan's max_capacity reports.
uint32_t qd_plan_position_limit(const qd_plan_context *c, uint32_t *model);

// 1 with a message when capacity is past those positions; it names the model's
// maximum and the engine's.
int qd_plan_past_limit(const qd_plan_context *c, uint32_t capacity, char *error, size_t size);

// The largest capacity (a multiple of 1,024, at most the engine's limit)
// whose plan fits at least as well as want, or 0 when none does. Experts go to
// the SSD only for a model that no context fits with all of them in memory.
uint32_t qd_plan_max_capacity(qd_plan_context *c, const qd_plan_options *options,
                              const qd_hardware *hw, qd_fit want);

#endif
