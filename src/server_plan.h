// quench-server's memory admission: the plan for one LLM as the server would
// open it, and the decision to load it, warn or refuse. Pure C23 over the
// memory planner (model_plan.h); no Metal and no server state, so the
// portable suite tests it (tests/server_plan_test.c, tests/server_plan_test.py).
#ifndef QUENCH_SERVER_PLAN_H
#define QUENCH_SERVER_PLAN_H

#include "hardware.h"
#include "model_plan.h"

#include <jansson.h>
#include <stddef.h>
#include <stdint.h>

// One registered LLM with the settings reopen() in server_main.c opens it
// with. Drafts follow the family's policy row, as in the server.
typedef struct {
  const char *name;       // model ID, for messages
  const char *directory;
  const char *dflash_dir; // NULL or empty: none
  qd_arch arch;
  uint32_t capacity;      // positions to open with; 0 takes qs_default_capacity
  int capacity_default;   // capacity is the server's default, not --capacity
  uint32_t chunk;         // --chunk, or 0; only tuned families take it
  int kv_nvfp4;           // the resolved KV format
  int prefill;            // qd_prefill (--prefill)
  uint64_t expert_bytes;  // --expert-memory, as in qd_plan_options
  uint32_t nemo_mtp;      // --nemo-mtp on a model whose MTP head was checked
  int no_dspark;
  int nonauto;
  const char *metallib;
  int no_tune;            // --no-autotune or --optimize memory
} qs_model;

// --capacity max, before qs_resolve_capacity turns it into a number, and the
// smallest capacity the server opens.
#define QS_CAPACITY_MAX UINT32_MAX
#define QS_CAPACITY_MIN 64u

// Checks m->capacity as the user gave it: a number, or QS_CAPACITY_MAX for the
// longest context that fits with room to spare (or, when none does, that fits
// at all). 0 with the positions in *capacity. -1 with a message naming the
// model's maximum and what fits this Mac; *capacity is then the most the engine
// allows for a number past it, or 0 when max has no answer. A number that is
// allowed but does not fit is left to qs_decide.
int qs_resolve_capacity(const qs_model *m, const qd_hardware *hw, uint32_t *capacity,
                        char *error, size_t size);

// A model's plan at the capacity the server opens it with.
typedef struct {
  int planned;            // 0: no plan (note says why); the server acts as before
  int explicit_capacity;  // --capacity named it
  uint32_t capacity;      // positions the server opens with
  qd_memory_plan plan;
  uint32_t max_fits;      // longest context with room to spare; 0 when none
  uint32_t max_tight;     // longest context that fits at all; 0 when none
  char name[256];
  char note[768];
} qs_model_plan;

// The capacity for a model registered without --capacity: exactly the value
// the server has always used (qd_plan_default_capacity). hw NULL when this
// machine could not be read.
uint32_t qs_default_capacity(const qs_model *m, const qd_hardware *hw);

// Plans m on hw. Reads config.json and safetensors headers only. A family
// without a planner, a checkpoint the planner or its adapter check refuses,
// settings the planner rejects and unknown hardware all leave planned 0.
void qs_plan_model(const qs_model *m, const qd_hardware *hw, qs_model_plan *out);

typedef enum { QS_LOAD = 0, QS_WARN = 1, QS_REFUSE = 2 } qs_action;

typedef struct {
  qs_action action;
  uint32_t capacity;  // positions to open with (never changed here)
  qd_fit fit;         // against the memory that is free
  uint64_t available; // the GPU working set less what other lanes hold
  uint64_t shortfall; // planned bytes past available; 0 when they fit
  char message[896];  // the warning or the error; empty for QS_LOAD
} qs_decision;

// The decision, with no I/O. resident is what the other lanes hold (0 at
// startup). A plan that fits loads. One that does not fit:
//   - is refused, at startup for an explicit --capacity and on every switch;
//   - loads with a warning under --allow-overcommit;
//   - loads with a warning at startup when the capacity is the default, which
//     stays the value the server has always used.
// An unplanned model loads, as before.
void qs_decide(const qs_model_plan *p, const qd_hardware *hw, uint64_t resident,
               int startup, int allow_overcommit, qs_decision *d);

// Bytes the lane coordinator should reserve/report for a model slot: the
// planner's total when planned, otherwise fallback_bytes (the safetensors
// estimate). Keeps unplanned models on the conservative fallback.
uint64_t qs_lane_bytes(const qs_model_plan *p, uint64_t fallback_bytes);

// One log line: total, weights, drafts, state, KV, scratch, the working set
// and the verdict.
void qs_plan_line(const qs_model_plan *p, const qd_hardware *hw, char *out, size_t size);

// /v1/models "quench.memory": planned and working-set bytes, the verdict and
// the longest contexts that fit. NULL for an unplanned model.
json_t *qs_memory_json(const qs_model_plan *p, const qd_hardware *hw);

// The whole plan and decision, for quench-server --plan.
json_t *qs_plan_json(const qs_model_plan *p, const qd_hardware *hw, const qs_decision *d);

#endif
