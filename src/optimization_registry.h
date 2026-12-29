// Candidate settings for bounded, same-checkpoint calibration.
#ifndef QUENCH_OPTIMIZATION_REGISTRY_H
#define QUENCH_OPTIMIZATION_REGISTRY_H

#include "hardware.h"
#include "int8_prefill.h"
#include "model_family.h"
#include "tuning.h"

typedef enum {
  QD_VERIFY_FAMILY, QD_VERIFY_ROWS_ONLY, QD_VERIFY_MATRIX, QD_VERIFY_ROWS_MTP
} qd_verify_route;

typedef struct {
  uint32_t chunk, copy_gram;
  qd_verify_route verifier; // QD_VERIFY_FAMILY keeps the existing route.
} qd_candidate;

#define QD_MAX_CANDIDATES 6

enum { QD_OPT_CHUNK = 1, QD_OPT_VERIFIED_COPIES = 2, QD_OPT_VERIFIER = 4 };

static inline unsigned qd_optimization_operations(qd_arch arch) {
  static const uint8_t operations[QD_ARCH_COUNT] = {
      [QD_ARCH_QWEN4] = QD_OPT_CHUNK | QD_OPT_VERIFIER,
      [QD_ARCH_INKLING2] = QD_OPT_CHUNK,
      [QD_ARCH_NEMOTRON_H] = QD_OPT_CHUNK | QD_OPT_VERIFIED_COPIES,
      [QD_ARCH_QWEN35] = QD_OPT_CHUNK | QD_OPT_VERIFIED_COPIES,
      [QD_ARCH_GEMMA4] = QD_OPT_CHUNK,
      [QD_ARCH_MISTRAL5] = QD_OPT_CHUNK | QD_OPT_VERIFIED_COPIES,
      [QD_ARCH_MUSE_GLIMMER] = QD_OPT_CHUNK,
      [QD_ARCH_LFM3] = QD_OPT_CHUNK,
      [QD_ARCH_QWEN3] = QD_OPT_CHUNK,
      [QD_ARCH_LLAMA] = QD_OPT_CHUNK,
      [QD_ARCH_GLM] = QD_OPT_CHUNK,
      [QD_ARCH_GPT_OSS] = QD_OPT_CHUNK,
      [QD_ARCH_MISTRAL4] = QD_OPT_CHUNK,
      [QD_ARCH_QWEN4_EXP] = QD_OPT_CHUNK,
      [QD_ARCH_DORY2] = QD_OPT_CHUNK,
  };
  return arch > QD_ARCH_UNKNOWN && arch < QD_ARCH_COUNT ? operations[arch] : 0;
}

static inline int qd_optimization_device(const qd_hardware *h) {
  return h && h->measured && !h->simulated && h->metal4 == QD_HW_YES &&
         h->os_major && h->max_threads >= QD_KERNEL_MAX_THREADS &&
         qd_hardware_runs_engine(h) > 0;
}

// The same mode constraint applies to the explicit verifier and the graph.
static inline int qd_rows_mtp_compatible(const qd_engine_options *e) {
  return !e->masked_attention && e->depth == 2 && e->batch_verify && !e->kv_cache_q4 &&
         !(e->dflash_dir && *e->dflash_dir);
}

static inline int qd_rows_mtp_settings(const qd_engine_options *e) {
  return qd_rows_mtp_compatible(e) && e->vocab_limit == 32768 && e->copy_gram == 8 &&
         (!e->copy_limit || e->copy_limit == QD_ENGINE_COPY_LIMIT) &&
         (e->prefill == QD_PREFILL_DEFAULT || e->prefill == QD_PREFILL_BF16);
}

// Enumerated routes are probe candidates. The caller checks the checkpoint
// contract and model memory plan, then qualifies a winner before using it.
static inline unsigned qd_tile_candidates(qd_arch arch, const qd_engine_options *e,
                                      const qd_hardware *h, tune_options tune,
                                      qd_candidate out[QD_MAX_CANDIDATES], int narrow) {
  out[0] = (qd_candidate){e->chunk, e->copy_gram, QD_VERIFY_FAMILY};
  unsigned operations = qd_optimization_operations(arch);
  if (!operations || tune.disabled || tune.policy != AUTO || !qd_optimization_device(h))
    return 1;

  unsigned count = 1;
  uint32_t smaller = 0;
  if (!tune.chunk_set && (operations & QD_OPT_CHUNK) && e->chunk <= 2048) {
    if (narrow && e->chunk > 4)
      smaller = 4;
    else if (e->chunk >= 1024)
      smaller = e->chunk / 2;
  }
  if (smaller)
    out[count++] = (qd_candidate){smaller, e->copy_gram, QD_VERIFY_FAMILY};

  // These copy-only paths document greedy and seeded parity with plain
  // decoding. Keep the current default or try turning it off on BF16 KV.
  if ((operations & QD_OPT_VERIFIED_COPIES) && !tune.copy_set && e->batch_verify &&
      e->copy_gram && !e->copy_limit && !e->depth && !e->kv_cache_q4 && !e->dflash_dir) {
    out[count++] = (qd_candidate){e->chunk, 0, QD_VERIFY_FAMILY};
    if (smaller)
      out[count++] = (qd_candidate){smaller, 0, QD_VERIFY_FAMILY};
  }

  if (operations & QD_OPT_VERIFIER) {
    const char *override = getenv("QUENCH_QWEN4_VERIFY");
    if (qd_rows_mtp_compatible(e) && !(override && *override)) {
      out[count++] = (qd_candidate){e->chunk, e->copy_gram, QD_VERIFY_ROWS_ONLY};
      if (smaller)
        out[count++] = (qd_candidate){smaller, e->copy_gram, QD_VERIFY_ROWS_ONLY};
      if (qd_rows_mtp_settings(e)) {
        out[count++] = (qd_candidate){e->chunk, e->copy_gram, QD_VERIFY_ROWS_MTP};
        if (smaller)
          out[count++] = (qd_candidate){smaller, e->copy_gram, QD_VERIFY_ROWS_MTP};
      }
    }
  }
  return count;
}

static inline unsigned qd_candidates(qd_arch arch, const qd_engine_options *e,
                                      const qd_hardware *h, tune_options tune,
                                      qd_candidate out[QD_MAX_CANDIDATES]) {
  return qd_tile_candidates(arch, e, h, tune, out, 0);
}

static inline void qd_apply_candidate(qd_arch arch, qd_engine_options *e,
                                      qd_candidate candidate) {
  e->chunk = candidate.chunk;
  if ((qd_optimization_operations(arch) & QD_OPT_VERIFIED_COPIES) &&
      e->copy_gram && !candidate.copy_gram) {
    e->copy_gram = 0;
    e->batch_verify = 0;
  }
}

#endif
