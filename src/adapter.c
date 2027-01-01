// Architecture detection and qd_engine adapter dispatch. See adapter.h.
#include "adapter.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qd_engine {
  const qd_adapter_ops *ops;
  qd_adapter *impl;
  char error[512];
};

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// The engines of families that don't run on the shared decoder. A family
// without either is recognised, but opening it reports that this build has no
// engine for it. tests/manifest_lint_test.py checks that every family has one.
static const qd_adapter_ops *const k_adapters[QD_ARCH_COUNT] = {
    [QD_ARCH_QWEN4] = &qd_qwen4_adapter_ops,
    [QD_ARCH_INKLING2] = &qd_inkling2_adapter_ops,
    [QD_ARCH_NEMOTRON_H] = &qd_nemotron_h_adapter_ops,
    [QD_ARCH_QWEN35] = &qd_qwen35_adapter_ops,
    [QD_ARCH_GEMMA4] = &qd_gemma4_adapter_ops,
    // Converted checkpoints (tools/nemochonk_convert.py), oQ4e files and GGUF.
    [QD_ARCH_MISTRAL5] = &qd_mistral5_adapter_ops,
    // Official fractional_q4 INT4 and MLX affine checkpoints (text, BF16 KV).
    [QD_ARCH_MUSE_GLIMMER] = &qd_muse_glimmer_adapter_ops,
    [QD_ARCH_LFM3] = &qd_lfm3_adapter_ops,
    [QD_ARCH_QWEN4_EXP] = &qd_qwen4_exp_adapter_ops,
    [QD_ARCH_DORY2] = &qd_dory2_adapter_ops,
};

const qd_adapter_ops *qd_adapter_for_arch(qd_arch arch) {
  const qd_model_family *f = qd_family(arch);
  if (!f)
    return NULL;
  return f->engine == QD_ENGINE_DECODER ? &qd_decoder_adapter_ops : k_adapters[arch];
}

static const qd_adapter_ops *adapter_for(const char *directory, char *error,
                                        size_t error_size) {
  qd_arch arch = qd_detect_arch(directory, error, error_size);
  if (arch == QD_ARCH_UNKNOWN)
    return NULL;
  const qd_adapter_ops *ops = qd_adapter_for_arch(arch);
  if (!ops)
    fail(error, error_size, "%s: this build has no %s engine", directory,
         qd_family(arch)->display_name);
  return ops;
}

// Options that the model cannot take: a capacity past its positions, experts on
// the SSD, or saved conversations.
static int refused(const char *directory, const qd_engine_options *o, char *error,
                      size_t error_size) {
  char ignored[256];
  qd_arch arch = qd_detect_arch(directory, ignored, sizeof ignored);
  uint32_t limit = qd_model_positions(directory);
  if (o && o->expert_bytes && !(qd_capabilities(arch) & QD_CAP_SSD_EXPERTS)) {
    fail(error, error_size, "%s keeps all its weights in memory", qd_family(arch)->display_name);
    return 1;
  }
  if (o && o->save_chats && arch != QD_ARCH_MUSE_GLIMMER) {
    fail(error, error_size, "%s cannot save conversations", qd_family(arch)->display_name);
    return 1;
  }
  if (!o || o->capacity <= limit)
    return 0;
  fail(error, error_size, "capacity %u exceeds %u positions", o->capacity, limit);
  return 1;
}

qd_engine *qd_engine_open_in_session(qd_stage_session *s, const char *directory,
                                     const qd_engine_options *options,
                                     char *error, size_t error_size) {
  if (!s || s != qd_stage_session_current()) {
    fail(error, error_size, "no open stage session");
    return NULL;
  }
  const qd_adapter_ops *ops = adapter_for(directory, error, error_size);
  if (!ops || refused(directory, options, error, error_size))
    return NULL;
  if (!ops->open_in_session) {
    fail(error, error_size, "%s cannot share a stage session", ops->name);
    return NULL;
  }
  qd_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->ops = ops;
  e->impl = ops->open_in_session(s, directory, options, error, error_size);
  if (!e->impl) {
    free(e);
    return NULL;
  }
  return e;
}

qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size) {
  if (qd_stage_session_current()) {
    fail(error, error_size,
         "a stage session is open in this process; open engines on it with "
         "qd_engine_open_in_session");
    return NULL;
  }
  const qd_adapter_ops *ops = adapter_for(directory, error, error_size);
  if (!ops || refused(directory, options, error, error_size))
    return NULL;

  qd_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->ops = ops;
  e->impl = ops->open(directory, metallib, options, error, error_size);
  if (!e->impl) {
    free(e);
    return NULL;
  }
  return e;
}

int qd_engine_generate(qd_engine *e, const uint32_t *ids, uint32_t count,
                       uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  return e->ops->generate(e->impl, ids, count, tokens, out, r);
}

int qd_engine_stream(qd_engine *e, const qd_engine_request *q,
                     qd_engine_result *r) {
  return e->ops->stream(e->impl, q, r);
}

uint32_t qd_engine_capacity(const qd_engine *e) {
  return e->ops->capacity(e->impl);
}

double qd_engine_warm(qd_engine *e) {
  return e && e->impl ? e->ops->warm(e->impl) : -1.0;
}

uint32_t qd_engine_shed_parked(qd_engine *e, int level, uint64_t *freed) {
  if (freed)
    *freed = 0;
  return e && e->impl && e->ops->shed_parked ? e->ops->shed_parked(e->impl, level, freed)
                                             : 0;
}

const char *qd_engine_error(const qd_engine *e) {
  return e && e->impl ? e->ops->error(e->impl) : "no engine";
}

const char *qd_engine_arch(const qd_engine *e) {
  return e && e->ops ? e->ops->name : "unknown";
}

const char *qd_engine_draft_mode(const qd_engine *e) {
  return e && e->impl && e->ops->draft_mode ? e->ops->draft_mode(e->impl)
                                            : "none";
}

const char *qd_engine_prefill(const qd_engine *e) {
  return e && e->impl && e->ops->prefill ? e->ops->prefill(e->impl) : "bf16";
}

static int unsupported(qd_engine *e, const char *what) {
  if (e)
    snprintf(e->error, sizeof e->error, "%s: %s is not supported",
             e->ops ? e->ops->name : "engine", what);
  return -1;
}

int qd_engine_set_head(qd_engine *e, const qd_head_restriction *h) {
  if (!e || !e->impl || !e->ops->set_head)
    return unsupported(e, "output head restriction");
  return e->ops->set_head(e->impl, h);
}

int qd_engine_set_taps(qd_engine *e, const uint32_t *layers, uint32_t count) {
  if (!e || !e->impl || !e->ops->set_taps)
    return unsupported(e, "hidden taps");
  return e->ops->set_taps(e->impl, layers, count);
}

const uint16_t *qd_engine_tap(const qd_engine *e, uint32_t i, uint32_t *rows,
                              uint32_t *width) {
  return e && e->impl && e->ops->tap ? e->ops->tap(e->impl, i, rows, width)
                                     : NULL;
}

const uint16_t *qd_engine_logits(const qd_engine *e, uint32_t *count) {
  return e && e->impl && e->ops->logits ? e->ops->logits(e->impl, count) : NULL;
}

uint32_t qd_engine_logical_layers(const qd_engine *e) {
  return e && e->impl && e->ops->logical_layers
             ? e->ops->logical_layers(e->impl)
             : 0;
}

void qd_engine_close(qd_engine *e) {
  if (!e)
    return;
  if (e->impl)
    e->ops->close(e->impl);
  free(e);
}
