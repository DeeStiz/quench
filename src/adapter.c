// Architecture detection and qd_engine adapter dispatch. See adapter.h.
#include "adapter.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

const char *qd_arch_name(qd_arch arch) {
  switch (arch) {
  case QD_ARCH_QWEN4:
    return "qwen4";
  case QD_ARCH_INKLING2:
    return "inkling2_loop";
  case QD_ARCH_NEMOTRON_H:
    return "nemotron_h";
  case QD_ARCH_GEMMA4:
    return "gemma4";
  case QD_ARCH_QWEN35:
    return "qwen3_5";
  default:
    return "unknown";
  }
}

qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    fail(error, error_size, "cannot read %s: %s", path,
         root ? "not an object" : je.text);
    return QD_ARCH_UNKNOWN;
  }
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  json_t *tc = json_object_get(root, "text_config");
  const char *tmt =
      json_is_object(tc) ? json_string_value(json_object_get(tc, "model_type"))
                         : NULL;
  qd_arch arch = QD_ARCH_UNKNOWN;
  if ((mt && !strcmp(mt, "inkling2_loop")) ||
      (tmt && !strcmp(tmt, "inkling2_loop_text"))) {
    arch = QD_ARCH_INKLING2;
  } else if (mt && !strcmp(mt, "nemotron_h")) {
    arch = QD_ARCH_NEMOTRON_H;
  } else if ((mt && (!strcmp(mt, "qwen3_5") || !strcmp(mt, "qwen3_5_text"))) ||
             (tmt && !strcmp(tmt, "qwen3_5_text"))) {
    arch = QD_ARCH_QWEN35;
  } else if ((mt && !strcmp(mt, "gemma4_unified") && tmt &&
              !strcmp(tmt, "gemma4_unified_text")) ||
             (mt && !strcmp(mt, "gemma4") && tmt &&
              !strcmp(tmt, "gemma4_text")) ||
             (mt && !strcmp(mt, "gemma4_text") && !tmt)) {
    arch = QD_ARCH_GEMMA4;
  } else if ((mt && !strncmp(mt, "qwen4", 5)) ||
             (tmt && !strncmp(tmt, "qwen4", 5)) ||
             (json_is_object(tc) && json_object_get(tc, "ple_layer_ids"))) {
    arch = QD_ARCH_QWEN4;
  } else {
    fail(error, error_size, "%s: unsupported model_type '%s'", path,
         mt ? mt : (tmt ? tmt : ""));
  }
  json_decref(root);
  return arch;
}

const char *qd_model_dir(const char *arg, char *out, size_t size) {
  struct stat st;
  if (strchr(arg, '/') || (stat(arg, &st) == 0 && S_ISDIR(st.st_mode))) {
    snprintf(out, size, "%s", arg);
    return out;
  }
  const char *base = getenv("QUENCH_MODELS");
  if (base && base[0])
    snprintf(out, size, "%s/%s", base, arg);
  else
    snprintf(out, size, "%s/.quench/models/%s",
             getenv("HOME") ? getenv("HOME") : "", arg);
  return out;
}

static const qd_adapter_ops *ops_for(qd_arch arch) {
  if (arch == QD_ARCH_QWEN4)
    return &qd_qwen4_adapter_ops;
  if (arch == QD_ARCH_INKLING2)
    return &qd_inkling2_adapter_ops;
  if (arch == QD_ARCH_NEMOTRON_H)
    return &qd_nemotron_h_adapter_ops;
  if (arch == QD_ARCH_QWEN35)
    return &qd_qwen35_adapter_ops;
  if (arch == QD_ARCH_GEMMA4)
    return &qd_gemma4_adapter_ops;
  return NULL;
}

uint32_t qd_capabilities(qd_arch arch) {
  const qd_adapter_ops *ops = ops_for(arch);
  return ops ? ops->capabilities : 0;
}

static const qd_adapter_ops *adapter_for(const char *directory, char *error,
                                        size_t error_size) {
  return ops_for(qd_detect_arch(directory, error, error_size));
}

qd_engine *qd_engine_open_in_session(qd_stage_session *s, const char *directory,
                                     const qd_engine_options *options,
                                     char *error, size_t error_size) {
  if (!s || s != qd_stage_session_current()) {
    fail(error, error_size, "no open stage session");
    return NULL;
  }
  const qd_adapter_ops *ops = adapter_for(directory, error, error_size);
  if (!ops)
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
  if (!ops)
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
