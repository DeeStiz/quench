// Architecture adapter boundary (Phase 2): auto-detects model architecture
// from config.json and dispatches engine lifecycle/generation calls to the
// matching adapter on top of the shared Metal 4
// runtime, hazard barrier planner, and safetensors loader.
#ifndef QUENCH_ADAPTER_H
#define QUENCH_ADAPTER_H

#include "engine.h"
#include "stage_session.h"

#include <stddef.h>
#include <stdint.h>

typedef enum {
  QD_ARCH_UNKNOWN = 0,
  QD_ARCH_QWEN4 = 1,
  QD_ARCH_INKLING2 = 2,
  QD_ARCH_NEMOTRON_H = 3,
  QD_ARCH_QWEN35 = 4,
  QD_ARCH_GEMMA4 = 5,
} qd_arch;

// Inspect <directory>/config.json and return the detected architecture, or
// QD_ARCH_UNKNOWN with a diagnostic in error.
qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size);
const char *qd_arch_name(qd_arch arch);

typedef struct qd_adapter qd_adapter;

// Output head restriction for greedy decoding (adapters that implement
// set_head). Ranges are inclusive. With allow ranges only those IDs are
// scored (an adapter may skip computing the rest); block ranges are never
// chosen. A zero-initialized restriction, or NULL, restores the full head.
typedef struct {
  uint32_t first, last;
} qd_id_range;
typedef struct {
  const qd_id_range *allow;
  uint32_t allow_count;
  const qd_id_range *block;
  uint32_t block_count;
} qd_head_restriction;

// Static adapter support. Configured modes and loaded weights are separate.
enum {
  QD_CAP_CHAT = 1u, QD_CAP_SAMPLING = 2u, QD_CAP_REUSE = 4u, QD_CAP_PARK = 8u,
  QD_CAP_NVFP4 = 16u, QD_CAP_COPIES = 32u, QD_CAP_MTP = 64u, QD_CAP_DFLASH = 128u,
  QD_CAP_DSPARK = 256u, QD_CAP_IMAGE = 512u, QD_CAP_AUDIO = 1024u,
  QD_CAP_VIDEO = 2048u, QD_CAP_TOOLS = 4096u
};
uint32_t qd_capabilities(qd_arch arch);

typedef struct {
  qd_arch arch;
  uint32_t capabilities;
  const char *name;
  qd_adapter *(*open)(const char *directory, const char *metallib,
                      const qd_engine_options *options, char *error,
                      size_t error_size);
  void (*close)(qd_adapter *a);
  int (*generate)(qd_adapter *a, const uint32_t *ids, uint32_t count,
                  uint32_t tokens, uint32_t *out, qd_engine_result *r);
  int (*stream)(qd_adapter *a, const qd_engine_request *q,
                qd_engine_result *r);
  uint32_t (*capacity)(const qd_adapter *a);
  double (*warm)(qd_adapter *a);
  const char *(*error)(const qd_adapter *a);
  const char *(*draft_mode)(const qd_adapter *a);
  // Optional (NULL when unsupported).
  int (*set_head)(qd_adapter *a, const qd_head_restriction *h);
  int (*set_taps)(qd_adapter *a, const uint32_t *layers, uint32_t count);
  const uint16_t *(*tap)(const qd_adapter *a, uint32_t i, uint32_t *rows,
                         uint32_t *width);
  const uint16_t *(*logits)(const qd_adapter *a, uint32_t *count);
  uint32_t (*logical_layers)(const qd_adapter *a);
  // Open on a borrowed stage session (stage_session.h) instead of opening and
  // closing the stage device itself; close returns the session.
  qd_adapter *(*open_in_session)(qd_stage_session *s, const char *directory,
                                 const qd_engine_options *options, char *error,
                                 size_t error_size);
} qd_adapter_ops;

extern const qd_adapter_ops qd_qwen4_adapter_ops;
extern const qd_adapter_ops qd_inkling2_adapter_ops;
extern const qd_adapter_ops qd_nemotron_h_adapter_ops;
extern const qd_adapter_ops qd_qwen35_adapter_ops;
extern const qd_adapter_ops qd_gemma4_adapter_ops;

// An engine on a borrowed stage session (stage_session.h), for processes that
// host several GPU components on one stage device: the engine neither opens
// nor closes the device and follows the session's sharing contract. Only
// adapters with open_in_session support it (Qwen3.5). While a session is
// open, qd_engine_open refuses (it would reopen the shared device).
qd_engine *qd_engine_open_in_session(qd_stage_session *s, const char *directory,
                                     const qd_engine_options *options,
                                     char *error, size_t error_size);

// Adapter extensions on an open engine; each returns -1 (or NULL) with an
// error when the adapter does not support it.
//
// Restrict the greedy output head for the following requests (ACE stages:
// plan blocks the music codes, abc blocks IDs from <|endoftext|> up, music
// allows the codes plus the stop IDs).
int qd_engine_set_head(qd_engine *e, const qd_head_restriction *h);
// Copy the residual rows after each of these logical layers (the output of
// layer i, as DSpark/DFlash taps read hidden_states[i + 1]) on every forward
// from now on; count 0 turns taps off.
int qd_engine_set_taps(qd_engine *e, const uint32_t *layers, uint32_t count);
// Tap i of the last forward: rows x width BF16 values, valid until the next
// forward.
const uint16_t *qd_engine_tap(const qd_engine *e, uint32_t i, uint32_t *rows,
                              uint32_t *width);
// The last row's BF16 logits (count values; with allow ranges only the
// allowed entries are current), valid until the next forward.
const uint16_t *qd_engine_logits(const qd_engine *e, uint32_t *count);
// Logical layers (with a loop: visits), or 0 when unknown.
uint32_t qd_engine_logical_layers(const qd_engine *e);

#endif
