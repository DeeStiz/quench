// What a client can ask of a model's thinking. One table (src/chat_thinking.c)
// decides how a request's effort is read (qc_effort_for) and what the model
// lists report, so the two can't differ.
#ifndef QUENCH_CHAT_THINKING_H
#define QUENCH_CHAT_THINKING_H

#include "chat.h"
#include "model_family.h"

typedef struct {
  uint8_t levels;    // 1u << QC_EFFORT_* for each one with a prompt of its own
  uint8_t standard;  // the QC_EFFORT_* of a request that asks for none
  const char *top;   // another name for xhigh, as the model's own format has it
} qc_thinking;

typedef enum {
  QC_THINKS_NEVER,  // whatever is asked
  QC_THINKS_ALWAYS, // with nothing to set
  QC_THINKS_SWITCH, // on or off
  QC_THINKS_LEVELS  // more than one level; off too if QC_EFFORT_OFF is one
} qc_thinking_kind;

// Return -1 without changing the default if the exact level is unavailable.
int qc_set_default_effort(qc_thinking *k, const char *effort);
qc_thinking_kind qc_thinking_kind_of(const qc_thinking *k);
// "never", "always", "switch" or "levels".
const char *qc_thinking_name(const qc_thinking *k);
// Quench's own object, the same four fields for every chat model: kind (the
// name above), efforts (highest first), default (an effort, or null without a
// choice) and can_disable.
json_t *qc_thinking_quench(const qc_thinking *k);
// OpenRouter's "reasoning" object: mandatory, default_enabled,
// supported_efforts (highest first) and default_effort. NULL for a model that
// never thinks. A switch has two efforts, high and none.
json_t *qc_thinking_json(const qc_thinking *k);

// The options of an open tokenizer's model, or of a chat family's checkpoint
// in a directory. The second opens the tokenizer only when the family's
// thinking depends on the checkpoint's files. -1 with the reason in error.
int qc_thinking_for(const qt_tokenizer *t, qc_thinking *out, char *error, size_t size);
int qc_thinking_in(const char *directory, qd_arch family, qc_thinking *out, char *error,
                   size_t size);
// 1 when the table has a row for the family.
int qc_thinking_known(qd_arch family);

#endif
