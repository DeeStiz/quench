// Plan an optional early close of a reasoning message. The effort still
// belongs to the prompt, and the output limit to the whole completion.
#ifndef QUENCH_CHAT_BUDGET_H
#define QUENCH_CHAT_BUDGET_H

#include <jansson.h>
#include <stdint.h>

// Qwen4 only. Zero preserves the existing reasoning policy.
uint32_t qc_step_budget(const json_t *messages, const json_t *tools,
                        const char **step);
uint32_t qc_auto_budget(const json_t *messages, const json_t *tools);

typedef struct {
  int supported;
  int messages_api; // clients may send a budget without knowing the model
  int adaptive, steps; // server defaults
  int explicit_effort, thinking;
  uint32_t default_limit; // soft target only if the client omitted all thinking controls
} qc_budget_options;

typedef struct {
  uint32_t limit; // reasoning IDs, or 0 for no additional limit
  const char *step;
  int report;
} qc_budget;

// The optional reasoning_budget value overrides the server defaults.
// Returns a request error or NULL. The plan borrows no request storage.
const char *qc_plan_budget(qc_budget_options options, const json_t *value,
                           const json_t *messages, const json_t *tools, qc_budget *out);

// Whether to include a file-selection reminder when rendering this request.
int qc_guide_navigation(qc_budget_options options, const qc_budget *budget,
                        const json_t *body);

#endif
