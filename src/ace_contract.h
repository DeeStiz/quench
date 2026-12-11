// ACE-Music language-model prompt, vocabulary, and generation contract.
#ifndef QUENCH_ACE_CONTRACT_H
#define QUENCH_ACE_CONTRACT_H
#include "tokenizer.h"

enum { ACE_MUSIC_CODES = 32768, ACE_MAX_SECONDS = 600, ACE_MIN_AUTO_SECONDS = 30,
       ACE_MAX_MUSIC_TOKENS = 15000, ACE_USER_PROMPT_CHARS = 4096 };
extern const char ace_system_prompt[];
extern const char ace_unconditional_user_prompt[];

// NUL-terminated UTF-8 inputs. Results are owned by the caller (free).
// NULL means invalid input or allocation failure; NULL system uses the default.
char *ace_prepare_user_prompt(const char *caption, const char *lyrics);
char *ace_build_chat_prompt(const char *user, const char *system);

typedef enum { ACE_PLAN, ACE_ABC, ACE_MUSIC } ace_stage;
typedef enum { ACE_LOW, ACE_HIGH, ACE_MAX } ace_reasoning;
typedef struct {
  uint32_t first, last, text_limit, vocab;
  uint32_t stops[2], stop_count, think_end;
} ace_vocab;

// Validates all 32768 music names plus the control markers. Pass the EOS ID
// from the tokenizer config (or -1 if absent). Stops sorted and deduplicated.
int ace_vocab_init(ace_vocab *out, const qt_tokenizer *tokenizer, int32_t eos);
bool ace_head_allows(const ace_vocab *v, ace_stage stage, uint32_t token);
bool ace_is_stop(const ace_vocab *v, ace_stage stage, uint32_t token);
// ABC's </abc> is a text boundary, not a single token. Detect it in decoded text.
const char *ace_stop_marker(ace_stage stage);
// Return raw DiT code, or -1 if not a music token.
int32_t ace_music_code(const ace_vocab *v, uint32_t token);
size_t ace_stages(ace_reasoning reasoning, ace_stage stages[3]);
uint32_t ace_stage_limit(ace_stage stage, uint32_t music_budget);
uint32_t ace_draft_cap(ace_stage stage, unsigned batch);

// Exact ceiling (25 tokens/s rounded down), no extra stop slot. Returns 0 or -1.
int ace_code_budget(double seconds, uint32_t configured_max, uint32_t *out);
// Receives a parsed numeric CoT duration, before conversion of checkpoint units.
// Budget comes from the ceiling, not from resolved_seconds.
int ace_automatic_budget(double cot_duration, unsigned units_per_second,
                         uint32_t configured_max, uint32_t *out, double *resolved_seconds);
#endif
