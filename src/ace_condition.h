// ACE-Music plan (the language model's <think> YAML) and the DiT text
// condition, as upstream acemusic/lm/contract.py (extract_cot,
// parse_cot_metadata, automatic_code_generation_budget, replace_cot_duration)
// and acemusic/lm/conditions.py (format_condition) at 7a47038. CPU only.
//
// The plan parser reads the YAML subset the planner writes: one block mapping
// of `key: value` lines, with plain scalars (continued on more-indented lines
// and folded as YAML does), and single- or double-quoted scalars on one line.
// Scalars resolve as PyYAML's SafeLoader does (YAML 1.1: null, booleans,
// decimal/octal/hex/binary/sexagesimal integers, floats with a dot, .inf and
// .nan); a value keeps Python's str() of what PyYAML would build. Block
// scalars, flow collections, anchors, aliases, tags, multi-line quoted
// scalars and nested mappings are refused ("unsupported plan YAML"), as is
// anything PyYAML would reject; the caller treats both as an unusable plan.
#ifndef QUENCH_ACE_CONDITION_H
#define QUENCH_ACE_CONDITION_H

#include <stdbool.h>
#include <stddef.h>

// The plan's metadata (parse_cot_metadata): each field NULL when absent,
// null, "" or "N/A"; otherwise Python's str() of the YAML value. caption is
// set only for a usable string caption (usable_caption); text_kind tells
// which fields were strings in YAML (bit per ACE_FIELD_*).
enum { ACE_FIELD_CAPTION, ACE_FIELD_BPM, ACE_FIELD_KEYSCALE, ACE_FIELD_TIMESIGNATURE,
       ACE_FIELD_DURATION, ACE_FIELD_LANGUAGE, ACE_FIELDS };
typedef struct {
  char *field[ACE_FIELDS];
  bool is_string[ACE_FIELDS], is_bool[ACE_FIELDS], is_nan[ACE_FIELDS];
} ace_plan_meta;

// The plan through its first "</think>" (extract_cot). *plan is malloc'ed;
// complete is false (and *plan the whole text) when there is no marker.
int ace_extract_plan(const char *text, char **plan, bool *complete);
// 0, or -1 with a message (invalid or unsupported YAML, not a mapping).
int ace_parse_plan(const char *plan, ace_plan_meta *meta, char *error, size_t size);
void ace_plan_meta_free(ace_plan_meta *meta);

// inferred_duration_seconds (units 1): the duration field as Python's
// float(); 0, or -1 when missing, boolean, not a number or not finite.
int ace_plan_duration(const ace_plan_meta *meta, double *seconds);
// The automatic duration (max(30, min(plan, ceiling))), capped at maximum:
// the length the DiT is told. -1 as ace_plan_duration.
int ace_condition_duration(const ace_plan_meta *meta, double maximum, unsigned configured_max,
                           double *seconds);
// replace_cot_duration (units 1): the plan with its duration value replaced
// by format(seconds, ".15g"), or the field added before </think>. malloc'ed;
// NULL for an unsupported plan.
char *ace_replace_plan_duration(const char *plan, double seconds);

// format_condition: the DiT caption and lyric texts. caption is the plan's
// usable caption or the user's; language is dit_language's result. NULL for
// out of memory.
char *ace_format_caption(const char *caption, const ace_plan_meta *meta, double duration_seconds);
char *ace_format_lyrics(const char *language, const char *lyrics);
// dit_language without the py3langid fallback: "zxx" when the lyrics have no
// words outside [section] tags, else the plan's first language code; NULL
// when upstream would identify the language from the lyrics (the caller
// supplies one).
const char *ace_dit_language(const ace_plan_meta *meta, const char *lyrics, char *out,
                             size_t size);

// Python str.strip() (Unicode whitespace), malloc'ed; NULL for out of memory.
char *ace_strip(const char *text);

#endif
