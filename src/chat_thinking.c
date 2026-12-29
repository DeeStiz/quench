#include "chat_thinking.h"
#include "chat_internal.h"

#include <string.h>
#include <strings.h>

enum {
  OFF = 1u << QC_EFFORT_OFF,
  MINIMAL = 1u << QC_EFFORT_MINIMAL,
  LOW = 1u << QC_EFFORT_LOW,
  MEDIUM = 1u << QC_EFFORT_MEDIUM,
  HIGH = 1u << QC_EFFORT_HIGH,
  XHIGH = 1u << QC_EFFORT_XHIGH,
  ON = HIGH // the one level of a model that only thinks or doesn't
};

// The first row that fits counts, so a family's special templates come before
// its usual one. tests/thinking_options_test.py renders every row's prompts.
static const struct {
  qd_arch family;
  uint32_t quirk;     // QD_TOK_* that the checkpoint must have; 0 for any
  uint8_t by_file;    // the checkpoint's template or tekken.json has the last word
  qc_thinking options;
} k_rows[] = {
    {QD_ARCH_QWEN4, 0, 0, {OFF | LOW | HIGH | XHIGH, QC_EFFORT_HIGH, NULL}},
    // Off is a hint here: the prompt says level 0, and the model may still think.
    {QD_ARCH_INKLING2, 0, 0,
     {OFF | MINIMAL | LOW | MEDIUM | HIGH | XHIGH, QC_EFFORT_HIGH, NULL}},
    {QD_ARCH_NEMOTRON_H, 0, 0, {OFF | ON, QC_EFFORT_HIGH, NULL}},
    // Medium is the template's plain prompt, without a word about effort.
    {QD_ARCH_QWEN35, QD_TOK_QWEN3_NEXT, 1, {0}},
    {QD_ARCH_QWEN35, QD_TOK_QWEN38_TEMPLATE, 0,
     {OFF | LOW | MEDIUM | XHIGH, QC_EFFORT_XHIGH, NULL}},
    {QD_ARCH_QWEN35, QD_TOK_DUST, 0, {0, QC_EFFORT_OFF, NULL}},
    // The releases of Qwen3.5 differ in what their templates do when not told.
    {QD_ARCH_QWEN35, QD_TOK_QWEN35_THINKS, 0, {OFF | ON, QC_EFFORT_HIGH, NULL}},
    {QD_ARCH_QWEN35, 0, 0, {OFF | ON, QC_EFFORT_OFF, NULL}},
    {QD_ARCH_GEMMA4, 0, 0, {OFF | ON, QC_EFFORT_OFF, NULL}},
    {QD_ARCH_MISTRAL5, 0, 1, {LOW | HIGH | XHIGH, QC_EFFORT_HIGH, "max"}},
    {QD_ARCH_MUSE_GLIMMER, 0, 0, {LOW | MEDIUM | HIGH | XHIGH, QC_EFFORT_XHIGH, NULL}},
    {QD_ARCH_LFM3, 0, 0, {OFF | ON, QC_EFFORT_HIGH, NULL}},
    {QD_ARCH_QWEN3, 0, 1, {0}},
    {QD_ARCH_LLAMA, 0, 1, {0}},
    {QD_ARCH_GLM, 0, 1, {0}},
    {QD_ARCH_GPT_OSS, 0, 0, {LOW | MEDIUM | HIGH, QC_EFFORT_MEDIUM, NULL}},
    {QD_ARCH_MISTRAL4, 0, 1, {OFF | ON, QC_EFFORT_OFF, NULL}},
    {QD_ARCH_QWEN4_EXP, 0, 0, {OFF | LOW | HIGH | XHIGH, QC_EFFORT_HIGH, NULL}},
    {QD_ARCH_DORY2, 0, 0, {OFF | ON, QC_EFFORT_HIGH, NULL}},
};
enum { ROWS = sizeof k_rows / sizeof *k_rows };

static int row_of(int family, uint32_t quirks) {
  for (int i = 0; i < ROWS; ++i)
    if ((int)k_rows[i].family == family && (quirks & k_rows[i].quirk) == k_rows[i].quirk)
      return i;
  return -1;
}

int qc_thinking_known(qd_arch family) { return row_of(family, 0) >= 0; }

static int no_row(char *error, size_t size) {
  return qc_fail(error, size, "this tokenizer has no known chat format (its config.json "
                              "names no supported model family)");
}

int qc_thinking_for(const qt_tokenizer *t, qc_thinking *out, char *error, size_t size) {
  int row = t ? row_of(qt_format(t), qt_quirks(t)) : -1;
  if (row < 0)
    return no_row(error, size);
  *out = k_rows[row].options;
  if (!k_rows[row].by_file)
    return 0;
  if (qt_format(t) == QT_FORMAT_MISTRAL5 || qt_format(t) == QD_ARCH_MISTRAL4) {
    // An older tekken.json has no settings, and then the prompt can't name one.
    if (!qt_tekken_accepts_effort(t, "none"))
      out->levels &= (uint8_t)~OFF;
    if (!qt_tekken_accepts_effort(t, "low"))
      out->levels &= (uint8_t)~LOW;
    if (!qt_tekken_accepts_effort(t, "max"))
      out->levels &= (uint8_t)~XHIGH;
    if (out->standard == QC_EFFORT_OFF && !(out->levels & OFF))
      out->standard = QC_EFFORT_HIGH;
    return 0;
  }
  bool thinks, can_stop;
  if (qc_decoder_thinking(t, &thinks, &can_stop, error, size))
    return -1;
  *out = (qc_thinking){(uint8_t)((thinks ? ON : 0) | (can_stop ? OFF : 0)),
                       thinks ? QC_EFFORT_HIGH : QC_EFFORT_OFF, NULL};
  return 0;
}

int qc_thinking_in(const char *directory, qd_arch family, qc_thinking *out, char *error,
                   size_t size) {
  int row = row_of(family, qt_quirks_in(directory, family));
  if (row < 0)
    return no_row(error, size);
  *out = k_rows[row].options;
  if (!k_rows[row].by_file)
    return 0;
  qt_tokenizer *t = qt_open(directory, error, size);
  int status = t ? qc_thinking_for(t, out, error, size) : -1;
  qt_free(t);
  return status;
}

qc_thinking_kind qc_thinking_kind_of(const qc_thinking *k) {
  uint8_t on = k->levels & (uint8_t)~OFF;
  return !on              ? QC_THINKS_NEVER
         : on & (on - 1u) ? QC_THINKS_LEVELS
         : k->levels & OFF ? QC_THINKS_SWITCH
                           : QC_THINKS_ALWAYS;
}

const char *qc_thinking_name(const qc_thinking *k) {
  static const char *const names[] = {"never", "always", "switch", "levels"};
  return names[qc_thinking_kind_of(k)];
}

static const struct {
  const char *name;
  int level;
} k_names[] = {{"none", QC_EFFORT_OFF},      {"minimal", QC_EFFORT_MINIMAL},
               {"low", QC_EFFORT_LOW},       {"medium", QC_EFFORT_MEDIUM},
               {"high", QC_EFFORT_HIGH},     {"xhigh", QC_EFFORT_XHIGH},
               {"max", QC_EFFORT_XHIGH},     {"off", QC_EFFORT_OFF}};

static int effort_level(const char *effort) {
  for (size_t i = 0; effort && i < sizeof k_names / sizeof *k_names; ++i)
    if (!strcasecmp(effort, k_names[i].name))
      return k_names[i].level;
  return -1;
}

int qc_set_default_effort(qc_thinking *k, const char *effort) {
  int level = effort_level(effort);
  if (level < 0 || !(k->levels & (1u << level)))
    return -1;
  k->standard = level;
  return 0;
}

static const char *name_of(const qc_thinking *k, int level) {
  return level == QC_EFFORT_XHIGH && k->top ? k->top : k_names[level].name;
}

static bool has_choice(const qc_thinking *k) {
  qc_thinking_kind kind = qc_thinking_kind_of(k);
  return kind == QC_THINKS_SWITCH || kind == QC_THINKS_LEVELS;
}

// The efforts that differ, the highest first; none without a choice.
static json_t *efforts_of(const qc_thinking *k) {
  json_t *efforts = json_array();
  for (int level = QC_EFFORT_XHIGH; has_choice(k) && level >= 0; --level)
    if (k->levels & 1u << level)
      json_array_append_new(efforts, json_string(name_of(k, level)));
  return efforts;
}

json_t *qc_thinking_quench(const qc_thinking *k) {
  return json_pack("{s:s,s:o,s:s?,s:b}", "kind", qc_thinking_name(k), "efforts", efforts_of(k),
                   "default", has_choice(k) ? name_of(k, k->standard) : NULL, "can_disable",
                   has_choice(k) && k->levels & OFF);
}

json_t *qc_thinking_json(const qc_thinking *k) {
  if (qc_thinking_kind_of(k) == QC_THINKS_NEVER)
    return NULL;
  // Without a choice the list is empty, not missing: OpenCode makes up low,
  // medium and high for a model that doesn't say.
  json_t *out = json_pack("{s:b,s:b,s:o}", "mandatory", !(k->levels & OFF), "default_enabled",
                          k->standard != QC_EFFORT_OFF, "supported_efforts",
                          efforts_of(k));
  if (out && has_choice(k))
    json_object_set_new(out, "default_effort", json_string(name_of(k, k->standard)));
  return out;
}

// The model's level for one it doesn't have: the next one up, or its highest.
static int nearest(const qc_thinking *k, int level) {
  for (int up = level; up <= QC_EFFORT_XHIGH; ++up)
    if (k->levels & 1u << up)
      return up;
  while (level > QC_EFFORT_OFF && !(k->levels & 1u << level))
    --level;
  return level;
}

int qc_effort_for(const qt_tokenizer *t, int enable_thinking, const char *effort, int *out,
                  char *error, size_t size) {
  qc_thinking k;
  if (qc_thinking_for(t, &k, error, size))
    return -1;
  int level = effort_level(effort);
  if (effort && level < 0)
    return qc_fail(error, size,
                   "unsupported reasoning_effort value: '%s', expected one of none, minimal, "
                   "low, medium, high, xhigh, max",
                   effort);
  qc_thinking_kind kind = qc_thinking_kind_of(&k);
  bool off = level == QC_EFFORT_OFF || !enable_thinking;
  if (off && kind != QC_THINKS_NEVER && !(k.levels & OFF))
    return qc_fail(error, size,
                   "this model always reasons, so %s isn't supported%s%s",
                   enable_thinking ? "reasoning_effort=none" : "enable_thinking=false",
                   kind == QC_THINKS_LEVELS ? "; its lowest reasoning_effort is " : "",
                   kind == QC_THINKS_LEVELS ? name_of(&k, nearest(&k, QC_EFFORT_MINIMAL)) : "");
  if (effort && enable_thinking >= 0 && !enable_thinking != (level == QC_EFFORT_OFF))
    return qc_fail(error, size,
                   "conflicting thinking settings: enable_thinking=%s reasoning_effort=%s",
                   enable_thinking ? "True" : "False", effort);
  // Clients send an effort to every model, so one that doesn't think takes any.
  if (off || kind == QC_THINKS_NEVER)
    *out = QC_EFFORT_OFF;
  else if (level > QC_EFFORT_OFF)
    *out = nearest(&k, level);
  else // thinking asked for without a level, or nothing asked
    *out = enable_thinking < 0 || k.standard != QC_EFFORT_OFF ? k.standard
                                                              : nearest(&k, QC_EFFORT_HIGH);
  return 0;
}
