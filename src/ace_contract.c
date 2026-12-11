#include "ace_contract.h"
#include "ace_timeline.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char ace_system_prompt[] = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";
const char ace_unconditional_user_prompt[] = "NO USER INPUT";

typedef struct { const char *first, *end; } span;

// UTF-8 (not bytes) defines Python's 4096-character clipping boundary.
static unsigned rune(const char *s, uint32_t *cp) {
  const unsigned char *p = (const unsigned char *)s;
  uint32_t a = *p;
  unsigned n = a < 0x80 ? 1 : a < 0xc2 ? 0 : a < 0xe0 ? 2 : a < 0xf0 ? 3 : a < 0xf5 ? 4 : 0;
  if (!n)
    return 0;
  *cp = a & (n == 1 ? 0x7f : (0x7fu >> n));
  for (unsigned i = 1; i < n; ++i) {
    uint32_t b = p[i];
    if ((b & 0xc0) != 0x80)
      return 0;
    *cp = (*cp << 6) | (b & 0x3f);
  }
  if ((n == 3 && *cp < 0x800) || (n == 4 && *cp < 0x10000) || *cp > 0x10ffff ||
      (*cp >= 0xd800 && *cp <= 0xdfff))
    return 0;
  return n;
}

static bool space(uint32_t c) {
  return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 ||
         c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
         c == 0x202f || c == 0x205f || c == 0x3000;
}

static bool linebreak(uint32_t c) {
  return (c >= 10 && c <= 13) || (c >= 0x1c && c <= 0x1e) || c == 0x85 ||
         c == 0x2028 || c == 0x2029;
}

// Scan one Python splitlines() line (or the whole string), returning its
// strip() span. CRLF consumes both codepoints; a trailing line separator
// does not itself add an extra empty line.
static const char *trim(const char *s, bool line, span *out) {
  *out = (span){s, s};
  bool found = false;
  while (*s) {
    uint32_t c;
    unsigned n = rune(s, &c);
    if (!n)
      return NULL;
    if (line && linebreak(c))
      return s + n + (c == '\r' && s[n] == '\n');
    if (!space(c)) {
      if (!found)
        out->first = s;
      found = true;
      out->end = s + n;
    }
    s += n;
  }
  return s;
}

static bool instrumental_line(span s) {
  // One or more nonempty bracket groups, separated by arbitrary whitespace.
  // Timestamp groups and [ * ] are already members of this language.
  while (s.first < s.end) {
    if (*s.first++ != '[')
      return false;
    const char *close = memchr(s.first, ']', (size_t)(s.end - s.first));
    if (!close || close == s.first)
      return false;
    s.first = close + 1;
    while (s.first < s.end) {
      uint32_t c;
      unsigned n = rune(s.first, &c);
      if (!space(c))
        break;
      s.first += n;
    }
  }
  return true;
}

typedef struct { char *at; size_t chars; } prompt_writer;

static void append(prompt_writer *w, span s) {
  while (s.first < s.end && w->chars < ACE_USER_PROMPT_CHARS) {
    uint32_t c;
    unsigned n = rune(s.first, &c);
    memcpy(w->at, s.first, n);
    w->at += n;
    s.first += n;
    ++w->chars;
  }
}

static void literal(prompt_writer *w, const char *s) {
  append(w, (span){s, s + strlen(s)});
}

char *ace_prepare_user_prompt(const char *caption, const char *lyrics) {
  span cap, line;
  if (!caption || !lyrics || !trim(caption, false, &cap) || cap.first == cap.end)
    return NULL;
  bool instrumental = true;
  for (const char *p = lyrics; *p;) {
    p = trim(p, true, &line);
    if (!p)
      return NULL;
    if (instrumental && !instrumental_line(line))
      instrumental = false;
  }
  char *out = malloc(ACE_USER_PROMPT_CHARS * 4 + 1);
  if (!out)
    return NULL;
  prompt_writer writer = {out, 0};
  literal(&writer, "# Caption\n");
  append(&writer, cap);
  literal(&writer, "\n\n# Lyric\n");
  if (instrumental)
    literal(&writer, "[Instrumental]");
  else
    for (const char *p = lyrics; *p && writer.chars < ACE_USER_PROMPT_CHARS;) {
      p = trim(p, true, &line);
      append(&writer, line);
      if (*p)
        literal(&writer, "\n");
    }
  literal(&writer, "\n");
  *writer.at = 0;
  return out;
}

char *ace_build_chat_prompt(const char *user, const char *system) {
  static const char head[] = "<|im_start|>system\n";
  static const char middle[] = "<|im_end|>\n<|im_start|>user\n";
  static const char tail[] = "<|im_end|>\n<|im_start|>assistant\n";
  span sys;
  if (!user)
    return NULL;
  if (!system)
    system = ace_system_prompt;
  if (!trim(system, false, &sys))
    return NULL;
  // rstrip preserves leading whitespace except on an all-whitespace string.
  size_t n = (size_t)(sys.end - system), m = strlen(user);
  const size_t fixed = sizeof head + sizeof middle + sizeof tail - 2;
  if (n > SIZE_MAX - fixed || m > SIZE_MAX - fixed - n)
    return NULL;
  char *out = malloc(n + m + fixed);
  if (!out)
    return NULL;
  char *p = out;
  memcpy(p, head, sizeof head - 1); p += sizeof head - 1;
  memcpy(p, system, n); p += n;
  memcpy(p, middle, sizeof middle - 1); p += sizeof middle - 1;
  memcpy(p, user, m); p += m;
  memcpy(p, tail, sizeof tail);
  return out;
}

int ace_vocab_init(ace_vocab *out, const qt_tokenizer *t, int32_t eos) {
  if (!out || !t)
    return -1;
  int32_t first = qt_special(t, "<|00000|>"), text = qt_special(t, "<|endoftext|>");
  int32_t im_end = qt_special(t, "<|im_end|>"), think_end = qt_special(t, "</think>");
  uint32_t vocab = qt_vocab(t);
  if (text < 0 || first <= text || first > INT32_MAX - ACE_MUSIC_CODES ||
      (uint32_t)first + ACE_MUSIC_CODES > vocab || im_end < 0 || think_end < 0 ||
      qt_special(t, "<|im_start|>") < 0 || (eos >= 0 && (uint32_t)eos >= vocab))
    return -1;
  char name[10];
  for (int32_t i = 0; i < ACE_MUSIC_CODES; ++i) {
    snprintf(name, sizeof name, "<|%05d|>", i);
    if (qt_special(t, name) != first + i)
      return -1;
  }
  qt_ids ids = {0};
  bool valid = !qt_encode(t, "</think>", sizeof "</think>" - 1, 1, &ids) &&
               ids.count == 1 && ids.ids[0] == (uint32_t)think_end;
  qt_ids_free(&ids);
  if (!valid)
    return -1;
  *out = (ace_vocab){.first = (uint32_t)first, .last = (uint32_t)first + ACE_MUSIC_CODES - 1,
                     .text_limit = (uint32_t)text, .vocab = vocab, .think_end = (uint32_t)think_end,
                     .stops = {(uint32_t)im_end}, .stop_count = 1};
  if (eos >= 0 && eos != im_end) {
    out->stops[0] = (uint32_t)(eos < im_end ? eos : im_end);
    out->stops[1] = (uint32_t)(eos > im_end ? eos : im_end);
    out->stop_count = 2;
  }
  return 0;
}

bool ace_is_stop(const ace_vocab *v, ace_stage stage, uint32_t token) {
  return v && ((stage == ACE_PLAN && token == v->think_end) ||
               (v->stop_count >= 1 && token == v->stops[0]) ||
               (v->stop_count == 2 && token == v->stops[1]));
}

int32_t ace_music_code(const ace_vocab *v, uint32_t token) {
  return v && token >= v->first && token <= v->last ? (int32_t)(token - v->first) : -1;
}

bool ace_head_allows(const ace_vocab *v, ace_stage stage, uint32_t token) {
  if (!v || token >= v->vocab)
    return false;
  switch (stage) {
    case ACE_PLAN: return ace_music_code(v, token) < 0;
    case ACE_ABC: return token < v->text_limit || token > v->last;
    case ACE_MUSIC: return ace_music_code(v, token) >= 0 || ace_is_stop(v, stage, token);
  }
  return false;
}

const char *ace_stop_marker(ace_stage stage) {
  return stage == ACE_PLAN ? "</think>" : stage == ACE_ABC ? "</abc>" : NULL;
}

size_t ace_stages(ace_reasoning reasoning, ace_stage stages[3]) {
  if (!stages || (unsigned)reasoning > ACE_MAX)
    return 0;
  stages[0] = ACE_PLAN;
  if (reasoning == ACE_LOW)
    return 1;
  if (reasoning == ACE_HIGH) {
    stages[1] = ACE_MUSIC;
    return 2;
  }
  stages[1] = ACE_ABC;
  stages[2] = ACE_MUSIC;
  return 3;
}

uint32_t ace_stage_limit(ace_stage stage, uint32_t music_budget) {
  return stage == ACE_PLAN ? 1024 : stage == ACE_ABC ? 8192 : stage == ACE_MUSIC ? music_budget : 0;
}

uint32_t ace_draft_cap(ace_stage stage, unsigned batch) {
  static const uint8_t limit[3][4] = {{7, 7, 4, 4}, {7, 7, 7, 7}, {4, 4, 3, 3}};
  return (unsigned)stage <= ACE_MUSIC && batch >= 1 && batch <= 4 ? limit[stage][batch - 1] : 0;
}

int ace_code_budget(double seconds, uint32_t configured_max, uint32_t *out) {
  if (!out || !isfinite(seconds) || seconds <= 0 || seconds > (double)ACE_MAX_SECONDS)
    return -1;
  uint32_t n = (uint32_t)floor(seconds * (double)ACE_FRAME_RATE);
  if (n < 2 || n > configured_max)
    return -1;
  *out = n;
  return 0;
}

int ace_automatic_budget(double duration, unsigned units_per_second, uint32_t configured_max,
                         uint32_t *out, double *resolved_seconds) {
  if (!isfinite(duration) || (units_per_second != 1 && units_per_second != 2) || !resolved_seconds)
    return -1;
  double ceiling = fmin(ACE_MAX_SECONDS, (double)configured_max / (double)ACE_FRAME_RATE);
  if (ace_code_budget(ceiling, configured_max, out))
    return -1;
  double duration_seconds = units_per_second == 2 ? floor(duration / 2) : duration;
  *resolved_seconds = fmax(ACE_MIN_AUTO_SECONDS, fmin(duration_seconds, ceiling));
  return 0;
}
