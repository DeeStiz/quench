// BPE tokenizer core (public API, tiktoken loader, Unicode classes & NFC).
// HuggingFace tokenizer.json and Gemma 4 BPE live in tokenizer_hf.c.
#include "tokenizer_internal.h"
#include "gguf_model.h"
#include "unicode_case.h"
#include "unicode_tables.h"

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#endif
#include <jansson.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int qt_fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

int qt_ids_push(qt_ids *v, uint32_t id) {
  if (v->count == v->capacity) {
    size_t capacity = v->capacity ? v->capacity * 2 : 64;
    uint32_t *ids = realloc(v->ids, capacity * sizeof *ids);
    if (!ids)
      return -1;
    v->ids = ids;
    v->capacity = capacity;
  }
  v->ids[v->count++] = id;
  return 0;
}

void qt_ids_free(qt_ids *v) {
  free(v->ids);
  v->ids = NULL;
  v->count = v->capacity = 0;
}

uint64_t qt_hash(const uint8_t *s, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ s[i]) * 1099511628211ull;
  return h ^ (h >> 29);
}

// The mask of an open-addressing table of at least 2^bits slots that these
// entries leave half empty. Lookups and inserts stop at an empty slot, so in
// a full table they would never end.
uint32_t qt_table_mask(size_t entries, unsigned bits) {
  size_t slots = (size_t)1 << bits;
  while (slots / 2 < entries)
    slots *= 2;
  return (uint32_t)(slots - 1);
}

// The rank of a byte string among the base tokens, or QT_NO_RANK.
uint32_t qt_rank(const qt_tokenizer *t, const uint8_t *s, size_t n) {
  for (uint64_t i = qt_hash(s, n) & t->mask;; i = (i + 1) & t->mask) {
    uint32_t entry = t->table[i];
    if (!entry)
      return QT_NO_RANK;
    uint32_t id = entry - 1;
    uint64_t start = t->offsets[id], size = t->offsets[id + 1] - start;
    if (size == n && !memcmp(t->pool + start, s, n))
      return id;
  }
}

static int base64_value(int c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

// Decodes base64 from s up to a space into out; returns the byte count or -1.
static long base64(const char *s, const char **end, uint8_t *out) {
  long n = 0;
  uint32_t bits = 0, held = 0;
  for (; *s && *s != ' ' && *s != '\n'; ++s) {
    if (*s == '=')
      continue;
    int v = base64_value(*s);
    if (v < 0)
      return -1;
    bits = bits << 6 | (uint32_t)v;
    held += 6;
    if (held >= 8) {
      held -= 8;
      out[n++] = (uint8_t)(bits >> held);
    }
  }
  *end = s;
  return n;
}

static char *read_file(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  char *data = NULL;
  if (!fseek(f, 0, SEEK_END)) {
    long n = ftell(f);
    if (n >= 0 && !fseek(f, 0, SEEK_SET) && (data = malloc((size_t)n + 1))) {
      if (fread(data, 1, (size_t)n, f) != (size_t)n) {
        free(data);
        data = NULL;
      } else {
        data[n] = 0;
        *size = (size_t)n;
      }
    }
  }
  fclose(f);
  return data;
}

static void set_format(qt_tokenizer *t, qd_arch family) {
  const qd_model_family *f = qd_family(family);
  t->format = (int)family;
  t->quirks = f ? f->tokenizer_quirks : 0;
}

// The chat template of a GGUF model, or NULL.
static char *gguf_template(const char *directory, size_t *size) {
  char why[256];
  qg_file *g = qd_gguf_open(directory, why, sizeof why);
  const qg_kv *kv = g ? qg_find_kv(g, "tokenizer.chat_template") : NULL;
  char *text = kv && kv->type == QG_META_STRING ? strdup(kv->val.str) : NULL;
  *size = text ? strlen(text) : 0;
  qg_close(g);
  return text;
}

// The quirks that a family's checkpoints differ by, from what they ship.
static uint32_t template_quirks(const char *directory, int format, const json_t *cfg) {
  uint32_t quirks = 0;
  if (format == QT_FORMAT_QWEN35 && qd_is_dust(cfg, directory))
    quirks |= QD_TOK_DUST;
  else if (format == QT_FORMAT_QWEN35 ||
           format == QT_FORMAT_NEMOTRON_H || format == QT_FORMAT_LFM3 ||
           format == QT_FORMAT_GEMMA4) {
    char tpl_path[4096];
    size_t tpl_bytes = 0;
    snprintf(tpl_path, sizeof tpl_path, "%s/chat_template.jinja", directory);
    char *tpl = read_file(tpl_path, &tpl_bytes);
    if (!tpl)
      tpl = gguf_template(directory, &tpl_bytes);
    // Without a template, only E2B and E4B have per-layer inputs.
    if (!tpl && format == QT_FORMAT_GEMMA4) {
      const json_t *text = json_object_get(cfg, "text_config");
      if (json_integer_value(json_object_get(json_is_object(text) ? text : cfg,
                                             "hidden_size_per_layer_input")) > 0)
        quirks |= QD_TOK_GEMMA_PLAIN_REPLY;
    }
    if (tpl) {
      if (tpl_bytes < 65536) {
        if (format == QT_FORMAT_QWEN35 &&
            strstr(tpl, "Reasoning effort is set to xhigh."))
          quirks |= QD_TOK_QWEN38_TEMPLATE;
        else if (format == QT_FORMAT_QWEN35 && strstr(tpl, "enable_thinking is false"))
          quirks |= QD_TOK_QWEN35_THINKS;
        else if (format == QT_FORMAT_NEMOTRON_H &&
                 strstr(tpl, "render_tool_as_user") &&
                 strstr(tpl, "truncate_history_thinking if truncate_history_thinking is defined else False"))
          quirks |= QD_TOK_CASCADE3_TEMPLATE;
        else if (format == QT_FORMAT_LFM3 &&
                 strstr(tpl, "parse_content(messages[0][\"content\"]) | trim"))
          quirks |= QD_TOK_LFM3_TRIM_TEMPLATE;
        else if (format == QT_FORMAT_GEMMA4 &&
                 !strstr(tpl, "<|channel>thought\\n<channel|>"))
          quirks |= QD_TOK_GEMMA_PLAIN_REPLY;
      }
      free(tpl);
    }
  }
  return quirks;
}

uint32_t qt_quirks_in(const char *directory, qd_arch family) {
  const qd_model_family *f = qd_family(family);
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *cfg =
      n > 0 && (size_t)n < sizeof path ? qd_load_model_json(path, 0, NULL) : NULL;
  uint32_t quirks = (f ? f->tokenizer_quirks : 0) | template_quirks(directory, (int)family, cfg);
  json_decref(cfg);
  return quirks;
}

static int load(qt_tokenizer *t, const char *directory, char *error,
                size_t size) {
  char path[4096];
  size_t bytes;
  struct stat st;
  // tekken.json without a tokenizer.json, with the family from params.json or
  // config.json (plain tekken when they name none).
  snprintf(path, sizeof path, "%s/tekken.json", directory);
  if (stat(path, &st) == 0) {
    char other[4096];
    snprintf(other, sizeof other, "%s/tokenizer.json", directory);
    struct stat o;
    if (stat(other, &o) != 0) {
      int consolidated = 0;
      char ignored[256];
      json_t *cfg = qd_load_model_config(directory, &consolidated, ignored, sizeof ignored);
      const qd_model_family *f =
          consolidated ? qd_family_match_params(cfg) : qd_family_match_config(cfg);
      set_format(t, f ? f->arch : QD_ARCH_UNKNOWN);
      json_decref(cfg);
      return qt_load_tekken(t, path, error, size);
    }
  }
  snprintf(path, sizeof path, "%s/tiktoken.model", directory);
  if (stat(path, &st) != 0) {
    snprintf(path, sizeof path, "%s/tokenizer.json", directory);
    if (stat(path, &st) == 0) {
      char config_path[4096];
      snprintf(config_path, sizeof config_path, "%s/config.json", directory);
      json_t *cfg = qd_load_model_json(config_path, 0, NULL);
      set_format(t, qd_chat_family_of_config(cfg));
      t->quirks |= template_quirks(directory, t->format, cfg);
      // Decision uses the same BPE rules as Lightning, but has no chat protocol.
      const char *arch = json_string_value(json_array_get(json_object_get(cfg, "architectures"), 0));
      if (arch && !strcmp(arch, "NemotronForDecision") && t->format == QT_FORMAT_PLAIN)
        t->quirks = QD_TOK_NEMOTRON_H;
      json_decref(cfg);
      if (t->quirks & QD_TOK_TEKKEN)
        return qt_load_tekken_hf(t, path, error, size);
      return qt_load_hf_bpe(t, path, error, size);
    }
    // Qwen2 byte-level BPE shipped as vocab.json + merges.txt (Qwen3-TTS):
    // plain text only, no chat format.
    char merges[4096];
    snprintf(merges, sizeof merges, "%s/merges.txt", directory);
    snprintf(path, sizeof path, "%s/vocab.json", directory);
    if (stat(path, &st) == 0 && stat(merges, &st) == 0) {
      set_format(t, QD_ARCH_UNKNOWN);
      return qt_load_vocab_merges(t, directory, error, size);
    }
    char file[NAME_MAX + 1];
    if (qd_gguf_find(directory, file, error, size)) {
      snprintf(path, sizeof path, "%s/config.json", directory);
      json_t *cfg = qd_load_model_json(path, 0, NULL);
      set_format(t, qd_chat_family_of_config(cfg));
      t->quirks |= template_quirks(directory, t->format, cfg);
      json_decref(cfg);
      return qt_load_gguf(t, directory, error, size);
    }
    snprintf(path, sizeof path, "%s/tiktoken.model", directory);
  }
  char *text = read_file(path, &bytes);
  if (!text)
    return qt_fail(error, size, "cannot read %s", path);
  set_format(t, QD_ARCH_QWEN4); // tiktoken.model is Qwen4's encoding
  // A CR or an LF ends each rank's line. The last line may have neither.
  size_t lines = 1;
  for (size_t i = 0; i < bytes; ++i)
    lines += text[i] == '\n' || text[i] == '\r';
  if (lines > QT_MAX_VOCAB) {
    free(text);
    return qt_fail(error, size, "tiktoken.model has more than %d lines", QT_MAX_VOCAB);
  }
  t->base = 0;
  t->vocab = (uint32_t)lines + QT_SPECIALS;
  t->offsets = calloc((size_t)t->vocab + 1, sizeof *t->offsets);
  t->pool = malloc(bytes + (size_t)QT_SPECIALS * 64);
  if (!t->offsets || !t->pool) {
    free(text);
    return qt_fail(error, size, "out of memory");
  }
  uint64_t used = 0;
  const char *s = text;
  int status = 0;
  while (*s) {
    const char *end;
    long n = base64(s, &end, t->pool + used);
    unsigned long id = 0;
    int valid = n > 0 && *end == ' ' && end[1] >= '0' && end[1] <= '9';
    if (valid) {
      id = strtoul(end + 1, (char **)&end, 10);
      valid = !*end || *end == '\n' || *end == '\r';
    }
    if (!valid) {
      status = qt_fail(error, size, "invalid line %u in tiktoken.model", t->base);
      break;
    }
    if (id != t->base) {
      status = qt_fail(error, size, "tiktoken.model ranks are not contiguous");
      break;
    }
    t->offsets[t->base] = used;
    used += (uint64_t)n;
    t->offsets[++t->base] = used;
    while (*end == '\n' || *end == '\r')
      ++end;
    s = end;
  }
  free(text);
  if (status)
    return -1;
  t->mask = qt_table_mask(t->base, QT_TABLE_BITS);
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  if (!t->table)
    return qt_fail(error, size, "out of memory");
  for (uint32_t id = 0; id < t->base; ++id) {
    uint64_t start = t->offsets[id];
    const uint8_t *p = t->pool + start;
    size_t n = (size_t)(t->offsets[id + 1] - start);
    if (qt_rank(t, p, n) != QT_NO_RANK)
      return qt_fail(error, size, "duplicate token in tiktoken.model");
    uint64_t i = qt_hash(p, n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }
  // Text that no merge covers falls back to single bytes.
  for (unsigned i = 0; i < 256; ++i) {
    uint8_t byte = (uint8_t)i;
    if (qt_rank(t, &byte, 1) == QT_NO_RANK)
      return qt_fail(error, size, "tiktoken.model: byte %u has no rank", i);
  }
  // Special tokens: names from added_tokens_decoder, the rest reserved.
  snprintf(path, sizeof path, "%s/tokenizer_config.json", directory);
  json_error_t jerror;
  json_t *config = qd_load_model_json(path, 0, &jerror);
  json_t *added = config ? json_object_get(config, "added_tokens_decoder") : NULL;
  t->vocab = t->base + QT_SPECIALS;
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    char key[32], name[64];
    snprintf(key, sizeof key, "%u", id);
    json_t *content = json_object_get(json_object_get(added, key), "content");
    if (json_is_string(content) && json_string_length(content) < sizeof name)
      snprintf(name, sizeof name, "%s", json_string_value(content));
    else
      snprintf(name, sizeof name, "<|reserved_token_%u|>", id);
    size_t n = strlen(name);
    memcpy(t->pool + used, name, n);
    t->offsets[id] = used;
    used += n;
    t->offsets[id + 1] = used;
  }
  json_decref(config);
  if (!added)
    return qt_fail(error, size, "cannot read added_tokens_decoder from %s", path);
  return 0;
}

qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size) {
  qt_tokenizer *t = calloc(1, sizeof *t);
  if (!t) {
    qt_fail(error, error_size, "out of memory");
    return NULL;
  }
  if (!(t->directory = strdup(directory))) {
    qt_fail(error, error_size, "out of memory");
    qt_free(t);
    return NULL;
  }
  if (load(t, directory, error, error_size)) {
    qt_free(t);
    return NULL;
  }
  // The other loaders already populated the byte IDs from their own
  // vocabularies. Tiktoken and Tekken use ranks of raw byte strings.
  if (!t->merges && t->table) {
    for (unsigned i = 0; i < 256; ++i) {
      uint8_t byte = (uint8_t)i;
      t->byte_id[i] = qt_rank(t, &byte, 1);
    }
  }
  return t;
}

void qt_free(qt_tokenizer *t) {
  if (!t)
    return;
  if (t->chat.free)
    t->chat.free(t->chat.value);
  free(t->directory);
  free(t->decoded);
  free(t->decoded_offsets);
  free(t->pool);
  free(t->offsets);
  free(t->table);
  free(t->merges);
  free(t->special_ids);
  free(t->added_table);
  free(t);
}

uint32_t qt_vocab(const qt_tokenizer *t) { return t->vocab; }
int qt_format(const qt_tokenizer *t) { return t->format; }
const char *qt_directory(const qt_tokenizer *t) { return t->directory; }
qt_extra *qt_chat_extra(const qt_tokenizer *t) { return &((qt_tokenizer *)t)->chat; }
uint32_t qt_quirks(const qt_tokenizer *t) { return t->quirks; }

const uint8_t *qt_bytes(const qt_tokenizer *t, uint32_t id, size_t *len) {
  if (id >= t->vocab)
    return NULL;
  if (t->decoded) {
    *len = t->decoded_offsets[id + 1] - t->decoded_offsets[id];
    return t->decoded + t->decoded_offsets[id];
  }
  *len = (size_t)(t->offsets[id + 1] - t->offsets[id]);
  return t->pool + t->offsets[id];
}

static int32_t find_added(const qt_tokenizer *t, const uint8_t *name, size_t n) {
  for (uint64_t i = qt_hash(name, n) & t->added_mask;; i = (i + 1) & t->added_mask) {
    uint32_t entry = t->added_table[i];
    if (!entry)
      return -1;
    uint32_t id = entry - 1;
    size_t len;
    const uint8_t *p = qt_bytes(t, id, &len);
    if (p && n == len && !memcmp(p, name, n))
      return (int32_t)id;
  }
}

int32_t qt_special(const qt_tokenizer *t, const char *name) {
  size_t n = strlen(name);
  if (t->added_table)
    return find_added(t, (const uint8_t *)name, n);
  if (t->special_count) {
    for (uint32_t k = 0; k < t->special_count; ++k) {
      uint32_t id = t->special_ids[k];
      size_t len;
      const uint8_t *p = qt_bytes(t, id, &len);
      if (p && len == n && !memcmp(p, name, n))
        return (int32_t)id;
    }
    return -1;
  }
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    size_t len;
    const uint8_t *p = qt_bytes(t, id, &len);
    if (len == n && !memcmp(p, name, n))
      return (int32_t)id;
  }
  return -1;
}

uint8_t *qt_special_map(const qt_tokenizer *t) {
  uint8_t *map = calloc(t->vocab ? t->vocab : 1, 1);
  if (!map)
    return NULL;
  for (uint32_t k = 0; k < t->special_count; ++k)
    if (t->special_ids[k] < t->vocab)
      map[t->special_ids[k]] = 1;
  for (uint32_t id = t->base; !t->special_count && id < t->vocab; ++id)
    map[id] = 1;
  return map;
}

// ---- Unicode classes ----------------------------------------------------

static int in(const qt_range *r, size_t n, uint32_t c) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c < r[mid].first)
      hi = mid;
    else if (c > r[mid].last)
      lo = mid + 1;
    else
      return 1;
  }
  return 0;
}
#define IN(table, c) in(table, sizeof table / sizeof *table, c)


static unsigned classify(uint32_t c) {
  if (c < 128) {
    if (c >= 'a' && c <= 'z')
      return QT_LETTER | QT_LOWER;
    if (c >= 'A' && c <= 'Z')
      return QT_LETTER | QT_UPPER;
    if (c >= '0' && c <= '9')
      return QT_NUMBER;
    if (c == '\r' || c == '\n')
      return QT_SPACE | QT_NEWLINE;
    if (c == ' ' || (c >= 9 && c <= 13))
      return QT_SPACE;
    return 0;
  }
  unsigned k = 0;
  if (IN(qt_letters, c)) {
    k |= QT_LETTER;
    if (IN(qt_upper, c))
      k |= QT_UPPER;
    else if (IN(qt_lower, c))
      k |= QT_LOWER;
    else
      k |= QT_OTHER_L;
  } else if (IN(qt_marks, c))
    k |= QT_MARK;
  else if (IN(qt_numbers, c))
    k |= QT_NUMBER;
  if (IN(qt_white_space, c))
    k |= QT_SPACE;
  return k;
}

// One UTF-8 code point at s[i] (len bytes in total). Invalid bytes read as
// one-byte U+FFFD.
uint32_t qt_next_utf8(const uint8_t *s, size_t len, size_t i, size_t *width) {
  uint8_t b = s[i];
  uint32_t c;
  size_t n;
  if (b < 0x80) {
    *width = 1;
    return b;
  } else if ((b & 0xE0) == 0xC0) {
    c = b & 0x1F;
    n = 2;
  } else if ((b & 0xF0) == 0xE0) {
    c = b & 0x0F;
    n = 3;
  } else if ((b & 0xF8) == 0xF0) {
    c = b & 0x07;
    n = 4;
  } else {
    *width = 1;
    return 0xFFFD;
  }
  if (i + n > len) {
    *width = 1;
    return 0xFFFD;
  }
  for (size_t k = 1; k < n; ++k) {
    if ((s[i + k] & 0xC0) != 0x80) {
      *width = 1;
      return 0xFFFD;
    }
    c = c << 6 | (s[i + k] & 0x3F);
  }
  *width = n;
  return c;
}

unsigned qt_class_at(qt_text t, size_t i, size_t *width) {
  if (i >= t.len) {
    *width = 0;
    return 0;
  }
  return classify(qt_next_utf8(t.s, t.len, i, width));
}

size_t qt_run(qt_text t, size_t i, unsigned want) {
  size_t w;
  while (i < t.len && (qt_class_at(t, i, &w) & want))
    i += w;
  return i;
}

// \p{N}{1,most}
size_t qt_digits(qt_text t, size_t i, int most) {
  size_t w;
  for (; most && i < t.len && (qt_class_at(t, i, &w) & QT_NUMBER); --most)
    i += w;
  return i;
}

// The end of the pre-tokenizer match at i (pattern in tokenization_qwen4.py):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Other files leave \p{M} out of words or take up to three digits.
static size_t piece_end(qt_text t, size_t i, unsigned word, int digits) {
  const uint8_t *s = t.s;
  // Contractions; (?i) lets s also match U+017F.
  if (s[i] == '\'' && i + 1 < t.len) {
    size_t w;
    uint32_t c = qt_next_utf8(s, t.len, i + 1, &w);
    uint32_t lower = c < 128 && c >= 'A' && c <= 'Z' ? c + 32 : c;
    if (lower == 's' || lower == 't' || lower == 'm' || lower == 'd' ||
        c == 0x17F)
      return i + 1 + w;
    if (i + 2 < t.len) {
      uint32_t d = s[i + 2] >= 'A' && s[i + 2] <= 'Z' ? s[i + 2] + 32u : s[i + 2];
      if ((lower == 'r' && d == 'e') || (lower == 'v' && d == 'e') ||
          (lower == 'l' && d == 'l'))
        return i + 3;
    }
  }
  size_t w0, w1;
  unsigned c0 = qt_class_at(t, i, &w0);
  // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  if (!(c0 & (QT_NEWLINE | QT_LETTER | QT_NUMBER)) &&
      (qt_class_at(t, i + w0, &w1) & word))
    return qt_run(t, i + w0, word);
  if (c0 & word)
    return qt_run(t, i, word);
  if (c0 & QT_NUMBER)
    return qt_digits(t, i, digits);
  //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  size_t j = i;
  if (s[j] == ' ')
    ++j;
  size_t w;
  unsigned c = qt_class_at(t, j, &w);
  if (j < t.len && !(c & (QT_SPACE | word | QT_NUMBER))) {
    while (j < t.len && !(qt_class_at(t, j, &w) & (QT_SPACE | word | QT_NUMBER)))
      j += w;
    while (j < t.len && (s[j] == '\r' || s[j] == '\n'))
      ++j;
    return j;
  }
  // Whitespace: \s*[\r\n]+, then \s+(?!\S), then \s+.
  size_t end = qt_run(t, i, QT_SPACE), last_newline = 0, last = i;
  for (size_t k = i; k < end; k += w) {
    qt_class_at(t, k, &w);
    if (s[k] == '\r' || s[k] == '\n')
      last_newline = k + 1;
    last = k;
  }
  if (last_newline)
    return last_newline;
  if (end == t.len || last == i)
    return end;
  return last; // leave the last whitespace character for the next word
}

// A single tiktoken or Tekken piece can span a whole CJK passage or
// thousands of spaces. Use a tournament tree instead of scanning and
// shifting the remaining sequence after each merge. Each byte holds a
// leaf and one internal node, at the old part array's cost on arm64.
typedef struct {
  uint32_t length, rank;
  uint64_t winner;
} merge_node;

// Leaves [n, 2n) hold pair ranks, internal nodes [1, n) hold the minimum
// (rank, byte offset) in their subtree. Ties go left even for odd n.
static uint64_t candidate(const merge_node *nodes, size_t n, size_t i) {
  if (i < n)
    return nodes[i].winner;
  size_t pos = i - n;
  return ((uint64_t)nodes[pos].rank << 32) | pos;
}

static uint64_t minimum(const merge_node *nodes, size_t n, size_t i) {
  uint64_t a = candidate(nodes, n, 2 * i), b = candidate(nodes, n, 2 * i + 1);
  return a < b ? a : b;
}

static void update_rank(merge_node *nodes, size_t n, size_t pos, uint32_t rank) {
  nodes[pos].rank = rank;
  for (size_t i = (n + pos) / 2; i; i /= 2) {
    uint64_t best = minimum(nodes, n, i);
    if (nodes[i].winner == best)
      break;
    nodes[i].winner = best;
  }
}

static int merge_long(const qt_tokenizer *t, const uint8_t *p, size_t n,
                      qt_ids *out) {
  if (n > UINT32_MAX || n > SIZE_MAX / sizeof(merge_node))
    return -1;
  merge_node *nodes = malloc(n * sizeof *nodes);
  if (!nodes)
    return -1;
  for (size_t i = 0; i < n; ++i) {
    nodes[i].length = 1;
    nodes[i].rank = i + 1 < n ? qt_rank(t, p + i, 2) : QT_NO_RANK;
  }
  for (size_t i = n - 1; i; --i)
    nodes[i].winner = minimum(nodes, n, i);
  while (nodes[1].winner >> 32 != QT_NO_RANK) {
    size_t left = (uint32_t)nodes[1].winner;
    size_t right = left + nodes[left].length;
    size_t end = right + nodes[right].length;
    // Store each span's length on both ends so its neighbors can find it.
    // Only the removed pair and its two adjacent pairs need new ranks.
    nodes[left].length = nodes[end - 1].length = (uint32_t)(end - left);
    update_rank(nodes, n, right, QT_NO_RANK);
    update_rank(nodes, n, left, end < n ? qt_rank(t, p + left, end - left + nodes[end].length)
                                        : QT_NO_RANK);
    if (left) {
      size_t before = left - nodes[left - 1].length;
      update_rank(nodes, n, before, qt_rank(t, p + before, end - before));
    }
  }
  int status = 0;
  for (size_t i = 0; i < n && !status; i += nodes[i].length)
    status = qt_ids_push(out, qt_rank(t, p + i, nodes[i].length));
  free(nodes);
  return status;
}

// tiktoken's byte_pair_merge over one piece.
typedef struct {
  size_t start;
  uint32_t rank;
} part;

static int merge(const qt_tokenizer *t, const uint8_t *p, size_t n,
                 qt_ids *out) {
  if (n == 1)
    return qt_ids_push(out, t->byte_id[*p]);
  uint32_t whole = qt_rank(t, p, n);
  if (whole != QT_NO_RANK)
    return qt_ids_push(out, whole);
  if (n >= 64)
    return merge_long(t, p, n, out);
  part parts[64];
  size_t count = n + 1;
  for (size_t i = 0; i + 1 < n; ++i)
    parts[i] = (part){i, qt_rank(t, p + i, 2)};
  parts[n - 1] = (part){n - 1, QT_NO_RANK};
  parts[n] = (part){n, QT_NO_RANK};
#define PAIR_RANK(i)                                                           \
  ((i) + 3 < count ? qt_rank(t, p + parts[i].start,                               \
                          parts[(i) + 3].start - parts[i].start)               \
                   : QT_NO_RANK)
  for (;;) {
    uint32_t best = QT_NO_RANK;
    size_t at = 0;
    for (size_t i = 0; i + 1 < count; ++i)
      if (parts[i].rank < best) {
        best = parts[i].rank;
        at = i;
      }
    if (best == QT_NO_RANK)
      break;
    if (at > 0)
      parts[at - 1].rank = PAIR_RANK(at - 1);
    parts[at].rank = PAIR_RANK(at);
    memmove(parts + at + 1, parts + at + 2, (count - at - 2) * sizeof *parts);
    --count;
  }
#undef PAIR_RANK
  int status = 0;
  for (size_t i = 0; i + 1 < count && !status; ++i)
    status = qt_ids_push(out, qt_rank(t, p + parts[i].start,
                                   parts[i + 1].start - parts[i].start));
  return status;
}

static int encode_pieces(const qt_tokenizer *t, const uint8_t *s, size_t len,
                         qt_ids *out) {
  qt_text x = {s, len};
  int cased = t->split == QT_SPLIT_CASED || t->split == QT_SPLIT_CASED_3;
  int digits = t->split == QT_SPLIT_LETTERS_3 || t->split == QT_SPLIT_CASED_3 ? 3 : 1;
  unsigned word = t->split == QT_SPLIT_MARKS ? QT_LETTER | QT_MARK : QT_LETTER;
  for (size_t i = 0; i < len;) {
    size_t end = t->tekken ? qt_piece_end_tekken(x, i)
                 : cased ? qt_piece_end_cased(x, i, t->split == QT_SPLIT_CASED_3, digits)
                         : piece_end(x, i, word, digits);
    if (end <= i)
      end = i + 1;
    int st = t->merges ? qt_merge_hf(t, s + i, end - i, out)
                       : merge(t, s + i, end - i, out);
    if (st)
      return -1;
    i = end;
  }
  return 0;
}

static int encode_ordinary(const qt_tokenizer *t, const uint8_t *s, size_t len,
                           qt_ids *out) {
  if (qt_quirks(t) & QD_TOK_GEMMA_BPE)
    return qt_gemma_bpe(t, s, len, out);
  if (!t->nfc)
    return encode_pieces(t, s, len, out);
  size_t i = 0;
  while (i < len && s[i] < 128)
    ++i;
  if (i == len)
    return encode_pieces(t, s, len, out);
  if (len > (size_t)LONG_MAX)
    return -1;
#ifndef __APPLE__
  // NFC needs CoreFoundation here; refuse non-ASCII text rather than
  // tokenize it unnormalized. Tokenizers without NFC (Qwen4) are unaffected.
  return -1;
#else
  // CF interprets leading U+FEFF as a BOM even for non-external UTF-8.
  // Keep it as text, alongside the normalized suffix during pretokenization.
  size_t bom = 0;
  while (len - bom >= 3 && !memcmp(s + bom, "\xef\xbb\xbf", 3))
    bom += 3;
  CFStringRef original = CFStringCreateWithBytes(kCFAllocatorDefault, s + bom, (CFIndex)(len - bom),
                                                 kCFStringEncodingUTF8, false);
  if (!original)
    return -1;
  CFMutableStringRef normalized = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, original);
  CFRelease(original);
  if (!normalized)
    return -1;
  CFStringNormalize(normalized, kCFStringNormalizationFormC);
  CFIndex chars = CFStringGetLength(normalized), needed = 0;
  CFRange all = CFRangeMake(0, chars);
  int status = -1;
  if (CFStringGetBytes(normalized, all, kCFStringEncodingUTF8, 0, false, NULL, 0, &needed) == chars &&
      needed >= 0 && (size_t)needed <= SIZE_MAX - bom) {
    size_t total = (size_t)needed + bom;
    uint8_t *bytes = malloc(total ? total : 1);
    if (bytes) {
      memcpy(bytes, s, bom);
      if (CFStringGetBytes(normalized, all, kCFStringEncodingUTF8, 0, false, bytes + bom, needed, NULL) == chars)
        status = encode_pieces(t, bytes, total, out);
      free(bytes);
    }
  }
  CFRelease(normalized);
  return status;
#endif
}

// The longest special token's name at s[i], or -1.
static int32_t special_at(const qt_tokenizer *t, const uint8_t *s, size_t len,
                          size_t i) {
  if (t->added_table) {
    size_t left = len - i;
    size_t limit = left < t->added_max_len ? left : t->added_max_len;
    const uint8_t *end = memchr(s + i, '>', limit);
    return end ? find_added(t, s + i, (size_t)(end - (s + i)) + 1) : -1;
  }
  int32_t found = -1;
  size_t best = 0;
  if (t->special_count) {
    for (uint32_t k = 0; k < t->special_count; ++k) {
      uint32_t id = t->special_ids[k];
      size_t n;
      const uint8_t *name = qt_bytes(t, id, &n);
      if (name && n > best && n <= len - i && name[0] == s[i] &&
          !memcmp(name, s + i, n)) {
        found = (int32_t)id;
        best = n;
      }
    }
    return found;
  }
  for (uint32_t id = t->base; id < t->vocab; ++id) {
    size_t n;
    const uint8_t *name = qt_bytes(t, id, &n);
    if (n > best && i + n <= len && name[0] == s[i] &&
        !memcmp(name, s + i, n)) {
      found = (int32_t)id;
      best = n;
    }
  }
  return found;
}

int qt_starts_special(const qt_tokenizer *t, const char *text, size_t len) {
  return len && special_at(t, (const uint8_t *)text, len, 0) >= 0;
}

int qt_encode(const qt_tokenizer *t, const char *data, size_t len,
              int allow_special, qt_ids *out) {
  if (allow_special)
    return qt_encode_marked(t, data, NULL, len, out);
  return encode_ordinary(t, (const uint8_t *)data, len, out);
}

int qt_encode_marked(const qt_tokenizer *t, const char *data,
                     const uint8_t *from_data, size_t len, qt_ids *out) {
  const uint8_t *s = (const uint8_t *)data;
  int brackets = t->tekken || (qt_quirks(t) & QD_TOK_NEMOTRON_H);
  int only_angles = !brackets && !t->special_starts;
  size_t start = 0, end = from_data ? 0 : len; // of the template's text around i
  for (size_t i = 0; i < len; ++i) {
    if (only_angles) {
      const uint8_t *marker = memchr(s + i, '<', len - i);
      if (!marker)
        break;
      i = (size_t)(marker - s);
    } else if (s[i] != '<' && !(brackets && s[i] == '[') && !t->special_start[s[i]])
      continue;
    if (i >= end) {
      const uint8_t *next = memchr(from_data + i, 1, len - i);
      end = next ? (size_t)(next - from_data) : len;
      if (end == i)
        continue;
    }
    int32_t id = special_at(t, s, end, i);
    if (id < 0)
      continue;
    size_t n;
    if (!qt_bytes(t, (uint32_t)id, &n) || !n || n > end - i)
      return -1;
    if (encode_ordinary(t, s + start, i - start, out) ||
        qt_ids_push(out, (uint32_t)id))
      return -1;
    i += n - 1;
    start = i + 1;
  }
  return encode_ordinary(t, s + start, len - start, out);
}
