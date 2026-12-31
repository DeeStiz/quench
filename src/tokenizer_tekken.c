// Mistral tekken tokenizer (tekken.json): tiktoken byte-pair ranks with the
// special tokens at IDs 0..num_special-1 and every rank shifted past them, as
// mistral-common's Tekkenizer encodes. Special-token text in content is
// ordinary text: only the chat renderer emits control IDs. MLX tokenizer.json
// and GGUF exports of the same model load into the same tables.
#include "tokenizer_internal.h"
#include "gguf_model.h"

#include <jansson.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The v13/v15 pre-tokenizer patterns this file implements (qt_piece_end_tekken).
// Mistral 5 groups digits in 1..3; Mistral Small 4 splits single digits (\p{N}).
static const char k_pattern[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char k_pattern_single[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static int match_pattern(const char *pattern, int *single_digit) {
  if (!pattern)
    return 0;
  if (!strcmp(pattern, k_pattern)) {
    *single_digit = 0;
    return 1;
  }
  if (!strcmp(pattern, k_pattern_single)) {
    *single_digit = 1;
    return 1;
  }
  return 0;
}

static int b64(int c) {
  if (c >= 'A' && c <= 'Z')
    return c - 'A';
  if (c >= 'a' && c <= 'z')
    return c - 'a' + 26;
  if (c >= '0' && c <= '9')
    return c - '0' + 52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}

// Standard base64 with padding; returns the byte count or -1.
static long decode64(const char *s, size_t n, uint8_t *out) {
  if (n % 4)
    return -1;
  long k = 0;
  for (size_t i = 0; i < n; i += 4) {
    int v[4];
    for (int j = 0; j < 4; ++j)
      v[j] = s[i + j] == '=' && i + 4 == n && j >= 2 ? -2 : b64(s[i + j]);
    if (v[0] < 0 || v[1] < 0 || v[2] == -1 || v[3] == -1 || (v[2] == -2 && v[3] != -2))
      return -1;
    out[k++] = (uint8_t)(v[0] << 2 | v[1] >> 4);
    if (v[2] >= 0)
      out[k++] = (uint8_t)((v[1] & 15) << 4 | v[2] >> 2);
    if (v[3] >= 0)
      out[k++] = (uint8_t)((v[2] & 3) << 6 | v[3]);
  }
  return k;
}

static int read_settings(qt_tokenizer *t, const json_t *builder, char *error, size_t size) {
  const json_t *effort = json_object_get(builder, "reasoning_effort");
  if (!json_is_object(effort))
    return 0; // no reasoning settings: chat renders none
  const json_t *values = json_object_get(effort, "values");
  const char *def = json_string_value(json_object_get(effort, "default"));
  const char *type = json_string_value(json_object_get(effort, "type"));
  if (!type || strcmp(type, "enum") || !json_is_array(values))
    return qt_fail(error, size, "tekken.json: model_settings_builder.reasoning_effort is not an enum");
  size_t i, n = 0;
  json_t *v;
  json_array_foreach(values, i, v) {
    const char *name = json_string_value(v);
    if (!name || strchr(name, ',') || n + strlen(name) + 2 > sizeof t->tekken_efforts)
      return qt_fail(error, size, "tekken.json: unreadable reasoning_effort values");
    n += (size_t)snprintf(t->tekken_efforts + n, sizeof t->tekken_efforts - n, "%s%s",
                          n ? "," : "", name);
  }
  if (def && strlen(def) < sizeof t->tekken_effort_default)
    snprintf(t->tekken_effort_default, sizeof t->tekken_effort_default, "%s", def);
  t->tekken_settings = 1;
  return 0;
}

typedef struct {
  const uint8_t *s;
  size_t n;
} span;

// Fills t from ns special names (IDs from 0) and count token byte strings in
// rank order (IDs from ns).
static int build(qt_tokenizer *t, const char *path, const span *specials, uint32_t ns,
                 const span *tokens, uint32_t count, char *error, size_t size) {
  uint32_t nv = ns + count;
  size_t pool = 0;
  for (uint32_t i = 0; i < ns; ++i)
    pool += specials[i].n;
  for (uint32_t r = 0; r < count; ++r)
    pool += tokens[r].n;
  t->tekken = 1;
  t->base = ns;
  t->vocab = nv;
  t->offsets = calloc((size_t)nv + 1, sizeof *t->offsets);
  t->pool = malloc(pool + 1);
  t->mask = (1u << QT_TABLE_BITS) - 1;
  while (t->mask < 2 * nv)
    t->mask = t->mask * 2 + 1;
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  t->special_ids = calloc(ns, sizeof *t->special_ids);
  if (!t->offsets || !t->pool || !t->table || !t->special_ids)
    return qt_fail(error, size, "out of memory");
  uint64_t used = 0;
  for (uint32_t id = 0; id < nv; ++id) {
    span s = id < ns ? specials[id] : tokens[id - ns];
    memcpy(t->pool + used, s.s, s.n);
    t->offsets[id] = used;
    used += s.n;
    t->offsets[id + 1] = used;
    if (id < ns) {
      t->special_ids[id] = id;
      continue;
    }
    if (qt_rank(t, t->pool + t->offsets[id], s.n) != QT_NO_RANK)
      return qt_fail(error, size, "%s: duplicate token bytes at rank %u", path, id - ns);
    uint64_t i = qt_hash(t->pool + t->offsets[id], s.n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }
  t->special_count = ns;
  // tiktoken needs every single byte as a rank.
  for (unsigned c = 0; c < 256; ++c) {
    uint8_t byte = (uint8_t)c;
    if (qt_rank(t, &byte, 1) == QT_NO_RANK)
      return qt_fail(error, size, "%s: byte %u has no rank", path, c);
  }
  return 0;
}

int qt_load_tekken(qt_tokenizer *t, const char *path, char *error, size_t size) {
  json_error_t je;
  // token_str holds an escaped NUL for byte 0; only token_bytes is read.
  json_t *root = qd_read_json_file(path, JSON_ALLOW_NUL, &je);
  if (!root)
    return qt_fail(error, size, "cannot read %s: %s", path, je.text);
  int st = 0;
  const json_t *config = json_object_get(root, "config");
  const json_t *vocab = json_object_get(root, "vocab");
  const json_t *specials = json_object_get(root, "special_tokens");
  const char *pattern = json_string_value(json_object_get(config, "pattern"));
  const char *version = json_string_value(json_object_get(config, "version"));
  json_int_t total = json_integer_value(json_object_get(config, "default_vocab_size"));
  json_int_t nspecial = json_integer_value(json_object_get(config, "default_num_special_tokens"));
  int single_digit = 0;
  if (!pattern || !version || !json_is_array(vocab) || !json_is_array(specials))
    st = qt_fail(error, size, "%s: not a tekken.json (config, vocab, special_tokens)", path);
  else if (!match_pattern(pattern, &single_digit))
    st = qt_fail(error, size,
                 "%s: config.pattern is not the v13/v15 pre-tokenizer this tokenizer implements",
                 path);
  else if (nspecial < 1 || nspecial > 65536 || total <= nspecial || total > (1 << 22) ||
           (size_t)(total - nspecial) > json_array_size(vocab) ||
           json_array_size(specials) > (size_t)nspecial)
    st = qt_fail(error, size, "%s: inconsistent vocabulary sizes", path);
  if (st) {
    json_decref(root);
    return -1;
  }
  t->tekken_single_digit = single_digit;
  uint32_t ns = (uint32_t)nspecial, nv = (uint32_t)total;
  snprintf(t->tekken_version, sizeof t->tekken_version, "%s", version);
  // Filler names, then each token's bytes.
  enum { FILLER = 24 };
  size_t pool = (size_t)ns * FILLER;
  for (uint32_t r = 0; r < nv - ns; ++r) {
    const char *b = json_string_value(json_object_get(json_array_get(vocab, r), "token_bytes"));
    pool += b ? strlen(b) : 0;
  }
  uint8_t *bytes = malloc(pool + 1);
  span *spans = calloc(nv, sizeof *spans);
  if (!bytes || !spans)
    st = qt_fail(error, size, "out of memory");
  for (uint32_t id = 0; id < ns && !st; ++id) {
    const json_t *entry = json_array_get(specials, id);
    const char *name = json_string_value(json_object_get(entry, "token_str"));
    if (!entry) {
      name = (char *)bytes + (size_t)id * FILLER;
      snprintf((char *)name, FILLER, "<SPECIAL_%u>", id); // Tekkenizer's filler names
    } else if (json_integer_value(json_object_get(entry, "rank")) != id || !name ||
               strlen(name) > 23) {
      st = qt_fail(error, size, "%s: special token %u is out of order or unreadable", path, id);
      break;
    }
    spans[id] = (span){(const uint8_t *)name, strlen(name)};
  }
  size_t used = (size_t)ns * FILLER;
  for (uint32_t r = 0; r < nv - ns && !st; ++r) {
    const json_t *entry = json_array_get(vocab, r);
    const char *b = json_string_value(json_object_get(entry, "token_bytes"));
    long n = b && json_integer_value(json_object_get(entry, "rank")) == r
                 ? decode64(b, strlen(b), bytes + used)
                 : -1;
    if (n <= 0) {
      st = qt_fail(error, size, "%s: vocab entry %u is out of order or unreadable", path, r);
      break;
    }
    spans[ns + r] = (span){bytes + used, (size_t)n};
    used += (size_t)n;
  }
  if (!st)
    st = build(t, path, spans, ns, spans + ns, nv - ns, error, size);
  if (!st)
    st = read_settings(t, json_object_get(root, "model_settings_builder"), error, size);
  free(spans);
  free(bytes);
  json_decref(root);
  return st;
}

// Decodes ByteLevel text into out. The byte count, or -1 for a character
// outside the alphabet.
static long byte_level(const int16_t byte_of[324], const char *text, uint8_t *out) {
  size_t len = strlen(text), w;
  long n = 0;
  for (size_t i = 0; i < len; i += w) {
    uint32_t c = qt_next_utf8((const uint8_t *)text, len, i, &w);
    if (c >= 324 || byte_of[c] < 0)
      return -1;
    out[n++] = (uint8_t)byte_of[c];
  }
  return n;
}

// The tokenizer.json an MLX export writes from tekken.json: the special
// tokens as added tokens from ID 0, every other token at its rank past them in
// ByteLevel text, and the same pattern. It leaves out the reasoning settings,
// which are the release's: low, high and max, high by default.
int qt_load_tekken_hf(qt_tokenizer *t, const char *path, char *error, size_t size) {
  json_error_t je;
  json_t *root = qd_read_json_file(path, JSON_ALLOW_NUL, &je);
  if (!root)
    return qt_fail(error, size, "cannot read %s: %s", path, je.text);
  const json_t *model = json_object_get(root, "model");
  const json_t *vocab = json_object_get(model, "vocab");
  const json_t *added = json_object_get(root, "added_tokens");
  const json_t *stages = json_object_get(json_object_get(root, "pre_tokenizer"), "pretokenizers");
  const json_t *split = json_array_get(stages, 0), *bytelevel = json_array_get(stages, 1);
  const char *pattern =
      json_string_value(json_object_get(json_object_get(split, "pattern"), "Regex"));
  const char *behavior = json_string_value(json_object_get(split, "behavior"));
  const char *kind = json_string_value(json_object_get(bytelevel, "type"));
  const json_t *normalizer = json_object_get(root, "normalizer");
  int st = 0, single_digit = 0;
  if (!json_is_object(vocab) || !json_is_true(json_object_get(model, "ignore_merges")) ||
      json_array_size(stages) != 2 || !match_pattern(pattern, &single_digit) || !behavior ||
      strcmp(behavior, "Isolated") || !json_is_false(json_object_get(split, "invert")) || !kind ||
      strcmp(kind, "ByteLevel") || !json_is_false(json_object_get(bytelevel, "use_regex")) ||
      !json_is_false(json_object_get(bytelevel, "add_prefix_space")) ||
      (normalizer && !json_is_null(normalizer)))
    st = qt_fail(error, size,
                 "%s: not a tokenizer.json made from a v13/v15 tekken.json (its pattern, "
                 "ByteLevel text and ignore_merges)",
                 path);
  else {
    t->tekken_single_digit = single_digit;
    st = qt_load_tekken_vocab(t, path, vocab, added, error, size);
  }
  json_decref(root);
  return st;
}

int qt_load_tekken_vocab(qt_tokenizer *t, const char *path, const json_t *vocab,
                         const json_t *added, char *error, size_t size) {
  size_t total = json_object_size(vocab), ns = json_array_size(added);
  if (!ns || ns > 65536 || total <= ns || total > QT_MAX_VOCAB)
    return qt_fail(error, size, "%s: inconsistent vocabulary sizes", path);
  size_t pool = 0;
  const char *key;
  json_t *v;
  json_object_foreach((json_t *)vocab, key, v)
    pool += strlen(key);
  uint8_t *bytes = malloc(pool + 1);
  span *spans = calloc(total, sizeof *spans);
  int st = 0;
  if (!bytes || !spans)
    st = qt_fail(error, size, "out of memory");
  int settings = 0;
  for (size_t i = 0; i < ns && !st; ++i) {
    const json_t *entry = json_array_get(added, i);
    const char *name = json_string_value(json_object_get(entry, "content"));
    const json_t *id = json_object_get(entry, "id");
    if (!json_is_integer(id) || json_integer_value(id) != (json_int_t)i || !name || !*name)
      st = qt_fail(error, size, "%s: added token %zu is out of order or unreadable", path, i);
    else
      spans[i] = (span){(const uint8_t *)name, strlen(name)};
    settings |= name && !strcmp(name, "[MODEL_SETTINGS]");
  }
  // The ByteLevel alphabet: printable bytes stand for themselves, the others
  // take the characters from 256 on.
  int16_t byte_of[324];
  memset(byte_of, -1, sizeof byte_of);
  for (int b = 0, extra = 256; b < 256; ++b) {
    int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    byte_of[printable ? b : extra++] = (int16_t)b;
  }
  size_t used = 0;
  if (!st)
    json_object_foreach((json_t *)vocab, key, v) {
      json_int_t id = json_is_integer(v) ? json_integer_value(v) : -1;
      if (id >= 0 && id < (json_int_t)ns)
        continue; // named by added_tokens
      long n = id < 0 || id >= (json_int_t)total || spans[id].s
                   ? -1
                   : byte_level(byte_of, key, bytes + used);
      if (n <= 0) {
        st = qt_fail(error, size, "%s: vocab entry %lld is repeated or unreadable", path,
                     (long long)id);
        break;
      }
      spans[id] = (span){bytes + used, (size_t)n};
      used += (size_t)n;
    }
  for (size_t id = ns; id < total && !st; ++id)
    if (!spans[id].s)
      st = qt_fail(error, size, "%s: no token has ID %zu", path, id);
  if (!st)
    st = build(t, path, spans, (uint32_t)ns, spans + ns, (uint32_t)(total - ns), error, size);
  if (!st && settings) {
    t->tekken_settings = 1;
    if (t->format == QD_ARCH_MISTRAL4) {
      snprintf(t->tekken_efforts, sizeof t->tekken_efforts, "none,high");
      snprintf(t->tekken_effort_default, sizeof t->tekken_effort_default, "none");
    } else {
      snprintf(t->tekken_efforts, sizeof t->tekken_efforts, "low,high,max");
      snprintf(t->tekken_effort_default, sizeof t->tekken_effort_default, "high");
    }
  }
  free(spans);
  free(bytes);
  return st;
}

// ---- Pre-tokenizer ---------------------------------------------------------------
//
// The end of the pattern's match at i, tried in the pattern's order:
//   1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))   (4. \p{N}{1,2} is never reached)
//   5.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   6. \s*[\r\n]+   7. \s+(?!\S)   8. \s+
// qt_upper holds Lu and Lt, qt_lower Ll; QT_OTHER_L is Lm and Lo.

enum {
  T_UPPER = QT_UPPER | QT_OTHER_L | QT_MARK, // Lu Lt Lm Lo M
  T_LOWER = QT_LOWER | QT_OTHER_L | QT_MARK, // Ll Lm Lo M
};

static int prefix_class(unsigned c) { return !(c & (QT_NEWLINE | QT_LETTER | QT_NUMBER)); }

// Alternative 1 after the optional prefix: the backtracking of U* before W+.
size_t qt_upper_then_lower(qt_text t, size_t j) {
  size_t k = j, w, last = 0, last_w = 0;
  int found = 0;
  unsigned c;
  while (k < t.len && ((c = qt_class_at(t, k, &w)) & T_UPPER)) {
    if (c & T_LOWER)
      last = k, last_w = w, found = 1;
    k += w;
  }
  if (k < t.len && (qt_class_at(t, k, &w) & T_LOWER))
    return qt_run(t, k, T_LOWER);
  // U* gives back characters until one of them can start W+. Everything after
  // the last such character is upper-only, so W+ takes just that one.
  return found ? last + last_w : 0;
}

// Alternative 2 after the optional prefix: U+ then W*.
static size_t upper_run(qt_text t, size_t j) {
  size_t k = qt_run(t, j, T_UPPER);
  return k > j ? qt_run(t, k, T_LOWER) : 0;
}

size_t qt_piece_end_tekken_digits(qt_text t, size_t i, int single_digit) {
  const uint8_t *s = t.s;
  size_t w0, w;
  unsigned c0 = qt_class_at(t, i, &w0);
  int prefix = prefix_class(c0);
  size_t end;
  if (prefix && (end = qt_upper_then_lower(t, i + w0)))
    return end;
  if ((end = qt_upper_then_lower(t, i)))
    return end;
  if (prefix && (end = upper_run(t, i + w0)))
    return end;
  if ((end = upper_run(t, i)))
    return end;
  if (c0 & QT_NUMBER) {
    if (single_digit)
      return i + w0;
    // \p{N}{1,3} groups from the right, so only a run's first piece is short.
    // A digit before i means the previous piece ended inside this run and the
    // rest is whole groups of three: no need to rescan it (that would make a
    // long number quadratic).
    if (i > 0) {
      size_t p = i - 1;
      while (p > 0 && (s[p] & 0xC0) == 0x80)
        --p;
      if (qt_class_at(t, p, &w) & QT_NUMBER) {
        size_t k = i;
        for (int n = 0; n < 3; ++n) {
          qt_class_at(t, k, &w);
          k += w;
        }
        return k;
      }
    }
    size_t run = 0, k = i;
    while (k < t.len && (qt_class_at(t, k, &w) & QT_NUMBER))
      ++run, k += w;
    size_t take = run % 3 ? run % 3 : 3;
    for (k = i; take--;) {
      qt_class_at(t, k, &w);
      k += w;
    }
    return k;
  }
  //  ?[^\s\p{L}\p{N}]+[\r\n/]*
  size_t j = i + (s[i] == ' ');
  for (int pass = 0; pass < 2; ++pass, j = i) {
    if (j < t.len && !(qt_class_at(t, j, &w) & (QT_SPACE | QT_LETTER | QT_NUMBER))) {
      while (j < t.len && !(qt_class_at(t, j, &w) & (QT_SPACE | QT_LETTER | QT_NUMBER)))
        j += w;
      while (j < t.len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/'))
        ++j;
      return j;
    }
    if (j == i)
      break;
  }
  // Whitespace: \s*[\r\n]+, then \s+(?!\S), then \s+.
  end = qt_run(t, i, QT_SPACE);
  if (end == i)
    return i + w0;
  size_t last_newline = 0, last = i;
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
  return last;
}

size_t qt_piece_end_tekken(qt_text t, size_t i) { return qt_piece_end_tekken_digits(t, i, 0); }

int qt_is_control(const qt_tokenizer *t, uint32_t id) { return t->tekken && id < t->base; }

int qt_tekken_settings(const qt_tokenizer *t) { return t->tekken && t->tekken_settings; }

int qt_tekken_accepts_effort(const qt_tokenizer *t, const char *value) {
  size_t n = strlen(value);
  for (const char *p = t->tekken_efforts; *p;) {
    const char *end = strchr(p, ',');
    size_t len = end ? (size_t)(end - p) : strlen(p);
    if (len == n && !memcmp(p, value, n))
      return 1;
    p += len + (end != NULL);
  }
  return 0;
}
