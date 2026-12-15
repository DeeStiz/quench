// BPE tokenizer (tiktoken, Hugging Face ByteLevel and Unicode). See tokenizer.h.
#include "tokenizer.h"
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

enum { TABLE_BITS = 19, MERGE_BITS = 20, NO_RANK = UINT32_MAX };

typedef struct {
  uint64_t pair; // ((uint64_t)left << 32) | right; UINT64_MAX = empty
  uint32_t rank;
  uint32_t merged;
} hf_merge;

struct qt_tokenizer {
  int format;        // QT_FORMAT_*
  int ignore_merges; // use an existing whole-piece token before BPE
  uint32_t base, vocab;
  uint8_t *pool;     // every token's bytes
  uint64_t *offsets; // vocab + 1 offsets into pool
  uint32_t *table;   // open addressing: id + 1, or 0 for empty
  uint32_t mask;
  // HuggingFace BPE merge table (used when merges != NULL):
  hf_merge *merges;
  uint32_t merge_mask;
  uint32_t byte_id[256];
  uint8_t *decoded;
  size_t *decoded_offsets;
  uint32_t *special_ids;
  uint32_t special_count;
  enum { HF_NFC_NONE, HF_NFC_LETTERS, HF_NFC_MARKS } hf_nfc;
  uint32_t *added_table, added_mask;
  size_t added_max_len;
};

static int fail(char *error, size_t size, const char *format, ...) {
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

static uint64_t hash(const uint8_t *s, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ s[i]) * 1099511628211ull;
  return h ^ (h >> 29);
}

// The rank of a byte string among the base tokens, or NO_RANK.
static uint32_t rank(const qt_tokenizer *t, const uint8_t *s, size_t n) {
  for (uint64_t i = hash(s, n) & t->mask;; i = (i + 1) & t->mask) {
    uint32_t entry = t->table[i];
    if (!entry)
      return NO_RANK;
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

// The two NFC ByteLevel Qwen split variants, not the case-aware HF splitter.
static int hf_nfc_mode(json_t *root) {
  static const char letters[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  static const char marks[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  const char *norm = json_string_value(json_object_get(json_object_get(root, "normalizer"), "type"));
  if (!norm || strcmp(norm, "NFC"))
    return HF_NFC_NONE;
  json_t *stages = json_object_get(json_object_get(root, "pre_tokenizer"), "pretokenizers");
  json_t *split = json_array_get(stages, 0), *byte = json_array_get(stages, 1);
  const char *mode = json_string_value(json_object_get(split, "behavior"));
  const char *regex = json_string_value(json_object_get(json_object_get(split, "pattern"), "Regex"));
  const char *kind = json_string_value(json_object_get(byte, "type"));
  if (json_array_size(stages) != 2 || !mode || strcmp(mode, "Isolated") ||
      !json_is_false(json_object_get(split, "invert")) || !kind || strcmp(kind, "ByteLevel") ||
      !json_is_false(json_object_get(byte, "use_regex")) ||
      !json_is_false(json_object_get(byte, "add_prefix_space")) || !regex)
    return -1;
  return !strcmp(regex, letters) ? HF_NFC_LETTERS : !strcmp(regex, marks) ? HF_NFC_MARKS : -1;
}

static int gemma_layout(json_t *root) {
  json_t *norm = json_object_get(root, "normalizer");
  json_t *split = json_object_get(root, "pre_tokenizer");
  json_t *model = json_object_get(root, "model");
  const char *kind, *space, *replacement, *stage, *pattern, *behavior, *type;
  return !json_unpack(norm, "{s:s,s:{s:s},s:s}", "type", &kind, "pattern",
                      "String", &space, "content", &replacement) &&
         !json_unpack(split, "{s:s,s:{s:s},s:s}", "type", &stage, "pattern",
                      "String", &pattern, "behavior", &behavior) &&
         !json_unpack(model, "{s:s}", "type", &type) && !strcmp(type, "BPE") &&
         !strcmp(kind, "Replace") && !strcmp(space, " ") &&
         !strcmp(replacement, "▁") && !strcmp(stage, "Split") &&
         !strcmp(pattern, " ") && !strcmp(behavior, "MergedWithPrevious") &&
         json_is_false(json_object_get(split, "invert"));
}

static int load_hf_bpe(qt_tokenizer *t, const char *path, char *error,
                       size_t size) {
  // Build GPT-2 ByteLevel unicode-to-byte inverse table (codepoints 0..323).
  int16_t u2b[324];
  for (int i = 0; i < 324; ++i)
    u2b[i] = -1;
  uint8_t present[256] = {0};
  for (int b = 33; b <= 126; ++b)
    u2b[b] = (int16_t)b, present[b] = 1;
  for (int b = 161; b <= 172; ++b)
    u2b[b] = (int16_t)b, present[b] = 1;
  for (int b = 174; b <= 255; ++b)
    u2b[b] = (int16_t)b, present[b] = 1;
  int extra = 256;
  for (int b = 0; b < 256; ++b)
    if (!present[b])
      u2b[extra++] = (int16_t)b;

  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    return fail(error, size, "cannot parse %s: %s", path,
                root ? "not an object" : je.text);
  }
  json_t *model = json_object_get(root, "model");
  json_t *vocab = json_is_object(model) ? json_object_get(model, "vocab") : NULL;
  json_t *merges = json_is_object(model) ? json_object_get(model, "merges") : NULL;
  json_t *added = json_object_get(root, "added_tokens");
  if (!json_is_object(vocab) || !json_is_array(merges)) {
    json_decref(root);
    return fail(error, size, "%s: expected BPE model.vocab and model.merges", path);
  }

  uint32_t max_id = 0, base_max = 0;
  size_t pool_need = 0;
  const char *key;
  json_t *val;
  json_object_foreach(vocab, key, val) {
    uint32_t id = (uint32_t)json_integer_value(val);
    if (id >= base_max)
      base_max = id + 1;
    pool_need += strlen(key);
  }
  max_id = base_max;
  size_t n_added = json_is_array(added) ? json_array_size(added) : 0;
  for (size_t i = 0; i < n_added; ++i) {
    json_t *a = json_array_get(added, i);
    uint32_t id = (uint32_t)json_integer_value(json_object_get(a, "id"));
    const char *c = json_string_value(json_object_get(a, "content"));
    if (id >= max_id)
      max_id = id + 1;
    if (c)
      pool_need += strlen(c);
  }

  int gemma = t->format == QT_FORMAT_GEMMA4;
  if (gemma && (!gemma_layout(root) || max_id != 262144 ||
                json_object_size(vocab) != max_id ||
                !json_is_true(json_object_get(model, "byte_fallback")) ||
                json_array_size(merges) != 514906)) {
    json_decref(root);
    return fail(error, size, "%s: unsupported Gemma 4 BPE layout", path);
  }
  int nfc = gemma ? HF_NFC_NONE : hf_nfc_mode(root);
  if (nfc < 0 || n_added >= (1u << TABLE_BITS)) {
    json_decref(root);
    return fail(error, size, "%s: unsupported HF pretokenizer or too many added tokens", path);
  }
  t->hf_nfc = nfc == HF_NFC_LETTERS ? HF_NFC_LETTERS : nfc == HF_NFC_MARKS ? HF_NFC_MARKS : HF_NFC_NONE;
  t->ignore_merges = t->format == QT_FORMAT_NEMOTRON_H &&
                      json_is_true(json_object_get(model, "ignore_merges"));
  t->base = base_max;
  t->vocab = max_id;
  t->mask = (1u << TABLE_BITS) - 1;
  t->merge_mask = (1u << MERGE_BITS) - 1;
  t->offsets = calloc((size_t)t->vocab + 1, sizeof *t->offsets);
  t->pool = malloc(pool_need + 64);
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  t->merges = malloc(((size_t)t->merge_mask + 1) * sizeof *t->merges);
  t->special_ids = calloc(n_added ? n_added : 1, sizeof *t->special_ids);
  if (!t->offsets || !t->pool || !t->table || !t->merges || !t->special_ids) {
    json_decref(root);
    return fail(error, size, "out of memory");
  }
  for (size_t i = 0; i <= t->merge_mask; ++i)
    t->merges[i].pair = UINT64_MAX;
  for (int b = 0; b < 256; ++b)
    t->byte_id[b] = NO_RANK;

  // Decode ByteLevel strings in ID order via temporary arrays.
  const char **by_id = calloc(t->vocab, sizeof *by_id);
  uint8_t *is_raw = calloc(t->vocab, 1);
  if (!by_id || !is_raw) {
    free(by_id);
    free(is_raw);
    json_decref(root);
    return fail(error, size, "out of memory");
  }
  json_object_foreach(vocab, key, val) {
    uint32_t id = (uint32_t)json_integer_value(val);
    if (id < t->vocab)
      by_id[id] = key;
  }
  for (size_t i = 0; i < n_added; ++i) {
    json_t *a = json_array_get(added, i);
    uint32_t id = (uint32_t)json_integer_value(json_object_get(a, "id"));
    const char *c = json_string_value(json_object_get(a, "content"));
    if (t->hf_nfc && (!c || c[0] != '<' || strlen(c) < 3 || strchr(c, '>') != c + strlen(c) - 1 ||
        json_is_true(json_object_get(a, "single_word")) || json_is_true(json_object_get(a, "lstrip")) ||
        json_is_true(json_object_get(a, "rstrip")) || json_is_true(json_object_get(a, "normalized")))) {
      free(by_id);
      free(is_raw);
      json_decref(root);
      return fail(error, size, "%s: unsupported NFC tokenizer added token", path);
    }
    if (id < t->vocab && c) {
      by_id[id] = c;
      is_raw[id] = 1;
      t->special_ids[t->special_count++] = id;
    }
  }

  uint64_t used = 0;
  for (uint32_t id = 0; id < t->vocab; ++id) {
    t->offsets[id] = used;
    const char *s = by_id[id];
    if (!s) {
      t->offsets[id + 1] = used;
      continue;
    }
    if (is_raw[id] || gemma) {
      size_t n = strlen(s);
      memcpy(t->pool + used, s, n);
      used += n;
    } else {
      const uint8_t *p = (const uint8_t *)s;
      size_t slen = strlen(s);
      for (size_t j = 0; j < slen;) {
        uint32_t cp;
        size_t w;
        if (p[j] < 0x80) {
          cp = p[j]; w = 1;
        } else if ((p[j] & 0xE0) == 0xC0 && j + 1 < slen) {
          cp = ((uint32_t)(p[j] & 0x1F) << 6) | (p[j + 1] & 0x3F); w = 2;
        } else if ((p[j] & 0xF0) == 0xE0 && j + 2 < slen) {
          cp = ((uint32_t)(p[j] & 0x0F) << 12) | ((uint32_t)(p[j + 1] & 0x3F) << 6) | (p[j + 2] & 0x3F); w = 3;
        } else {
          cp = p[j]; w = 1;
        }
        t->pool[used++] = (cp < 324 && u2b[cp] >= 0) ? (uint8_t)u2b[cp] : p[j];
        j += w;
      }
      size_t blen = (size_t)(used - t->offsets[id]);
      if (blen == 1 && t->byte_id[t->pool[t->offsets[id]]] == NO_RANK)
        t->byte_id[t->pool[t->offsets[id]]] = id;
    }
    t->offsets[id + 1] = used;
  }
  free(by_id);
  free(is_raw);

  // For NFC tokenizers, exact lookup also serves the large music-token alphabet.
  if (t->hf_nfc && t->special_count) {
    uint32_t cap = 1;
    while (cap / 2 < t->special_count)
      cap *= 2;
    t->added_table = calloc(cap, sizeof *t->added_table);
    if (!t->added_table) {
      json_decref(root);
      return fail(error, size, "out of memory");
    }
    t->added_mask = cap - 1;
    for (size_t j = 0; j < t->special_count; ++j) {
      uint32_t id = t->special_ids[j];
      size_t n;
      const uint8_t *name = qt_bytes(t, id, &n);
      if (n > t->added_max_len)
        t->added_max_len = n;
      uint64_t i = hash(name, n) & t->added_mask;
      while (t->added_table[i])
        i = (i + 1) & t->added_mask;
      t->added_table[i] = id + 1;
    }
  }

  // Hash base vocab bytes -> id.
  for (uint32_t id = 0; id < t->base; ++id) {
    uint64_t start = t->offsets[id];
    size_t n = (size_t)(t->offsets[id + 1] - start);
    if (!n)
      continue;
    uint64_t i = hash(t->pool + start, n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }

  // Build (left_id, right_id) -> (merge_rank, merged_id) hash table.
  size_t n_merges = json_array_size(merges);
  uint8_t dec_l[512], dec_r[512], dec_both[1024];
  for (size_t m = 0; m < n_merges; ++m) {
    json_t *entry = json_array_get(merges, m);
    const char *ls = NULL, *rs = NULL;
    char split_buf[1024];
    if (json_is_array(entry) && json_array_size(entry) == 2) {
      ls = json_string_value(json_array_get(entry, 0));
      rs = json_string_value(json_array_get(entry, 1));
    } else if (json_is_string(entry)) {
      const char *str = json_string_value(entry);
      const char *sp = strchr(str, ' ');
      if (sp && strlen(str) < sizeof split_buf) {
        size_t ll = (size_t)(sp - str);
        memcpy(split_buf, str, ll);
        split_buf[ll] = 0;
        strcpy(split_buf + ll + 1, sp + 1);
        ls = split_buf;
        rs = split_buf + ll + 1;
      }
    }
    if (!ls || !rs)
      continue;
    size_t nl = 0, nr = 0;
    if (gemma) {
      nl = strlen(ls);
      nr = strlen(rs);
      if (nl > sizeof dec_l || nr > sizeof dec_r)
        continue;
      memcpy(dec_l, ls, nl);
      memcpy(dec_r, rs, nr);
    } else {
      for (const uint8_t *p = (const uint8_t *)ls; *p && nl < sizeof dec_l;) {
        uint32_t cp;
        if (*p < 0x80)
          cp = *p++;
        else if ((*p & 0xE0) == 0xC0 && p[1]) {
          cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
          p += 2;
        } else
          cp = *p++;
        dec_l[nl++] =
            (cp < 324 && u2b[cp] >= 0) ? (uint8_t)u2b[cp] : (uint8_t)cp;
      }
      for (const uint8_t *p = (const uint8_t *)rs; *p && nr < sizeof dec_r;) {
        uint32_t cp;
        if (*p < 0x80)
          cp = *p++;
        else if ((*p & 0xE0) == 0xC0 && p[1]) {
          cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
          p += 2;
        } else
          cp = *p++;
        dec_r[nr++] =
            (cp < 324 && u2b[cp] >= 0) ? (uint8_t)u2b[cp] : (uint8_t)cp;
      }
    }
    if (nl + nr > sizeof dec_both)
      continue;
    memcpy(dec_both, dec_l, nl);
    memcpy(dec_both + nl, dec_r, nr);
    uint32_t lid = rank(t, dec_l, nl);
    uint32_t rid = rank(t, dec_r, nr);
    uint32_t mid = rank(t, dec_both, nl + nr);
    if (lid == NO_RANK || rid == NO_RANK || mid == NO_RANK)
      continue;
    uint64_t pair = ((uint64_t)lid << 32) | rid;
    uint64_t h = (pair ^ (pair >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    uint32_t idx = (uint32_t)(h ^ (h >> 31)) & t->merge_mask;
    while (t->merges[idx].pair != UINT64_MAX && t->merges[idx].pair != pair)
      idx = (idx + 1) & t->merge_mask;
    if (t->merges[idx].pair == UINT64_MAX)
      t->merges[idx] = (hf_merge){pair, (uint32_t)m, mid};
  }
  if (gemma) {
    // Keep the original Unicode entries for BPE and a separate byte view for
    // streaming. Fallback IDs and ordinary single-byte entries may decode
    // alike.
    for (unsigned i = 0; i < 256; ++i) {
      char name[9];
      snprintf(name, sizeof name, "<0x%02X>", i);
      uint32_t id = rank(t, (const uint8_t *)name, 6);
      if (id == NO_RANK) {
        json_decref(root);
        return fail(error, size, "missing Gemma 4 byte fallback %s", name);
      }
      t->byte_id[i] = id;
    }
    if (qt_special(t, "<bos>") != 2 || qt_special(t, "<eos>") != 1 ||
        qt_special(t, "<|turn>") != 105 || qt_special(t, "<turn|>") != 106 ||
        qt_special(t, "<|channel>") != 100 ||
        qt_special(t, "<channel|>") != 101 ||
        qt_special(t, "<|think|>") != 98 ||
        qt_special(t, "<|tool>") != 46 || qt_special(t, "<tool|>") != 47 ||
        qt_special(t, "<|tool_call>") != 48 || qt_special(t, "<tool_call|>") != 49 ||
        qt_special(t, "<|tool_response>") != 50 || qt_special(t, "<tool_response|>") != 51 ||
        qt_special(t, "<|\"|>") != 52 ||
        qt_special(t, "<|image>") != 255999 || qt_special(t, "<|audio>") != 256000 ||
        qt_special(t, "<|image|>") != 258880 || qt_special(t, "<|audio|>") != 258881 ||
        qt_special(t, "<image|>") != 258882 || qt_special(t, "<audio|>") != 258883 ||
        qt_special(t, "<|video|>") != 258884) {
      json_decref(root);
      return fail(error, size, "unexpected Gemma 4 control IDs");
    }
    t->decoded = malloc(used);
    t->decoded_offsets = calloc(t->vocab + 1, sizeof *t->decoded_offsets);
    if (!t->decoded || !t->decoded_offsets) {
      json_decref(root);
      return fail(error, size, "out of memory");
    }
    size_t pos = 0;
    for (uint32_t i = 0; i < t->vocab; ++i) {
      t->decoded_offsets[i] = pos;
      size_t j = t->offsets[i], end = t->offsets[i + 1];
      if (end - j == 6 && !memcmp(t->pool + j, "<0x", 3)) {
        for (unsigned b = 0; b < 256; ++b)
          if (t->byte_id[b] == i) {
            t->decoded[pos++] = (uint8_t)b;
            j = end;
            break;
          }
      }
      while (j < end) {
        if (end - j >= 3 && !memcmp(t->pool + j, "▁", 3)) {
          t->decoded[pos++] = ' ';
          j += 3;
        } else {
          t->decoded[pos++] = t->pool[j++];
        }
      }
    }
    t->decoded_offsets[t->vocab] = pos;
  }
  json_decref(root);
  return 0;
}

static int load(qt_tokenizer *t, const char *directory, char *error,
                size_t size) {
  char path[4096];
  size_t bytes;
  struct stat st;
  snprintf(path, sizeof path, "%s/tiktoken.model", directory);
  if (stat(path, &st) != 0) {
    snprintf(path, sizeof path, "%s/tokenizer.json", directory);
    if (stat(path, &st) == 0) {
      char config_path[4096];
      snprintf(config_path, sizeof config_path, "%s/config.json", directory);
      json_t *cfg = json_load_file(config_path, 0, NULL);
      const char *type = json_string_value(json_object_get(cfg, "model_type"));
      const char *text_type = json_string_value(
          json_object_get(json_object_get(cfg, "text_config"), "model_type"));
      int q35 = (type && (!strcmp(type, "qwen3_5") || !strcmp(type, "qwen3_5_text"))) ||
                (text_type && !strcmp(text_type, "qwen3_5_text")) ||
                (type && !strcmp(type, "fish_omni"));
      int gemma4 =
          (type && (!strcmp(type, "gemma4_unified") || !strcmp(type, "gemma4") ||
                    !strcmp(type, "gemma4_text"))) ||
          (text_type && (!strcmp(text_type, "gemma4_unified_text") ||
                         !strcmp(text_type, "gemma4_text")));
      t->format = type && !strcmp(type, "nemotron_h") ? QT_FORMAT_NEMOTRON_H
                  : gemma4 ? QT_FORMAT_GEMMA4
                  : q35 ? QT_FORMAT_QWEN35 : QT_FORMAT_INKLING2;
      json_decref(cfg);
      return load_hf_bpe(t, path, error, size);
    }
    snprintf(path, sizeof path, "%s/tiktoken.model", directory);
  }
  char *text = read_file(path, &bytes);
  if (!text)
    return fail(error, size, "cannot read %s", path);
  uint32_t lines = 0;
  for (size_t i = 0; i < bytes; ++i)
    lines += text[i] == '\n';
  t->base = 0;
  t->vocab = lines + QT_SPECIALS + 1;
  t->offsets = calloc((size_t)t->vocab + 1, sizeof *t->offsets);
  t->pool = malloc(bytes + (size_t)QT_SPECIALS * 64);
  t->mask = (1u << TABLE_BITS) - 1;
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  if (!t->offsets || !t->pool || !t->table) {
    free(text);
    return fail(error, size, "out of memory");
  }
  uint64_t used = 0;
  const char *s = text;
  int status = 0;
  while (*s) {
    const char *end;
    long n = base64(s, &end, t->pool + used);
    if (n <= 0 || *end != ' ') {
      status = fail(error, size, "invalid line %u in tiktoken.model", t->base);
      break;
    }
    unsigned long id = strtoul(end + 1, (char **)&end, 10);
    if (id != t->base) {
      status = fail(error, size, "tiktoken.model ranks are not contiguous");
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
  for (uint32_t id = 0; id < t->base; ++id) {
    uint64_t start = t->offsets[id];
    const uint8_t *p = t->pool + start;
    size_t n = (size_t)(t->offsets[id + 1] - start);
    if (rank(t, p, n) != NO_RANK)
      return fail(error, size, "duplicate token in tiktoken.model");
    uint64_t i = hash(p, n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }
  // Special tokens: names from added_tokens_decoder, the rest reserved.
  snprintf(path, sizeof path, "%s/tokenizer_config.json", directory);
  json_error_t jerror;
  json_t *config = json_load_file(path, 0, &jerror);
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
    return fail(error, size, "cannot read added_tokens_decoder from %s", path);
  return 0;
}

qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size) {
  qt_tokenizer *t = calloc(1, sizeof *t);
  if (!t) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  if (load(t, directory, error, error_size)) {
    qt_free(t);
    return NULL;
  }
  return t;
}

void qt_free(qt_tokenizer *t) {
  if (!t)
    return;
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
  for (uint64_t i = hash(name, n) & t->added_mask;; i = (i + 1) & t->added_mask) {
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

enum {
  LETTER = 1,
  MARK = 2,
  NUMBER = 4,
  SPACE = 8,
  NEWLINE = 16,
  UPPER = 32,
  LOWER = 64,
  OTHER_L = 128,
};

static unsigned classify(uint32_t c) {
  if (c < 128) {
    if (c >= 'a' && c <= 'z')
      return LETTER | LOWER;
    if (c >= 'A' && c <= 'Z')
      return LETTER | UPPER;
    if (c >= '0' && c <= '9')
      return NUMBER;
    if (c == '\r' || c == '\n')
      return SPACE | NEWLINE;
    if (c == ' ' || (c >= 9 && c <= 13))
      return SPACE;
    return 0;
  }
  unsigned k = 0;
  if (IN(qt_letters, c)) {
    k |= LETTER;
    if (IN(qt_upper, c))
      k |= UPPER;
    else if (IN(qt_lower, c))
      k |= LOWER;
    else
      k |= OTHER_L;
  } else if (IN(qt_marks, c))
    k |= MARK;
  else if (IN(qt_numbers, c))
    k |= NUMBER;
  if (IN(qt_white_space, c))
    k |= SPACE;
  return k;
}

// One UTF-8 code point at s[i] (len bytes in total). Invalid bytes read as
// one-byte U+FFFD.
static uint32_t next(const uint8_t *s, size_t len, size_t i, size_t *width) {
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

typedef struct {
  const uint8_t *s;
  size_t len;
} text;

static unsigned class_at(text t, size_t i, size_t *width) {
  if (i >= t.len) {
    *width = 0;
    return 0;
  }
  return classify(next(t.s, t.len, i, width));
}

static size_t run(text t, size_t i, unsigned want) {
  size_t w;
  while (i < t.len && (class_at(t, i, &w) & want))
    i += w;
  return i;
}

// The end of the pre-tokenizer match at i (pattern in tokenization_qwen4.py):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static size_t piece_end(text t, size_t i, unsigned word) {
  const uint8_t *s = t.s;
  // Contractions; (?i) lets s also match U+017F.
  if (s[i] == '\'' && i + 1 < t.len) {
    size_t w;
    uint32_t c = next(s, t.len, i + 1, &w);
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
  unsigned c0 = class_at(t, i, &w0);
  // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  if (!(c0 & (NEWLINE | LETTER | NUMBER)) &&
      (class_at(t, i + w0, &w1) & word))
    return run(t, i + w0, word);
  if (c0 & word)
    return run(t, i, word);
  if (c0 & NUMBER)
    return i + w0;
  //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  size_t j = i;
  if (s[j] == ' ')
    ++j;
  size_t w;
  unsigned c = class_at(t, j, &w);
  if (j < t.len && !(c & (SPACE | word | NUMBER))) {
    while (j < t.len && !(class_at(t, j, &w) & (SPACE | word | NUMBER)))
      j += w;
    while (j < t.len && (s[j] == '\r' || s[j] == '\n'))
      ++j;
    return j;
  }
  // Whitespace: \s*[\r\n]+, then \s+(?!\S), then \s+.
  size_t end = run(t, i, SPACE), last_newline = 0, last = i;
  for (size_t k = i; k < end; k += w) {
    class_at(t, k, &w);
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

// tiktoken's byte_pair_merge over one piece.
typedef struct {
  size_t start;
  uint32_t rank;
} part;

static int merge(const qt_tokenizer *t, const uint8_t *p, size_t n,
                 qt_ids *out) {
  uint32_t whole = rank(t, p, n);
  if (whole != NO_RANK)
    return qt_ids_push(out, whole);
  part stack[64];
  part *parts = n + 1 <= 64 ? stack : malloc((n + 1) * sizeof *parts);
  if (!parts)
    return -1;
  size_t count = n + 1;
  for (size_t i = 0; i + 1 < n; ++i)
    parts[i] = (part){i, rank(t, p + i, 2)};
  parts[n - 1] = (part){n - 1, NO_RANK};
  parts[n] = (part){n, NO_RANK};
#define PAIR_RANK(i)                                                           \
  ((i) + 3 < count ? rank(t, p + parts[i].start,                               \
                          parts[(i) + 3].start - parts[i].start)               \
                   : NO_RANK)
  for (;;) {
    uint32_t best = NO_RANK;
    size_t at = 0;
    for (size_t i = 0; i + 1 < count; ++i)
      if (parts[i].rank < best) {
        best = parts[i].rank;
        at = i;
      }
    if (best == NO_RANK)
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
    status = qt_ids_push(out, rank(t, p + parts[i].start,
                                   parts[i + 1].start - parts[i].start));
  if (parts != stack)
    free(parts);
  return status;
}

// Optional English contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d) at i.
static size_t match_contraction(text t, size_t i) {
  const uint8_t *s = t.s;
  if (i + 1 >= t.len || s[i] != '\'')
    return i;
  size_t w;
  uint32_t c = next(s, t.len, i + 1, &w);
  uint32_t lo = c < 128 && c >= 'A' && c <= 'Z' ? c + 32 : c;
  if (lo == 's' || lo == 't' || lo == 'm' || lo == 'd' || c == 0x17F)
    return i + 1 + w;
  if (i + 2 < t.len) {
    uint32_t d = s[i + 2] >= 'A' && s[i + 2] <= 'Z' ? s[i + 2] + 32u : s[i + 2];
    if ((lo == 'r' && d == 'e') || (lo == 'v' && d == 'e') ||
        (lo == 'l' && d == 'l'))
      return i + 3;
  }
  return i;
}

// o200k_base pre-tokenizer (Inkling-2-Mini tokenizer.json):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
// | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Nemotron uses the same word/punctuation branches, but no contraction suffix
// and a single digit per piece.
static size_t try_hf_word(text t, size_t p, int branch, int contractions) {
  const unsigned UP = UPPER | OTHER_L | MARK;
  const unsigned LO = LOWER | OTHER_L | MARK;
  if (branch == 1) {
    // UP* LO+
    size_t e1 = run(t, p, UP);
    size_t e2 = run(t, e1, LO);
    if (e2 > e1)
      return contractions ? match_contraction(t, e2) : e2;
    // Check if the final char of [p, e1) belongs to LO (i.e. OTHER_L | MARK).
    if (e1 > p) {
      size_t prev = p, w;
      for (size_t k = p; k < e1; k += w) {
        prev = k;
        class_at(t, k, &w);
      }
      if (class_at(t, prev, &w) & LO)
        return contractions ? match_contraction(t, e1) : e1;
    }
    return 0;
  }
  // branch == 2: UP+ LO*
  size_t e1 = run(t, p, UP);
  if (e1 == p)
    return 0;
  size_t e2 = run(t, e1, LO);
  return contractions ? match_contraction(t, e2) : e2;
}

static size_t piece_end_hf(text t, size_t i, int nemotron) {
  const uint8_t *s = t.s;
  size_t w0;
  unsigned c0 = class_at(t, i, &w0);
  int can_pre = !(c0 & (NEWLINE | LETTER | NUMBER));
  // Branch 1: optional prefix + UP* LO+ + optional contraction
  if (can_pre && i + w0 < t.len) {
    size_t e = try_hf_word(t, i + w0, 1, !nemotron);
    if (e)
      return e;
  }
  {
    size_t e = try_hf_word(t, i, 1, !nemotron);
    if (e)
      return e;
  }
  // Branch 2: optional prefix + UP+ LO* + optional contraction
  if (can_pre && i + w0 < t.len) {
    size_t e = try_hf_word(t, i + w0, 2, !nemotron);
    if (e)
      return e;
  }
  {
    size_t e = try_hf_word(t, i, 2, !nemotron);
    if (e)
      return e;
  }
  // Branch 3: \p{N} (Nemotron) or \p{N}{1,3} (Inkling).
  if (c0 & NUMBER) {
    if (nemotron)
      return i + w0;
    size_t j = i + w0, w;
    for (int k = 1; k < 3 && j < t.len && (class_at(t, j, &w) & NUMBER); ++k)
      j += w;
    return j;
  }
  // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
  size_t j = i;
  if (s[j] == ' ')
    ++j;
  size_t w;
  unsigned c = class_at(t, j, &w);
  if (j < t.len && !(c & (SPACE | LETTER | NUMBER))) {
    while (j < t.len && !(class_at(t, j, &w) & (SPACE | LETTER | NUMBER)))
      j += w;
    while (j < t.len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/'))
      ++j;
    return j;
  }
  // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
  size_t end = run(t, i, SPACE), last_newline = 0, last = i;
  for (size_t k = i; k < end; k += w) {
    class_at(t, k, &w);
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

static inline const hf_merge *lookup_merge(const qt_tokenizer *t, uint32_t l,
                                           uint32_t r) {
  uint64_t pair = ((uint64_t)l << 32) | r;
  uint64_t h = (pair ^ (pair >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  uint32_t idx = (uint32_t)(h ^ (h >> 31)) & t->merge_mask;
  for (;; idx = (idx + 1) & t->merge_mask) {
    if (t->merges[idx].pair == UINT64_MAX)
      return NULL;
    if (t->merges[idx].pair == pair)
      return &t->merges[idx];
  }
}

static int merge_hf(const qt_tokenizer *t, const uint8_t *p, size_t n,
                    qt_ids *out) {
  if (!n)
    return 0;
  if (t->ignore_merges) {
    uint32_t whole = rank(t, p, n);
    if (whole != NO_RANK)
      return qt_ids_push(out, whole);
  }
  uint32_t stack[128];
  uint32_t *ids = n <= 128 ? stack : malloc(n * sizeof *ids);
  if (!ids)
    return -1;
  size_t count = n;
  for (size_t i = 0; i < n; ++i)
    ids[i] = t->byte_id[p[i]];
  while (count > 1) {
    uint32_t best_rank = NO_RANK, best_merged = NO_RANK;
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < count; ++i) {
      const hf_merge *m = lookup_merge(t, ids[i], ids[i + 1]);
      if (m && m->rank < best_rank) {
        best_rank = m->rank;
        best_merged = m->merged;
        best_i = i;
      }
    }
    if (best_rank == NO_RANK)
      break;
    // Merge all non-overlapping adjacent occurrences of the winning pair left-to-right.
    uint32_t l = ids[best_i], r = ids[best_i + 1];
    size_t w = 0;
    for (size_t i = 0; i < count;) {
      if (i + 1 < count && ids[i] == l && ids[i + 1] == r) {
        ids[w++] = best_merged;
        i += 2;
      } else {
        ids[w++] = ids[i++];
      }
    }
    count = w;
  }
  int status = 0;
  for (size_t i = 0; i < count && !status; ++i)
    status = qt_ids_push(out, ids[i]);
  if (ids != stack)
    free(ids);
  return status;
}

static int encode_pieces(const qt_tokenizer *t, const uint8_t *s, size_t len,
                         qt_ids *out) {
  text x = {s, len};
  for (size_t i = 0; i < len;) {
    size_t end = t->merges && !t->hf_nfc
                   ? piece_end_hf(x, i, t->format == QT_FORMAT_NEMOTRON_H)
                   : piece_end(x, i, t->hf_nfc == HF_NFC_LETTERS ? LETTER : LETTER | MARK);
    if (end <= i)
      end = i + 1;
    int st = t->merges ? merge_hf(t, s + i, end - i, out)
                       : merge(t, s + i, end - i, out);
    if (st)
      return -1;
    i = end;
  }
  return 0;
}

// Gemma BPE starts with Unicode scalars, normalizes spaces to U+2581
// and falls back to bytes only for missing scalars. No word boundaries.
// Keep a min-heap of candidate pairs, breaking ties by the left position.
typedef struct {
  uint32_t id, prev, next;
} gemma_symbol;
typedef struct {
  uint32_t pos;
  const hf_merge *m;
} gemma_pair;

static int earlier(gemma_pair a, gemma_pair b) {
  return a.m->rank == b.m->rank ? a.pos < b.pos : a.m->rank < b.m->rank;
}

static void offer_pair(const qt_tokenizer *t, gemma_symbol *s, uint32_t i,
                       gemma_pair *heap, size_t *count) {
  if (i == NO_RANK || s[i].next == NO_RANK)
    return;
  const hf_merge *m = lookup_merge(t, s[i].id, s[s[i].next].id);
  if (!m)
    return;
  gemma_pair pair = {i, m};
  size_t j = ++*count;
  while (j > 1 && earlier(pair, heap[j / 2])) {
    heap[j] = heap[j / 2];
    j /= 2;
  }
  heap[j] = pair;
}

static int gemma_bpe(const qt_tokenizer *t, const uint8_t *p, size_t len,
                     qt_ids *out) {
  if (!len)
    return 0;
  if (len >= UINT32_MAX)
    return -1;
  gemma_symbol *s = malloc(len * sizeof *s);
  // One initial pair per symbol and at most two new pairs per merge.
  gemma_pair *heap = malloc((3 * len + 1) * sizeof *heap);
  int status = -1;
  if (!s || !heap)
    goto done;
  uint32_t n = 0;
  for (size_t i = 0, w; i < len; i += w) {
    uint32_t c = next(p, len, i, &w);
    uint32_t id =
        c == ' ' ? rank(t, (const uint8_t *)"▁", 3) : rank(t, p + i, w);
    if (id != NO_RANK)
      s[n++].id = id;
    else
      for (size_t k = 0; k < w; ++k)
        s[n++].id = t->byte_id[p[i + k]];
  }
  size_t count = 0;
  for (uint32_t i = 0; i < n; ++i) {
    s[i].prev = i ? i - 1 : NO_RANK;
    s[i].next = i + 1 < n ? i + 1 : NO_RANK;
    offer_pair(t, s, i, heap, &count);
  }
  while (count) {
    gemma_pair a = heap[1], last = heap[count--];
    size_t j = 1;
    while (2 * j <= count) {
      size_t child = 2 * j;
      if (child < count && earlier(heap[child + 1], heap[child]))
        ++child;
      if (!earlier(heap[child], last))
        break;
      heap[j] = heap[child];
      j = child;
    }
    heap[j] = last;
    uint32_t i = a.pos, r = s[i].next;
    if (r == NO_RANK || a.m != lookup_merge(t, s[i].id, s[r].id))
      continue;
    s[i].id = a.m->merged;
    s[i].next = s[r].next;
    if (s[i].next != NO_RANK)
      s[s[i].next].prev = i;
    s[r].next = NO_RANK;
    offer_pair(t, s, s[i].prev, heap, &count);
    offer_pair(t, s, i, heap, &count);
  }
  for (uint32_t i = 0; i != NO_RANK; i = s[i].next)
    if (qt_ids_push(out, s[i].id))
      goto done;
  status = 0;
done:
  free(heap);
  free(s);
  return status;
}

static int encode_ordinary(const qt_tokenizer *t, const uint8_t *s, size_t len,
                           qt_ids *out) {
  if (t->format == QT_FORMAT_GEMMA4)
    return gemma_bpe(t, s, len, out);
  if (!t->hf_nfc)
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
  // tokenize it unnormalized. Tokenizers without hf_nfc (Qwen4) are unaffected.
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

int qt_encode(const qt_tokenizer *t, const char *data, size_t len,
              int allow_special, qt_ids *out) {
  const uint8_t *s = (const uint8_t *)data;
  if (!allow_special)
    return encode_ordinary(t, s, len, out);
  size_t start = 0;
  for (size_t i = 0; i < len; ++i) {
    if (s[i] != '<' && !(t->format == QT_FORMAT_NEMOTRON_H && s[i] == '['))
      continue;
    int32_t id = special_at(t, s, len, i);
    if (id < 0)
      continue;
    size_t n;
    if (!qt_bytes(t, (uint32_t)id, &n) || !n || n > len - i)
      return -1;
    if (encode_ordinary(t, s + start, i - start, out) ||
        qt_ids_push(out, (uint32_t)id))
      return -1;
    i += n - 1;
    start = i + 1;
  }
  return encode_ordinary(t, s + start, len - start, out);
}
