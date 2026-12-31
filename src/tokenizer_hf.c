// HuggingFace tokenizer.json loader, ByteLevel BPE and Gemma 4 Unicode BPE.
#include "tokenizer_internal.h"
#include "gguf_model.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The split patterns that qt_piece_end_cased() and piece_end() implement. A file
// with another one is refused, because a similar rule gives slightly wrong tokens.
#define CONTRACTION "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
#define REST(newline) "[\\r\\n" newline "]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
#define LETTERS(digits)                                                                            \
  CONTRACTION "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}" digits "| ?[^\\s\\p{L}\\p{N}]+" REST("")
#define BEFORE "[^\\r\\n\\p{L}\\p{N}]?"
#define UPPER "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]"
#define LOWER "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]"
#define CASED(suffix, digits)                                                                      \
  BEFORE UPPER "*" LOWER "+" suffix "|" BEFORE UPPER "+" LOWER "*" suffix "|\\p{N}" digits         \
               "| ?[^\\s\\p{L}\\p{N}]+" REST("/")
static const char k_letters[] = LETTERS("");
static const char k_marks[] =
    CONTRACTION "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+" REST("");
static const char k_cased[] = CASED(CONTRACTION "?", "{1,3}");
static const char k_tekken[] = CASED("", "");
static const struct {
  const char *regex;
  qt_split split;
} k_splits[] = {
    {k_marks, QT_SPLIT_MARKS},
    {k_letters, QT_SPLIT_LETTERS},
    {LETTERS("{1,3}"), QT_SPLIT_LETTERS_3},
    {k_cased, QT_SPLIT_CASED_3},
    {k_tekken, QT_SPLIT_CASED},
};

static const char *type_of(const json_t *stage) {
  const char *type = json_string_value(json_object_get(stage, "type"));
  return type ? type : "";
}

// Take normalization, split rules and merge options of a ByteLevel BPE from
// the file. 0, or -1 with what isn't supported.
static int read_rules(qt_tokenizer *t, const json_t *root, const char *path, char *error,
                      size_t size) {
  const json_t *normalizer = json_object_get(root, "normalizer");
  const json_t *model = json_object_get(root, "model");
  const json_t *stages = json_object_get(json_object_get(root, "pre_tokenizer"), "pretokenizers");
  const json_t *split = json_array_get(stages, 0), *bytes = json_array_get(stages, 1);
  const char *mode = json_string_value(json_object_get(split, "behavior"));
  const char *regex = json_string_value(json_object_get(json_object_get(split, "pattern"), "Regex"));
  t->nfc = !strcmp(type_of(normalizer), "NFC");
  if (normalizer && !json_is_null(normalizer) && !t->nfc)
    return qt_fail(error, size, "%s: normalizer '%s' is not supported", path, type_of(normalizer));
  if (json_array_size(stages) != 2 || strcmp(type_of(split), "Split") || !regex || !mode ||
      strcmp(mode, "Isolated") || !json_is_false(json_object_get(split, "invert")) ||
      strcmp(type_of(bytes), "ByteLevel") || !json_is_false(json_object_get(bytes, "use_regex")) ||
      !json_is_false(json_object_get(bytes, "add_prefix_space")))
    return qt_fail(error, size,
                   "%s: unsupported pre_tokenizer, expected a Split by a Regex and ByteLevel", path);
  size_t i = 0, n = sizeof k_splits / sizeof *k_splits;
  while (i < n && strcmp(regex, k_splits[i].regex))
    ++i;
  if (i == n)
    return qt_fail(error, size, "%s: unsupported split pattern %s", path, regex);
  t->split = k_splits[i].split;
  static const char *const affixes[] = {"continuing_subword_prefix", "end_of_word_suffix"};
  for (size_t k = 0; k < 2; ++k)
    if (json_string_length(json_object_get(model, affixes[k])))
      return qt_fail(error, size, "%s: %s is not supported", path, affixes[k]);
  t->ignore_merges = json_is_true(json_object_get(model, "ignore_merges"));
  return 0;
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

// 1 for an integer the loader can index its tables with.
static int is_token_id(const json_t *v) {
  return json_is_integer(v) && json_integer_value(v) >= 0 && json_integer_value(v) < QT_MAX_VOCAB;
}

static int load_root(qt_tokenizer *t, json_t *root, const char *path, char *error,
                     size_t size);

int qt_load_hf_bpe(qt_tokenizer *t, const char *path, char *error,
                       size_t size) {
  json_error_t je;
  json_t *root = qd_read_json_file(path, 0, &je);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    return qt_fail(error, size, "cannot parse %s: %s", path,
                root ? "not an object" : je.text);
  }
  return load_root(t, root, path, error, size);
}

// The tokenizer.json object of a ByteLevel BPE, for load_root. Takes the
// references to vocab, merges and added.
static json_t *byte_level_bpe(json_t *vocab, json_t *merges, json_t *added, const char *split,
                              int nfc, int ignore_merges) {
  json_t *root = json_pack(
      "{s:{s:s},s:{s:s,s:[{s:s,s:{s:s},s:s,s:b},{s:s,s:b,s:b,s:b}]},s:{s:s,s:b,s:o,s:o},s:o}",
      "normalizer", "type", "NFC",
      "pre_tokenizer", "type", "Sequence", "pretokenizers",
      "type", "Split", "pattern", "Regex", split, "behavior", "Isolated", "invert", 0,
      "type", "ByteLevel", "add_prefix_space", 0, "trim_offsets", 1, "use_regex", 0,
      "model", "type", "BPE", "ignore_merges", ignore_merges, "vocab", vocab, "merges", merges,
      "added_tokens", added);
  if (!nfc)
    json_object_del(root, "normalizer");
  return root;
}

// A Qwen2 tokenizer shipped as vocab.json + merges.txt (+ the added tokens of
// tokenizer_config.json) with no tokenizer.json: the same NFC normalizer,
// split pattern and ByteLevel BPE that Qwen2TokenizerFast builds from
// those files, assembled as a tokenizer.json object for load_root.
int qt_load_vocab_merges(qt_tokenizer *t, const char *directory, char *error,
                         size_t size) {
  char path[4096];
  json_error_t je;
  snprintf(path, sizeof path, "%s/vocab.json", directory);
  json_t *vocab = qd_read_json_file(path, 0, &je);
  if (!json_is_object(vocab)) {
    json_decref(vocab);
    return qt_fail(error, size, "cannot parse %s", path);
  }
  snprintf(path, sizeof path, "%s/merges.txt", directory);
  FILE *f = fopen(path, "rb");
  json_t *merges = json_array();
  if (!f || !merges) {
    if (f)
      fclose(f);
    json_decref(vocab);
    json_decref(merges);
    return qt_fail(error, size, "cannot read %s", path);
  }
  char *line = NULL;
  size_t cap = 0;
  ssize_t n;
  int bad = 0;
  while (!bad && (n = getline(&line, &cap, f)) > 0) {
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r'))
      line[--n] = 0;
    if (!n || !strncmp(line, "#version", 8))
      continue;
    bad = json_array_append_new(merges, json_string(line)) != 0;
  }
  free(line);
  fclose(f);
  json_t *added = json_array();
  snprintf(path, sizeof path, "%s/tokenizer_config.json", directory);
  json_t *config = qd_read_json_file(path, 0, &je);
  const char *key;
  json_t *val;
  json_object_foreach(json_object_get(config, "added_tokens_decoder"), key, val) {
    json_t *a = json_deep_copy(val);
    char *end;
    long long id = strtoll(key, &end, 10);
    // load_root refuses -1 as it does any other ID out of range.
    bad |= !a || json_object_set_new(a, "id", json_integer(*key && !*end ? id : -1)) ||
           json_array_append_new(added, a);
  }
  json_decref(config);
  json_t *root = bad ? NULL : byte_level_bpe(vocab, merges, added, k_letters, 1, 0);
  if (!root) {
    if (bad) {
      json_decref(vocab);
      json_decref(merges);
      json_decref(added);
    }
    return qt_fail(error, size, "%s: cannot assemble the tokenizer", directory);
  }
  return load_root(t, root, directory, error, size);
}

// The same for Gemma 4's BPE, whose words end with their space (gemma_layout).
static json_t *gemma_bpe(json_t *vocab, json_t *merges, json_t *added) {
  return json_pack("{s:{s:s,s:{s:s},s:s},s:{s:s,s:{s:s},s:s,s:b},s:{s:s,s:b,s:o,s:o},s:o}",
                   "normalizer", "type", "Replace", "pattern", "String", " ", "content", "▁",
                   "pre_tokenizer", "type", "Split", "pattern", "String", " ", "behavior",
                   "MergedWithPrevious", "invert", 0,
                   "model", "type", "BPE", "byte_fallback", 1, "vocab", vocab, "merges", merges,
                   "added_tokens", added);
}

// What tokenizer.ggml.pre says about a ByteLevel BPE: the rest is in the file.
static const struct {
  const char *pre, *split;
  int nfc, ignore_merges;
} k_pre[] = {
    {"qwen2", k_letters, 1, 0},
    {"qwen35", k_marks, 1, 0},
    {"qwen4", k_marks, 0, 1},
    {"llama4", k_cased, 0, 1},   // as in Muse Glimmer's tokenizer.json
    {"inkling2", k_cased, 0, 1}, // as in Inkling-2's, and in some Muse Glimmer files
    {"tekken", k_tekken, 0, 1},
    {"pixtral", k_tekken, 0, 1},
};

typedef struct {
  json_t *vocab, *added;
  const char **text; // by ID, owned by vocab or added
  uint64_t count;
  int tekken, gemma;
} gguf_tokens;

static int add_text(void *context, uint64_t id, const qg_kv *value) {
  gguf_tokens *v = context;
  json_t *number = json_integer((json_int_t)id);
  // The first of two equal texts would lose its ID.
  if (value->type != QG_META_STRING || json_object_get(v->vocab, value->val.str) ||
      json_object_set(v->vocab, value->val.str, number)) {
    json_decref(number);
    return -1;
  }
  json_decref(number);
  v->text[id] = json_object_iter_key(json_object_iter_at(v->vocab, value->val.str));
  return 0;
}

// Control and user-defined tokens are matched whole; unused ones aren't tokens.
static int sort_out(void *context, uint64_t id, const qg_kv *type) {
  enum { NORMAL = 1, CONTROL = 3, USER_DEFINED = 4, UNUSED = 5 };
  gguf_tokens *v = context;
  if (id >= v->count)
    return -1;
  if (v->tekken && type->val.i64 != NORMAL && type->val.i64 != CONTROL)
    return -1;
  // Some Gemma files call <eos> a normal token.
  int whole = type->val.i64 == CONTROL || type->val.i64 == USER_DEFINED ||
              (v->gemma && !strcmp(v->text[id], "<eos>"));
  if (whole && json_array_append_new(v->added, json_pack("{s:I,s:s}", "id", (json_int_t)id,
                                                         "content", v->text[id])))
    return -1;
  if (v->tekken || v->gemma)
    return 0; // These count the control IDs in the vocabulary.
  return whole || type->val.i64 == UNUSED ? json_object_del(v->vocab, v->text[id]) : 0;
}

static int add_merge(void *merges, uint64_t index, const qg_kv *value) {
  (void)index;
  return value->type == QG_META_STRING ? json_array_append_new(merges, json_string(value->val.str))
                                       : -1;
}

int qt_load_gguf(qt_tokenizer *t, const char *directory, char *error, size_t size) {
  qg_file *g = qd_gguf_open(directory, error, size);
  if (!g)
    return -1;
  const qg_kv *model = qg_find_kv(g, "tokenizer.ggml.model"), *pre = qg_find_kv(g, "tokenizer.ggml.pre");
  const qg_kv *tokens = qg_find_kv(g, "tokenizer.ggml.tokens");
  const qg_kv *types = qg_find_kv(g, "tokenizer.ggml.token_type");
  const char *kind = model && model->type == QG_META_STRING ? model->val.str : "";
  const char *rules = pre && pre->type == QG_META_STRING ? pre->val.str : "";
  size_t i = 0, n = sizeof k_pre / sizeof *k_pre;
  while (i < n && strcmp(rules, k_pre[i].pre))
    ++i;
  int tekken = t->quirks & QD_TOK_TEKKEN, gemma = (qt_quirks(t) & QD_TOK_GEMMA_BPE) != 0;
  if (strcmp(kind, gemma ? "gemma4" : "gpt2") ||
      (tekken ? strcmp(rules, "tekken-num3") : !gemma && i == n) ||
      !tokens || tokens->array_len > QT_MAX_VOCAB) {
    int status = qt_fail(error, size, "%s: unsupported GGUF tokenizer '%s' with rules '%s'",
                         directory, kind, rules);
    qg_close(g);
    return status;
  }
  gguf_tokens v = {json_object(), json_array(), calloc(tokens->array_len + 1, sizeof *v.text),
                   tokens->array_len, tekken, gemma};
  // In tekken-num3 a token's ID already gives its rank. GGUF's pair list
  // isn't used by the Tekken pre-tokenizer or the rank-based merge.
  json_t *merges = tekken ? NULL : json_array();
  int bad = !v.vocab || !v.added || !v.text || !types ||
            (tekken && (types->array_type != QG_META_INT32 || types->array_len != v.count)) ||
            qg_each(g, tokens, add_text, &v) || qg_each(g, types, sort_out, &v);
  if (!bad && !tekken)
    bad = !merges || qg_each(g, qg_find_kv(g, "tokenizer.ggml.merges"), add_merge, merges);
  free(v.text);
  qg_close(g);
  if (bad || tekken) {
    int status = bad ? qt_fail(error, size, "%s: cannot read the GGUF tokenizer", directory)
                     : qt_load_tekken_vocab(t, directory, v.vocab, v.added, error, size);
    json_decref(v.vocab);
    json_decref(merges);
    json_decref(v.added);
    return status;
  }
  json_t *root = gemma ? gemma_bpe(v.vocab, merges, v.added)
                       : byte_level_bpe(v.vocab, merges, v.added, k_pre[i].split, k_pre[i].nfc,
                                        k_pre[i].ignore_merges);
  if (!root)
    return qt_fail(error, size, "%s: cannot read the GGUF tokenizer", directory);
  return load_root(t, root, directory, error, size);
}

static int load_root(qt_tokenizer *t, json_t *root, const char *path, char *error,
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

  json_t *model = json_object_get(root, "model");
  json_t *vocab = json_is_object(model) ? json_object_get(model, "vocab") : NULL;
  json_t *merges = json_is_object(model) ? json_object_get(model, "merges") : NULL;
  json_t *added = json_object_get(root, "added_tokens");
  if (!json_object_size(vocab) || !json_is_array(merges)) {
    json_decref(root);
    return qt_fail(error, size, "%s: expected BPE model.vocab and model.merges", path);
  }
  size_t n_added = json_is_array(added) ? json_array_size(added) : 0;

  // Check every ID once: they size and index the tables below.
  int ids_ok = 1;
  uint32_t max_id = 0, base_max = 0;
  size_t pool_need = 0;
  const char *key;
  json_t *val;
  json_object_foreach(vocab, key, val) ids_ok &= is_token_id(val);
  for (size_t i = 0; i < n_added; ++i)
    ids_ok &= is_token_id(json_object_get(json_array_get(added, i), "id"));
  if (!ids_ok) {
    json_decref(root);
    return qt_fail(error, size, "%s: a token ID is not an integer from 0 to %d", path,
                   QT_MAX_VOCAB - 1);
  }
  json_object_foreach(vocab, key, val) {
    uint32_t id = (uint32_t)json_integer_value(val);
    if (id >= base_max)
      base_max = id + 1;
    pool_need += strlen(key);
  }
  max_id = base_max;
  for (size_t i = 0; i < n_added; ++i) {
    json_t *a = json_array_get(added, i);
    uint32_t id = (uint32_t)json_integer_value(json_object_get(a, "id"));
    const char *c = json_string_value(json_object_get(a, "content"));
    if (id >= max_id)
      max_id = id + 1;
    if (c)
      pool_need += strlen(c);
  }

  int gemma = (qt_quirks(t) & QD_TOK_GEMMA_BPE) != 0;
  if (gemma && (!gemma_layout(root) || max_id != 262144 ||
                json_object_size(vocab) != max_id ||
                !json_is_true(json_object_get(model, "byte_fallback")) ||
                json_array_size(merges) != 514906)) {
    json_decref(root);
    return qt_fail(error, size, "%s: unsupported Gemma 4 BPE layout", path);
  }
  if (!gemma && read_rules(t, root, path, error, size)) {
    json_decref(root);
    return -1;
  }
  size_t n_merges = json_array_size(merges);
  if (n_added >= (1u << QT_TABLE_BITS) || n_merges > QT_MAX_MERGES) {
    json_decref(root);
    return qt_fail(error, size, "%s: too many added tokens or merges", path);
  }
  t->base = base_max;
  t->vocab = max_id;
  t->mask = qt_table_mask(t->base, QT_TABLE_BITS);
  t->merge_mask = qt_table_mask(n_merges, QT_MERGE_BITS);
  t->offsets = calloc((size_t)t->vocab + 1, sizeof *t->offsets);
  t->pool = malloc(pool_need + 64);
  t->table = calloc((size_t)t->mask + 1, sizeof *t->table);
  t->merges = malloc(((size_t)t->merge_mask + 1) * sizeof *t->merges);
  t->special_ids = calloc(n_added ? n_added : 1, sizeof *t->special_ids);
  if (!t->offsets || !t->pool || !t->table || !t->merges || !t->special_ids) {
    json_decref(root);
    return qt_fail(error, size, "out of memory");
  }
  for (size_t i = 0; i <= t->merge_mask; ++i)
    t->merges[i].pair = UINT64_MAX;
  for (int b = 0; b < 256; ++b)
    t->byte_id[b] = QT_NO_RANK;

  // Decode ByteLevel strings in ID order via temporary arrays.
  const char **by_id = calloc(t->vocab, sizeof *by_id);
  uint8_t *is_raw = calloc(t->vocab, 1);
  if (!by_id || !is_raw) {
    free(by_id);
    free(is_raw);
    json_decref(root);
    return qt_fail(error, size, "out of memory");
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
    if (t->nfc && (!c || c[0] != '<' || strlen(c) < 3 || strchr(c, '>') != c + strlen(c) - 1 ||
        json_is_true(json_object_get(a, "single_word")) || json_is_true(json_object_get(a, "lstrip")) ||
        json_is_true(json_object_get(a, "rstrip")) || json_is_true(json_object_get(a, "normalized")))) {
      free(by_id);
      free(is_raw);
      json_decref(root);
      return qt_fail(error, size, "%s: unsupported NFC tokenizer added token", path);
    }
    if (id < t->vocab && c) {
      by_id[id] = c;
      is_raw[id] = 1;
      t->special_ids[t->special_count++] = id;
      if (*c && *c != '<')
        t->special_start[(uint8_t)*c] = 1, t->special_starts = 1;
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
      if (blen == 1 && t->byte_id[t->pool[t->offsets[id]]] == QT_NO_RANK)
        t->byte_id[t->pool[t->offsets[id]]] = id;
    }
    t->offsets[id + 1] = used;
  }
  free(by_id);
  free(is_raw);

  // For NFC tokenizers (and large angle-bracket special sets such as Muse
  // Glimmer's 2,048 added tokens), build a hash table for O(1) lookup.
  int all_angle = t->nfc;
  if (!all_angle && t->special_count > 64) {
    all_angle = 1;
    for (size_t j = 0; j < t->special_count && all_angle; ++j) {
      size_t n;
      const uint8_t *name = qt_bytes(t, t->special_ids[j], &n);
      if (!name || n < 3 || name[0] != '<' || memchr(name, '>', n) != name + n - 1)
        all_angle = 0;
    }
  }
  if (all_angle && t->special_count) {
    uint32_t cap = 1;
    while (cap / 2 < t->special_count)
      cap *= 2;
    t->added_table = calloc(cap, sizeof *t->added_table);
    if (!t->added_table) {
      json_decref(root);
      return qt_fail(error, size, "out of memory");
    }
    t->added_mask = cap - 1;
    for (size_t j = 0; j < t->special_count; ++j) {
      uint32_t id = t->special_ids[j];
      size_t n;
      const uint8_t *name = qt_bytes(t, id, &n);
      if (n > t->added_max_len)
        t->added_max_len = n;
      uint64_t i = qt_hash(name, n) & t->added_mask;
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
    uint64_t i = qt_hash(t->pool + start, n) & t->mask;
    while (t->table[i])
      i = (i + 1) & t->mask;
    t->table[i] = id + 1;
  }

  // Build (left_id, right_id) -> (merge_rank, merged_id) hash table.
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
    uint32_t lid = qt_rank(t, dec_l, nl);
    uint32_t rid = qt_rank(t, dec_r, nr);
    uint32_t mid = qt_rank(t, dec_both, nl + nr);
    if (lid == QT_NO_RANK || rid == QT_NO_RANK || mid == QT_NO_RANK)
      continue;
    uint64_t pair = ((uint64_t)lid << 32) | rid;
    uint64_t h = (pair ^ (pair >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    uint32_t idx = (uint32_t)(h ^ (h >> 31)) & t->merge_mask;
    while (t->merges[idx].pair != UINT64_MAX && t->merges[idx].pair != pair)
      idx = (idx + 1) & t->merge_mask;
    if (t->merges[idx].pair == UINT64_MAX)
      t->merges[idx] = (qt_hf_merge){pair, (uint32_t)m, mid};
  }
  if (gemma) {
    // Keep the original Unicode entries for BPE and a separate byte view for
    // streaming. Fallback IDs and ordinary single-byte entries may decode
    // alike.
    for (unsigned i = 0; i < 256; ++i) {
      char name[9];
      snprintf(name, sizeof name, "<0x%02X>", i);
      uint32_t id = qt_rank(t, (const uint8_t *)name, 6);
      if (id == QT_NO_RANK) {
        json_decref(root);
        return qt_fail(error, size, "missing Gemma 4 byte fallback %s", name);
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
      return qt_fail(error, size, "unexpected Gemma 4 control IDs");
    }
    t->decoded = malloc(used);
    t->decoded_offsets = calloc(t->vocab + 1, sizeof *t->decoded_offsets);
    if (!t->decoded || !t->decoded_offsets) {
      json_decref(root);
      return qt_fail(error, size, "out of memory");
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

// Optional English contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d) at i.
static size_t match_contraction(qt_text t, size_t i) {
  const uint8_t *s = t.s;
  if (i + 1 >= t.len || s[i] != '\'')
    return i;
  size_t w;
  uint32_t c = qt_next_utf8(s, t.len, i + 1, &w);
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
static size_t try_hf_word(qt_text t, size_t p, int branch, int contractions) {
  const unsigned UP = QT_UPPER | QT_OTHER_L | QT_MARK;
  const unsigned LO = QT_LOWER | QT_OTHER_L | QT_MARK;
  if (branch == 1) { // UP* LO+
    size_t e = qt_upper_then_lower(t, p);
    return e && contractions ? match_contraction(t, e) : e;
  }
  // branch == 2: UP+ LO*
  size_t e1 = qt_run(t, p, UP);
  if (e1 == p)
    return 0;
  size_t e2 = qt_run(t, e1, LO);
  return contractions ? match_contraction(t, e2) : e2;
}

size_t qt_piece_end_cased(qt_text t, size_t i, int contractions, int digits) {
  const uint8_t *s = t.s;
  size_t w0;
  unsigned c0 = qt_class_at(t, i, &w0);
  int can_pre = !(c0 & (QT_NEWLINE | QT_LETTER | QT_NUMBER));
  // Branch 1: optional prefix + UP* LO+ + optional contraction
  if (can_pre && i + w0 < t.len) {
    size_t e = try_hf_word(t, i + w0, 1, contractions);
    if (e)
      return e;
  }
  {
    size_t e = try_hf_word(t, i, 1, contractions);
    if (e)
      return e;
  }
  // Branch 2: optional prefix + UP+ LO* + optional contraction
  if (can_pre && i + w0 < t.len) {
    size_t e = try_hf_word(t, i + w0, 2, contractions);
    if (e)
      return e;
  }
  {
    size_t e = try_hf_word(t, i, 2, contractions);
    if (e)
      return e;
  }
  // Branch 3: \p{N} or \p{N}{1,3}
  if (c0 & QT_NUMBER)
    return qt_digits(t, i, digits);
  // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
  size_t j = i;
  if (s[j] == ' ')
    ++j;
  size_t w;
  unsigned c = qt_class_at(t, j, &w);
  if (j < t.len && !(c & (QT_SPACE | QT_LETTER | QT_NUMBER))) {
    while (j < t.len && !(qt_class_at(t, j, &w) & (QT_SPACE | QT_LETTER | QT_NUMBER)))
      j += w;
    while (j < t.len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/'))
      ++j;
    return j;
  }
  // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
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
  return last;
}

static inline const qt_hf_merge *lookup_merge(const qt_tokenizer *t, uint32_t l,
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

// Byte-pair merging in the reference library's order: always the pair of the
// lowest rank, the leftmost of equals. Symbols are a linked list and the
// candidate pairs a min-heap, so time grows with n log n.
typedef struct {
  uint32_t id, prev, next;
} bpe_symbol;
typedef struct {
  uint32_t pos;
  const qt_hf_merge *m;
} bpe_pair;

static int earlier(bpe_pair a, bpe_pair b) {
  return a.m->rank == b.m->rank ? a.pos < b.pos : a.m->rank < b.m->rank;
}

static void offer_pair(const qt_tokenizer *t, bpe_symbol *s, uint32_t i,
                       bpe_pair *heap, size_t *count) {
  if (i == QT_NO_RANK || s[i].next == QT_NO_RANK)
    return;
  const qt_hf_merge *m = lookup_merge(t, s[i].id, s[s[i].next].id);
  if (!m)
    return;
  bpe_pair pair = {i, m};
  size_t j = ++*count;
  while (j > 1 && earlier(pair, heap[j / 2])) {
    heap[j] = heap[j / 2];
    j /= 2;
  }
  heap[j] = pair;
}

// Merges s[0..n), whose IDs are set, and appends what is left to out.
static int merge_symbols(const qt_tokenizer *t, bpe_symbol *s, uint32_t n, qt_ids *out) {
  if (!n)
    return 0;
  // One initial pair per symbol and at most two new pairs per merge.
  bpe_pair *heap = malloc((3 * (size_t)n + 1) * sizeof *heap);
  if (!heap)
    return -1;
  size_t count = 0;
  for (uint32_t i = 0; i < n; ++i) {
    s[i].prev = i ? i - 1 : QT_NO_RANK;
    s[i].next = i + 1 < n ? i + 1 : QT_NO_RANK;
  }
  for (uint32_t i = 0; i < n; ++i)
    offer_pair(t, s, i, heap, &count);
  while (count) {
    bpe_pair a = heap[1], last = heap[count--];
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
    if (r == QT_NO_RANK || a.m != lookup_merge(t, s[i].id, s[r].id))
      continue;
    s[i].id = a.m->merged;
    s[i].next = s[r].next;
    if (s[i].next != QT_NO_RANK)
      s[s[i].next].prev = i;
    s[r].next = QT_NO_RANK;
    offer_pair(t, s, s[i].prev, heap, &count);
    offer_pair(t, s, i, heap, &count);
  }
  free(heap);
  int status = 0;
  for (uint32_t i = 0; i != QT_NO_RANK && !status; i = s[i].next)
    status = qt_ids_push(out, s[i].id);
  return status;
}

// The same order for a piece short enough to scan for its best pair.
static int merge_short(const qt_tokenizer *t, uint32_t *ids, size_t count, qt_ids *out) {
  const qt_hf_merge *pairs[QT_SHORT_PIECE]; // pairs[i] joins ids[i] and ids[i + 1]
  for (size_t i = 0; i + 1 < count; ++i)
    pairs[i] = lookup_merge(t, ids[i], ids[i + 1]);
  for (;;) {
    const qt_hf_merge *best = NULL;
    size_t at = 0;
    for (size_t i = 0; i + 1 < count; ++i)
      if (pairs[i] && (!best || pairs[i]->rank < best->rank))
        best = pairs[at = i];
    if (!best)
      break;
    ids[at] = best->merged;
    --count;
    memmove(ids + at + 1, ids + at + 2, (count - at - 1) * sizeof *ids);
    if (at + 1 < count) {
      memmove(pairs + at + 1, pairs + at + 2, (count - at - 2) * sizeof *pairs);
      pairs[at] = lookup_merge(t, ids[at], ids[at + 1]);
    }
    if (at)
      pairs[at - 1] = lookup_merge(t, ids[at - 1], ids[at]);
  }
  int status = 0;
  for (size_t i = 0; i < count && !status; ++i)
    status = qt_ids_push(out, ids[i]);
  return status;
}

int qt_merge_hf(const qt_tokenizer *t, const uint8_t *p, size_t n,
                    qt_ids *out) {
  if (!n)
    return 0;
  if (n >= UINT32_MAX)
    return -1;
  if (t->ignore_merges) {
    uint32_t whole = qt_rank(t, p, n);
    if (whole != QT_NO_RANK)
      return qt_ids_push(out, whole);
  }
  // A byte the vocabulary lacks is left out, as in the reference library.
  uint32_t count = 0;
  if (n <= QT_SHORT_PIECE) {
    uint32_t ids[QT_SHORT_PIECE];
    for (size_t i = 0; i < n; ++i)
      if (t->byte_id[p[i]] != QT_NO_RANK)
        ids[count++] = t->byte_id[p[i]];
    return merge_short(t, ids, count, out);
  }
  bpe_symbol *s = malloc(n * sizeof *s);
  if (!s)
    return -1;
  for (size_t i = 0; i < n; ++i)
    if (t->byte_id[p[i]] != QT_NO_RANK)
      s[count++].id = t->byte_id[p[i]];
  int status = merge_symbols(t, s, count, out);
  free(s);
  return status;
}

// Gemma BPE starts with Unicode scalars, normalizes spaces to U+2581
// and falls back to bytes only for missing scalars. No word boundaries.
int qt_gemma_bpe(const qt_tokenizer *t, const uint8_t *p, size_t len,
                     qt_ids *out) {
  if (!len)
    return 0;
  if (len >= UINT32_MAX)
    return -1;
  bpe_symbol *s = malloc(len * sizeof *s);
  if (!s)
    return -1;
  uint32_t n = 0;
  for (size_t i = 0, w; i < len; i += w) {
    uint32_t c = qt_next_utf8(p, len, i, &w);
    uint32_t id =
        c == ' ' ? qt_rank(t, (const uint8_t *)"▁", 3) : qt_rank(t, p + i, w);
    if (id != QT_NO_RANK)
      s[n++].id = id;
    else
      for (size_t k = 0; k < w; ++k)
        s[n++].id = t->byte_id[p[i + k]];
  }
  int status = merge_symbols(t, s, n, out);
  free(s);
  return status;
}
