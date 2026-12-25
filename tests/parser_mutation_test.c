// Damaged files, templates and schemas, given to the parsers that read other
// people's bytes. Every case follows from its number alone, so a failure
// repeats. make sanitize-test builds this with ASan and UBSan.
//
//   parser_mutation_test COUNT        COUNT cases for each parser
//   parser_mutation_test NAME CASE    one case
#include "../src/checkpoint.h"
#include "../src/gguf.h"
#include "../src/gguf_model.h"
#include "../src/tokenizer.h"
#include "../src/jinja.h"
#include "../src/json_grammar.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
  ROOM = 1 << 16,    // bytes of one input
  CASE_SECONDS = 20, // of CPU time
};

typedef struct {
  char bytes[ROOM + 1];
  size_t n;
} input;

static uint64_t g_random;
static char g_folder[] = "/tmp/quench_mutation_XXXXXX";
static char g_path[sizeof g_folder + 32];
static uint32_t *g_taken; // cases a parser accepted, shared with the parent

static uint64_t next_random(void) { // splitmix64
  uint64_t z = g_random += 0x9E3779B97F4A7C15u;
  z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
  z = (z ^ z >> 27) * 0x94D049BB133111EBu;
  return z ^ z >> 31;
}

static size_t dice(size_t n) { return n ? (size_t)(next_random() % n) : 0; }

static void insist(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "wrong result: %s\n", what);
    abort();
  }
}

// ---- Damage --------------------------------------------------------------------

static void splice(input *in, size_t at, size_t cut, const void *add, size_t n) {
  if (at > in->n)
    at = in->n;
  if (cut > in->n - at)
    cut = in->n - at;
  if (in->n - cut + n > ROOM)
    return;
  memmove(in->bytes + at + n, in->bytes + at + cut, in->n - at - cut);
  memcpy(in->bytes + at, add, n);
  in->n = in->n - cut + n;
}

// A few random edits. words are pieces of the format.
static void damage(input *in, const char *const *words, size_t count) {
  static const uint64_t numbers[] = {0, 1, 7, 8, 31, 255, 1u << 20, INT32_MAX, UINT32_MAX,
                                     INT64_MAX, UINT64_MAX, UINT64_MAX - 7};
  for (size_t left = 1 + dice(1 + dice(5)); left--;) { // most often one
    size_t at = dice(in->n + 1), run = 1 + dice(24);
    char copy[24];
    switch (dice(6)) {
    case 0:
      if (at < in->n)
        in->bytes[at] = (char)(in->bytes[at] ^ 1 << dice(8));
      break;
    case 1: splice(in, at, run, "", 0); break;
    case 2: { // some of it again, elsewhere
      size_t from = dice(in->n), n = run < in->n - from ? run : in->n - from;
      memcpy(copy, in->bytes + from, n);
      splice(in, at, 0, copy, n);
      break;
    }
    case 3: { // a number, little-endian
      size_t wide = dice(2) ? 8 : 4;
      uint64_t v = numbers[dice(sizeof numbers / sizeof *numbers)];
      for (size_t i = 0; i < wide; ++i)
        copy[i] = (char)(v >> 8 * i);
      splice(in, at, wide, copy, wide);
      break;
    }
    default: {
      const char *word = words[dice(count)];
      splice(in, at, dice(2) ? run : 0, word, strlen(word));
    }
    }
  }
}

#define WORDS(list) list, sizeof list / sizeof *list

static void set(input *in, const void *bytes, size_t n) {
  in->n = 0;
  splice(in, 0, 0, bytes, n);
}

static void save(const char *name, const void *head, size_t head_n, const input *in, size_t pad) {
  static const char zeros[512];
  snprintf(g_path, sizeof g_path, "%s/%s", g_folder, name);
  FILE *f = fopen(g_path, "wb");
  insist(f && fwrite(head, 1, head_n, f) == head_n && fwrite(in->bytes, 1, in->n, f) == in->n &&
             fwrite(zeros, 1, pad, f) == pad && !fclose(f), "a test file");
}

// ---- Damage to JSON that stays JSON --------------------------------------------

typedef struct {
  json_t *parent, *value;
  const char *key; // or NULL for entry number index
  size_t index;
} place;

static size_t places_of(json_t *v, place *out, size_t room) {
  size_t n = 0, i;
  const char *key;
  json_t *child;
  if (json_is_object(v)) {
    json_object_foreach(v, key, child)
      if (n < room) {
        out[n++] = (place){v, child, key, 0};
        n += places_of(child, out + n, room - n);
      }
  } else if (json_is_array(v)) {
    json_array_foreach(v, i, child)
      if (n < room) {
        out[n++] = (place){v, child, NULL, i};
        n += places_of(child, out + n, room - n);
      }
  }
  return n;
}

// Puts other values in a few places: parts of the same document or of another
// one, unusual numbers, and damaged strings.
static void vary(json_t *root, const char *const *others, size_t other_count, const char *const *words,
                 size_t count) {
  static const json_int_t numbers[] = {0, -1, 1, 3, 200, 5000, 4294967296, INT64_MAX, INT64_MIN};
  static const double reals[] = {0.5, -1e-300, 1e300, 9007199254740993.0};
  for (size_t left = 1 + dice(1 + dice(4)); left--;) {
    enum { PLACES = 512 };
    place at[PLACES], from[PLACES];
    json_t *other = json_loads(others[dice(other_count)], 0, NULL), *made = NULL;
    size_t n = places_of(root, at, PLACES), m = places_of(other, from, PLACES);
    const place to = at[dice(n)];
    if (json_is_string(to.value) && dice(4)) {
      static input in;
      set(&in, json_string_value(to.value), json_string_length(to.value));
      damage(&in, words, count);
      made = json_stringn(in.bytes, in.n); // NULL unless it is UTF-8
    } else if (json_is_number(to.value) && dice(4)) {
      made = dice(3) ? json_integer(numbers[dice(sizeof numbers / sizeof *numbers)])
                     : json_real(reals[dice(sizeof reals / sizeof *reals)]);
    } else {
      made = json_deep_copy(dice(2) ? from[dice(m)].value : at[dice(n)].value);
    }
    if (made && to.key)
      json_object_set_new(to.parent, to.key, made);
    else if (made)
      json_array_set_new(to.parent, to.index, made);
    json_decref(other);
  }
}

// ---- Safetensors ---------------------------------------------------------------

static void safetensors(uint32_t number) {
  static const char *const headers[] = {
      "{\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[0,64]},"
      "\"model.layers.0.a.weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[64,192]},"
      "\"lm_head.weight\":{\"dtype\":\"U8\",\"shape\":[8,8],\"data_offsets\":[192,256]},"
      "\"__metadata__\":{\"format\":\"mlx\"}}",
      "{\"model.visual.patch_embed.proj.weight\":{\"dtype\":\"U8\",\"shape\":[0,3,2,16,16],"
      "\"data_offsets\":[0,0]},\"mtp.x\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[0,8]},"
      "\"__pad__.0\":{\"dtype\":\"I8\",\"shape\":[248],\"data_offsets\":[8,256]}}",
  };
  static const char *const words[] = {"{", "}", "[", "]", ",", ":", "\"", "null", "-1", "0", "1e9", "256",
                                      "9223372036854775807", "4294967296", "\"F8_E4M3\"", "\"shape\"",
                                      "\"dtype\"", "\"data_offsets\"", "\"__pad__.\"", "\"__metadata__\"",
                                      "model.layers.", "[1,1,1,1,1,1]", "\\u0000", "\xff"};
  static const char index[] = "{\"weight_map\":{\"model.norm.weight\":\"model.safetensors\","
                              "\"model.layers.0.a.weight\":\"model.safetensors\","
                              "\"lm_head.weight\":\"model.safetensors\"}}";
  enum { PAYLOAD = 256 };
  static input in, map;
  const char *header = headers[number % 2];
  set(&in, header, strlen(header));
  set(&map, index, sizeof index - 1);
  const int with_index = number % 4 == 2;
  if (number >= 4 && dice(2)) {
    damage(with_index && dice(2) ? &map : &in, WORDS(words));
  } else if (number >= 4) {
    json_t *root = json_loads(header, 0, NULL);
    vary(root, WORDS(headers), WORDS(words));
    char *dump = json_dumps(root, JSON_COMPACT);
    insist(dump != NULL, "a header");
    set(&in, dump, strlen(dump));
    free(dump);
    json_decref(root);
  }
  uint64_t length = in.n;
  if (number >= 4 && !dice(8))
    length = dice(2) ? next_random() : length + dice(2 * PAYLOAD);
  uint8_t prefix[8];
  for (int i = 0; i < 8; ++i)
    prefix[i] = (uint8_t)(length >> 8 * i);
  save("model.safetensors", prefix, 8, &in, PAYLOAD);
  if (with_index)
    save("model.safetensors.index.json", "", 0, &map, 0);

  qd_checkpoint *(*const open[])(const char *, char *, size_t) = {
      qd_checkpoint_open, qd_checkpoint_open_draft, qd_checkpoint_open_single};
  for (int k = 0; k < 3; ++k) {
    char error[256] = "";
    qd_checkpoint *c = open[k](g_folder, error, sizeof error);
    insist(c || *error, "a refusal has a reason");
    insist(c || number >= 4 || k, "the whole file opens");
    *g_taken += c && !k;
    for (uint32_t i = 0; c && i < qd_checkpoint_count(c); ++i) {
      const qd_tensor *t = qd_checkpoint_tensor(c, i);
      insist(t->offset >= 8 + length && t->bytes <= in.n + PAYLOAD &&
                 t->offset + t->bytes <= 8 + in.n + PAYLOAD && strlen(t->name) <= in.n,
             "a tensor is inside its file");
    }
    qd_checkpoint_close(c);
  }
  if (with_index)
    unlink(g_path);
}

// ---- GGUF ----------------------------------------------------------------------

static void number_le(input *in, uint64_t v, size_t wide) {
  char bytes[8];
  for (size_t i = 0; i < wide; ++i)
    bytes[i] = (char)(v >> 8 * i);
  splice(in, in->n, 0, bytes, wide);
}

static void text(input *in, const char *s) {
  number_le(in, strlen(s), 8);
  splice(in, in->n, 0, s, strlen(s));
}

static void gguf(uint32_t number) {
  static const char *const words[] = {"GGUF", "general.alignment", "general.architecture", "\3", "\x08",
                                      "\x09", "\x0a", "\x0c", "\x1e", "\x27"};
  static input in;
  set(&in, "GGUF", 4);
  number_le(&in, 3, 4);
  number_le(&in, 2, 8); // tensors
  number_le(&in, 4, 8); // keys
  text(&in, "general.architecture"), number_le(&in, QG_META_STRING, 4), text(&in, "llama");
  text(&in, "general.alignment"), number_le(&in, QG_META_UINT32, 4), number_le(&in, 32, 4);
  text(&in, "tokens"), number_le(&in, QG_META_ARRAY, 4), number_le(&in, QG_META_STRING, 4);
  number_le(&in, 2, 8), text(&in, "a"), text(&in, "bc");
  text(&in, "nested"), number_le(&in, QG_META_ARRAY, 4), number_le(&in, QG_META_ARRAY, 4);
  number_le(&in, 1, 8), number_le(&in, QG_META_INT16, 4), number_le(&in, 3, 8), number_le(&in, 0, 6);
  text(&in, "blk.0.weight"), number_le(&in, 2, 4), number_le(&in, 32, 8), number_le(&in, 2, 8);
  number_le(&in, QG_TYPE_Q8_0, 4), number_le(&in, 0, 8);
  text(&in, "norm.weight"), number_le(&in, 1, 4), number_le(&in, 32, 8);
  number_le(&in, QG_TYPE_F32, 4), number_le(&in, 96, 8);
  while (in.n % 32)
    number_le(&in, 0, 1);
  if (number)
    damage(&in, WORDS(words));
  save("model.gguf", "", 0, &in, 224);
  char error[256] = "";
  qg_file *g = qg_open(g_path, error, sizeof error);
  insist(g || *error, "a refusal has a reason");
  insist(g || number, "the whole file opens");
  *g_taken += g != NULL;
  if (!g)
    return;
  for (uint64_t i = 0; i < qg_kv_count(g); ++i) {
    const qg_kv *kv = qg_kv_at(g, i);
    insist(qg_find_kv(g, kv->key) && (kv->type != QG_META_STRING || strlen(kv->val.str) <= in.n),
           "a key is readable");
  }
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    insist(strlen(t->name) <= in.n && t->bytes <= qg_file_bytes(g) &&
               qg_data_offset(g) + t->offset + t->bytes <= qg_file_bytes(g),
           "a tensor is inside its file");
  }
  qg_close(g);
}

// A whole small model: its settings, tensors and tokenizer.
static void gguf_model(uint32_t number) {
  static const char *const words[] = {"qwen3", "qwen4exp", "qwen3.", "blk.0.", "blk.1.", "general.type",
                                      "attn_q.weight", "output.weight", "tokenizer.ggml.", "gpt2",
                                      "\3", "\5", "\x08", "\x09", "\x1e"};
  static const char *const numbers[] = {"qwen3.block_count", "qwen3.embedding_length",
                                        "qwen3.attention.head_count", "tokenizer.ggml.eos_token_id"};
  static input in;
  set(&in, "GGUF", 4);
  number_le(&in, 3, 4), number_le(&in, 3, 8), number_le(&in, 10, 8);
  text(&in, "general.architecture"), number_le(&in, QG_META_STRING, 4), text(&in, "qwen3");
  for (int i = 0; i < 4; ++i)
    text(&in, numbers[i]), number_le(&in, QG_META_UINT32, 4), number_le(&in, i == 1 ? 32 : 1, 4);
  text(&in, "tokenizer.ggml.model"), number_le(&in, QG_META_STRING, 4), text(&in, "gpt2");
  text(&in, "tokenizer.ggml.pre"), number_le(&in, QG_META_STRING, 4), text(&in, "qwen2");
  text(&in, "tokenizer.ggml.tokens"), number_le(&in, QG_META_ARRAY, 4), number_le(&in, QG_META_STRING, 4);
  number_le(&in, 259, 8);
  for (int b = 0, extra = 256; b < 256; ++b) { // the bytes as GPT-2 writes them
    int c = b < 33 || (b > 126 && b < 161) || b == 173 ? extra++ : b;
    char utf8[3] = {(char)c};
    if (c > 127)
      utf8[0] = (char)(0xc0 | c >> 6), utf8[1] = (char)(0x80 | (c & 63));
    text(&in, utf8);
  }
  text(&in, "ab"), text(&in, "<s>"), text(&in, "[PAD]");
  text(&in, "tokenizer.ggml.token_type"), number_le(&in, QG_META_ARRAY, 4), number_le(&in, QG_META_INT32, 4);
  number_le(&in, 259, 8);
  for (int i = 0; i < 259; ++i)
    number_le(&in, i == 257 ? 3 : i == 258 ? 5 : 1, 4);
  text(&in, "tokenizer.ggml.merges"), number_le(&in, QG_META_ARRAY, 4), number_le(&in, QG_META_STRING, 4);
  number_le(&in, 1, 8), text(&in, "a b");
  static const char *const names[] = {"token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight"};
  for (int i = 0; i < 3; ++i) {
    text(&in, names[i]), number_le(&in, i == 1 ? 1 : 2, 4), number_le(&in, 32, 8);
    if (i != 1)
      number_le(&in, 1, 8);
    number_le(&in, i == 1 ? QG_TYPE_F32 : QG_TYPE_BF16, 4), number_le(&in, (uint64_t)i * 128, 8);
  }
  while (in.n % 32)
    number_le(&in, 0, 1);
  if (number)
    damage(&in, WORDS(words));
  // The safetensors of the first parser would come before it.
  char error[256] = "", path[sizeof g_path + 32];
  snprintf(path, sizeof path, "%s/model.safetensors", g_folder);
  unlink(path);
  save("model.gguf", "", 0, &in, 448);

  static const char *const made[] = {"config.json", "tokenizer_config.json"};
  for (int i = 0; i < 2; ++i) {
    snprintf(path, sizeof path, "%s/%s", g_folder, made[i]);
    json_error_t why = {0};
    json_t *settings = qd_load_model_json(path, 0, &why);
    insist(settings || why.text[0], "a refusal has a reason");
    insist(settings || number, "the whole file has settings");
    json_decref(settings);
  }
  qd_checkpoint *c = qd_checkpoint_open(g_folder, error, sizeof error);
  insist(c || *error, "a refusal has a reason");
  insist(c || number, "the whole file opens");
  *g_taken += c != NULL;
  for (uint32_t i = 0; c && i < qd_checkpoint_count(c); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(c, i);
    const uint64_t bytes = t->stored ? t->stored->bytes[0] : t->bytes;
    insist(t->offset + bytes <= in.n + 448, "a tensor is inside its file");
  }
  qd_checkpoint_close(c);
  qt_tokenizer *t = qt_open(g_folder, error, sizeof error);
  insist(t || number, "the whole file has a tokenizer");
  qt_free(t);
}

// ---- Jinja ---------------------------------------------------------------------

static void jinja(uint32_t number) {
  static const char *const templates[] = {
      "{%- for m in messages -%}<|{{ m.role }}|>{{ m['content'] | trim }}{% if not loop.last %}\n"
      "{% endif %}{%- endfor -%}{% if add_generation_prompt %}<|assistant|>{% endif %}",
      "{% macro show(a, b=2) %}{{ a|tojson(indent=2) }}{{ b * 2 // 3 % 4 }}{% endmacro %}"
      "{% set ns = namespace(n=0) %}{% for k, v in tools[0]|dictsort %}{% set ns.n = ns.n + 1 %}"
      "{{ show(v, b=ns.n) }}{% endfor %}{{ show(messages) }}",
      "{% set s = messages[1].content %}{{ s[::-1] }}{{ s[1:-1].split(' ')|join(',')|upper }}"
      "{{ s.replace('a', 'bb').strip() ~ s|length }}{{ messages|map(attribute='role')|list }}"
      "{{ messages|selectattr('role', 'equalto', 'user')|first }}{# note #}",
      "{{ 'x' if tools is defined and tools is iterable else raise_exception('no') }}"
      "{% set all %}{{ range(3, 0, -1)|list }}{% endset %}{{ all }}",
  };
  static const char *const words[] = {"{{", "}}", "{%", "%}", "{#", "#}", "-%}", "{%-", "(", ")", "[", "]", "|",
                                      ".", ":", "'", "\"", "\\", "~", "**", "//", " in ", " is ", " not ", "-1",
                                      "9223372036854775807", "99999", "1e308", "loop", "self", "none", "|list",
                                      "|sort", "|tojson", "|string", "|int", "|float", "|reverse", "range(99)",
                                      "{% endfor %}", "{% if ", "{% set ", "namespace(", "messages", "\xf0\x9f",
                                      "\xe6\xbc\xa2", "joiner", ".items()", ".format(", "caller()"};
  enum { TEMPLATES = sizeof templates / sizeof *templates };
  static input in;
  const char *source = templates[number % TEMPLATES];
  set(&in, source, strlen(source));
  if (number >= TEMPLATES)
    damage(&in, WORDS(words));
  json_t *data = json_loads("{\"messages\":[{\"role\":\"user\",\"content\":\" Hi, a \xe6\xbc\xa2 b \"},"
                            "{\"role\":\"assistant\",\"content\":\"a b c\"}],"
                            "\"tools\":[{\"name\":\"f\",\"parameters\":{\"x\":[1,2.5,null]}}],"
                            "\"add_generation_prompt\":true}", 0, NULL);
  char error[256] = "";
  // A copy of its own size, so that reading past its end shows.
  char *copy = malloc(in.n ? in.n : 1);
  insist(copy && data, "the data");
  memcpy(copy, in.bytes, in.n);
  qj_template *t = qj_parse(copy, in.n, error, sizeof error);
  insist(t || *error, "a refusal has a reason");
  if (t) {
    qj_output out;
    const qj_input given = {data, NULL, 0};
    int rc = qj_render(t, &given, &out, error, sizeof error);
    insist(!rc || *error, "a failure has a reason");
    insist(rc || number >= TEMPLATES || out.len, "a whole template renders");
    *g_taken += !rc;
    if (!rc) {
      insist(strlen(out.text) <= out.len && (!out.len || out.from_data[out.len - 1] <= 1), "the text is whole");
      qj_output_free(&out);
    }
  }
  insist(t || number >= TEMPLATES, "a whole template opens");
  qj_free(t);
  free(copy);
  json_decref(data);
}

// ---- JSON Schema ---------------------------------------------------------------

// As the server's readers do: a number or a list when it looks like one.
static json_t *read_plain(const char *s, size_t len, const json_t *schema) {
  (void)schema;
  json_t *v = json_loadb(s, len, JSON_DECODE_ANY, NULL);
  if (v && !json_is_string(v))
    return v;
  json_decref(v);
  return json_stringn(s, len);
}

#define AGAIN "{\"$ref\":\"#/properties/a\"},"
static const char *const k_schemas[] = {
    // The first two never seemed to end.
    "{\"type\":\"string\",\"pattern\":\"^(((){999999}){999999}){999999}$\"}",
    "{\"type\":\"object\",\"properties\":{\"a\":{\"anyOf\":[" AGAIN AGAIN AGAIN AGAIN AGAIN AGAIN
    "{\"type\":\"integer\",\"minimum\":1},{\"type\":\"string\"}]}}}",
    "{\"type\":\"string\",\"pattern\":\"^(([]){9999}){9999}$\"}",
    "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"^(a|[^b-d]\\\\d{2,}){1,3}x?$\"},"
    "\"b\":{\"type\":[\"integer\",\"null\"],\"minimum\":-3,\"maximum\":120},"
    "\"c\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/properties/a\"},\"minItems\":1,\"maxItems\":3}},"
    "\"required\":[\"a\",\"c\"],\"additionalProperties\":false}",
    "{\"$defs\":{\"n\":{\"type\":\"object\",\"properties\":{\"v\":{\"enum\":[\"a\",\"ab\",3,null,[1]]},"
    "\"next\":{\"anyOf\":[{\"$ref\":\"#/$defs/n\"},{\"type\":\"null\"}]}},\"required\":[\"v\"]}},"
    "\"$ref\":\"#/$defs/n\"}",
    "{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"x\"},\"f\":{\"format\":\"date-time\"}},"
    "\"required\":[\"k\"]},{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"y\"},"
    "\"s\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":5}},\"required\":[\"k\"]}]}",
    ("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\",\"exclusiveMinimum\":0.5,"
     "\"maximum\":1e3}},\"additionalProperties\":{\"type\":\"boolean\"}}"),
};
enum { SCHEMAS = sizeof k_schemas / sizeof *k_schemas };

static void schema(uint32_t number) {
  static const char *const words[] = {"(", ")", "[", "]", "[^", "|", "{", "}", "{0,9}", "{99}", "{2,}", "*", "+",
                                      "?", "^", "$", "\\", "\\d", "\\W", "\\s", "\\u{1F600}", "\\ud83d", "(?:",
                                      "(?=", "()", "[]", ".", "-", "\xc3\xa9"};
  json_t *root = json_loads(k_schemas[number % SCHEMAS], 0, NULL);
  insist(root != NULL, "a test schema");
  if (number >= SCHEMAS)
    vary(root, WORDS(k_schemas), WORDS(words));
  static const qjs_tags tags = {"<p=", ">\n", "\n</p>", "\n", NULL, read_plain};
  static const char sample[] = "{\"a\":\"a12x\",\"c\":[\"a\"],\"v\":3,\"k\":\"x\",\"x\":0.75}";
  for (int way = 0; way < 4; ++way) {
    const int relax = way & 1;
    char error[256] = "";
    qg_grammar *g = qg_new();
    qjs_builder *b = qjs_new(g, QG_NONE, NULL);
    uint32_t rule;
    if (way < 2) {
      rule = qjs_schema(b, root, relax, error, sizeof error);
    } else {
      uint32_t start = qjs_members(b, root, &tags, relax, QG_END, error, sizeof error);
      rule = start == QG_NONE ? QG_NONE : qg_rule(g);
      if (rule != QG_NONE)
        qg_define(g, rule, start);
    }
    qjs_free(b);
    int ok = rule != QG_NONE && !qg_finish(g, rule, error, sizeof error);
    insist(ok || *error, "a refusal has a reason");
    if (ok) {
      qg_run *r = qg_run_new(g);
      qg_state now = {0}, then = {0};
      qg_start(r, &now);
      for (const char *s = sample; *s && qg_step(r, &now, (uint8_t)*s, &then); ++s) {
        qg_state swap = now;
        now = then;
        then = swap;
      }
      qg_state_free(&now);
      qg_state_free(&then);
      qg_run_free(r);
    }
    *g_taken += ok && !way;
    qg_free(g);
  }
  json_decref(root);
}

// ---- Running -------------------------------------------------------------------

static const struct {
  const char *name;
  void (*run)(uint32_t number);
} k_parsers[] = {{"safetensors", safetensors}, {"gguf", gguf}, {"gguf-model", gguf_model},
                 {"jinja", jinja}, {"schema", schema}};
enum { PARSERS = sizeof k_parsers / sizeof *k_parsers };

static void too_slow(int signal) {
  (void)signal;
  static const char why[] = "over the time limit\n";
  (void)!write(STDERR_FILENO, why, sizeof why - 1);
  _exit(3);
}

static void run_case(size_t parser, uint32_t number) {
  g_random = (uint64_t)parser << 32 | number;
  setitimer(ITIMER_PROF, &(struct itimerval){.it_value = {.tv_sec = CASE_SECONDS}}, NULL);
  k_parsers[parser].run(number);
}

int main(int argc, char **argv) {
  uint32_t last = argc > 1 ? (uint32_t)strtoul(argv[argc - 1], NULL, 10) : 1000;
  int failures = 0, ran = 0;
  uint32_t *shared = mmap(NULL, 2 * sizeof *shared, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
  insist(shared != MAP_FAILED && mkdtemp(g_folder), "a place to work in");
  g_taken = &shared[1];
  signal(SIGPROF, too_slow);
  for (size_t p = 0; p < PARSERS; ++p) {
    if (argc > 2 && strcmp(argv[1], k_parsers[p].name))
      continue;
    ++ran;
    shared[0] = shared[1] = 0;
    fflush(stdout);
    pid_t child = fork();
    insist(child >= 0, "a process");
    if (!child) {
      for (uint32_t i = argc > 2 ? last : 0; i < last + (argc > 2); ++i) {
        shared[0] = i;
        run_case(p, i);
      }
      exit(0); // where LeakSanitizer looks
    }
    int status = -1;
    waitpid(child, &status, 0);
    if (status) {
      ++failures;
      fprintf(stderr, "FAIL %s: case %u, or a leak in an earlier one (repeat: %s %s %u)\n",
              k_parsers[p].name, shared[0], argv[0], k_parsers[p].name, shared[0]);
    } else {
      printf("%s: %u cases, %u taken\n", k_parsers[p].name, argc > 2 ? 1 : last, shared[1]);
    }
  }
  static const char *const files[] = {"model.safetensors", "model.safetensors.index.json", "model.gguf"};
  for (size_t i = 0; i < sizeof files / sizeof *files; ++i) {
    snprintf(g_path, sizeof g_path, "%s/%s", g_folder, files[i]);
    unlink(g_path);
  }
  rmdir(g_folder);
  return failures || !ran;
}
