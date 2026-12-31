// See gguf_model.h.
#include "gguf_model.h"
#include "ggml_unpack.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const qd_gguf_family *const k_families[] = {
    &qd_gguf_qwen3, &qd_gguf_qwen3moe, &qd_gguf_qwen35, &qd_gguf_qwen35moe,
    &qd_gguf_qwen3next, &qd_gguf_qwen4, &qd_gguf_muse_glimmer, &qd_gguf_nemochonk,
    &qd_gguf_nemotron_h_moe, &qd_gguf_gemma4, &qd_gguf_gemma4_draft,
    &qd_gguf_inkling2};

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static const qd_gguf_family *family_of(const qg_file *g) {
  const char *name = qg_architecture(g);
  for (size_t i = 0; name && i < sizeof k_families / sizeof *k_families; ++i)
    if (!strcmp(name, k_families[i]->architecture))
      return k_families[i];
  return NULL;
}

static int unknown_family(const qg_file *g, char *error, size_t size) {
  const char *name = qg_architecture(g) ? qg_architecture(g) : "";
  // Early conversions of Inkling-2 have this name and another layout.
  return fail(error, size, "Quench can't run the GGUF architecture '%s'%s", name,
              strcmp(name, "inkling2") ? "" : "; newer files of this model have 'inkling2_loop'");
}

// ---- Files ------------------------------------------------------------------

// The part number of NAME-00001-of-00002.gguf and how many there are, or 0.
static unsigned part_of(const char *file, unsigned *parts) {
  size_t n = strlen(file), tail = sizeof "-00001-of-00002.gguf" - 1;
  unsigned part = 0;
  int end = 0;
  if (n < tail || sscanf(file + n - tail, "-%5u-of-%5u.gguf%n", &part, parts, &end) != 2 ||
      end != (int)tail || !part || part > *parts)
    return 0;
  return part;
}

static void part_name(char out[NAME_MAX + 1], const char *first, unsigned part, unsigned parts) {
  size_t stem = strlen(first) - (sizeof "-00001-of-00002.gguf" - 1);
  memcpy(out, first, stem);
  snprintf(out + stem, NAME_MAX + 1 - stem, "-%05u-of-%05u.gguf", part, parts);
}

// Image projectors, imatrix files and drafts are often in the same folder.
enum { ANOTHER_FILE, DRAFT_FILE, MODEL_FILE };
static int kind_of(const char *directory, const char *file) {
  char path[PATH_MAX], ignored[1];
  snprintf(path, sizeof path, "%s/%s", directory, file);
  qg_file *g = qg_open(path, ignored, 0);
  if (!g)
    return MODEL_FILE; // worth an error message
  const qg_kv *type = qg_find_kv(g, "general.type");
  const char *architecture = qg_architecture(g);
  int kind = type && type->type == QG_META_STRING && strcmp(type->val.str, "model") ? ANOTHER_FILE
             : architecture && (!strcmp(architecture, "dflash") ||
                                !strcmp(architecture, qd_gguf_gemma4_draft.architecture))
                 ? DRAFT_FILE
                 : MODEL_FILE;
  qg_close(g);
  return kind;
}

int qd_gguf_find(const char *directory, char file[NAME_MAX + 1], char *error, size_t size) {
  DIR *d = opendir(directory);
  char other[NAME_MAX + 1] = "";
  int found = 0, kind = -1;
  if (size)
    error[0] = 0;
  for (struct dirent *e; d && (e = readdir(d));) {
    size_t n = strlen(e->d_name);
    unsigned parts, part = part_of(e->d_name, &parts);
    if (e->d_name[0] == '.' || n < 6 || strcmp(e->d_name + n - 5, ".gguf") || part > 1)
      continue;
    // Headers are long, so look into them only when there is a choice.
    // A draft counts when the folder has no model.
    if (found) {
      if (kind < 0)
        kind = kind_of(directory, file);
      int next = kind_of(directory, e->d_name);
      if (next < kind)
        continue;
      if (next > kind || kind == ANOTHER_FILE)
        found = 0;
      kind = next;
    }
    snprintf(found ? other : file, NAME_MAX + 1, "%s", e->d_name);
    ++found;
  }
  if (d)
    closedir(d);
  if (found > 1)
    fail(error, size, "%s has more than one GGUF model (%s and %s); keep each in its own folder",
         directory, strcmp(file, other) < 0 ? file : other, strcmp(file, other) < 0 ? other : file);
  return found > 0;
}

static int companion_rank(const char *file, const char *const *preferred) {
  size_t n = strlen(file);
  int rank = 0;
  for (; preferred[rank]; ++rank) {
    size_t tail = strlen(preferred[rank]);
    if (n >= tail && !strcmp(file + n - tail, preferred[rank]))
      break;
  }
  return rank;
}

int qd_gguf_companion(const char *directory, const char *prefix, const char *const *preferred,
                      char path[PATH_MAX]) {
  static const char *const any[] = {".gguf", NULL};
  char folder[PATH_MAX], best[NAME_MAX + 1] = "";
  if (snprintf(folder, sizeof folder, "%s/companions", directory) >= (int)sizeof folder)
    return 0;
  DIR *d = opendir(folder);
  for (struct dirent *e; d && (e = readdir(d));) {
    const char *n = e->d_name;
    if (strncmp(n, prefix, strlen(prefix)) || companion_rank(n, any))
      continue;
    int order = *best ? companion_rank(n, preferred) - companion_rank(best, preferred) : -1;
    if (order < 0 || (!order && strcmp(n, best) < 0))
      snprintf(best, sizeof best, "%s", n);
  }
  if (d)
    closedir(d);
  return *best && snprintf(path, PATH_MAX, "%s/%s", folder, best) < PATH_MAX;
}

qg_file *qd_gguf_open(const char *directory, char *error, size_t size) {
  char file[NAME_MAX + 1], path[PATH_MAX], why[PATH_MAX + 2 * NAME_MAX];
  if (!qd_gguf_find(directory, file, why, sizeof why))
    snprintf(why, sizeof why, "%s: no GGUF model", directory);
  if (why[0]) { // the caller may have no room for it
    fail(error, size, "%s", why);
    return NULL;
  }
  unsigned parts;
  if (part_of(file, &parts))
    for (unsigned i = 2; i <= parts; ++i) {
      char name[NAME_MAX + 1];
      part_name(name, file, i, parts);
      snprintf(path, sizeof path, "%s/%s", directory, name);
      if (access(path, R_OK)) {
        fail(error, size, "%s: %s", path, strerror(errno));
        return NULL;
      }
    }
  snprintf(path, sizeof path, "%s/%s", directory, file);
  return qg_open(path, error, size);
}

int qd_gguf_known(const char *directory) {
  char error[256], file[NAME_MAX + 1];
  if (!qd_gguf_find(directory, file, error, sizeof error))
    return 0;
  qg_file *g = qd_gguf_open(directory, error, sizeof error);
  int known = g && family_of(g);
  qg_close(g);
  return known;
}

// ---- Settings ---------------------------------------------------------------

static int add_element(void *list, uint64_t index, const qg_kv *value) {
  (void)index;
  return json_array_append_new(list, qd_gguf_json(NULL, value));
}

// The shortest decimal of an FP32 value is the one that was meant: 1e-06, not
// 9.999999974752427e-07.
json_t *qd_gguf_real(float v) {
  char text[32];
  for (int digits = 6; digits <= 9; ++digits) {
    snprintf(text, sizeof text, "%.*g", digits, (double)v);
    if (strtof(text, NULL) == v)
      break;
  }
  return json_real(strtod(text, NULL));
}

json_t *qd_gguf_json(const qg_file *g, const qg_kv *kv) {
  if (!kv)
    return NULL;
  switch (kv->type) {
  case QG_META_BOOL:
    return json_boolean(kv->val.u64);
  case QG_META_UINT8:
  case QG_META_UINT16:
  case QG_META_UINT32:
  case QG_META_UINT64:
    return kv->val.u64 <= INT64_MAX ? json_integer((json_int_t)kv->val.u64) : NULL;
  case QG_META_INT8:
  case QG_META_INT16:
  case QG_META_INT32:
  case QG_META_INT64:
    return json_integer(kv->val.i64);
  case QG_META_FLOAT32:
    return qd_gguf_real((float)kv->val.f64);
  case QG_META_FLOAT64:
    return json_real(kv->val.f64);
  case QG_META_STRING:
    return json_string(kv->val.str);
  case QG_META_ARRAY: {
    json_t *list = json_array();
    if (g && list && !qg_each(g, kv, add_element, list))
      return list;
    json_decref(list);
    return NULL;
  }
  default:
    return NULL;
  }
}

const qg_kv *qd_gguf_value(const qg_file *g, const char *key) {
  char full[256];
  snprintf(full, sizeof full, "%s.%s", qg_architecture(g), key);
  return qg_find_kv(g, full);
}

// Calls use for the tensor of that name, in any part, and returns what it does.
static int with_tensor(const qg_file *g, const char *name, int missing,
                       int (*use)(void *context, const qg_file *g, const qg_tensor *t), void *context) {
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i)
    if (!strcmp(qg_tensor_at(g, i)->name, name))
      return use(context, g, qg_tensor_at(g, i));
  // g is the first part, and the later ones follow in turn.
  char path[PATH_MAX], next[NAME_MAX + 1], ignored[1];
  const char *slash = strrchr(qg_path(g), '/'), *file = slash ? slash + 1 : qg_path(g);
  unsigned parts, part = part_of(file, &parts);
  if (!part || part == parts)
    return missing;
  part_name(next, file, part + 1, parts);
  snprintf(path, sizeof path, "%.*s%s", (int)(file - qg_path(g)), qg_path(g), next);
  qg_file *other = qg_open(path, ignored, 0);
  int result = other ? with_tensor(other, name, missing, use, context) : missing;
  qg_close(other);
  return result;
}

static int take_rows(void *rows, const qg_file *g, const qg_tensor *t) {
  (void)g;
  if (rows)
    *(uint64_t *)rows = t->shape[t->dims - 1];
  return 1;
}

int qd_gguf_tensor(const qg_file *g, const char *name, uint64_t *rows) {
  return with_tensor(g, name, 0, take_rows, rows);
}

typedef struct {
  float *out;
  uint64_t max;
} floats;

static int take_floats(void *context, const qg_file *g, const qg_tensor *t) {
  floats *to = context;
  if (t->type != QG_TYPE_F32 || !t->elements || t->elements > to->max)
    return -1;
  int fd = open(qg_path(g), O_RDONLY | O_CLOEXEC);
  ssize_t got = fd < 0 ? -1 : pread(fd, to->out, t->bytes, (off_t)(qg_data_offset(g) + t->offset));
  if (fd >= 0)
    close(fd);
  if (got < 0 || (uint64_t)got != t->bytes)
    return -1;
  to->max = t->elements;
  return 0;
}

uint64_t qd_gguf_floats(const qg_file *g, const char *name, float *out, uint64_t max) {
  floats to = {out, max};
  return with_tensor(g, name, -1, take_floats, &to) ? 0 : to.max;
}

int qd_gguf_constant(const qg_file *g, const char *name, float *value) {
  float all[4096];
  uint64_t n = qd_gguf_floats(g, name, all, sizeof all / sizeof *all);
  for (uint64_t i = 1; i < n; ++i)
    if (all[i] != all[0])
      return -1;
  if (n)
    *value = all[0];
  return n ? 0 : -1;
}

int qd_gguf_settings(json_t *config, const qg_file *g, const qd_gguf_setting *list) {
  for (; list->from; ++list) {
    const qg_kv *kv = qd_gguf_value(g, list->from);
    if (kv && json_object_set_new(config, list->to, qd_gguf_json(g, kv)))
      return -1;
  }
  return 0;
}

static json_t *config_json(const qg_file *g) {
  json_t *config = family_of(g)->config(g), *text = json_object_get(config, "text_config");
  uint64_t vocab = 0;
  const qg_kv *eos = qg_find_kv(g, "tokenizer.ggml.eos_token_id");
  if (!config ||
      (qd_gguf_tensor(g, "token_embd.weight", &vocab) &&
       json_object_set_new(text ? text : config, "vocab_size", json_integer((json_int_t)vocab))) ||
      (eos && json_object_set_new(config, "eos_token_id", qd_gguf_json(g, eos)))) {
    json_decref(config);
    return NULL;
  }
  return config;
}

typedef struct {
  uint64_t id;
  json_t *text;
} token_text;

static int take_token(void *context, uint64_t i, const qg_kv *value) {
  token_text *t = context;
  if (i != t->id)
    return 0;
  t->text = qd_gguf_json(NULL, value);
  return 1;
}

static json_t *tokenizer_config_json(const qg_file *g) {
  static const char *const names[][2] = {{"tokenizer.ggml.bos_token_id", "bos_token"},
                                         {"tokenizer.ggml.eos_token_id", "eos_token"},
                                         {"tokenizer.ggml.padding_token_id", "pad_token"}};
  json_t *config = json_object();
  const qg_kv *tokens = qg_find_kv(g, "tokenizer.ggml.tokens");
  const qg_kv *template = qg_find_kv(g, "tokenizer.chat_template");
  int bad = !config;
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i) {
    json_t *id = qd_gguf_json(g, qg_find_kv(g, names[i][0]));
    token_text t = {(uint64_t)json_integer_value(id), NULL};
    if (json_is_integer(id) && qg_each(g, tokens, take_token, &t) > 0)
      bad |= json_object_set_new(config, names[i][1], t.text);
    json_decref(id);
  }
  if (template)
    bad |= json_object_set_new(config, "chat_template", qd_gguf_json(g, template));
  if (!bad)
    return config;
  json_decref(config);
  return NULL;
}

// Whether the folder has weights that Quench reads before a GGUF file's.
static int has_safetensors(const char *directory) {
  static const char *const names[] = {"model.safetensors", "model.safetensors.index.json",
                                      "consolidated.safetensors.index.json",
                                      "quench_nemochonk.json"};
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i) {
    char path[PATH_MAX];
    struct stat st;
    snprintf(path, sizeof path, "%s/%s", directory, names[i]);
    if (!lstat(path, &st))
      return 1;
  }
  return 0;
}

// Jansson's stdio reader locks the FILE for every byte on macOS. Feed its
// buffered reader in blocks, without holding a second copy of the vocabulary.
static size_t read_block(void *dst, size_t size, void *stream) {
  return fread(dst, 1, size, stream);
}

json_t *qd_read_json_file(const char *path, size_t flags, json_error_t *error) {
  FILE *file = fopen(path, "rb");
  const int open_error = file ? 0 : errno;
  if (file) {
    json_t *root = json_load_callback(read_block, file, flags, error);
    int failed = ferror(file);
    fclose(file);
    if (!failed)
      return root;
    json_decref(root);
  }
  if (error) {
    *error = (json_error_t){.line = -1, .column = -1};
    snprintf(error->text, sizeof error->text, "%s", open_error ? strerror(open_error) : "read error");
  }
  return NULL;
}

json_t *qd_load_model_json(const char *path, size_t flags, json_error_t *error) {
  const char *slash = strrchr(path, '/'), *name = slash ? slash + 1 : path;
  json_t *(*make)(const qg_file *) = !strcmp(name, "config.json")             ? config_json
                                     : !strcmp(name, "tokenizer_config.json") ? tokenizer_config_json
                                                                              : NULL;
  struct stat st;
  char directory[PATH_MAX], file[NAME_MAX + 1], why[JSON_ERROR_TEXT_LENGTH];
  snprintf(directory, sizeof directory, "%.*s", slash ? (int)(slash - path) : 1, slash ? path : ".");
  const int own = !stat(path, &st) || errno != ENOENT;
  // The original's config.json may be there too. It can't say how the converter
  // stored the weights, so it only counts when Quench can't make one.
  if (!make || (own && (make != config_json || has_safetensors(directory) ||
                        !qd_gguf_known(directory))) ||
      !qd_gguf_find(directory, file, why, sizeof why))
    return qd_read_json_file(path, flags, error);
  json_t *made = NULL;
  qg_file *g = qd_gguf_open(directory, why, sizeof why);
  if (g && !family_of(g))
    unknown_family(g, why, sizeof why);
  else if (g && !(made = make(g)))
    fail(why, sizeof why, "cannot read the settings of %s", file);
  qg_close(g);
  if (!made && error) {
    *error = (json_error_t){.line = -1, .column = -1};
    snprintf(error->text, sizeof error->text, "%s", why);
  }
  return made;
}

// ---- Tensors ----------------------------------------------------------------

typedef struct {
  const qg_tensor *tensor;
  uint64_t data;  // where the file's payload starts
  uint64_t taken; // values that some name has used
  uint32_t file;
} source;

typedef struct {
  qd_gguf_listing *out;
  source *sources;
  uint32_t source_count, capacity;
  uint16_t groups, heads;
  char *error;
  size_t size;
} lister;

static int by_name(const void *a, const void *b) {
  return strcmp(((const source *)a)->tensor->name, ((const source *)b)->tensor->name);
}

static uint8_t dtype_of(uint32_t type) {
  // The kernels read BF16. The converter only widened these.
  return (uint8_t)(type == QG_TYPE_BF16 || type == QG_TYPE_F32 ? QD_TYPE_BF16
                   : type == QG_TYPE_F16                       ? QD_TYPE_F16
                                                               : QD_TYPE_GGML + type);
}

// Adds one tensor. s, if any, says how it is stored.
static int append(lister *l, const char *name, qd_tensor made, const qd_stored *s) {
  qd_gguf_listing *out = l->out;
  if (out->count == l->capacity) {
    uint32_t capacity = l->capacity ? 2 * l->capacity : 1024;
    qd_tensor *grown = realloc(out->tensors, capacity * sizeof *grown);
    if (!grown)
      return fail(l->error, l->size, "out of memory");
    out->tensors = grown;
    l->capacity = capacity;
  }
  made.name = strdup(name);
  if (made.name && s) {
    if ((made.stored = malloc(sizeof *made.stored)))
      *made.stored = *s;
    else
      free(made.name), made.name = NULL;
  }
  if (!made.name)
    return fail(l->error, l->size, "out of memory");
  out->tensors[out->count++] = made;
  return 0;
}

// The three tensors that an MLX file has for a quantized matrix.
static int append_affine(lister *l, const char *name, qd_tensor made, const qd_stored *s) {
  static const char *const fields[] = {"weight", "scales", "biases"};
  const size_t stem = strlen(name) - strlen(fields[0]);
  const uint64_t inputs = made.columns;
  for (int i = 0; i < 3; ++i) {
    char field[256];
    snprintf(field, sizeof field, "%.*s%s", (int)stem, name, fields[i]);
    made.dtype = i ? QD_TYPE_BF16 : QD_TYPE_U32;
    made.columns = i ? inputs / s->group : inputs * s->bits / 32;
    made.bytes = made.rows * made.columns * (i ? 2 : 4);
    if (append(l, field, made, s))
      return -1;
  }
  return 0;
}

static source *find(const lister *l, char *name) {
  const qg_tensor key = {.name = name};
  const source wanted = {.tensor = &key};
  return bsearch(&wanted, l->sources, l->source_count, sizeof wanted, by_name);
}

static source *find_in(const lister *l, const char *prefix, const char *layer, const char *from) {
  char name[256];
  snprintf(name, sizeof name, "%s%s%s", prefix, layer, from);
  return find(l, name);
}

static int add(lister *l, const char *prefix, const char *layer, const qd_gguf_name *n,
               const char *to_prefix, const char *to_layer) {
  char name[256];
  snprintf(name, sizeof name, "%s%s%s", prefix, layer, n->from);
  source *s = find(l, name);
  if (!s || (n->with && !find_in(l, prefix, layer, n->with)) ||
      (n->without && find_in(l, prefix, layer, n->without)))
    return 0;
  const qg_tensor *t = s->tensor;
  int one_row = (n->change & QD_GGUF_ONE_ROW) != 0, last_axis = (n->change & QD_GGUF_LAST_AXIS) != 0;
  int half = (n->change & (QD_GGUF_LEFT | QD_GGUF_RIGHT)) != 0;
  uint64_t all = one_row ? 1 : t->shape[t->dims - 1], rows = n->rows ? n->rows : all;
  uint64_t row_values = t->elements / all, row_bytes = t->bytes / all, unit = 0;
  uint32_t rank = t->dims + (uint32_t)(one_row || last_axis);
  if (n->first + rows > all || (half && (rank < 2 || row_values % 2 || (rank == 3 && t->shape[1] % 2))) ||
      qg_type_geometry(t->type, &unit, NULL) || row_values / (half ? 2 : 1) % unit)
    return fail(l->error, l->size, "%s: unexpected shape", name);
  if (half)
    row_values /= 2;
  s->taken += rows * row_values;
  if (n->change & QD_GGUF_IN_CONFIG)
    return 0;

  int keep_f32 = (n->change & QD_GGUF_F32) != 0;
  if (keep_f32 && t->type != QG_TYPE_F32)
    return fail(l->error, l->size, "%s: expected F32", name);
  uint8_t dtype = keep_f32 ? QD_TYPE_F32 : dtype_of(t->type);
  uint64_t bytes = dtype == QD_TYPE_BF16 ? 2 * rows * row_values : rows * row_bytes / (half ? 2 : 1);
  if (rank == 3 && dtype < QD_TYPE_GGML && n->change & QD_GGUF_IN_PLACE)
    return fail(l->error, l->size, "%s isn't quantized; Quench reads experts in packed types only",
                name);
  snprintf(name, sizeof name, "%s%s%s", to_prefix, to_layer, n->to);
  qd_gguf_listing *out = l->out;
  const uint64_t offset = s->data + t->offset + n->first * row_bytes, stored = rows * row_bytes;

  const int packed = dtype >= QD_TYPE_GGML, keep = (n->change & QD_GGUF_IN_PLACE) != 0;
  const int affine = n->group && (n->change & QD_GGUF_AFFINE || packed != keep) &&
                     rank == 2 && row_values % n->group == 0 && qd_ggml_unpacks(t->type);
  uint32_t change = n->change & ~(uint32_t)(QD_GGUF_ONE_ROW | QD_GGUF_LAST_AXIS |
                                             QD_GGUF_AFFINE | QD_GGUF_IN_PLACE);
  // In a full attention block the key and value have one 256-wide head.
  if ((change & QD_GGUF_GDP_ROWS) && rows == 256)
    change &= ~(uint32_t)QD_GGUF_GDP_ROWS;
  const uint32_t made_before = affine ? 3 : 1;
  qd_tensor *last = out->count >= made_before ? &out->tensors[out->count - made_before] : NULL;
  if (last && affine && !strcmp(last->name, name)) {
    // The rows that follow, in each of the three.
    if (!last->stored || last->stored->bytes[1] || last->stored->type != t->type ||
        last->shard != s->file || last->stored->bytes[0] / last->rows != row_bytes ||
        change || last->stored->change)
      return fail(l->error, l->size, "%s: its parts differ", name);
    for (int i = 0; i < 3; ++i) {
      last[i].bytes += last[i].bytes / last[i].rows * rows;
      last[i].rows += rows;
      last[i].stored->offset[1] = offset, last[i].stored->bytes[1] = stored;
    }
    return 0;
  }
  if (last && !strcmp(last->name, name)) {
    // The rows that follow. Both parts are whole tensors of one type and file.
    if (last->dtype != dtype || last->columns != (rank > 1 ? row_values : 0) ||
        last->shard != s->file || last->stored || change || t->type == QG_TYPE_F32)
      return fail(l->error, l->size, "%s: its parts differ", name);
    if (!(last->stored = malloc(sizeof *last->stored)))
      return fail(l->error, l->size, "out of memory");
    *last->stored = (qd_stored){{last->offset, offset}, {last->bytes, stored}, t->type, 0, 0, 0, 0, 0};
    last->rows += rows;
    last->bytes += bytes;
    return 0;
  }
  qd_tensor made = {.shard = s->file, .offset = offset, .bytes = bytes,
                    .rows = rows, .rank = rank, .dtype = dtype,
                    .in_place = dtype >= QD_TYPE_GGML && n->change & QD_GGUF_IN_PLACE &&
                                qd_ggml_unpacks(t->type),
                    .columns = t->dims > 2 ? t->shape[t->dims - 2] : rank > 1 ? row_values : 0};
  if (half && t->dims == 3)
    made.columns /= 2;
  qd_stored how = {{offset, 0}, {stored, 0}, t->type, l->groups, l->heads, change, 0, 0};
  if (change & QD_GGUF_TRANSPOSED) {
    if (rank != 2 || dtype != QD_TYPE_BF16)
      return fail(l->error, l->size, "%s: unexpected shape or type", name);
    made.rows = row_values, made.columns = rows;
  }
  if (change & QD_GGUF_MIX) {
    if (rank != 2 || rows != 3 || row_values != 3)
      return fail(l->error, l->size, "%s: expected a 3 x 3 retention matrix", name);
    made.rank = 1, made.columns = 0, made.bytes = rows * sizeof(float);
  }
  if (change & QD_GGUF_GDP_ROWS) {
    how.groups = 24, how.heads = 72; // three updates of each of 24 heads
    how.change = QD_GGUF_HEAD_ROWS;
  }
  if (affine) {
    how.group = n->group, how.bits = n->bits ? n->bits : 8;
    return append_affine(l, name, made, &how);
  }
  // Plain F32 vectors such as router biases already match their Metal layout.
  int transform = change != QD_GGUF_F32 && (change || t->type == QG_TYPE_F32);
  return append(l, name, made, transform ? &how : NULL);
}

static int list_names(lister *l, const qd_gguf_family *f, const qd_gguf_name *layer_names,
                      uint32_t layers, uint32_t drafts) {
  for (const qd_gguf_name *n = f->names; n->from; ++n)
    if (add(l, "", "", n, "", ""))
      return -1;
  for (uint32_t i = 0; i < layers; ++i) {
    char from[16], to[16];
    int draft = i >= layers - drafts;
    snprintf(from, sizeof from, "%u.", i);
    snprintf(to, sizeof to, "%u.", draft ? i - (layers - drafts) : i);
    for (const qd_gguf_name *n = layer_names; n->from; ++n)
      if (add(l, "blk.", from, n, draft ? f->draft_layers : f->layers, to))
        return -1;
    for (const qd_gguf_name *n = f->draft_names; draft && n->from; ++n)
      if (add(l, "blk.", from, n, "", ""))
        return -1;
  }
  // A tensor without a name here would be a part of the model that is left out.
  for (uint32_t i = 0; i < l->source_count; ++i)
    if (l->sources[i].taken != l->sources[i].tensor->elements)
      return fail(l->error, l->size, "%s: %s", l->sources[i].tensor->name,
                  l->sources[i].taken ? "unexpected shape" : "unknown tensor");
  return 0;
}

static uint32_t count_of(const qg_file *g, const char *key) {
  const qg_kv *kv = qd_gguf_value(g, key);
  return kv && kv->type == QG_META_UINT32 ? (uint32_t)kv->val.u64 : 0;
}

int qd_gguf_list(const char *directory, qd_gguf_listing *out, char *error, size_t size) {
  *out = (qd_gguf_listing){0};
  char file[NAME_MAX + 1], path[PATH_MAX];
  qg_file *first = qd_gguf_open(directory, error, size);
  if (!first)
    return -1;
  qd_gguf_find(directory, file, error, size);
  unsigned parts;
  if (!part_of(file, &parts))
    parts = 1;
  const qd_gguf_family *f = family_of(first);
  out->consolidated = f == &qd_gguf_nemochonk;
  qg_file **opened = calloc(parts, sizeof *opened);
  lister l = {.out = out, .error = error, .size = size,
              .groups = (uint16_t)count_of(first, "ssm.group_count"),
              .heads = (uint16_t)count_of(first, "ssm.time_step_rank")};
  uint32_t layers = count_of(first, "block_count"), drafts = count_of(first, "nextn_predict_layers");
  int status = 0;
  uint64_t total = 0;
  if (!opened || !(out->files = calloc(parts, sizeof *out->files)))
    status = fail(error, size, "out of memory");
  else if (!f)
    status = unknown_family(first, error, size);
  else if (!layers || layers > 1024 ||
           (!f->draft_model && (drafts >= layers || (drafts && !f->draft_layers))))
    status = fail(error, size, "%s: unexpected number of layers", file);
  if (opened)
    opened[0] = first;
  else
    qg_close(first);
  for (unsigned i = 0; i < parts && !status; ++i) {
    char name[NAME_MAX + 1];
    if (parts > 1)
      part_name(name, file, i + 1, parts);
    else
      snprintf(name, sizeof name, "%s", file);
    snprintf(path, sizeof path, "%s/%s", directory, name);
    if ((i && !(opened[i] = qg_open(path, error, size))) || !(out->files[i] = strdup(name)))
      status = -1;
    else {
      ++out->file_count;
      out->file_bytes += qg_file_bytes(opened[i]);
      total += qg_tensor_count(opened[i]);
    }
  }
  if (!status && !(l.sources = malloc((total ? total : 1) * sizeof *l.sources)))
    status = fail(error, size, "out of memory");
  for (unsigned i = 0; i < parts && !status; ++i)
    for (uint64_t j = 0; j < qg_tensor_count(opened[i]); ++j)
      l.sources[l.source_count++] =
          (source){qg_tensor_at(opened[i], j), qg_data_offset(opened[i]), 0, i};
  if (!status) {
    qsort(l.sources, l.source_count, sizeof *l.sources, by_name);
    const qd_gguf_name *ln = f->layer_names_for ? f->layer_names_for(first) : f->layer_names;
    status = list_names(&l, f, ln, layers, f->draft_model ? 0 : drafts);
  }
  free(l.sources);
  for (unsigned i = 0; opened && i < parts; ++i)
    qg_close(opened[i]);
  free(opened);
  return status;
}
