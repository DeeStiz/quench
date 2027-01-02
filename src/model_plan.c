// Memory planning shared by every family: binder simulation, safetensors
// headers, defaults, fit and the capacity search. See model_plan.h.
#include "model_plan_internal.h"

#include "bind_layout.h"
#include "engine.h"
#include "expert_store.h"
#include "int8_prefill.h"
#include "provider_policy.h"
#include "tuning.h"
#include "optimization_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

static const qd_family_planner *const k_planners[QD_ARCH_COUNT] = {
    [QD_ARCH_QWEN4] = &qd_plan_qwen4,
    [QD_ARCH_INKLING2] = &qd_plan_inkling2,
    [QD_ARCH_NEMOTRON_H] = &qd_plan_nemotron_h,
    [QD_ARCH_QWEN35] = &qd_plan_qwen35,
    [QD_ARCH_GEMMA4] = &qd_plan_gemma4,
    [QD_ARCH_MISTRAL5] = &qd_plan_mistral5,
    [QD_ARCH_MUSE_GLIMMER] = &qd_plan_muse_glimmer,
    [QD_ARCH_LFM3] = &qd_plan_lfm3,
    [QD_ARCH_QWEN4_EXP] = &qd_plan_qwen4_exp,
    [QD_ARCH_DORY2] = &qd_plan_dory2,
};

static const qd_family_planner *planner_of(qd_arch arch) {
  const qd_model_family *f = qd_family(arch);
  if (!f)
    return NULL;
  return f->engine == QD_ENGINE_DECODER ? &qd_plan_decoder : k_planners[arch];
}

int qd_plan_has_arch(qd_arch arch) {
  return planner_of(arch) != NULL;
}

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

uint64_t qd_plan_uint(const json_t *object, const char *key, uint64_t fallback) {
  const json_t *v = object ? json_object_get(object, key) : NULL;
  return json_is_integer(v) && json_integer_value(v) >= 0
             ? (uint64_t)json_integer_value(v)
             : fallback;
}

uint32_t qd_plan_count(const json_t *array, const char *value) {
  uint32_t n = 0;
  size_t i;
  const json_t *v;
  json_array_foreach(array, i, v) n += json_is_string(v) && !strcmp(json_string_value(v), value);
  return n;
}

// ---- Binder simulation ------------------------------------------------------

typedef struct {
  const char *name, *shard;
  uint64_t offset, bytes;
  uint8_t quantized;
  uint8_t copied; // whatever the rule says
} bind_item;

static int by_file(const void *a, const void *b) {
  const bind_item *x = a, *y = b;
  int s = strcmp(x->shard, y->shard);
  return s ? s : (x->offset > y->offset) - (x->offset < y->offset);
}
static int by_name(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}
static int ends_with(const char *s, const char *suffix) {
  size_t n = strlen(s), m = strlen(suffix);
  return n >= m && !strcmp(s + n - m, suffix);
}

// checkpoint_bind.c mark_quantized: trellis words, and the weight, scales
// and biases of every X.weight that has X.scales.
static int mark_quantized(bind_item *t, uint32_t n) {
  const char **names = malloc((n ? n : 1) * sizeof *names);
  if (!names)
    return -1;
  for (uint32_t i = 0; i < n; ++i)
    names[i] = t[i].name;
  qsort(names, n, sizeof *names, by_name);
  for (uint32_t i = 0; i < n; ++i) {
    if (ends_with(t[i].name, ".tq_words")) {
      t[i].quantized = 1;
      continue;
    }
    if (ends_with(t[i].name, ".weight_scale")) {
      size_t stem = strlen(t[i].name) - strlen("weight_scale");
      char name[512];
      if (stem + 14 > sizeof name)
        continue;
      memcpy(name, t[i].name, stem);
      strcpy(name + stem, "weight_packed");
      const char *key = name;
      if (!bsearch(&key, names, n, sizeof *names, by_name))
        continue;
      for (uint32_t j = 0; j < n; ++j)
        if (!strncmp(t[j].name, t[i].name, stem) &&
            (!strcmp(t[j].name + stem, "weight_packed") ||
             !strcmp(t[j].name + stem, "weight_scale") ||
             !strcmp(t[j].name + stem, "weight_offset") ||
             !strcmp(t[j].name + stem, "weight_min")))
          t[j].quantized = 1;
      continue;
    }
    if (!ends_with(t[i].name, ".scales"))
      continue;
    size_t stem = strlen(t[i].name) - strlen("scales");
    char name[512];
    if (stem + 7 > sizeof name)
      continue;
    memcpy(name, t[i].name, stem);
    strcpy(name + stem, "weight");
    const char *key = name;
    if (!bsearch(&key, names, n, sizeof *names, by_name))
      continue;
    for (uint32_t j = 0; j < n; ++j)
      if (!strncmp(t[j].name, t[i].name, stem) &&
          (!strcmp(t[j].name + stem, "weight") || !strcmp(t[j].name + stem, "scales") ||
           !strcmp(t[j].name + stem, "biases")))
        t[j].quantized = 1;
  }
  free(names);
  return 0;
}

// The binder's layout (bind_layout.c) over tensors sorted by file: each
// copy is its own buffer, and each span one file mapping rounded to whole
// pages. Duplicates are the copied bytes that a span's pages also cover.
static int bind_spans(const bind_item *t, uint32_t n, qd_map_rule rule, void *context, int mode,
                      qd_bind_bytes *out) {
  qd_bind_record *r = malloc((n ? n : 1) * sizeof *r);
  qd_bind_span *s = malloc((n ? n : 1) * sizeof *s);
  if (!r || !s) {
    free(r), free(s);
    return -1;
  }
  for (uint32_t i = 0, file = 0; i < n; ++i) {
    file += i && strcmp(t[i].shard, t[i - 1].shard);
    r[i] = (qd_bind_record){t[i].offset, t[i].bytes, file,
                            (uint8_t)(!t[i].copied && rule(t[i].name, t[i].offset,
                                                           t[i].quantized, context))};
    if (!r[i].zero_copy) {
      uint64_t copy = qd_pg(t[i].bytes);
      out->copies += copy;
      out->total += copy;
      out->largest = qd_max64(out->largest, copy);
      ++out->buffers;
    }
  }
  uint32_t spans = qd_bind_layout(r, n, QD_PLAN_PAGE, mode, s);
  for (uint32_t k = 0; k < spans; ++k) {
    uint64_t span = qd_pg(s[k].start % QD_PLAN_PAGE + s[k].end - s[k].start);
    out->total += span;
    out->largest = qd_max64(out->largest, span);
    ++out->buffers;
    // Copies inside the span, and copies before or after it that share its
    // first or last page.
    // Tensors never overlap, so in file order their ends ascend too.
    uint32_t first = s[k].first, file = r[first].file;
    uint64_t low = s[k].start / QD_PLAN_PAGE * QD_PLAN_PAGE, high = qd_pg(s[k].end);
    for (uint32_t i = first; i-- > 0 && r[i].file == file && r[i].offset + r[i].bytes > low;)
      out->duplicates += r[i].zero_copy ? 0 : qd_bind_overlap(&r[i], &s[k], r, QD_PLAN_PAGE);
    for (uint32_t i = first; i < n && r[i].file == file && r[i].offset < high; ++i)
      out->duplicates += r[i].zero_copy ? 0 : qd_bind_overlap(&r[i], &s[k], r, QD_PLAN_PAGE);
  }
  free(r), free(s);
  return 0;
}

static int generic_rule(const char *name, uint64_t offset, int quantized, void *context) {
  (void)name;
  int typed = *(const int *)context;
  return offset % 16 == 0 || (!typed && quantized);
}

static int plan_checkpoint(const qd_checkpoint *c, uint32_t component, int typed,
                           int (*keep)(const char *), qd_bind_bytes *out) {
  *out = (qd_bind_bytes){0};
  uint32_t total = qd_checkpoint_count(c), n = 0;
  bind_item *t = malloc((total ? total : 1) * sizeof *t);
  if (!t)
    return -1;
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *x = qd_checkpoint_tensor(c, i);
    if (x->component == component && x->bytes && (!keep || keep(x->name)))
      t[n++] = (bind_item){x->name, qd_checkpoint_shard(c, x->shard), x->offset, x->bytes, 0,
                             x->stored != NULL};
  }
  qsort(t, n, sizeof *t, by_file);
  int status = mark_quantized(t, n);
  if (!status)
    status = bind_spans(t, n, generic_rule, &typed, QD_BIND_SPLIT_COPIES, out);
  free(t);
  return status;
}

int qd_plan_bind_checkpoint(const qd_checkpoint *c, uint32_t component, int typed,
                            qd_bind_bytes *out) {
  return plan_checkpoint(c, component, typed, NULL, out);
}

int qd_plan_bind_selected(const qd_checkpoint *c, uint32_t component,
                           int (*keep)(const char *), qd_bind_bytes *out) {
  return plan_checkpoint(c, component, 1, keep, out);
}

int qd_plan_bind_file(qd_plan_tensor *tensors, uint32_t count, qd_map_rule rule,
                      void *context, qd_bind_bytes *out) {
  *out = (qd_bind_bytes){0};
  bind_item *t = malloc((count ? count : 1) * sizeof *t);
  if (!t)
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    t[i] = (bind_item){tensors[i].name, "", tensors[i].offset, tensors[i].bytes, 0, 0};
  qsort(t, count, sizeof *t, by_file);
  int status = bind_spans(t, count, rule, context, QD_BIND_WHOLE_GROUP, out);
  free(t);
  return status;
}

int qd_plan_read_safetensors(const char *path, qd_plan_tensor **tensors,
                             uint32_t *count, char *error, size_t size) {
  *tensors = NULL;
  *count = 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return fail(error, size, "%s: %s", path, strerror(errno));
  uint8_t raw[8];
  struct stat st;
  uint64_t header = 0;
  int status = fstat(fd, &st) || pread(fd, raw, 8, 0) != 8 ? -1 : 0;
  for (int i = 7; !status && i >= 0; --i)
    header = header << 8 | raw[i];
  if (status || header > (uint64_t)st.st_size - 8 || header > (256ull << 20)) {
    close(fd);
    return fail(error, size, "%s: not a safetensors file", path);
  }
  char *text = malloc(header + 1);
  status = !text || pread(fd, text, header, 8) != (ssize_t)header ? -1 : 0;
  close(fd);
  json_t *root = status ? NULL : json_loadb(text, header, 0, NULL);
  free(text);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, size, "%s: unreadable safetensors header", path);
  }
  uint64_t payload = (uint64_t)st.st_size - 8 - header;
  qd_plan_tensor *t = calloc(json_object_size(root) + 1, sizeof *t);
  const char *key;
  json_t *value;
  uint32_t n = 0;
  status = t ? 0 : fail(error, size, "out of memory");
  json_object_foreach(root, key, value) {
    if (status || !strcmp(key, "__metadata__") || !strncmp(key, "__pad__.", 8))
      continue;
    json_t *range = json_object_get(value, "data_offsets");
    json_t *b = json_array_get(range, 0), *e = json_array_get(range, 1);
    if (json_array_size(range) != 2 || !json_is_integer(b) || !json_is_integer(e) ||
        json_integer_value(b) < 0 || json_integer_value(e) < json_integer_value(b) ||
        (uint64_t)json_integer_value(e) > payload) {
      status = fail(error, size, "%s: %s: invalid data_offsets", path, key);
      continue;
    }
    uint64_t begin = (uint64_t)json_integer_value(b);
    char *name = strdup(key);
    if (!name) {
      status = fail(error, size, "out of memory");
      continue;
    }
    t[n++] = (qd_plan_tensor){name, 8 + header + begin, (uint64_t)json_integer_value(e) - begin};
  }
  json_decref(root);
  if (status) {
    qd_plan_free_tensors(t, n);
    return -1;
  }
  *tensors = t;
  *count = n;
  return 0;
}

void qd_plan_free_tensors(qd_plan_tensor *tensors, uint32_t count) {
  for (uint32_t i = 0; tensors && i < count; ++i)
    free(tensors[i].name);
  free(tensors);
}

// ---- Context ----------------------------------------------------------------

struct qd_plan_context {
  qd_arch arch;
  const qd_family_planner *planner;
  json_t *config;
  qd_checkpoint *checkpoint;
  char *directory;
  // The last weights plan and the draft settings it was made for.
  int cached;
  uint32_t cached_depth;
  int cached_dspark;
  char cached_dflash[1024];
  qd_plan_requant cached_requant;
  int cached_split; // without the experts
  qd_memory_plan weights;
  uint64_t memo[QD_PLAN_MEMO / 8];
  int experts_read; // the next two are known
  uint64_t expert_least, expert_all;
};

qd_plan_context *qd_plan_open(const char *directory, char *error, size_t size) {
  qd_arch arch = qd_detect_arch(directory, error, size);
  if (arch == QD_ARCH_UNKNOWN)
    return NULL;
  qd_plan_context *c = calloc(1, sizeof *c);
  int consolidated;
  if (!c || !(c->directory = strdup(directory))) {
    fail(error, size, "out of memory");
    qd_plan_close(c);
    return NULL;
  }
  // config.json, or a Mistral consolidated checkpoint's params.json.
  if (!(c->config = qd_load_model_config(directory, &consolidated, error, size))) {
    qd_plan_close(c);
    return NULL;
  }
  c->arch = arch;
  c->planner = planner_of(arch);
  if (!c->planner) {
    const qd_model_family *f = qd_family(arch);
    fail(error, size, "%s: no memory planner for %s", directory, f ? f->display_name : "this family");
    qd_plan_close(c);
    return NULL;
  }
  // Qwen3.5 also reads a lone model.safetensors without an index.
  char first[512];
  if (!(c->checkpoint = qd_checkpoint_open(directory, first, sizeof first)) &&
      !(arch == QD_ARCH_QWEN35 &&
        (c->checkpoint = qd_checkpoint_open_single(directory, error, size)))) {
    const qd_model_family *f = qd_family(arch);
    fail(error, size, "%s: the %s engine cannot read this checkpoint: %s", directory,
         f ? f->display_name : "", first);
    qd_plan_close(c);
    return NULL;
  }
  if (qd_checkpoint_runnable(c->checkpoint, first, sizeof first)) {
    fail(error, size, "%s: %s", directory, first);
    qd_plan_close(c);
    return NULL;
  }
  // The adapter's own checks. Only the planner's synthetic tests, whose tiny
  // checkpoints no engine would load, turn them off.
  const char *skip = getenv("QUENCH_PLAN_SKIP_ADAPTER_CHECK");
  char refused[768];
  if (c->planner->validate && !(skip && !strcmp(skip, "1")) &&
      c->planner->validate(directory, refused, sizeof refused)) {
    const qd_model_family *f = qd_family(arch);
    fail(error, size, "%s: the %s engine would refuse this checkpoint: %s", directory,
         f ? f->display_name : "", refused);
    qd_plan_close(c);
    return NULL;
  }
  return c;
}

void qd_plan_close(qd_plan_context *c) {
  if (!c)
    return;
  qd_checkpoint_close(c->checkpoint);
  json_decref(c->config);
  free(c->directory);
  free(c);
}

qd_arch qd_plan_arch(const qd_plan_context *c) { return c->arch; }

// The checkpoint size the server's capacity rule uses: every *.safetensors
// in DIR, symlinks followed; 0 when one is empty or unreadable (the server
// then keeps 65,536).
static uint64_t weight_bytes(const char *dir, const char *suffix) {
  DIR *d = opendir(dir);
  if (!d)
    return 0;
  uint64_t total = 0;
  struct dirent *e;
  char path[4096];
  while ((e = readdir(d))) {
    if (!ends_with(e->d_name, suffix))
      continue;
    struct stat st;
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    if (stat(path, &st) || !st.st_size || (uint64_t)st.st_size > UINT64_MAX - total) {
      total = 0;
      break;
    }
    total += (uint64_t)st.st_size;
  }
  closedir(d);
  return total;
}

uint32_t qd_plan_default_capacity(qd_arch arch, const char *directory,
                                  const char *dflash_dir, int nvfp4,
                                  const qd_hardware *hw) {
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  if (!pol->supports_tuning || !nvfp4 || !hw || !hw->unified)
    return pol->default_capacity;
  // It applies where the verified family's measured defaults do.
  qd_gpu_support gpu;
  qd_hardware_support(hw, &gpu);
  if (!gpu.tuned)
    return pol->default_capacity;
  int dflash = dflash_dir && *dflash_dir;
  uint64_t weights = weight_bytes(directory, ".safetensors"), draft = 0;
  if (!weights)
    weights = weight_bytes(directory, ".gguf");
  if (dflash)
    draft = weight_bytes(dflash_dir, ".safetensors");
  if (!weights || (dflash && (!draft || draft > UINT64_MAX - weights)))
    return pol->default_capacity;
  return tune_context(hw->memory, hw->working_set, weights + draft, (tune_options){0});
}

uint32_t qd_plan_recommended(qd_arch arch, uint32_t fits, uint32_t tight, const qd_hardware *hw) {
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  qd_gpu_support gpu;
  qd_hardware_support(hw, &gpu);
  uint32_t best = gpu.tuned && pol->long_context ? pol->long_context : pol->default_capacity;
  return (uint32_t)qd_min64(best, fits ? fits : tight);
}

uint32_t qd_plan_position_limit(const qd_plan_context *c, uint32_t *model) {
  return qd_config_positions(c->config, model);
}

int qd_plan_past_limit(const qd_plan_context *c, uint32_t capacity, char *error, size_t size) {
  uint32_t own, limit = qd_plan_position_limit(c, &own);
  if (capacity <= limit)
    return 0;
  if (own == limit)
    fail(error, size, "capacity %u is past the model's maximum of %u positions", capacity, own);
  else if (own)
    fail(error, size, "capacity %u is past the %u positions Quench runs %s at (the model's own "
                      "maximum is %u)", capacity, limit, qd_family(c->arch)->display_name, own);
  else
    fail(error, size, "capacity %u is past the %u positions Quench runs %s at", capacity, limit,
         qd_family(c->arch)->display_name);
  return 1;
}

static int resolve(const qd_plan_context *c, const qd_plan_options *o, qd_plan_settings *s,
                   char *error, size_t size) {
  static const qd_plan_options none = {.kv_nvfp4 = -1, .mtp_depth = -1};
  if (!o)
    o = &none;
  const qd_provider_policy *pol = qd_provider_policy_for_arch(c->arch);
  uint32_t caps = qd_capabilities(c->arch);
  const qd_model_family *family = qd_family(c->arch);
  const char *name = family ? family->display_name : "this family";
  if (o->dflash_dir && !(caps & QD_CAP_DFLASH))
    return fail(error, size, "%s takes no draft model", name);
  int dflash = o->dflash_dir && *o->dflash_dir;
  int depth = dflash ? 0 : o->mtp_depth >= 0 ? o->mtp_depth : (int)pol->default_mtp_depth;
  // Inkling's --mtp N drafts with its DSpark sidecar.
  if (depth && !(caps & (QD_CAP_MTP | QD_CAP_DSPARK)))
    return fail(error, size, "%s has no MTP head", name);
  if (c->arch == QD_ARCH_MISTRAL5 && depth > 3)
    return fail(error, size, "NemoChonk supports --mtp 0..3");
  if (o->mtp_depth > 0 && dflash)
    return fail(error, size, "MTP and DFlash2 are exclusive");
  if (o->kv_nvfp4 > 0 && !qd_kv_supported(caps, o->kv_nvfp4)) {
    if (caps & (QD_CAP_NVFP4 | QD_CAP_KV_Q8))
      return fail(error, size, "%s does not support --kv-cache %s", name,
                  qd_kv_name(o->kv_nvfp4));
    return fail(error, size, "%s requires --kv-cache bf16", name);
  }
  if (o->prefill == QD_PREFILL_INT8 && !(caps & QD_CAP_INT8_PREFILL))
    return fail(error, size, "%s has no 8-bit prompt processing (use --prefill bf16)", name);
  const qd_plan_requant *q = &o->requant;
  if ((q->expert_bits || q->rest_bits || q->no_vision || q->no_mtp) &&
      c->arch != QD_ARCH_MISTRAL5)
    return fail(error, size, "requantised variants (--expert-bits, --rest-bits, --no-vision, "
                             "--no-mtp) are planned for Mistral 5 NemoChonk only");
  if (o->expert_bytes && o->expert_bytes != QD_EXPERTS_ALL && !(caps & QD_CAP_SSD_EXPERTS))
    return fail(error, size, "%s keeps all its weights in memory", name);
  if (q->expert_bits < 0 || q->expert_bits > 16 || q->rest_bits < 0 || q->rest_bits > 16)
    return fail(error, size, "bits per weight must be 0 (as stored) to 16");
  *s = (qd_plan_settings){
      .capacity = o->capacity ? o->capacity : pol->default_capacity,
      .chunk = o->chunk ? o->chunk : qd_hardware_default_chunk(pol->default_chunk, o->hardware),
      .depth = (uint32_t)depth,
      .vocab_limit = depth && (caps & QD_CAP_MTP) ? pol->default_mtp_vocab_limit : 0,
      .copy_gram = c->arch == QD_ARCH_MISTRAL5 && depth ? 0 : pol->default_copy_gram,
      .gpu_cores = o->hardware ? o->hardware->gpu_cores : 0,
      // Omitted --kv-cache: the server's default (QUENCH_KV_CACHE=nvfp4 for
      // tuned families, else BF16).
      .nvfp4 = o->kv_nvfp4 >= 0
                   ? o->kv_nvfp4
                   : (pol->supports_tuning && tune_default_nvfp4() ? QD_KV_NVFP4 : QD_KV_BF16),
      .batch_verify = pol->batch_verify,
      .int8_prefill = o->hardware && qd_int8_prefill((qd_prefill)o->prefill, o->hardware, NULL, 0),
      .dspark = (caps & QD_CAP_DSPARK) && (depth > 0 || (pol->batch_verify && !o->no_dspark)),
      .dflash_dir = dflash ? o->dflash_dir : NULL,
      .prompt = o->prompt,
      .tokens = o->tokens ? o->tokens : 1,
      .requant = o->requant};
  // The server and generator omit default MTP on headless Qwen4 exports.
  // A positive explicit depth still needs a head (plan_qwen4.c).
  int headless = c->arch == QD_ARCH_QWEN4 && !dflash && o->mtp_depth <= 0 &&
                 !qd_checkpoint_payload(c->checkpoint, QD_MTP);
  if (o->plain || headless) {
    if (o->mtp_depth > 0 || dflash)
      return fail(error, size, "--plain takes no drafts");
    s->depth = s->vocab_limit = s->copy_gram = 0;
    s->batch_verify = s->dspark = 0;
  }
  qd_engine_options engine = {.depth = s->depth, .batch_verify = s->batch_verify,
                              .vocab_limit = s->vocab_limit, .copy_gram = s->copy_gram,
                              .prefill = o->prefill, .kv_cache_q4 = s->nvfp4,
                              .dflash_dir = s->dflash_dir};
  qd_optimization choice = qd_resolve_optimization_checkpoint(
      c->arch, &engine, o->hardware, !o->nonauto, c->config, c->checkpoint, o->metallib);
  s->verifier = qd_verify_name(choice.selected);
  // quench-server's default for tuned families with NVFP4 KV (tune_context).
  if (!o->capacity)
    s->capacity = qd_plan_default_capacity(c->arch, c->directory, s->dflash_dir, s->nvfp4,
                                           o->hardware);
  // A default stops at the model's positions; a request does not.
  if (o->capacity && qd_plan_past_limit(c, o->capacity, error, size))
    return -1;
  s->capacity = (uint32_t)qd_min64(s->capacity, qd_plan_position_limit(c, NULL));
  if (!s->chunk || s->chunk > 2048)
    return fail(error, size, "chunk must be 1 to 2048");
  if (s->prompt && !qd_request_fits(s->capacity, s->prompt, s->tokens))
    return fail(error, size, "a prompt of %u IDs and %u output IDs is past capacity %u",
                s->prompt, s->tokens, s->capacity);
  return 0;
}

static qd_plan_source source_of(qd_plan_context *c) {
  const json_t *text = json_object_get(c->config, "text_config");
  if (!json_is_object(text))
    text = json_object_get(c->config, "llm_config");
  return (qd_plan_source){c->directory, c->config, json_is_object(text) ? text : c->config,
                          c->checkpoint, c->memo};
}

// The plan with this much memory for experts, or with all of them (0).
static int plan_with(qd_plan_context *c, const qd_plan_options *options, uint64_t experts,
                     qd_memory_plan *p, char *error, size_t size) {
  qd_plan_settings s;
  if (resolve(c, options, &s, error, size))
    return -1;
  s.expert_bytes = experts;
  qd_plan_source src = source_of(c);
  const char *dflash = s.dflash_dir ? s.dflash_dir : "";
  if (!c->cached || c->cached_depth != (s.depth > 0) || c->cached_dspark != s.dspark ||
      strcmp(c->cached_dflash, dflash) || c->cached_split != (experts != 0) ||
      memcmp(&c->cached_requant, &s.requant, sizeof s.requant)) {
    c->weights = (qd_memory_plan){.arch = c->arch,
                                  .disk_bytes = qd_checkpoint_disk_bytes(c->checkpoint)};
    c->weights.max_capacity = qd_plan_position_limit(c, &c->weights.model_positions);
    if (c->planner->weights(&src, &s, &c->weights, error, size)) {
      c->cached = 0;
      return -1;
    }
    c->cached = 1;
    c->cached_depth = s.depth > 0;
    c->cached_dspark = s.dspark;
    snprintf(c->cached_dflash, sizeof c->cached_dflash, "%s", dflash);
    c->cached_requant = s.requant;
    c->cached_split = experts != 0;
  }
  *p = c->weights;
  p->experts = experts;
  p->expert_all = experts ? c->expert_all : 0;
  p->largest_buffer = qd_max64(p->largest_buffer, qd_min64(experts, QD_STORE_BUFFER));
  p->capacity = s.capacity;
  p->chunk = s.chunk;
  p->mtp_depth = s.depth;
  p->kv_nvfp4 = (uint8_t)s.nvfp4;
  snprintf(p->drafts, sizeof p->drafts, "%s",
           s.dflash_dir                    ? qd_family_draft(c->arch)
           : s.dspark && p->draft_weights  ? (s.copy_gram ? "dspark+copy" : "dspark")
           : s.depth                       ? "mtp"
           // The consolidated preview only estimates its embedded MTP head.
           : c->arch == QD_ARCH_MISTRAL5 && p->draft_weights ? "mtp head (unused)"
           : c->arch == QD_ARCH_QWEN35 && s.nvfp4 ? "none"
           : s.copy_gram                   ? "copy"
                                           : "none");
  qd_memory_plan base = *p;
  if (c->planner->runtime(&src, &s, p, error, size))
    return -1;
  if (s.capacity > p->max_capacity) {
    // This adapter stops before the model's own maximum (a Qwen3.5 loop).
    if (options && options->capacity)
      return fail(error, size, "capacity %u is past the %u positions this model runs at", s.capacity,
                  p->max_capacity);
    s.capacity = base.capacity = p->max_capacity;
    if (s.prompt && !qd_request_fits(s.capacity, s.prompt, s.tokens))
      return fail(error, size, "a prompt of %u IDs and %u output IDs is past the %u positions this model runs at",
                  s.prompt, s.tokens, s.capacity);
    *p = base;
    if (c->planner->runtime(&src, &s, p, error, size))
      return -1;
  }
  p->total = p->weights + p->draft_weights + p->state + p->kv + p->scratch + p->media + p->experts;
  return 0;
}

static int read_experts(qd_plan_context *c, char *error, size_t size) {
  if (c->experts_read || !c->planner->experts)
    return 0;
  qd_plan_source src = source_of(c);
  if (c->planner->experts(&src, &c->expert_least, &c->expert_all, error, size))
    return -1;
  c->experts_read = 1;
  return 0;
}

// The plan whose experts get what the rest leaves of the comfortable share of
// memory. When that is less than the model needs, the plan has the least it can.
static int plan_streamed(qd_plan_context *c, const qd_plan_options *options, qd_memory_plan *p,
                         char *error, size_t size) {
  if (plan_with(c, options, c->expert_least, p, error, size))
    return -1;
  uint64_t limit = qd_hardware_gpu_limit(options->hardware), rest = p->total - p->experts;
  limit -= limit / 8;
  uint64_t room = qd_min64(limit > rest ? limit - rest : 0, c->expert_all);
  return room > c->expert_least ? plan_with(c, options, room, p, error, size) : 0;
}

int qd_plan_eval(qd_plan_context *c, const qd_plan_options *options, qd_memory_plan *p,
                 char *error, size_t size) {
  uint64_t asked = options ? options->expert_bytes : 0;
  if (asked && asked != QD_EXPERTS_ALL) {
    if (read_experts(c, error, size))
      return -1;
    if (asked < c->expert_least)
      return fail(error, size, "%.1f GiB for experts is too little; this model needs %.1f GiB",
                  (double)asked / (1 << 30), (double)c->expert_least / (1 << 30));
    return plan_with(c, options, asked < c->expert_all ? asked : 0, p, error, size);
  }
  if (plan_with(c, options, 0, p, error, size))
    return -1;
  if (asked || !options || !options->hardware || qd_plan_fit(p, options->hardware) != QD_FIT_NO)
    return 0;
  if (read_experts(c, error, size))
    return -1;
  qd_memory_plan streamed;
  if (!c->expert_least)
    return 0;
  if (plan_streamed(c, options, &streamed, error, size))
    return -1;
  if (qd_plan_fit(&streamed, options->hardware) != QD_FIT_NO)
    *p = streamed;
  return 0;
}

int qd_expert_memory_parse(const char *s, uint64_t *out) {
  char *end;
  double gib = strtod(s, &end);
  if (!strcmp(s, "auto"))
    *out = 0;
  else if (!strcmp(s, "all"))
    *out = QD_EXPERTS_ALL;
  else if (*s && !*end && gib > 0 && gib < 16384)
    *out = (uint64_t)(gib * (1 << 30));
  else
    return -1;
  return 0;
}

uint64_t qd_plan_scratch_limit(void) { return QD_ENGINE_SCRATCH_LIMIT; }

qd_fit qd_plan_fit(const qd_memory_plan *p, const qd_hardware *hw) {
  // Each adapter refuses graph scratch past this, however much memory there is.
  if (p->scratch > QD_ENGINE_SCRATCH_LIMIT)
    return QD_FIT_NO;
  uint64_t limit = qd_hardware_gpu_limit(hw);
  if (p->total > limit || (hw->max_buffer && p->largest_buffer > hw->max_buffer))
    return QD_FIT_NO;
  if (p->experts && p->experts < p->expert_all / 2)
    return QD_FIT_TIGHT;
  return p->total > limit - limit / 8 ? QD_FIT_TIGHT : QD_FIT_YES;
}

const char *qd_fit_name(qd_fit fit) {
  return fit == QD_FIT_YES ? "fits" : fit == QD_FIT_TIGHT ? "tight" : "does not fit";
}

static uint32_t max_capacity(qd_plan_context *c, qd_plan_options o, const qd_hardware *hw,
                             qd_fit want) {
  qd_memory_plan p;
  char error[256];
  uint32_t lo = 0, hi = QD_ENGINE_MAX_CAPACITY / 1024; // capacities in KiB
  // The default capacity stops at the model's own limit, which can be under
  // 1,024 positions (a Qwen3.5 loop's initial state); plan that one directly.
  o.capacity = 0;
  if (qd_plan_eval(c, &o, &p, error, sizeof error))
    return 0;
  uint32_t most = p.max_capacity;
  if (most < 1024) {
    o.capacity = most;
    return !qd_plan_eval(c, &o, &p, error, sizeof error) && qd_plan_fit(&p, hw) <= want ? most
                                                                                       : 0;
  }
  hi = qd_min64(hi, most / 1024);
  while (lo < hi) {
    uint32_t mid = (lo + hi + 1) / 2;
    o.capacity = mid * 1024;
    if (!qd_plan_eval(c, &o, &p, error, sizeof error) && qd_plan_fit(&p, hw) <= want)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo * 1024;
}

uint32_t qd_plan_max_capacity(qd_plan_context *c, const qd_plan_options *options,
                              const qd_hardware *hw, qd_fit want) {
  static const qd_plan_options none = {.kv_nvfp4 = -1, .mtp_depth = -1};
  qd_plan_options o = options ? *options : none;
  if (o.expert_bytes || !c->planner->experts)
    return max_capacity(c, o, hw, want);
  qd_plan_options all = o;
  all.expert_bytes = QD_EXPERTS_ALL;
  uint32_t most = max_capacity(c, all, hw, QD_FIT_TIGHT);
  if (most)
    return want == QD_FIT_TIGHT ? most : max_capacity(c, all, hw, want);
  o.hardware = hw;
  return max_capacity(c, o, hw, want);
}
