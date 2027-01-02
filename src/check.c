// quench check MODEL: which family a model is, what it can do, and whether
// (and with how much context) it runs on this Mac. Reads config.json and
// safetensors headers only.
#include "check.h"
#include "cli.h"
#include "docs_url.h"
#include "gguf_model.h"
#include "inkling2_vision_file.h"
#include "nemochonk_mtp.h"
#include "gemma_media_memory.h"
#include "gemma_mmproj.h"
#include "nemochonk_vision_file.h"
#ifdef __APPLE__
#include "program_path.h"
#include <unistd.h>
#endif
#include "mistral5_config.h"

#include "checkpoint.h"
#include "exl3.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "model_dirs.h"
#include "model_family.h"
#include "model_plan.h"
#include "qwen3_tts.h"

#include <ctype.h>
#include <math.h>
#include <dirent.h>
#include <limits.h>
#include <jansson.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GiB (1024.0 * 1024.0 * 1024.0)

static int usage(FILE *out, int status) {
  fputs("usage: quench check MODEL [--capacity N|max] [--chunk N] [--kv-cache bf16|nvfp4|q8|k8v4]\n"
        "                    [--prefill auto|bf16|int8] [--mtp N] [--dflash DIR]\n"
        "                    [--expert-memory auto|all|GIB]\n"
        "                    [--no-dspark] [--plain] [--prompt N [--tokens N]]\n"
        "                    [--expert-bits B] [--rest-bits B] [--no-vision] [--no-mtp]\n"
        "                    [--memory-gib G [--gpu-family N]] [--json]\n"
        "       quench check --kernels  (model-free Metal check on an idle Mac)\n"
        "  Plans MODEL's memory on this Mac, or on a Mac with G GiB of unified memory\n"
        "  and Apple GPU family N (7 = M1, 8 = M2, 9 = M3 and M4, 10 = M5, 11 = M6).\n"
        "  --prompt plans the graph scratch of one request of N prompt IDs (and --tokens\n"
        "  output IDs, 1 by default) on a fresh engine, as quench-generate reports it.\n"
        "  --plain plans decoding without drafts, as quench-generate --mtp 0 runs it.\n"
        "  --expert-memory keeps this much of a NemoChonk's experts in memory and reads the\n"
        "  others from the SSD. auto does that only for a model that does not fit.\n"
        "  --expert-bits and --rest-bits plan a requantised Mistral 5 NemoChonk: routed\n"
        "  experts and the other large matrices at B effective bits per weight, scales\n"
        "  included; --no-vision and --no-mtp drop its vision encoder and MTP head.\n"
        "  Exit status: 0 fits, 1 does not fit or this GPU cannot run Quench,\n"
        "  2 usage or an option the family rejects, 3 unsupported or unreadable model.\n",
        out);
  return status;
}

// A finite memory size from 1/16 GiB to 16 TiB.
static int parse_gib(const char *s, double *out) {
  char *end;
  double v = strtod(s, &end);
  if (!*s || *end || !isfinite(v) || v < 0.0625 || v > 16384)
    return 0;
  *out = v;
  return 1;
}

// Effective bits per weight, scales included: 1 to 16.
static int parse_bits(const char *s, double *out) {
  char *end;
  double v = strtod(s, &end);
  if (!*s || *end || !isfinite(v) || v < 1 || v > 16)
    return 0;
  *out = v;
  return 1;
}

static int parse_uint(const char *s, uint32_t max, uint32_t *out) {
  char *end;
  unsigned long v = strtoul(s, &end, 10);
  if (!*s || *end || *s == '-' || !v || v > max)
    return -1;
  *out = (uint32_t)v;
  return 0;
}

// Letters only, so "qwen5_moe" and "qwen4_moe" compare equal.
static void letters(const char *s, char *out, size_t size) {
  size_t n = 0;
  for (; s && *s && n + 1 < size; ++s)
    if (isalpha((unsigned char)*s))
      out[n++] = (char)tolower((unsigned char)*s);
  out[n] = 0;
}

// A model_type's version: its first number, with a following "_5" or ".5"
// as the fraction (qwen3_5 is 3.5); -1 without one.
static double version(const char *s) {
  while (s && *s && !isdigit((unsigned char)*s))
    ++s;
  if (!s || !*s)
    return -1;
  char *end;
  double v = strtod(s, &end);
  if ((*end == '_' || *end == '.') && isdigit((unsigned char)end[1]) && !isdigit((unsigned char)end[2]))
    v += (end[1] - '0') / 10.0;
  return v;
}

// The supported family whose model_type has the same name apart from its
// version ("qwen5_moe" and "qwen4_moe"). *relation is "a newer version of",
// "an older relative of" or "a variant of".
static const qd_model_family *nearest(const char *model_type, const char **relation) {
  char want[64], have[64];
  letters(model_type, want, sizeof want);
  if (!*want)
    return NULL;
  for (uint32_t i = 0; i < qd_family_count(); ++i) {
    const qd_model_family *f = qd_family_at(i);
    for (uint32_t j = 0; j < f->match_count; ++j) {
      const char *type = f->matches[j].model_type && f->matches[j].model_type != QD_ABSENT
                             ? f->matches[j].model_type
                             : f->matches[j].text_model_type;
      if (!type || type == QD_ABSENT)
        continue;
      letters(type, have, sizeof have);
      if (strcmp(want, have))
        continue;
      double a = version(model_type), b = version(type);
      *relation = a > b ? "a newer version of" : a < b ? "an older relative of" : "a variant of";
      return f;
    }
  }
  return NULL;
}

static void capability_list(qd_arch arch, uint32_t caps, char *out, size_t size) {
  static const struct {
    uint32_t bit;
    const char *name;
  } names[] = {{QD_CAP_CHAT, "chat"},       {QD_CAP_TOOLS, "tools"},
               {QD_CAP_IMAGE, "images"},    {QD_CAP_AUDIO, "audio"},
               {QD_CAP_VIDEO, "video"},     {QD_CAP_MTP, "MTP drafts"},
               {QD_CAP_DFLASH, "DFlash2"},  {QD_CAP_DSPARK, "DSpark"},
               {QD_CAP_COPIES, "copy drafts"}, {QD_CAP_NVFP4, "NVFP4 KV cache"},
               {QD_CAP_KV_Q8, "Q8/K8V4 KV cache"},
               {QD_CAP_REUSE, "prefix reuse"}, {QD_CAP_PARK, "parking"}};
  size_t n = 0;
  out[0] = 0;
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    if (caps & names[i].bit)
      n += (size_t)snprintf(out + n, n < size ? size - n : 0, "%s%s", n ? ", " : "",
                            names[i].bit == QD_CAP_DFLASH && strcmp(qd_family_draft(arch), "dflash2")
                                ? "draft model" : names[i].name);
}

static void describe_hardware(const qd_hardware *hw) {
  printf("  Mac: %s%s%.0f GiB %s memory", hw->gpu[0] ? hw->gpu : "", hw->gpu[0] ? ", " : "",
         (double)hw->memory / GiB, hw->unified ? "unified" : "");
  if (hw->apple_family)
    printf(", Apple GPU family %u", hw->apple_family);
  if (hw->gpu_cores)
    printf(", %u GPU cores", hw->gpu_cores);
  printf(", GPU working set %.1f GiB%s\n", (double)qd_hardware_gpu_limit(hw) / GiB,
         hw->measured && hw->working_set ? "" : " (estimated)");
}

// Safetensors bytes in a directory, for checkpoints the index cannot read.
static uint64_t safetensors_bytes(const char *dir) {
  char path[4096];
  uint64_t total = 0;
  DIR *d = opendir(dir);
  for (struct dirent *e; d && (e = readdir(d));) {
    size_t n = strlen(e->d_name);
    struct stat st;
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    if (n > 12 && !strcmp(e->d_name + n - 12, ".safetensors") && !stat(path, &st) &&
        S_ISREG(st.st_mode))
      total += (uint64_t)st.st_size;
  }
  if (d)
    closedir(d);
  return total;
}

// The size that the index of a checkpoint gives, for one without its weights.
static uint64_t indexed_bytes(const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", dir);
  json_t *index = json_load_file(path, 0, NULL);
  double total = json_number_value(json_object_get(json_object_get(index, "metadata"), "total_size"));
  json_decref(index);
  return total > 0 && total < 1e18 ? (uint64_t)total : 0;
}

// Models that are no version of a supported one by their name, but whose needs
// are known.
static const struct {
  const char *model_type, *name;
  qd_arch relative; // supported, and the closest in design
  const char *needs;
} k_known[] = {
    {"glm_loop", "GLM-5.4", QD_ARCH_GLM,
     "It runs its middle layers twice and attends to selected positions, which no engine here "
     "does yet\n  (" QD_DOCS "roadmap-models.md#glm-54)."},
};

// One position's rows of latent attention in every stored layer, 0 for other
// models. A repeated layer keeps only a short window more.
static uint64_t latent_row_bytes(const json_t *config) {
  const json_t *text = json_object_get(config, "text_config");
  text = text ? text : config;
  json_int_t layers = json_integer_value(json_object_get(text, "num_hidden_layers"));
  json_int_t latent = json_integer_value(json_object_get(text, "kv_lora_rank"));
  json_int_t rotary = json_integer_value(json_object_get(text, "qk_rope_head_dim"));
  if (layers <= 0 || layers > 4096 || latent <= 0 || latent > 65536 || rotary < 0 || rotary > 65536)
    return 0;
  return (uint64_t)layers * (uint64_t)(latent + rotary) * 2u;
}

// An unsupported model: what it resembles and whether its weights would fit.
static int unsupported(const char *dir, const char *reason, const qd_hardware *hw,
                       uint32_t capacity, int json) {
  int consolidated;
  char ignored[512];
  json_t *config = qd_load_model_config(dir, &consolidated, ignored, sizeof ignored);
  // A Mistral consolidated params.json has no model_type of its own.
  const char *type = consolidated ? qd_consolidated_model_type(config)
                                  : json_string_value(json_object_get(config, "model_type"));
  const char *text_type = json_string_value(
      json_object_get(json_object_get(config, "text_config"), "model_type"));
  const char *relation = NULL;
  const qd_model_family *f = type ? nearest(type, &relation) : NULL;
  if (!f && text_type)
    f = nearest(text_type, &relation);
  qd_arch chat = config ? qd_chat_family_of_config(config) : QD_ARCH_UNKNOWN;
  const qd_model_family *speaks = chat != QD_ARCH_UNKNOWN ? qd_family(chat) : NULL;
  char error[512];
  qd_checkpoint *c = qd_checkpoint_open(dir, error, sizeof error);
  if (!c)
    c = qd_checkpoint_open_single(dir, error, sizeof error);
  uint64_t weights = c ? qd_checkpoint_payload(c, QD_BACKBONE) + qd_checkpoint_payload(c, QD_MTP)
                       : safetensors_bytes(dir);
  qd_checkpoint_close(c);
  if (!weights)
    weights = indexed_bytes(dir);
  const char *name = NULL, *needs = NULL;
  for (size_t i = 0; type && i < sizeof k_known / sizeof *k_known; ++i)
    if (!strcmp(type, k_known[i].model_type)) {
      name = k_known[i].name, needs = k_known[i].needs;
      f = qd_family(k_known[i].relative), relation = "related to";
    }
  capacity = capacity ? capacity : 65536u;
  uint64_t cache = name ? latent_row_bytes(config) * capacity : 0;
  if (json) {
    json_t *out = json_pack("{s:b,s:s,s:s?,s:s?,s:s?,s:s?,s:s?,s:I,s:I}", "supported", 0, "model", dir,
                            "model_type", type, "name", name, "nearest_family", f ? f->name : NULL,
                            "relation", relation, "chat_format", speaks ? speaks->name : NULL,
                            "weights_bytes", (json_int_t)weights, "kv_bytes", (json_int_t)cache);
    if (out)
      json_dumpf(out, stdout, JSON_COMPACT), puts("");
    json_decref(out);
    json_decref(config);
    return 3;
  }
  printf("%s: not supported\n  %s\n", dir, reason);
  if (needs)
    printf("  This is %s. %s\n", name, needs);
  else if (f)
    printf("  It is %s %s; running it needs an adapter\n  (" QD_DOCS "adding-a-model.md).\n", relation,
           f->display_name);
  else if (speaks)
    printf("  It shares %s's chat format but needs its own engine.\n", speaks->display_name);
  if (weights) {
    uint64_t limit = qd_hardware_gpu_limit(hw);
    printf("  Its weights are %.1f GiB, which %s this Mac's %.1f GiB GPU working set.\n",
           (double)weights / GiB, weights < limit ? "would fit within" : "exceeds",
           (double)limit / GiB);
  }
  if (cache)
    printf("  Its attention cache would take %.1f GiB more for %u positions.\n",
           (double)cache / GiB, capacity);
  json_decref(config);
  return 3;
}

// What a Gemma 4 file can read besides text, as src/vision_adapter.c decides it.
// planned: the plan has memory for it. note gets why a projector beside a GGUF
// model isn't used.
static uint32_t gemma_media(const char *dir, int planned, uint32_t caps, char *note, size_t size) {
  int consolidated;
  json_t *config = qd_load_model_config(dir, &consolidated, NULL, 0);
  json_int_t hidden =
      json_integer_value(json_object_get(json_object_get(config, "text_config"), "hidden_size"));
  int own = json_object_get(config, "vision_config") != NULL;
  json_decref(config);
  if (!planned)
    caps &= ~(uint32_t)QD_CAP_IMAGE;
  if (!planned || hidden != GEM_WIDTH) // only the 12B's connector takes sound and video
    caps &= ~(uint32_t)(QD_CAP_AUDIO | QD_CAP_VIDEO);
  gemma_mmproj projector;
  if (!own && !planned && gemma_mmproj_open(&projector, dir, (uint32_t)hidden, note, size) == 0)
    gemma_mmproj_close(&projector), note[0] = 0;
  return caps;
}

static void print_plan(const qd_memory_plan *p) {
  printf("  Engine: capacity %u, chunk %u, KV %s, drafts %s\n", p->capacity, p->chunk,
         qd_kv_display(p->kv_nvfp4), p->drafts);
  printf("  Metal memory: %.2f GiB (weights %.2f, of which copies %.2f; drafts %.2f; "
         "state %.2f; KV %.2f; scratch %.2f)\n",
         (double)p->total / GiB, (double)p->weights / GiB, (double)p->weight_copies / GiB,
         (double)p->draft_weights / GiB, (double)p->state / GiB, (double)p->kv / GiB,
         (double)p->scratch / GiB);
  if (p->experts)
    printf("  Experts: %.2f of %.2f GiB in memory, included above; the others are read from the\n"
           "  SSD when they are needed (" QD_DOCS "ssd-experts.md)\n",
           (double)p->experts / GiB, (double)p->expert_all / GiB);
  if (p->media)
    printf("  Pictures: %.2f GiB while one is read, included above\n", (double)p->media / GiB);
  if (p->host_bytes)
    printf("  Read from disk as needed: %.2f GiB of memory-mapped tables\n",
           (double)p->host_bytes / GiB);
  if (p->weight_duplicates * 20 > p->weights)
    printf("  Note: %.2f GiB of tensors sit at unaligned file offsets and are both mapped and\n"
           "  copied, so they count twice. A checkpoint saved with 16-byte-aligned tensors\n"
           "  would need that much less.\n",
           (double)p->weight_duplicates / GiB);
}

static void print_json(const char *dir, const qd_memory_plan *p, qd_fit fit,
                       const qd_gpu_support *gpu, uint32_t fits, uint32_t tight,
                       const qd_hardware *hw, const qd_plan_options *o, json_t *variants) {
  const qd_model_family *f = qd_family(p->arch);
  json_t *out = json_pack(
      "{s:b,s:s,s:s,s:I,s:I,s:s,s:s,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,"
      "s:s,s:s,s:s,s:s,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:{s:I,s:I,s:I,s:I,s:I,s:b,s:b,s:s}}",
      "supported", 1, "model", dir, "family", f ? f->name : "", "capacity",
      (json_int_t)p->capacity, "chunk", (json_int_t)p->chunk, "kv", qd_kv_name(p->kv_nvfp4),
      "drafts", p->drafts, "weights", (json_int_t)p->weights, "weight_copies",
      (json_int_t)p->weight_copies, "weight_duplicates", (json_int_t)p->weight_duplicates,
      "weight_buffers", (json_int_t)p->weight_buffers,
      "draft_weights", (json_int_t)p->draft_weights, "state", (json_int_t)p->state, "kv_bytes",
      (json_int_t)p->kv, "scratch", (json_int_t)p->scratch, "media",
      (json_int_t)p->media, "total", (json_int_t)p->total, "per_position", (json_int_t)p->per_position, "largest_buffer",
      (json_int_t)p->largest_buffer, "host_bytes", (json_int_t)p->host_bytes, "disk_bytes",
      (json_int_t)p->disk_bytes, "fit", qd_fit_name(fit), "gpu",
      qd_gpu_status_name(gpu->status), "gpu_generation", gpu->generation, "gpu_summary",
      gpu->summary, "max_capacity_fits", (json_int_t)fits, "max_capacity_tight",
      (json_int_t)tight, "recommended_context",
      (json_int_t)qd_plan_recommended(p->arch, fits, tight, hw), "engine_max_capacity",
      (json_int_t)p->max_capacity, "model_max_context", (json_int_t)p->model_positions,
      "prompt", (json_int_t)o->prompt, "tokens",
      (json_int_t)(o->prompt ? o->tokens ? o->tokens : 1 : 0), "hardware", "memory",
      (json_int_t)hw->memory, "working_set", (json_int_t)qd_hardware_gpu_limit(hw), "max_buffer",
      (json_int_t)hw->max_buffer, "apple_family", (json_int_t)hw->apple_family, "gpu_cores",
      (json_int_t)hw->gpu_cores, "measured", hw->measured, "simulated", hw->simulated, "gpu",
      hw->gpu);
  if (out && p->experts) {
    json_object_set_new(out, "experts", json_integer((json_int_t)p->experts));
    json_object_set_new(out, "expert_total", json_integer((json_int_t)p->expert_all));
  }
  if (out && variants)
    json_object_set(out, "variants", variants);
  if (out)
    json_dumpf(out, stdout, JSON_COMPACT), puts("");
  json_decref(out);
}

// Mistral 5 NemoChonk: the stored checkpoint and requantised variants side by
// side, each at the requested settings, with its verdict and longest context.
// The requantised sizes are estimates from the tensor list (mistral5_config.c).
typedef struct {
  const char *label;
  qd_plan_requant q;
} m5_variant;

static const m5_variant k_m5_variants[] = {
    {"as stored: MXFP4 experts, BF16 rest, vision, MTP", {0, 0, 0, 0}},
    {"experts 4.25, rest 4, no vision, no MTP", {4.25, 4, 1, 1}},
    {"experts 3, rest 4, MTP", {3, 4, 1, 0}},
    {"experts 2.5, rest 4, no vision, no MTP", {2.5, 4, 1, 1}},
    {"experts 2.5, rest 4, MTP", {2.5, 4, 1, 0}},
    {"experts 2.5, rest 4, vision, MTP", {2.5, 4, 0, 0}},
    {"experts 2, rest 4, vision, MTP", {2, 4, 0, 0}},
};

static json_t *mistral5_variants(qd_plan_context *c, const qd_plan_options *o,
                                 const qd_hardware *hw, int json) {
  json_t *list = json ? json_array() : NULL;
  if (!json)
    printf("  Variants at these settings (requantised sizes are estimates; bits per weight\n"
           "  include scales):\n"
           "    %8s %8s  %-12s %9s  %s\n",
           "weights", "total", "verdict", "context", "variant");
  for (size_t i = 0; i < sizeof k_m5_variants / sizeof *k_m5_variants; ++i) {
    qd_plan_options v = *o;
    v.requant = k_m5_variants[i].q;
    v.prompt = v.tokens = 0;
    qd_memory_plan p;
    char error[256];
    if (qd_plan_eval(c, &v, &p, error, sizeof error))
      continue;
    qd_fit fit = qd_plan_fit(&p, hw);
    uint32_t longest = qd_plan_max_capacity(c, &v, hw, QD_FIT_YES);
    if (json) {
      json_array_append_new(
          list, json_pack("{s:s,s:f,s:f,s:b,s:b,s:I,s:I,s:I,s:s,s:I}", "variant",
                          k_m5_variants[i].label, "expert_bits", v.requant.expert_bits,
                          "rest_bits", v.requant.rest_bits, "vision", !v.requant.no_vision,
                          "mtp", !v.requant.no_mtp, "weights", (json_int_t)p.weights,
                          "draft_weights", (json_int_t)p.draft_weights, "total",
                          (json_int_t)p.total, "fit", qd_fit_name(fit), "max_capacity_fits",
                          (json_int_t)longest));
    } else {
      char context[32];
      snprintf(context, sizeof context, "%u", longest);
      printf("    %8.2f %8.2f  %-12s %9s  %s\n",
             (double)(p.weights + p.draft_weights) / GiB, (double)p.total / GiB,
             qd_fit_name(fit), longest ? context : "-", k_m5_variants[i].label);
    }
  }
  return list;
}

// A Qwen3-TTS checkpoint: a speech model for the server's voice lane, not a
// chat family. capacity is codec frames per request (12.5 per second).
static int check_speech(const char *dir, const qd_hardware *hw, int json, uint32_t frames) {
  char error[1024];
  qt_weights *w = qt_weights_open(dir, error, sizeof error);
  if (!w) {
    fprintf(stderr, "%s: %s\n", dir, error);
    return 3;
  }
  qt_config c = *qt_weights_config(w);
  qt_weights_close(w);
  qt_memory_plan t;
  if (qt_plan(dir, frames, &t, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 2;
  }
  qd_memory_plan p = {.weights = t.weights + t.codec_weights, .kv = t.kv, .scratch = t.scratch,
                      .total = t.total, .largest_buffer = t.largest_buffer,
                      .disk_bytes = t.model_file + t.codec_file, .capacity = t.positions};
  qd_fit fit = qd_plan_fit(&p, hw);
  // The talker runs on the stage device's GPUs: the same go/no-go as chat.
  qd_gpu_support gpu;
  qd_hardware_support(hw, &gpu);
  double seconds = (double)t.frames * c.samples_per_frame / c.sample_rate;
  if (json) {
    json_t *out = json_pack(
        "{s:b,s:s,s:s,s:s,s:s,s:I,s:f,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:s,s:s,s:s}", "supported", 1,
        "model", dir, "family", "qwen3_tts", "variant", qt_variant_name(c.variant), "size",
        c.size, "frames", (json_int_t)t.frames, "seconds", seconds, "weights",
        (json_int_t)t.weights, "codec_weights", (json_int_t)t.codec_weights, "kv_bytes",
        (json_int_t)t.kv, "scratch", (json_int_t)t.scratch, "total", (json_int_t)t.total,
        "largest_buffer", (json_int_t)t.largest_buffer, "disk_bytes", (json_int_t)p.disk_bytes,
        "working_set", (json_int_t)qd_hardware_gpu_limit(hw), "fit", qd_fit_name(fit), "gpu",
        qd_gpu_status_name(gpu.status), "gpu_summary", gpu.summary);
    if (out)
      json_dumpf(out, stdout, JSON_COMPACT), puts("");
    json_decref(out);
    return fit == QD_FIT_NO || gpu.status == QD_GPU_UNSUPPORTED;
  }
  printf("%s: Qwen3-TTS %s (%s)\n", dir, qt_variant_name(c.variant), c.size[0] ? c.size : "?");
  printf("  Can: speech synthesis on the voice lane (quench-server --tts-model), %s\n",
         c.variant == QT_BASE ? "voice cloning from a reference clip"
         : c.variant == QT_CUSTOM_VOICE ? "named speakers"
                                        : "voices described in text");
  printf("  Talker %u layers x %u, code predictor %u layers x %u, %u codebooks of %u; "
         "codec %u Hz\n",
         c.talker.layers, c.talker.hidden, c.predictor.layers, c.predictor.hidden, c.groups,
         c.codebook_size, c.sample_rate);
  describe_hardware(hw);
  printf("  %s.%s\n", gpu.summary,
         gpu.status == QD_GPU_UNSUPPORTED  ? "\n  The memory figures below are for reference."
         : gpu.status == QD_GPU_UNCHECKED ? " Pass --gpu-family N."
                                          : "");
  printf("  Metal memory: %.2f GiB (talker file %.2f, codec decoder %.2f, KV %.2f for %u frames "
         "= %.0f s, scratch %.2f)\n",
         (double)t.total / GiB, (double)t.weights / GiB, (double)t.codec_weights / GiB,
         (double)t.kv / GiB, t.frames, seconds, (double)t.scratch / GiB);
  uint64_t limit = qd_hardware_gpu_limit(hw);
  if (fit == QD_FIT_NO)
    printf("  Does not fit: needs %.1f GiB of a %.1f GiB GPU working set.\n",
           (double)t.total / GiB, (double)limit / GiB);
  else
    printf("  %s: %.1f GiB of the GPU working set left beside it.\n",
           fit == QD_FIT_YES ? "Fits" : "Fits tightly", (double)(limit - t.total) / GiB);
  return fit == QD_FIT_NO || gpu.status == QD_GPU_UNSUPPORTED;
}

int quench_check_main(int argc, char **argv) {
  if (argc < 3 || !strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"))
    return usage(argc < 3 ? stderr : stdout, argc < 3 ? 2 : 0);
  if (argc == 3 && !strcmp(argv[2], "--kernels")) {
#ifdef __APPLE__
    char exe[PATH_MAX];
    if (!qd_beside_program("quench-tune", exe, sizeof exe))
      execv(exe, argv);
#endif
    fputs("quench check --kernels requires a macOS build with quench-tune\n", stderr);
    return 1;
  }
  if (argv[2][0] == '-')
    return usage(stderr, 2);
  qd_plan_options o = {.kv_nvfp4 = -1, .mtp_depth = -1};
  int json = 0;
  double memory_gib = 0;
  uint32_t family = 0, depth;
  char draft[PATH_MAX];
  int most = 0; // --capacity max
  qd_prefill prefill;
  for (int i = 3; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--json"))
      json = 1;
    else if (!strcmp(a, "--no-dspark"))
      o.no_dspark = 1;
    else if (!strcmp(a, "--plain"))
      o.plain = 1;
    else if (!strcmp(a, "--no-vision"))
      o.requant.no_vision = 1;
    else if (!strcmp(a, "--no-mtp"))
      o.requant.no_mtp = 1;
    else if (!v)
      return usage(stderr, 2);
    else if (!strcmp(a, "--capacity") && !strcmp(v, "max"))
      most = 1, o.capacity = 0, ++i;
    else if (!strcmp(a, "--capacity") && !parse_uint(v, UINT32_MAX, &o.capacity))
      most = 0, ++i;
    else if (!strcmp(a, "--chunk") && !parse_uint(v, 2048, &o.chunk))
      ++i;
    else if (!strcmp(a, "--prompt") && !parse_uint(v, UINT32_MAX, &o.prompt))
      ++i;
    else if (!strcmp(a, "--tokens") && !parse_uint(v, UINT32_MAX, &o.tokens))
      ++i;
    else if (!strcmp(a, "--mtp") && (!strcmp(v, "0") ? (depth = 0, 1) : !parse_uint(v, 3, &depth)))
      o.mtp_depth = (int)depth, ++i;
    else if (!strcmp(a, "--kv-cache") && !qd_kv_parse(v, &o.kv_nvfp4))
      ++i;
    else if (!strcmp(a, "--prefill") && !qd_prefill_parse(v, &prefill))
      o.prefill = prefill, ++i;
    else if (!strcmp(a, "--expert-memory") && !qd_expert_memory_parse(v, &o.expert_bytes))
      ++i;
    else if (!strcmp(a, "--dflash"))
      o.dflash_dir = qd_model_dir(v, draft, sizeof draft), ++i;
    else if (!strcmp(a, "--expert-bits") && parse_bits(v, &o.requant.expert_bits))
      ++i;
    else if (!strcmp(a, "--rest-bits") && parse_bits(v, &o.requant.rest_bits))
      ++i;
    else if (!strcmp(a, "--memory-gib") && parse_gib(v, &memory_gib))
      ++i;
    else if (!strcmp(a, "--gpu-family") && !parse_uint(v, 64, &family))
      ++i;
    else
      return usage(stderr, 2);
  }
  // A name that finds nothing gets the same help as from quench serve. With
  // --json the verdict still follows on stdout.
  char folder[PATH_MAX];
  const char *dir = qd_model_dir(argv[2], folder, sizeof folder);
  struct stat st;
  if ((stat(dir, &st) || S_ISDIR(st.st_mode)) &&
      cli_find_model(argv[2], folder, sizeof folder) && !json)
    return 3;
  qd_hardware hw;
  if (memory_gib > 0)
    qd_hardware_assume(&hw, (uint64_t)(memory_gib * GiB));
  else if (qd_hardware_probe(&hw)) {
    fputs("cannot read this machine's memory; pass --memory-gib\n", stderr);
    return 3;
  }
  if (family && family != hw.apple_family) {
    // Another Mac's GPU. On this machine's measurements it is a simulation:
    // the memory figures stay, and this machine's own Metal and macOS
    // capabilities, which are not that Mac's, go back to unknown.
    hw.apple_family = family;
    hw.simulated = hw.measured;
    hw.unified = 1;
    hw.metal4 = QD_HW_UNKNOWN;
    hw.os_major = hw.os_minor = 0;
    hw.max_threads = hw.threadgroup_memory = 0;
    hw.gpu_cores = 0;
  }
  o.hardware = &hw;
  if (o.tokens && !o.prompt)
    return usage(stderr, 2);

  if (qt_is_checkpoint(dir))
    return check_speech(dir, &hw, json, o.capacity);
  char error[1024];
  qd_plan_context *c = qd_plan_open(dir, error, sizeof error);
  if (!c) {
    char probe[64];
    if (qd_detect_arch(dir, probe, sizeof probe) == QD_ARCH_UNKNOWN)
      return unsupported(dir, error, &hw, o.capacity, json);
    fprintf(stderr, "%s\n", error);
    return 3;
  }
  qd_memory_plan p;
  if (most) {
    // What the server's --capacity max opens. When nothing fits, the default is
    // planned, which says so.
    qd_plan_options any = o;
    any.prompt = any.tokens = 0;
    o.capacity = qd_plan_max_capacity(c, &any, &hw, QD_FIT_YES);
    if (o.capacity < 64)
      o.capacity = qd_plan_max_capacity(c, &any, &hw, QD_FIT_TIGHT);
  }
  if (qd_plan_eval(c, &o, &p, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    if (o.capacity > qd_plan_position_limit(c, NULL)) {
      o.capacity = o.prompt = o.tokens = 0;
      uint32_t fits = qd_plan_max_capacity(c, &o, &hw, QD_FIT_TIGHT);
      if (fits)
        fprintf(stderr, "Up to %u positions fit this Mac. --capacity max plans the most with "
                        "room to spare.\n", fits);
    }
    qd_plan_close(c);
    return 2;
  }
  qd_fit fit = qd_plan_fit(&p, &hw);
  qd_gpu_support gpu;
  qd_hardware_support(&hw, &gpu);
  // The longest contexts are for any request, not the one --prompt names.
  qd_plan_options any = o;
  any.prompt = any.tokens = 0;
  uint32_t fits = qd_plan_max_capacity(c, &any, &hw, QD_FIT_YES);
  uint32_t tight = qd_plan_max_capacity(c, &any, &hw, QD_FIT_TIGHT);
  int m5 = p.arch == QD_ARCH_MISTRAL5;
  // A packed checkpoint runs as stored; the variants table plans the
  // consolidated preview's requantisations.
  int m5_variants = m5 && !m5_is_packed(dir);
  if (json) {
    json_t *variants = m5_variants ? mistral5_variants(c, &o, &hw, 1) : NULL;
    print_json(dir, &p, fit, &gpu, fits, tight, &hw, &o, variants);
    json_decref(variants);
  } else {
    const qd_model_family *f = qd_family(p.arch);
    uint32_t caps_bits = qd_capabilities(p.arch);
    char media_note[1024] = "";
    if (p.arch == QD_ARCH_QWEN35 || p.arch == QD_ARCH_QWEN4) {
      int consolidated;
      json_t *cfg = qd_load_model_config(dir, &consolidated, NULL, 0);
      if (qd_exl3_config(cfg))
        caps_bits &= ~QD_CAP_IMAGE;
      if (p.arch == QD_ARCH_QWEN35 && qd_is_dust(cfg, dir))
        caps_bits &= ~QD_CAP_TOOLS;
      json_decref(cfg);
    }
    if (p.arch == QD_ARCH_GEMMA4) {
      caps_bits = gemma_media(dir, p.media > 0, caps_bits, media_note, sizeof media_note);
    }
    if (m5) {
      int gguf = qd_nemochonk_gguf(dir);
      char why[256];
      if (!gguf || !nk_vision_available(dir))
        caps_bits &= ~(uint32_t)QD_CAP_IMAGE;
      if (nk_mtp_head(dir, why, sizeof why))
        caps_bits &= ~(uint32_t)QD_CAP_MTP;
    } else if (p.arch == QD_ARCH_INKLING2) {
      if (!p.media)
        caps_bits &= ~(uint32_t)QD_CAP_IMAGE;
      if (!p.draft_weights && !o.no_dspark && !o.plain)
        caps_bits &= ~(uint32_t)QD_CAP_DSPARK;
    } else if (p.arch != QD_ARCH_GEMMA4 && qd_gguf_known(dir))
      caps_bits &= ~(uint32_t)(QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO);
    i2v_file images = {.fd = -1};
    if (p.arch == QD_ARCH_INKLING2 && qd_gguf_known(dir) &&
        i2v_open(&images, dir, media_note, sizeof media_note) >= 0)
      media_note[0] = 0;
    i2v_close(&images);
    char caps[256];
    capability_list(f->arch, caps_bits, caps, sizeof caps);
    printf("%s: %s\n  Can: %s\n", dir, f->display_name, caps);
    if (media_note[0])
      printf("  No pictures: %s\n", media_note);
    if (m5_variants)
      printf("  The engine runs converted checkpoints only\n"
             "  (" QD_DOCS "nemochonk.md#converted-checkpoint).\n"
             "  This plan of the original is an uncalibrated estimate.\n");
    else if (m5)
      printf("  The plan includes the selected drafts and excludes temporary image buffers.\n");
    describe_hardware(&hw);
    print_plan(&p);
    if (o.prompt)
      printf("  Scratch is for one request on a fresh engine: %u prompt IDs, %u output IDs\n",
             o.prompt, o.tokens ? o.tokens : 1);
    uint64_t limit = qd_hardware_gpu_limit(&hw);
    // The stage device's own verdict (qd_hardware_support), in its words.
    printf("  %s.%s\n", gpu.summary,
           gpu.status == QD_GPU_UNSUPPORTED
               ? "\n  The memory figures below are for reference."
               : gpu.status == QD_GPU_UNCHECKED ? " Pass --gpu-family N." : "");
    if (fit == QD_FIT_NO && p.scratch > qd_plan_scratch_limit())
      printf("  Does not fit: graph scratch needs %.1f GiB, past the engine's %.0f GiB limit;\n"
             "  a smaller --chunk needs less.\n",
             (double)p.scratch / GiB, (double)qd_plan_scratch_limit() / GiB);
    else if (fit == QD_FIT_NO)
      printf("  Does not fit: needs %.1f GiB of a %.1f GiB GPU working set.\n",
             (double)p.total / GiB, (double)limit / GiB);
    else
      printf("  %s: %.1f GiB of the GPU working set left%s.\n",
             fit == QD_FIT_YES ? "Fits" : "Fits tightly", (double)(limit - p.total) / GiB,
             fit != QD_FIT_TIGHT ? ""
             : p.experts && p.experts < p.expert_all / 2
                 ? ". Less than half of the experts are in memory, so replies are slower"
                 : ", less than an eighth: little room for other GPU work");
    uint64_t elsewhere = hw.measured ? qd_memory_elsewhere() : 0;
    qd_hardware now = hw;
    qd_hardware_beside(&now, elsewhere);
    if (fit != QD_FIT_NO && p.total > qd_hardware_gpu_limit(&now))
      printf("  Not beside what is open now: other apps hold %.1f GiB of memory. Close some, or use\n"
             "  less context.\n", (double)elsewhere / GiB);
    if (tight)
      printf("  Suggested context: %u positions\n", qd_plan_recommended(p.arch, fits, tight, &hw));
    if (fits)
      printf("  Longest context with room to spare: %u positions\n", fits);
    if (tight > fits)
      printf("  Longest context that fits at all: %u positions\n", tight);
    if (p.model_positions)
      printf("  The model's own maximum: %u positions%s\n", p.model_positions,
             p.model_positions > p.max_capacity ? "" : ", which Quench can run");
    if (p.model_positions > p.max_capacity)
      printf("  Quench runs this model at up to %u positions.\n", p.max_capacity);
    if (!tight) {
      // Name the smaller cache only when some context then fits.
      qd_plan_options packed = any;
      packed.kv_nvfp4 = 1;
      int helps = !p.kv_nvfp4 && (qd_capabilities(p.arch) & QD_CAP_NVFP4) &&
                  qd_plan_max_capacity(c, &packed, &hw, QD_FIT_TIGHT);
      printf("  No context length fits with these settings; %s.\n",
             helps ? "try --kv-cache nvfp4" : "choose a smaller model");
    }
    if (m5_variants)
      mistral5_variants(c, &o, &hw, 0);
  }
  qd_plan_close(c);
  return fit == QD_FIT_NO || gpu.status == QD_GPU_UNSUPPORTED;
}
