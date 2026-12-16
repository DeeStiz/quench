// quench check MODEL: which family a model is, what it can do, and whether
// (and with how much context) it runs on this Mac. Reads config.json and
// safetensors headers only.
#include "check.h"

#include "checkpoint.h"
#include "hardware.h"
#include "model_family.h"
#include "model_plan.h"

#include <ctype.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GiB (1024.0 * 1024.0 * 1024.0)

static int usage(void) {
  fputs("usage: quench check MODEL [--capacity N] [--chunk N] [--kv-cache bf16|nvfp4]\n"
        "                    [--mtp N] [--dflash DIR] [--no-dspark]\n"
        "                    [--memory-gib G [--gpu-family N]] [--json]\n"
        "  Plans MODEL's memory on this Mac, or on a Mac with G GiB of unified memory.\n",
        stderr);
  return 2;
}

static int parse_uint(const char *s, uint32_t max, uint32_t *out) {
  char *end;
  unsigned long v = strtoul(s, &end, 10);
  if (!*s || *end || v > max)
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

// The supported family whose model_type a new model's resembles.
static const qd_model_family *nearest(const char *model_type, int *same_shape) {
  char want[64], have[64];
  letters(model_type, want, sizeof want);
  const qd_model_family *best = NULL;
  size_t best_len = 0;
  *same_shape = 0;
  for (uint32_t i = 0; i < qd_family_count(); ++i) {
    const qd_model_family *f = qd_family_at(i);
    for (uint32_t j = 0; j < f->match_count; ++j) {
      const char *type = f->matches[j].model_type ? f->matches[j].model_type
                                                  : f->matches[j].text_model_type;
      if (!type || type == QD_ABSENT)
        continue;
      letters(type, have, sizeof have);
      size_t n = 0;
      while (want[n] && want[n] == have[n])
        ++n;
      if (!strcmp(want, have) && *want) {
        *same_shape = 1;
        return f;
      }
      if (n >= 4 && n > best_len)
        best = f, best_len = n;
    }
  }
  return best;
}

static void capability_list(uint32_t caps, char *out, size_t size) {
  static const struct {
    uint32_t bit;
    const char *name;
  } names[] = {{QD_CAP_CHAT, "chat"},       {QD_CAP_TOOLS, "tools"},
               {QD_CAP_IMAGE, "images"},    {QD_CAP_AUDIO, "audio"},
               {QD_CAP_VIDEO, "video"},     {QD_CAP_MTP, "MTP drafts"},
               {QD_CAP_DFLASH, "DFlash2"},  {QD_CAP_DSPARK, "DSpark"},
               {QD_CAP_COPIES, "copy drafts"}, {QD_CAP_NVFP4, "NVFP4 KV cache"},
               {QD_CAP_REUSE, "prefix reuse"}, {QD_CAP_PARK, "parking"}};
  size_t n = 0;
  out[0] = 0;
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    if (caps & names[i].bit)
      n += (size_t)snprintf(out + n, n < size ? size - n : 0, "%s%s", n ? ", " : "",
                            names[i].name);
}

static void describe_hardware(const qd_hardware *hw) {
  printf("  Mac: %s%s%.0f GiB %s memory", hw->gpu[0] ? hw->gpu : "", hw->gpu[0] ? ", " : "",
         (double)hw->memory / GiB, hw->unified ? "unified" : "");
  if (hw->apple_family)
    printf(", Apple GPU family %u", hw->apple_family);
  printf(", GPU working set %.1f GiB%s\n", (double)qd_hardware_gpu_limit(hw) / GiB,
         hw->measured && hw->working_set ? "" : " (estimated)");
}

// An unsupported model: what it resembles and whether its weights would fit.
static int unsupported(const char *dir, const char *reason, const qd_hardware *hw, int json) {
  char path[4096], type[64] = "", text_type[64] = "";
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_t *config = json_load_file(path, 0, NULL);
  const char *mt = json_string_value(json_object_get(config, "model_type"));
  const char *tt = json_string_value(
      json_object_get(json_object_get(config, "text_config"), "model_type"));
  snprintf(type, sizeof type, "%s", mt ? mt : "");
  snprintf(text_type, sizeof text_type, "%s", tt ? tt : "");
  json_decref(config);
  int same = 0;
  const qd_model_family *f = nearest(*type ? type : text_type, &same);
  if (!f && *text_type)
    f = nearest(text_type, &same);
  char error[512];
  qd_checkpoint *c = qd_checkpoint_open(dir, error, sizeof error);
  uint64_t weights = c ? qd_checkpoint_payload(c, QD_BACKBONE) + qd_checkpoint_payload(c, QD_MTP)
                       : 0;
  qd_checkpoint_close(c);
  if (json) {
    printf("{\"supported\":false,\"model_type\":\"%s\",\"nearest_family\":%s%s%s,"
           "\"weights_bytes\":%llu}\n",
           type, f ? "\"" : "", f ? f->name : "null", f ? "\"" : "",
           (unsigned long long)weights);
    return 1;
  }
  printf("%s: not supported\n  %s\n", dir, reason);
  if (f)
    printf("  It %s %s; supporting it means a new adapter "
           "(docs/adding-a-model.md).\n",
           same ? "looks like a new version of" : "resembles", f->display_name);
  if (weights) {
    uint64_t limit = qd_hardware_gpu_limit(hw);
    printf("  Its text weights are %.1f GiB, which %s this Mac's %.1f GiB GPU working set.\n",
           (double)weights / GiB, weights < limit ? "would fit within" : "exceeds",
           (double)limit / GiB);
  }
  return 1;
}

static void print_plan(const qd_memory_plan *p) {
  printf("  Engine: capacity %u, chunk %u, KV %s, drafts %s\n", p->capacity, p->chunk,
         p->kv_nvfp4 ? "NVFP4" : "BF16", p->drafts);
  printf("  Metal memory: %.2f GiB (weights %.2f, of which copies %.2f; drafts %.2f; "
         "state %.2f; KV %.2f; scratch %.2f)\n",
         (double)p->total / GiB, (double)p->weights / GiB, (double)p->weight_copies / GiB,
         (double)p->draft_weights / GiB, (double)p->state / GiB, (double)p->kv / GiB,
         (double)p->scratch / GiB);
  if (p->host_bytes)
    printf("  Read from disk as needed: %.2f GiB of memory-mapped tables\n",
           (double)p->host_bytes / GiB);
  if (p->weight_copies * 10 > p->weights)
    printf("  Note: %.2f GiB of tensors sit at unaligned file offsets, so they are copied\n"
           "  and also mapped. A checkpoint saved with 16-byte-aligned tensors needs up to\n"
           "  that much less.\n",
           (double)p->weight_copies / GiB);
}

static void print_json(const char *dir, const qd_memory_plan *p, qd_fit fit,
                       uint32_t fits, uint32_t tight, const qd_hardware *hw) {
  const qd_model_family *f = qd_family(p->arch);
  printf("{\"supported\":true,\"model\":\"%s\",\"family\":\"%s\",\"capacity\":%u,"
         "\"chunk\":%u,\"kv\":\"%s\",\"drafts\":\"%s\",\"weights\":%llu,"
         "\"weight_copies\":%llu,\"draft_weights\":%llu,\"state\":%llu,\"kv_bytes\":%llu,"
         "\"scratch\":%llu,\"total\":%llu,\"per_position\":%llu,\"largest_buffer\":%llu,"
         "\"host_bytes\":%llu,\"disk_bytes\":%llu,\"fit\":\"%s\",\"max_capacity_fits\":%u,"
         "\"max_capacity_tight\":%u,\"hardware\":{\"memory\":%llu,\"working_set\":%llu,"
         "\"max_buffer\":%llu,\"apple_family\":%u,\"measured\":%s}}\n",
         dir, f ? f->name : "", p->capacity, p->chunk, p->kv_nvfp4 ? "nvfp4" : "bf16",
         p->drafts, (unsigned long long)p->weights, (unsigned long long)p->weight_copies,
         (unsigned long long)p->draft_weights, (unsigned long long)p->state,
         (unsigned long long)p->kv, (unsigned long long)p->scratch,
         (unsigned long long)p->total, (unsigned long long)p->per_position,
         (unsigned long long)p->largest_buffer, (unsigned long long)p->host_bytes,
         (unsigned long long)p->disk_bytes, qd_fit_name(fit), fits, tight,
         (unsigned long long)hw->memory, (unsigned long long)qd_hardware_gpu_limit(hw),
         (unsigned long long)hw->max_buffer, hw->apple_family, hw->measured ? "true" : "false");
}

int quench_check_main(int argc, char **argv) {
  if (argc < 3)
    return usage();
  const char *dir = argv[2];
  qd_plan_options o = {.kv_nvfp4 = -1, .mtp_depth = -1};
  int json = 0;
  double memory_gib = 0;
  uint32_t family = 0, depth;
  for (int i = 3; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--json"))
      json = 1;
    else if (!strcmp(a, "--no-dspark"))
      o.no_dspark = 1;
    else if (!v)
      return usage();
    else if (!strcmp(a, "--capacity") && !parse_uint(v, UINT32_MAX, &o.capacity))
      ++i;
    else if (!strcmp(a, "--chunk") && !parse_uint(v, 2048, &o.chunk))
      ++i;
    else if (!strcmp(a, "--mtp") && !parse_uint(v, 3, &depth))
      o.mtp_depth = (int)depth, ++i;
    else if (!strcmp(a, "--kv-cache") && (!strcmp(v, "bf16") || !strcmp(v, "nvfp4")))
      o.kv_nvfp4 = !strcmp(v, "nvfp4"), ++i;
    else if (!strcmp(a, "--dflash"))
      o.dflash_dir = v, ++i;
    else if (!strcmp(a, "--memory-gib") && (memory_gib = strtod(v, NULL)) > 0)
      ++i;
    else if (!strcmp(a, "--gpu-family") && !parse_uint(v, 64, &family))
      ++i;
    else
      return usage();
  }
  qd_hardware hw;
  if (memory_gib > 0)
    qd_hardware_assume(&hw, (uint64_t)(memory_gib * GiB));
  else if (qd_hardware_probe(&hw)) {
    fputs("cannot read this machine's memory; pass --memory-gib\n", stderr);
    return 1;
  }
  if (family)
    hw.apple_family = family;

  char error[1024];
  qd_plan_context *c = qd_plan_open(dir, error, sizeof error);
  if (!c) {
    char probe[64];
    if (qd_detect_arch(dir, probe, sizeof probe) == QD_ARCH_UNKNOWN)
      return unsupported(dir, error, &hw, json);
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  qd_memory_plan p;
  if (qd_plan_eval(c, &o, &p, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    qd_plan_close(c);
    return 1;
  }
  qd_fit fit = qd_plan_fit(&p, &hw);
  uint32_t fits = qd_plan_max_capacity(c, &o, &hw, QD_FIT_YES);
  uint32_t tight = qd_plan_max_capacity(c, &o, &hw, QD_FIT_TIGHT);
  if (json) {
    print_json(dir, &p, fit, fits, tight, &hw);
  } else {
    const qd_model_family *f = qd_family(p.arch);
    char caps[256];
    capability_list(qd_capabilities(p.arch), caps, sizeof caps);
    printf("%s: %s\n  Can: %s\n", dir, f->display_name, caps);
    describe_hardware(&hw);
    print_plan(&p);
    uint64_t limit = qd_hardware_gpu_limit(&hw);
    if (fit == QD_FIT_NO)
      printf("  Does not fit: needs %.1f GiB of a %.1f GiB GPU working set.\n",
             (double)p.total / GiB, (double)limit / GiB);
    else
      printf("  %s: %.1f GiB of the GPU working set left%s.\n",
             fit == QD_FIT_YES ? "Fits" : "Fits tightly", (double)(limit - p.total) / GiB,
             fit == QD_FIT_TIGHT ? ", under 8 GiB of memory spare for macOS and apps" : "");
    if (fits)
      printf("  Longest context with room to spare: %u positions\n", fits);
    if (tight > fits)
      printf("  Longest context that fits at all: %u positions\n", tight);
    if (!tight)
      printf("  No context length fits with these settings%s.\n",
             p.kv_nvfp4 || !(qd_capabilities(p.arch) & QD_CAP_NVFP4)
                 ? ""
                 : "; try --kv-cache nvfp4");
  }
  qd_plan_close(c);
  return fit == QD_FIT_NO;
}
