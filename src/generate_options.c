// See generate_options.h.
#include "generate_options.h"
#include "int8_prefill.h"
#include "provider_policy.h"

#include <stdio.h>

int qd_generate_standalone_copy(qd_arch arch) {
  uint32_t caps = qd_capabilities(arch);
  return arch == QD_ARCH_MISTRAL5 || ((caps & QD_CAP_COPIES) && !(caps & QD_CAP_MTP));
}

static int bad(char *error, size_t size, const char *message) {
  if (size)
    snprintf(error, size, "%s", message);
  return -1;
}

int qd_generate_resolve(qd_arch arch, uint32_t tokens, int depth_set,
                        int loop_depth, qd_engine_options *o, char *error,
                        size_t error_size) {
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  uint32_t caps = qd_capabilities(arch);
  int standalone_copy = qd_generate_standalone_copy(arch);
  if (loop_depth && qd_family(arch) && !(caps & QD_CAP_LOOP_DEPTH)) {
    char message[128];
    snprintf(message, sizeof message, "%s does not support loop depth",
             pol->display_name);
    return bad(error, error_size, message);
  }
  // Families without auto_drafts (Nemotron-H, Qwen3.5, Gemma 4) decode
  // plainly unless asked; their adapters reject drafts they cannot run.
  if (pol->auto_drafts && !depth_set && !o->dflash_dir) {
    int mtp = pol->default_mtp_depth != 0;
    if (tokens >= QD_FAST_MIN_TOKENS || o->batch_verify ||
        (mtp && o->vocab_limit) || o->copy_gram || o->copy_limit) {
      if (mtp) {
        o->depth = pol->default_mtp_depth;
        // An explicit request for drafting still needs a head.
        o->mtp_optional = !(o->batch_verify || o->vocab_limit || o->copy_gram || o->copy_limit);
        if (!o->vocab_limit)
          o->vocab_limit = pol->default_mtp_vocab_limit;
      }
      o->batch_verify = 1;
      if (!o->copy_gram)
        o->copy_gram = pol->default_copy_gram;
    }
  }
  if (arch == QD_ARCH_MISTRAL5 && o->depth) {
    if (o->depth > 3 || o->copy_gram || o->vocab_limit)
      return bad(error, error_size, "NemoChonk supports --mtp 1..3 without copies or a vocabulary limit");
    o->batch_verify = 1;
  }
  if (standalone_copy && o->copy_gram)
    o->batch_verify = 1;
  if (o->prefill == QD_PREFILL_INT8 && qd_family(arch) && !(caps & QD_CAP_INT8_PREFILL)) {
    char message[128];
    snprintf(message, sizeof message, "%s has no 8-bit prompt processing (use --prefill bf16)",
             qd_family(arch)->display_name);
    return bad(error, error_size, message);
  }
  if (o->no_dspark && (!(caps & QD_CAP_DSPARK) || !o->copy_gram || o->depth))
    return bad(error, error_size,
               "--no-dspark requires Inkling copy drafts without positive --mtp");
  if (o->dflash_max_rows && !o->dflash_dir)
    return bad(error, error_size, "--dflash-max-rows requires --dflash");
  if (o->dflash_dir) {
    if (o->depth)
      return bad(error, error_size, "--dflash cannot be combined with --mtp");
    if (o->vocab_limit)
      return bad(error, error_size,
                 "--dflash cannot be combined with --experimental-draft-vocab");
    o->batch_verify = 1;
  }
  if (o->batch_verify && !o->depth && !o->dflash_dir &&
      !(standalone_copy && o->copy_gram))
    return bad(error, error_size,
               "experimental batch verification requires --mtp or --dflash");
  if (o->vocab_limit && !o->depth)
    return bad(error, error_size, "draft vocabulary requires --mtp");
  if (o->arch_ext && (arch != QD_ARCH_QWEN4 || !o->dflash_dir || !o->copy_gram))
    return bad(error, error_size, "--bulk-copy requires Qwen4 with --dflash and --copy-drafts");
  if (o->copy_limit && !o->copy_gram)
    return bad(error, error_size, "--copy-limit requires --copy-drafts");
  if (o->copy_gram && !o->batch_verify)
    return bad(error, error_size,
               "--copy-drafts requires --mtp/--dflash with batched verification");
  return 0;
}
