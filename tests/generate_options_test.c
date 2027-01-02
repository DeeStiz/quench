// quench-generate option resolution per family (CPU only). The expected
// values are the per-family branches generate_main.c had before the registry.
#include "../src/generate_options.h"
#include "../src/int8_prefill.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static qd_engine_options resolve(qd_arch arch, uint32_t tokens, int depth_set,
                                 qd_engine_options o, int *status) {
  char error[256] = "";
  *status = qd_generate_resolve(arch, tokens, depth_set, 0, &o, error,
                                sizeof error);
  return o;
}

int main(void) {
  int st;
  qd_engine_options o;
  // Qwen4: long requests get MTP 2, batched verification, 32,768 draft IDs and
  // 8-gram copies; short ones decode plainly; --mtp 0 stays plain.
  o = resolve(QD_ARCH_QWEN4, 64, 0, (qd_engine_options){0}, &st);
  assert(!st && o.depth == 2 && o.batch_verify && o.vocab_limit == 32768 &&
         o.copy_gram == 8 && o.mtp_optional);
  o = resolve(QD_ARCH_QWEN4, 8, 0, (qd_engine_options){0}, &st);
  assert(!st && !o.depth && !o.batch_verify && !o.copy_gram);
  o = resolve(QD_ARCH_QWEN4, 8, 0, (qd_engine_options){.vocab_limit = 1024}, &st);
  assert(!st && o.depth == 2 && o.vocab_limit == 1024 && o.copy_gram == 8 && !o.mtp_optional);
  o = resolve(QD_ARCH_QWEN4, 64, 1, (qd_engine_options){.depth = 2}, &st);
  assert(!st && o.depth == 2 && !o.mtp_optional);
  o = resolve(QD_ARCH_QWEN4, 64, 1, (qd_engine_options){0}, &st);
  assert(!st && !o.depth && !o.batch_verify);
  o = resolve(QD_ARCH_QWEN4, 64, 0, (qd_engine_options){.dflash_dir = "d"}, &st);
  assert(!st && !o.depth && o.batch_verify && !o.copy_gram);
  // Inkling-2: copies with its own drafter, no MTP.
  o = resolve(QD_ARCH_INKLING2, 64, 0, (qd_engine_options){0}, &st);
  assert(!st && !o.depth && o.batch_verify && o.copy_gram == 8 && !o.vocab_limit);
  o = resolve(QD_ARCH_INKLING2, 8, 0, (qd_engine_options){0}, &st);
  assert(!st && !o.batch_verify && !o.copy_gram);
  o = resolve(QD_ARCH_INKLING2, 8, 0, (qd_engine_options){.vocab_limit = 9}, &st);
  assert(st); // draft vocabulary requires --mtp
  o = resolve(QD_ARCH_INKLING2, 64, 0, (qd_engine_options){.no_dspark = 1}, &st);
  assert(!st && o.no_dspark && o.copy_gram == 8);
  // Gemma 4: plain unless copies are asked for, which verify in batches.
  o = resolve(QD_ARCH_GEMMA4, 64, 0, (qd_engine_options){0}, &st);
  assert(!st && !o.batch_verify && !o.copy_gram);
  o = resolve(QD_ARCH_GEMMA4, 64, 0, (qd_engine_options){.copy_gram = 8}, &st);
  assert(!st && o.batch_verify && !o.depth);
  o = resolve(QD_ARCH_GEMMA4, 64, 0, (qd_engine_options){.no_dspark = 1, .copy_gram = 8}, &st);
  assert(st);
  // Nemotron-H, Qwen3.5 and NemoChonk: plain unless asked, copies on request.
  o = resolve(QD_ARCH_MISTRAL5, 64, 1, (qd_engine_options){.depth = 3}, &st);
  assert(!st && o.batch_verify && o.depth == 3 && !o.copy_gram && !o.vocab_limit);
  o = resolve(QD_ARCH_MISTRAL5, 64, 1, (qd_engine_options){.depth = 4}, &st);
  assert(st);
  o = resolve(QD_ARCH_MISTRAL5, 64, 1, (qd_engine_options){.depth = 1, .copy_gram = 8}, &st);
  assert(st);
  const qd_arch hybrid[] = {QD_ARCH_NEMOTRON_H, QD_ARCH_QWEN35, QD_ARCH_MISTRAL5};
  for (size_t i = 0; i < sizeof hybrid / sizeof *hybrid; ++i) {
    o = resolve(hybrid[i], 64, 0, (qd_engine_options){0}, &st);
    assert(!st && !o.depth && !o.batch_verify && !o.copy_gram);
    o = resolve(hybrid[i], 64, 0, (qd_engine_options){.copy_gram = 8}, &st);
    assert(!st && o.batch_verify && o.copy_gram == 8 && !o.depth);
    assert(qd_generate_standalone_copy(hybrid[i]));
  }
  // 8-bit prompt inputs: only families with the kernels. "auto" leaves the
  // others as they are.
  o = resolve(QD_ARCH_MUSE_GLIMMER, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(!st && o.prefill == QD_PREFILL_INT8);
  o = resolve(QD_ARCH_QWEN4, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_AUTO}, &st);
  assert(!st);
  o = resolve(QD_ARCH_QWEN4, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(!st && o.prefill == QD_PREFILL_INT8);
  o = resolve(QD_ARCH_QWEN35, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(!st && o.prefill == QD_PREFILL_INT8);
  o = resolve(QD_ARCH_GEMMA4, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(!st && o.prefill == QD_PREFILL_INT8);
  o = resolve(QD_ARCH_QWEN3, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(!st && o.prefill == QD_PREFILL_INT8);
  o = resolve(QD_ARCH_INKLING2, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_AUTO}, &st);
  assert(!st);
  o = resolve(QD_ARCH_INKLING2, 64, 0, (qd_engine_options){.prefill = QD_PREFILL_INT8}, &st);
  assert(st);
  // Loop depth: only families with an ACE loop sidecar.
  char error[256];
  qd_engine_options p = {0};
  assert(qd_generate_resolve(QD_ARCH_GEMMA4, 8, 0, 1, &p, error, sizeof error) &&
         !strcmp(error, "Gemma 4 does not support loop depth"));
  assert(!qd_generate_resolve(QD_ARCH_QWEN35, 8, 0, 1, &p, error, sizeof error));
  // Verifier naming: copy-only families report the engine's draft mode.
  assert(qd_generate_standalone_copy(QD_ARCH_INKLING2) && qd_generate_standalone_copy(QD_ARCH_GEMMA4));
  assert(!qd_generate_standalone_copy(QD_ARCH_QWEN4));
  puts("generate options: ok");
  return 0;
}
