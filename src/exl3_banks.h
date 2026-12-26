// Packed Qwen expert banks. See exl3_banks.c and checkpoint_bind.c.
#ifndef QUENCH_EXL3_BANKS_H
#define QUENCH_EXL3_BANKS_H

#include "checkpoint.h"
#include "qwen4_config.h"

enum { QD_EXL3_BANK = 255 };
// The published exports pair each of these layouts with one codebook.
typedef enum { QD_EXL3_Q3, QD_EXL3_Q35, QD_EXL3_Q4 } qd_exl3_layout;

typedef struct {
  qd_stored stored; // first so the checkpoint owns the entire allocation
  uint32_t experts, book;
  uint64_t file[Q4_EXPERTS];
  uint32_t size[Q4_EXPERTS], word[Q4_EXPERTS], bits2[Q4_EXPERTS];
} qd_exl3_bank;

int qd_exl3_banks(qd_tensor *tensors, uint32_t *count, qd_exl3_layout layout,
                  char *error, size_t size);

#endif
