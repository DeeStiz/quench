// ACE-Music stage output heads as engine head restrictions (adapter.h): the
// greedy head of each LM stage allows exactly the IDs ace_head_allows does
// (src/ace_contract.h) for a model with model_vocab logits:
//   plan:  everything but the music codes;
//   abc:   text below <|endoftext|> and IDs above the last music code;
//   music: the music codes and the stop IDs.
// IDs at or above the tokenizer's vocabulary (a padded model head) are never
// allowed. CPU only.
#ifndef QUENCH_ACE_HEAD_H
#define QUENCH_ACE_HEAD_H

#include "ace_contract.h"
#include "adapter.h"

enum { ACE_HEAD_RANGES = 4 };

typedef struct {
  qd_id_range allow[ACE_HEAD_RANGES], block[ACE_HEAD_RANGES];
  qd_head_restriction head; // points into allow and block
} ace_head;

// 0, or -1 when model_vocab is below the tokenizer's vocabulary or the
// vocabulary is inconsistent. Copying an ace_head breaks head's pointers;
// fill it in place.
int ace_stage_head(const ace_vocab *v, ace_stage stage, uint32_t model_vocab,
                   ace_head *out);

#endif
