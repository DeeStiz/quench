// ACE-Music stage heads. See ace_head.h.
#include "ace_head.h"

#include <string.h>

static void add(qd_id_range *r, uint32_t *n, uint32_t first, uint32_t last) {
  if (first <= last)
    r[(*n)++] = (qd_id_range){first, last};
}

int ace_stage_head(const ace_vocab *v, ace_stage stage, uint32_t model_vocab,
                   ace_head *out) {
  if (!v || !out || !v->vocab || model_vocab < v->vocab ||
      v->first > v->last || v->last >= v->vocab || v->text_limit > v->first ||
      v->stop_count > 2)
    return -1;
  memset(out, 0, sizeof *out);
  uint32_t na = 0, nb = 0;
  switch (stage) {
  case ACE_PLAN:
    add(out->block, &nb, v->first, v->last);
    break;
  case ACE_ABC:
    add(out->block, &nb, v->text_limit, v->last);
    break;
  case ACE_MUSIC: {
    add(out->allow, &na, v->first, v->last);
    for (uint32_t i = 0; i < v->stop_count; ++i)
      if (v->stops[i] < v->first || v->stops[i] > v->last)
        add(out->allow, &na, v->stops[i], v->stops[i]);
    break;
  }
  default:
    return -1;
  }
  // A padded head: the tokenizer has no IDs past its vocabulary.
  if (!na && model_vocab > v->vocab)
    add(out->block, &nb, v->vocab, model_vocab - 1);
  out->head = (qd_head_restriction){out->allow, na, out->block, nb};
  return 0;
}
