#include "../src/logit_sampler.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
  const uint16_t logits[] = {0x3f80, 0x4000, 0x4000, 0xff80, 0x7fc0}; // 1,2,2,-inf,nan
  uint32_t allowed = 5;
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = 1, .top_k = 1, .presence = 2};
  assert(!qs_begin(&s, 5, &p));
  assert(qs_draw(s, logits, NULL) == 1);
  qs_record(s, 1);
  assert(qs_draw(s, logits, NULL) == 2);
  qs_record(s, 2);
  qs_record(s, 2);
  assert(qs_draw(s, logits, NULL) == 0);
  assert(!qs_begin(&s, 5, &p));
  assert(qs_draw(s, logits, &allowed) == 2);
  p.top_k = 0;
  p.min_p = .5f;
  int64_t sequence[1000];
  for (int run = 0; run < 2; ++run) {
    assert(!qs_begin(&s, 5, &p));
    int ones = 0;
    for (int i = 0; i < 1000; ++i) {
      int64_t x = qs_draw(s, logits, NULL);
      assert(x == 1 || x == 2);
      ones += x == 1;
      if (!run)
        sequence[i] = x;
      else
        assert(x == sequence[i]);
    }
    assert(ones > 440 && ones < 560);
  }
  p.min_p = 0;
  p.top_p = .25f;
  assert(!qs_begin(&s, 5, &p));
  for (int i = 0; i < 100; ++i)
    assert(qs_draw(s, logits, NULL) == 1);
  allowed = 24;
  assert(qs_draw(s, logits, &allowed) < 0);
  p.temperature = NAN;
  assert(qs_begin(&s, 5, &p) < 0);
  qs_close(s);
  puts("Stream sampling: masks, penalties, seed replay, top-k/p, min-p and invalid rows passed");
}
