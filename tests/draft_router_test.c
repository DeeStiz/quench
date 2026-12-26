#include "../src/draft_router.h"

#include <assert.h>
#include <stdio.h>

static int read_policy(draft_router *r, const char *text) {
  FILE *file = tmpfile();
  assert(file && fputs(text, file) >= 0);
  rewind(file);
  int result = router_read(r, file);
  fclose(file);
  return result;
}

static void learned_test(void) {
  draft_router r;
  float confidence[] = {0.75f, 0.5f, 0.25f};
  uint16_t hidden[] = {0x4000}; // BF16 2
  assert(!router_init(&r, "learned"));
  assert(router_load(&r, NULL));
  assert(read_policy(&r, "0 1 2 3 4 5 6 7"));
  assert(read_policy(&r, "0 1 2 3 4 5 6 7 nan"));
  assert(read_policy(&r, "0 1 2 3 4 5 6 7 8 9"));
  assert(!read_policy(&r, "-1 0 0 0 0 0 0 0 1\n"));
  assert(!router_mtp(&r, 8, 0));
  router_observe(&r, 'd', 3, 1);
  router_features(&r, confidence, 3, 1, hidden, 1);
  assert(r.features[0] == 2 && r.features[1] == 2 && r.features[2] == 3);
  assert(r.features[3] == 0.75 && r.features[4] == 0.5);
  assert(r.features[5] > 0.60 && r.features[5] < 0.61);
  assert(fabs(r.features[6] + log(0.375) / 2) < 1e-10);
  assert(fabs(r.features[7] - log(5)) < 1e-10);
  assert(!router_mtp(&r, 2, 0) && !router_mtp(&r, 8, 1));
  assert(router_mtp(&r, 3, 0));
  router_observe(&r, 'm', 2, 2);
  assert(!router_mtp(&r, 8, 0));
  router_observe(&r, 'd', 7, 7);
  router_observe(&r, 'd', 3, 0);
  router_features(&r, confidence, 3, 0, hidden, 1);
  assert(!router_mtp(&r, 8, 0)); // recent yield still high
  assert(!router_init(&r, "collect"));
  router_observe(&r, 'd', 3, 0);
  router_features(&r, confidence, 3, 0, hidden, 1);
  assert(router_candidate(&r, 8, 0) && !router_mtp(&r, 8, 0));
  confidence[0] = NAN;
  router_features(&r, confidence, 3, 0, hidden, 1);
  assert(!router_candidate(&r, 8, 0));
  confidence[0] = 1;
  router_observe(&r, 'b', 127, 127);
  router_observe(&r, 'd', 3, 0);
  router_features(&r, confidence, 3, 0, hidden, 1);
  assert(!router_candidate(&r, 8, 0));
}

static void single_test(void) {
  draft_router r;
  float confidence[] = {0.5f, 0.5f};
  uint16_t hidden[] = {0x3f80};
  assert(!router_init(&r, "learned"));
  r.weights[0] = 1;
  assert(!router_selected(&r, 8, 0));
  router_observe(&r, 'd', 2, 0);
  router_features(&r, confidence, 2, 0, hidden, 1);
  assert(!router_selected(&r, 2, 0) && !router_selected(&r, 8, 1));
  assert(router_selected(&r, 3, 0));
  router_observe(&r, 's', 0, 0);
  assert(r.s == 1 && !r.c && !r.m && !r.proposed && !r.accepted);
  assert(!r.passes && !r.recent && !router_selected(&r, 8, 0));
  router_observe(&r, 'c', 7, 7);
  assert(r.c == 1 && r.switches == 2 && !r.retired);
  router_observe(&r, 'd', 2, 1);
  router_features(&r, confidence, 2, 1, hidden, 1);
  assert(router_selected(&r, 8, 0));
  r.weights[0] = 0;
  assert(!router_selected(&r, 8, 0));
}

int main(void) {
  single_test();
  learned_test();
  draft_router r;
  assert(router_init(&r, "invalid"));
  assert(!router_init(&r, NULL));
  for (int i = 0; i < 8; ++i) {
    assert(!router_mtp(&r, 3, 0));
    router_observe(&r, 'd', 7, 1);
  }
  assert(!router_mtp(&r, 2, 0));
  assert(!router_mtp(&r, 8, 1));
  for (int i = 0; i < 4; ++i) {
    assert(router_mtp(&r, 3, 0));
    router_observe(&r, 'm', 2, 2);
  }
  assert(!router_mtp(&r, 3, 0));
  assert(r.m == 4 && r.proposed == 8 && r.accepted == 8 && r.switches == 1);
  for (int i = 0; i < 9; ++i)
    router_observe(&r, 'd', 7, 7);
  assert(!router_mtp(&r, 8, 0));
  for (int i = 0; i < 8; ++i)
    router_observe(&r, 'd', 2, 0);
  assert(router_mtp(&r, 8, 0));
  router_observe(&r, 'm', 2, 0);
  assert(!router_mtp(&r, 8, 0));
  assert(!router_init(&r, "conservative"));
  for (int i = 0; i < 8; ++i)
    router_observe(&r, 'd', 7, 1);
  assert(!router_mtp(&r, 3, 0));
  router_observe(&r, 'd', 2, 0);
  assert(router_mtp(&r, 3, 0));
  router_observe(&r, 'c', 7, 7);
  assert(!router_mtp(&r, 8, 0));
  assert(!router_init(&r, "stress"));
  router_observe(&r, 'd', 7, 5);
  assert(router_mtp(&r, 8, 0));
  router_observe(&r, 'b', 127, 127);
  assert(!router_mtp(&r, 8, 0) && r.retired);
  puts("draft router tests passed");
}
