#include "../src/draft_router.h"

#include <assert.h>
#include <stdio.h>

int main(void) {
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
