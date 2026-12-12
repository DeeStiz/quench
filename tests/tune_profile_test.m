// Exercise native profile parsing without opening a Metal device.
#import "../src/tune_device.m"
#include <assert.h>

int main(void) {
  @autoreleasepool {
    NSMutableSet *keys = [NSMutableSet set];
    NSString *fixture = @"src/tuning.h";
    for (NSString *gpu in @[
           @"M5 Max", @"M6", @"M6 Pro", @"M6 Max", @"M6 Ultra", @"M7 Ultra",
           @"Unknown unified GPU"
         ]) {
      NSDictionary *hw =
          @{@"gpu" : gpu,
            @"memory" : @51539607552,
            @"apple10" : @YES};
      NSString *key = keyFor(hw, fixture);
      assert(key && ![keys containsObject:key]);
      assert([key isEqual:keyFor(hw, fixture)]);
      assert(![key isEqual:keyFor(hw, @"src/tuning.c")]);
      assert(![modelKey(key, YES) isEqual:modelKey(key, NO)]);
      [keys addObject:key];
    }
    NSMutableArray *g = [NSMutableArray array];
    for (int i = 0; i < 23; i++)
      [g addObject:@2];
    NSDictionary *p = @{@"groups" : g, @"key" : @"fixture"};
    tune_plan t = {0};
    assert(unpack(p, @"fixture", &t) && t.active);
    assert(!unpack(p, @"stale", &t));
    for (int i = 0; i < 23; i++) {
      g[i] = @3;
      assert(!unpack(p, @"fixture", &t));
      g[i] = @2;
    }
    assert(!qualified(
        @{@"cap" : @8,
          @"trials" : @{@"8" : @{@"exact" : @NO}}},
        @"trials", @"cap", 3, 8));
    puts("Profile isolation and invalid candidate checks passed");
  }
}
