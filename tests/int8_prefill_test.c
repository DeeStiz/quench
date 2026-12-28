// Which Macs run prompt projections on 8-bit inputs, and the dispatches they
// take (src/int8_prefill.h). No GPU.
#undef NDEBUG
#include "../src/int8_prefill.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static qd_hardware mac(uint32_t family, uint16_t major, uint16_t minor) {
  qd_hardware h;
  qd_hardware_assume(&h, 48ull << 30);
  h.measured = 1;
  h.metal4 = QD_HW_YES;
  h.apple_family = family;
  h.os_major = major, h.os_minor = minor;
  return h;
}

static int route(qd_prefill choice, qd_hardware h, const char *reason) {
  char why[160] = "";
  int on = qd_int8_prefill(choice, &h, why, sizeof why);
  assert(on == qd_int8_prefill(choice, &h, NULL, 0));
  if (!strstr(why, reason)) {
    printf("expected \"%s\" in \"%s\"\n", reason, why);
    assert(0);
  }
  return on;
}

static void routes(void) {
  // M1 to M4 keep BF16 whatever is asked for.
  for (uint32_t family = 7; family < 10; ++family)
    for (int choice = QD_PREFILL_AUTO; choice <= QD_PREFILL_INT8; ++choice)
      assert(!route((qd_prefill)choice, mac(family, 27, 3),
                    choice == QD_PREFILL_BF16 ? "bf16" : "start with the M5"));
  // M5 and later choose 8-bit from the first macOS it was tested on.
  for (uint32_t family = 10; family < 13; ++family) {
    assert(route(QD_PREFILL_AUTO, mac(family, 27, 0), "M5"));
    assert(route(QD_PREFILL_AUTO, mac(family, 28, 1), "M5"));
    assert(!route(QD_PREFILL_AUTO, mac(family, 26, 2), "not been tested on this macOS"));
    assert(!route(QD_PREFILL_AUTO, mac(family, 26, 4), "--prefill int8 uses them"));
    assert(route(QD_PREFILL_INT8, mac(family, 26, 2), "--prefill int8"));
    assert(!route(QD_PREFILL_BF16, mac(family, 27, 3), "--prefill bf16"));
  }
  // A macOS the engine refuses never gets that far.
  assert(!route(QD_PREFILL_INT8, mac(10, 26, 1), "start with the M5"));
  // A Mac described by its memory alone plans for BF16. One with an M5's
  // family plans the larger scratch.
  qd_hardware h;
  qd_hardware_assume(&h, 48ull << 30);
  assert(!route(QD_PREFILL_INT8, h, "start with the M5"));
  h.apple_family = 10;
  assert(route(QD_PREFILL_AUTO, h, "M5"));
  // An unset choice is QD_PREFILL_UNSET.
  assert(qd_int8_prefill(QD_PREFILL_DEFAULT, &h, NULL, 0) ==
         qd_int8_prefill(QD_PREFILL_UNSET, &h, NULL, 0));

  qd_prefill p;
  assert(!qd_prefill_parse("auto", &p) && p == QD_PREFILL_AUTO);
  assert(!qd_prefill_parse("bf16", &p) && p == QD_PREFILL_BF16);
  assert(!qd_prefill_parse("int8", &p) && p == QD_PREFILL_INT8);
  assert(qd_prefill_parse("", &p) && qd_prefill_parse("INT8", &p) && qd_prefill_parse("int4", &p));
}

static void dispatches(void) {
  assert(!qd_int8_register() && !qd_int8_register());
  uint32_t count;
  const char *const *names = qd_int8_kernels(&count);
  for (uint32_t i = 0; i < count; ++i)
    assert(qd_lookup(names[i]));

  // Glimmer's shapes fit; partial blocks and tiles, few rows and matrices past
  // a 32-bit index do not.
  assert(qd_int8_fits(6656, 19968, 2048) && qd_int8_fits(19968, 6656, 64) &&
         qd_int8_fits(4096, 6656, 65));
  assert(!qd_int8_fits(6656, 19968, 63) && !qd_int8_fits(6656, 19968, 1));
  assert(!qd_int8_fits(2112, 2816, 512) && !qd_int8_fits(6656, 100, 512) &&
         !qd_int8_fits(0, 64, 512) && !qd_int8_fits(256, 0, 512));
  assert(!qd_int8_fits(65536, 65536, 512) && qd_int8_fits(65280, 65536, 512));

  // The last tile's spare rows are packed too.
  qd_op op = {0};
  qd_int8_pack(6656, 65, &op);
  assert(op.groups[0] == 26 && op.groups[1] == 128 && op.width == 32 && op.params[2] == 65);
  assert(qd_int8_code_bytes(6656, 65) == 6656u * 128u);
  assert(qd_int8_step_bytes(6656, 65) == 26u * 128u * 16u);
  assert(op.count == qd_lookup(op.kernel)->count);

  op = (qd_op){0};
  qd_int8_packed(19968, 6656, 2048, &op);
  assert(op.params[0] == 19968 && op.params[1] == 6656 && op.params[2] == 2048);
  assert(op.groups[1] == 32 && op.count == qd_lookup(op.kernel)->count);
  op = (qd_op){0};
  qd_int8_packed_swiglu(6656, 19968, 100, &op);
  assert(op.groups[1] == 2 && op.count == qd_lookup(op.kernel)->count);

  // Block-64 MLX affine g64 dispatches.
  assert(qd_int8_fits_g64(2112, 2816, 64) && qd_int8_fits_g64(6656, 19968, 128));
  assert(!qd_int8_fits_g64(2112, 2816, 63) && !qd_int8_fits_g64(100, 64, 64));
  op = (qd_op){0};
  qd_int8_pack_g64(2112, 65, &op);
  assert(op.groups[0] == 9 && op.groups[1] == 128 && op.width == 32 &&
         op.count == qd_lookup(op.kernel)->count);
  assert(qd_int8_step_bytes_g64(2112, 65) == 33u * 128u * 16u);
  for (int f16 = 0; f16 <= 1; ++f16) {
    op = (qd_op){0};
    qd_int8_affine_g64(6656, 19968, 128, 4, f16, &op);
    assert(op.count == qd_lookup(op.kernel)->count && op.groups[0] == 312 && op.groups[1] == 2);
    op = (qd_op){0};
    qd_int8_affine_g64(6656, 19968, 128, 8, f16, &op);
    assert(op.count == qd_lookup(op.kernel)->count && op.groups[0] == 312 && op.groups[1] == 2);
    op = (qd_op){0};
    qd_int8_affine_g64_swiglu(6656, 19968, 100, f16, &op);
    assert(op.count == qd_lookup(op.kernel)->count && op.groups[1] == 2);
  }
}

int main(void) {
  routes();
  dispatches();
  puts("8-bit prompt routes and dispatches: ok");
  return 0;
}
