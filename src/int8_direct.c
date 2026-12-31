#include "int8_direct.h"

#include "graph_ir.h"

#include <stddef.h>

#define BIT(n) ((uint16_t)(1u << (n)))

static const qd_signature k_signatures[] = {
    {"int8_direct_pack", 3, BIT(1) | BIT(2), 0},
    {"int8_direct_pack_routed", 3, BIT(1) | BIT(2), 0},
    {"int8_direct_columns", 4, BIT(3), BIT(0) | BIT(1) | BIT(2)},
    {"int8_direct_q8", 5, BIT(3), BIT(1)},
    {"int8_direct_pack256", 3, BIT(1) | BIT(2), 0},
    {"int8_direct_requant256", 5, BIT(3) | BIT(4), BIT(0) | BIT(1) | BIT(2)},
    {"int8_direct_q8_256", 5, BIT(3), BIT(1)},
    {"int8_direct_q4_glu", 12, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"int8_direct_q4", 8, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_merge_int8", 12, BIT(4) | BIT(5) | BIT(6) | BIT(7) | BIT(11), BIT(8) | BIT(9) | BIT(10)},
    {"hc_inject_int8", 2, BIT(1), 0},
    {"hc_up_int8", 8, BIT(7), BIT(1)},
    {"delta_blocks_solve", 3, BIT(2), 0},
    {"delta_blocks_scan", 5, BIT(3) | BIT(4), 0},
};
enum { COUNT = sizeof k_signatures / sizeof *k_signatures };

int qd_direct_register(void) { return qd_register_signatures(k_signatures, COUNT); }

const char *qd_direct_kernel(uint32_t i) { return i < COUNT ? k_signatures[i].name : NULL; }
