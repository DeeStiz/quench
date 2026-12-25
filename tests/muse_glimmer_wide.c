// The Glimmer adapter with every draft block at full width, to score the wide
// kernels at each position. The engine shortens uncertain blocks, and blocks
// of up to five rows repeat the single-row arithmetic.
#include "../src/muse_glimmer_draft.h"
#define mgdf_verify_rows(costs, confidence, limit, position) ((void)(confidence), (limit))
#define MGDF_TILE (MGDF_MAX_VERIFY + 1u) // no retreat to five rows either
#include "../src/muse_glimmer.c"
