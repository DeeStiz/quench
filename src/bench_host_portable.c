// Hosts without macOS (portable checks): every reading is unknown.
#include "bench_host.h"

void qb_host_read(qb_host *host) { *host = (qb_host){0}; }
void qb_load_read(qb_load *load) { *load = (qb_load){0}; }
