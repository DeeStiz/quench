// Use a private store per operator. The model directories and the store
// must be trusted, local and stable while an engine is open.
#include "muse_glimmer_prefix.h"

#include <stdio.h>

int mg15_prefix_key(const char *target, const char *assistant, const char *library,
                    int int8_prefill, uint32_t capacity, uint32_t chunk, uint8_t key[32]) {
  // Bump for any incompatible layout or change in prefix arithmetic.
  return qp_model_namespace_hash("muse_glimmer", int8_prefill ? "bf16-a8" : "bf16", 1, target, assistant,
                                 library, capacity, chunk, key);
}

int mg15_chat_key(const char *target, const char *assistant, const char *library,
                  int int8_prefill, uint32_t slots, uint32_t chunk, uint8_t key[32]) {
  // Bump for any incompatible change to what a saved conversation holds.
  return qp_model_namespace_hash("muse_glimmer_chat", int8_prefill ? "bf16-a8" : "bf16", 1, target,
                                 assistant, library, slots, chunk, key);
}

int mg15_prefix_open(mg15_prefix *d, const char *root, uint64_t budget,
                     char *error, size_t size) {
  if (!d) {
    if (size)
      snprintf(error, size, "missing Glimmer prefix directory");
    return -1;
  }
  qp_private_store ps = {0};
  if (qp_private_open(&ps, root, "glimmer-v1", budget, error, size))
    return -1;
  d->store = ps.store;
  d->lock = ps.lock_fd;
  return 0;
}

void mg15_prefix_close(mg15_prefix *d) {
  if (!d || !d->store)
    return;
  qp_private_store ps = {.store = d->store, .lock_fd = d->lock};
  qp_private_close(&ps);
  d->store = NULL;
  d->lock = -1;
}
