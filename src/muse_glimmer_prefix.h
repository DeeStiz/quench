// Private, opt-in storage for aligned Glimmer prefill checkpoints.
#ifndef QUENCH_MUSE_GLIMMER_PREFIX_H
#define QUENCH_MUSE_GLIMMER_PREFIX_H

#include "park_store.h"

typedef struct {
  qp_store *store;
  int lock;
  uint8_t key[32];
  uint8_t chat_key[32]; // whole conversations (mg15_park_save_chats)
} mg15_prefix;

// int8_prefill: 8-bit prompt projections leave other keys and values, so the
// two routes never read each other's checkpoints.
int mg15_prefix_key(const char *target, const char *assistant, const char *library,
                    int int8_prefill, uint32_t capacity, uint32_t chunk,
                    uint8_t key[32]);
// Conversations end anywhere, prompt prefixes only at a chunk, so they never
// match each other. slots: positions of the sliding rings. The capacity stays
// out of the key, so that another context size still finds its conversations.
int mg15_chat_key(const char *target, const char *assistant, const char *library,
                  int int8_prefill, uint32_t slots, uint32_t chunk, uint8_t key[32]);
int mg15_prefix_open(mg15_prefix *d, const char *root, uint64_t budget,
                     char *error, size_t size);
void mg15_prefix_close(mg15_prefix *d);

#endif
