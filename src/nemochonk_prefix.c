// Resident stream and prompt checkpoint for the converted Mistral 5 engine.
#include "nemochonk_prefix.h"

#include <stdlib.h>
#include <string.h>

void nk_prefix_clear(nk_prefix *p) {
  free(p->ids);
  free(p->snapshot);
  *p = (nk_prefix){0};
}

static unsigned char *copy(unsigned char *p, void *buffer, size_t bytes, int restore) {
  if (restore)
    memcpy(buffer, p, bytes);
  else
    memcpy(p, buffer, bytes);
  return p + bytes;
}

static void transfer(const nk_forward *f, nk_data_fn data, unsigned char *p, int restore) {
  size_t state = ncg_state_bytes(&f->d.gdp), conv = ncg_conv_bytes(&f->d.gdp);
  for (uint32_t i = 0; i < f->blocks; ++i) {
    const nk_block *b = &f->block[i];
    if (b->mixer == NCR_MIX_GDP) {
      p = copy(p, data(b->gdp_cache.state), state, restore);
      p = copy(p, data(b->gdp_cache.conv), conv, restore);
    }
  }
  p = copy(p, data(f->logits), (size_t)f->vocab * 2, restore);
  copy(p, data(f->token), sizeof(uint32_t), restore);
}

uint32_t nk_prefix_match(const nk_prefix *p, const uint32_t *ids, uint32_t count,
                         uint32_t *shared) {
  uint32_t common = 0;
  while (common < p->length && common < count && p->ids[common] == ids[common])
    ++common;
  if (shared && common > *shared)
    *shared = common;
  if (p->length && common == p->length)
    return p->length;
  return p->prompt && p->snapshot && common >= p->prompt ? p->prompt : 0;
}

void nk_prefix_resume(const nk_prefix *p, const nk_forward *f, nk_data_fn data,
                      const uint32_t *ids, uint32_t count, qd_engine_result *r) {
  uint32_t common = 0;
  while (common < p->length && common < count && p->ids[common] == ids[common])
    ++common;
  r->shared = common;
  if (p->length && common == p->length) {
    r->reused = p->length;
    r->reuse_source = common == count ? QD_REUSE_EXACT : QD_REUSE_LIVE;
  } else if (p->prompt && common >= p->prompt) {
    // GDP has no random access. A partial match in generated IDs must
    // replay that part from the prompt, even though the KV rows exist.
    transfer(f, data, p->snapshot, 1);
    r->reused = p->prompt;
    r->reuse_source = p->prompt == count ? QD_REUSE_EXACT : QD_REUSE_SNAPSHOT;
  }
}

void nk_prefix_save(nk_prefix *p, const nk_forward *f, nk_data_fn data,
                    const uint32_t *ids, uint32_t count, uint32_t reused) {
  if (!p->ids) {
    size_t bytes = (size_t)f->vocab * 2 + sizeof(uint32_t);
    size_t block = ncg_state_bytes(&f->d.gdp) + ncg_conv_bytes(&f->d.gdp);
    for (uint32_t i = 0; i < f->blocks; ++i)
      if (f->block[i].mixer == NCR_MIX_GDP)
        bytes += block;
    p->capacity = f->capacity;
    p->ids = malloc((size_t)f->capacity * sizeof *p->ids);
    p->snapshot = malloc(bytes);
    if (!p->ids || !p->snapshot) {
      nk_prefix_clear(p); // caching is optional
      return;
    }
  }
  if (count != p->prompt || reused != count) {
    memcpy(p->ids, ids, (size_t)count * sizeof *ids);
    transfer(f, data, p->snapshot, 0);
  }
  p->length = p->prompt = count;
}

void nk_prefix_push(nk_prefix *p, uint32_t id) {
  if (p->length < p->capacity)
    p->ids[p->length++] = id;
  else if (p->ids)
    nk_prefix_clear(p);
}
