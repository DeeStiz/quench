// NemoChonk prefix matching, state restoration and retry logits without Metal.
#include "../src/nemochonk_prefix.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static nk_forward f;
static nk_prefix history;
static unsigned char buffers[7][8192]; // two GDP blocks, logits and a token
static size_t sizes[7];

static void *data(unsigned index) {
  // A request must never copy, reset or otherwise touch the attention cache.
  assert(index > 0 && index < 7);
  return buffers[index];
}

static void paint(unsigned tag) {
  for (unsigned i = 1; i < 7; ++i)
    memset(data(i), (int)(i + tag), sizes[i]);
}

static void resume(const uint32_t *ids, uint32_t n, unsigned tag, uint32_t reused,
                   uint32_t shared, uint32_t source) {
  qd_engine_result r = {0};
  nk_prefix_resume(&history, &f, data, ids, n, &r);
  assert(r.reused == reused && r.reuse_source == source && r.shared == shared);
  for (unsigned i = 1; i < 7; ++i)
    for (size_t j = 0; j < sizeof buffers[i]; ++j)
      assert(buffers[i][j] == (j < sizes[i] ? tag + i : 0));
}

int main(void) {
  f.capacity = 8;
  f.blocks = 3;
  f.vocab = 63;
  f.logits = 5;
  f.token = 6;
  f.d.gdp = (ncg_dims){.heads = 1, .key_dim = 128, .value_dim = 16,
                        .householder = 1, .conv = 4, .dim = 64};
  f.block[0].mixer = f.block[2].mixer = NCR_MIX_GDP;
  f.block[0].gdp_cache = (ncg_cache){.state = 1, .conv = 2};
  f.block[1].mixer = NCR_MIX_ATTN;
  f.block[2].gdp_cache = (ncg_cache){.state = 3, .conv = 4};
  sizes[1] = sizes[3] = ncg_state_bytes(&f.d.gdp);
  sizes[2] = sizes[4] = ncg_conv_bytes(&f.d.gdp);
  sizes[5] = f.vocab * 2;
  sizes[6] = 4;
  for (unsigned i = 1; i < 7; ++i)
    assert(sizes[i] && sizes[i] <= sizeof buffers[i]);

  const uint32_t ids[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint32_t other[] = {1, 2, 3, 4, 9};
  uint32_t shared = 0;
  paint(10);
  resume(ids, 3, 10, 0, 0, QD_REUSE_NONE);
  nk_prefix_save(&history, &f, data, ids, 3, 0); // prompt checkpoint: tag 10
  nk_prefix_push(&history, 4);
  nk_prefix_push(&history, 5);
  paint(20); // what the decode steps wrote
  // Matching counts only the prompt, however far the live IDs agree.
  assert(nk_prefix_match(&history, ids, 8, &shared) == 3 && shared == 5);
  assert(nk_prefix_match(&history, ids, 2, NULL) == 0);
  resume(ids, 2, 20, 0, 2, QD_REUSE_NONE); // shorter than the prompt: untouched
  // Extending the live sequence restores the prompt's state and replays the
  // reply as prefill: never the decode-written state.
  resume(ids, 8, 10, 3, 5, QD_REUSE_SNAPSHOT);
  assert(history.length == 3 && history.prompt == 3);
  // Already at the prompt: nothing to copy.
  paint(30);
  resume(ids, 8, 30, 3, 3, QD_REUSE_LIVE);
  // Equal to the live sequence: also from the prompt, not the decode logits.
  nk_prefix_push(&history, 4);
  nk_prefix_push(&history, 5);
  paint(40);
  resume(ids, 5, 10, 3, 5, QD_REUSE_SNAPSHOT);
  // Equal to the prompt after a reply: the prefill logits.
  nk_prefix_push(&history, 4);
  nk_prefix_push(&history, 5);
  paint(50);
  resume(ids, 3, 10, 3, 3, QD_REUSE_EXACT);
  nk_prefix_save(&history, &f, data, ids, 3, 3); // unchanged: no copy
  nk_prefix_push(&history, 4);
  paint(60);
  resume(ids, 3, 10, 3, 3, QD_REUSE_EXACT);
  // A fork inside the reply.
  nk_prefix_push(&history, 4);
  paint(70);
  resume(other, 5, 10, 3, 4, QD_REUSE_SNAPSHOT);
  paint(70);
  nk_prefix_save(&history, &f, data, other, 5, 3); // new checkpoint: tag 70
  assert(history.length == 5 && history.prompt == 5);
  nk_prefix_push(&history, 6);
  paint(80);
  resume(ids, 8, 80, 0, 4, QD_REUSE_NONE); // leaves the prompt: cold
  resume(other, 5, 70, 5, 5, QD_REUSE_EXACT);
  nk_prefix_clear(&history);
  resume(other, 5, 70, 0, 0, QD_REUSE_NONE);
  nk_prefix_push(&history, 7);
  assert(!history.length && !history.ids && !history.snapshot);
  nk_prefix_save(&history, &f, data, ids, 8, 0);
  paint(90);
  resume(ids, 8, 90, 8, 8, QD_REUSE_EXACT);
  nk_prefix_clear(&history);
  puts("NemoChonk prefix: prompt-only resume, exact, divergent suffix and invalidation passed");
  return 0;
}
