// Packed token rows on the host, including repeated IDs and partial chunks.
#include "../src/nemochonk_embedding.h"

#include <assert.h>
#include <stdio.h>
#include <unistd.h>

enum { VOCAB = 7, CHUNK = 4, STRIDE = 3072 };

static void run(size_t code_bytes, size_t scale_bytes) {
  nk_input table = {.vocab = VOCAB, .capacity = CHUNK};
  const size_t width[] = {code_bytes, scale_bytes, scale_bytes};
  unsigned char input[NK_TABLES][VOCAB * STRIDE], out[NK_TABLES][CHUNK * STRIDE + 2];
  FILE *file = tmpfile();
  assert(file);
  for (unsigned j = 0; j < NK_TABLES; ++j) {
    // Different unaligned offsets, including rows crossing a page boundary.
    assert(fputc(0, file) != EOF);
    qd_tensor t = {.offset = (uint64_t)ftell(file), .bytes = width[j] * VOCAB, .rows = VOCAB};
    for (size_t i = 0; i < t.bytes; ++i)
      input[j][i] = (unsigned char)(i % 173 + 29 * j + i / width[j]);
    assert(fwrite(input[j], 1, t.bytes, file) == t.bytes);
    assert(!fflush(file));
    nk_input_view *v = table.view + j;
    int fd = fileno(file);
    assert(nk_input_map(v, fd, &t, 0));
    assert(nk_input_map(v, fd, &t, VOCAB - 1));
    t.offset++;
    assert(nk_input_map(v, fd, &t, VOCAB)); // one byte past EOF
    t.offset--;
    assert(!nk_input_map(v, fd, &t, VOCAB));
    assert(v->stride == width[j]);
    assert(nk_input_map(v, fd, &t, VOCAB)); // already mapped
    v->chunk = out[j] + 1;
  }
  fclose(file);

  uint32_t ids[CHUNK] = {VOCAB - 1, 0, 3, VOCAB - 1};
  for (uint32_t rows = CHUNK; rows; --rows) {
    memset(out, 0xea, sizeof out);
    assert(!nk_input_stage(&table, ids, rows));
    for (unsigned j = 0; j < NK_TABLES; ++j) {
      assert(out[j][0] == 0xea && out[j][rows * width[j] + 1] == 0xea);
      for (uint32_t i = 0; i < rows; ++i)
        assert(!memcmp(out[j] + 1 + i * width[j], input[j] + ids[i] * width[j], width[j]));
    }
  }
  assert(nk_input_stage(&table, ids, 0));
  assert(nk_input_stage(&table, ids, CHUNK + 1));
  ids[1] = VOCAB;
  assert(nk_input_stage(&table, ids, CHUNK));
  nk_input_close(&table);
  nk_input_close(&table);
}

static void images(void) {
  uint32_t ids[] = {21, NK_IMG, NK_IMG, NK_BREAK, NK_IMG, NK_IMG, NK_END, 35};
  uint16_t features[] = {1, 2, 3, 4, 5, 6, 7, 8}, chunk[8] = {0};
  qv_prompt v = {.count = 1, .pad = NK_IMG, .dim = 2,
                 .images = {{.start = 1, .width = 2, .height = 2, .features = features}}};
  nk_input input = {.view = {{.chunk = (unsigned char *)chunk, .stride = 4}}};
  assert(nk_images_valid(&v, ids, 8, 2));
  assert(!nk_images_valid(&v, ids, 6, 2));
  nk_images_stage(&input, &v, 2, 4);
  assert(!memcmp(chunk, (uint16_t[]){3, 4, 0, 0, 5, 6, 7, 8}, sizeof chunk));
  ids[3] = NK_END;
  assert(!nk_images_valid(&v, ids, 8, 2));
}

int main(void) {
  images();
  assert(!nk_resident("tok_embeddings.weight"));
  assert(!nk_resident("tok_embeddings.scales"));
  assert(!nk_resident("tok_embeddings.biases"));
  assert(nk_resident("output.weight"));
  assert(nk_resident("tok_embeddings.weight.other"));
  run(1536, 96);  // Q4 group 64
  run(3072, 192); // Q8 group 32
  puts("NemoChonk packed embedding rows matched");
  return 0;
}
