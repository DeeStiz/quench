// Strict manifest for the pinned ACE Flash Apple-silicon export. Tensor files
// are accessed only through exact length/header reads and fstat, never mmap.
#include "ace_contract.h"
#include "ace_timeline.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { uint64_t begin, end; } range;
typedef struct {
  const char *name, *file;
  json_t *config, *header;
  range *ranges;
  size_t count;
  uint64_t payload;
} part;

[[noreturn]] static void die(const char *where, const char *fmt, ...) {
  fprintf(stderr, "%s: ", where);
  va_list args;
  va_start(args, fmt);
  vfprintf(stderr, fmt, args);
  va_end(args);
  fputc('\n', stderr);
  exit(1);
}

static void read_exact(int fd, const char *where, void *dst, size_t n) {
  unsigned char *p = dst;
  while (n) {
    ssize_t r = read(fd, p, n);
    if (r < 0 && errno == EINTR)
      continue;
    if (r < 0)
      die(where, "%s", strerror(errno));
    if (!r)
      die(where, "unexpected end of file");
    p += r;
    n -= (size_t)r;
  }
}

static json_t *read_json(int root, const char *name, uint64_t *tensor_payload) {
  int fd = openat(root, name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0)
    die(name, "%s", strerror(errno));
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0)
    die(name, "expected regular file");
  uint64_t size = (uint64_t)st.st_size, bytes = size;
  if (tensor_payload) {
    uint8_t prefix[8];
    if (size < sizeof prefix)
      die(name, "truncated header length");
    read_exact(fd, name, prefix, sizeof prefix);
    bytes = 0;
    for (unsigned i = 0; i < sizeof prefix; ++i)
      bytes |= (uint64_t)prefix[i] << (8 * i);
    if (bytes > size - sizeof prefix)
      die(name, "truncated header");
    *tensor_payload = size - sizeof prefix - bytes;
  }
  if (!bytes || bytes > (tensor_payload ? 100000000u : 1000000u))
    die(name, "invalid JSON size");
  char *buf = malloc((size_t)bytes);
  if (!buf)
    die(name, "out of memory");
  read_exact(fd, name, buf, (size_t)bytes);
  close(fd); // Stop exactly at the declared header boundary.
  if (tensor_payload && buf[0] != '{')
    die(name, "invalid safetensors JSON header");
  json_error_t error;
  json_t *doc = json_loadb(buf, (size_t)bytes, JSON_REJECT_DUPLICATES, &error);
  free(buf);
  if (!doc)
    die(name, "%s", error.text);
  if (!json_is_object(doc))
    die(name, "expected JSON object");
  return doc;
}

static uint64_t dim(const part *p, json_t *obj, const char *key) {
  json_t *j = json_object_get(obj, key);
  if (!json_is_integer(j) || json_integer_value(j) < 1 || json_integer_value(j) > 1048576)
    die(p->name, "missing or unsupported config dimension %s", key);
  return (uint64_t)json_integer_value(j);
}

static bool text_is(json_t *j, const char *want) {
  const char *s = json_string_value(j);
  return s && json_string_length(j) == strlen(want) && !strcmp(s, want);
}

static void expect_text(const part *p, json_t *cfg, const char *key, const char *expected) {
  if (!text_is(json_object_get(cfg, key), expected))
    die(p->name, "expected %s=%s in config", key, expected);
}

static void expect_bool(const part *p, json_t *cfg, const char *key, bool expected) {
  if (json_object_get(cfg, key) != json_boolean(expected))
    die(p->name, "expected %s=%s in config", key, expected ? "true" : "false");
}

static void tensor(part *p, const char *prefix, const char *suffix, unsigned element_bytes,
                   const uint64_t *dims, size_t rank) {
  char name[192];
  int len = snprintf(name, sizeof name, "%s%s", prefix, suffix);
  if (len < 0 || (size_t)len >= sizeof name)
    die(p->name, "internal tensor name overflow");
  json_t *t = json_object_get(p->header, name);
  if (!t)
    die(p->name, "missing tensor %s", name);
  if (!json_is_object(t) || json_object_size(t) != 3)
    die(p->name, "%s: malformed tensor entry", name);
  const char *dtype = element_bytes == 4 ? "F32" : "BF16";
  if (!text_is(json_object_get(t, "dtype"), dtype))
    die(p->name, "%s: expected dtype %s", name, dtype);
  json_t *shape = json_object_get(t, "shape");
  if (!json_is_array(shape) || json_array_size(shape) != rank)
    die(p->name, "%s: expected shape rank %zu", name, rank);
  uint64_t bytes = element_bytes;
  for (size_t i = 0; i < rank; ++i) {
    json_t *d = json_array_get(shape, i);
    if (!json_is_integer(d) || json_integer_value(d) <= 0 || (uint64_t)json_integer_value(d) != dims[i])
      die(p->name, "%s: expected shape[%zu]=%" PRIu64, name, i, dims[i]);
    if (ckd_mul(&bytes, bytes, dims[i]))
      die(p->name, "%s: tensor byte size overflows", name);
  }
  json_t *offsets = json_object_get(t, "data_offsets");
  json_t *a = json_array_get(offsets, 0), *b = json_array_get(offsets, 1);
  if (json_array_size(offsets) != 2 || !json_is_integer(a) || !json_is_integer(b) ||
      json_integer_value(a) < 0 || json_integer_value(b) < json_integer_value(a))
    die(p->name, "%s: invalid data_offsets", name);
  uint64_t begin = (uint64_t)json_integer_value(a), end = (uint64_t)json_integer_value(b);
  if (end > p->payload || end - begin != bytes)
    die(p->name, "%s: data_offsets outside file or disagree with tensor byte count", name);
  p->ranges[p->count++] = (range){begin, end};
  json_object_del(p->header, name);
}

#define T(part, prefix, name, size, ...) \
  tensor(part, prefix, name, size, (const uint64_t[]){__VA_ARGS__}, \
         sizeof((const uint64_t[]){__VA_ARGS__}) / sizeof(uint64_t))
#define BF(p, prefix, name, ...) T(p, prefix, name, 2, __VA_ARGS__)
#define F32(p, prefix, name, ...) T(p, prefix, name, 4, __VA_ARGS__)

static int by_offset(const void *a, const void *b) {
  uint64_t x = ((const range *)a)->begin, y = ((const range *)b)->begin;
  return (x > y) - (x < y);
}

static void start_part(part *p, int root) {
  char path[128];
  snprintf(path, sizeof path, "%s/%s", p->name, p->file);
  p->header = read_json(root, path, &p->payload);
  json_t *metadata = json_object_get(p->header, "__metadata__");
  if (metadata) {
    if (!json_is_object(metadata))
      die(p->name, "invalid __metadata__");
    const char *key;
    json_t *v;
    json_object_foreach(metadata, key, v) {
      if (!json_is_string(v))
        die(p->name, "invalid metadata string %s", key);
    }
    json_object_del(p->header, "__metadata__");
  }
  p->ranges = calloc(json_object_size(p->header) + 1, sizeof *p->ranges);
  if (!p->ranges)
    die(p->name, "out of memory");
}

static void finish_part(part *p) {
  if (json_object_size(p->header))
    die(p->name, "unknown tensor %s", json_object_iter_key(json_object_iter(p->header)));
  qsort(p->ranges, p->count, sizeof *p->ranges, by_offset);
  uint64_t end = 0;
  for (size_t i = 0; i < p->count; ++i) {
    if (p->ranges[i].begin != end)
      die(p->name, "gap or overlap at payload byte %" PRIu64, end);
    end = p->ranges[i].end;
  }
  if (end != p->payload)
    die(p->name, "unindexed trailing payload");
  free(p->ranges);
  json_decref(p->header);
}

// The three Qwen-like exports share their block shape algebra. The DiT
// diffusion tower omits layer_types and uses the export's fixed interval 4.
static void tower(part *p, json_t *cfg, const char *prefix, bool gated,
                  bool dit, bool draft) {
  uint64_t h = dim(p, cfg, "hidden_size"), ff = dim(p, cfg, "intermediate_size");
  uint64_t heads = dim(p, cfg, "num_attention_heads"), kv_heads = dim(p, cfg, "num_key_value_heads");
  uint64_t hd = dim(p, cfg, "head_dim"), layers = dim(p, cfg, "num_hidden_layers");
  json_t *types = json_object_get(cfg, "layer_types");
  if (layers > 256 || heads % kv_heads || (!dit && json_array_size(types) != layers))
    die(p->name, "unsupported Qwen tower configuration");
  for (uint64_t i = 0; i < layers; ++i) {
    char pre[120];
    snprintf(pre, sizeof pre, "%slayers.%" PRIu64 ".", prefix, i);
    json_t *type = json_array_get(types, (size_t)i);
    bool full = dit ? (i + 1) % 4 == 0 : text_is(type, "full_attention");
    if (!full && (draft || (!dit && !text_is(type, "linear_attention"))))
      die(p->name, "%s unsupported layer type", pre);
    BF(p, pre, "input_layernorm.weight", h);
    BF(p, pre, "post_attention_layernorm.weight", h);
    BF(p, pre, "mlp.down_proj.weight", h, ff);
    BF(p, pre, "mlp.gate_proj.weight", ff, h);
    BF(p, pre, "mlp.up_proj.weight", ff, h);
    if (full) {
      BF(p, pre, "self_attn.q_proj.weight", heads * hd * (gated ? 2u : 1u), h);
      BF(p, pre, "self_attn.k_proj.weight", kv_heads * hd, h);
      BF(p, pre, "self_attn.v_proj.weight", kv_heads * hd, h);
      BF(p, pre, "self_attn.o_proj.weight", h, heads * hd);
      BF(p, pre, "self_attn.q_norm.weight", hd);
      BF(p, pre, "self_attn.k_norm.weight", hd);
    } else {
      uint64_t nk = dim(p, cfg, "linear_num_key_heads"), nv = dim(p, cfg, "linear_num_value_heads");
      uint64_t dk = dim(p, cfg, "linear_key_head_dim"), dv = dim(p, cfg, "linear_value_head_dim");
      uint64_t conv = dim(p, cfg, "linear_conv_kernel_dim"), qkv = 2 * nk * dk + nv * dv;
      BF(p, pre, "linear_attn.A_log", nv);
      BF(p, pre, "linear_attn.dt_bias", nv);
      BF(p, pre, "linear_attn.conv1d.weight", qkv, 1, conv);
      BF(p, pre, "linear_attn.in_proj_a.weight", nv, h);
      BF(p, pre, "linear_attn.in_proj_b.weight", nv, h);
      BF(p, pre, "linear_attn.in_proj_qkv.weight", qkv, h);
      BF(p, pre, "linear_attn.in_proj_z.weight", nv * dv, h);
      BF(p, pre, "linear_attn.norm.weight", dv);
      BF(p, pre, "linear_attn.out_proj.weight", h, nv * dv);
    }
    if (dit && i >= 18) {
      tensor(p, pre, "refiner_scale", 4, NULL, 0);
      BF(p, pre, "refiner_key", 16, h);
      BF(p, pre, "refiner_value", 16, h);
    }
  }
}

static void lm(part *p, json_t *cfg, uint64_t h, uint64_t vocab) {
  const char *pre = "model.language_model.";
  expect_text(p, p->config, "model_type", "qwen3_5");
  expect_text(p, cfg, "dtype", "bfloat16");
  expect_bool(p, cfg, "tie_word_embeddings", true);
  expect_bool(p, cfg, "attn_output_gate", true);
  expect_bool(p, cfg, "attention_bias", false);
  if (h != dim(p, p->config, "hidden_size") || vocab != dim(p, p->config, "vocab_size"))
    die(p->name, "conflicting top-level and text_config dimensions");
  BF(p, pre, "embed_tokens.weight", vocab, h);
  BF(p, pre, "norm.weight", h);
  tower(p, cfg, pre, true, false, false);
}

static void loop(part *p, uint64_t h, uint64_t layers, json_t *overview) {
  json_t *layout = json_object_get(p->config, "layout");
  if (json_array_size(layout) != 3)
    die(p->name, "expected three loop segments");
  uint64_t sum = 0;
  for (size_t i = 0; i < 3; ++i) {
    json_t *j = json_array_get(layout, i);
    if (!json_is_integer(j) || json_integer_value(j) < 1 || (uint64_t)json_integer_value(j) > layers)
      die(p->name, "invalid loop segment");
    sum += (uint64_t)json_integer_value(j);
  }
  uint64_t depth = dim(p, p->config, "depth");
  if (sum != layers || depth > 3 || depth != dim(p, overview, "default_loop_depth"))
    die(p->name, "inconsistent loop configuration");
  expect_text(p, p->config, "injection", "orthoinj");
  BF(p, "", "dt_bias", h);
  BF(p, "", "log_a", h);
  BF(p, "", "projection.weight", h, h);
}

static void drafter(part *p, uint64_t target_h, uint64_t target_vocab) {
  json_t *c = p->config;
  expect_text(p, c, "model_type", "qwen3");
  expect_text(p, c, "dtype", "bfloat16");
  expect_text(p, c, "markov_head_type", "vanilla");
  expect_bool(p, c, "enable_confidence_head", true);
  expect_bool(p, c, "confidence_head_with_markov", true);
  expect_bool(p, c, "tie_word_embeddings", false);
  expect_bool(p, c, "attention_bias", false);
  uint64_t h = dim(p, c, "hidden_size"), vocab = dim(p, c, "vocab_size");
  uint64_t rank = dim(p, c, "markov_rank"), layers = dim(p, c, "num_target_layers");
  json_t *taps = json_object_get(c, "target_layer_ids");
  size_t n = json_array_size(taps);
  if (!n || n > layers || vocab != target_vocab)
    die(p->name, "unsupported DSpark vocabulary or taps");
  for (size_t i = 0; i < n; ++i) {
    json_t *j = json_array_get(taps, i);
    if (!json_is_integer(j) || json_integer_value(j) < 0 || (uint64_t)json_integer_value(j) >= layers)
      die(p->name, "invalid DSpark target_layer_ids");
  }
  BF(p, "", "embed_tokens.weight", vocab, h);
  BF(p, "", "lm_head.weight", vocab, h);
  BF(p, "", "fc.weight", h, n * target_h);
  BF(p, "", "hidden_norm.weight", h);
  BF(p, "", "norm.weight", h);
  BF(p, "", "markov_head.markov_w1.weight", vocab, rank);
  BF(p, "", "markov_head.markov_w2.weight", vocab, rank);
  BF(p, "", "confidence_head.proj.bias", 1);
  BF(p, "", "confidence_head.proj.weight", 1, h + rank);
  tower(p, c, "", false, false, true);
}

static void dit(part *p, uint64_t latent) {
  json_t *cfg = json_object_get(p->config, "tower");
  json_t *text = json_object_get(p->config, "text_tower");
  uint64_t h = dim(p, cfg, "hidden_size"), th = dim(p, text, "hidden_size");
  uint64_t vocab = dim(p, text, "vocab_size"), patch = dim(p, p->config, "patch_size");
  expect_text(p, text, "dtype", "bfloat16");
  expect_bool(p, text, "attn_output_gate", true);
  expect_bool(p, text, "attention_bias", false);
  // Export constants not exposed in config: silence rows, music embeddings,
  // position marks and sinusoidal timestep input width.
  F32(p, "", "silence_latents", 1, 10000, latent);
  BF(p, "", "prompt_null_emb", 1, th);
  BF(p, "", "lyrics_null_emb", 1, th);
  BF(p, "prompt_encoder.", "embed_tokens.weight", vocab, th);
  BF(p, "prompt_encoder.", "norm.weight", th);
  BF(p, "lyrics_encoder.", "embed_tokens.weight", vocab, th);
  BF(p, "lyrics_encoder.", "norm.weight", th);
  const char *pre = "model.";
  BF(p, pre, "embeddings.ace_music_token_embed.weight", ACE_MUSIC_CODES, 512);
  BF(p, pre, "embeddings.ace_music_token_proj.weight", h, patch * 512);
  BF(p, pre, "embeddings.mask_embed.weight", 2, h);
  BF(p, pre, "embeddings.time_embed.weight", 4096, h);
  BF(p, pre, "t_embed.mlp.0.weight", h, 256);
  BF(p, pre, "t_embed.mlp.0.bias", h);
  BF(p, pre, "t_embed.mlp.2.weight", h, h);
  BF(p, pre, "t_embed.mlp.2.bias", h);
  BF(p, pre, "prompt_proj.weight", h, th);
  BF(p, pre, "prompt_proj.bias", h);
  BF(p, pre, "lyric_proj.weight", h, th);
  BF(p, pre, "lyric_proj.bias", h);
  BF(p, pre, "vocal_ref_encoder.null_token", 1, 1, h);
  BF(p, pre, "src_proj.weight", h, latent);
  BF(p, pre, "src_proj.bias", h);
  BF(p, pre, "target_proj.weight", h, latent);
  BF(p, pre, "target_proj.bias", h);
  BF(p, pre, "proj_in.weight", h, 4 * h, patch);
  BF(p, pre, "proj_in.bias", h);
  BF(p, pre, "proj_out.weight", h, h, patch);
  BF(p, pre, "proj_out.bias", h);
  BF(p, pre, "final_norm.weight", h);
  BF(p, pre, "flow_head.weight", latent, h);
  BF(p, pre, "flow_head.bias", latent);
  tower(p, text, "prompt_encoder.transformer.", true, false, false);
  tower(p, text, "lyrics_encoder.transformer.", true, false, false);
  tower(p, cfg, "model.transformer.", true, true, false);
}

static void decoder_block(part *p, const char *pre, uint64_t snake, uint64_t in, uint64_t out,
                          uint64_t kt, uint64_t kf) {
  F32(p, pre, "act.alpha", snake);
  F32(p, pre, "act.inverse_beta", snake);
  F32(p, pre, "conv1.weight", out, 3, 3, in);
  F32(p, pre, "conv1.bias", out);
  F32(p, pre, "projection.weight", out, in);
  F32(p, pre, "projection.bias", out);
  F32(p, pre, "transposed_conv.weight", out, kt, kf, out);
  F32(p, pre, "transposed_conv.bias", out);
}

static void decoder(part *p, uint64_t latent) {
  uint64_t w = dim(p, p->config, "width"), wide = w * 64;
  if (dim(p, p->config, "samples_per_latent") != ACE_SAMPLES_PER_FRAME ||
      dim(p, p->config, "fft_size") != 4096 || dim(p, p->config, "hop_size") != ACE_CODEC_TAIL)
    die(p->name, "unsupported codec sample coordinates");
  const char *pre = "bottleneck_block.";
  F32(p, pre, "act.alpha", latent);
  F32(p, pre, "act.inverse_beta", latent);
  F32(p, pre, "act2.alpha", wide);
  F32(p, pre, "act2.inverse_beta", wide);
  F32(p, pre, "conv1.weight", wide, latent);
  F32(p, pre, "conv1.bias", wide);
  F32(p, pre, "conv2.weight", wide, wide);
  F32(p, pre, "conv2.bias", wide);
  F32(p, pre, "shortcut.weight", wide, latent);
  F32(p, pre, "shortcut.bias", wide);
  decoder_block(p, "pre_split_block.", 8, 8 * w, 16 * w, 3, 3);
  static const unsigned factors[] = {8, 4, 4, 4, 2, 2, 1};
  static const unsigned snakes[] = {8, 16, 32, 64, 128, 512, 1024};
  uint64_t in = 8 * w;
  for (size_t i = 0; i < sizeof factors / sizeof *factors; ++i) {
    char prefix[32];
    snprintf(prefix, sizeof prefix, "decoder_stream.%zu.", i);
    uint64_t out = w * factors[i];
    decoder_block(p, prefix, snakes[i], in, out, i < 2 ? 4 : 3, i == 4 ? 8 : 4);
    in = out;
  }
  F32(p, "", "output_conv.weight", 2, 7, 7, w);
  F32(p, "", "output_conv.bias", 2);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: ace_manifest_cli ACE_MODEL_DIRECTORY\n");
    return 2;
  }
  int root = open(argv[1], O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (root < 0)
    die(argv[1], "%s", strerror(errno));
  enum { LM, LOOP, DRAFT, DIT, DEC, PARTS };
  part p[PARTS] = {
    [LM] = {.name = "lm", .file = "model.safetensors"},
    [LOOP] = {.name = "lm/loop", .file = "weights.safetensors"},
    [DRAFT] = {.name = "drafter", .file = "model.safetensors"},
    [DIT] = {.name = "dit", .file = "weights.safetensors"},
    [DEC] = {.name = "decoder", .file = "weights.safetensors"},
  };
  json_t *overview = read_json(root, "config.json", NULL);
  expect_text(&p[LM], overview, "model", "ace-music-v1-flash");
  json_t *components = json_object_get(overview, "components");
  json_t *lm_overview = json_object_get(components, "lm");
  expect_text(&p[LM], lm_overview, "precision", "bf16");
  for (size_t i = 0; i < PARTS; ++i) {
    if (i != LOOP && !json_is_object(json_object_get(components, p[i].name)))
      die("config.json", "missing component %s", p[i].name);
    char path[64];
    snprintf(path, sizeof path, "%s/config.json", p[i].name);
    p[i].config = read_json(root, path, NULL);
  }
  json_t *text = json_object_get(p[LM].config, "text_config");
  uint64_t h = dim(&p[LM], text, "hidden_size"), vocab = dim(&p[LM], text, "vocab_size");
  uint64_t layers = dim(&p[LM], text, "num_hidden_layers"), latent = dim(&p[DEC], p[DEC].config, "latent_channels");
  for (size_t i = 0; i < PARTS; ++i) {
    start_part(&p[i], root);
    switch (i) {
      case LM: lm(&p[i], text, h, vocab); break;
      case LOOP: loop(&p[i], h, layers, lm_overview); break;
      case DRAFT: drafter(&p[i], h, vocab); break;
      case DIT: dit(&p[i], latent); break;
      case DEC: decoder(&p[i], latent); break;
    }
    finish_part(&p[i]);
    if (i != LM)
      json_decref(p[i].config);
  }
  json_decref(p[LM].config);
  json_decref(overview);
  close(root);
  puts("{");
  for (size_t i = 0; i < PARTS; ++i)
    printf("  \"%s\": {\"tensors\": %zu, \"payload_bytes\": %" PRIu64 "}%s\n",
           p[i].name, p[i].count, p[i].payload, i + 1 == PARTS ? "" : ",");
  puts("}");
  return 0;
}
