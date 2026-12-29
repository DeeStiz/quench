// Inkling-2-Loop configuration and visit-schedule loader. See inkling2_config.h.
#include "inkling2_config.h"
#include "gguf_model.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

int ink_config_load(ink_config *c, const char *directory, uint32_t chunk,
                    char *error, size_t error_size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  json_t *tc = root ? json_object_get(root, "text_config") : NULL;
  if (!json_is_object(tc)) {
    json_decref(root);
    return fail(error, error_size, "missing text_config in %s", path);
  }
  c->hidden = (uint32_t)json_integer_value(json_object_get(tc, "hidden_size"));
  c->layers = (uint32_t)json_integer_value(json_object_get(tc, "num_hidden_layers"));
  c->vocab_size = (uint32_t)json_integer_value(json_object_get(tc, "vocab_size"));
  json_t *uv = json_object_get(tc, "unpadded_vocab_size");
  c->unpadded_vocab = uv ? (uint32_t)json_integer_value(uv) : c->vocab_size;
  c->n_heads = (uint32_t)json_integer_value(json_object_get(tc, "num_attention_heads"));
  c->n_kv = (uint32_t)json_integer_value(json_object_get(tc, "num_key_value_heads"));
  c->head_dim = (uint32_t)json_integer_value(json_object_get(tc, "head_dim"));
  c->d_rel = (uint32_t)json_integer_value(json_object_get(tc, "d_rel"));
  c->rel_extent = (uint32_t)json_integer_value(json_object_get(tc, "rel_extent"));
  c->window = (uint32_t)json_integer_value(json_object_get(tc, "sliding_window_size"));
  // Ring buffer must hold the entire live sliding window PLUS every new row
  // written in a single prefill chunk (or R<=8 speculative verify block) so
  // ink_prepare_heads_append never overwrites live keys before attention reads
  // them or collides modulo ring_cap within a chunk.
  uint32_t ring_pad = chunk > INK_RING_PAD ? chunk : INK_RING_PAD;
  c->ring_cap = c->window + ring_pad;
  c->n_experts = (uint32_t)json_integer_value(json_object_get(tc, "n_routed_experts"));
  c->top_k = (uint32_t)json_integer_value(json_object_get(tc, "num_experts_per_tok"));
  c->inter_size = (uint32_t)json_integer_value(json_object_get(tc, "intermediate_size"));
  c->attn_res_block =
      (uint32_t)json_integer_value(json_object_get(tc, "n_layers_per_attn_res_block"));
  c->log_floor = (uint32_t)json_integer_value(json_object_get(tc, "log_scaling_n_floor"));
  c->eps = (float)json_number_value(json_object_get(tc, "rms_norm_eps"));
  c->qk_clip = (float)json_number_value(json_object_get(tc, "qk_l2_clip_threshold"));
  c->rel_clip = (float)json_number_value(json_object_get(tc, "rel_l2_clip_threshold"));
  c->route_scale = (float)json_number_value(json_object_get(tc, "route_scale"));
  c->logit_cap = (float)json_number_value(json_object_get(tc, "final_logit_softcapping"));
  // The kernels have these in their code.
  static const struct {
    const char *name;
    double value;
  } fixed[] = {{"mlp_gate_softcap", 4}, {"mlp_up_softcap", 25}, {"sconv_kernel_size", 4}};
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i) {
    const json_t *v = json_object_get(tc, fixed[i].name);
    if (json_is_number(v) && json_number_value(v) != fixed[i].value) {
      double got = json_number_value(v);
      json_decref(root);
      return fail(error, error_size, "unsupported Inkling2 %s: %g", fixed[i].name, got);
    }
  }

  json_t *lc = json_object_get(tc, "loop_config");
  if (json_is_object(lc)) {
    c->core_start = (uint32_t)json_integer_value(json_object_get(lc, "core_start"));
    c->core_end = (uint32_t)json_integer_value(json_object_get(lc, "core_end"));
    c->num_passes = (uint32_t)json_integer_value(json_object_get(lc, "num_passes"));
    c->gate_rank = (uint32_t)json_integer_value(json_object_get(lc, "gate_rank"));
  } else {
    c->core_start = c->core_end = c->layers;
    c->num_passes = 1;
    c->gate_rank = 64;
  }

  if (c->layers == 0 || c->layers > INK_MAX_LAYERS || c->hidden != 2304 ||
      c->n_heads != 24 || c->n_kv != 8 || c->head_dim != 128 || c->d_rel != 16 ||
      c->n_experts != 128 || c->top_k != 8) {
    json_decref(root);
    return fail(error, error_size, "unsupported Inkling2 dimensions");
  }
  // The core lies within the layers and its passes fit the visit schedule, so
  // the loops that build the schedule below need no checks of their own.
  if (c->core_start > c->core_end || c->core_end > c->layers || c->num_passes > INK_MAX_VISITS ||
      c->layers + (c->core_end - c->core_start) * c->num_passes >
          INK_MAX_VISITS + (c->core_end - c->core_start)) {
    json_decref(root);
    return fail(error, error_size, "unsupported Inkling2 loop: layers %u to %u of %u, %u passes",
                c->core_start, c->core_end, c->layers, c->num_passes);
  }

  // Mark sliding layers from local_layer_ids (default: (i+1)%6 != 0).
  json_t *local_ids = json_object_get(tc, "local_layer_ids");
  if (json_is_array(local_ids)) {
    for (size_t i = 0; i < json_array_size(local_ids); ++i) {
      uint32_t lid = (uint32_t)json_integer_value(json_array_get(local_ids, i));
      if (lid < c->layers)
        c->layer_is_sliding[lid] = 1;
    }
  } else {
    for (uint32_t i = 0; i < c->layers; ++i)
      c->layer_is_sliding[i] = (uint8_t)((i + 1) % 6 != 0);
  }
  json_decref(root);

  for (uint32_t i = 0; i < c->layers; ++i) {
    c->layer_is_loop[i] = (uint8_t)(i >= c->core_start && i < c->core_end);
    c->layer_is_boundary[i] = (uint8_t)(c->attn_res_block && i % c->attn_res_block == 0);
  }

  // Build visit schedule: [0..core_start-1], [core_start..core_end-1] x num_passes,
  // [core_end..layers-1].
  uint32_t v = 0;
  for (uint32_t l = 0; l < c->core_start; ++l)
    c->visit_phys[v] = l, c->visit_pass[v++] = 0;
  for (uint32_t p = 0; p < c->num_passes; ++p)
    for (uint32_t l = c->core_start; l < c->core_end; ++l)
      c->visit_phys[v] = l, c->visit_pass[v++] = p;
  for (uint32_t l = c->core_end; l < c->layers; ++l)
    c->visit_phys[v] = l, c->visit_pass[v++] = 0;
  c->num_visits = v;
  return 0;
}
