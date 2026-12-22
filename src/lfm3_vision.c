// LFM3-VL image tower and projector: gated 3 x 3 depthwise convolutions and
// full attention over 16-pixel patches with a 2D rotary embedding, then a
// 2 x 2 merge and a two-layer MLP into the text width. See docs/lfm3.md.
#include "vision_input.h"
#include "vision_metal.h"
#include "vision_tower.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { MERGE = 4, KERNEL = 9 };
static const float k_eps = 1e-5f, k_projector_eps = 1e-6f, k_theta = 1e6f;

static const char *prefix(const qd_checkpoint *ck) {
  return qv_tower_find(ck, "vision_tower.patchifier.weight") ? "" : "model.";
}

// A layer is a convolution exactly when it has a spatial kernel.
static int is_conv(const qd_checkpoint *ck, int layer) {
  char name[160];
  snprintf(name, sizeof name, "%svision_tower.layers.%d.conv.spatial_conv.weight", prefix(ck),
           layer);
  return qv_tower_find(ck, name) != NULL;
}

static int load(qv_tower *t, int layer, const char *name, uint32_t rank, int rows, int cols,
                int depth, float *dst) {
  char full[192];
  if (layer < 0)
    snprintf(full, sizeof full, "%s%s", prefix(t->ck), name);
  else
    snprintf(full, sizeof full, "%svision_tower.layers.%d.%s", prefix(t->ck), layer, name);
  return qv_tower_load(t, full, rank, (uint64_t)rows, (uint64_t)cols, (uint64_t)depth, dst);
}

// [D, 3, 3, 1] in MLX exports and [D, 1, 3, 3] in the original: the same bytes.
static int load_kernel(qv_tower *t, int layer, int D, float *dst) {
  char name[160];
  snprintf(name, sizeof name, "%svision_tower.layers.%d.conv.spatial_conv.weight", prefix(t->ck),
           layer);
  const qd_tensor *q = qv_tower_find(t->ck, name);
  int cols = q && q->columns == 1 ? 1 : 3;
  return load(t, layer, "conv.spatial_conv.weight", 4, D, cols, KERNEL / cols, dst);
}

int qv_lfm3_weights(const qv_connector *c, const qd_checkpoint *ck) {
  char error[192];
  qv_tower t = {.ck = ck, .family = "LFM3", .error = error, .error_size = sizeof error};
  int D = c->width, F = c->ff, H = c->head, KV = c->kv_heads * H, P = MERGE * D;
#define V(layer, name, n) load(&t, layer, name, 1, n, 0, 0, NULL)
#define M(layer, name, n, k) load(&t, layer, name, 2, n, k, 0, NULL)
  if (M(-1, "vision_tower.patchifier.weight", D, QV_PATCH) ||
      V(-1, "vision_tower.embedding_norm.weight", D) ||
      V(-1, "multi_modal_projector.layer_norm.weight", D) ||
      V(-1, "multi_modal_projector.layer_norm.bias", D) ||
      M(-1, "multi_modal_projector.linear_1.weight", P, P) ||
      V(-1, "multi_modal_projector.linear_1.bias", P) ||
      M(-1, "multi_modal_projector.linear_2.weight", c->out, P) ||
      V(-1, "multi_modal_projector.linear_2.bias", c->out))
    return 0;
  for (int i = 0; i < c->depth; ++i) {
    if (V(i, "operator_norm.weight", D) || V(i, "ffn_norm.weight", D) ||
        M(i, "feed_forward.w1.weight", F, D) || M(i, "feed_forward.w3.weight", F, D) ||
        M(i, "feed_forward.w2.weight", D, F))
      return 0;
    if (is_conv(ck, i) != ((c->conv_layers >> i) & 1u))
      return 0;
    if (is_conv(ck, i)
            ? M(i, "conv.in_proj.weight", 3 * D, D) || M(i, "conv.out_proj.weight", D, D) ||
                  load_kernel(&t, i, D, NULL)
            : M(i, "self_attn.q_proj.weight", D, D) || M(i, "self_attn.k_proj.weight", KV, D) ||
                  M(i, "self_attn.v_proj.weight", KV, D) ||
                  M(i, "self_attn.out_proj.weight", D, D) ||
                  V(i, "self_attn.q_layernorm.weight", H) ||
                  V(i, "self_attn.k_layernorm.weight", H))
      return 0;
  }
#undef V
#undef M
  return 1;
}

static int project(qv_tower *t, int layer, const char *name, int n, int in, int out,
                   const float *x, float *y) {
  return load(t, layer, name, 2, out, in, 0, t->weight) ||
         qv_tower_matmul(t, x, t->weight, y, n, in, out);
}

static int norm(qv_tower *t, int layer, const char *name, int n, int dim, const float *x,
                float *y) {
  if (load(t, layer, name, 1, dim, 0, 0, t->vec))
    return -1;
  qv_rms_norm(x, t->vec, y, n, dim, k_eps);
  return 0;
}

// Row and column of patch i: the patches of each 2 x 2 merge are adjacent.
static int patch_row(int i, int w) { return i / 4 / (w / 2) * 2 + i / 2 % 2; }
static int patch_column(int i, int w) { return i / 4 % (w / 2) * 2 + i % 2; }

static void parallel(int n, void (^body)(int first, int last)) {
  const int tile = 128;
  dispatch_apply((size_t)((n + tile - 1) / tile), DISPATCH_APPLY_AUTO, ^(size_t index) {
    int first = (int)index * tile;
    body(first, n - first < tile ? n : first + tile);
  });
}

// Channels j and j + head / 2 turn by the row for the first half of j and by
// the column for the rest. table holds [n, head] cosines, then sines.
static void rotate(float *x, int n, int heads, int head, const float *table) {
  int half = head / 2;
  parallel(n, ^(int first, int last) {
    for (int i = first; i < last; ++i)
      for (int h = 0; h < heads; ++h) {
        float *v = x + ((size_t)i * heads + h) * head;
        const float *c = table + (size_t)i * head, *s = c + half;
        for (int j = 0; j < half; ++j) {
          float a = v[j], b = v[j + half];
          v[j] = a * c[j] - b * s[j];
          v[j + half] = b * c[j] + a * s[j];
        }
      }
  });
}

// y = c * conv3x3(b * v) with b, c, v the thirds of each row of wide. slot
// maps a grid position to its patch.
static void convolve(float *wide, const float *kernel, const int *slot, int h, int w, int D,
                     float *y) {
  int n = h * w;
  parallel(n, ^(int first, int last) {
    for (int i = first; i < last; ++i) {
      float *r = wide + (size_t)i * 3 * D;
      vDSP_vmul(r, 1, r + 2 * D, 1, r, 1, (vDSP_Length)D);
    }
  });
  parallel(n, ^(int first, int last) {
    for (int at = first; at < last; ++at) {
      int row = at / w, column = at % w, i = slot[at];
      float *out = y + (size_t)i * D;
      memset(out, 0, (size_t)D * sizeof *out);
      for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
          if (row + a < 0 || row + a >= h || column + b < 0 || column + b >= w)
            continue;
          const float *in = wide + (size_t)slot[(row + a) * w + column + b] * 3 * D;
          const float *k = kernel + (a + 1) * 3 + b + 1;
          for (int d = 0; d < D; ++d)
            out[d] += in[d] * k[(size_t)d * KERNEL];
        }
      vDSP_vmul(out, 1, wide + (size_t)i * 3 * D + D, 1, out, 1, (vDSP_Length)D);
    }
  });
}

static void silu_gate(float *gate, const float *up, int n, int F) {
  parallel(n, ^(int first, int last) {
    for (size_t i = (size_t)first * F; i < (size_t)last * F; ++i)
      gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
  });
}

int qv_lfm3_encode(const qv_connector *cfg, const qd_checkpoint *ck, qv_image *im,
                   const uint8_t *rgba, int metal, char *error, size_t size) {
  if (!im->height || !im->width || im->height > 128 || im->width > 128 ||
      im->height * im->width > QV_GROUPS) {
    snprintf(error, size, "invalid image patch grid");
    return -1;
  }
  int D = cfg->width, F = cfg->ff, H = cfg->head, heads = D / H, kv = cfg->kv_heads;
  int P = MERGE * D, OUT = cfg->out, m = (int)(im->height * im->width), n = MERGE * m;
  int h = (int)im->height * 2, w = (int)im->width * 2, rc = -1;
  int wide = 3 * D > F ? 3 * D : F;
  void *gpu = metal ? qv_gpu_open() : NULL;
  size_t largest = (size_t)P * (P > OUT ? P : OUT);
  if (largest < (size_t)wide * D)
    largest = (size_t)wide * D;
  qv_tower t = {.ck = ck, .family = "LFM3", .gpu = gpu, .error = error, .error_size = size,
                .weight = qv_alloc(gpu, largest * sizeof(float)),
                .vec = malloc((size_t)(P > OUT ? P : OUT) * sizeof(float))};
  float *x = qv_alloc(gpu, (size_t)n * D * 4), *y = qv_alloc(gpu, (size_t)n * D * 4);
  float *q = qv_alloc(gpu, (size_t)n * D * 4), *k = qv_alloc(gpu, (size_t)n * D * 4);
  float *a = qv_alloc(gpu, (size_t)n * wide * 4), *b = qv_alloc(gpu, (size_t)n * F * 4);
  float *out = qv_alloc(gpu, (size_t)m * OUT * 4);
  float *table = malloc((size_t)n * H * sizeof *table);
  float *scores = malloc((size_t)QV_ATTN_WORKERS * QV_ATTN_TILE * n * sizeof *scores);
  int *slot = malloc((size_t)n * sizeof *slot);
  im->features = malloc((size_t)m * OUT * sizeof *im->features);
  if (!t.weight || !t.vec || !x || !y || !q || !k || !a || !b || !out || !table || !scores ||
      !slot || !im->features) {
    snprintf(error, size, "cannot allocate vision buffers");
    goto done;
  }
  for (int i = 0; i < n; ++i) {
    int row = patch_row(i, w), column = patch_column(i, w), quarter = H / 4;
    slot[row * w + column] = i;
    qv_patch_row(a + (size_t)i * QV_PATCH, rgba + (size_t)(16 * row * 16 * w + 16 * column) * 4,
                 16 * w, 1);
    for (int j = 0; j < H / 2; ++j) {
      float angle = (float)(j < quarter ? row : column) *
                    powf(k_theta, -(float)(j % quarter) / (float)quarter);
      table[(size_t)i * H + j] = cosf(angle);
      table[(size_t)i * H + H / 2 + j] = sinf(angle);
    }
  }
  if (project(&t, -1, "vision_tower.patchifier.weight", n, QV_PATCH, D, a, y) ||
      norm(&t, -1, "vision_tower.embedding_norm.weight", n, D, y, x))
    goto done;
  for (int l = 0; l < cfg->depth; ++l) {
    if (norm(&t, l, "operator_norm.weight", n, D, x, y))
      goto done;
    if ((cfg->conv_layers >> l) & 1u) {
      if (project(&t, l, "conv.in_proj.weight", n, D, 3 * D, y, a) ||
          load_kernel(&t, l, D, t.weight))
        goto done;
      convolve(a, t.weight, slot, h, w, D, y);
      if (project(&t, l, "conv.out_proj.weight", n, D, D, y, q))
        goto done;
    } else {
      if (project(&t, l, "self_attn.q_proj.weight", n, D, D, y, q) ||
          project(&t, l, "self_attn.k_proj.weight", n, D, kv * H, y, k) ||
          project(&t, l, "self_attn.v_proj.weight", n, D, kv * H, y, b) ||
          norm(&t, l, "self_attn.q_layernorm.weight", n * heads, H, q, q) ||
          norm(&t, l, "self_attn.k_layernorm.weight", n * kv, H, k, k))
        goto done;
      rotate(q, n, heads, H, table);
      rotate(k, n, kv, H, table);
      qv_attention(q, k, b, n, H, heads, kv, 1.0f / sqrtf((float)H), scores, y);
      if (project(&t, l, "self_attn.out_proj.weight", n, D, D, y, q))
        goto done;
    }
    vDSP_vadd(x, 1, q, 1, x, 1, (vDSP_Length)((size_t)n * D));
    if (norm(&t, l, "ffn_norm.weight", n, D, x, y) ||
        project(&t, l, "feed_forward.w1.weight", n, D, F, y, a) ||
        project(&t, l, "feed_forward.w3.weight", n, D, F, y, b))
      goto done;
    silu_gate(a, b, n, F);
    if (project(&t, l, "feed_forward.w2.weight", n, F, D, a, q))
      goto done;
    vDSP_vadd(x, 1, q, 1, x, 1, (vDSP_Length)((size_t)n * D));
  }
  // The projector's LayerNorm runs per patch, before the merge.
  if (load(&t, -1, "multi_modal_projector.layer_norm.weight", 1, D, 0, 0, t.weight) ||
      load(&t, -1, "multi_modal_projector.layer_norm.bias", 1, D, 0, 0, t.vec))
    goto done;
  for (int i = 0; i < n; ++i) {
    float *r = x + (size_t)i * D, mean, square;
    vDSP_meanv(r, 1, &mean, (vDSP_Length)D);
    mean = -mean;
    vDSP_vsadd(r, 1, &mean, r, 1, (vDSP_Length)D);
    vDSP_measqv(r, 1, &square, (vDSP_Length)D);
    float inv = 1.0f / sqrtf(square + k_projector_eps);
    for (int d = 0; d < D; ++d)
      r[d] = r[d] * inv * t.weight[d] + t.vec[d];
  }
  if (project(&t, -1, "multi_modal_projector.linear_1.weight", m, P, P, x, y) ||
      load(&t, -1, "multi_modal_projector.linear_1.bias", 1, P, 0, 0, t.vec))
    goto done;
  for (int i = 0; i < m; ++i)
    for (int d = 0; d < P; ++d) {
      float *v = y + (size_t)i * P + d, z = *v + t.vec[d];
      *v = 0.5f * z * (1.0f + erff(z * 0.70710678f));
    }
  if (project(&t, -1, "multi_modal_projector.linear_2.weight", m, P, OUT, y, out) ||
      load(&t, -1, "multi_modal_projector.linear_2.bias", 1, OUT, 0, 0, t.vec))
    goto done;
  for (int i = 0; i < m; ++i)
    for (int d = 0; d < OUT; ++d) {
      float v = out[(size_t)i * OUT + d] + t.vec[d];
      if (!isfinite(v)) {
        snprintf(error, size, "nonfinite LFM3 vision feature");
        goto done;
      }
      im->features[(size_t)i * OUT + d] = qv_f32_to_bf16(v);
    }
  rc = 0;
done:
  if (gpu) {
    qv_gpu_close(gpu);
  } else {
    free(t.weight), free(x), free(y), free(q), free(k), free(a), free(b), free(out);
  }
  free(t.vec), free(table), free(scores), free(slot);
  if (rc) {
    free(im->features);
    im->features = NULL;
  }
  return rc;
}
