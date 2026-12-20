// Qwen3.5 forward graph (src/qwen35_forward.h).
#include "qwen35_forward.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static uint32_t scratch_alloc(q35_forward *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

// ---- Graph -----------------------------------------------------------------

// The loop visit (0-based) whose first layer is logical layer v, or -1.
static int core_entry(const q35_forward *f, uint32_t v) {
  if (f->loop.loopres)
    return -1;
  for (uint32_t d = 0; f->loop.present && d < f->loop.depth; ++d)
    if (q35_core_entry(&f->loop, d) == v)
      return (int)d;
  return -1;
}

static uint32_t mixer_linear(q35_forward *f, q35_graph *g, uint32_t hn,
                             const q35_layer *L, const q35_state *S,
                             uint32_t rows) {
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, cd = q35_conv_dim(c), vd = q35_value_dim(c);
  uint32_t Hv = c->v_heads;
  uint32_t qkv = scratch_alloc(f, (uint64_t)rows * cd * 2);
  uint32_t z = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t a = scratch_alloc(f, (uint64_t)rows * Hv * 2);
  uint32_t b = scratch_alloc(f, (uint64_t)rows * Hv * 2);
  uint32_t conv = scratch_alloc(f, (uint64_t)rows * cd * 2);
  uint32_t y = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t gn = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t r = scratch_alloc(f, (uint64_t)rows * H * 2);
  q35_matrix_project(g, hn, L->qkv, qkv, H, cd, rows, 0, cd, 0);
  q35_matrix_project(g, hn, L->z, z, H, vd, rows, 0, vd, 0);
  q35_matrix_project(g, hn, L->a, a, H, Hv, rows, 0, Hv, 0);
  q35_matrix_project(g, hn, L->b, b, H, Hv, rows, 0, Hv, 0);
  q35_op_conv_silu(g, qkv, L->conv_w, S->conv, conv, rows, cd, c->conv_kernel,
                   cd);
  // mlx_lm normalize_qk uses eps 1e-6 regardless of rms_norm_eps.
  q35_op_gdn_recur(g, conv, a, b, L->a_log, L->dt_bias, S->rec, y, rows,
                   c->k_heads, Hv, c->k_dim, c->v_dim, cd, 1e-6f);
  q35_op_gated_rmsnorm(g, y, z, L->gnorm, gn, c->v_dim, c->eps, Hv, vd, rows);
  q35_matrix_project(g, gn, L->out, r, vd, H, rows, 0, H, 0);
  return r;
}

static uint32_t mixer_attention(q35_forward *f, q35_graph *g, uint32_t hn,
                                const q35_layer *L, const q35_state *S,
                                uint32_t start, uint32_t rows) {
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, D = c->head_dim, nh = c->n_heads, nkv = c->n_kv;
  uint32_t Q = nh * D, KV = nkv * D, cap = f->capacity;
  uint32_t qp = scratch_alloc(f, (uint64_t)rows * 2 * Q * 2);
  uint32_t k = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t v = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t qn = scratch_alloc(f, (uint64_t)rows * Q * 2);
  uint32_t kn = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t att = scratch_alloc(f, (uint64_t)rows * Q * 2);
  uint32_t ga = scratch_alloc(f, (uint64_t)rows * Q * 2);
  uint32_t r = scratch_alloc(f, (uint64_t)rows * H * 2);
  q35_matrix_project(g, hn, L->q, qp, H, 2 * Q, rows, 0, 2 * Q, 0);
  q35_matrix_project(g, hn, L->k, k, H, KV, rows, 0, KV, 0);
  q35_matrix_project(g, hn, L->v, v, H, KV, rows, 0, KV, 0);
  q35_op_rmsnorm(g, qp, L->q_norm, qn, D, c->eps, f->norm_flags, rows * nh, nh,
                 2 * Q, 2 * D, Q, D);
  q35_op_rmsnorm(g, k, L->k_norm, kn, D, c->eps, f->norm_flags, rows * nkv, nkv,
                 KV, D, KV, D);
  if (f->vision) {
    q35_op_mrope(g, qn, nh, D, Q, f->image_positions, c->rope_theta, rows);
    q35_op_mrope(g, kn, nkv, D, KV, f->image_positions, c->rope_theta, rows);
  } else {
    q35_op_rope(g, qn, nh, D, Q, c->rot_dims, start, c->rope_theta, rows);
    q35_op_rope(g, kn, nkv, D, KV, c->rot_dims, start, c->rope_theta, rows);
  }
  q35_op_kv_append(g, kn, v, S->k_cache, S->v_cache, start, cap, nkv, D, rows);
  q35_op_attention(g, qn, S->k_cache, S->v_cache, att, start, rows, cap, nh,
                   nkv, D, (float)pow((double)D, -0.5), 0);
  q35_op_gate_mul(g, att, qp, ga, Q, D, 2 * Q, 2 * D, D, rows);
  q35_matrix_project(g, ga, L->o, r, Q, H, rows, 0, H, 0);
  return r;
}

static int tap_index(const q35_forward *f, uint32_t v) {
  for (uint32_t i = 0; i < f->tap_count; ++i)
    if (f->taps[i] == v)
      return (int)i;
  return -1;
}

int q35_forward_build(q35_forward *f, uint32_t start, uint32_t rows, int logits,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  f->error[0] = 0;
  q35_graph g = {.ops = ops, .max = max_ops, .error = f->error,
                 .error_size = sizeof f->error};
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, I = c->inter, nf = f->norm_flags;
  float eps = c->eps;

  qd_scratch_reset(&f->scratch);
  uint32_t xa = scratch_alloc(f, (uint64_t)rows * H * 2);
  uint32_t xb = scratch_alloc(f, (uint64_t)rows * H * 2);
  uint32_t hn = scratch_alloc(f, (uint64_t)rows * H * 2);
  uint32_t write = 0;
  q35_route_work route = {0};
  if (f->loop.loopres) {
    route.bank = scratch_alloc(f, (uint64_t)rows * 17 * H * 2);
    route.inv = scratch_alloc(f, (uint64_t)rows * 17 * 4);
    route.low = scratch_alloc(f, (uint64_t)rows * 128 * 4);
    route.query = scratch_alloc(f, (uint64_t)rows * H * 4);
  } else if (f->loop.present) {
    write = scratch_alloc(f, (uint64_t)rows * H * 2);
  }
  qd_scratch_save(&f->scratch);
  if (f->vision && f->overlay(f, xa, start, rows))
    return -1;
  q35_matrix_embed(&g, f->io_ids, f->embed, xa, H, rows);
  uint32_t x = xa;
  int normed = 0;
  for (uint32_t v = 0; v < f->visit_count && !g.failed && !f->error[0]; ++v) {
    qd_scratch_restore(&f->scratch);
    uint32_t l = f->visits[v];
    const q35_layer *L = &f->layer[l];
    const q35_state *S = &f->state[v];
    if (f->loop.loopres && v >= 16 && v <= 80 && v % 4 == 0) {
      q35_op_loopres(&g, &f->router, route, x, (v - 16) / 4, rows, eps);
      if (v >= 48)
        normed = 0; // routing replaced the residual before this layer
    }
    int d = core_entry(f, v);
    if (d >= 0) {
      uint32_t proj = f->dummy, nx = x == xa ? xb : xa;
      if (d == 0) {
        proj = scratch_alloc(f, (uint64_t)rows * H * 2);
        q35_matrix_project(&g, x, f->loop_proj, proj, H, H, rows, 0, H, 0);
      }
      q35_op_loop_boundary(&g, x, proj, write, f->loop_initial, f->loop_scale,
                           f->loop_decay, nx, H, d == 0, f->loop.ortho, start,
                           f->loop.eps, rows);
      x = nx;
      normed = 0;
    }
    if (!normed)
      q35_op_rmsnorm(&g, x, L->in_norm, hn, H, eps, nf, rows, 1, H, 0, H, 0);
    uint32_t r = c->kind[l] == 'L' ? mixer_linear(f, &g, hn, L, S, rows)
                                   : mixer_attention(f, &g, hn, L, S, start,
                                                     rows);
    uint32_t h = x == xa ? xb : xa;
    uint32_t hn2 = scratch_alloc(f, (uint64_t)rows * H * 2);
    q35_op_add_rmsnorm(&g, x, r, 0, L->post_norm, h, hn2, f->dummy, H, eps, nf,
                       rows);
    uint32_t gate = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t upb = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t act = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t down = scratch_alloc(f, (uint64_t)rows * H * 2);
    q35_matrix_project(&g, hn2, L->gate, gate, H, I, rows, 0, I, 0);
    q35_matrix_project(&g, hn2, L->up, upb, H, I, rows, 0, I, 0);
    q35_op_swiglu(&g, gate, upb, act, rows * I);
    q35_matrix_project(&g, act, L->down, down, I, H, rows, 0, H, 0);
    // Residual add fused with the next layer's input norm, unless the loop
    // boundary or the head comes next.
    int routed = f->loop.loopres && v + 1 >= 48 && v + 1 <= 80 && (v + 1) % 4 == 0;
    int fuse = v + 1 < f->visit_count && core_entry(f, v + 1) < 0 && !routed;
    uint32_t nx = h == xa ? xb : xa;
    q35_op_add_rmsnorm(&g, h, down, 0,
                       fuse ? f->layer[f->visits[v + 1]].in_norm : 0, nx,
                       fuse ? hn : 0, f->dummy, H, eps, nf, rows);
    x = nx;
    normed = fuse;
    int t = tap_index(f, v);
    if (t >= 0)
      q35_op_copy(&g, x, f->tap_buf[t], rows * H, 0, 0);
  }
  if (logits && !g.failed && !f->error[0]) {
    qd_scratch_restore(&f->scratch);
    uint32_t last = scratch_alloc(f, (uint64_t)H * 2);
    uint32_t normed_last = scratch_alloc(f, (uint64_t)H * 2);
    q35_op_copy(&g, x, last, H, (rows - 1) * H, 0);
    q35_op_rmsnorm(&g, last, f->norm_f, normed_last, H, eps, nf, 1, 1, H, 0, H,
                   0);
    uint32_t V = c->vocab;
    if (f->allow_count) {
      for (uint32_t i = 0; i < f->allow_count; ++i) {
        const qd_id_range *a = &f->allow_ranges[i];
        q35_matrix_range(&g, normed_last, f->head, f->logits, H,
                            a->last - a->first + 1, 1, a->first, V, a->first);
      }
    } else {
      q35_matrix_linear(&g, normed_last, f->head, f->logits, H, V, 1);
    }
    q35_op_argmax(&g, f->logits, f->restricted ? f->allow : 0, f->pairs,
                  f->token, f->dummy, V, 0, 0, 0);
  }
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      fail(f->error, sizeof f->error, "cannot build the Qwen3.5 graph");
    return -1;
  }
  *out_count = g.count;
  return 0;
}

int q35_forward_prime(q35_forward *f, uint32_t chunk, qd_op *ops, uint32_t max_ops) {
  uint32_t count, rows = chunk < f->capacity ? chunk : f->capacity;
  return q35_forward_build(f, 0, rows, 1, ops, max_ops, &count);
}
