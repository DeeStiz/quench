// Qwen3-TTS talker and code predictor (docs/qwen3-tts.md, stage b).
// Every kernel reads weights from one buffer bound in place from the mapped
// model file (buffer 0, BF16), activations, caches and logits from one float
// scratch buffer (buffer 1) and codes, uniforms and masks from one integer
// buffer (buffer 2); offsets are elements, passed in the argument block
// (buffer 3), so one encoder binds the buffers once per frame.
#include <metal_stdlib>
using namespace metal;

#define BUFFERS                                                                \
  device const bfloat *W [[buffer(0)]], device float *S [[buffer(1)]],         \
      device uint *I [[buffer(2)]]

// ---- Matrix-vector products ------------------------------------------------
//
// One SIMD group per output row; each reads the weight row once and dots it
// with up to T input rows. The rows of one dispatch can come from up to three
// weight matrices (fused Q/K/V). Options: RMS-normalise the input with a
// weight first (the scale is accumulated in the same pass), add a bias, add
// into the output (residual), or compute silu(x.G) * (x.U) (gate and up).
enum { MV_NORM = 1, MV_ADD = 2, MV_BIAS = 4, MV_SWIGLU = 8 };
struct mv_args {
  uint K, n, flags, rows0, rows1;
  uint w0, w1, w2, y0, y1, y2, ld0, ld1, ld2;
  uint x, ldx, nw, bias, up;
  float eps;
};

template <uint T>
inline void mv_impl(BUFFERS, constant mv_args &a, uint2 g) {
  uint r = g.x / 32, lane = g.x % 32, first = g.y * T;
  uint count = min(T, a.n - first);
  uint woff, yoff, ld, rr;
  if (r < a.rows0)
    woff = a.w0, yoff = a.y0, ld = a.ld0, rr = r;
  else if (r < a.rows1)
    woff = a.w1, yoff = a.y1, ld = a.ld1, rr = r - a.rows0;
  else
    woff = a.w2, yoff = a.y2, ld = a.ld2, rr = r - a.rows1;
  const bool norm = a.flags & MV_NORM, glu = a.flags & MV_SWIGLU;
  uint K4 = a.K / 4, ldx4 = a.ldx / 4;
  device const bfloat4 *w = (device const bfloat4 *)(W + woff) + rr * K4;
  device const bfloat4 *u = (device const bfloat4 *)(W + a.up) + rr * K4;
  device const bfloat4 *nw = (device const bfloat4 *)(W + a.nw);
  device const float4 *x = (device const float4 *)(S + a.x) + first * ldx4;
  float acc[T], acc2[T], ss[T];
  for (uint i = 0; i < T; ++i)
    acc[i] = 0, acc2[i] = 0, ss[i] = 0;
  for (uint k = lane; k < K4; k += 32) {
    float4 wv = float4(w[k]);
    float4 uv = glu ? float4(u[k]) : float4(0);
    float4 nv = norm ? float4(nw[k]) : float4(1);
    for (uint i = 0; i < T; ++i) {
      if (i < count) {
        float4 xv = x[i * ldx4 + k];
        ss[i] += dot(xv, xv);
        xv *= nv;
        acc[i] += dot(xv, wv);
        if (glu)
          acc2[i] += dot(xv, uv);
      }
    }
  }
  for (uint i = 0; i < T; ++i) {
    if (i >= count)
      break;
    float s = simd_sum(acc[i]);
    float scale = norm ? rsqrt(simd_sum(ss[i]) / float(a.K) + a.eps) : 1.f;
    s *= scale;
    if (glu) {
      float v = simd_sum(acc2[i]) * scale;
      s = s / (1.f + exp(-s)) * v;
    }
    if (a.flags & MV_BIAS)
      s += float(W[a.bias + rr]);
    if (!lane) {
      device float *y = S + yoff + (first + i) * ld + rr;
      *y = (a.flags & MV_ADD) ? *y + s : s;
    }
  }
}

kernel void mv1(BUFFERS, constant mv_args &a [[buffer(3)]],
                uint2 g [[thread_position_in_grid]]) {
  mv_impl<1>(W, S, I, a, g);
}
kernel void mv8(BUFFERS, constant mv_args &a [[buffer(3)]],
                uint2 g [[thread_position_in_grid]]) {
  mv_impl<8>(W, S, I, a, g);
}

// ---- Norms -----------------------------------------------------------------

struct norm_args {
  uint x, w, y, width;
  float eps;
};
// One SIMD group per row.
kernel void rmsnorm(BUFFERS, constant norm_args &a [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
  uint lane = g.x % 32;
  device const float *x = S + a.x + g.y * a.width;
  device float *y = S + a.y + g.y * a.width;
  float ss = 0;
  for (uint i = lane; i < a.width; i += 32)
    ss += x[i] * x[i];
  float scale = rsqrt(simd_sum(ss) / float(a.width) + a.eps);
  for (uint i = lane; i < a.width; i += 32)
    y[i] = x[i] * scale * float(W[a.w + i]);
}

// Per-head RMS norm, then rotary embedding (rotate_half pairs j and j+64,
// angles from a table built on the CPU in double). One SIMD group per head
// and row; query heads first, then the key heads already in the cache.
// head_dim is 128.
struct rope_args {
  uint q, k, qs, ks, heads, kv_heads, wq, wk, cos, sin, start;
  float eps;
};
kernel void qk_rope(BUFFERS, constant rope_args &a [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
  uint h = g.x / 32, lane = g.x % 32, row = g.y;
  bool is_q = h < a.heads;
  device float *x = is_q ? S + a.q + row * a.qs + h * 128
                         : S + a.k + row * a.ks + (h - a.heads) * 128;
  uint nw = is_q ? a.wq : a.wk;
  float v0 = x[lane], v1 = x[lane + 32], v2 = x[lane + 64], v3 = x[lane + 96];
  float scale = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / 128.f + a.eps);
  v0 *= scale * float(W[nw + lane]);
  v1 *= scale * float(W[nw + lane + 32]);
  v2 *= scale * float(W[nw + lane + 64]);
  v3 *= scale * float(W[nw + lane + 96]);
  uint t = (a.start + row) * 64;
  float c0 = S[a.cos + t + lane], s0 = S[a.sin + t + lane];
  float c1 = S[a.cos + t + lane + 32], s1 = S[a.sin + t + lane + 32];
  x[lane] = v0 * c0 - v2 * s0;
  x[lane + 64] = v2 * c0 + v0 * s0;
  x[lane + 32] = v1 * c1 - v3 * s1;
  x[lane + 96] = v3 * c1 + v1 * s1;
}

// ---- Attention -------------------------------------------------------------
//
// Causal grouped-query attention over the cache. One threadgroup of eight
// SIMD groups per (query head, row); each SIMD group runs an online softmax
// over every eighth position, then the eight partial results are merged.
struct attend_args {
  uint q, k, v, y, qs, ks, heads, kv_heads, start;
  float scale;
};
kernel void attend(BUFFERS, constant attend_args &a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float peaks[8], totals[8];
  threadgroup float4 partial[8][32];
  uint h = tg.x, row = tg.y, kvh = h / (a.heads / a.kv_heads);
  float4 q = ((device const float4 *)(S + a.q + row * a.qs + h * 128))[lane];
  device const float4 *K = (device const float4 *)(S + a.k + kvh * 128) + lane;
  device const float4 *V = (device const float4 *)(S + a.v + kvh * 128) + lane;
  uint ks4 = a.ks / 4, last = a.start + row;
  float peak = -INFINITY, total = 0;
  float4 acc = 0;
  for (uint t = sg; t <= last; t += 8) {
    float s = simd_sum(dot(q, K[t * ks4])) * a.scale;
    float next = max(peak, s), rescale = exp(peak - next), w = exp(s - next);
    acc = acc * rescale + w * V[t * ks4];
    total = total * rescale + w;
    peak = next;
  }
  partial[sg][lane] = acc;
  if (!lane)
    peaks[sg] = peak, totals[sg] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    float m = -INFINITY;
    for (uint i = 0; i < 8; ++i)
      m = max(m, peaks[i]);
    float4 out = 0;
    float sum = 0;
    for (uint i = 0; i < 8; ++i) {
      float f = totals[i] > 0 ? exp(peaks[i] - m) : 0.f;
      out += f * partial[i][tid];
      sum += f * totals[i];
    }
    ((device float4 *)(S + a.y + row * a.qs + h * 128))[tid] = out / sum;
  }
}

// ---- Embedding gathers -----------------------------------------------------
//
// dst[d] = add[d] + sum_i table_i[code(slot_i)][d]. Codes come from the
// integer buffer, so the gather follows the on-GPU selection directly.
struct embed_args {
  uint width, dst, add, count;
  uint table[32], slot[32];
};
kernel void embed(BUFFERS, constant embed_args &a [[buffer(3)]],
                  uint d [[thread_position_in_grid]]) {
  if (d >= a.width)
    return;
  float s = a.add != 0xffffffffu ? S[a.add + d] : 0.f;
  for (uint i = 0; i < a.count; ++i)
    s += float(W[a.table[i] + I[a.slot[i]] * a.width + d]);
  S[a.dst + d] = s;
}

// ---- Selection -------------------------------------------------------------
//
// One threadgroup of 1024 threads chooses one ID from V <= 4096 raw logits:
// repetition penalty (bit mask of earlier IDs), suppression of
// [suppress, V) except EOS, an EOS block, then argmax (lowest ID on ties) or
// temperature, exact top-k (ties broken by lower ID), softmax and an inverse
// CDF draw in ID order with an uploaded uniform. A forced ID overrides the
// result after the same work, so teacher-forced timing matches free running.
enum { SEL_GREEDY = 1, SEL_PENALTY = 2, SEL_SUPPRESS = 4, SEL_BLOCK_EOS = 8, SEL_FORCE = 16 };
struct select_args {
  uint logits, V, k, flags;
  float temperature, penalty;
  uint suppress, eos, uniform, force, out, seen;
};

inline uint order_key(float x) {
  uint u = as_type<uint>(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Threadgroup-wide sum of a uint; every thread gets the total.
inline uint group_sum(uint v, threadgroup uint *scratch, uint sg, uint lane) {
  v = simd_sum(v);
  if (!lane)
    scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint t = simd_sum(scratch[lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

kernel void select_code(BUFFERS, constant select_args &a [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint ucount[32], uid[32];
  threadgroup float fscan[32];
  threadgroup float inclusive[1024];
  threadgroup atomic_uint chosen;
  uint per = (a.V + 1023) / 1024, base = tid * per;
  float v[4];
  uint key[4];
  for (uint i = 0; i < 4; ++i) {
    uint j = base + i;
    key[i] = 0;
    v[i] = -INFINITY;
    if (i >= per || j >= a.V)
      continue;
    float x = S[a.logits + j];
    if ((a.flags & SEL_PENALTY) && (I[a.seen + j / 32] >> (j % 32) & 1))
      x = x < 0 ? x * a.penalty : x / a.penalty;
    if ((a.flags & SEL_SUPPRESS) && j >= a.suppress && j != a.eos)
      x = -INFINITY;
    if ((a.flags & SEL_BLOCK_EOS) && j == a.eos)
      x = -INFINITY;
    if (!(a.flags & SEL_GREEDY))
      x /= a.temperature;
    v[i] = x;
    key[i] = order_key(x);
  }
  // Best key and its lowest ID (also the greedy answer).
  uint best = 0, best_id = 0xffffffffu;
  for (uint i = 0; i < per && i < 4; ++i)
    if (key[i] > best || best_id == 0xffffffffu)
      best = key[i], best_id = base + i;
  if (tid == 0)
    atomic_store_explicit(&chosen, 0xffffffffu, memory_order_relaxed);
  uint m = simd_max(best);
  uint id = simd_min(best == m ? best_id : 0xffffffffu);
  if (!lane)
    ucount[sg] = m, uid[sg] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gm = simd_max(ucount[lane]);
  uint gid = simd_min(ucount[lane] == gm ? uid[lane] : 0xffffffffu);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint result = gid;
  if (!(a.flags & SEL_GREEDY)) {
    uint k = min(a.k, a.V);
    // The k-th largest key: the largest T with count(key >= T) >= k.
    uint T = 0;
    for (int bit = 31; bit >= 0; --bit) {
      uint cand = T | (1u << bit), c = 0;
      for (uint i = 0; i < 4; ++i)
        c += key[i] >= cand;
      if (group_sum(c, ucount, sg, lane) >= k)
        T = cand;
    }
    uint gt = 0, eq = 0;
    for (uint i = 0; i < 4; ++i)
      gt += key[i] > T, eq += key[i] == T && i < per && base + i < a.V;
    uint need = k - group_sum(gt, ucount, sg, lane);
    // IDs equal to T in ID order: exclusive prefix of eq across threads.
    uint pre = simd_prefix_exclusive_sum(eq);
    if (lane == 31)
      ucount[sg] = pre + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = simd_prefix_exclusive_sum(ucount[lane]);
    uint offset = simd_shuffle(before, sg) + pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The peak value: broadcast from the thread holding gid.
    if (gid >= base && gid < base + per)
      fscan[0] = v[gid - base];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = fscan[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[4], local = 0;
    uint seen_eq = 0;
    for (uint i = 0; i < 4; ++i) {
      bool take = key[i] > T;
      if (key[i] == T && i < per && base + i < a.V) {
        take = offset + seen_eq < need;
        ++seen_eq;
      }
      w[i] = take ? exp(v[i] - top) : 0.f;
      local += w[i];
    }
    float run = simd_prefix_inclusive_sum(local);
    if (lane == 31)
      fscan[sg] = run;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lower = simd_prefix_exclusive_sum(fscan[lane]);
    run += simd_shuffle(lower, sg);
    inclusive[tid] = run;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = inclusive[1023];
    float target = as_type<float>(I[a.uniform]) * total;
    float start = tid ? inclusive[tid - 1] : 0.f;
    if (local > 0 && target >= start) {
      float c = start;
      uint last = 0xffffffffu;
      for (uint i = 0; i < 4; ++i) {
        if (w[i] <= 0)
          continue;
        last = base + i;
        c += w[i];
        if (target < c)
          break;
      }
      if (target < run || target < c)
        atomic_fetch_min_explicit(&chosen, last, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pick = atomic_load_explicit(&chosen, memory_order_relaxed);
    result = pick == 0xffffffffu ? gid : pick;
  }
  if (tid == 0)
    I[a.out] = (a.flags & SEL_FORCE) ? I[a.force] : result;
}
