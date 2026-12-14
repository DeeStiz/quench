// Realtime1-Mini-Thinker. One SIMD group per dot product. The two
// dispatch dimensions are channels (or SIMD lanes) and input positions.
#include <metal_stdlib>
using namespace metal;
#define GRID uint2 g [[thread_position_in_grid]]
#define ARGS constant uint4 &p [[buffer(10)]]
inline float sig(float x) { return 1.f / (1.f + exp(-x)); }
inline float act(float x) { return x * sig(x); }

kernel void dense(device const float4 *x, device const bfloat4 *w,
                  device float *y, ARGS, GRID) {
  uint i = g.x / 32, lane = g.x % 32;
  uint stride = p.x / 4;
  float sum = 0;
  for (uint k = lane; k < stride; k += 32)
    sum += dot(x[g.y * stride + k], float4(w[i * stride + k]));
  sum = simd_sum(sum);
  if (!lane)
    y[g.y * p.y + i] = sum;
}

kernel void norm(device const float *x, device const bfloat *w, device float *y,
                 GRID) {
  uint r = g.y * 2048;
  float ss = 0;
  for (uint i = g.x; i < 2048; i += 32)
    ss += x[r + i] * x[r + i];
  float scale = rsqrt(simd_sum(ss) / 2048 + 1e-6f);
  for (uint i = g.x; i < 2048; i += 32)
    y[r + i] = x[r + i] * scale * (1.f + float(w[i]));
}
kernel void residual(device float *x, device const float *y, GRID) {
  uint j = g.y * 2048 + g.x;
  x[j] += y[j];
}

// Convolution history and delta state each have one writer per channel.
kernel void conv(device float *x, device const bfloat *w, device float *history,
                 ARGS, GRID) {
  uint i = g.x;
  for (uint t = 0; t < p.x; t++) {
    uint pos = p.y + t;
    float a = x[t * 8192 + i], y = a * float(w[i * 4 + 3]);
    for (uint j = 0; j < 3; j++)
      y += history[(pos + j) % 3 * 8192 + i] * float(w[i * 4 + j]);
    history[pos % 3 * 8192 + i] = a;
    x[t * 8192 + i] = act(y);
  }
}
kernel void qk(device float4 *x, GRID) {
  uint i = g.y * 2048 + g.x;
  float4 z = x[i];
  float scale =
      rsqrt((simd_sum(dot(z, z)) + 1e-6f) * (g.x < 512 ? 128.f : 1.f));
  x[i] = z * scale;
}
kernel void rates(device float *a, device float *b, device const bfloat *dt,
                  device const bfloat *rate, GRID) {
  uint j = g.y * 32 + g.x;
  float z = a[j] + float(dt[g.x]);
  a[j] = exp(-exp(float(rate[g.x])) * (max(z, 0.f) + log(1.f + exp(-abs(z)))));
  b[j] = sig(b[j]);
}
kernel void recurrence(device const float *x, device const float *a,
                       device const float *b, device float4 *state,
                       device float *y, ARGS, GRID) {
  uint i = g.x / 32, h = i / 128, k = g.x % 32;
  float4 s = state[g.x];
  for (uint t = 0; t < p.x; t++) {
    device const float4 *q =
        (device const float4 *)(x + t * 8192 + (h / 2) * 128);
    float4 key = q[512 + k];
    s *= a[t * 32 + h];
    float diff =
        (x[t * 8192 + 4096 + i] - simd_sum(dot(key, s))) * b[t * 32 + h];
    s += key * diff;
    float result = simd_sum(dot(q[k], s));
    if (!k)
      y[t * 4096 + i] = result;
  }
  state[g.x] = s;
}
kernel void delta_gate(device float4 *y, device const bfloat4 *w,
                       device const float4 *z, GRID) {
  uint i = g.y * 1024 + g.x;
  float4 v = y[i], gate = z[i];
  float scale = rsqrt(simd_sum(dot(v, v)) / 128.f + 1e-6f);
  y[i] = v * scale * float4(w[g.x % 32]) * (gate / (1.f + exp(-gate)));
}

// 16 query heads, two KV heads, 64 rotary channels per 256-channel head.
kernel void rotary(device float *x, device const bfloat *w, ARGS, GRID) {
  uint h = g.x / 32, k = g.x % 32;
  device float *row = x + g.y * p.x + h * p.y;
  float ss = 0;
  for (uint j = k; j < 256; j += 32)
    ss += row[j] * row[j];
  float scale = rsqrt(simd_sum(ss) / 256 + 1e-6f);
  for (uint j = k; j < 256; j += 32)
    row[j] *= scale * (1.f + float(w[j]));
  float a = row[k], b = row[k + 32],
        theta = float(p.z + g.y) * pow(1.e7f, -float(k) / 32.f);
  row[k] = a * cos(theta) - b * sin(theta);
  row[k + 32] = a * sin(theta) + b * cos(theta);
}
kernel void attend(device const float4 *q, device const float4 *k,
                   device const float4 *v, device float4 *y, ARGS, GRID) {
  uint h = g.x / 32, j = g.x % 32;
  q += g.y * 2048 + h * 128 + j;
  k += h / 8 * 64 + j;
  v += h / 8 * 64 + j;
  float peak = -INFINITY, total = 0;
  float4 a = 0, b = 0;
  for (uint t = 0; t <= p.x + g.y; t++, k += 128, v += 128) {
    float score = simd_sum(dot(q[0], k[0]) + dot(q[32], k[32])) / 16;
    float next = max(peak, score), rescale = exp(peak - next),
          weight = exp(score - next);
    a = a * rescale + weight * v[0];
    b = b * rescale + weight * v[32];
    total = total * rescale + weight;
    peak = next;
  }
  y += g.y * 1024 + h * 64 + j;
  y[0] = a / total / (1.f + exp(-q[64]));
  y[32] = b / total / (1.f + exp(-q[96]));
}
// Top eight experts, stable by id on ties.
kernel void route(device float *logits, device uint *ids, device float *weights,
                  GRID) {
  device float *x = logits + g.y * 256;
  float peak = 0, total = 0;
  for (uint j = 0; j < 8; j++) {
    uint i = 0;
    for (uint k = 1; k < 256; k++)
      if (x[k] > x[i])
        i = k;
    if (!j)
      peak = x[i];
    ids[g.y * 8 + j] = i;
    float w = exp(x[i] - peak);
    weights[g.y * 8 + j] = w;
    total += w;
    x[i] = -INFINITY;
  }
  for (uint j = 0; j < 8; j++)
    weights[g.y * 8 + j] /= total;
}
kernel void shared_gate(device float *x, device const float *y, GRID) {
  uint i = g.y * 512 + g.x;
  x[i] = act(x[i]) * y[i];
}

struct group64 {
  half scale, low;
  uchar codes[32];
};
kernel void expert(device const float2 *x, device const group64 *w,
                   device const uint *ids, device float *y, ARGS, GRID) {
  uint i = g.x / 32, k = g.x % 32, slot = i / p.y;
  uint id = ids[g.y * 8 + slot];
  uint input = p.x == 2048 ? g.y : g.y * 8 + slot;
  x += input * (p.x / 2) + k;
  w += (id * p.y + i % p.y) * (p.x / 64);
  float sum = 0;
  for (uint j = 0; j < p.x / 64; j++) {
    uint code = w[j].codes[k];
    float2 pair =
        float2(code & 15, code >> 4) * float(w[j].scale) + float(w[j].low);
    sum += dot(pair, x[j * 32]);
  }
  sum = simd_sum(sum);
  if (!k)
    y[g.y * 8 * p.y + i] = sum;
}
kernel void activate(device const float *x, device float *y, GRID) {
  uint i = (g.y * 8 + g.x / 512) * 1024 + g.x % 512;
  y[g.y * 4096 + g.x] = act(x[i]) * x[i + 512];
}
kernel void mix_experts(device float *x, device const float *shared,
                        device const float *gate, device const float *y,
                        device const float *weights, GRID) {
  uint i = g.y * 2048 + g.x;
  float z = 0;
  for (uint j = 0; j < 8; j++)
    z += weights[g.y * 8 + j] * y[(g.y * 8 + j) * 2048 + g.x];
  x[i] += sig(gate[g.y]) * shared[i] + z;
}
