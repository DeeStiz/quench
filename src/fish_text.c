// Greedy CPU reference path for the 35B-A3B hybrid text tower.
// BF16 dense matrices, FP32 running states, group-64 affine Q4 routed experts.
#include "fish.h"
#include "tokenizer.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H = FISH_D, K = 128, HEAD = 256, V = 4096, EXP = 512, GROUP = 64 };

typedef struct {
  float state[32][K][K], history[3][8192];
} linear_state;

typedef struct {
  float key[FISH_CONTEXT][512], value[FISH_CONTEXT][512];
} attn_state;

typedef struct {
  linear_state linear[30];
  attn_state full[10];
  float logits[FISH_VOCAB];
} session;

static inline float sigmoid(float x) { return 1 / (1 + expf(-x)); }
static inline float silu(float x) { return x * sigmoid(x); }

static float dot(const float *a, const float *b, int n) {
  float32x4_t x = vdupq_n_f32(0);
  for (int j = 0; j < n; j += 4)
    x = vfmaq_f32(x, vld1q_f32(a + j), vld1q_f32(b + j));
  return vaddvq_f32(x);
}

static void rms(float *x, fish_bf weight, int n, int offset) {
  float scale = 1 / sqrtf(dot(x, x, n) / n + 1.e-6f);
  for (int i = 0; i < n; i++)
    x[i] *= scale * (offset + fish_float(weight[i]));
}

typedef struct {
  const float *x;
  fish_bf w;
  float *y;
  int rows, cols;
} mv_job;

static void mv_rows(void *ctx, size_t part) {
  mv_job *job = ctx;
  int start = (int)part * 64, end = start + 64;
  if (end > job->rows)
    end = job->rows;
  for (int i = start; i < end; i++) {
    fish_bf p = job->w + (size_t)i * job->cols;
    float32x4_t a = vdupq_n_f32(0), b = a;
    for (int j = 0; j < job->cols; j += 8) {
      uint16x8_t u = vld1q_u16(p + j);
      a = vfmaq_f32(a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)),
                    vld1q_f32(job->x + j));
      b = vfmaq_f32(b, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16)),
                    vld1q_f32(job->x + j + 4));
    }
    job->y[i] = vaddvq_f32(vaddq_f32(a, b));
  }
}

static void mv(float *y, fish_bf w, const float *x, int rows, int cols) {
  mv_job job = {x, w, y, rows, cols};
  if (rows <= 64)
    mv_rows(&job, 0);
  else
    dispatch_apply_f((rows + 63) / 64, DISPATCH_APPLY_AUTO, &job, mv_rows);
}

static void expert_mv(float *y, const uint32_t *w, const float *x, int rows,
                      int cols) {
  for (int i = 0; i < rows; i++) {
    float sum = 0;
    for (int j = 0; j < cols; j += GROUP, w += 9) {
      __fp16 params[2];
      memcpy(params, w, 4);
      const uint8_t *codes = (const uint8_t *)(w + 1);
      float unpacked[GROUP];
      for (int k = 0; k < 32; k++) {
        unpacked[k * 2] = (codes[k] & 15) * (float)params[0] + (float)params[1];
        unpacked[k * 2 + 1] =
            (codes[k] >> 4) * (float)params[0] + (float)params[1];
      }
      sum += dot(x + j, unpacked, GROUP);
    }
    y[i] = sum;
  }
}

typedef struct {
  const fish_layer *layer;
  const float *x;
  int ids[8];
  float outputs[8][H];
} expert_job;

static void expert(void *ctx, size_t slot) {
  expert_job *job = ctx;
  size_t id = job->ids[slot];
  float tmp[2 * EXP];
  expert_mv(tmp, job->layer->gate_up_experts + id * 1024 * 288, job->x, 1024,
            H);
  for (int i = 0; i < EXP; i++)
    tmp[i] = silu(tmp[i]) * tmp[EXP + i];
  expert_mv(job->outputs[slot], job->layer->down_experts + id * H * 72, tmp, H,
            EXP);
}

static void moe(float *x, const fish_layer *l, const float *h) {
  float gate[EXP], up[EXP], shared[H], score[256], weights[8], s;
  mv(&s, l->shared_gate, h, 1, H);
  mv(gate, l->gate, h, EXP, H);
  mv(up, l->up, h, EXP, H);
  for (int j = 0; j < EXP; j++)
    gate[j] = silu(gate[j]) * up[j];
  mv(shared, l->down, gate, H, EXP);
  mv(score, l->router, h, 256, H);
  expert_job job = {.layer = l, .x = h};
  float sum = 0, max = 0;
  for (int j = 0; j < 8; j++) {
    int id = 0;
    for (int k = 1; k < 256; k++)
      if (score[k] > score[id])
        id = k;
    job.ids[j] = id;
    if (!j)
      max = score[id];
    sum += (weights[j] = expf(score[id] - max));
    score[id] = -INFINITY;
  }
  dispatch_apply_f(8, DISPATCH_APPLY_AUTO, &job, expert);
  s = sigmoid(s);
  for (int i = 0; i < H; i++) {
    float y = 0;
    for (int j = 0; j < 8; j++)
      y += weights[j] * job.outputs[j][i];
    x[i] += s * shared[i] + y / sum;
  }
}

static void rotate(float *x, int pos) {
  for (int i = 0; i < 32; i++) {
    float a = x[i], b = x[i + 32], theta = pos * powf(1.e7f, -i / 32.f);
    x[i] = a * cosf(theta) - b * sinf(theta);
    x[i + 32] = a * sinf(theta) + b * cosf(theta);
  }
}

static void full(const fish_layer *l, attn_state *st, int pos, const float *h,
                 float *y) {
  float queries[8192], scores[FISH_CONTEXT];
  mv(queries, l->q, h, 8192, H);
  mv(st->key[pos], l->k, h, 512, H);
  mv(st->value[pos], l->v, h, 512, H);
  for (int i = 0; i < 2; i++) {
    float *k = st->key[pos] + i * HEAD;
    rms(k, l->knorm, HEAD, 1);
    rotate(k, pos);
  }
  for (int i = 0; i < 16; i++) {
    float *q = queries + i * 2 * HEAD;
    rms(q, l->qnorm, HEAD, 1);
    rotate(q, pos);
    int offset = (i / 8) * HEAD;
    float max = -INFINITY, sum = 0;
    for (int j = 0; j <= pos; j++) {
      scores[j] = dot(q, st->key[j] + offset, HEAD) / 16;
      max = fmaxf(max, scores[j]);
    }
    for (int j = 0; j <= pos; j++)
      sum += (scores[j] = expf(scores[j] - max));
    float *out = y + i * HEAD;
    memset(out, 0, HEAD * sizeof(float));
    for (int j = 0; j <= pos; j++) {
      float w = scores[j] / sum;
      for (int k = 0; k < HEAD; k++)
        out[k] += w * st->value[j][offset + k];
    }
    for (int j = 0; j < HEAD; j++)
      out[j] *= sigmoid(q[HEAD + j]);
  }
}

static void delta(const fish_layer *l, linear_state *st, int pos,
                  const float *h, float *y) {
  float qkv[8192], z[V], a[32], b[32];
  mv(qkv, l->qkv, h, 8192, H);
  mv(z, l->z, h, V, H);
  mv(a, l->a, h, 32, H);
  mv(b, l->b, h, 32, H);
  for (int j = 0; j < 8192; j++) {
    float w = qkv[j] * fish_float(l->conv[j * 4 + 3]);
    for (int k = 0; k < 3; k++)
      w += st->history[(pos + k) % 3][j] * fish_float(l->conv[j * 4 + k]);
    st->history[pos % 3][j] = qkv[j];
    qkv[j] = silu(w);
  }
  for (int i = 0; i < 32; i++) {
    float *q = qkv + (i / 2) * K, *k = q + H, *v = qkv + 2 * H + i * K;
    if (!(i % 2)) {
      float nq = 1 / sqrtf((dot(q, q, K) + 1.e-6f) * K),
            nk = 1 / sqrtf(dot(k, k, K) + 1.e-6f);
      for (int j = 0; j < K; j++) {
        q[j] *= nq;
        k[j] *= nk;
      }
    }
    float dt = a[i] + fish_float(l->dt[i]);
    float decay = expf(-expf(fish_float(l->rate[i])) *
                       (fmaxf(dt, 0) + log1pf(expf(-fabsf(dt)))));
    float beta = sigmoid(b[i]);
    float *out = y + i * K;
    for (int j = 0; j < K; j++) {
      float *state = st->state[i][j];
      for (int t = 0; t < K; t++)
        state[t] *= decay;
      float d = (v[j] - dot(k, state, K)) * beta;
      for (int t = 0; t < K; t++)
        state[t] += k[t] * d;
      out[j] = dot(q, state, K);
    }
    rms(out, l->norm, K, 0);
    for (int j = 0; j < K; j++)
      out[j] *= silu(z[i * K + j]);
  }
}

// Prefill one layer across the entire utterance before moving to the next.
// Each layer still sees increasing positions. This keeps the active weight
// set small when the mapped experts exceed available physical memory.
static int forward(const fish_options *opt, session *s, const fish_model *m,
                   int start, float *rows, int n) {
  if (opt->gpu)
    return fish_gpu_forward(opt->gpu, m, start, rows, n, s->logits);
  float h[H], y[V];
  for (int i = 0; i < 40; i++) {
    const fish_layer *l = m->layers + i;
    for (int r = 0; r < n; r++) {
      if (opt->cancel && *opt->cancel)
        return -1;
      int pos = start + r;
      float *x = rows + (size_t)r * H;
      memcpy(h, x, sizeof h);
      rms(h, l->pre, H, 1);
      if (i % 4 == 3)
        full(l, &s->full[i / 4], pos, h, y);
      else
        delta(l, &s->linear[i - i / 4], pos, h, y);
      mv(h, l->out, y, H, V);
      for (int j = 0; j < H; j++)
        x[j] += h[j];
      memcpy(h, x, sizeof h);
      rms(h, l->post, H, 1);
      moe(x, l, h);
    }
    if (n > 1 && (i + 1) % 10 == 0)
      fprintf(stderr, "Fish prefill %d/40 layers (%d positions)\n", i + 1, n);
  }
  float *last = rows + (n - 1) * H;
  rms(last, m->norm, H, 1);
  mv(s->logits, m->head, last, FISH_VOCAB, H);
  return 0;
}

static int add(const fish_model *m, qt_ids *ids, const char *s, int special) {
  return qt_encode(m->tokenizer, s, strlen(s), special, ids);
}

int fish_reply(const fish_options *opt, const fish_model *m, const float *audio,
               int rows, const char *prompt, char *reply, size_t size,
               char *error, size_t error_size) {
  qt_ids ids = {0};
  session *s = NULL;
  float *inputs = NULL;
  int rc = -1;
  const char *reason = "invalid Fish prompt";
  if (rows <= 0 || rows > 13 * FISH_MAX_SECONDS || !audio || !size ||
      !m->embedding || !prompt || strlen(prompt) > 4096 ||
      add(m, &ids, "<|im_start|>user\n<|audio_start|>", 1))
    goto done;
  // Keep the previous exchange only when both utterances fit.
  size_t prior = ids.count;
  if (opt->previous && opt->rows > 0 && opt->rows <= 13 * FISH_MAX_SECONDS) {
    for (int i = 0; i < opt->rows; i++)
      if (qt_ids_push(&ids, 248076))
        goto done;
    if (add(m, &ids, "<|audio_end|>", 1) || add(m, &ids, opt->prompt, 0) ||
        add(m, &ids, "<|im_end|>\n<|im_start|>assistant\n", 1) ||
        add(m, &ids, opt->answer, 0) ||
        add(m, &ids, "<|im_end|>\n<|im_start|>user\n<|audio_start|>", 1))
      goto done;
  }
  size_t first = ids.count;
  for (int i = 0; i < rows; i++)
    if (qt_ids_push(&ids, 248076))
      goto done;
  if (add(m, &ids, "<|audio_end|>", 1) || add(m, &ids, prompt, 0) ||
      add(m, &ids, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
          1))
    goto done;
  reason = "speech prompt too long";
  if (ids.count > FISH_CONTEXT - FISH_MAX_REPLY && first > prior) {
    memmove(ids.ids + prior, ids.ids + first,
            (ids.count - first) * sizeof(*ids.ids));
    ids.count -= first - prior;
    first = prior;
  }
  if (ids.count > FISH_CONTEXT - FISH_MAX_REPLY)
    goto done;
  reason = "cannot allocate Fish state";
  s = calloc(1, sizeof *s);
  inputs = malloc(ids.count * H * sizeof(float));
  if (!s || !inputs)
    goto done;
  for (size_t pos = 0; pos < ids.count; pos++) {
    uint32_t token = ids.ids[pos];
    reason = "invalid Fish token";
    if (token >= FISH_VOCAB)
      goto done;
    float *row = inputs + pos * H;
    if (first > prior && pos >= prior && pos < prior + opt->rows)
      memcpy(row, opt->previous + (pos - prior) * H, H * sizeof *row);
    else if (pos >= first && pos < first + rows)
      memcpy(row, audio + (pos - first) * H, H * sizeof *row);
    else
      for (int j = 0; j < H; j++)
        row[j] = fish_float(m->embedding[token * H + j]);
  }
  reason = "Fish prefill failed";
  if (forward(opt, s, m, 0, inputs, (int)ids.count))
    goto done;
  float *x = inputs + (ids.count - 1) * H;
  size_t used = 0;
  uint32_t id = 0;
  for (int generated = 0; generated < FISH_MAX_REPLY; generated++) {
    reason = "Fish decoding cancelled or failed";
    if (opt->cancel && *opt->cancel)
      goto done;
    if (generated) {
      for (int j = 0; j < H; j++)
        x[j] = fish_float(m->embedding[id * H + j]);
      if (forward(opt, s, m, (int)ids.count + generated - 1, x, 1))
        goto done;
    }
    id = 0;
    for (int j = 1; j < FISH_VOCAB; j++)
      if (s->logits[j] > s->logits[id])
        id = j;
    reason = "non-finite Fish logits";
    if (!isfinite(s->logits[id]))
      goto done;
    if (id == 248046 || id == 248044) {
      reason = "empty Fish reply";
      if (!used)
        goto done;
      reply[used] = 0;
      rc = 0;
      goto done;
    }
    reason = "non-speech token in Fish reply";
    if (id >= 248044)
      goto done;
    size_t len;
    const uint8_t *bytes = qt_bytes(m->tokenizer, id, &len);
    if (!bytes || len >= size - used || memchr(bytes, 0, len))
      goto done;
    memcpy(reply + used, bytes, len);
    used += len;
  }
  reason = "Fish reply exceeded limit";
done:
  if (rc)
    snprintf(error, error_size, "%s", reason);
  free(inputs);
  free(s);
  qt_ids_free(&ids);
  return rc;
}
