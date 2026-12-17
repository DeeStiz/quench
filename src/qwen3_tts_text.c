// Qwen3-TTS text side on the CPU: the checkpoint tokenizer and the talker's
// prompt rows (docs/qwen3-tts.md, "How it generates", step 1).
#include "qwen3_tts_cpu.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(error, size, format, ap);
    va_end(ap);
  }
  return -1;
}

qt_tokenizer *qt_text_open(const char *directory, char *error, size_t size) {
  return qt_open(directory, error, size);
}

int qt_text_encode(const qt_tokenizer *t, const char *utf8, uint32_t *ids,
                   uint32_t max) {
  if (!t || !utf8)
    return -1;
  qt_ids v = {0};
  if (qt_encode(t, utf8, strlen(utf8), 0, &v) || v.count > INT32_MAX) {
    qt_ids_free(&v);
    return -1;
  }
  for (size_t i = 0; i < v.count && i < max; ++i)
    ids[i] = v.ids[i];
  int n = (int)v.count;
  qt_ids_free(&v);
  return n;
}

static void bf16_rows(const uint16_t *src, size_t count, float *dst) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t u = (uint32_t)src[i] << 16;
    memcpy(dst + i, &u, 4);
  }
}

int qt_voice_language(const qt_config *c, const qt_voice *voice) {
  const char *name = voice && voice->language ? voice->language : "auto";
  int lang = qt_language_id(c, name);
  if (lang == -1)
    return -1;
  if (voice && voice->speaker) {
    for (uint32_t i = 0; i < c->speaker_count; ++i) {
      if (strcasecmp(c->speakers[i].name, voice->speaker))
        continue;
      // A dialect speaker speaks its dialect whenever the request asks for
      // Chinese or leaves the language to the model.
      // (qt_language_id does not offer dialect rows by name.)
      if (c->speakers[i].dialect[0] && (lang == -2 || !strcasecmp(name, "chinese")))
        for (uint32_t j = 0; j < c->language_count; ++j)
          if (!strcasecmp(c->languages[j].name, c->speakers[i].dialect))
            return (int)c->languages[j].id;
      return lang;
    }
    return -1;
  }
  return lang;
}

int qt_prompt_build(const qt_weights *w, const uint32_t *text, uint32_t count,
                    const qt_voice *voice, qt_prompt *out, char *error,
                    size_t size) {
  memset(out, 0, sizeof *out);
  const qt_config *c = qt_weights_config(w);
  if (!text || !count)
    return fail(error, size, "the text has no tokens");
  for (uint32_t i = 0; i < count; ++i)
    if (text[i] >= c->text_vocab)
      return fail(error, size, "text ID %u outside the vocabulary", text[i]);
  int lang = qt_voice_language(c, voice);
  if (lang == -1)
    return fail(error, size, "unknown language %s or speaker %s",
                voice && voice->language ? voice->language : "auto",
                voice && voice->speaker ? voice->speaker : "(none)");
  int speaker = -1;
  if (voice && voice->speaker) {
    if (c->variant != QT_CUSTOM_VOICE)
      return fail(error, size, "named speakers need a CustomVoice checkpoint");
    speaker = qt_speaker_id(c, voice->speaker);
  }
  if (voice && voice->xvector && (speaker >= 0 || c->variant != QT_BASE))
    return fail(error, size, "an x-vector voice needs a Base checkpoint and no speaker");
  const uint32_t th = c->text_hidden, h = c->talker.hidden;
  const uint16_t *emb = qt_tensor(w, "talker.model.text_embedding.weight", NULL);
  const uint16_t *w1 = qt_tensor(w, "talker.text_projection.linear_fc1.weight", NULL);
  const uint16_t *b1 = qt_tensor(w, "talker.text_projection.linear_fc1.bias", NULL);
  const uint16_t *w2 = qt_tensor(w, "talker.text_projection.linear_fc2.weight", NULL);
  const uint16_t *b2 = qt_tensor(w, "talker.text_projection.linear_fc2.bias", NULL);
  const uint16_t *cemb = qt_tensor(w, "talker.model.codec_embedding.weight", NULL);
  if (!emb || !w1 || !b1 || !w2 || !b2 || !cemb)
    return fail(error, size, "text projection tensors missing");

  // Text rows to project: three role tokens, the text, tts_bos/eos/pad.
  uint32_t n = count + 6;
  uint32_t *ids = malloc(n * sizeof *ids);
  float *x = malloc((size_t)n * th * sizeof *x), *y = malloc((size_t)n * th * sizeof *y);
  float *z = malloc((size_t)n * h * sizeof *z);
  float *wf1 = malloc((size_t)th * th * sizeof *wf1), *wf2 = malloc((size_t)h * th * sizeof *wf2);
  float *bf1 = malloc(th * sizeof *bf1), *bf2 = malloc(h * sizeof *bf2);
  // Codec prefix: think/nothink, think_bos, [language], think_eos,
  // [speaker], pad, bos.
  uint32_t codec[8], k = 0;
  if (lang == -2) {
    codec[k++] = c->codec_nothink, codec[k++] = c->codec_think_bos, codec[k++] = c->codec_think_eos;
  } else {
    codec[k++] = c->codec_think, codec[k++] = c->codec_think_bos, codec[k++] = (uint32_t)lang;
    codec[k++] = c->codec_think_eos;
  }
  int spk_slot = -1;
  if (speaker >= 0)
    codec[k++] = (uint32_t)speaker;
  else if (voice && voice->xvector)
    spk_slot = (int)k, codec[k++] = UINT32_MAX;
  codec[k++] = c->codec_pad, codec[k++] = c->codec_bos;
  out->hidden = h;
  out->prefill_rows = 3 + k;
  out->trailing_rows = count;
  out->prefill = malloc((size_t)out->prefill_rows * h * sizeof(float));
  out->trailing = malloc((size_t)out->trailing_rows * h * sizeof(float));
  out->pad = malloc(h * sizeof(float));
  int rc = -1;
  if (!ids || !x || !y || !z || !wf1 || !wf2 || !bf1 || !bf2 || !out->prefill || !out->trailing ||
      !out->pad) {
    fail(error, size, "out of memory");
    goto done;
  }
  ids[0] = c->im_start, ids[1] = c->assistant, ids[2] = c->newline;
  memcpy(ids + 3, text, count * sizeof *ids);
  ids[count + 3] = c->tts_bos, ids[count + 4] = c->tts_eos, ids[count + 5] = c->tts_pad;
  for (uint32_t i = 0; i < n; ++i)
    bf16_rows(emb + (size_t)ids[i] * th, th, x + (size_t)i * th);
  bf16_rows(w1, (size_t)th * th, wf1), bf16_rows(w2, (size_t)h * th, wf2);
  bf16_rows(b1, th, bf1), bf16_rows(b2, h, bf2);
  // y = silu(x W1^T + b1); z = y W2^T + b2.
  for (uint32_t i = 0; i < n; ++i)
    memcpy(y + (size_t)i * th, bf1, th * sizeof *y);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)th, (int)th, 1, x, (int)th,
              wf1, (int)th, 1, y, (int)th);
  for (size_t i = 0; i < (size_t)n * th; ++i)
    y[i] = y[i] / (1 + expf(-y[i]));
  for (uint32_t i = 0; i < n; ++i)
    memcpy(z + (size_t)i * h, bf2, h * sizeof *z);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)h, (int)th, 1, y, (int)th, wf2,
              (int)th, 1, z, (int)h);
  const float *bos = z + (size_t)(count + 3) * h, *eos = z + (size_t)(count + 4) * h,
              *pad = z + (size_t)(count + 5) * h;
  float *row = out->prefill;
  memcpy(row, z, 3 * (size_t)h * sizeof *row);
  row += 3 * (size_t)h;
  for (uint32_t j = 0; j < k; ++j, row += h) {
    const float *t = j + 1 == k ? z + 3 * (size_t)h : j + 2 == k ? bos : pad;
    if ((int)j == spk_slot)
      for (uint32_t i = 0; i < h; ++i)
        row[i] = t[i] + voice->xvector[i];
    else {
      bf16_rows(cemb + (size_t)codec[j] * h, h, row);
      for (uint32_t i = 0; i < h; ++i)
        row[i] += t[i];
    }
  }
  memcpy(out->trailing, z + 4 * (size_t)h, (size_t)(count - 1) * h * sizeof(float));
  memcpy(out->trailing + (size_t)(count - 1) * h, eos, h * sizeof(float));
  memcpy(out->pad, pad, h * sizeof(float));
  rc = 0;
done:
  free(ids), free(x), free(y), free(z), free(wf1), free(wf2), free(bf1), free(bf2);
  if (rc)
    qt_prompt_free(out);
  return rc;
}

void qt_prompt_free(qt_prompt *p) {
  if (!p)
    return;
  free(p->prefill), free(p->trailing), free(p->pad);
  memset(p, 0, sizeof *p);
}
