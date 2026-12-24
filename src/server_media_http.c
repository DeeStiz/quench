// Image, speech, transcription and video HTTP handlers for quench-server.
#include "image_size.h"
#include "server_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

static int parse_size_str(const char *s, int min_v, int max_v, int mult, int *w,
                          int *h) {
  if (!s || !*s)
    return -1;
  const char *x = strchr(s, 'x');
  if (!x)
    x = strchr(s, 'X');
  if (!x || x == s || !x[1])
    return -1;
  char *end1 = NULL, *end2 = NULL;
  long vw = strtol(s, &end1, 10);
  long vh = strtol(x + 1, &end2, 10);
  if (end1 != x || *end2 || vw < min_v || vw > max_v || (vw % mult) != 0 ||
      vh < min_v || vh > max_v || (vh % mult) != 0)
    return -1;
  *w = (int)vw;
  *h = (int)vh;
  return 0;
}


void images_generations(server *s, connection *c, const request *r) {
  if (!s->cfg->image_model_count || !s->image_api.generate_png) {
    respond_error(c, 404, "invalid_request_error", "no_image_model",
                  "no image model configured; start quench-server with --image-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *prompt = json_string_value(json_object_get(body, "prompt"));
  if (!prompt || !*prompt || strlen(prompt) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "prompt must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                              requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "image model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  json_t *nv = json_object_get(body, "n");
  if (nv && (!json_is_integer(nv) || json_integer_value(nv) != 1)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "only n=1 is supported");
    return;
  }
  json_t *rf = json_object_get(body, "response_format");
  if (rf && (!json_is_string(rf) || strcmp(json_string_value(rf), "b64_json"))) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "only response_format=\"b64_json\" is supported");
    return;
  }
  int w = 512, h = 512;
  json_t *sz = json_object_get(body, "size");
  if (sz) {
    if (!json_is_string(sz) ||
        parse_size_str(json_string_value(sz), 256, 2048, 16, &w, &h)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 16 in 256..2048");
      return;
    }
  }
  json_t *wv = json_object_get(body, "width");
  json_t *hv = json_object_get(body, "height");
  if (wv || hv) {
    if (!json_is_integer(wv) || !json_is_integer(hv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must both be integers");
      return;
    }
    long wl = json_integer_value(wv), hl = json_integer_value(hv);
    if (wl < 256 || wl > 2048 || (wl % 16) != 0 || hl < 256 || hl > 2048 ||
        (hl % 16) != 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must be multiples of 16 in 256..2048");
      return;
    }
    w = (int)wl;
    h = (int)hl;
  }
  qi_request qreq = {.prompt = prompt,
                     .width = w,
                     .height = h,
                     .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
                     .progress_user = (void *)r->request_id};
  json_t *sv = json_object_get(body, "seed");
  if (sv) {
    if (!json_is_integer(sv) || json_integer_value(sv) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seed must be a non-negative integer");
      return;
    }
    qreq.seed = (uint64_t)json_integer_value(sv);
    qreq.has_seed = 1;
  }

  progress_start(r->request_id, "Preparing image model");
  qi_engine *eng = s->image_engines[slot];
  uint64_t base_est = s->image_api.estimated_bytes(eng);
  // 2K (>1MP) VAE decode needs ~6-8 GiB extra temporary activations.
  uint64_t req_est = base_est + (((uint64_t)w * (uint64_t)h > (1024ull * 1024ull))
                                     ? (8ull << 30)
                                     : 0);
  heavy_begin(s);
  int overlapped = ql_acquire(&s->lanes, QL_LANE_IMAGE, req_est);
  qi_result qres = {0};
  char error[512] = {0};
  // The wait for the lane can be long. A picture nobody waits for isn't started.
  int left = client_left(c, 1);
  int rc = left ? -1 : s->image_api.generate_png(eng, &qreq, &qres, error, sizeof error);
  progress_finish(r->request_id);
  int still_loaded = s->image_api.is_loaded(eng);
  ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0, still_loaded);
  heavy_end(s);
  json_decref(body);

  if (left) {
    say("dropped an image request: the client left");
    return;
  }
  if (rc) {
    say("image request failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "image generation failed");
    return;
  }
  char *b64 = qm_base64_encode(qres.png_data, qres.png_len);
  if (!b64) {
    s->image_api.result_free(&qres);
    respond_error(c, 500, "server_error", NULL, "out of memory encoding PNG");
    return;
  }
  json_t *meta = json_pack(
      "{s:I,s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:b}", "seed", (json_int_t)qres.seed,
      "width", qres.width, "height", qres.height, "encode_s", qres.encode_s,
      "sample_s", qres.sample_s, "decode_s", qres.decode_s, "total_s",
      qres.total_s, "peak_mlx_gib", qres.peak_gib, "concurrent_with_llm",
      overlapped);
  json_t *resp =
      json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                "model", s->cfg->image_models[slot].name, "data", "b64_json",
                b64, "quench", meta);
  respond_json(c, 200, resp);
  say("image %s %dx%d seed %llu encode %.2fs sample %.2fs decode %.2fs total %.2fs "
      "peak %.2f GiB (%zu bytes PNG)%s",
      s->cfg->image_models[slot].name, qres.width, qres.height,
      (unsigned long long)qres.seed, qres.encode_s, qres.sample_s,
      qres.decode_s, qres.total_s, qres.peak_gib, qres.png_len,
      overlapped ? " (concurrent with LLM lane)" : "");
  free(b64);
  s->image_api.result_free(&qres);
}

void images_edits(server *s, connection *c, const request *r) {
  if (!s->cfg->image_model_count || !s->image_api.generate_png) {
    respond_error(c, 404, "invalid_request_error", "no_image_model",
                  "no image model configured; start quench-server with --image-model");
    return;
  }
  if (!r->content_type ||
      strncasecmp(r->content_type, "multipart/form-data", 19) != 0) {
    respond_error(c, 400, "invalid_request_error", NULL,
                  "image edits require multipart/form-data");
    return;
  }
  qm_image_edit_parts *parts = calloc(1, sizeof *parts);
  if (!parts) {
    respond_error(c, 500, "server_error", NULL, "out of memory");
    return;
  }
  if (qm_multipart_extract_image_edit(r->content_type,
                                      (const uint8_t *)r->body, r->body_len,
                                      parts) != 0) {
    respond_error(c, 400, "invalid_request_error", NULL,
                  parts->error ? parts->error
                               : "multipart body must include image and prompt fields");
    free(parts);
    return;
  }
  if (qm_image_too_large(parts->image_data, parts->image_len)) {
    char error[96];
    snprintf(error, sizeof error, "image must be at most %d pixels a side and %d megapixels",
             IMAGE_MAX_SIDE, IMAGE_MAX_PIXELS / 1000000);
    free(parts);
    respond_error(c, 400, "invalid_request_error", NULL, error);
    return;
  }
  uint32_t slot = 0;
  if (parts->model[0]) {
    int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                              parts->model);
    if (idx < 0) {
      free(parts);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "image model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  if (parts->response_format[0] &&
      strcmp(parts->response_format, "b64_json") != 0) {
    free(parts);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "only response_format=\"b64_json\" is supported");
    return;
  }
  int w = 0, h = 0;
  if (parts->size[0]) {
    if (parse_size_str(parts->size, 256, 2048, 16, &w, &h)) {
      free(parts);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 16 in 256..2048");
      return;
    }
  }
  qi_request qreq = {
      .prompt = parts->prompt,
      .width = w,
      .height = h,
      .seed = parts->seed,
      .has_seed = parts->has_seed,
      .ref_image_data = parts->image_data,
      .ref_image_len = parts->image_len,
      .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
      .progress_user = (void *)r->request_id,
  };
  progress_start(r->request_id, "Preparing image edit");
  qi_engine *eng = s->image_engines[slot];
  uint64_t base_est = s->image_api.estimated_bytes(eng);
  uint64_t req_est = base_est + (4ull << 30);
  heavy_begin(s);
  int overlapped = ql_acquire(&s->lanes, QL_LANE_IMAGE, req_est);
  qi_result qres = {0};
  char error[512] = {0};
  // The wait for the lane can be long. A picture nobody waits for isn't started.
  int left = client_left(c, 1);
  int rc = left ? -1 : s->image_api.generate_png(eng, &qreq, &qres, error, sizeof error);
  progress_finish(r->request_id);
  int still_loaded = s->image_api.is_loaded(eng);
  ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0, still_loaded);
  heavy_end(s);
  free(parts);

  if (left) {
    say("dropped an image edit: the client left");
    return;
  }
  if (rc) {
    say("image edit failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "image editing failed");
    return;
  }
  char *b64 = qm_base64_encode(qres.png_data, qres.png_len);
  if (!b64) {
    s->image_api.result_free(&qres);
    respond_error(c, 500, "server_error", NULL, "out of memory encoding PNG");
    return;
  }
  json_t *meta = json_pack(
      "{s:I,s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:b,s:b}", "seed",
      (json_int_t)qres.seed, "width", qres.width, "height", qres.height,
      "encode_s", qres.encode_s, "sample_s", qres.sample_s, "decode_s",
      qres.decode_s, "total_s", qres.total_s, "peak_mlx_gib", qres.peak_gib,
      "concurrent_with_llm", overlapped, "edited", 1);
  json_t *resp =
      json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                "model", s->cfg->image_models[slot].name, "data", "b64_json",
                b64, "quench", meta);
  respond_json(c, 200, resp);
  say("image edit %s %dx%d seed %llu encode %.2fs sample %.2fs decode %.2fs total %.2fs "
      "peak %.2f GiB (%zu bytes PNG)%s",
      s->cfg->image_models[slot].name, qres.width, qres.height,
      (unsigned long long)qres.seed, qres.encode_s, qres.sample_s,
      qres.decode_s, qres.total_s, qres.peak_gib, qres.png_len,
      overlapped ? " (concurrent with LLM lane)" : "");
  free(b64);
  s->image_api.result_free(&qres);
}

static void write_u16le(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void write_u32le(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu);
  p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void write_stream_wav_header(uint8_t h[44], uint32_t sample_rate) {
  memcpy(h + 0, "RIFF", 4);
  write_u32le(h + 4, 0xFFFFFFFFu);
  memcpy(h + 8, "WAVE", 4);
  memcpy(h + 12, "fmt ", 4);
  write_u32le(h + 16, 16u);
  write_u16le(h + 20, 1u); // PCM
  write_u16le(h + 22, 1u); // mono
  write_u32le(h + 24, sample_rate);
  write_u32le(h + 28, sample_rate * 2u);
  write_u16le(h + 32, 2u);  // block align
  write_u16le(h + 34, 16u); // bits per sample
  memcpy(h + 36, "data", 4);
  write_u32le(h + 40, 0xFFFFFFFFu);
}

static int send_http_chunk(connection *c, const void *data, size_t len) {
  if (!len)
    return 0;
  char hdr[32];
  int n = snprintf(hdr, sizeof hdr, "%zx\r\n", len);
  if (n <= 0 || send_all(c, hdr, (size_t)n) || send_all(c, data, len) ||
      send_all(c, "\r\n", 2))
    return -1;
  return 0;
}

typedef struct {
  connection *c;
  int as_pcm;
  int headers_sent;
  size_t bytes_sent;
} speech_stream_ctx;

static int speech_stream_cb(const int16_t *pcm, size_t samples, uint32_t rate,
                            void *arg) {
  speech_stream_ctx *st = arg;
  if (!samples)
    return 0;
  if (!st->headers_sent) {
    char head[1024];
    st->c->answered = 1;
    int n = snprintf(
        head, sizeof head,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Sample-Rate: %u\r\n"
        "X-Audio-Channels: 1\r\n"
        "X-Audio-Format: s16le\r\n"
        "%sConnection: close\r\n\r\n",
        st->as_pcm ? "audio/pcm" : "audio/wav", rate, st->c->cors);
    if (n <= 0 || n >= (int)sizeof head || send_all(st->c, head, (size_t)n))
      return -1;
    st->headers_sent = 1;
    if (!st->as_pcm) {
      uint8_t wav[44];
      write_stream_wav_header(wav, rate);
      if (send_http_chunk(st->c, wav, sizeof wav))
        return -1;
      st->bytes_sent += sizeof wav;
    }
  }
  size_t bytes = samples * sizeof(int16_t);
  if (send_http_chunk(st->c, pcm, bytes))
    return -1;
  st->bytes_sent += bytes;
  return 0;
}

void audio_speech(server *s, connection *c, const request *r) {
  if (!s->cfg->tts_model_count || !s->voice_api.tts_synthesize_wav) {
    respond_error(c, 404, "invalid_request_error", "no_tts_model",
                  "no TTS model configured; start quench-server with --tts-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *input = json_string_value(json_object_get(body, "input"));
  if (!input || !*input || strlen(input) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "input must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  const char *voice = json_string_value(json_object_get(body, "voice"));
  const char *language = NULL;
  json_t *lv = json_object_get(body, "language");
  if (lv && !json_is_null(lv)) {
    if (!json_is_string(lv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "language must be a string");
      return;
    }
    language = json_string_value(lv);
  }
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->tts_models, s->cfg->tts_model_count, requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "TTS model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  int as_json = 0, as_pcm = 0;
  json_t *rf = json_object_get(body, "response_format");
  if (rf) {
    const char *fmt = json_string_value(rf);
    if (!fmt || (strcmp(fmt, "wav") && strcmp(fmt, "b64_json") && strcmp(fmt, "pcm"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "response_format must be \"wav\", \"b64_json\", or \"pcm\"");
      return;
    }
    as_json = !strcmp(fmt, "b64_json");
    as_pcm = !strcmp(fmt, "pcm");
  }
  int stream = 0;
  json_t *sv = json_object_get(body, "stream");
  if (sv) {
    if (!json_is_boolean(sv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "stream must be a boolean");
      return;
    }
    stream = json_is_true(sv);
  }
  json_t *sf = json_object_get(body, "stream_format");
  if (sf) {
    const char *sfs = json_string_value(sf);
    if (!sfs || strcmp(sfs, "audio")) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "stream_format must be \"audio\"");
      return;
    }
    stream = 1;
  }
  if (stream && as_json) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "streaming requires response_format \"wav\" or \"pcm\"");
    return;
  }
  if (stream && !s->voice_api.tts_synthesize_stream) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "streaming audio is not supported by this voice lane build");
    return;
  }

  // Supertonic runs on the CPU. Qwen3-TTS runs its talker on Metal beside
  // the chat lane: it loads only when the process's Metal allocations leave
  // room (otherwise 503) and waits while image or video work holds the GPU
  // (heavy_begin unloads it).
  qv_tts *engine = s->tts_engines[slot];
  const char *device = tts_device(s, engine);
  progress_start(r->request_id, "Synthesizing speech");
  progress_cb("Synthesizing speech", 0, 0, 0.25f, (void *)r->request_id);
  char error[512] = {0};
  // Supertonic has one voice: OpenAI clients send names such as "alloy".
  int native = !strcmp(device, "metal");
  if (stream) {
    speech_stream_ctx sc = {.c = c, .as_pcm = as_pcm};
    qv_tts_stream_stats stats = {0};
    int cold = native ? speech_begin(s, engine) : 0;
    int rc = s->voice_api.tts_synthesize_stream(
        engine, input, native ? voice : NULL, native ? language : NULL,
        speech_stream_cb, &sc, &stats, error, sizeof error);
    if (native)
      speech_end(s, cold);
    progress_finish(r->request_id);
    if (rc == QV_TTS_CANCELLED) {
      say("tts stream %s cancelled after %.2fs audio (%zu bytes %s, %s)",
          s->cfg->tts_models[slot].name, stats.duration_s, sc.bytes_sent,
          as_pcm ? "PCM" : "WAV", device);
    } else if (rc) {
      say("tts stream request failed: %s", error);
      if (!sc.headers_sent) {
        int status = rc == QV_TTS_NO_MEMORY ? 503 : rc == QV_TTS_BAD_REQUEST ? 400 : 500;
        respond_error(c, status, status == 500 ? "server_error" : "invalid_request_error", NULL,
                      error[0] ? error : "speech synthesis failed");
      }
      // If headers were already sent, close without the terminating 0-chunk so
      // the client detects an incomplete stream rather than a clean truncation.
    } else if (!sc.headers_sent) {
      respond_error(c, 500, "server_error", NULL, "empty speech synthesis output");
    } else {
      send_all(c, "0\r\n\r\n", 5);
      say("tts stream %s %.2fs audio (first audio %.2fs) in %.2fs (%zu bytes %s, %s)",
          s->cfg->tts_models[slot].name, stats.duration_s, stats.first_audio_s,
          stats.total_s, sc.bytes_sent, as_pcm ? "PCM" : "WAV", device);
    }
    json_decref(body);
    return;
  }

  qv_tts_result tres = {0};
  int cold = native ? speech_begin(s, engine) : 0;
  int rc = s->voice_api.tts_synthesize_voice_lang_wav
               ? s->voice_api.tts_synthesize_voice_lang_wav(
                     engine, input, native ? voice : NULL, native ? language : NULL,
                     &tres, error, sizeof error)
               : s->voice_api.tts_synthesize_voice_wav
                     ? s->voice_api.tts_synthesize_voice_wav(
                           engine, input, native ? voice : NULL, &tres, error, sizeof error)
                     : s->voice_api.tts_synthesize_wav(engine, input, &tres, error, sizeof error);
  if (native)
    speech_end(s, cold);
  progress_finish(r->request_id);
  json_decref(body);
  if (rc) {
    say("tts request failed: %s", error);
    int status = rc == QV_TTS_NO_MEMORY ? 503 : rc == QV_TTS_BAD_REQUEST ? 400 : 500;
    respond_error(c, status, status == 500 ? "server_error" : "invalid_request_error", NULL,
                  error[0] ? error : "speech synthesis failed");
    return;
  }
  if (as_json) {
    char *b64 = qm_base64_encode(tres.wav_data, tres.wav_len);
    if (!b64) {
      s->voice_api.tts_result_free(&tres);
      respond_error(c, 500, "server_error", NULL, "out of memory encoding WAV");
      return;
    }
    json_t *resp = json_pack(
        "{s:s,s:s,s:{s:i,s:f,s:f}}", "model", s->cfg->tts_models[slot].name,
        "audio_b64", b64, "quench", "sample_rate", (int)tres.sample_rate,
        "duration_s", tres.duration_s, "total_s", tres.total_s);
    respond_json(c, 200, resp);
    free(b64);
  } else if (as_pcm) {
    if (tres.wav_len <= 44) {
      s->voice_api.tts_result_free(&tres);
      respond_error(c, 500, "server_error", NULL, "empty PCM output");
      return;
    }
    respond(c, 200, "audio/pcm", (const char *)tres.wav_data + 44, tres.wav_len - 44);
  } else {
    respond(c, 200, "audio/wav", (const char *)tres.wav_data, tres.wav_len);
  }
  say("tts %s %.2fs audio in %.2fs (%zu bytes %s, %s)",
      s->cfg->tts_models[slot].name, tres.duration_s, tres.total_s,
      as_pcm ? tres.wav_len - 44 : tres.wav_len, as_pcm ? "PCM" : "WAV", device);
  s->voice_api.tts_result_free(&tres);
}

typedef struct {
  int text; // response_format "text"
  char error[256];
} transcript_form;

// Reads or refuses a field of a transcription request. The recognizer takes no
// prompt and is told that the speech is English (src/qwen_asr.c).
static void transcript_field(void *ctx, const char *name, const uint8_t *data, size_t len) {
  transcript_form *f = ctx;
  char value[64];
  snprintf(value, sizeof value, "%.*s", (int)(len < sizeof value ? len : sizeof value - 1),
           (const char *)data);
  if (!len || f->error[0])
    return;
  if (!strcmp(name, "response_format")) {
    f->text = !strcmp(value, "text");
    if (!f->text && strcmp(value, "json"))
      snprintf(f->error, sizeof f->error, "response_format must be \"json\" or \"text\"");
  } else if (!strcmp(name, "language")) {
    if (strcasecmp(value, "en") && strcasecmp(value, "eng") && strcasecmp(value, "english") &&
        strncasecmp(value, "en-", 3) && strncasecmp(value, "en_", 3))
      snprintf(f->error, sizeof f->error, "language must be \"en\": only English is recognized");
  } else if (!strcmp(name, "stream")) {
    if (strcasecmp(value, "false") && strcmp(value, "0"))
      snprintf(f->error, sizeof f->error, "stream is not supported for transcriptions");
  } else if (!strcmp(name, "prompt") || !strcmp(name, "include") || !strcmp(name, "include[]") ||
             !strcmp(name, "timestamp_granularities") ||
             !strcmp(name, "timestamp_granularities[]")) {
    snprintf(f->error, sizeof f->error, "%s is not supported for transcriptions", name);
  }
}

void audio_transcriptions(server *s, connection *c, const request *r) {
  if (!s->cfg->asr_model_count || !s->voice_api.asr_transcribe_wav) {
    respond_error(c, 404, "invalid_request_error", "no_asr_model",
                  "no ASR model configured; start quench-server with --asr-model");
    return;
  }
  const uint8_t *wav = NULL;
  size_t wav_len = 0;
  uint8_t *owned_wav = NULL;
  char req_model[256] = {0};
  transcript_form form = {0};

  const char *ct = r->content_type ? r->content_type : "";
  if (strncasecmp(ct, "multipart/form-data", 19) == 0) {
    if (qm_multipart_extract(ct, (const uint8_t *)r->body, r->body_len, &wav,
                             &wav_len, req_model, sizeof req_model, transcript_field, &form)) {
      respond_error(c, 400, "invalid_request_error", NULL,
                    "multipart/form-data request requires a non-empty \"file\" WAV part");
      return;
    }
  } else if (r->body_len >= 12 && memcmp(r->body, "RIFF", 4) == 0 &&
             memcmp(r->body + 8, "WAVE", 4) == 0) {
    wav = (const uint8_t *)r->body;
    wav_len = r->body_len;
  } else {
    json_error_t je;
    json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
    if (!json_is_object(body)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "expected audio/wav, multipart/form-data (file), or JSON {\"audio_b64\":...}");
      return;
    }
    const char *m = json_string_value(json_object_get(body, "model"));
    if (m)
      snprintf(req_model, sizeof req_model, "%s", m);
    const char *name;
    json_t *v;
    json_object_foreach(body, name, v) {
      const char *value = json_is_string(v)     ? json_string_value(v)
                          : json_is_boolean(v)  ? (json_is_true(v) ? "true" : "false")
                          : json_array_size(v)  ? "[]"
                                                : "";
      transcript_field(&form, name, (const uint8_t *)value, strlen(value));
    }
    const char *b64 = json_string_value(json_object_get(body, "audio_b64"));
    if (!b64 || !*b64 ||
        qm_base64_decode(b64, strlen(b64), &owned_wav, &wav_len) || !wav_len) {
      json_decref(body);
      free(owned_wav);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "invalid or missing audio_b64 field");
      return;
    }
    json_decref(body);
    wav = owned_wav;
  }

  if (form.error[0]) {
    free(owned_wav);
    respond_error(c, 400, "invalid_request_error", NULL, form.error);
    return;
  }
  uint32_t slot = 0;
  if (req_model[0]) {
    int idx = find_media_slot(s->cfg->asr_models, s->cfg->asr_model_count, req_model);
    if (idx < 0) {
      free(owned_wav);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "ASR model not found");
      return;
    }
    slot = (uint32_t)idx;
  }

  progress_start(r->request_id, "Transcribing audio");
  progress_cb("Transcribing audio", 0, 0, 0.25f, (void *)r->request_id);
  qv_asr_result ares = {0};
  char error[512] = {0};
  int rc = s->voice_api.asr_transcribe_wav(s->asr_engines[slot], wav, wav_len,
                                           &ares, error, sizeof error);
  progress_finish(r->request_id);
  free(owned_wav);
  if (rc) {
    say("asr request failed: %s", error);
    respond_error(c, 400, "invalid_request_error", NULL,
                  error[0] ? error : "transcription failed");
    return;
  }
  if (form.text)
    respond(c, 200, "text/plain; charset=utf-8", ares.text, strlen(ares.text));
  else
    respond_json(c, 200,
                 json_pack("{s:s,s:s,s:{s:f,s:f}}", "text", ares.text, "model",
                           s->cfg->asr_models[slot].name, "quench", "audio_s", ares.audio_s,
                           "total_s", ares.total_s));
  say("asr %s %.2fs audio in %.2fs (cpu): \"%s\"",
      s->cfg->asr_models[slot].name, ares.audio_s, ares.total_s, ares.text);
  s->voice_api.asr_result_free(&ares);
}

void videos_generations(server *s, connection *c, const request *r) {
  if (!s->cfg->video_model_count || !s->media_bin[0]) {
    respond_error(c, 404, "invalid_request_error", "no_video_model",
                  "no video model configured; start quench-server with --video-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *prompt = json_string_value(json_object_get(body, "prompt"));
  if (!prompt || !*prompt || strlen(prompt) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "prompt must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->video_models, s->cfg->video_model_count,
                              requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "video model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  int w = 768, h = 512;
  json_t *sz = json_object_get(body, "size");
  if (sz) {
    if (!json_is_string(sz) ||
        parse_size_str(json_string_value(sz), 256, 768, 32, &w, &h)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 32 in 256..768");
      return;
    }
  }
  json_t *wv = json_object_get(body, "width");
  json_t *hv = json_object_get(body, "height");
  if (wv || hv) {
    if (!json_is_integer(wv) || !json_is_integer(hv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must both be integers");
      return;
    }
    long wl = json_integer_value(wv), hl = json_integer_value(hv);
    if (wl < 256 || wl > 768 || (wl % 32) != 0 || hl < 256 || hl > 768 ||
        (hl % 32) != 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must be multiples of 32 in 256..768");
      return;
    }
    w = (int)wl;
    h = (int)hl;
  }
  int seconds = 2;
  json_t *sec_v = json_object_get(body, "seconds");
  if (sec_v) {
    if (!json_is_integer(sec_v) || json_integer_value(sec_v) < 1 ||
        json_integer_value(sec_v) > 4) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seconds must be an integer from 1 to 4");
      return;
    }
    seconds = (int)json_integer_value(sec_v);
  }
  char quality[16] = "balanced";
  json_t *qv = json_object_get(body, "quality");
  if (qv) {
    const char *qs = json_string_value(qv);
    if (!qs || (strcmp(qs, "fast") && strcmp(qs, "balanced") &&
                strcmp(qs, "high"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "quality must be fast, balanced, or high");
      return;
    }
    snprintf(quality, sizeof quality, "%s", qs);
  }
  const char *default_q6 =
      s->video_has_mlx_q6[slot]
          ? "mlx-q6"
          : (s->video_has_mlx_q4[slot] ? "mlx-q4" : "auto");
  const char *default_q4 =
      s->video_has_mlx_q4[slot]
          ? "mlx-q4"
          : (s->video_has_mlx_q6[slot] ? "mlx-q6" : "auto");
  char sampler[32];
  snprintf(sampler, sizeof sampler, "%s",
           strcmp(quality, "fast") == 0 ? default_q4 : default_q6);
  json_t *smp = json_object_get(body, "sampler");
  if (smp) {
    const char *sv = json_string_value(smp);
    if (!sv || (strcmp(sv, "auto") && strcmp(sv, "mlx-q4") &&
                strcmp(sv, "mlx-q6") && strcmp(sv, "mlx-mixed") &&
                strcmp(sv, "sd"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "sampler must be auto, mlx-q4, mlx-q6, mlx-mixed, or sd");
      return;
    }
    snprintf(sampler, sizeof sampler, "%s", sv);
  }
  int can_two_stage = s->video_has_upscaler[slot] &&
                      strcmp(sampler, "sd") != 0 && (w % 64) == 0 &&
                      (h % 64) == 0;
  int two_stage = 0;
  if (strcmp(quality, "fast") == 0)
    two_stage = can_two_stage;
  else if (strcmp(quality, "balanced") == 0)
    two_stage = can_two_stage && (w > 512 || h > 512);
  else
    two_stage = 0; // "high": full-resolution single-stage sampling
  json_t *ts_v = json_object_get(body, "two_stage");
  if (ts_v) {
    if (!json_is_boolean(ts_v)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "two_stage must be boolean");
      return;
    }
    two_stage = json_is_true(ts_v);
  }
  if (two_stage && ((w % 64) != 0 || (h % 64) != 0)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "two_stage requires width and height to be multiples of 64");
    return;
  }
  uint64_t seed = ((uint64_t)arc4random() << 32) | arc4random();
  json_t *seed_v = json_object_get(body, "seed");
  if (seed_v) {
    if (!json_is_integer(seed_v) || json_integer_value(seed_v) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seed must be a non-negative integer");
      return;
    }
    seed = (uint64_t)json_integer_value(seed_v);
  }
  int raw_mp4 = 0;
  json_t *rf = json_object_get(body, "response_format");
  if (rf) {
    const char *fmt = json_string_value(rf);
    if (!fmt || (strcmp(fmt, "b64_json") && strcmp(fmt, "mp4"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "response_format must be \"b64_json\" or \"mp4\"");
      return;
    }
    raw_mp4 = !strcmp(fmt, "mp4");
  }

  // Optional I2V conditioning: either explicit base64 image ("image_b64") or
  // one-shot first-frame generation via the image lane ("init_image").
  json_t *img_b64_v = json_object_get(body, "image_b64");
  if (img_b64_v && json_is_null(img_b64_v))
    img_b64_v = NULL;
  if (img_b64_v &&
      (!json_is_string(img_b64_v) || !*json_string_value(img_b64_v))) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "image_b64 must be a non-empty base64 string");
    return;
  }
  int use_init_image = 0;
  const char *init_image_req = NULL;
  json_t *init_v = json_object_get(body, "init_image");
  if (init_v && !json_is_null(init_v)) {
    if (json_is_boolean(init_v)) {
      use_init_image = json_is_true(init_v);
    } else if (json_is_string(init_v) && *json_string_value(init_v)) {
      use_init_image = 1;
      init_image_req = json_string_value(init_v);
    } else {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "init_image must be boolean or an image model name");
      return;
    }
  }
  if (img_b64_v && use_init_image) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "specify either image_b64 or init_image, not both");
    return;
  }
  const char *img_prompt = prompt;
  json_t *ip_v = json_object_get(body, "image_prompt");
  if (ip_v && !json_is_null(ip_v)) {
    const char *ips = json_string_value(ip_v);
    if (!ips || !*ips || strlen(ips) > 8192) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_prompt must be a non-empty string up to 8192 bytes");
      return;
    }
    img_prompt = ips;
  }
  uint64_t img_seed = seed;
  json_t *is_v = json_object_get(body, "image_seed");
  if (is_v && !json_is_null(is_v)) {
    if (!json_is_integer(is_v) || json_integer_value(is_v) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_seed must be a non-negative integer");
      return;
    }
    img_seed = (uint64_t)json_integer_value(is_v);
  }
  int return_first_frame = 0;
  json_t *rff_v = json_object_get(body, "return_first_frame");
  if (rff_v && !json_is_null(rff_v)) {
    if (!json_is_boolean(rff_v)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "return_first_frame must be boolean");
      return;
    }
    return_first_frame = json_is_true(rff_v);
  }

  uint32_t img_slot = 0;
  char init_model_name[128] = {0};
  if (use_init_image) {
    if (!s->cfg->image_model_count || !s->image_api.generate_png) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "no_image_model",
                    "init_image requires an image model (--image-model)");
      return;
    }
    if (init_image_req) {
      int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                                init_image_req);
      if (idx < 0) {
        json_decref(body);
        respond_error(c, 404, "invalid_request_error", "model_not_found",
                      "init_image model not found");
        return;
      }
      img_slot = (uint32_t)idx;
    }
    snprintf(init_model_name, sizeof init_model_name, "%s",
             s->cfg->image_models[img_slot].name);
  }

  char tmp_i2v[256] = {0};
  char *first_frame_b64 = NULL;
  double first_frame_s = 0.0;
  char error[512] = {0};

  if (img_b64_v) {
    const char *b64_in = json_string_value(img_b64_v);
    if (strncmp(b64_in, "data:", 5) == 0) {
      const char *comma = strstr(b64_in, ";base64,");
      if (comma)
        b64_in = comma + 8;
    }
    uint8_t *dec = NULL;
    size_t dec_len = 0;
    if (qm_base64_decode(b64_in, strlen(b64_in), &dec, &dec_len) ||
        dec_len == 0 || dec_len > (32u << 20)) {
      free(dec);
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_b64 is not valid base64 image data");
      return;
    }
    snprintf(tmp_i2v, sizeof tmp_i2v, "/tmp/quench-i2v-%d-%08x%08x.png",
             (int)getpid(), arc4random(), arc4random());
    int nrc =
        qm_normalize_png_to_file(dec, dec_len, w, h, tmp_i2v, error, sizeof error);
    free(dec);
    if (nrc) {
      unlink(tmp_i2v);
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    error[0] ? error : "failed to decode image_b64");
      return;
    }
    progress_start(r->request_id, "Preparing video model");
  } else if (use_init_image) {
    progress_start(r->request_id, "Generating first frame");
    qi_request qreq = {
        .prompt = img_prompt,
        .width = w,
        .height = h,
        .seed = img_seed,
        .has_seed = 1,
        .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
        .progress_user = (void *)r->request_id,
    };
    qi_engine *ieng = s->image_engines[img_slot];
    uint64_t base_est = s->image_api.estimated_bytes(ieng);
    heavy_begin(s);
    ql_acquire(&s->lanes, QL_LANE_IMAGE, base_est);
    qi_result qres = {0};
    int irc = s->image_api.generate_png(ieng, &qreq, &qres, error, sizeof error);
    int still_loaded = s->image_api.is_loaded(ieng);
    ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0,
               still_loaded);
    heavy_end(s);
    if (irc) {
      progress_finish(r->request_id);
      json_decref(body);
      say("video init_image (%s) failed: %s", init_model_name, error);
      respond_error(c, 500, "server_error", NULL,
                    error[0] ? error : "first frame generation failed");
      return;
    }
    first_frame_s = qres.total_s;
    snprintf(tmp_i2v, sizeof tmp_i2v, "/tmp/quench-i2v-%d-%08x%08x.png",
             (int)getpid(), arc4random(), arc4random());
    int write_ok = 0;
    FILE *pf = fopen(tmp_i2v, "wb");
    if (pf) {
      size_t nw = fwrite(qres.png_data, 1, qres.png_len, pf);
      if (fclose(pf) == 0 && nw == qres.png_len)
        write_ok = 1;
    }
    if (!write_ok) {
      unlink(tmp_i2v);
      s->image_api.result_free(&qres);
      progress_finish(r->request_id);
      json_decref(body);
      respond_error(c, 500, "server_error", NULL,
                    "failed writing temporary first frame PNG");
      return;
    }
    if (return_first_frame && !raw_mp4)
      first_frame_b64 = qm_base64_encode(qres.png_data, qres.png_len);
    s->image_api.result_free(&qres);
    if (valid_progress_id(r->request_id))
      progress_cb("Preparing video model", 0, 0, 0.10f, (void *)r->request_id);
  } else {
    progress_start(r->request_id, "Preparing video model");
  }

  qm_video_request vreq = {
      .media_bin = s->media_bin,
      .model_dir = s->cfg->video_models[slot].dir,
      .prompt = prompt,
      .image_path = tmp_i2v[0] ? tmp_i2v : NULL,
      .sampler = sampler,
      .width = w,
      .height = h,
      .seconds = seconds,
      .two_stage = two_stage,
      .seed = seed,
      .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
      .progress_user = (void *)r->request_id};

  // LTX-2.5 22B DiT + Gemma prompt encoder needs ~28 GiB (q4) or ~34 GiB (q6).
  // Subprocess exit releases 100% of GPU memory back to macOS on completion.
  uint64_t vid_est = (!strcmp(sampler, "mlx-q6") || !strcmp(sampler, "mlx-mixed"))
                         ? (34ull << 30)
                         : (28ull << 30);
  heavy_begin(s);
  ql_acquire(&s->lanes, QL_LANE_VIDEO, vid_est);
  qm_video_result vres = {0};
  int left = client_left(c, 1);
  int rc = left ? -1 : qm_video_generate(&vreq, &vres, error, sizeof error);
  if (tmp_i2v[0])
    unlink(tmp_i2v);
  progress_finish(r->request_id);
  ql_release(&s->lanes, QL_LANE_VIDEO, 0, 0);
  heavy_end(s);
  json_decref(body);

  if (left) {
    free(first_frame_b64);
    say("dropped a video request: the client left");
    return;
  }
  if (rc) {
    free(first_frame_b64);
    say("video request failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "video generation failed");
    return;
  }
  int is_i2v = tmp_i2v[0] != 0;
  if (raw_mp4) {
    respond(c, 200, "video/mp4", (const char *)vres.mp4_data, vres.mp4_len);
  } else {
    char *b64 = qm_base64_encode(vres.mp4_data, vres.mp4_len);
    if (!b64) {
      free(first_frame_b64);
      qm_video_result_free(&vres);
      respond_error(c, 500, "server_error", NULL, "out of memory encoding MP4");
      return;
    }
    json_t *meta = json_pack(
        "{s:I,s:i,s:i,s:i,s:s,s:s,s:b,s:b,s:f}", "seed", (json_int_t)vres.seed,
        "width", vres.width, "height", vres.height, "seconds", vres.seconds,
        "quality", quality, "sampler", sampler, "two_stage", vres.two_stage,
        "i2v", is_i2v, "total_s", vres.total_s + first_frame_s);
    if (init_model_name[0]) {
      json_object_set_new(meta, "init_image_model",
                          json_string(init_model_name));
      json_object_set_new(meta, "first_frame_s", json_real(first_frame_s));
      json_object_set_new(meta, "video_s", json_real(vres.total_s));
    }
    if (first_frame_b64)
      json_object_set_new(meta, "first_frame_b64", json_string(first_frame_b64));
    json_t *resp =
        json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                  "model", s->cfg->video_models[slot].name, "data", "b64_json",
                  b64, "quench", meta);
    respond_json(c, 200, resp);
    free(b64);
  }
  free(first_frame_b64);
  if (init_model_name[0]) {
    say("video %s %dx%d %ds (%s/%s%s, init=%s %.2fs + video %.2fs) seed %llu (%zu bytes MP4)",
        s->cfg->video_models[slot].name, vres.width, vres.height, vres.seconds,
        quality, sampler, vres.two_stage ? ", two-stage" : "", init_model_name,
        first_frame_s, vres.total_s, (unsigned long long)vres.seed,
        vres.mp4_len);
  } else {
    say("video %s %dx%d %ds (%s/%s%s%s) seed %llu total %.2fs (%zu bytes MP4)",
        s->cfg->video_models[slot].name, vres.width, vres.height, vres.seconds,
        quality, sampler, vres.two_stage ? ", two-stage" : "",
        is_i2v ? ", i2v" : "", (unsigned long long)vres.seed, vres.total_s,
        vres.mp4_len);
  }
  qm_video_result_free(&vres);
}

