// Pure-CPU concurrency & GPU memory budget tests for src/server_lanes.c.
#include "../src/server_lanes.h"
#include "../src/server_media.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <assert.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static atomic_int g_llm_evicts;
static atomic_int g_img_evicts;

static void on_llm_evict(void *ctx) {
  (void)ctx;
  atomic_fetch_add(&g_llm_evicts, 1);
}

static void on_img_evict(void *ctx) {
  (void)ctx;
  atomic_fetch_add(&g_img_evicts, 1);
}

// --- Test 1: Two small lanes execute simultaneously within budget ---

typedef struct {
  ql_coordinator *c;
  ql_lane lane;
  uint64_t bytes;
  atomic_int *in_flight;
  atomic_int *max_in_flight;
  int overlapped;
} overlap_arg;

static void *overlap_worker(void *p) {
  overlap_arg *a = p;
  a->overlapped = ql_acquire(a->c, a->lane, a->bytes);
  int cur = atomic_fetch_add(a->in_flight, 1) + 1;
  int prev = atomic_load(a->max_in_flight);
  while (cur > prev &&
         !atomic_compare_exchange_weak(a->max_in_flight, &prev, cur))
    ;
  // Hold the lane briefly so both threads are guaranteed to overlap.
  usleep(60000);
  atomic_fetch_sub(a->in_flight, 1);
  ql_release(a->c, a->lane, a->bytes, 1);
  return NULL;
}

static void test_concurrent_small_lanes(void) {
  const uint64_t GiB = 1ull << 30;
  ql_coordinator c;
  assert(ql_init(&c, 32 * GiB) == 0);
  atomic_store(&g_llm_evicts, 0);
  atomic_store(&g_img_evicts, 0);
  ql_set_evict(&c, QL_LANE_LLM, on_llm_evict, NULL);
  ql_set_evict(&c, QL_LANE_IMAGE, on_img_evict, NULL);

  atomic_int in_flight = 0, max_in_flight = 0;
  overlap_arg llm = {&c, QL_LANE_LLM, 4 * GiB, &in_flight, &max_in_flight, 0};
  overlap_arg img = {&c, QL_LANE_IMAGE, 16 * GiB, &in_flight, &max_in_flight, 0};

  pthread_t t1, t2;
  assert(pthread_create(&t1, NULL, overlap_worker, &llm) == 0);
  assert(pthread_create(&t2, NULL, overlap_worker, &img) == 0);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);

  assert(atomic_load(&max_in_flight) == 2);
  assert(llm.overlapped || img.overlapped);
  assert(atomic_load(&g_llm_evicts) == 0);
  assert(atomic_load(&g_img_evicts) == 0);

  ql_snapshot snap;
  ql_get_snapshot(&c, &snap);
  assert(snap.concurrent_overlaps >= 1);
  assert(snap.evictions == 0);
  assert(snap.lanes[QL_LANE_LLM].loaded == 1);
  assert(snap.lanes[QL_LANE_LLM].resident_bytes == 4 * GiB);
  assert(snap.lanes[QL_LANE_IMAGE].loaded == 1);
  assert(snap.lanes[QL_LANE_IMAGE].resident_bytes == 16 * GiB);

  // Now switch LLM to a 28 GiB model -> must evict idle 16 GiB image lane.
  int ov = ql_acquire(&c, QL_LANE_LLM, 28 * GiB);
  assert(ov == 0);
  assert(atomic_load(&g_img_evicts) == 1);
  assert(atomic_load(&g_llm_evicts) == 0);
  ql_release(&c, QL_LANE_LLM, 28 * GiB, 1);

  ql_get_snapshot(&c, &snap);
  assert(snap.evictions == 1);
  assert(snap.lanes[QL_LANE_LLM].loaded == 1);
  assert(snap.lanes[QL_LANE_LLM].resident_bytes == 28 * GiB);
  assert(snap.lanes[QL_LANE_IMAGE].loaded == 0);
  assert(snap.lanes[QL_LANE_IMAGE].resident_bytes == 0);

  ql_destroy(&c);
}

// --- Test 2: Over-budget lane waits for active conflicting lane, then evicts ---

typedef struct {
  ql_coordinator *c;
  ql_lane lane;
  uint64_t bytes;
  atomic_int *in_flight;
  atomic_int *max_in_flight;
  int sleep_us;
} excl_arg;

static void *excl_worker(void *p) {
  excl_arg *a = p;
  ql_acquire(a->c, a->lane, a->bytes);
  int cur = atomic_fetch_add(a->in_flight, 1) + 1;
  int prev = atomic_load(a->max_in_flight);
  while (cur > prev &&
         !atomic_compare_exchange_weak(a->max_in_flight, &prev, cur))
    ;
  usleep((useconds_t)a->sleep_us);
  atomic_fetch_sub(a->in_flight, 1);
  ql_release(a->c, a->lane, a->bytes, 1);
  return NULL;
}

static void test_over_budget_drains_and_evicts(void) {
  const uint64_t GiB = 1ull << 30;
  ql_coordinator c;
  assert(ql_init(&c, 32 * GiB) == 0);
  atomic_store(&g_llm_evicts, 0);
  atomic_store(&g_img_evicts, 0);
  ql_set_evict(&c, QL_LANE_LLM, on_llm_evict, NULL);
  ql_set_evict(&c, QL_LANE_IMAGE, on_img_evict, NULL);

  atomic_int in_flight = 0, max_in_flight = 0;
  // 28 GiB + 16 GiB = 44 GiB > 32 GiB -> must serialize and evict, never overlap.
  excl_arg llm = {&c, QL_LANE_LLM, 28 * GiB, &in_flight, &max_in_flight, 40000};
  excl_arg img = {&c, QL_LANE_IMAGE, 16 * GiB, &in_flight, &max_in_flight, 40000};

  pthread_t t1, t2;
  assert(pthread_create(&t1, NULL, excl_worker, &llm) == 0);
  assert(pthread_create(&t2, NULL, excl_worker, &img) == 0);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);

  assert(atomic_load(&max_in_flight) == 1);
  assert(atomic_load(&g_llm_evicts) + atomic_load(&g_img_evicts) == 1);
  ql_destroy(&c);
}

// --- Test 3: Single model larger than budget still runs when alone ---

static void test_single_large_model_alone(void) {
  const uint64_t GiB = 1ull << 30;
  ql_coordinator c;
  assert(ql_init(&c, 16 * GiB) == 0);
  assert(ql_acquire(&c, QL_LANE_LLM, 28 * GiB) == 0);
  ql_release(&c, QL_LANE_LLM, 28 * GiB, 1);
  ql_destroy(&c);
}

// --- Test 4: Strict exclusive mode (budget = 0) and keep-warm idle try ---

static void test_strict_exclusive_and_idle_try(void) {
  const uint64_t GiB = 1ull << 30;
  ql_coordinator c;
  assert(ql_init(&c, 0) == 0);
  atomic_store(&g_llm_evicts, 0);
  atomic_store(&g_img_evicts, 0);
  ql_set_evict(&c, QL_LANE_LLM, on_llm_evict, NULL);
  ql_set_evict(&c, QL_LANE_IMAGE, on_img_evict, NULL);

  // Idle try fails before loaded.
  assert(ql_try_acquire_idle(&c, QL_LANE_LLM) == 0);
  ql_mark_loaded(&c, QL_LANE_LLM, 4 * GiB);
  assert(ql_try_acquire_idle(&c, QL_LANE_LLM) == 1);
  // Second try fails while busy.
  assert(ql_try_acquire_idle(&c, QL_LANE_LLM) == 0);
  ql_release_idle(&c, QL_LANE_LLM);

  // Even small image lane evicts LLM when budget == 0.
  assert(ql_acquire(&c, QL_LANE_IMAGE, 2 * GiB) == 0);
  assert(atomic_load(&g_llm_evicts) == 1);
  ql_release(&c, QL_LANE_IMAGE, 0, 0);
  ql_destroy(&c);
}

// --- Test 5: Three-lane video eviction clears both co-resident LLM & Image ---

static void test_three_lane_video_eviction(void) {
  const uint64_t GiB = 1ull << 30;
  ql_coordinator c;
  assert(ql_init(&c, 32 * GiB) == 0);
  atomic_store(&g_llm_evicts, 0);
  atomic_store(&g_img_evicts, 0);
  ql_set_evict(&c, QL_LANE_LLM, on_llm_evict, NULL);
  ql_set_evict(&c, QL_LANE_IMAGE, on_img_evict, NULL);

  ql_mark_loaded(&c, QL_LANE_LLM, 8 * GiB);
  ql_mark_loaded(&c, QL_LANE_IMAGE, 16 * GiB);

  // Requesting a 28 GiB LTX-2.5 video lane must evict BOTH LLM (8) and Image (16).
  assert(ql_acquire(&c, QL_LANE_VIDEO, 28 * GiB) == 0);
  assert(atomic_load(&g_llm_evicts) == 1);
  assert(atomic_load(&g_img_evicts) == 1);
  ql_release(&c, QL_LANE_VIDEO, 0, 0);

  ql_snapshot snap;
  ql_get_snapshot(&c, &snap);
  assert(snap.evictions == 2);
  assert(snap.lanes[QL_LANE_LLM].loaded == 0);
  assert(snap.lanes[QL_LANE_IMAGE].loaded == 0);
  assert(snap.lanes[QL_LANE_VIDEO].loaded == 0);
  ql_destroy(&c);
}

// --- Test 6: Base64 round-trip and multipart/form-data WAV extraction ---

static void test_media_helpers(void) {
  const uint8_t sample[] = {0x52, 0x49, 0x46, 0x46, 0x00, 0xff, 0x7f, 0x80, 0x01};
  char *b64 = qm_base64_encode(sample, sizeof sample);
  assert(b64 != NULL);
  uint8_t *dec = NULL;
  size_t dec_len = 0;
  assert(qm_base64_decode(b64, strlen(b64), &dec, &dec_len) == 0);
  assert(dec_len == sizeof sample && memcmp(dec, sample, sizeof sample) == 0);
  free(b64);
  free(dec);

  const char *ct = "multipart/form-data; boundary=----QuenchBound123";
  const char mp[] =
      "------QuenchBound123\r\n"
      "Content-Disposition: form-data; name=\"model\"\r\n\r\n"
      "qwen3-asr\r\n"
      "------QuenchBound123\r\n"
      "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
      "Content-Type: audio/wav\r\n\r\n"
      "RIFF\x24\x00\x00\x00WAVEfmt \r\n"
      "------QuenchBound123--\r\n";
  const uint8_t *file_ptr = NULL;
  size_t file_len = 0;
  char model[64] = {0};
  assert(qm_multipart_extract(ct, (const uint8_t *)mp, sizeof mp - 1, &file_ptr,
                              &file_len, model, sizeof model, NULL, NULL) == 0);
  assert(strcmp(model, "qwen3-asr") == 0);
  assert(file_len == 16 && memcmp(file_ptr, "RIFF", 4) == 0);
}

// The video child gets its slot, a PATH with Homebrew and no descriptor of the
// server's. A script stands in for quench-media: its "video" says what it saw.
static void test_video_child(void) {
  char script[128], out[256] = "", error[512];
  snprintf(script, sizeof script, "/tmp/quench-video-test-%d.sh", (int)getpid());
  int kept = open("/dev/null", O_RDONLY); // no close-on-exec, as accept() leaves a client
  int high = fcntl(kept, F_DUPFD, 5); // sh keeps its own from 10 up
  assert(kept >= 0 && high >= 5 && high < 10);
  FILE *f = fopen(script, "w");
  assert(f != NULL);
  fprintf(f, "#!/bin/sh\n"
        "while [ \"$1\" != --output ]; do shift; done\n"
        "{ echo \"slot=$QUENCH_SLOT home=$HOME\"\n"
        "  case $PATH in */opt/homebrew/bin*) echo path=ok;; esac\n"
        "  (: <&%d) 2>/dev/null && echo leaked || echo closed; } > \"$2\"\n"
        "echo 'step 1/1' >&2\n"
        "[ \"$QUENCH_TEST_FAIL\" ] && { echo 'no such luck' >&2; exit 3; }\n"
        "exit 0\n", high);
  fclose(f);
  assert(!chmod(script, 0700));
  const char *old_path = getenv("PATH");
  char *path = strdup(old_path ? old_path : "/usr/bin:/bin");
  setenv("PATH", "/usr/bin:/bin", 1);
  setenv("QUENCH_SLOT", "shared", 1);
  qm_video_request req = {.media_bin = script, .model_dir = "/tmp", .prompt = "x",
                          .width = 512, .height = 512, .seconds = 1};
  qm_video_result video;
  int rc = qm_video_generate(&req, &video, error, sizeof error);
  if (rc)
    fprintf(stderr, "%s\n", error);
  assert(!rc && video.mp4_len < sizeof out);
  memcpy(out, video.mp4_data, video.mp4_len);
  qm_video_result_free(&video);
  char want[256];
  snprintf(want, sizeof want, "slot=exclusive home=%s\npath=ok\nclosed\n", getenv("HOME"));
  if (strcmp(out, want))
    fprintf(stderr, "the child saw %s", out);
  assert(!strcmp(out, want));
  // Its last words and its exit status come back.
  setenv("QUENCH_TEST_FAIL", "1", 1);
  assert(qm_video_generate(&req, &video, error, sizeof error) &&
         strstr(error, "exit 3") && strstr(error, "no such luck"));
  unsetenv("QUENCH_TEST_FAIL");
  assert(!strcmp(getenv("QUENCH_SLOT"), "shared") && !strcmp(getenv("PATH"), "/usr/bin:/bin"));
  unlink(script);
  assert(qm_video_generate(&req, &video, error, sizeof error) && strstr(error, script));
  setenv("PATH", path, 1);
  unsetenv("QUENCH_SLOT");
  free(path);
  close(kept);
  close(high);
}

// --- Test 7: I2V image normalization (aspect-ratio center-crop + resize) ---

static uint32_t read_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
         ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void test_normalize_png(void) {
  CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  assert(cs != NULL);
  CGContextRef ctx = CGBitmapContextCreate(
      NULL, 100, 50, 8, 100 * 4, cs,
      kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
  assert(ctx != NULL);
  CGContextSetRGBFillColor(ctx, 0.8, 0.2, 0.1, 1.0);
  CGContextFillRect(ctx, CGRectMake(0, 0, 100, 50));
  CGImageRef img = CGBitmapContextCreateImage(ctx);
  assert(img != NULL);

  CFMutableDataRef png_buf = CFDataCreateMutable(kCFAllocatorDefault, 0);
  assert(png_buf != NULL);
  CGImageDestinationRef dst =
      CGImageDestinationCreateWithData(png_buf, CFSTR("public.png"), 1, NULL);
  assert(dst != NULL);
  CGImageDestinationAddImage(dst, img, NULL);
  assert(CGImageDestinationFinalize(dst));
  CFRelease(dst);
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);

  char tmp_path[128];
  snprintf(tmp_path, sizeof tmp_path, "/tmp/quench-norm-test-%d.png",
           (int)getpid());
  unlink(tmp_path);
  char err[256] = {0};
  assert(qm_normalize_png_to_file(CFDataGetBytePtr(png_buf),
                                  (size_t)CFDataGetLength(png_buf), 96, 64,
                                  tmp_path, err, sizeof err) == 0);
  CFRelease(png_buf);

  FILE *f = fopen(tmp_path, "rb");
  assert(f != NULL);
  uint8_t hdr[24];
  assert(fread(hdr, 1, sizeof hdr, f) == sizeof hdr);
  fclose(f);
  unlink(tmp_path);

  const uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  assert(memcmp(hdr, png_sig, 8) == 0);
  assert(memcmp(hdr + 12, "IHDR", 4) == 0);
  assert(read_be32(hdr + 16) == 96);
  assert(read_be32(hdr + 20) == 64);

  // Garbage bytes must fail cleanly with an error message.
  const uint8_t bad[] = {1, 2, 3, 4, 5, 6, 7, 8};
  err[0] = 0;
  assert(qm_normalize_png_to_file(bad, sizeof bad, 64, 64, tmp_path, err,
                                  sizeof err) != 0);
  assert(err[0] != 0);

  // A picture wider than anything here decodes is refused by its header.
  cs = CGColorSpaceCreateDeviceGray();
  ctx = CGBitmapContextCreate(NULL, 16385, 16, 8, 16385, cs, kCGImageAlphaNone);
  img = CGBitmapContextCreateImage(ctx);
  png_buf = CFDataCreateMutable(kCFAllocatorDefault, 0);
  dst = CGImageDestinationCreateWithData(png_buf, CFSTR("public.png"), 1, NULL);
  CGImageDestinationAddImage(dst, img, NULL);
  assert(CGImageDestinationFinalize(dst));
  CFRelease(dst);
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);
  assert(qm_normalize_png_to_file(CFDataGetBytePtr(png_buf), (size_t)CFDataGetLength(png_buf), 64,
                                  64, tmp_path, err, sizeof err) != 0);
  assert(strstr(err, "16384 pixels a side"));
  CFRelease(png_buf);
}

static void test_stage_owner(void) {
  ql_coordinator c;
  assert(ql_init(&c, 100) == 0);
  ql_mark_loaded(&c, QL_LANE_IMAGE, 20);
  ql_mark_loaded(&c, QL_LANE_LLM, 10);
  ql_acquire(&c, QL_LANE_DECISION, 5);
  ql_release(&c, QL_LANE_DECISION, 5, 1);
  assert(!ql_try_acquire_idle(&c, QL_LANE_LLM));
  ql_acquire(&c, QL_LANE_LLM, 10);
  ql_release(&c, QL_LANE_LLM, 10, 1);
  ql_snapshot snap;
  ql_get_snapshot(&c, &snap);
  assert(snap.evictions == 2 && !snap.lanes[QL_LANE_DECISION].loaded);
  assert(snap.lanes[QL_LANE_IMAGE].loaded && snap.lanes[QL_LANE_LLM].loaded);
  ql_destroy(&c);
}

int main(void) {
  test_stage_owner();
  test_concurrent_small_lanes();
  test_over_budget_drains_and_evicts();
  test_single_large_model_alone();
  test_strict_exclusive_and_idle_try();
  test_three_lane_video_eviction();
  test_media_helpers();
  test_normalize_png();
  test_video_child();
  puts("server_lanes_test: concurrent overlap, 3-lane eviction, base64, multipart, and I2V normalize passed");
  return 0;
}
