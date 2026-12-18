// NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout).
// Not part of the engine: loads synthetic expert codes written by
// tools/nemochonk_expert_layout.py and runs the latent MoE expert matvecs.
//
//   nemochonk_expert_layout verify DATA a|b MIX OUT.bin
//   nemochonk_expert_layout time   DATA a|b MIX        (prints one JSON line)
//
// MIX is 2, 3, 4 (every expert at that width) or ks33 (DATA/mix_ks33.u8).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { E = 512, HID = 4096, LAT = 768, TOPK = 10, REC = 5 };
enum { SB_PER_EXPERT = HID * (LAT / 128) * 2 + LAT * (HID / 128) * 2 };

typedef struct { uint32_t expert, first, count; } Work;

static void die(const char *m) { fprintf(stderr, "nemochonk_expert_layout: %s\n", m); exit(1); }

static const void *map_file(const char *path, size_t *size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  struct stat st;
  fstat(fd, &st);
  void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) die("mmap failed");
  *size = (size_t)st.st_size;
  return p;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {
  uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Ten distinct experts for one token.
static void route(uint32_t *ids) {
  for (int j = 0; j < TOPK; j++) {
    uint32_t e;
    int dup;
    do {
      e = (uint32_t)(rng() % E);
      dup = 0;
      for (int k = 0; k < j; k++) dup |= ids[k] == e;
    } while (dup);
    ids[j] = e;
  }
}

static int cmp_slot(const void *a, const void *b) {
  const uint32_t *x = a, *y = b;
  return x[0] != y[0] ? (x[0] < y[0] ? -1 : 1) : (x[1] < y[1] ? -1 : x[1] > y[1]);
}

// Group slots by expert: order[s] is the token-major slot at sorted position s.
static uint32_t plan(const uint32_t *ids, int slots, uint32_t *slot_token, uint32_t *order,
                     Work *works, int chunk) {
  uint32_t (*pairs)[2] = malloc(sizeof(uint32_t[2]) * (size_t)slots);
  for (int s = 0; s < slots; s++) { pairs[s][0] = ids[s]; pairs[s][1] = (uint32_t)s; }
  qsort(pairs, (size_t)slots, sizeof pairs[0], cmp_slot);
  uint32_t n = 0;
  for (int s = 0; s < slots;) {
    int end = s;
    while (end < slots && pairs[end][0] == pairs[s][0] && end - s < chunk) end++;
    works[n++] = (Work){pairs[s][0], (uint32_t)s, (uint32_t)(end - s)};
    s = end;
  }
  for (int s = 0; s < slots; s++) {
    order[s] = pairs[s][1];
    slot_token[s] = pairs[s][1] / TOPK;
  }
  free(pairs);
  return n;
}

static double median(double *v, int n) {
  for (int i = 1; i < n; i++)
    for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 5) die("usage: verify|time DATA a|b MIX [OUT]");
    const char *mode = argv[1], *data = argv[2], *layout = argv[3], *mixname = argv[4];
    int verify = !strcmp(mode, "verify");
    if (verify && argc < 6) die("verify needs OUT");
    int lb = !strcmp(layout, "b");
    if (!lb && strcmp(layout, "a")) die("layout is a or b");

    uint8_t bits[E];
    if (!strcmp(mixname, "ks33")) {
      char path[1024];
      snprintf(path, sizeof path, "%s/mix_ks33.u8", data);
      size_t n;
      const uint8_t *m = map_file(path, &n);
      if (n != E) die("mix file is not 512 bytes");
      memcpy(bits, m, E);
    } else {
      int b = atoi(mixname);
      if (b < 2 || b > 4) die("MIX is 2, 3, 4 or ks33");
      memset(bits, b, E);
    }

    // Pack the layer's experts into one code buffer and one scale buffer,
    // with a (bits, offsets) record per expert.
    const void *codes_src[5] = {0}, *sb_src[5] = {0};
    size_t total_words = 0;
    for (int e = 0; e < E; e++) total_words += (size_t)2 * HID * LAT * bits[e] / 32;
    for (int b = 2; b <= 4; b++) {
      int used = 0;
      for (int e = 0; e < E; e++) used |= bits[e] == b;
      if (!used) continue;
      char path[1024];
      size_t n;
      snprintf(path, sizeof path, "%s/q%d%s.codes", data, b, b == 3 ? (lb ? "b" : "a") : "");
      codes_src[b] = map_file(path, &n);
      if (n != (size_t)E * 2 * HID * LAT * b / 8) die("code file has the wrong size");
      snprintf(path, sizeof path, "%s/q%d.sb", data, b);
      sb_src[b] = map_file(path, &n);
      if (n != (size_t)E * SB_PER_EXPERT * 2) die("scale file has the wrong size");
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device");
    id<MTLBuffer> codes = [dev newBufferWithLength:total_words * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)E * SB_PER_EXPERT * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> table = [dev newBufferWithLength:E * REC * 4 options:MTLResourceStorageModeShared];
    uint32_t *rec = table.contents;
    size_t word = 0, bytes_per_expert[E];
    for (int e = 0; e < E; e++) {
      int b = bits[e];
      size_t words = (size_t)2 * HID * LAT * b / 32;
      memcpy((uint32_t *)codes.contents + word, (const uint32_t *)codes_src[b] + (size_t)e * words, words * 4);
      memcpy((uint16_t *)sb.contents + (size_t)e * SB_PER_EXPERT,
             (const uint16_t *)sb_src[b] + (size_t)e * SB_PER_EXPERT, SB_PER_EXPERT * 2);
      if (word + HID * LAT * b / 32 > UINT32_MAX) die("code buffer past 32-bit word offsets");
      rec[e * REC + 0] = (uint32_t)b;
      rec[e * REC + 1] = (uint32_t)word;
      rec[e * REC + 2] = (uint32_t)((size_t)e * SB_PER_EXPERT);
      rec[e * REC + 3] = (uint32_t)(word + (size_t)HID * LAT * b / 32);
      rec[e * REC + 4] = (uint32_t)((size_t)e * SB_PER_EXPERT + HID * (LAT / 128) * 2);
      word += words;
      bytes_per_expert[e] = words * 4 + SB_PER_EXPERT * 2;
    }

    NSString *src = [NSString stringWithContentsOfFile:@"tools/nemochonk_expert_layout.metal"
                                              encoding:NSUTF8StringEncoding error:nil];
    if (!src) die("run from the repository root (tools/nemochonk_expert_layout.metal)");
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"LAYOUT_B" : @(lb)};
    opt.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; }
    id<MTLComputePipelineState> (^pipe)(NSString *) = ^(NSString *name) {
      NSError *e2 = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e2];
      if (!p) die(name.UTF8String);
      return p;
    };
    id<MTLComputePipelineState> up1 = pipe(@"expert_up_1"), up8 = pipe(@"expert_up_8");
    id<MTLComputePipelineState> down1 = pipe(@"expert_down_1"), down8 = pipe(@"expert_down_8");
    id<MTLCommandQueue> queue = [dev newCommandQueue];

    // One MoE pass: up then down over a work list.
    void (^encode)(id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, size_t,
                   uint32_t, int, id<MTLBuffer>, id<MTLBuffer>) =
        ^(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> st, id<MTLBuffer> wk, size_t wk_off,
          uint32_t nwork, int batched, id<MTLBuffer> mid, id<MTLBuffer> y) {
          [enc setComputePipelineState:batched ? up8 : up1];
          [enc setBuffer:x offset:0 atIndex:0];
          [enc setBuffer:st offset:0 atIndex:1];
          [enc setBuffer:table offset:0 atIndex:2];
          [enc setBuffer:codes offset:0 atIndex:3];
          [enc setBuffer:sb offset:0 atIndex:4];
          [enc setBuffer:wk offset:wk_off atIndex:5];
          [enc setBuffer:mid offset:0 atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(HID / 16, nwork, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:batched ? down8 : down1];
          [enc setBuffer:mid offset:0 atIndex:0];
          [enc setBuffer:y offset:0 atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(LAT / 4, nwork, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

    if (verify) {
      // 52 tokens from DATA/x.f32 under two routings. Spread: token t routes
      // to experts 10t .. 10t+9 (mod 512), so every expert is used (eight
      // twice). Shared: token t routes to 50j + t%4, so each of 40 experts
      // takes 13 tokens and the batched kernels see runs of eight.
      enum { T = 52, S = T * TOPK };
      char path[1024];
      size_t n;
      snprintf(path, sizeof path, "%s/x.f32", data);
      const float *xs = map_file(path, &n);
      if (n != (size_t)T * LAT * 4) die("x.f32 has the wrong size");
      id<MTLBuffer> x = [dev newBufferWithBytes:xs length:n options:MTLResourceStorageModeShared];
      id<MTLBuffer> hash = [dev newBufferWithLength:E * 2 * 4 options:MTLResourceStorageModeShared];
      memset(hash.contents, 0, E * 2 * 4);
      FILE *f = fopen(argv[5], "wb");
      if (!f) die("cannot write OUT");
      uint32_t maxrun = 0;
      for (int routing = 0; routing < 2; routing++) {
        uint32_t ids[S];
        for (int s = 0; s < S; s++)
          ids[s] = routing ? (uint32_t)(50 * (s % TOPK) + (s / TOPK) % 4) : (uint32_t)(s % E);
        id<MTLBuffer> mid = [dev newBufferWithLength:(size_t)S * HID * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y1 = [dev newBufferWithLength:(size_t)S * LAT * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y8 = [dev newBufferWithLength:(size_t)S * LAT * 4 options:MTLResourceStorageModeShared];
        // Decode shape: one slot per work, in token-major order.
        id<MTLBuffer> st1 = [dev newBufferWithLength:S * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> wk1 = [dev newBufferWithLength:S * sizeof(Work) options:MTLResourceStorageModeShared];
        for (int s = 0; s < S; s++) {
          ((uint32_t *)st1.contents)[s] = (uint32_t)(s / TOPK);
          ((Work *)wk1.contents)[s] = (Work){ids[s], (uint32_t)s, 1};
        }
        // Prefill shape: grouped by expert in runs of up to eight.
        id<MTLBuffer> st8 = [dev newBufferWithLength:S * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> wk8 = [dev newBufferWithLength:S * sizeof(Work) options:MTLResourceStorageModeShared];
        uint32_t order[S];
        uint32_t nwork = plan(ids, S, st8.contents, order, wk8.contents, 8);
        for (uint32_t w = 0; w < nwork; w++)
          if (((Work *)wk8.contents)[w].count > maxrun) maxrun = ((Work *)wk8.contents)[w].count;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode(enc, x, st1, wk1, 0, S, 0, mid, y1);
        encode(enc, x, st8, wk8, 0, nwork, 1, mid, y8);
        if (!routing) {
          [enc setComputePipelineState:pipe(@"expert_hash")];
          [enc setBuffer:table offset:0 atIndex:2];
          [enc setBuffer:codes offset:0 atIndex:3];
          [enc setBuffer:sb offset:0 atIndex:4];
          [enc setBuffer:hash offset:0 atIndex:6];
          [enc dispatchThreads:MTLSizeMake((NSUInteger)E * 2 * HID * (LAT / 32), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed");
        if (!routing) fwrite(hash.contents, 4, E * 2, f);
        fwrite(y1.contents, 4, (size_t)S * LAT, f);
        float *y = malloc((size_t)S * LAT * 4);
        for (int s = 0; s < S; s++) memcpy(y + (size_t)order[s] * LAT, (float *)y8.contents + (size_t)s * LAT, LAT * 4);
        fwrite(y, 4, (size_t)S * LAT, f);
        free(y);
      }
      fclose(f);
      printf("verify layout=%s mix=%s longest run=%u\n", layout, mixname, maxrun);
      return 0;
    }

    // Timing. The routing comes from a fixed seed, so both layouts see the
    // same experts. Warm-up buffers first, then measured ones.
    enum { WARM = 3, RUNS = 15, DEC = 256, PT = 512, PS = PT * TOPK };
    id<MTLBuffer> x = [dev newBufferWithLength:(size_t)PT * LAT * 4 options:MTLResourceStorageModeShared];
    for (size_t i = 0; i < (size_t)PT * LAT; i++)
      ((float *)x.contents)[i] = (float)((double)(rng() >> 11) / 9007199254740992.0 * 2 - 1);
    id<MTLBuffer> mid = [dev newBufferWithLength:(size_t)PS * HID * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:(size_t)PS * LAT * 4 options:MTLResourceStorageModeShared];

    // Decode: DEC tokens per command buffer, each its own up and down
    // dispatches over its ten experts (token 0's x every time).
    int nb = WARM + RUNS;
    id<MTLBuffer> dst = [dev newBufferWithLength:TOPK * 4 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0, TOPK * 4);
    id<MTLBuffer> dwk = [dev newBufferWithLength:(size_t)nb * DEC * TOPK * sizeof(Work) options:MTLResourceStorageModeShared];
    double dec_bytes = 0;
    for (int t = 0; t < nb * DEC; t++) {
      uint32_t ids[TOPK];
      route(ids);
      for (int j = 0; j < TOPK; j++) {
        ((Work *)dwk.contents)[t * TOPK + j] = (Work){ids[j], (uint32_t)j, 1};
        if (t >= WARM * DEC) dec_bytes += (double)bytes_per_expert[ids[j]];
      }
    }
    dec_bytes /= (double)RUNS * DEC;
    double dec[RUNS], pre[RUNS];
    for (int r = 0; r < nb; r++) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (int t = 0; t < DEC; t++)
        encode(enc, x, dst, dwk, (size_t)(r * DEC + t) * TOPK * sizeof(Work), TOPK, 0, mid, y);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed");
      if (r >= WARM) dec[r - WARM] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / DEC;
    }

    // Prefill: PT tokens, slots grouped by expert in runs of up to eight.
    id<MTLBuffer> pst = [dev newBufferWithLength:(size_t)PS * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> pwk = [dev newBufferWithLength:(size_t)PS * sizeof(Work) options:MTLResourceStorageModeShared];
    uint32_t *ids = malloc((size_t)PS * 4), *order = malloc((size_t)PS * 4);
    double works = 0;
    for (int r = 0; r < nb; r++) {
      for (int t = 0; t < PT; t++) route(ids + t * TOPK);
      uint32_t nwork = plan(ids, PS, pst.contents, order, pwk.contents, 8);
      if (r >= WARM) works += nwork;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      encode(enc, x, pst, pwk, 0, nwork, 1, mid, y);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed");
      if (r >= WARM) pre[r - WARM] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    }
    double dmin = dec[0], dmax = dec[0], pmin = pre[0], pmax = pre[0];
    for (int r = 1; r < RUNS; r++) {
      dmin = fmin(dmin, dec[r]); dmax = fmax(dmax, dec[r]);
      pmin = fmin(pmin, pre[r]); pmax = fmax(pmax, pre[r]);
    }
    double dmed = median(dec, RUNS), pmed = median(pre, RUNS);
    printf("{\"layout\": \"%s\", \"mix\": \"%s\", \"decode_us\": %.3f, \"decode_min\": %.3f, "
           "\"decode_max\": %.3f, \"decode_gbps\": %.1f, \"prefill_us\": %.1f, \"prefill_min\": %.1f, "
           "\"prefill_max\": %.1f, \"prefill_works\": %.0f}\n",
           layout, mixname, dmed, dmin, dmax, dec_bytes / dmed / 1e3, pmed, pmin, pmax, works / RUNS);
    return 0;
  }
}
