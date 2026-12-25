// Native first-run calibration. Profiles contain numeric choices, never code.
#include "adapter.h"
#include "optimization_apply.h"
#include "optimization_runtime.h"
#include "optimization_score.h"
#include "park_store.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "model_dirs.h"
#include "muse_glimmer_draft.h"
#include "program_path.h"
#include "stage_device.h"
#include "tile_policy.h"
#include "tune_report.h"
#include "version.h"
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *digest(NSData *data) {
  unsigned char hash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, (CC_LONG)data.length, hash);
  NSMutableString *s = [NSMutableString string];
  for (unsigned i = 0; i < sizeof hash; i++)
    [s appendFormat:@"%02x", hash[i]];
  return s;
}

static void gpuSupport(id<MTLDevice> gpu, qd_hardware *hw, qd_gpu_support *support) {
  qd_hardware_probe_device(hw, (__bridge void *)gpu);
  qd_hardware_support(hw, support);
}

// Whether the defaults measured on the verified GPU family apply here. Taken
// from the capability layer (src/hardware_common.c), which QUENCH_GPU_FAMILY
// can lower to simulate an older GPU.
static BOOL tunedDefaults(id<MTLDevice> gpu) {
  qd_hardware hw;
  qd_gpu_support support;
  gpuSupport(gpu, &hw, &support);
  return support.tuned != 0;
}

// This record is hashed into the profile key (keyFor) and saved in each
// profile. Adding, renaming or retyping a key orphans every saved profile,
// so "apple10" keeps its name: it is true where tunedDefaults is. It does not
// decide who is calibrated; it keeps a simulated older GPU's profile apart.
static NSDictionary *hardware(void) {
  id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
  NSProcessInfo *host = NSProcessInfo.processInfo;
  return @{
    @"gpu" : gpu.name ?: @"unavailable",
    @"architecture" : gpu.architecture.name ?: @"unknown",
    @"registry" : @(gpu.registryID),
    @"memory" : @(host.physicalMemory),
    @"unified" : @(gpu.hasUnifiedMemory),
    @"working_set" : @(gpu.recommendedMaxWorkingSetSize),
    @"max_buffer" : @(gpu.maxBufferLength),
    @"threadgroup_memory" : @(gpu.maxThreadgroupMemoryLength),
    @"threads" : @(gpu.maxThreadsPerThreadgroup.width),
    @"apple10" : @(tunedDefaults(gpu)),
    @"os" : host.operatingSystemVersionString
  };
}

static NSString *directory(void) {
  const char *home = getenv("HOME");
  return home && *home
             ? [@(home) stringByAppendingPathComponent:@".quench/tuning"]
             : nil;
}

static NSString *keyFor(NSDictionary *hw, NSString *library) {
  NSData *lib = [NSData dataWithContentsOfFile:library
                                       options:NSDataReadingMappedIfSafe
                                         error:nil];
  if (!lib.length || lib.length > UINT32_MAX)
    return nil;
  return digest([NSJSONSerialization dataWithJSONObject:@[ @3, hw, digest(lib) ]
                                                options:NSJSONWritingSortedKeys
                                                  error:nil]);
}

static NSDictionary *readProfile(NSString *path) {
  if (!path)
    return nil;
  NSData *d = [NSData dataWithContentsOfFile:path];
  if (!d.length || d.length > 65536)
    return nil;
  id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
  return [obj isKindOfClass:NSDictionary.class] ? obj : nil;
}

static BOOL writeProfile(NSString *path, NSDictionary *profile) {
  if (!path ||
      ![NSFileManager.defaultManager createDirectoryAtPath:directory()
                               withIntermediateDirectories:YES
                                                attributes:@{
                                                  NSFilePosixPermissions : @0700
                                                }
                                                     error:nil])
    return NO;
  NSData *data = [NSJSONSerialization
      dataWithJSONObject:profile
                 options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                   error:nil];
  return [data writeToFile:path atomically:YES];
}

static void printJSON(id value, FILE *f) {
  NSData *data = [NSJSONSerialization dataWithJSONObject:value
                                                 options:NSJSONWritingSortedKeys
                                                   error:nil];
  if (data)
    fwrite(data.bytes, 1, data.length, f);
  fputc('\n', f);
}

static BOOL integer(id v, int lo, int hi) {
  return [v isKindOfClass:NSNumber.class] && [v doubleValue] >= lo &&
         [v doubleValue] <= hi && [v doubleValue] == [v intValue];
}

static BOOL unpack(NSDictionary *obj, NSString *key, tune_plan *plan) {
  if (![obj[@"key"] isEqual:key])
    return NO;
  NSArray *values = obj[@"groups"];
  if (![values isKindOfClass:NSArray.class] || values.count != 23)
    return NO;
  tune_plan t = {0};
  unsigned cursor = 0;
  for (int i = 0; i < 3; ++i)
    for (int r = 1; r <= 4; ++r) {
      NSNumber *v = values[cursor++];
      if (!integer(v, 1, 8) || !tune_valid(v.intValue, r))
        return NO;
      t.projection[i][r] = v.intValue;
    }
  for (int r = 1; r <= 8; ++r) {
    NSNumber *v = values[cursor++];
    if (!integer(v, 1, 4) || !tune_valid(v.intValue, 2))
      return NO;
    t.expert[r] = v.intValue;
  }
  for (int i = 0; i < 3; ++i) {
    NSNumber *v = values[cursor++];
    if (!integer(v, 1, 2))
      return NO;
    t.selector[i] = v.intValue;
  }
  t.active = 1;
  *plan = t;
  return YES;
}

static NSString *devicePath(NSString *key) {
  return [directory()
      stringByAppendingPathComponent:[key stringByAppendingString:@".json"]];
}

static NSDictionary *profile(NSString *library, BOOL refresh, BOOL deep,
                             BOOL show, tune_origin *origin) {
  *origin = TUNE_READ;
  NSDictionary *hw = hardware();
  NSString *key = keyFor(hw, library);
  if (!key)
    return nil;
  NSString *path = devicePath(key);
  NSDictionary *obj = readProfile(path);
  if (!refresh && unpack(obj, key, &qd_plan))
    return obj;
  if (show)
    return nil;
  tune_plan t = {0};
  if (tune_measure(&t, library.fileSystemRepresentation, deep))
    return nil;
  NSMutableArray *groups = [NSMutableArray array];
  for (int i = 0; i < 3; ++i)
    for (int r = 1; r <= 4; ++r)
      [groups addObject:@(t.projection[i][r])];
  for (int r = 1; r <= 8; ++r)
    [groups addObject:@(t.expert[r])];
  for (int i = 0; i < 3; ++i)
    [groups addObject:@(t.selector[i])];
  obj = @{
    @"key" : key,
    @"hardware" : hw,
    @"groups" : groups,
    @"repetitions" : @(deep ? 15 : 5)
  };
  if (!unpack(obj, key, &qd_plan))
    return nil;
  *origin = TUNE_MEASURED;
  if (!writeProfile(path, obj)) {
    *origin = TUNE_UNSAVED;
    fprintf(stderr, "quench: using in-memory tuning only\n");
  }
  return obj;
}

static NSString *modelPath(NSString *model, NSString *key) {
  if (!key)
    return nil;
  NSData *config =
      [NSData dataWithContentsOfFile:
                  [model stringByAppendingPathComponent:@"config.json"]];
  if (!config.length)
    return nil;
  NSMutableString *identity = [NSMutableString
      stringWithFormat:@"%@:%@:%@", key, model.stringByResolvingSymlinksInPath,
                       digest(config)];
  NSFileManager *fm = NSFileManager.defaultManager;
  NSArray *files = [fm contentsOfDirectoryAtPath:model error:nil];
  for (NSString *file in [files sortedArrayUsingSelector:@selector(compare:)]) {
    if (![file hasSuffix:@".safetensors"] && ![file hasSuffix:@".index.json"])
      continue;
    NSDictionary *attr =
        [fm attributesOfItemAtPath:[model stringByAppendingPathComponent:file]
                             error:nil];
    if (!attr)
      return nil;
    [identity
        appendFormat:@":%@:%@:%f", file, attr[NSFileSize],
                     [attr[NSFileModificationDate] timeIntervalSince1970]];
  }
  return [directory()
      stringByAppendingPathComponent:
          [digest([identity dataUsingEncoding:NSUTF8StringEncoding])
              stringByAppendingString:@".model.json"]];
}

static NSString *sibling(NSString *file);
static NSDictionary *modelTune(NSString *model, NSString *key, BOOL deep,
                               NSString *draft, BOOL nvfp4);

// Version model probes separately from the device-only kernel measurements.
// Bump when an automatic verifier change can alter timings or token IDs.
static const unsigned kModelPolicyVersion = 2;

static NSString *modelKey(NSString *key, BOOL nvfp4) {
  if (!key)
    return nil;
  const char *route = getenv("QUENCH_QWEN4_VERIFY");
  return [NSString stringWithFormat:@"%@-%@-policy%u-%s-%@",
                                   key, nvfp4 ? @"nvfp4" : @"bf16",
                                   kModelPolicyVersion, route ? "explicit" : "auto",
                                   route ? (@(route) ?: @"invalid") : @""];
}

static BOOL qualified(NSDictionary *plan, NSString *trial, NSString *choice,
                      int low, int high) {
  NSNumber *n = plan[choice];
  if (!integer(n, low, high))
    return NO;
  NSDictionary *trials = plan[trial];
  if (![trials isKindOfClass:NSDictionary.class])
    return NO;
  NSDictionary *entry = trials[n.stringValue];
  return [entry isKindOfClass:NSDictionary.class] &&
         [entry[@"exact"] isEqual:@YES];
}

void tune_apply(tune_options options, const char *model, const char *library,
                qd_engine_options *engine) {
  @autoreleasepool {
    qd_plan = (tune_plan){0};
    if (options.disabled) {
      if (options.explain)
        fprintf(stderr, "quench: --no-autotune, using built-in defaults\n");
      return;
    }
    tune_origin origin;
    NSDictionary *obj = profile(@(library), NO, NO, NO, &origin);
    if (!obj) {
      fprintf(stderr,
              "quench: no usable calibration, using built-in defaults\n");
      return;
    }
    engine->park_bytes = tune_park(
        engine->park_bytes, NSProcessInfo.processInfo.physicalMemory, options);
    BOOL nvfp4 = engine->kv_cache_q4;
    NSString *key = modelKey(obj[@"key"], nvfp4);
    NSDictionary *modelPlan = readProfile(modelPath(@(model), key));
    // Only the server pays for first-use prefill probes. A generator is also
    // the probe executable and must never recursively launch calibration.
    // Other devices use the bounded comparisons in tune_optimize.
    if (!modelPlan && options.server && !options.chunk_set &&
        (options.policy != AUTO || tunedDefaults(MTLCreateSystemDefaultDevice())) &&
        engine->capacity >= 2100 && !getenv("QUENCH_PICKED_PARTS") &&
        [[NSURL fileURLWithPath:@(library)].path.stringByResolvingSymlinksInPath
            isEqual:sibling(@"stages.metallib")
                        .stringByResolvingSymlinksInPath] &&
        [NSFileManager.defaultManager
            isExecutableFileAtPath:sibling(@"quench-generate")]) {
      modelPlan = modelTune(@(model), key, NO, nil, nvfp4);
    }
    if ([modelPlan[@"key"] isEqual:key] && !options.depth_set) {
      // Deep probes use the automatic objective and inherit explicit
      // verification. A rows-mtp override needs depth two to stay effective.
      const char *route = getenv("QUENCH_QWEN4_VERIFY");
      if (engine->depth && (options.policy == AUTO || route) &&
          (!route || strcmp(route, "rows-mtp")) &&
          qualified(modelPlan, @"mtp_trials", @"mtp", 1, 3))
        engine->depth = [modelPlan[@"mtp"] intValue];
      if (engine->dflash_dir && !engine->dflash_max_rows &&
          qualified(modelPlan, @"dflash_trials", @"cap", 3, 8) &&
          [modelPlan[@"drafter"] isEqual:modelPath(@(engine->dflash_dir), key)
                                             .lastPathComponent]) {
        engine->dflash_max_rows = [modelPlan[@"cap"] intValue];
        qd_plan.cap = engine->dflash_max_rows;
        if (qualified(modelPlan, @"slope_trials", @"slope_milli", 30, 200))
          qd_plan.slope = [modelPlan[@"slope_milli"] doubleValue] / 1000;
      }
    }
    if ([modelPlan[@"key"] isEqual:key] && !options.chunk_set) {
      NSString *goal =
          (@[ @"auto", @"latency", @"throughput", @"memory" ])[options.policy];
      NSNumber *v = modelPlan[goal];
      if (integer(v, 512, 2048) &&
          (v.intValue == 512 || v.intValue == 1024 || v.intValue == 2048)) {
        if (options.policy == MEMORY)
          engine->chunk = v.intValue;
        else
          engine->short_chunk = v.intValue;
      }
    }
    const char *cost = getenv("QUENCH_DFLASH_SLOPE");
    if (cost && engine->dflash_dir) {
      char *end;
      double slope = strtod(cost, &end);
      if (!*end && slope >= .03 && slope <= .20)
        qd_plan.slope = slope;
    }
    if (options.explain)
      printJSON(
          @{
            @"profile" : obj,
            @"chunk" : @(engine->chunk),
            @"explicit_chunk" : @(options.chunk_set),
            @"short_chunk" : @(engine->short_chunk),
            @"slope" : @(qd_plan.slope ?: .082),
            @"mtp_depth" : @(engine->depth),
            @"dflash_cap" : @(engine->dflash_max_rows),
            @"kv_cache" : nvfp4 ? @"nvfp4" : @"bf16",
            @"park_bytes" : @(engine->park_bytes),
            @"model_profile" : modelPlan ?: @{}
          },
          stderr);
  }
}

static NSString *sibling(NSString *file) {
  char path[PATH_MAX];
  return qd_beside_program(file.UTF8String, path, sizeof path) ? file : @(path);
}

// Profile scope tracks the installed build and model, independently of
// capability checks. Recompute the winner from evidence on every cache hit.
static NSString *planKey(qd_arch arch, const char *dir, const char *library,
                         const qd_engine_options *e, const qd_candidate *plans, unsigned count) {
  uint8_t ns[32];
  if (qp_model_namespace_hash("calibration", qd_family(arch)->name,
                              1, dir, NULL, library, 0, e->chunk, ns))
    return nil;
  NSString *generator = sibling(@"quench-generate");
  if (![NSFileManager.defaultManager isExecutableFileAtPath:generator])
    return nil;
  NSString *device = keyFor(hardware(), @(library));
  NSData *binary = [NSData dataWithContentsOfFile:generator options:NSDataReadingMappedIfSafe
                                            error:nil];
  if (!device || !binary.length || binary.length > UINT32_MAX)
    return nil;
  NSMutableArray *choices = [NSMutableArray array];
  for (unsigned i = 0; i < count; ++i)
    [choices addObject:@[@(plans[i].chunk), @(plans[i].copy_gram), @(plans[i].verifier)]];
  NSMutableDictionary *env = [NSMutableDictionary dictionary];
  NSDictionary *environment = NSProcessInfo.processInfo.environment;
  for (NSString *key in environment)
    if ([key hasPrefix:@"QUENCH_"])
      env[key] = environment[key];
  char tileKey[96];
  if (stage_tile_identity(library, tileKey, sizeof tileKey) < 0)
    return nil;
  NSArray *inputs = @[
    @3, @(tileKey), @(QUENCH_VERSION "/" QUENCH_GIT_SHA), device, digest(binary), digest([NSData dataWithBytes:ns length:sizeof ns]),
    @(arch), @(e->capacity ? MIN(e->capacity, QD_PROBE_CAPACITY) : QD_PROBE_CAPACITY),
    @(e->depth), @(e->vocab_limit), @(e->prefill), @(e->kv_cache_q4),
    @(e->batch_verify), @(e->copy_limit), @(e->no_dspark), @(e->overlap), @(e->short_chunk),
    digest([NSData dataWithBytes:&qd_plan length:sizeof qd_plan]), env, choices
  ];
  return digest([NSJSONSerialization dataWithJSONObject:inputs
                                                options:NSJSONWritingSortedKeys error:nil]);
}

static NSDictionary *planRecord(NSString *key, const qd_probe_result *r, unsigned count) {
  NSMutableArray *rows = [NSMutableArray array];
  for (unsigned i = 0; i < count; ++i) {
    if (!qd_valid_cost(r + i)) {
      if (r[i].exact || !isfinite(r[i].total_s[0] + r[i].total_s[1]))
        return nil;
      [rows addObject:NSNull.null];
      continue;
    }
    [rows addObject:@[@(!!r[i].exact), @(!!r[i].exercised),
                      @(r[i].first_s[0]), @(r[i].first_s[1]),
                      @(r[i].decode_s[0]), @(r[i].decode_s[1]),
                      @(r[i].peak_bytes[0]), @(r[i].peak_bytes[1])]];
  }
  return @{@"key": key, @"trials": rows};
}

static int readWinner(NSDictionary *profile, NSString *key, const qd_engine_options *engine,
                      const qd_candidate *plans, unsigned count) {
  NSArray *rows = profile[@"trials"];
  if (![profile[@"key"] isEqual:key] || ![rows isKindOfClass:NSArray.class] ||
      count > QD_MAX_CANDIDATES || rows.count != count)
    return -1;
  qd_probe_result r[QD_MAX_CANDIDATES] = {0};
  for (unsigned i = 0; i < count; ++i) {
    if (rows[i] == NSNull.null)
      continue;
    NSArray *row = rows[i];
    if (![row isKindOfClass:NSArray.class] || row.count != 8 ||
        !integer(row[0], 0, 1) || !integer(row[1], 0, 1))
      return -1;
    r[i].exact = [row[0] intValue];
    r[i].exercised = [row[1] intValue];
    r[i].prefill_only = i && qd_plain_prefill_change(engine, plans[0], plans[i]);
    for (int k = 0; k < 2; ++k) {
      for (int j = 2; j <= 6; j += 2)
        if (![row[j+k] isKindOfClass:NSNumber.class] || !([row[j+k] doubleValue] > 0))
          return -1;
      r[i].first_s[k] = [row[2+k] doubleValue];
      r[i].decode_s[k] = [row[4+k] doubleValue];
      r[i].peak_bytes[k] = [row[6+k] unsignedLongLongValue];
      if (!r[i].peak_bytes[k])
        return -1;
      r[i].total_s[k] = r[i].first_s[k] + r[i].decode_s[k];
    }
    if (!qd_valid_cost(r + i))
      return -1;
  }
  return qd_best_candidate(r, count);
}

// Starts at which this search has already run out of time. Loading alone can
// take longer than its limit, but a second start may find the files cached.
enum { SEARCH_TRIES = 2 };
static int searchTries(NSDictionary *profile, NSString *key) {
  NSNumber *tries = profile[@"tries"];
  return [profile[@"key"] isEqual:key] && integer(tries, 1, SEARCH_TRIES) ? tries.intValue : 0;
}

// Whether models can be timed with this library and these engine options.
static BOOL canCalibrate(const char *dir, const char *library, const qd_engine_options *e,
                         qd_hardware *hw) {
  return !getenv("QUENCH_CALIBRATION_CHILD") && dir && library && directory() &&
         !e->masked_attention && !e->prime_parts && !e->reserve_last && !e->scratch_limit &&
         e->prewarm &&
         [[@(library) stringByResolvingSymlinksInPath]
             isEqual:sibling(@"stages.metallib").stringByResolvingSymlinksInPath] &&
         !qd_hardware_probe(hw) && hw->measured && !hw->simulated;
}

// The kernels chosen for this Mac, or -1.
static int kernelMask(tune_options options, const char *library) {
  char key[96];
  int mask = stage_tile_identity(library, key, sizeof key);
  if (mask < 0 && options.server && !stage_ctx_current()) {
    // No bound context at this point. Populate a cold decision before
    // fingerprinting the model trials, never from a calibration child.
    if (stage_prepare_tiles(library))
      return -1;
    mask = stage_tile_identity(library, key, sizeof key);
  }
  return mask;
}

static uint32_t readNarrow(NSDictionary *profile, NSString *key, uint32_t chunk) {
  NSArray *a = profile[@"narrow_s"], *b = profile[@"wide_s"];
  double narrow[2], wide[2];
  if (![profile[@"key"] isEqual:key] || ![a isKindOfClass:NSArray.class] ||
      ![b isKindOfClass:NSArray.class] || a.count != 2 || b.count != 2)
    return 0;
  for (int i = 0; i < 2; ++i) {
    if (![a[i] isKindOfClass:NSNumber.class] || ![b[i] isKindOfClass:NSNumber.class] ||
        !([a[i] doubleValue] > 0) || !([b[i] doubleValue] > 0))
      return 0;
    narrow[i] = [a[i] doubleValue];
    wide[i] = [b[i] doubleValue];
  }
  return qd_narrow_below(qd_narrow_lengths, narrow, wide, chunk);
}

void tune_draft_rows(tune_options options, const char *library, qd_engine_options *engine) {
  @autoreleasepool {
    // Wider blocks go through the wide kernels, whose fixed cost is large on
    // the scalar path. On matrix kernels an M1 Max replies faster with them.
    if (!engine->dflash_dir || engine->dflash_max_rows || !library || !directory() ||
        getenv("QUENCH_CALIBRATION_CHILD"))
      return;
    int mask = kernelMask(options, library);
    if (mask <= 0 || !qd_wide_prefill_slow((unsigned)mask))
      return;
    engine->dflash_max_rows = qd_plan.cap = MGDF_TILE - 1;
  }
}

void tune_narrow(tune_options options, const char *dir, const char *library,
                 qd_engine_options *engine) {
  @autoreleasepool {
    qd_hardware hw;
    // A smaller chunk was never compared as one wide step.
    if (options.chunk_set || engine->chunk < qd_narrow_lengths[1] ||
        !canCalibrate(dir, library, engine, &hw) || kernelMask(options, library) <= 0)
      return;
    // Drafts do not change how a prompt is read, so all settings share a result.
    qd_engine_options plain = *engine;
    plain.dflash_dir = NULL;
    plain.depth = plain.copy_gram = plain.copy_limit = plain.vocab_limit = plain.short_chunk = 0;
    plain.batch_verify = 0;
    plain.capacity = QD_PROBE_CAPACITY;
    const qd_candidate plans[] = {{.chunk = 4}, {.chunk = plain.chunk}};
    NSString *key = planKey(QD_ARCH_QWEN4, dir, library, &plain, plans, 2);
    if (!key)
      return;
    NSString *path = [directory() stringByAppendingPathComponent:
                                      [key stringByAppendingString:@".rows.json"]];
    NSDictionary *record = readProfile(path);
    static NSMutableSet<NSString *> *attempted;
    if (![record[@"key"] isEqual:key] && options.server && ![attempted containsObject:key]) {
      if (!attempted)
        attempted = [NSMutableSet set];
      [attempted addObject:key];
      double narrow[2], wide[2];
      int rc = qd_probe_narrow(dir, library, &plain, narrow, wide);
      // Save a setup that gives no answer too, or every start would ask again.
      record = rc < 0 ? nil : rc ? @{@"key" : key} : @{
        @"key" : key,
        @"narrow_s" : @[ @(narrow[0]), @(narrow[1]) ],
        @"wide_s" : @[ @(wide[0]), @(wide[1]) ]
      };
      if (record)
        writeProfile(path, record);
    }
    // A full chunk must never be split: saved prefixes are keyed by its size.
    // Prompts of up to 4,096 tokens can use the smaller one.
    uint32_t chunk = engine->short_chunk && engine->short_chunk < engine->chunk
                         ? engine->short_chunk : engine->chunk;
    engine->narrow_below = readNarrow(record, key, chunk);
    if (options.explain && engine->narrow_below)
      fprintf(stderr, "quench: prompts under %u tokens go four rows at a time\n",
              engine->narrow_below);
    else if (options.explain)
      fprintf(stderr, "quench: prompts of every length use wide steps\n");
  }
}

void tune_optimize(qd_arch arch, tune_options options, const char *dir, const char *library,
                   qd_engine_options *engine, qd_qwen4_options *q4) {
  @autoreleasepool {
    qd_hardware hw;
    if (engine->dflash_dir || (arch == QD_ARCH_QWEN4 && getenv("QUENCH_QWEN4_VERIFY")) ||
        !canCalibrate(dir, library, engine, &hw))
      return;
    qd_engine_options effective = *engine;
    if (arch == QD_ARCH_QWEN4) {
      qd_engine_resolve_mtp(dir, &effective);
      if (effective.short_chunk && effective.short_chunk < effective.chunk)
        effective.chunk = effective.short_chunk;
    }
    qd_candidate plans[QD_MAX_CANDIDATES];
    int mask = kernelMask(options, library);
    if (mask < 0)
      return;
    // Matrix fallbacks keep the default chunk: it beat 4 and 512 rows from
    // 2,048 tokens on. Only the scalar path has a reason to try four.
    int narrow = qd_wide_prefill_slow((unsigned)mask);
    tune_options search = options;
    search.chunk_set |= mask && !narrow;
    unsigned count = qd_tile_candidates(arch, &effective, &hw, search, plans, narrow);
    if (count < 2)
      return;
    if (arch == QD_ARCH_QWEN4) {
      qd_optimization base = qd_resolve_optimization(arch, &effective, &hw, 1, dir, library);
      int corrected = base.selected == QD_VERIFY_ROWS_MTP ||
                      (qd_rows_mtp_settings(&effective) && qd_optimization_qualified(dir, library));
      count = qd_normalize_plans(plans, count, base.selected, corrected);
      if (count < 2)
        return;
    }
    NSString *key = planKey(arch, dir, library, &effective, plans, count);
    if (!key)
      return;
    NSString *path = [directory() stringByAppendingPathComponent:
                                   [key stringByAppendingString:@".plans.json"]];
    NSDictionary *saved = readProfile(path);
    int winner = readWinner(saved, key, &effective, plans, count), tries = searchTries(saved, key);
    BOOL cached = winner >= 0;
    // Only a server opening a model starts probes. Generator invocations
    // can reuse the result and never pay for an automatic model search.
    // Model switches share a single server owner. Even a timeout or
    // unwritable cache must not repeat a search on every reopen.
    static NSMutableSet<NSString *> *attempted;
    if (!cached && tries < SEARCH_TRIES && options.server && ![attempted containsObject:key]) {
      if (!attempted)
        attempted = [NSMutableSet set];
      [attempted addObject:key];
      qd_probe_result results[QD_MAX_CANDIDATES] = {0};
      int rc = qd_probe_candidates(arch, dir, library, &effective, plans, count, results);
      if (rc > 0)
        writeProfile(path, @{@"key" : key, @"tries" : @(tries + 1)});
      if (!rc &&
          [key isEqual:planKey(arch, dir, library, &effective, plans, count)]) {
        NSDictionary *record = planRecord(key, results, count);
        winner = readWinner(record, key, &effective, plans, count);
        if (winner >= 0)
          writeProfile(path, record);
      }
    }
    if (options.explain)
      fprintf(stderr, "quench: %u compatible plans, %s, choice %d\n", count,
              cached ? "cached" : winner >= 0 ? "measured" : "no complete local comparison", winner);
    if (winner <= 0)
      return;
    qd_candidate chosen = plans[winner];
    qd_apply_candidate(arch, &effective, chosen);
    if (arch == QD_ARCH_QWEN4) {
      if (chosen.chunk < plans[0].chunk) {
        engine->short_chunk = chosen.chunk;
        if (chosen.chunk == 4)
          engine->chunk = chosen.chunk;
      }
      q4->calibrated_verifier = chosen.verifier;
    } else {
      engine->chunk = effective.chunk;
    }
    engine->copy_gram = effective.copy_gram;
    engine->batch_verify = effective.batch_verify;
  }
}

static NSDictionary *probe(NSString *model, int chunk, NSArray *ids, int tokens,
                           NSArray *mode, BOOL nvfp4, NSNumber *slope) {
  NSTask *task = [NSTask new];
  task.executableURL = [NSURL fileURLWithPath:sibling(@"quench-generate")];
  NSMutableArray *args = [@[
    model, @"--optimize", @"auto", @"--chunk", @(chunk).stringValue,
    @"--tokens", @(tokens).stringValue
  ] mutableCopy];
  [args addObjectsFromArray:mode];
  [args addObjectsFromArray:@[ @"--kv-cache", nvfp4 ? @"nvfp4" : @"bf16" ]];
  [args addObject:@"--ids"];
  for (NSNumber *token in ids)
    [args addObject:token.stringValue];
  task.arguments = args;
  NSMutableDictionary *env = [NSProcessInfo.processInfo.environment mutableCopy];
  env[@"QUENCH_CALIBRATION_CHILD"] = @"1";
  if (slope)
    env[@"QUENCH_DFLASH_SLOPE"] = @(slope.doubleValue / 1000).stringValue;
  task.environment = env;
  NSPipe *pipe = [NSPipe pipe];
  task.standardOutput = pipe;
  if (![task launchAndReturnError:nil])
    return nil;
  NSData *d = [pipe.fileHandleForReading readDataToEndOfFile];
  [task waitUntilExit];
  if (task.terminationStatus || !d.length)
    return nil;
  NSDictionary *r = [NSJSONSerialization JSONObjectWithData:d
                                                    options:0
                                                      error:nil];
  if (![r isKindOfClass:NSDictionary.class] ||
      [r[@"generated_ids"] count] != (NSUInteger)tokens ||
      [r[@"thermal"][1] intValue] >= 2)
    return nil;
  return r;
}

// Explicit model calibration runs fresh generators serially. The parent
// stage is closed before child creation. Pin chunk to prevent recursion.
static BOOL qualifyDrafts(NSString *model, NSString *draft,
                          NSMutableDictionary *out, BOOL nvfp4) {
  // Fixed token fixtures from tools/adapter_bench.py (Qwen4 code and reason).
  NSArray *prompts = @[
    @[
      @248045, @8678,   @198,   @24342,  @286,    @4879,   @369, @716,
      @310,    @974,    @13,    @248046, @198,    @248045, @846, @198,
      @60856,  @14733,  @10562, @3269,   @303,    @351,    @440, @799,
      @18211,  @23014,  @13,    @3301,   @1132,   @1970,   @13,  @248046,
      @198,    @248045, @74455, @198,    @248068, @248069
    ],
    @[
      @248045, @8678, @198,    @24342, @286,    @4879,   @369,
      @716,    @310,  @974,    @13,    @248046, @198,    @248045,
      @846,    @198,  @9592,   @279,   @23856,  @6572,   @7308,
      @72364,  @539,  @1396,   @1324,  @494,    @220,    @16,
      @310,    @220,  @16,     @17,    @13,     @79091,  @13,
      @248046, @198,  @248045, @74455, @198,    @248068, @248069
    ]
  ];
  NSArray *choices = draft ? @[ @4, @6, @8 ] : @[ @2, @1, @3 ];
  NSMutableArray *reference = [NSMutableArray array];
  NSArray *plain = @[ @"--mtp", @"0" ];
  for (NSArray *ids in prompts) {
    NSDictionary *r = probe(model, 2048, ids, 128, plain, nvfp4, nil);
    if (!r)
      return NO;
    [reference addObject:r[@"generated_ids"]];
  }
  NSMutableDictionary *measurements = [NSMutableDictionary dictionary];
  double best = INFINITY;
  NSNumber *winner = nil;
  for (NSNumber *n in choices) {
    NSArray *mode = draft ? @[@"--dflash",draft,@"--dflash-max-rows",n.stringValue,
                                @"--copy-drafts",@"8"] :
        @[@"--mtp",n.stringValue,@"--experimental-batch-verify",
          @"--experimental-draft-vocab",@"32768",@"--copy-drafts",@"8"];
    double elapsed = 0;
    BOOL exact = YES;
    for (int i = 0; i < 2; ++i) {
      NSDictionary *r =
          probe(model, 2048, prompts[i], 128, mode, nvfp4, draft ? @82 : nil);
      if (!r)
        return NO;
      exact &= [reference[i] isEqual:r[@"generated_ids"]];
      elapsed += [r[@"decode_wall_s"] doubleValue];
    }
    measurements[n.stringValue] =
        @{@"exact" : @(exact),
          @"seconds" : @(elapsed)};
    if (exact && elapsed < best * .97) {
      best = elapsed;
      winner = n;
    }
  }
  out[draft ? @"dflash_trials" : @"mtp_trials"] = measurements;
  if (winner)
    out[draft ? @"cap" : @"mtp"] = winner;
  if (draft && winner) {
    NSMutableDictionary *costs =
        [@{@"82" : measurements[winner.stringValue]} mutableCopy];
    out[@"slope_milli"] = @82;
    NSArray *mode = @[
      @"--dflash", draft, @"--dflash-max-rows", winner.stringValue,
      @"--copy-drafts", @"8"
    ];
    for (NSNumber *slope in @[ @40, @140 ]) {
      double seconds = 0;
      BOOL same = YES;
      for (int i = 0; i < 2; i++) {
        NSDictionary *r =
            probe(model, 2048, prompts[i], 128, mode, nvfp4, slope);
        if (!r)
          return NO;
        same &= [reference[i] isEqual:r[@"generated_ids"]];
        seconds += [r[@"decode_wall_s"] doubleValue];
      }
      costs[slope.stringValue] = @{@"exact" : @(same), @"seconds" : @(seconds)};
      if (same && seconds < best * .97) {
        best = seconds;
        out[@"slope_milli"] = slope;
      }
    }
    out[@"slope_trials"] = costs;
  }
  return YES;
}

static NSDictionary *modelTune(NSString *model, NSString *key, BOOL deep,
                               NSString *draft, BOOL nvfp4) {
  int steps = deep ? 3 : 1, tokens = deep ? 64 : 16;
  NSMutableDictionary *out = [@{@"key" : key} mutableCopy];
  NSArray *goals = @[ @"auto", @"latency", @"throughput", @"memory" ];
  double best[4] = {0};
  NSMutableArray *ids = [NSMutableArray array];
  for (int i = 0; i < (deep ? 3076 : 2052); ++i)
    [ids addObject:@(100 + (7919 * i) % 30000)];
  NSArray *reference = nil;
  for (int i = 0; i < 3; ++i) {
    int chunk = 2048 >> i;
    double scores[4] = {0};
    BOOL valid = YES;
    for (int j = 0; j < steps; ++j) {
      NSDictionary *r =
          probe(model, chunk, ids, tokens, @[ @"--mtp", @"0" ], nvfp4, nil);
      if (!r)
        return nil;
      if (!reference)
        reference = r[@"generated_ids"];
      if (![reference isEqual:r[@"generated_ids"]]) {
        valid = NO;
        break;
      }
      double first = [r[@"first_id_s"] doubleValue],
             decode = [r[@"decode_wall_s"] doubleValue];
      scores[0] += first + decode;
      scores[1] += first;
      scores[2] += decode;
      scores[3] += [r[@"scratch_bytes"] doubleValue];
    }
    if (!valid)
      continue;
    for (int g = 0; g < 4; ++g)
      if (!i || scores[g] < .97 * best[g]) {
        best[g] = scores[g];
        out[goals[g]] = @(chunk);
      }
  }
  if (deep && !qualifyDrafts(model, nil, out, nvfp4))
    return nil;
  if (draft) {
    NSString *identity = modelPath(draft, key).lastPathComponent;
    if (!identity || !qualifyDrafts(model, draft, out, nvfp4))
      return nil;
    out[@"drafter"] = identity;
  }
  if (!writeProfile(modelPath(model, key), out))
    return nil;
  return out;
}

// A checkpoint's trials as the report shows them. A draft choice counts only
// when its trial kept the output, the rule tune_apply follows.
static void describeModel(NSDictionary *m, tune_report *r) {
  NSArray *goals = @[ @"auto", @"latency", @"throughput", @"memory" ];
  for (int i = 0; i < 4; ++i)
    if (integer(m[goals[i]], 512, 2048))
      r->chunk[i] = [m[goals[i]] intValue];
  r->mtp_tried = m[@"mtp_trials"] != nil;
  r->draft_tried = m[@"dflash_trials"] != nil;
  if (qualified(m, @"mtp_trials", @"mtp", 1, 3))
    r->mtp = [m[@"mtp"] intValue];
  if (qualified(m, @"dflash_trials", @"cap", 3, 8))
    r->cap = [m[@"cap"] intValue];
  if (qualified(m, @"slope_trials", @"slope_milli", 30, 200))
    r->slope = [m[@"slope_milli"] doubleValue] / 1000;
}

int tune_command(int argc, char **argv) {
  @autoreleasepool {
    if (argc == 2 && !strcmp(argv[1], "hardware")) {
      // The profile record, plus the engine's verdict on this GPU.
      NSMutableDictionary *report = [hardware() mutableCopy];
      qd_hardware hw;
      qd_gpu_support support;
      gpuSupport(MTLCreateSystemDefaultDevice(), &hw, &support);
      report[@"support"] = @{
        @"apple_family" : @(hw.apple_family),
        @"generation" : @(support.generation),
        @"metal4" : hw.metal4 == QD_HW_YES ? @YES : @NO,
        @"simulated" : hw.simulated ? @YES : @NO,
        @"status" : @(qd_gpu_status_name(support.status)),
        @"summary" : @(support.summary)
      };
      // --prefill for the families that have the 8-bit kernels: what leaving it
      // out means, and what auto picks here and why.
      char why[160];
      int unset = qd_int8_prefill(QD_PREFILL_DEFAULT, &hw, NULL, 0);
      int chosen = qd_int8_prefill(QD_PREFILL_AUTO, &hw, why, sizeof why);
      report[@"prefill"] = @{
        @"default" : unset ? @"int8" : @"bf16",
        @"auto" : chosen ? @"int8" : @"bf16",
        @"auto_reason" : @(why)
      };
      printJSON(report, stdout);
      return 0;
    }
    BOOL nvfp4 = tune_default_nvfp4();
    BOOL show = NO, refresh = NO, deep = NO, explain = NO, json = NO;
    NSString *model = nil, *draft = nil;
    const char *asked = NULL;
    char name[PATH_MAX];
    for (int i = 2; i < argc; ++i) {
      if (!strcmp(argv[i], "--model") && i + 1 < argc) {
        char path[PATH_MAX];
        asked = argv[++i];
        model = @(qd_model_dir(asked, path, sizeof path));
      } else if (!strcmp(argv[i], "--dflash") && i + 1 < argc) {
        char path[PATH_MAX];
        draft = @(qd_model_dir(argv[++i], path, sizeof path));
      } else if (!strcmp(argv[i], "--kv-cache") && i + 1 < argc) {
        const char *kv = argv[++i];
        if (strcmp(kv, "nvfp4") && strcmp(kv, "bf16"))
          return 2;
        nvfp4 = !strcmp(kv, "nvfp4");
      } else if (!strcmp(argv[i], "--deep"))
        deep = YES;
      else if (!strcmp(argv[i], "--refresh"))
        refresh = YES;
      else if (!strcmp(argv[i], "--show"))
        show = YES;
      else if (!strcmp(argv[i], "--explain"))
        explain = show = YES;
      else if (!strcmp(argv[i], "--json"))
        json = YES;
      else
        return 2;
    }
    if ((draft && (!deep || !model)) || argc < 2 || strcmp(argv[1], "tune") ||
        (show && (deep || refresh)))
      return 2;
    if (model) {
      char error[256];
      if (qd_detect_arch(model.fileSystemRepresentation, error, sizeof error) !=
          QD_ARCH_QWEN4) {
        fprintf(stderr, "tune --model requires a Qwen4 checkpoint\n");
        return 2;
      }
    }
    tune_report text = {.explain = explain, .nvfp4 = nvfp4, .now = time(NULL)};
    NSDictionary *obj = profile(sibling(@"stages.metallib"), refresh || deep,
                                deep, show, &text.origin);
    if (!obj) {
      if (show)
        fputs("This Mac is not tuned yet for this build. Run quench tune.\n", stderr);
      else if (stage_thermal() >= 2)
        fputs("This Mac is too hot to measure. Let it cool down and try again.\n", stderr);
      else
        fputs("Could not measure this Mac.\n", stderr);
      return 1;
    }
    NSMutableDictionary *report = [obj mutableCopy];
    if (model) {
      NSString *key = modelKey(obj[@"key"], nvfp4);
      NSDictionary *m = show ? readProfile(modelPath(model, key))
                             : modelTune(model, key, deep, draft, nvfp4);
      qd_model_name(model.fileSystemRepresentation, name, sizeof name);
      if (!m) {
        if (show)
          fprintf(stderr,
                  "%s is not tuned yet with this cache. Run "
                  "quench tune --model %s --kv-cache %s.\n",
                  name, asked, nvfp4 ? "nvfp4" : "bf16");
        else
          fprintf(stderr, "Could not measure %s.\n", name);
        return 1;
      }
      report[@"prefill"] = m;
      text.model = name;
      text.model_measured = !show;
      describeModel(m, &text);
    }
    if (json) {
      if (explain)
        report[@"legend"] =
            @"SIMD groups for 2048x8192, 2048x4096, 4096x2048 at 1-4 rows (8 "
            @"means split Q8), shared GLU 1-8 rows, sparse selector "
            @"short/medium/long (1 wide, 2 narrow).";
      printJSON(report, stdout);
      return 0;
    }
    NSDictionary *saved =
        [NSFileManager.defaultManager attributesOfItemAtPath:devicePath(obj[@"key"])
                                                       error:nil];
    text.when = (time_t)saved.fileModificationDate.timeIntervalSince1970;
    tune_report_print(stdout, &qd_plan, &text);
    return 0;
  }
}
