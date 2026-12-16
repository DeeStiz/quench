/* Offline inventory for the first Qwen4 text completion in Quench. All payloads stay on disk. */
#include <err.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <unistd.h>
#endif
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <jansson.h>

#include "check.h"
#include "checkpoint.h"

static const char *const labels[] = {"backbone", "mtp", "ple", "vision", "audio"};

int main(int argc, char **argv)
{
#ifdef __APPLE__
    if (argc >= 2 && (!strcmp(argv[1], "hardware") || !strcmp(argv[1], "tune"))) {
        char exe[4096];
        uint32_t size = sizeof exe;
        if (_NSGetExecutablePath(exe, &size) || !strrchr(exe, '/'))
            errx(1, "cannot locate quench-tune");
        char *base = strrchr(exe, '/') + 1;
        if (strlcpy(base, "quench-tune", sizeof exe - (size_t)(base - exe)) >= sizeof exe - (size_t)(base - exe))
            errx(1, "quench-tune path too long");
        execv(exe, argv);
        err(1, "build quench-tune with make all");
    }
#endif
    if (argc >= 2 && !strcmp(argv[1], "check"))
        return quench_check_main(argc, argv);
    if (argc != 3 || (strcmp(argv[1], "inspect") && strcmp(argv[1], "backbone-manifest")))
        errx(2, "usage: quench {inspect|backbone-manifest} CHECKPOINT"
                "\n       quench check MODEL [--help]"
#ifdef __APPLE__
                "\n       quench hardware | tune [--help]"
#endif
                );
    char error[512];
    qd_checkpoint *c = qd_checkpoint_open(argv[2], error, sizeof error);
    if (!c) errx(1, "%s", error);
    uint32_t count = qd_checkpoint_count(c);
    if (!strcmp(argv[1], "backbone-manifest")) {
        json_t *manifest = json_object();
        if (!manifest) errx(1, "out of memory building backbone manifest");
        for (uint32_t i = 0; i < count; ++i) {
            const qd_tensor *t = qd_checkpoint_tensor(c, i);
            if (t->component != QD_BACKBONE || !t->bytes) continue;
            json_t *extent = json_pack("{s:s,s:I,s:I}", "shard", qd_checkpoint_shard(c, t->shard),
                                       "offset", (json_int_t)t->offset, "bytes", (json_int_t)t->bytes);
            if (!extent || json_object_set_new(manifest, t->name, extent) < 0)
                errx(1, "out of memory building backbone manifest");
        }
        if (json_dumpf(manifest, stdout, JSON_COMPACT | JSON_SORT_KEYS) < 0)
            errx(1, "could not write backbone manifest");
        puts("");
        json_decref(manifest);
    } else {
        printf("{\"shards\":%" PRIu32 ",\"tensors\":%" PRIu32 ",\"shard_file_bytes\":%" PRIu64
               ",\"payload_bytes\":{", qd_checkpoint_shards(c), count, qd_checkpoint_disk_bytes(c));
        for (uint32_t i = 0; i < QD_COMPONENTS; ++i)
            if (i != QD_AUDIO || qd_checkpoint_payload(c, i))
                printf("%s\"%s\":%" PRIu64, i ? "," : "", labels[i], qd_checkpoint_payload(c, i));
        puts("}}");
    }
    qd_checkpoint_close(c);
    return 0;
}
