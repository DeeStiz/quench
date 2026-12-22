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
#include "cli.h"
#include "gguf.h"
#include "model_family.h"
#include "version.h"

static const char *const labels[] = {"backbone", "mtp", "ple", "vision", "audio"};

int main(int argc, char **argv)
{
    if (argc == 2 && (quench_is_version_flag(argv[1]) || !strcmp(argv[1], "version"))) {
        quench_print_version("quench");
        return 0;
    }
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
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "help")) {
        quench_help(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    int status = quench_cli_main(argc, argv);
    if (status >= 0) return status;
    if (strcmp(argv[1], "inspect") && strcmp(argv[1], "backbone-manifest")) {
        fprintf(stderr, "unknown command %s\n\n", argv[1]);
        quench_help(stderr);
        return 2;
    }
    int help = argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
    if (argc != 3 || help) {
        fprintf(help ? stdout : stderr, "usage: quench %s CHECKPOINT\n", argv[1]);
        return help ? 0 : 2;
    }
    char folder[4096];
    if (!qg_is_gguf(argv[2])) argv[2] = (char *)(uintptr_t)qd_model_dir(argv[2], folder, sizeof folder);
    char error[512];
    if (!strcmp(argv[1], "inspect") && qg_is_gguf(argv[2])) {
        qg_file *g = qg_open(argv[2], error, sizeof error);
        if (!g) errx(1, "%s", error);
        uint64_t tc = qg_tensor_count(g), params = 0, payload = 0;
        json_t *mix = json_object();
        if (!mix) errx(1, "out of memory");
        for (uint64_t i = 0; i < tc; ++i) {
            const qg_tensor *t = qg_tensor_at(g, i);
            params += t->elements;
            payload += t->bytes;
            const char *tn = qg_type_name(t->type);
            json_int_t prev = json_integer_value(json_object_get(mix, tn));
            json_object_set_new(mix, tn, json_integer(prev + 1));
        }
        json_t *out = json_pack("{s:s,s:I,s:s,s:s,s:I,s:I,s:I,s:I,s:I,s:I,s:o}",
                                "format", "gguf",
                                "version", (json_int_t)qg_version(g),
                                "architecture", qg_architecture(g) ? qg_architecture(g) : "",
                                "name", qg_name(g) ? qg_name(g) : "",
                                "alignment", (json_int_t)qg_alignment(g),
                                "data_offset", (json_int_t)qg_data_offset(g),
                                "file_bytes", (json_int_t)qg_file_bytes(g),
                                "tensors", (json_int_t)tc,
                                "parameters", (json_int_t)params,
                                "payload_bytes", (json_int_t)payload,
                                "quant_mix", mix);
        if (!out || json_dumpf(out, stdout, JSON_COMPACT) < 0)
            errx(1, "could not write GGUF inspect JSON");
        puts("");
        json_decref(out);
        qg_close(g);
        return 0;
    }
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
