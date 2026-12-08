/* Offline inventory for the first Qwen4 text completion in Quench. All payloads stay on disk. */
#include <err.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdckdint.h>
#include <sys/stat.h>
#include <unistd.h>

#include <jansson.h>

enum component { BACKBONE, MTP, PLE, VISION, COMPONENTS };
static const char *const labels[] = {"backbone", "mtp", "ple", "vision"};

struct inventory {
    uint64_t payload[COMPONENTS];
    uint64_t files, tensors, disk_bytes;
};

struct span {
    uint64_t begin, end;
};

static int open_file(int directory, const char *name, uint64_t *size)
{
    int fd = openat(directory, name, O_RDONLY | O_NONBLOCK);
    if (fd < 0) err(1, "%s", name);
    struct stat st;
    if (fstat(fd, &st) < 0) err(1, "stat %s", name);
    if (!S_ISREG(st.st_mode) || st.st_size < 0) errx(1, "%s: expected regular file", name);
    *size = (uint64_t)st.st_size;
    return fd;
}

static void read_exact(int fd, void *buffer, size_t size, const char *name)
{
    char *p = buffer;
    while (size) {
        ssize_t n = read(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) err(1, "read %s", name);
        if (n == 0) errx(1, "%s: unexpected end of file", name);
        size -= (size_t)n;
        p += n;
    }
}

static json_t *read_object(int fd, uint64_t size, const char *name)
{
    /* The safetensors limit also bounds the local index parser. */
    if (!size || size > 100000000) errx(1, "%s: invalid metadata length", name);
    char *bytes = malloc((size_t)size);
    if (!bytes) errx(1, "out of memory reading %s", name);
    read_exact(fd, bytes, (size_t)size, name);
    json_error_t error;
    json_t *obj = json_loadb(bytes, (size_t)size, JSON_REJECT_DUPLICATES, &error);
    free(bytes);
    if (!obj) errx(1, "%s: %s", name, error.text);
    if (!json_is_object(obj)) errx(1, "%s: expected JSON object", name);
    return obj;
}

static const char *string_value(json_t *obj, const char *context)
{
    if (!json_is_string(obj)) errx(1, "%s: expected string", context);
    const char *s = json_string_value(obj);
    if (strlen(s) != (size_t)json_string_length(obj)) errx(1, "%s: embedded NUL", context);
    return s;
}

static uint64_t unsigned_value(json_t *obj, const char *context)
{
    if (!json_is_integer(obj) || json_integer_value(obj) < 0)
        errx(1, "%s: expected nonnegative integer", context);
    return (uint64_t)json_integer_value(obj);
}

static enum component classify(const char *name)
{
    if (strncmp(name, "language_model.", sizeof("language_model.") - 1) == 0) {
        if (strstr(name, ".ple_embedding.ngram_embedding.shards.")) return PLE;
        return BACKBONE;
    }
    if (strncmp(name, "mtp.", 4) == 0) return MTP;
    if (strncmp(name, "vision_tower.", 13) == 0) return VISION;
    errx(1, "%s: unknown Qwen4 tensor namespace", name);
}

static struct span tensor_span(const char *name, json_t *tensor, uint64_t payload)
{
    const char *dtype = string_value(json_object_get(tensor, "dtype"), name);
    uint64_t bytes;
    if (!strcmp(dtype, "BF16")) bytes = 2;
    else if (!strcmp(dtype, "U32")) bytes = 4;
    else if (!strcmp(dtype, "I64")) bytes = 8;
    else errx(1, "%s: unsupported tensor dtype %s", name, dtype);
    json_t *shape = json_object_get(tensor, "shape");
    if (!json_is_array(shape)) errx(1, "%s: invalid shape", name);
    for (size_t i = 0; i < json_array_size(shape); ++i) {
        uint64_t dim = unsigned_value(json_array_get(shape, i), name);
        if (ckd_mul(&bytes, bytes, dim)) errx(1, "%s: shape overflow", name);
    }
    json_t *range = json_object_get(tensor, "data_offsets");
    if (!json_is_array(range) || json_array_size(range) != 2)
        errx(1, "%s: invalid data_offsets", name);
    struct span s = {
        unsigned_value(json_array_get(range, 0), name),
        unsigned_value(json_array_get(range, 1), name)
    };
    if (s.end > payload || s.end < s.begin || s.end - s.begin != bytes)
        errx(1, "%s: payload range disagrees with file bounds or shape", name);
    return s;
}

static int order_spans(const void *a, const void *b)
{
    const struct span *x = a, *y = b;
    if (x->begin != y->begin) return x->begin < y->begin ? -1 : 1;
    return (x->end > y->end) - (x->end < y->end);
}

static void inspect_shard(int directory, const char *name, json_t *map, struct inventory *inv, json_t *manifest)
{
    uint64_t size;
    int fd = open_file(directory, name, &size);
    unsigned char prefix[8];
    if (size < sizeof(prefix)) errx(1, "%s: truncated length prefix", name);
    read_exact(fd, prefix, sizeof(prefix), name);
    uint64_t header_size = 0;
    for (unsigned i = 0; i < 8; ++i) header_size |= (uint64_t)prefix[i] << (i * 8);
    if (header_size > size - sizeof(prefix)) errx(1, "%s: truncated header", name);
    json_t *header = read_object(fd, header_size, name);
    close(fd);
    uint64_t payload_size = size - sizeof(prefix) - header_size;
    size_t capacity = json_object_size(header);
    struct span *spans = calloc(capacity ? capacity : 1, sizeof(*spans));
    if (!spans) errx(1, "out of memory indexing %s", name);
    size_t count = 0;
    const char *key;
    json_t *value;
    json_object_foreach(header, key, value) {
        if (!strcmp(key, "__metadata__")) continue;
        const char *assigned = string_value(json_object_get(map, key), key);
        if (strcmp(assigned, name)) errx(1, "%s: wrong shard for %s", name, key);
        struct span s = tensor_span(key, value, payload_size);
        spans[count++] = s;
        enum component part = classify(key);
        uint64_t *total = &inv->payload[part];
        if (ckd_add(total, *total, s.end - s.begin)) errx(1, "payload total overflow");
        if (manifest && part == BACKBONE && s.begin != s.end) {
            json_t *extent = json_pack("{s:s,s:I,s:I}", "shard", name,
                                       "offset", (json_int_t)(8 + header_size + s.begin),
                                       "bytes", (json_int_t)(s.end - s.begin));
            if (!extent || json_object_set_new(manifest, key, extent) < 0)
                errx(1, "out of memory building backbone manifest");
        }
    }
    qsort(spans, count, sizeof(*spans), order_spans);
    uint64_t end = 0;
    for (size_t i = 0; i < count; ++i) {
        if (spans[i].begin != end) errx(1, "%s: gap or overlap in tensor ranges", name);
        end = spans[i].end;
    }
    if (end != payload_size) errx(1, "%s: unindexed trailing data", name);
    if (ckd_add(&inv->disk_bytes, inv->disk_bytes, size)) errx(1, "disk size overflow");
    inv->files++;
    inv->tensors += count;
    free(spans);
    json_decref(header);
}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[1], "inspect") && strcmp(argv[1], "backbone-manifest")))
        errx(2, "usage: quench {inspect|backbone-manifest} CHECKPOINT");
    json_t *manifest = NULL;
    if (!strcmp(argv[1], "backbone-manifest")) {
        manifest = json_object();
        if (!manifest) errx(1, "out of memory building backbone manifest");
    }
    int directory = open(argv[2], O_RDONLY | O_DIRECTORY);
    if (directory < 0) err(1, "%s", argv[2]);
    const char *index_name = "model.safetensors.index.json";
    uint64_t index_size;
    int fd = open_file(directory, index_name, &index_size);
    json_t *index = read_object(fd, index_size, index_name);
    close(fd);
    json_t *map = json_object_get(index, "weight_map");
    if (!json_is_object(map) || !json_object_size(map))
        errx(1, "%s: expected nonempty weight_map", index_name);
    json_t *files = json_object();
    if (!files) errx(1, "out of memory reading index");
    const char *key;
    json_t *value;
    json_object_foreach(map, key, value) {
        const char *name = string_value(value, key);
        if (!*name || strchr(name, '/') || !strcmp(name, ".") || !strcmp(name, ".."))
            errx(1, "%s: shard must be a filename", key);
        if (json_object_set_new(files, name, json_true()) < 0)
            errx(1, "out of memory indexing shards");
    }
    struct inventory inv = {0};
    json_object_foreach(files, key, value) {
        inspect_shard(directory, key, map, &inv, manifest);
    }
    if (inv.tensors != (uint64_t)json_object_size(map)) errx(1, "missing indexed tensors");
    if (manifest) {
        if (json_dumpf(manifest, stdout, JSON_COMPACT | JSON_SORT_KEYS) < 0)
            errx(1, "could not write backbone manifest");
        puts("");
        json_decref(manifest);
    } else {
        printf("{\"shards\":%" PRIu64 ",\"tensors\":%" PRIu64 ",\"shard_file_bytes\":%" PRIu64
               ",\"payload_bytes\":{", inv.files, inv.tensors, inv.disk_bytes);
        for (size_t i = 0; i < COMPONENTS; ++i)
            printf("%s\"%s\":%" PRIu64, i ? "," : "", labels[i], inv.payload[i]);
        puts("}}");
    }
    json_decref(files);
    json_decref(index);
    close(directory);
    return 0;
}
