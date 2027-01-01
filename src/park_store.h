// Pure-C23 content-addressed persistent SSD parking/prefix blob store.
// Zero Metal or adapter dependencies; uses F_NOCACHE on macOS so spilled
// pages do not pollute the unified file cache. Writes are atomic via temp
// file + fsync + rename; reads verify magic, version, namespace, token IDs,
// length and SHA-256 digest before returning a hit.
#ifndef QUENCH_PARK_STORE_H
#define QUENCH_PARK_STORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qp_store qp_store;

// File size is header + token IDs (four bytes each) + payload.
enum { QPK_HEADER_BYTES = 88 };

typedef struct {
  uint32_t entries;
  uint64_t bytes;
  uint64_t max_bytes;
  uint64_t hits;
  uint64_t misses;
  uint64_t evictions;
  uint64_t corruptions;
} qp_stats;

// Compute a SHA-256 digest over arbitrary bytes.
void qp_sha256(const void *data, size_t len, uint8_t out[32]);

// Build a 32-byte namespace hash isolating entries by model digest,
// architecture name, KV format string, and binary layout version.
void qp_namespace_hash(const char *arch, const char *model_digest,
                       const char *kv_format, uint32_t layout_version,
                       uint8_t out[32]);

// Open (creating if absent) a bounded persistent store at dir. Rebuilds its
// in-memory header index from valid *.qpk files and removes stale *.tmp files.
// The files' modification times say when each entry was last used.
// max_bytes == 0 disables disk writes (returns NULL).
qp_store *qp_store_open(const char *dir, uint64_t max_bytes, char *err,
                        size_t err_size);
void qp_store_close(qp_store *s);

// Store payload for (ns_hash, ids[0..id_count)). An identical key only counts
// as used. Otherwise it commits atomically to disk and evicts
// least-recently-used entries until total bytes <= max_bytes. Returns 1 if
// stored, 0 if skipped (the entry exceeds max_bytes, or the disk has less
// than four times its size free), -1 on I/O or overflow error.
int qp_store_put(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                 uint32_t id_count, const void *payload, size_t payload_len,
                 char *err, size_t err_size);

// Retrieve the exact record for (ns_hash, ids[0..id_count)). Verifies header,
// namespace, token IDs, and SHA-256 over the payload. Corrupt files are
// unlinked and counted in stats.corruptions.
// Returns 1 on hit (*out_len set; if payload_len > out_cap returns 0 with
// *out_len set to required bytes), 0 on miss, -1 on a wrong argument or too
// little memory.
int qp_store_get(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                 uint32_t id_count, void *out_buf, size_t out_cap,
                 size_t *out_len);

// A payload in pieces, such as the memory of several device buffers, so that
// it needs no second copy in host memory.
typedef struct {
  void *data; // a put only reads it
  size_t bytes;
} qp_span;

// As qp_store_put and qp_store_get. tag is a number of the caller's that
// qp_store_next returns without reading the payload. A get fills the spans
// before it can check them: unless it returns 1, their content is undefined.
int qp_store_put_spans(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                       uint32_t id_count, uint32_t tag, const qp_span *spans,
                       size_t span_count, char *err, size_t err_size);
int qp_store_get_spans(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                       uint32_t id_count, const qp_span *spans, size_t span_count);

// The IDs belong to the store and last until their entry is dropped. used is when
// the entry was stored or last used, on the clock of qp_store_clock.
typedef struct {
  const uint32_t *ids;
  uint32_t id_count, tag;
  uint64_t used;
} qp_record;

// A count of uses: whatever is stored or used from now on gets a higher one.
uint64_t qp_store_clock(const qp_store *s);

// Walks the entries of ns_hash from *at = 0. Returns 0 after the last one.
int qp_store_next(const qp_store *s, const uint8_t ns_hash[32], uint32_t *at,
                  qp_record *out);
// Keeps one entry from being dropped, by a put or otherwise, until the next
// call, which counts as a use of it. A put that would need its space is
// skipped. NULL IDs hold nothing.
void qp_store_hold(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                   uint32_t id_count);
// Makes an entry the first to go when a put needs room.
void qp_store_expire(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                     uint32_t id_count);
// Deletes an entry. Returns 1 if it was there and not held.
int qp_store_drop(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                  uint32_t id_count);

// Find the longest stored entry in ns_hash whose token IDs are a prefix of
// ids[0..count). Writes the matched prefix length into *out_len (0 if none).
// If matched_ids is non-NULL and *out_len fits, returns 1 with *out_len set;
// actual payload can be fetched with qp_store_get(s, ns_hash, ids, *out_len, ...).
int qp_store_find_prefix(qp_store *s, const uint8_t ns_hash[32],
                         const uint32_t *ids, uint32_t count,
                         uint32_t *out_prefix_len);

void qp_store_stats(const qp_store *s, qp_stats *out);

// Private, single-operator persistent store wrapper shared across adapters.
// Opens <root>/<subdir> with 0700 ownership checks, O_NOFOLLOW directory open,
// and an exclusive non-blocking flock so concurrent processes never corrupt it.
typedef struct {
  qp_store *store;
  int lock_fd;
} qp_private_store;

int qp_private_open(qp_private_store *d, const char *root, const char *subdir,
                    uint64_t budget, char *err, size_t err_size);
void qp_private_close(qp_private_store *d);

// Compute a 32-byte namespace hash from OS build, kernel library file metadata
// (dev/ino/size/mtime/ctime), model directory shard metadata, arch name,
// KV format string, capacity, chunk and layout version — without reading
// model weights or depending on Jansson.
int qp_model_namespace_hash(const char *arch, const char *kv_format,
                            uint32_t layout_version, const char *model_dir,
                            const char *aux_dir, const char *library_path,
                            uint32_t capacity, uint32_t chunk,
                            uint8_t out[32]);

#ifdef __cplusplus
}
#endif

#endif
