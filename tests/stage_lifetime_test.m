// Keep one outer pool alive across model switches, like a long-lived host.
#import "../src/stage_device.m"
#include <assert.h>

int main(void) {
  int failures = 0;
  @autoreleasepool {
    for (int pass = 0; pass < 2; ++pass) {
      assert(stage_open("build/stages.metallib") == 0);
      FILE *file = tmpfile();
      assert(file);
      int fd = fileno(file);
      uint32_t word = 0x12345678;
      assert(write(fd, &word, sizeof word) == (ssize_t)sizeof word);

      int data = stage_buffer(4096), read = stage_buffer(4096);
      int view = stage_map_file(fd, 0, sizeof word);
      assert(data >= 0 && read >= 0 && view >= 0);
      __weak id<MTLBuffer> dataBuffer, readBuffer, viewBuffer, slabBuffer;
      @autoreleasepool {
        dataBuffer = buffers[data];
        readBuffer = buffers[read];
        viewBuffer = buffers[view];
      }
      // No pool local to these calls. A contents accessor on a temporary
      // Objective-C receiver can retain the buffer until the outer pool drains.
      uint32_t slot, *params;
      uint64_t address;
      assert(!take_constant(&slot, &params, &address));
      @autoreleasepool {
        slabBuffer = slabs[slot / SLAB_SLOTS];
        StageOp *op = [StageOp new];
        op.constant = slot + 1;
        op.generation = generation;
        [ops addObject:op];
        assert(stage_save_range(0, 1) == 0);
      }
      assert(!stage_patch_saved_u32(0, 0, 3, word) && params[3] == word);
      uint32_t *ptr = stage_data(data);
      assert(ptr && !stage_data(view));
      // Model adapters expect fresh state to start at zero.
      for (size_t i = 0; i < 4096 / sizeof *ptr; ++i)
        assert(ptr[i] == 0);
      memset(ptr, 0xff, 4096);
      *ptr = word;
      assert(!stage_read_file(read, fd, 0, sizeof word));
      const uint32_t *mappedPtr = stage_mapped_data(view);
      assert(mappedPtr && *mappedPtr == word && *ptr == word);
      assert(!stage_seal_buffer(read));
      uint64_t length;
      const char *piece = stage_map_ple_fd(fd, &length);
      assert(piece && length == sizeof word && !memcmp(piece, &word, length));
      fclose(file);
      stage_close();
      // Metal can finish dropping residency references asynchronously. Keep
      // the outer pool intact, so an inner pointer retained until the pool
      // drains still fails this check.
      for (int i = 0; i < 250 && (dataBuffer || readBuffer || viewBuffer || slabBuffer); ++i)
        usleep(1000);
      if (dataBuffer || readBuffer || viewBuffer || slabBuffer || mapped_count) {
        fprintf(stderr, "pass %d retained data=%d read=%d view=%d slab=%d PLE=%u\n",
                pass, dataBuffer != nil, readBuffer != nil, viewBuffer != nil,
                slabBuffer != nil, mapped_count);
        failures++;
      }
    }
  }
  if (failures)
    return 1;
  puts("Stage buffers and PLE maps released at each close");
  return 0;
}
