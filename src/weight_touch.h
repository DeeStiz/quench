// Every byte contributes to a per-threadgroup digest. Byte positions are
// relative to the tensor, so both loader arms produce the same checksums.
#ifndef QUENCH_WEIGHT_TOUCH_H
#define QUENCH_WEIGHT_TOUCH_H

inline uint weight_word(device const uchar *bytes, uint word) {
  return as_type<uint>(uchar4(((device const packed_uchar4 *)bytes)[word]));
}

// MLX binds small host arrays through the constant address space.
inline uint weight_word(constant uchar *bytes, uint word) {
  return as_type<uint>(uchar4(((constant packed_uchar4 *)bytes)[word]));
}

template <typename Bytes>
inline uint weight_sum(Bytes bytes, uint count, uint thread_index,
                       uint thread_count) {
  uint sum = 0;
  for (uint i = thread_index; i < count / 16; i += thread_count)
    for (uint j = 0; j < 4; ++j)
      sum += weight_word(bytes, 4 * i + j) ^ i;
  for (uint i = count / 16 * 16 + thread_index; i < count; i += thread_count)
    sum += uint(bytes[i]) << ((i % 4) * 8);
  return sum;
}

#endif
