// The packed types of ggml that Quench reads, for C and Metal: X(number in GGUF,
// name in kernels).
#ifndef QUENCH_GGML_TYPES_H
#define QUENCH_GGML_TYPES_H

#define QD_GGML_TYPES(X)                                                       \
  X(2, q4_0) X(8, q8_0) X(10, q2_k) X(11, q3_k) X(12, q4_k) X(13, q5_k)        \
  X(14, q6_k) X(42, q2_0)

#endif
