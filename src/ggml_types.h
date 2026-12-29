// The packed types that Quench's kernels read, for C and Metal: X(number in GGUF,
// name in kernels). No GGUF file holds nvfp4_wide: src/microscaled.h writes it.
#ifndef QUENCH_GGML_TYPES_H
#define QUENCH_GGML_TYPES_H

#define QD_GGML_TYPES(X)                                                       \
  X(2, q4_0) X(8, q8_0) X(10, q2_k) X(11, q3_k) X(12, q4_k) X(13, q5_k)        \
  X(14, q6_k) X(40, nvfp4) X(42, q2_0) X(16, iq2_xxs) X(17, iq2_xs)            \
  X(18, iq3_xxs) X(19, iq1_s) X(21, iq3_s) X(22, iq2_s) X(23, iq4_xs)          \
  X(29, iq1_m) X(3, q4_1) X(6, q5_0) X(7, q5_1) X(20, iq4_nl) X(39, ggml_mxfp4)  \
  X(100, nvfp4_wide)

#endif
