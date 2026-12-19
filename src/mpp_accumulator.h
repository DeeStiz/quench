// MSL 4.1 can retain the local address space in decltype(operand).
// Deduce the unqualified operand types from references for MPP.
#ifndef QUENCH_MPP_ACCUMULATOR_H
#define QUENCH_MPP_ACCUMULATOR_H
template <class Op, class L, class R>
inline auto mpp_accumulator(thread Op &op, thread L &, thread R &) {
  return op.template get_destination_cooperative_tensor<L, R, float>();
}

#endif
