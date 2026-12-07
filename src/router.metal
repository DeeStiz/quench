#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// X is [rows, 2048], W is [256, 2048]. The adapter records scores in BF16.
kernel void router(device bfloat *x [[buffer(0)]],
                   device bfloat *w [[buffer(1)]],
                   device bfloat *scores [[buffer(2)]],
                   constant uint &rows [[buffer(3)]],
                   uint2 tile [[threadgroup_position_in_grid]]) {
    using shape = dextents<int, 2>;
    tensor<device bfloat, shape, tensor_inline> tokens(x, shape(2048, rows));
    tensor<device bfloat, shape, tensor_inline> weights(w, shape(2048, 256));
    tensor<device bfloat, shape, tensor_inline> output(scores, shape(256, rows));
    constexpr auto descriptor = matmul2d_descriptor(32, 32, int(dynamic_extent), false, true);
    matmul2d<descriptor, execution_simdgroups<4>> product;
    auto lhs = tokens.slice(0, tile.y * 32);
    auto rhs = weights.slice(0, tile.x * 32);
    auto dst = output.slice(tile.x * 32, tile.y * 32);
    product.run(lhs, rhs, dst);
}
