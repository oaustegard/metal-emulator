// matmul2d with a static K = 32 looping over a K that is not a multiple of 32: the k tail.
// Rule under test (runtime/include/msl/mpp.h, "Edges, k"; measured on the M5 Max with
// validation/jobs/erisinky): every run reduces over all 32 k of its step and reads an operand
// whose k extent is shorter through its strides, so the memory after the extent enters the sum.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct TailArgs { int K, nt; };

// Left operand short along k (the measured case): X is device half [nt][K] with row stride K,
// sliced at k0. Each step's 64 x 32 weight tile is copied from Wp [64][Kp] (Kp = K rounded up to
// 32) without zeroing columns k >= K, so the elements read past X's extent meet nonzero weights.
//   C[t][r] = sum_{k < Kp} X_mem[t * K + k] * Wp[r][k]     for t < nt
// CO = 1: cooperative destination stored at the end; CO = 0: the device tensor C is the
// destination of every run (multiply_accumulate into C, which starts at 0).
template <int CO>
kernel void k_tail_left(device const half * X [[buffer(0)]], device const half * Wp [[buffer(1)]],
                        device float * C [[buffer(2)]], constant TailArgs & a [[buffer(3)]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[64 * 32];
    const int K = a.K, Kp = (K + 31) / 32 * 32;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 64));
    auto tX = tensor((device half *) X, dextents<int32_t, 2>(K, a.nt), array<int, 2>({1, K}));
    auto tC = tensor(C, dextents<int32_t, 2>(64, a.nt), array<int, 2>({1, 64}));
    matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 64 * 32; i += 32) sa[i] = Wp[(i / 32) * Kp + k0 + i % 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        if (CO) mm.run(sx, tA, cT);
        else mm.run(sx, tA, tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (CO) cT.store(tC);
}
template [[host_name("k_tail_left_coop")]] kernel void k_tail_left<1>(device const half *, device const half *, device float *,
                                                                      constant TailArgs &, ushort);
template [[host_name("k_tail_left_tens")]] kernel void k_tail_left<0>(device const half *, device const half *, device float *,
                                                                      constant TailArgs &, ushort);

// Right operand short along k (not measured; the emulator applies the same rule by analogy):
// W is device half [64][K] viewed as a (K, 64) tensor with row stride K, sliced at k0. Each
// step's 16 x 32 activation tile is copied from Xp [16][Kp] without zeroing columns k >= K.
//   C[t][r] = sum_{k < Kp} Xp[t][k] * W_mem[r * K + k]     for t < nt
kernel void k_tail_right(device const half * Xp [[buffer(0)]], device const half * W [[buffer(1)]],
                         device float * C [[buffer(2)]], constant TailArgs & a [[buffer(3)]],
                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sx[16 * 32];
    const int K = a.K, Kp = (K + 31) / 32 * 32;
    auto tXs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sx, dextents<int32_t, 2>(32, 16));
    auto tW = tensor((device half *) W, dextents<int32_t, 2>(K, 64), array<int, 2>({1, K}));
    auto tC = tensor(C, dextents<int32_t, 2>(64, a.nt), array<int, 2>({1, 64}));
    matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tXs), decltype(tW), float>();
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 16 * 32; i += 32) sx[i] = Xp[(i / 32) * Kp + k0 + i % 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tXs, tW.slice(k0, 0), cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cT.store(tC);
}
