// matmul2d against numpy. The test appends explicit instantiations of mm_t, one per
// (scope, SOLO = 1 for execution_thread, transpose_left, transpose_right, mode, space, destination), named
// mm_<scope>_<tl><tr>_<mul|acc>_<dev|tg>_<tens|coop>; see tests/test_mpp.py.
//
// Shapes: D (M=32 x N=32) = A (32 x K=32) * B (K x N). Memory:
//   A: !tl -> A[m][k] (pitch K), tl -> A[k][m] (pitch M)   (extents (K,M) / (M,K))
//   B: !tr -> B[k][n] (pitch N), tr -> B[n][k] (pitch K)   (extents (N,K) / (K,N))
//   D: D[m][n], pitch N (extents (N,M)); multiply_accumulate adds the D already in memory
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int MM = 32, NN = 32, KK = 32;

template <class SC, int SOLO, int TL, int TR, int ACC, int TG, int CO>
kernel void mm_t(device const half * A [[buffer(0)]], device const half * B [[buffer(1)]], device float * C [[buffer(2)]],
                 ushort tid [[thread_index_in_threadgroup]], ushort nthr [[threads_per_threadgroup]]) {
    threadgroup half sa[MM * KK];
    threadgroup half sb[KK * NN];
    half * pa = (half *) A;
    half * pb = (half *) B;
    if (TG) {
        for (int i = tid; i < MM * KK; i += nthr) { sa[i] = A[i]; sb[i] = B[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pa = (half *) sa;
        pb = (half *) sb;
    }
    if (SOLO && tid != 0) return;   // execution_thread: one thread runs the op
    const int a0 = TL ? MM : KK, a1 = TL ? KK : MM;   // extents of A: (K, M) or (M, K)
    const int b0 = TR ? KK : NN, b1 = TR ? NN : KK;   // extents of B: (N, K) or (K, N)
    auto ta = tensor(pa, dextents<int32_t, 2>(a0, a1), array<int, 2>({1, a0}));
    auto tb = tensor(pb, dextents<int32_t, 2>(b0, b1), array<int, 2>({1, b0}));
    auto tc = tensor(C, dextents<int32_t, 2>(NN, MM), array<int, 2>({1, NN}));
    matmul2d<matmul2d_descriptor(MM, NN, KK, TL != 0, TR != 0, false,
                                 ACC ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply), SC> mm;
    if (CO) {
        auto ct = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
        if (ACC) ct.load(tc);
        mm.run(ta, tb, ct);
        ct.store(tc);
    } else {
        mm.run(ta, tb, tc);
    }
}

// ---- dynamic-K slicing loop, as erisinky's k_wo_post_sg ---------------------------------
// X: half [NT][K] activations (tokens x K); W: half [64][K] weights; C: float [16][64]
// C[t][r] = sum_k X[t][k] * W[r][k] for t < nt; other rows of C are not written (clipped).
// The weight tile sa [64][32] is staged per k step; the op is one per simdgroup:
// matmul2d_descriptor(16, 64, 32, false, true, false, multiply_accumulate), execution_simdgroup.
struct SliceArgs { int K, nt; };
kernel void mm_slice_loop(device const half * X [[buffer(0)]], device const half * W [[buffer(1)]], device float * C [[buffer(2)]],
                          constant SliceArgs & a [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[64 * 32];
    const int K = a.K;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 64));
    auto tX = tensor((device half *) X, dextents<int32_t, 2>(K, a.nt), array<int, 2>({1, K}));
    auto tC = tensor(C, dextents<int32_t, 2>(64, a.nt), array<int, 2>({1, 64}));
    matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 64 * 32; i += 32) {
            const int r = i / 32, kk = i % 32;
            sa[i] = (k0 + kk < K) ? W[r * K + k0 + kk] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cT.store(tC);
}

// K is dynamic: one run loops over the whole K extent of the operands.
kernel void mm_dynamic_k(device const half * A [[buffer(0)]], device const half * B [[buffer(1)]], device float * C [[buffer(2)]],
                         constant SliceArgs & a [[buffer(3)]]) {
    const int K = a.K;
    auto ta = tensor((device half *) A, dextents<int32_t, 2>(K, 16), array<int, 2>({1, K}));
    auto tb = tensor((device half *) B, dextents<int32_t, 2>(K, 32), array<int, 2>({1, K}));
    auto tc = tensor(C, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 32}));
    matmul2d<matmul2d_descriptor(16, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroup> mm;
    mm.run(ta, tb, tc);
}

// ---- cooperative tensor element map ----------------------------------------------------
// out[tid * 70 + i] = (col << 16 | row) of slot i, or -1 for an invalid slot; out[tid*70+69] = capacity.
template <class SC, int N, int M>
kernel void coop_map(device int * out [[buffer(0)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[16];
    auto tl = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(1, M));
    auto tr = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(N, 1));
    matmul2d<matmul2d_descriptor(M, N, 1, false, false, false), SC> mm;
    auto ct = mm.template get_destination_cooperative_tensor<decltype(tl), decltype(tr), float>();
    device int * o = out + tid * 70;
    for (int i = 0; i < 68; ++i) o[i] = -2;
    for (int i = 0; i < ct.get_capacity() && i < 68; ++i) {
        if (ct.is_valid_element(i)) { const auto ix = ct.get_multidimensional_index(i); o[i] = (ix[0] << 16) | ix[1]; } else o[i] = -1;
    }
    o[69] = ct.get_capacity();
}
template [[host_name("coop_map_sg_64_16")]] kernel void coop_map<execution_simdgroup, 64, 16>(device int *, ushort);
template [[host_name("coop_map_sg4_64_32")]] kernel void coop_map<execution_simdgroups<4>, 64, 32>(device int *, ushort);
template [[host_name("coop_map_thr_32_16")]] kernel void coop_map<execution_thread, 32, 16>(device int *, ushort);
template [[host_name("coop_map_sg_20_16")]] kernel void coop_map<execution_simdgroup, 20, 16>(device int *, ushort);

// zero-filled fresh cooperative tensor: store without running
kernel void coop_fresh(device float * C [[buffer(0)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[16];
    auto tl = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(1, 16));
    auto tr = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 1));
    auto tc = tensor(C, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 32}));
    matmul2d<matmul2d_descriptor(16, 32, 1), execution_simdgroup> mm;
    auto ct = mm.template get_destination_cooperative_tensor<decltype(tl), decltype(tr), float>();
    ct.store(tc);
}

// ---- barrier between a threadgroup tile's stores and the op reading it -----------------
// BAR = 0: no barrier (a race across SIMD-groups); the tile is written by all 128 threads.
template <int BAR>
kernel void mm_tile_race(device const half * A [[buffer(0)]], device float * C [[buffer(1)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    for (int i = tid; i < 32 * 32; i += 128) { sa[i] = A[i]; sb[i] = A[i]; }
    if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ta = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 32));
    auto tb = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(32, 32));
    auto tc = tensor(C, dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));
    matmul2d<matmul2d_descriptor(32, 32, 32), execution_simdgroups<4>> mm;
    mm.run(ta, tb, tc);
}
template [[host_name("mm_tile_race_nobar")]] kernel void mm_tile_race<0>(device const half *, device float *, ushort);
template [[host_name("mm_tile_race_bar")]] kernel void mm_tile_race<1>(device const half *, device float *, ushort);

// threads of a simdgroup that do not reach the op
kernel void mm_divergent(device const half * A [[buffer(0)]], device float * C [[buffer(1)]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sa[32 * 32];
    for (int i = lane; i < 32 * 32; i += 32) sa[i] = A[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ta = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 32));
    auto tc = tensor(C, dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));
    matmul2d<matmul2d_descriptor(32, 32, 32), execution_simdgroup> mm;
    if (lane < 16) mm.run(ta, ta, tc);
}
