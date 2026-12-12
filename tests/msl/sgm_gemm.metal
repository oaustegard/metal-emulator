// simdgroup_matrix kernels. 32x32 tiled GEMM: one threadgroup of 128 threads (4 SIMD-groups),
// each SIMD-group computes a 16x16 block of C as 2x2 8x8 tiles, K in 4 steps of 8.
// A (32x32 row-major) and B are staged into threadgroup memory with barriers; B is
// either [k][n] (BT = 0) or stored transposed [n][k] and loaded with the transpose flag (BT = 1).
#include <metal_stdlib>
using namespace metal;

template <class TIN, class TACC, int BT>
kernel void sgm_gemm(device const TIN * A [[buffer(0)]], device const TIN * B [[buffer(1)]], device TACC * C [[buffer(2)]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup TIN sa[32 * 32];
    threadgroup TIN sb[32 * 32];
    threadgroup TACC sc[32 * 32];
    for (int i = tid; i < 32 * 32; i += 128) { sa[i] = A[i]; sb[i] = B[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int bi = sg / 2, bj = sg % 2;
    simdgroup_matrix<TACC, 8, 8> acc[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<TACC, 8, 8>(TACC(0));
    for (int kk = 0; kk < 4; kk++) {
        simdgroup_matrix<TIN, 8, 8> a[2], b[2];
        for (int i = 0; i < 2; i++) simdgroup_load(a[i], sa + (bi * 16 + i * 8) * 32 + kk * 8, 32);
        for (int j = 0; j < 2; j++) {
            if (BT) simdgroup_load(b[j], sb + (bj * 16 + j * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            else    simdgroup_load(b[j], sb + (kk * 8) * 32 + bj * 16 + j * 8, 32);
        }
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    // to threadgroup memory first, then out, so both store targets are exercised
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        simdgroup_store(acc[i][j], sc + (bi * 16 + i * 8) * 32 + bj * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 32; i += 128) C[i] = sc[i];
}
template [[host_name("gemm_f32")]] kernel void sgm_gemm<float, float, 0>(device const float *, device const float *, device float *, ushort, ushort);
template [[host_name("gemm_f32_bt")]] kernel void sgm_gemm<float, float, 1>(device const float *, device const float *, device float *, ushort, ushort);
template [[host_name("gemm_f16")]] kernel void sgm_gemm<half, float, 0>(device const half *, device const half *, device float *, ushort, ushort);
template [[host_name("gemm_f16_bt")]] kernel void sgm_gemm<half, float, 1>(device const half *, device const half *, device float *, ushort, ushort);
template [[host_name("gemm_f16_f16")]] kernel void sgm_gemm<half, half, 0>(device const half *, device const half *, device half *, ushort, ushort);
template [[host_name("gemm_bf16")]] kernel void sgm_gemm<bfloat, float, 0>(device const bfloat *, device const bfloat *, device float *, ushort, ushort);

// load at an origin with a pitch, transposed store, from device memory directly
// in: float [16][20] ; out: float [16][20], tile (r0, c0) of `in` (8x8) stored transposed at (r1, c1)
kernel void sgm_origin(device const float * in [[buffer(0)]], device float * out [[buffer(1)]]) {
    simdgroup_float8x8 m;
    simdgroup_load(m, in, 20, ulong2(3, 5));            // origin (x = column 3, y = row 5)
    simdgroup_store(m, out, 20, ulong2(9, 4), true);    // transposed, at column 9, row 4
}

// thread_elements: lane l holds elements (fm, fn), (fm, fn+1); write l, 100 + l into them, store
kernel void sgm_thread_elements(device float * out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8, 8>(-1.0f);
    m.thread_elements() = float2(lane, 100 + lane);
    simdgroup_store(m, out, 8);
}

// diagonal constructor, multiply without accumulate
kernel void sgm_diag(device const float * A [[buffer(0)]], device float * out [[buffer(1)]]) {
    simdgroup_float8x8 a, i2(2.0f), d;
    simdgroup_load(a, A, 8);
    simdgroup_multiply(d, a, i2);
    simdgroup_store(d, out, 8);
}

// The tile is written by the first 64 threads (two SIMD-groups) and read by simdgroup 0 with no barrier.
template <int BAR>
kernel void sgm_tile_race(device float * out [[buffer(0)]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tile[64];
    if (tid < 64) tile[tid] = tid;
    if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        simdgroup_float8x8 m;
        simdgroup_load(m, tile, 8);
        simdgroup_store(m, out, 8);
    }
}
template [[host_name("sgm_race_nobar")]] kernel void sgm_tile_race<0>(device float *, ushort, ushort);
template [[host_name("sgm_race_bar")]] kernel void sgm_tile_race<1>(device float *, ushort, ushort);

// only half the lanes reach the load
kernel void sgm_divergent(device float * out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile[64];
    for (int i = lane; i < 64; i += 32) tile[i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16) {
        simdgroup_float8x8 m;
        simdgroup_load(m, tile, 8);
        simdgroup_store(m, out, 8);
    }
}
