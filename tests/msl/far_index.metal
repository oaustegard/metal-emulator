// An index that jumps over the 4 KiB redzone and lands in another bound buffer (review, Important 5).
// The host picks delta so a[delta + tid] is b[tid]. The write derives from `a`, so it is out of bounds in `a`.
#include <metal_stdlib>
using namespace metal;
kernel void far_write(device float* a [[buffer(0)]], device float* b [[buffer(1)]], constant long& delta [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    a[delta + tid] = 42.f;      // delta chosen by host to land exactly on b[tid]
}
// The same distance through integer arithmetic on the address (inttoptr): no base the pass can name.
kernel void far_write_walk(device float * a [[buffer(0)]], device float * b [[buffer(1)]], constant long & delta [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    ulong addr = (ulong)a + (ulong)(delta * 4) + (ulong)tid * 4;
    *(device float *)addr = 42.f;
}
// In bounds, derived from the argument: no diagnostic.
kernel void near_write(device float * a [[buffer(0)]], device float * b [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    a[tid] = 1.f;
    b[tid] = 2.f;
}
