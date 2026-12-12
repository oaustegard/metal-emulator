// Control-flow fixtures for metal_run.swift run against validation/mac/stub/Metal.swift's fake
// device (METAL_STUB_FAKE=1). The fake runs no kernel; it fails a kernel named *fault* at run
// time and one named *nopipe* at pipeline creation. On a real Metal device all of these compile
// and run normally: only broken.metal fails there.
#include <metal_stdlib>
using namespace metal;

kernel void fx_ok(device float *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = float(i); }
kernel void fx_fault(device float *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = 1.0f; }
kernel void fx_nopipe(device float *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = 2.0f; }
