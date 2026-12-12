"""simdgroup_matrix: tiled GEMM, origin / transpose, thread_elements, detectors."""
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

SRC = Path(__file__).parent / "msl" / "sgm_gemm.metal"


@pytest.fixture(scope="module")
def lib():
    return host.Library(str(build.compile(str(SRC), flavour="checked").path))


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even


def gemm(lib, name, A, B, bt, in_dtype, out_dtype):
    mem_b = np.ascontiguousarray(B.T) if bt else B
    bc = host.Buffer.zeros(32 * 32 * np.dtype(out_dtype).itemsize)
    r = lib.dispatch(name, threads=(128, 1, 1), threadgroup=(128, 1, 1),
                     buffers={0: host.Buffer.from_numpy(A), 1: host.Buffer.from_numpy(mem_b), 2: bc})
    return r, bc.numpy(out_dtype, (32, 32))


@pytest.mark.parametrize("name,bt", [("gemm_f32", False), ("gemm_f32_bt", True)])
def test_gemm_f32(lib, name, bt):
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((32, 32), dtype=np.float32), rng.standard_normal((32, 32), dtype=np.float32)
    r, C = gemm(lib, name, A, B, bt, np.float32, np.float32)
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(C, A @ B, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name,bt", [("gemm_f16", False), ("gemm_f16_bt", True)])
def test_gemm_f16_inputs_f32_accumulate(lib, name, bt):
    rng = np.random.default_rng(2)
    A, B = rng.uniform(-1, 1, (32, 32)).astype(np.float16), rng.uniform(-1, 1, (32, 32)).astype(np.float16)
    r, C = gemm(lib, name, A, B, bt, np.float16, np.float32)
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(C, A.astype(np.float32) @ B.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_gemm_f16_accumulating_in_half(lib):
    rng = np.random.default_rng(3)
    A, B = rng.uniform(-1, 1, (32, 32)).astype(np.float16), rng.uniform(-1, 1, (32, 32)).astype(np.float16)
    r, C = gemm(lib, "gemm_f16_f16", A, B, False, np.float16, np.float16)
    assert not r.diagnostics, r.format()
    want = A.astype(np.float32) @ B.astype(np.float32)
    # four rounding steps to half (one per K block of 8) plus the final one
    np.testing.assert_allclose(C.astype(np.float32), want, rtol=2e-2, atol=2e-2)


def test_gemm_bfloat(lib):
    rng = np.random.default_rng(4)
    A, B = rng.uniform(-1, 1, (32, 32)).astype(np.float32), rng.uniform(-1, 1, (32, 32)).astype(np.float32)
    Ab, Bb = f32_to_bf16(A), f32_to_bf16(B)
    bc = host.Buffer.zeros(32 * 32 * 4)
    r = lib.dispatch("gemm_bf16", threads=(128, 1, 1), threadgroup=(128, 1, 1),
                     buffers={0: host.Buffer.from_numpy(Ab), 1: host.Buffer.from_numpy(Bb), 2: bc})
    assert not r.diagnostics, r.format()
    want = bf16_to_f32(Ab) @ bf16_to_f32(Bb)
    np.testing.assert_allclose(bc.numpy(np.float32, (32, 32)), want, rtol=1e-5, atol=1e-5)


def test_load_origin_pitch_and_transposed_store(lib):
    src = np.arange(16 * 20, dtype=np.float32).reshape(16, 20)
    out = host.Buffer.from_numpy(np.full((16, 20), -1.0, np.float32))
    r = lib.dispatch("sgm_origin", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: host.Buffer.from_numpy(src), 1: out})
    assert not r.diagnostics, r.format()
    tile = src[5:13, 3:11]
    want = np.full((16, 20), -1.0, np.float32)
    want[4:12, 9:17] = tile.T
    np.testing.assert_array_equal(out.numpy(np.float32, (16, 20)), want)


def test_thread_elements_follow_the_hardware_layout(lib):
    out = host.Buffer.zeros(64 * 4)
    r = lib.dispatch("sgm_thread_elements", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: out})
    assert not r.diagnostics, r.format()
    m = out.numpy(np.float32, (8, 8))
    for lane in range(32):
        q = lane // 4
        fm, fn = (q & 4) + ((lane // 2) % 4), (q & 2) * 2 + (lane % 2) * 2
        assert m[fm, fn] == lane and m[fm, fn + 1] == 100 + lane
    assert (m != -1).all()


def test_diagonal_constructor_and_multiply(lib):
    A = np.random.default_rng(5).standard_normal((8, 8), dtype=np.float32)
    out = host.Buffer.zeros(64 * 4)
    r = lib.dispatch("sgm_diag", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: host.Buffer.from_numpy(A), 1: out})
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(out.numpy(np.float32, (8, 8)), 2 * A, rtol=1e-6)


def tile_race(lib, name):
    out = host.Buffer.zeros(64 * 4)
    r = lib.dispatch(name, threads=(64, 1, 1), threadgroup=(64, 1, 1), buffers={0: out})
    return r, out.numpy(np.float32, (8, 8))


def test_race_detector_sees_missing_barrier_before_simdgroup_load(lib):
    r, _ = tile_race(lib, "sgm_race_nobar")
    races = [d for d in r.diagnostics if d["kind"] == "race"]
    assert not r.ok and races
    # SIMD-group 0 reads what SIMD-group 1 writes: cross-simdgroup, RAW or WAR by run order
    assert any(d["class"] == "cross-simdgroup" and d["hazard"] in ("RAW", "WAR") and d["severity"] == "error" for d in races)
    # and the SIMD-group's own writes read by other lanes of it are reported as lockstep
    assert any(d["class"] == "lockstep" for d in races)


def test_no_race_with_barrier(lib):
    r, got = tile_race(lib, "sgm_race_bar")
    assert not r.diagnostics, r.format()
    np.testing.assert_array_equal(got, np.arange(64, dtype=np.float32).reshape(8, 8))


def test_divergent_load_is_reported(lib):
    out = host.Buffer.zeros(64 * 4)
    r = lib.dispatch("sgm_divergent", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: out})
    assert r.has("collective_divergence")
