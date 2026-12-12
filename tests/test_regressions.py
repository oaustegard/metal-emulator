"""Emulator false positives and gaps found by running third-party kernels (tools/erisinky).

Each test is a minimal standalone reproduction of something the emulator reported or did wrongly on
code that is correct on hardware. Fixed ones are plain tests; a new one is added as strict xfail
until fixed.
"""
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

MSL = Path(__file__).parent / "msl"


@pytest.fixture(scope="module")
def lasttg():
    return host.Library(str(build.compile(str(MSL / "lasttg_fence.metal"), flavour="checked").path))


def _run(lib, ntg=16):
    partial, out, ctr = host.Buffer.zeros(4 * ntg), host.Buffer.zeros(4), host.Buffer.zeros(4)
    rep = lib.dispatch("last_tg_sum", threadgroups=(ntg, 1, 1), threadgroup=(32, 1, 1),
                       buffers={0: partial, 1: out, 2: ctr})
    return rep, float(out.numpy(np.float32)[0])


def test_last_tg_idiom_computes_the_sum(lasttg):
    """The value is right (the emulator runs the idiom correctly); only the report is wrong."""
    rep, s = _run(lasttg)
    assert s == sum(range(1, 17))


def test_last_tg_idiom_reports_no_race(lasttg):
    """The fence + atomic counter handoff is a release/acquire edge (detect.cpp, "Happens-before through atomics")."""
    rep, _ = _run(lasttg)
    assert not rep.of_kind("race"), rep.format()


# ---- batch / prefill path (tools/erisinky/cases_batch.py)

@pytest.fixture(scope="module")
def vec4_lib():
    return host.Library(str(build.compile(str(MSL / "vec4_unaligned.metal"), flavour="checked").path))


def test_float4_store_at_8_byte_alignment(vec4_lib):
    out = host.Buffer.zeros(4 * 16)
    rep = vec4_lib.dispatch("store_f4_at_offset", threadgroups=(1, 1, 1), threadgroup=(32, 1, 1),
                            buffers={0: out, 1: host.Buffer.from_bytes(np.array([2], dtype=np.uint32).tobytes())})
    assert not rep.of_kind("fault"), rep.format()
    assert out.numpy(np.float32)[2:6].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_float4_load_at_8_byte_alignment(vec4_lib):
    src = host.Buffer.from_bytes(np.arange(16, dtype=np.float32).tobytes())
    out = host.Buffer.zeros(16)
    rep = vec4_lib.dispatch("load_f4_at_offset", threadgroups=(1, 1, 1), threadgroup=(32, 1, 1),
                            buffers={0: src, 1: out, 2: host.Buffer.from_bytes(np.array([2], dtype=np.uint32).tobytes())})
    assert not rep.of_kind("fault"), rep.format()
    assert out.numpy(np.float32).tolist() == [2.0, 3.0, 4.0, 5.0]


@pytest.fixture(scope="module")
def lasttg_mt():
    return host.Library(str(build.compile(str(MSL / "lasttg_fence_mt.metal"), flavour="checked").path))


def _run_mt(lib, ntg=16):
    partial, out, ctr = host.Buffer.zeros(4 * 32 * ntg), host.Buffer.zeros(4 * 8), host.Buffer.zeros(4)
    rep = lib.dispatch("last_tg_sum_mt", threadgroups=(ntg, 1, 1), threadgroup=(32, 1, 1), buffers={0: partial, 1: out, 2: ctr})
    return rep, float(out.numpy(np.float32)[:8].sum())


def test_last_tg_multithread_computes_the_sum(lasttg_mt):
    rep, s = _run_mt(lasttg_mt)
    assert s == sum(range(1, 16 * 32 + 1))


@pytest.mark.xfail(strict=True, reason=(
    "false positive that survives WP-H (happens-before through atomics): when the partials are written by threads other than the "
    "one that fences and bumps the counter (a threadgroup_barrier(mem_device) orders them before thread 0's fence), and several "
    "threads of the last threadgroup read them after a threadgroup barrier, the cross-threadgroup RAW is still reported. This is "
    "erisinky's last_tg() as k_mv (post=1), k_ctrl_apply and k_attn use it: those three decode cases still report races. "
    "Hardware: correct. Missing edges: barrier(mem_device) -> release by thread 0, and thread 0's acquire -> barrier -> the other readers."))
def test_last_tg_multithread_reports_no_race(lasttg_mt):
    """erisinky's real use of the idiom."""
    rep, _ = _run_mt(lasttg_mt)
    assert not rep.of_kind("race"), rep.format()


# ---- independent review: swizzle aliasing, shuffle range, missing stdlib, rewriter limits

def _lib(name, **kw):
    return host.Library(str(build.compile(str(MSL / name), flavour=kw.pop("flavour", "checked"), **kw).path))


def test_swizzle_assignment_from_the_same_vector():
    """`a.yx = a`, `v.xy = v.yx`, `s.wzyx = s` read the whole source before writing (review, Important 8)."""
    lib = _lib("swizzle_alias.metal")
    out = host.Buffer.zeros(4 * 32)
    lib.dispatch("swzk", threadgroups=(1, 1, 1), threadgroup=(1, 1, 1), buffers={0: out})
    exp = [2, 1, 3, 4, 2, 3, 1, 4, 3, 3, 3, 4, 1, 2, 4, 6, 2, 2, 2, 3, 4, 3, 2, 1, 5, 4]
    assert out.numpy(np.float32)[:26].tolist() == exp


@pytest.mark.parametrize("kernel,width,expect", [
    ("shuf_idx", 32, lambda t, w: 0),
    ("shuf_idx", 40, lambda t, w: 0),
    ("shuf_up", 32, lambda t, w: 0 if t % 32 == 0 else t),
    ("shuf_up", 40, lambda t, w: 0 if t % 32 == 0 else t),
    ("shuf_down", 32, lambda t, w: 0 if t % 32 == 31 else t + 2),
    ("shuf_down", 40, lambda t, w: 0 if t % 32 == 31 or t == w - 1 else t + 2),
    ("shuf_xor", 32, lambda t, w: 0),
    ("shuf_xor", 40, lambda t, w: 0),
])
def test_out_of_range_shuffle_is_zero_with_a_warning(kernel, width, expect):
    """Same answer and diagnostic in full and partial SIMD-groups (review, nit 3)."""
    lib = _lib("shuffle_oob.metal")
    out = host.Buffer.zeros(4 * 64)
    rep = lib.dispatch(kernel, threadgroups=(1, 1, 1), threadgroup=(width, 1, 1), buffers={0: out})
    got = out.numpy(np.int32)[:width].tolist()
    assert got == [expect(t, width) for t in range(width)], got
    d = rep.of_kind("collective_divergence")
    assert len(d) == 1 and d[0]["severity"] == "warning", rep.format()


def test_all_integer_functions_exist():
    """mad_sat (and the rest of MSL's integer functions) compile and compute (review, nit 4)."""
    lib = _lib("intfn_all.metal")
    out = host.Buffer.zeros(4 * 64)
    rep = lib.dispatch("intfn", threadgroups=(1, 1, 1), threadgroup=(1, 1, 1), buffers={0: out})
    assert not rep.of_kind("fault"), rep.format()
    exp = [247, 255, 0, 255, 2147483647, -32768, 17,          # abs_diff add_sat sub_sat mad_sat x4
           17, 17, 16777214, 30,                              # mad24 x2, mul24 x2
           2, 7, 7, 8, 9, 31, 3, 8, 3, -68, 240, -2147483648,  # mulhi madhi hadd rhadd clamp clz ctz popcount rotate extract insert reverse
           2147483647, 100001, 300001, 255, 25]               # vector mad_sat
    assert out.numpy(np.int32)[:len(exp)].tolist() == exp


def test_user_names_swz_and_detail_compile():
    """Emulator internals are not visible under `using namespace metal;` (review, nit 4)."""
    lib = _lib("internal_names.metal")
    out = host.Buffer.zeros(16)
    lib.dispatch("names", threadgroups=(1, 1, 1), threadgroup=(1, 1, 1), buffers={0: out})
    assert out.numpy(np.float32)[0] == 2 + 1.5 + 3 + 2


def test_kernel_name_pasted_in_a_macro():
    lib = _lib("macro_paste.metal")
    assert {"k_add_f", "k_mul_f", "plain"} <= set(lib.kernels)
    out = host.Buffer.zeros(4 * 8)
    lib.dispatch("k_mul_f", threads=(8, 1, 1), threadgroup=(8, 1, 1), buffers={0: out})
    assert out.numpy(np.float32).tolist() == [0, 2, 4, 6, 8, 10, 12, 14]
    lib.dispatch("k_add_f", threads=(8, 1, 1), threadgroup=(8, 1, 1), buffers={0: out})
    assert out.numpy(np.float32).tolist() == [2, 3, 4, 5, 6, 7, 8, 9]


def test_pasted_kernel_name_keeps_the_line_mapping():
    r = build.compile(str(MSL / "macro_paste.metal"), flavour="checked")
    lib = host.Library(str(r.path))
    out = host.Buffer.zeros(4 * 8)
    lib.dispatch("plain", threads=(8, 1, 1), threadgroup=(8, 1, 1), buffers={0: out})
    assert out.numpy(np.float32).tolist() == [7.0] * 8


def test_address_space_overloads_with_identical_bodies_fold():
    lib = _lib("overload_as.metal")
    out = host.Buffer.from_numpy(np.array([5, 6], dtype=np.float32))
    lib.dispatch("use_as", threads=(1, 1, 1), threadgroup=(1, 1, 1), buffers={0: out},
                 threadgroup_memory={0: 16})
    assert out.numpy(np.float32)[0] == 3 + 11


def test_address_space_overloads_with_different_bodies_are_an_error():
    with pytest.raises(Exception) as e:
        build.compile(str(MSL / "overload_as_differ.metal"), flavour="checked")
    msg = str(e.value)
    assert "overloaded on address space only" in msg and "overload_as_differ.metal:5" in msg and ":4" in msg, msg


def test_stack_overflow_names_the_knob():
    """A 96 KB thread-local array overflows the 64 KiB fiber stack; with page probing the guard page is hit
    and the fault says so and names METALEMU_STACK_KB (without -fstack-clash-protection the frame can jump
    over the guard page: a build.py flag, noted for the PM)."""
    lib = _lib("stack_big.metal", extra_flags=["-fstack-clash-protection"])
    out = host.Buffer.zeros(16)
    src = host.Buffer.from_numpy(np.ones(64, dtype=np.float32))
    rep = lib.dispatch("bigarr", threads=(1, 1, 1), threadgroup=(1, 1, 1), buffers={0: out, 1: src})
    f = rep.of_kind("fault")
    assert f and "stack overflow" in f[0]["message"] and "METALEMU_STACK_KB" in f[0]["message"] \
        and "64 KiB" in f[0]["message"], rep.format()
