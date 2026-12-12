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


@pytest.mark.xfail(strict=True, reason=(
    "emulator false positive: a float4 store through a pointer that is only 8-byte aligned faults (SIGSEGV at nil, reported "
    "as 'null pointer dereference ... unbound buffer'). Apple GPUs accept it: erisinky's k_attn_prefix_h stores float4 partials "
    "at a 130-float row pitch + 2 and runs on an M5. The vector types are 16-byte aligned, so the compiler emits aligned "
    "stores/loads. Fix: make vector loads/stores through device/threadgroup pointers alignment-agnostic (runtime/include/msl/vec.h)."))
def test_float4_store_at_8_byte_alignment(vec4_lib):
    out = host.Buffer.zeros(4 * 16)
    rep = vec4_lib.dispatch("store_f4_at_offset", threadgroups=(1, 1, 1), threadgroup=(32, 1, 1),
                            buffers={0: out, 1: host.Buffer.from_bytes(np.array([2], dtype=np.uint32).tobytes())})
    assert not rep.of_kind("fault"), rep.format()
    assert out.numpy(np.float32)[2:6].tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.xfail(strict=True, reason="same cause as test_float4_store_at_8_byte_alignment, for a float4 load")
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
