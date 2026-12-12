"""Device-race detector: happens-before through atomics, and kernel registries per module."""
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

MSL = Path(__file__).parent / "msl"


@pytest.fixture(scope="module")
def hb():
    return host.Library(str(build.compile(str(MSL / "hb_handoff.metal"), flavour="checked").path))


def _mp(hb, wmode, rmode):
    data, flag, sink = host.Buffer.zeros(16), host.Buffer.zeros(4), host.Buffer.zeros(16)
    rep = hb.dispatch("mp", threadgroups=(2, 1, 1), threadgroup=(32, 1, 1), deterministic=True,
                      buffers={0: data, 1: flag, 2: np.uint32(wmode), 3: np.uint32(rmode), 4: sink})
    assert sink.numpy(np.uint32)[0] == 7  # the consumer ran after the producer
    return rep


def test_release_acquire_handoff_has_no_race(hb):
    rep = _mp(hb, 1, 1)
    assert not rep.of_kind("race"), rep.format()


def test_seq_cst_store_and_load_hand_off_without_fences(hb):
    rep = _mp(hb, 2, 2)
    assert not rep.of_kind("race"), rep.format()


def test_relaxed_handoff_is_a_race(hb):
    rep = _mp(hb, 0, 0)
    races = rep.of_kind("race")
    assert races and races[0].get("space") == "device" and races[0].get("hazard") == "RAW", rep.format()


def test_relaxed_writer_with_acquiring_reader_is_a_race(hb):
    """An acquire needs a release: the writer published nothing."""
    assert _mp(hb, 0, 1).of_kind("race")
    assert _mp(hb, 0, 2).of_kind("race")


def test_release_without_acquire_still_races_on_an_unsynchronised_reader(hb):
    assert _mp(hb, 1, 0).of_kind("race")
    assert _mp(hb, 2, 0).of_kind("race")


def _chain(hb, mid):
    data, flags, sink = host.Buffer.zeros(16), host.Buffer.zeros(8), host.Buffer.zeros(16)
    rep = hb.dispatch("chain", threadgroups=(3, 1, 1), threadgroup=(32, 1, 1), deterministic=True,
                      buffers={0: data, 1: flags, 2: np.uint32(mid), 3: sink})
    assert sink.numpy(np.uint32)[0] == 5 + 6
    return rep


def test_message_passing_chain_across_three_threadgroups_is_ordered(hb):
    rep = _chain(hb, 1)
    assert not rep.of_kind("race"), rep.format()


def test_chain_with_a_relaxed_middle_link_races(hb):
    """Threadgroup 1 acquired threadgroup 0's data but did not release: threadgroup 2 is unordered
    with both data[0] and data[1]."""
    races = _chain(hb, 0).of_kind("race")
    assert races, "expected a race"


def test_barrier_orders_other_threads_of_the_acquiring_threadgroup():
    """Thread 0 acquires, a threadgroup_barrier hands the knowledge to thread 1, which then reads the
    producer's data; without a barrier thread 1 is unordered. Any threadgroup barrier carries it, not only
    mem_device ones (erisinky's last_tg() uses mem_threadgroup after the acquire)."""
    src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void k(device uint * data [[buffer(0)]], device atomic_uint * flag [[buffer(1)]],
                  constant uint & bar [[buffer(2)]], device uint * sink [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
        if (tg == 0) {
            if (tid == 0) {
                data[0] = 3u;
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomic_store_explicit(flag, 1u, memory_order_relaxed);
            }
            return;
        }
        threadgroup uint seen;
        if (tid == 0) {
            seen = atomic_load_explicit(flag, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        if (bar == 1u) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else if (bar == 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 1 && seen != 0u) sink[0] = data[0];
    }
    """
    lib = host.Library(str(build.compile(src, flavour="checked").path))

    def run(bar):
        d, f, s = host.Buffer.zeros(16), host.Buffer.zeros(4), host.Buffer.zeros(16)
        return lib.dispatch("k", threadgroups=(2, 1, 1), threadgroup=(32, 1, 1), deterministic=True,
                            buffers={0: d, 1: f, 2: np.uint32(bar), 3: s})

    assert not run(1).of_kind("race")
    # erisinky's last_tg(): thread 0 acquires, then threadgroup_barrier(mem_threadgroup), then others read
    assert not run(2).of_kind("race")
    assert run(0).of_kind("race")    # no barrier at all: unordered


def test_last_tg_idiom_with_many_threadgroups_and_workers():
    """Thousands of threadgroups handing off through one counter, on all workers."""
    lib = host.Library(str(build.compile(str(MSL / "lasttg_fence.metal"), flavour="checked").path))
    ntg = 2000
    partial, out, ctr = host.Buffer.zeros(4 * ntg), host.Buffer.zeros(4), host.Buffer.zeros(4)
    rep = lib.dispatch("last_tg_sum", threadgroups=(ntg, 1, 1), threadgroup=(32, 1, 1),
                       buffers={0: partial, 1: out, 2: ctr})
    assert not rep.of_kind("race"), rep.format()
    assert out.numpy(np.float32)[0] == ntg * (ntg + 1) / 2


# ---- one process, two builds of one source ----------------------------------------------------
OOB = """
#include <metal_stdlib>
using namespace metal;
kernel void poke(device uint * a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a[i + 1u] = i;   // the last thread writes one element past the end
}
"""


def test_checked_and_fast_builds_of_one_source_coexist():
    checked = host.Library(str(build.compile(OOB, flavour="checked").path))
    fast = host.Library(str(build.compile(OOB, flavour="fast").path))
    assert checked.path != fast.path
    assert "poke" in checked and "poke" in fast
    for lib in (fast, checked, fast, checked):  # interleaved: each resolves within its own module
        buf = host.Buffer.zeros(4 * 8)  # 8 threads write a[1..8]; a[8] is one element past the end
        rep = lib.dispatch("poke", threads=(8, 1, 1), threadgroup=(8, 1, 1), buffers={0: buf},
                           checks="all" if lib is checked else "none")
        oob = rep.of_kind("oob")
        if lib is checked:
            assert oob, rep.format()
        else:
            assert not oob and not rep.diagnostics
    assert checked.kernels["poke"]["module"] == checked.path
    assert fast.kernels["poke"]["module"] == fast.path
