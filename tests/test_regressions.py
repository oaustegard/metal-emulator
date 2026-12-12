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


def test_last_tg_multithread_reports_no_race(lasttg_mt):
    """erisinky's real use of the idiom: every thread writes, threadgroup_barrier(mem_device), thread 0 fences and
    bumps the counter, threadgroup_barrier(mem_threadgroup), several threads of the last threadgroup read."""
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


# ---- independent review 2: detector gaps (docs/DESIGN.md "Detectors")

def _bytes(*vals, dtype=np.uint32):
    return host.Buffer.from_bytes(np.array(vals, dtype=dtype).tobytes())


def _line(msl_file, text, nth=0):
    """1-based line of the nth line of tests/msl/<msl_file> that contains `text`."""
    hits = [i + 1 for i, ln in enumerate((MSL / msl_file).read_text().splitlines()) if text in ln]
    return hits[nth]


def _oob(rep):
    return rep.of_kind("oob")


@pytest.fixture(scope="module")
def atomic_oob():
    return _lib("atomic_oob.metal")


@pytest.mark.parametrize("kernel,n,text", [("hist_add_oob", 8, "atomic_fetch_add_explicit(h + 4 + tid, 1u"),
                                           ("hist_cas_oob", 8, "atomic_compare_exchange_weak_explicit(h + 4"),
                                           ("hist_fadd_oob", 8, "atomic_fetch_add_explicit(h + 4 + tid, 1.0f")])
def test_atomic_rmw_out_of_bounds_is_reported(atomic_oob, kernel, n, text):
    """fetch_add / compare_exchange / the float CAS loop past the end of a 4-bin buffer (Important 1)."""
    h = host.Buffer.zeros(16)
    rep = atomic_oob.dispatch(kernel, threads=(n, 1, 1), threadgroup=(n, 1, 1), buffers={0: h})
    d = _oob(rep)
    assert d and d[0]["severity"] == "error" and d[0]["space"] == "device" and d[0]["buffer"] == 0, rep.format()
    assert d[0]["offset"] >= 16 and d[0]["line"] == _line("atomic_oob.metal", text), d[0]
    assert not rep.ok


def test_atomic_rmw_in_bounds_is_clean_and_exact(atomic_oob):
    h = host.Buffer.zeros(16)
    rep = atomic_oob.dispatch("hist_add_ok", threads=(64, 1, 1), threadgroup=(32, 1, 1), buffers={0: h})
    assert not rep.diagnostics, rep.format()
    assert h.numpy(np.uint32).tolist() == [16, 16, 16, 16]


def test_threadgroup_atomic_histogram_overflow_is_reported(atomic_oob):
    """Bins 8..11 of an 8-bin threadgroup histogram do not corrupt the array behind it silently."""
    o = host.Buffer.zeros(32)
    rep = atomic_oob.dispatch("tg_hist_overflow", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: o})
    d = _oob(rep)
    assert d and d[0]["space"] == "threadgroup" and d[0]["array"] == "h", rep.format()
    assert d[0]["array_offset"] >= 32                    # past the 8 uints of h


def test_atomic_rmw_on_uninitialised_threadgroup_memory_is_reported(atomic_oob):
    """A counter nobody initialised (Important 6)."""
    o = host.Buffer.zeros(4)
    rep = atomic_oob.dispatch("tg_atomic_noinit", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: o})
    u = rep.of_kind("uninit")
    assert u and u[0]["space"] == "threadgroup" and u[0]["line"] == _line("atomic_oob.metal", "atomic_fetch_add_explicit(&cnt, 1u", 0), rep.format()


def test_initialised_threadgroup_atomic_is_clean(atomic_oob):
    o = host.Buffer.zeros(4)
    rep = atomic_oob.dispatch("tg_atomic_init_ok", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: o})
    assert not rep.diagnostics, rep.format()
    assert o.numpy(np.uint32)[0] == 32


@pytest.fixture(scope="module")
def release_lib():
    return _lib("release_order.metal")


def _release(lib, kernel, mode):
    d, f, s = host.Buffer.zeros(16), host.Buffer.zeros(4), host.Buffer.zeros(16)
    return lib.dispatch(kernel, threadgroups=(2, 1, 1), threadgroup=(32, 1, 1), deterministic=True,
                        buffers={0: d, 1: f, 2: _bytes(mode), 3: s})


def test_write_before_a_release_is_ordered(release_lib):
    assert not _release(release_lib, "late", 0).of_kind("race")
    assert not _release(release_lib, "late_store", 0).of_kind("race")


@pytest.mark.parametrize("kernel,mode", [("late", 1), ("late", 2), ("late", 3), ("late_store", 1)])
def test_write_after_a_release_by_the_same_thread_is_a_race(release_lib, kernel, mode):
    """The consumer can read before the later write lands (Important 2). Only the access after the release races."""
    rep = _release(release_lib, kernel, mode)
    races = rep.of_kind("race")
    assert races and races[0]["class"] == "cross-threadgroup", rep.format()
    if (kernel, mode) == ("late", 3):
        assert {r["hazard"] for r in races} == {"RAW"} and all(r["offset"] == 4 for r in races), rep.format()  # data[1] only


@pytest.fixture(scope="module")
def adj():
    return _lib("tg_adjacent.metal")


def _adj(lib, kernel, idx=None, threads=32):
    o = host.Buffer.zeros(256)
    bufs = {0: o}
    if idx is not None:
        bufs[1] = _bytes(idx)
    return lib.dispatch(kernel, threads=(threads, 1, 1), threadgroup=(threads, 1, 1), buffers=bufs), o


def test_overflow_into_the_next_threadgroup_array_is_reported(adj):
    rep, o = _adj(adj, "adj_overflow", 16)
    d = _oob(rep)
    assert d and d[0]["space"] == "threadgroup" and d[0]["array"] == "a" and d[0]["array_offset"] == 64, rep.format()
    assert d[0]["access"] == "write" and d[0]["line"] == _line("tg_adjacent.metal", "a[idx] = 1.0f")
    assert o.numpy(np.float32)[0] == 2.0                  # b[0] is intact: the write hit the gap


def test_underflow_below_a_threadgroup_array_is_reported(adj):
    rep, o = _adj(adj, "adj_underflow", 0)
    d = _oob(rep)
    assert d and d[0]["array"] == "b" and d[0]["array_offset"] == -4, rep.format()


def test_two_gaps_away_is_still_outside_every_array(adj):
    rep, _ = _adj(adj, "adj_far")
    assert _oob(rep), rep.format()


def test_adjacent_arrays_in_bounds_are_clean(adj):
    rep, o = _adj(adj, "adj_ok")
    assert not rep.diagnostics, rep.format()
    assert o.numpy(np.float32)[0] == 6.0


def test_threadgroup_limit_counts_only_the_arrays_not_the_gaps(adj):
    rep, o = _adj(adj, "adj_limit", threads=1)           # exactly 32 KiB of arrays
    assert not rep.of_kind("tg_overflow") and not rep.diagnostics, rep.format()
    assert o.numpy(np.float32)[0] == 6.0
    rep, _ = _adj(adj, "adj_limit_over", threads=1)      # 4 bytes more
    over = rep.of_kind("tg_overflow")
    assert over and over[0]["used"] == 32768 and over[0]["limit"] == 32768 and over[0]["requested"] == 4, rep.format()


@pytest.fixture(scope="module")
def mem_lib():
    return _lib("mem_ranges.metal")


def _structs(n_elems, size):
    return host.Buffer.zeros(n_elems * size), host.Buffer.from_numpy(np.arange(n_elems * size // 4, dtype=np.float32))


@pytest.mark.parametrize("kernel,size", [("copy_s3", 12), ("copy_s16", 64)])
def test_struct_copy_read_out_of_bounds_is_reported(mem_lib, kernel, size):
    """o[i] = in[i + 1] on the last element reads past the end of `in` (Important 4)."""
    o, i = _structs(4, size)
    rep = mem_lib.dispatch(kernel, threads=(4, 1, 1), threadgroup=(4, 1, 1), buffers={0: o, 1: i, 2: _bytes(1)})
    d = _oob(rep)
    assert d and d[0]["buffer"] == 1 and d[0]["access"] == "read" and d[0]["offset"] > 0, rep.format()


def test_struct_copy_write_out_of_bounds_is_reported(mem_lib):
    o, i = _structs(4, 12)
    rep = mem_lib.dispatch("copy_s3_write", threads=(4, 1, 1), threadgroup=(4, 1, 1), buffers={0: o, 1: i, 2: _bytes(1)})
    d = _oob(rep)
    assert d and d[0]["buffer"] == 0 and d[0]["access"] == "write", rep.format()


def test_struct_copy_in_bounds_is_clean_and_copies(mem_lib):
    o, i = _structs(4, 12)
    rep = mem_lib.dispatch("copy_s3", threads=(4, 1, 1), threadgroup=(4, 1, 1), buffers={0: o, 1: i, 2: _bytes(0)})
    assert not rep.diagnostics, rep.format()
    assert o.numpy(np.float32).tolist() == list(range(12))


def test_device_to_threadgroup_struct_copy_has_no_false_uninit(mem_lib):
    """Correct code: copy, barrier, read. The copy is a write, so nothing is uninitialised."""
    o, i = host.Buffer.zeros(128), host.Buffer.from_numpy(np.arange(16, dtype=np.float32))
    rep = mem_lib.dispatch("d2tg", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: o, 1: i})
    assert not rep.diagnostics, rep.format()
    assert o.numpy(np.float32)[:32].tolist() == [float(t % 16) for t in range(32)]


def test_struct_copy_into_threadgroup_memory_races_without_a_barrier(mem_lib):
    o, i = host.Buffer.zeros(128), host.Buffer.from_numpy(np.arange(16, dtype=np.float32))
    rep = mem_lib.dispatch("d2tg_nobarrier", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: o, 1: i})
    races = rep.of_kind("race")
    assert races and races[0]["space"] == "threadgroup" and races[0]["hazard"] == "RAW", rep.format()


def test_struct_copy_races_across_threadgroups(mem_lib):
    o, i = host.Buffer.zeros(64), host.Buffer.from_numpy(np.arange(32, dtype=np.float32))
    rep = mem_lib.dispatch("dev_copy_race", threadgroups=(2, 1, 1), threadgroup=(32, 1, 1), buffers={0: o, 1: i})
    races = rep.of_kind("race")
    assert races and races[0]["class"] == "cross-threadgroup" and races[0]["hazard"] == "WAW", rep.format()


# ---- integer division: Metal does not trap

SDIV_IN = np.array([-7, 0, -2**31, -1], dtype=np.int32)


@pytest.fixture(scope="module")
def div_checked():
    return _lib("int_div.metal", flavour="checked")


@pytest.fixture(scope="module")
def div_fast():
    return _lib("int_div.metal", flavour="fast")


def _div(lib, kernel, data=SDIV_IN, n=16, **kw):
    out = host.Buffer.zeros(n)
    rep = lib.dispatch(kernel, threads=(1, 1, 1), threadgroup=(1, 1, 1),
                       buffers={0: out, 1: host.Buffer.from_bytes(np.ascontiguousarray(data).tobytes())}, **kw)
    return rep, out


def test_checked_integer_division_edges_report_and_continue(div_checked):
    rep, out = _div(div_checked, "sdiv_edges")
    f = rep.of_kind("fault")
    assert len(f) == 4 and all(d["severity"] == "error" for d in f), rep.format()
    assert sorted(d["line"] for d in f) == [_line("int_div.metal", t) for t in ("o[0] = x / z;", "o[1] = x % z;", "o[2] = mn / m1;", "o[3] = mn % m1;")]
    msgs = " ".join(d["message"] for d in f)
    assert "division by zero" in msgs and "remainder by zero" in msgs and "INT_MIN / -1" in msgs and "INT_MIN % -1" in msgs
    # x / 0 = 0, x % 0 = x, INT_MIN / -1 = INT_MIN, INT_MIN % -1 = 0 (Mac decides: validation/jobs/probes)
    assert out.numpy(np.int32)[:4].tolist() == [0, -7, -2**31, 0]


def test_checked_unsigned_division_by_zero(div_checked):
    rep, out = _div(div_checked, "udiv_edges", np.array([7, 0], dtype=np.uint32))
    f = rep.of_kind("fault")
    assert len(f) == 2 and "division by zero" in f[0]["message"], rep.format()
    assert out.numpy(np.uint32)[:2].tolist() == [0, 7]


def test_checked_vector_division_edges(div_checked):
    data = np.array([10, -7, -2**31, 9, 0, 0, -1, 3], dtype=np.int32)     # in[0] / in[1] lane-wise
    rep, out = _div(div_checked, "vdiv_edges", data, n=32)
    assert len(rep.of_kind("fault")) == 2, rep.format()
    assert out.numpy(np.int32)[:8].tolist() == [0, 0, -2**31, 3, 10, -7, 0, 0]


@pytest.mark.parametrize("which", ["div_checked", "div_fast"])
def test_division_that_cannot_trap_is_clean(which, request):
    rep, out = _div(request.getfixturevalue(which), "div_ok", np.array([-7, 0, 2, 0], dtype=np.int32))
    assert not rep.diagnostics, rep.format()
    assert out.numpy(np.int32)[:3].tolist() == [-3, -1, -1]


def test_fast_flavour_division_trap_is_a_fault_not_a_dead_process(div_fast):
    """SIGFPE kills the Python process unless the scheduler turns it into a diagnostic (Important 7)."""
    rep, _ = _div(div_fast, "sdiv_edges")
    f = rep.of_kind("fault")
    assert f and f[0]["severity"] == "error", rep.format()
    # clang merges x / z and x % z into one idiv, so the instruction's line is either of the two
    assert f[0]["line"] in (_line("int_div.metal", "o[0] = x / z;"), _line("int_div.metal", "o[1] = x % z;")), rep.format()
    assert "division by zero" in f[0]["message"]
    rep, _ = _div(div_fast, "sdiv_edges", np.array([-7, 5, -2**31, -1], dtype=np.int32))   # only the overflow traps
    f = rep.of_kind("fault")
    assert f and "overflow" in f[0]["message"], rep.format()
    assert f[0]["line"] in (_line("int_div.metal", "o[2] = mn / m1;"), _line("int_div.metal", "o[3] = mn % m1;")), rep.format()
    rep, out = _div(div_fast, "div_ok", np.array([-7, 0, 2, 0], dtype=np.int32))          # the next dispatch still works
    assert not rep.diagnostics and out.numpy(np.int32)[0] == -3


# ---- an index that clears the redzone and lands in another bound buffer

@pytest.fixture(scope="module")
def far_lib():
    return _lib("far_index.metal")


def _far(lib, kernel):
    a, b = host.Buffer.zeros(1024), host.Buffer.zeros(1024)
    delta = np.int64((b.gpu_address - a.gpu_address) // 4)
    rep = lib.dispatch(kernel, threads=(4, 1, 1), threadgroup=(4, 1, 1),
                       buffers={0: a, 1: b, 2: host.Buffer.from_bytes(delta.tobytes())})
    return rep, b


def test_index_jumping_into_another_buffer_is_out_of_bounds(far_lib):
    rep, _ = _far(far_lib, "far_write")
    d = _oob(rep)
    assert d and d[0]["buffer"] == 0 and d[0]["access"] == "write" and abs(d[0]["offset"]) > 4096, rep.format()


def test_in_bounds_accesses_to_two_buffers_are_clean(far_lib):
    a, b = host.Buffer.zeros(64), host.Buffer.zeros(64)
    rep = far_lib.dispatch("near_write", threads=(4, 1, 1), threadgroup=(4, 1, 1), buffers={0: a, 1: b})
    assert not rep.diagnostics, rep.format()


def test_unattributable_pointer_keeps_the_documented_limit(far_lib):
    """A pointer built by integer arithmetic has no base the pass can name: only the redzone and guard page apply."""
    rep, b = _far(far_lib, "far_write_walk")
    assert not _oob(rep)            # DESIGN.md "Bounds": the limit


# ---- Mac validation 2026-12-12: Apple's tanh overflows for large positive arguments

def test_tanh_matches_the_m5_max_probe():
    """M5 Max probe (erisinky_moe_gu mac_decides): tanh(44)=0, tanh(45..176)=NaN, negatives and
    moderate positives correct."""
    xs = np.array([0, 1e-5, 1, 10, 30, 40, 44, 45, 50, 80, 100, 176, -30, -50, -176, -1e-5],
                  dtype=np.float32)
    lib = _lib("tanh_overflow.metal")
    x, y = host.Buffer.from_numpy(xs), host.Buffer.zeros(4 * len(xs))
    lib.dispatch("tanh_k", threadgroups=(1, 1, 1), threadgroup=(len(xs), 1, 1), buffers={0: x, 1: y})
    got = y.numpy(np.float32)
    ok = ~((xs >= 44) & (xs < 45)) & (xs < 45)
    np.testing.assert_allclose(got[ok], np.tanh(xs[ok].astype(np.float64)), rtol=1e-6, atol=0)
    assert got[xs == 44].tolist() == [0.0]
    assert np.isnan(got[xs >= 45]).all()
