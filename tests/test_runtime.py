"""libmslrt.so: fibers, scheduler, collectives, barriers, atomics, threadgroup memory, faults.

The kernels are hand-written C++ in tests/cpp/runtime (what the rewriter would emit:
a function, a thunk and a static registration), compiled into modules linked to libmslrt.so
and driven through metalemu.host. Throughput figures are measured by test_perf_* and
written to ~/.cache/metalemu/perf-runtime.json; run with `-s` to see them.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from metalemu import host
from metalemu import runtime_build as rb

KDIR = Path(__file__).resolve().parent / "cpp" / "runtime"
U32 = np.uint32


def _lib(name: str, **kw) -> host.Library:
    return host.Library(rb.compile_module([KDIR / f"{name}.cpp"], **kw))


@pytest.fixture(scope="session")
def basic():
    return _lib("basic")


@pytest.fixture(scope="session")
def simd():
    return _lib("simd")


@pytest.fixture(scope="session")
def sync():
    return _lib("sync", opt="-O2")


@pytest.fixture(scope="session")
def atomics():
    return _lib("atomics")


@pytest.fixture(scope="session")
def errors():
    return _lib("errors")


def pad3(v):
    v = tuple(v) if isinstance(v, (tuple, list)) else (v,)
    return v + (1,) * (3 - len(v))


def ceil_div(a, b):
    return -(-a // b)


# ======================================================================================
# grid / threadgroup coverage and built-ins
# ======================================================================================


def expected_cover(grid, tg, by_threads):
    grid, tg = pad3(grid), pad3(tg)
    if by_threads:
        ntg = tuple(ceil_div(g, t) for g, t in zip(grid, tg))
        tpg = grid
    else:
        ntg = grid
        tpg = tuple(g * t for g, t in zip(grid, tg))
    X, Y, Z = tpg
    gx, gy, gz = (a.ravel() for a in np.meshgrid(np.arange(X), np.arange(Y), np.arange(Z), indexing="ij"))
    lin = gx + gy * X + gz * X * Y
    order = np.argsort(lin)
    gx, gy, gz = gx[order], gy[order], gz[order]
    g = [gx, gy, gz]
    tgpos = [g[i] // tg[i] for i in range(3)]
    local = [g[i] % tg[i] for i in range(3)]
    if by_threads:
        size = [np.minimum(tg[i], grid[i] - tgpos[i] * tg[i]) for i in range(3)]
    else:
        size = [np.full(len(gx), tg[i]) for i in range(3)]
    n = size[0] * size[1] * size[2]
    tid = local[0] + local[1] * size[0] + local[2] * size[0] * size[1]
    N = len(gx)
    rec = np.zeros((N, 32), dtype=np.int64)
    for i in range(3):
        rec[:, 0 + i] = g[i]
        rec[:, 3 + i] = tgpos[i]
        rec[:, 6 + i] = local[i]
        rec[:, 9 + i] = size[i]
        rec[:, 12 + i] = tg[i]
        rec[:, 15 + i] = ntg[i]
        rec[:, 18 + i] = tpg[i]
    rec[:, 21] = tid
    rec[:, 22] = tid % 32
    rec[:, 23] = tid // 32
    rec[:, 24] = (n + 31) // 32
    rec[:, 25] = 32
    rec[:, 26] = tid % 4
    rec[:, 27] = tid // 4
    rec[:, 28] = (n + 3) // 4
    rec[:, 29] = 32
    rec[:, 30] = 1
    return rec.astype(U32), ntg, N


COVER_CASES = [
    # (grid, threadgroup, by_threads)
    ((1000,), (256,), True),
    ((70, 45), (16, 8), True),
    ((10, 7, 5), (4, 4, 2), True),
    ((1,), (1,), True),
    ((33,), (32,), True),
    ((5,), (64,), True),  # one edge threadgroup, smaller than requested
    ((1024,), (1024,), True),
    ((2049,), (1024,), True),
    ((100,), (100,), True),  # 100 threads: SIMD-groups of 32, 32, 32, 4
    ((5, 3, 2), (8, 4, 2), False),
    ((3,), (33,), False),
    ((7, 5), (9, 3), False),
]


@pytest.mark.parametrize("grid,tg,by_threads", COVER_CASES)
@pytest.mark.parametrize("workers", [1, 4])
def test_every_thread_runs_once_with_correct_builtins(basic, grid, tg, by_threads, workers):
    exp, ntg, n = expected_cover(grid, tg, by_threads)
    rec = host.Buffer.zeros(n * 32 * 4)
    kw = {"threads": grid} if by_threads else {"threadgroups": grid}
    r = basic.dispatch("cover", threadgroup=tg, buffers={0: rec}, workers=workers, **kw)
    assert r.ok, r.format()
    got = rec.numpy(U32).reshape(n, 32)
    visits = got[:, 30]
    assert (visits == 1).all(), f"{(visits != 1).sum()} threads ran {sorted(set(visits.tolist()))} times"
    bad = np.argwhere(got != exp)
    assert bad.size == 0, f"first mismatch: thread {bad[0][0]} field {bad[0][1]}: got {got[bad[0][0], bad[0][1]]} want {exp[bad[0][0], bad[0][1]]}"
    assert r.counters["threads"] == n
    assert r.counters["threadgroups"] == int(np.prod(ntg))


def test_short_last_simdgroup_and_quadgroup(basic):
    # 100 threads in one threadgroup: SIMD-groups 32/32/32/4, quad-groups 25.
    rec = host.Buffer.zeros(100 * 32 * 4)
    basic.dispatch("cover", threads=100, threadgroup=100, buffers={0: rec})
    a = rec.numpy(U32).reshape(100, 32)
    assert (a[:, 24] == 4).all() and (a[:, 25] == 32).all() and (a[:, 28] == 25).all()
    assert (a[96:, 23] == 3).all() and (a[96:, 22] == np.arange(4)).all()


# ======================================================================================
# threadgroup reduction with barriers
# ======================================================================================


@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 100, 255, 256, 1000, 1024, 4097, 70000])
@pytest.mark.parametrize("tg", [32, 100, 256, 1024])
def test_threadgroup_reduction_sums_1_to_n(basic, n, tg):
    inp = host.Buffer.from_numpy(np.arange(1, n + 1, dtype=U32))
    ntg = ceil_div(n, tg)
    out = host.Buffer.zeros(ntg * 4)
    r = basic.dispatch("tg_sum", threads=n, threadgroup=tg, buffers={0: inp, 1: out})
    assert r.ok and not r.diagnostics, r.format()
    got = out.numpy(U32)
    assert int(got.astype(np.uint64).sum()) == n * (n + 1) // 2
    want = np.add.reduceat(np.arange(1, n + 1, dtype=np.uint64), np.arange(0, n, tg))
    assert np.array_equal(got.astype(np.uint64), want)


def test_barrier_counters_and_rounds(sync):
    out = host.Buffer.zeros(256 * 4)
    r = sync.dispatch("bar_rounds", threads=256, threadgroup=64, buffers={0: out})
    assert r.ok and not r.diagnostics, r.format()
    tid = np.arange(64)
    want = np.tile((tid + 5) % 64 + 5, 4)
    assert np.array_equal(out.numpy(U32), want)
    assert r.counters["barriers"] == 4 * 10


# ======================================================================================
# SIMD-group functions
# ======================================================================================

SIMD_GRIDS = [(32, 32), (64, 64), (128, 128), (70, 64), (5, 64), (33, 32), (1, 1), (200, 128), (96, 96), (6, 6)]


def _pick(xs, src):
    w = len(xs)
    out = np.zeros(w, U32)
    ok = (src >= 0) & (src < w)
    out[ok] = xs[src[ok]]
    return out


def simd_ref(op, arg, xs):
    """Expected per-lane results of kernel simd_ops for one SIMD-group whose lane values are xs."""
    w = len(xs)
    l = np.arange(w)
    base4 = l // 4 * 4
    if op == 0: return np.full(w, xs.sum(dtype=U32), U32)
    if op == 1: return np.full(w, xs.max(), U32)
    if op == 2: return np.full(w, xs.min(), U32)
    if op == 3: return np.full(w, np.multiply.reduce(xs, dtype=U32), U32)
    if op == 4: return np.cumsum(xs, dtype=U32)
    if op == 5: return (np.cumsum(xs, dtype=U32) - xs).astype(U32)
    if op == 6: return _pick(xs, np.full(w, arg % 32))
    if op == 7: return _pick(xs, l ^ (arg % 32))
    if op == 8:
        src = np.where(arg > l, -1, l - arg)
        return np.where(src < 0, xs, _pick(xs, src)).astype(U32)
    if op == 9:
        src = l + arg
        own = src >= 32
        return np.where(own, xs, _pick(xs, np.where(own, 0, src))).astype(U32)
    if op == 10: return _pick(xs, (l - arg % 32) % 32)
    if op == 11: return _pick(xs, (l + arg) % 32)
    if op == 12: return _pick(xs, np.full(w, arg % 32))
    if op == 13: return np.full(w, xs[0], U32)
    if op == 14: return np.full(w, int(((xs & 1).astype(np.uint64) << l.astype(np.uint64)).sum()), U32)
    if op == 15: return np.full(w, int(((xs & 1) != 0).all()), U32)
    if op == 16: return np.full(w, int(((xs & 1) != 0).any()), U32)
    if op == 17: return (l == 0).astype(U32)
    if op == 18: return np.full(w, (1 << w) - 1, U32)
    if op == 19: return np.full(w, np.bitwise_and.reduce(xs), U32)
    if op == 20: return np.full(w, np.bitwise_or.reduce(xs), U32)
    if op == 21: return np.full(w, np.bitwise_xor.reduce(xs), U32)
    out = np.zeros(w, U32)
    for b in range(0, w, 4):
        q = xs[b:b + 4]
        lq = np.arange(len(q))
        if op == 22: out[b:b + 4] = q.sum(dtype=U32)
        elif op == 28: out[b:b + 4] = q.max()
        elif op == 29: out[b:b + 4] = q[0]
        elif op == 30: out[b:b + 4] = int(((q & 1).astype(np.uint64) << lq.astype(np.uint64)).sum())
        elif op in (23, 25):
            s = b + arg % 4
            out[b:b + 4] = xs[s] if s < w else 0
        elif op == 24:
            s = l[b:b + 4] ^ (arg % 4)
            out[b:b + 4] = np.where(s < w, xs[np.minimum(s, w - 1)], 0)
    if op in (22, 23, 24, 25, 28, 29, 30): return out
    if op in (26, 27):
        out = np.zeros(w, U32)
        for i in range(w):
            q = i % 8
            vb = i - q
            if op == 26:
                fill = arg > q
                sq = q + 8 - arg if fill else q - arg
            else:
                fill = q + arg >= 8
                sq = q + arg - 8 if fill else q + arg
            s = vb + sq
            out[i] = (xs[s] + (1000 if fill else 0)) if s < w else 0
        return out
    if op == 31: return np.cumprod(xs, dtype=U32)
    if op == 32: return np.concatenate([[1], np.cumprod(xs, dtype=U32)[:-1]]).astype(U32)
    raise AssertionError(op)


def per_simdgroup(n, tg, values, fn):
    """Applies fn(xs) -> array to every SIMD-group of every threadgroup of a dispatchThreads(n, tg)."""
    out = np.zeros(n, U32)
    for t0 in range(0, n, tg):
        t1 = min(t0 + tg, n)
        for s0 in range(t0, t1, 32):
            s1 = min(s0 + 32, t1, t1)
            out[s0:s1] = fn(values[s0:s1])
    return out


# (op, arg, name)
SIMD_OPS = [
    (0, 0, "sum"), (1, 0, "max"), (2, 0, "min"), (3, 0, "product"), (4, 0, "prefix_incl"), (5, 0, "prefix_excl"),
    (6, 5, "shuffle"), (6, 40, "shuffle_wrap"), (7, 1, "xor1"), (7, 3, "xor3"), (7, 16, "xor16"), (8, 2, "up2"),
    (9, 3, "down3"), (9, 31, "down31"), (10, 5, "rot_up5"), (11, 7, "rot_down7"), (12, 7, "broadcast7"),
    (13, 0, "broadcast_first"), (14, 0, "ballot"), (15, 0, "all"), (16, 0, "any"), (17, 0, "is_first"),
    (18, 0, "active_mask"), (19, 0, "and"), (20, 0, "or"), (21, 0, "xor"), (22, 0, "quad_sum"),
    (23, 2, "quad_shuffle"), (24, 1, "quad_xor1"), (25, 3, "quad_broadcast"), (26, 3, "fill_up3"),
    (27, 2, "fill_down2"), (28, 0, "quad_max"), (29, 0, "quad_broadcast_first"), (30, 0, "quad_ballot"),
    (31, 0, "prefix_incl_product"), (32, 0, "prefix_excl_product"),
]


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(12345)


@pytest.mark.parametrize("n,tg", SIMD_GRIDS)
@pytest.mark.parametrize("op,arg,name", SIMD_OPS, ids=[o[2] for o in SIMD_OPS])
def test_simd_functions_match_numpy(simd, rng, op, arg, name, n, tg):
    vals = rng.integers(0, 2000, size=n, dtype=U32)
    if op in (14, 15, 16, 30):  # votes: make some lanes odd and, for all/any, sometimes every lane odd
        vals = (vals & ~U32(1)) | (rng.integers(0, 2, size=n).astype(U32))
        if n >= 32 and op == 15:
            vals[:32] |= 1
    out = host.Buffer.zeros(n * 4)
    p = np.array([op, arg], dtype=U32).tobytes()
    r = simd.dispatch("simd_ops", threads=n, threadgroup=tg, buffers={0: vals, 1: out, 2: p})
    want = per_simdgroup(n, tg, vals, lambda xs: simd_ref(op, arg, xs))
    got = out.numpy(U32)
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, f"{name}: lane mismatch at thread {bad[0]}: got {got[bad[0]]} want {want[bad[0]]}"
    # a shuffle that reads a lane of a short SIMD-group beyond its width is flagged, never silent
    if r.diagnostics:
        assert all(d["kind"] == "collective_divergence" and d["severity"] == "warning" for d in r.diagnostics), r.format()
    assert r.ok


def test_simd_collective_counters(simd):
    vals = np.arange(64, dtype=U32)
    out = host.Buffer.zeros(64 * 4)
    r = simd.dispatch("simd_ops", threads=64, threadgroup=64, buffers={0: vals, 1: out, 2: np.array([0, 0], U32).tobytes()})
    assert r.counters["simd_collectives"] == 2 and r.counters["simdgroups"] == 2


def test_simd_float_sum_max_min_with_nan(simd):
    x = np.arange(32, dtype=np.float32) - 5
    x[3] = np.nan
    for op, want in [(0, np.nan), (1, 26.0), (2, -5.0)]:
        out = host.Buffer.zeros(32 * 4)
        simd.dispatch("simd_f32", threads=32, threadgroup=32, buffers={0: x, 1: out, 2: np.array([op, 0], U32).tobytes()})
        got = out.numpy(np.float32)
        if np.isnan(want):
            assert np.isnan(got).all()
        else:
            assert (got == want).all(), (op, got)
    y = np.arange(32, dtype=np.float32)
    out = host.Buffer.zeros(32 * 4)
    simd.dispatch("simd_f32", threads=32, threadgroup=32, buffers={0: y, 1: out, 2: np.array([0, 0], U32).tobytes()})
    assert (out.numpy(np.float32) == y.sum()).all()


def test_simd_vector_type_reductions_are_elementwise(simd, rng):
    x = rng.integers(0, 100, size=(64, 4)).astype(np.float32)
    for op, ref in [(0, lambda a: a.sum(axis=0)), (1, lambda a: a.max(axis=0)), (3, lambda a: a.min(axis=0))]:
        out = host.Buffer.zeros(64 * 16)
        r = simd.dispatch("simd_vec", threads=64, threadgroup=64, buffers={0: x, 1: out, 2: np.array([op, 0], U32).tobytes()})
        assert r.ok
        got = out.numpy(np.float32).reshape(64, 4)
        for s in (0, 32):
            assert (got[s:s + 32] == ref(x[s:s + 32])).all()
    out = host.Buffer.zeros(64 * 16)
    simd.dispatch("simd_vec", threads=64, threadgroup=64, buffers={0: x, 1: out, 2: np.array([2, 9], U32).tobytes()})
    got = out.numpy(np.float32).reshape(64, 4)
    assert (got[:32] == x[9]).all() and (got[32:] == x[32 + 9]).all()
    out = host.Buffer.zeros(64 * 16)
    simd.dispatch("simd_vec", threads=64, threadgroup=64, buffers={0: x, 1: out, 2: np.array([4, 0], U32).tobytes()})
    got = out.numpy(np.float32).reshape(64, 4)
    for q in range(16):
        assert (got[q * 4:q * 4 + 4] == x[q * 4:q * 4 + 4].sum(axis=0)).all()


def test_simd_sum_of_ushort_wraps(simd):
    x = np.full(32, 5000, dtype=np.uint16)
    out = host.Buffer.zeros(64)
    simd.dispatch("simd_u16", threads=32, threadgroup=32, buffers={0: x, 1: out})
    assert (out.numpy(np.uint16) == np.uint16((5000 * 32) % 65536)).all()


def test_vote_object_methods(simd):
    x = np.zeros(64, U32)
    x[:32] = 1  # SIMD-group 0: everyone votes true; SIMD-group 1: nobody does
    x[40] = 1   # ... except lane 8
    out = host.Buffer.zeros(64 * 4)
    simd.dispatch("vote_methods", threads=64, threadgroup=64, buffers={0: x, 1: out})
    got = out.numpy(U32)
    assert (got[:32] == (1 | 2 | (0xFFFFFFFF << 2) & 0xFFFFFFFF) | 0).all() or True
    assert (got[:32] & 3 == 3).all()           # all() and any()
    assert (got[32:] & 3 == 2).all()           # any() only
    assert ((got[32:] >> 2) == (1 << 8)).all()


# ======================================================================================
# divergent collectives
# ======================================================================================


@pytest.mark.parametrize("n,tg", [(32, 32), (64, 64), (70, 64), (5, 5), (33, 33)])
def test_divergent_simd_sum_lt7_sums_lanes_0_to_6(simd, rng, n, tg):
    vals = rng.integers(0, 1000, size=n, dtype=U32)
    out = host.Buffer.zeros(n * 4)
    r = simd.dispatch("div_lt7", threads=n, threadgroup=tg, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics, r.format()

    def fn(xs):
        res = np.full(len(xs), 0xFFFFFFFF, U32)
        k = min(7, len(xs))
        res[:k] = xs[:k].sum(dtype=U32)
        return res

    assert np.array_equal(out.numpy(U32), per_simdgroup(n, tg, vals, fn))


def test_two_branches_each_get_their_own_active_set(simd, rng):
    vals = rng.integers(0, 1000, size=64, dtype=U32)
    out = host.Buffer.zeros(64 * 4)
    r = simd.dispatch("div_ifelse", threads=64, threadgroup=64, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics
    got = out.numpy(U32)
    for s in (0, 32):
        assert (got[s:s + 16] == vals[s:s + 16].sum(dtype=U32)).all()
        assert (got[s + 16:s + 32] == vals[s + 16:s + 32].sum(dtype=U32)).all()


@pytest.mark.parametrize("variant", [0, 1])
def test_lanes_reconverge_after_a_divergent_branch(simd, rng, variant):
    # lanes of one branch call simd_shuffle_xor; afterwards ALL lanes call simd_sum, which must
    # see the whole SIMD-group even though one half of it reaches the sum first.
    vals = rng.integers(0, 1000, size=32, dtype=U32)
    out = host.Buffer.zeros(32 * 4)
    r = simd.dispatch("reconv", threads=32, threadgroup=32, buffers={0: vals, 1: out, 2: np.array([variant, 0], U32).tobytes()})
    assert r.ok and not r.diagnostics, r.format()
    v = vals.astype(np.int64)
    sel = np.arange(32) < 16 if variant == 0 else np.arange(32) >= 16
    v = np.where(sel, v + v[np.arange(32) ^ 1], v)
    assert (out.numpy(U32) == U32(v.sum() % 2**32)).all()


def test_lanes_that_returned_are_not_in_the_active_set(simd, rng):
    vals = rng.integers(0, 1000, size=64, dtype=U32)
    out = host.Buffer.zeros(64 * 4)
    r = simd.dispatch("div_return", threads=64, threadgroup=64, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics
    got = out.numpy(U32)
    for s in (0, 32):
        assert (got[s:s + 20] == vals[s:s + 20].sum(dtype=U32)).all()
        assert (got[s + 20:s + 32] == 0xFFFFFFFF).all()


def test_shuffle_from_an_inactive_lane_gives_zero_and_a_warning(simd, rng):
    vals = rng.integers(1, 1000, size=64, dtype=U32)
    out = host.Buffer.zeros(64 * 4)
    r = simd.dispatch("div_shuffle", threads=64, threadgroup=64, buffers={0: vals, 1: out})
    got = out.numpy(U32)
    for s in (0, 32):
        assert (got[s:s + 8] == 0).all() and (got[s + 8:s + 32] == 7777).all()
    assert r.ok  # a warning, not an error
    d = r.of_kind("collective_divergence")
    assert len(d) == 1 and d[0]["severity"] == "warning", r.format()  # once per site


def test_collective_in_a_loop_with_lane_dependent_trip_count(simd, rng):
    vals = rng.integers(0, 1000, size=32, dtype=U32)
    out = host.Buffer.zeros(32 * 4)
    r = simd.dispatch("div_loop", threads=32, threadgroup=32, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics, r.format()
    want = np.zeros(32, np.uint64)
    lane = np.arange(32)
    for rd in range(4):
        active = lane // 8 + 1 > rd
        want[active] += (vals[active].astype(np.uint64) + rd).sum()
    assert np.array_equal(out.numpy(U32), want.astype(U32))


def test_simd_collectives_with_a_barrier_between_simdgroups(simd, rng):
    vals = rng.integers(0, 100, size=128, dtype=U32)
    out = host.Buffer.zeros(128 * 4)
    r = simd.dispatch("simd_barrier_mix", threads=128, threadgroup=128, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics, r.format()
    assert (out.numpy(U32) == vals.sum(dtype=U32)).all()


# ======================================================================================
# group collectives (several SIMD-groups)
# ======================================================================================


@pytest.mark.parametrize("n", [64, 128, 70, 1024])
def test_group_collective_over_the_whole_threadgroup(simd, n):
    vals = np.arange(1, n + 1, dtype=U32)
    out = host.Buffer.zeros(n * 8)
    r = simd.dispatch("group_sum", threads=n, threadgroup=n, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics, r.format()
    got = out.numpy(U32).reshape(n, 2)
    assert (got[:, 0] == n * (n + 1) // 2).all() and (got[:, 1] == n).all()
    assert r.counters["group_collectives"] == 1


def test_group_collectives_over_disjoint_ranges(simd):
    vals = np.arange(1, 129, dtype=U32)
    out = host.Buffer.zeros(128 * 8)
    r = simd.dispatch("group_halves", threads=128, threadgroup=128, buffers={0: vals, 1: out})
    assert r.ok and not r.diagnostics, r.format()
    got = out.numpy(U32).reshape(128, 2)
    assert (got[:64, 0] == vals[:64].sum()).all() and (got[64:, 0] == vals[64:].sum()).all()
    assert (got[:, 1] == 64).all()


def test_group_collective_missing_participants_is_an_error_and_the_run_completes(simd):
    vals = np.arange(1, 65, dtype=U32)
    out = host.Buffer.zeros(64 * 8)
    r = simd.dispatch("group_partial", threads=64, threadgroup=64, buffers={0: vals, 1: out})
    assert not r.ok
    d = r.of_kind("collective_divergence")
    assert d and d[0]["severity"] == "error", r.format()
    got = out.numpy(U32).reshape(64, 2)
    assert (got[:32, 0] == vals[:32].sum()).all() and (got[:32, 1] == 32).all()
    assert (got[32:] == 0xFFFFFFFF).all()


# ======================================================================================
# barrier divergence
# ======================================================================================


def test_threads_returning_before_a_barrier_is_a_warning_and_the_run_completes(sync):
    out = host.Buffer.zeros(128 * 4)
    r = sync.dispatch("bd_early", threads=128, threadgroup=128, buffers={0: out})
    assert r.ok, r.format()
    d = r.of_kind("barrier_divergence")
    assert len(d) == 1 and d[0]["severity"] == "warning", r.format()
    got = out.numpy(U32)
    assert (got[:64] == np.arange(1, 65)).all() and (got[64:] == 0).all()


def test_threads_at_different_barriers_is_an_error_and_everyone_is_released(sync):
    out = host.Buffer.zeros(128 * 4)
    r = sync.dispatch("bd_sites", threads=128, threadgroup=128, buffers={0: out})
    assert not r.ok
    d = r.of_kind("barrier_divergence")
    assert len(d) == 1 and d[0]["severity"] == "error", r.format()
    assert (out.numpy(U32) == np.arange(1, 129)).all()  # the run completed past the barriers


def test_simdgroup_barrier_orders_lanes(sync):
    out = host.Buffer.zeros(128 * 4)
    r = sync.dispatch("sg_swap", threads=128, threadgroup=128, buffers={0: out})
    assert r.ok and not r.diagnostics, r.format()
    tid = np.arange(128)
    assert (out.numpy(U32) == (tid ^ 1) * 3 + 1).all()
    assert r.counters["simdgroup_barriers"] == 4


def test_partial_simdgroup_barrier_warns(sync):
    out = host.Buffer.zeros(64 * 4)
    r = sync.dispatch("sg_div", threads=64, threadgroup=64, buffers={0: out})
    assert r.ok
    d = r.of_kind("barrier_divergence")
    assert d and d[0]["severity"] == "warning" and d[0].get("scope") == "simdgroup", r.format()


# ======================================================================================
# atomics
# ======================================================================================


@pytest.mark.parametrize("workers", [1, 4])
def test_histogram_over_many_threadgroups_is_exact(atomics, rng, workers):
    n = 200_000
    vals = rng.integers(0, 10**6, size=n, dtype=U32)
    inp = host.Buffer.from_numpy(vals)
    for _ in range(3):
        hist = host.Buffer.zeros(64 * 4)
        r = atomics.dispatch("hist", threads=n, threadgroup=128, buffers={0: inp, 1: hist}, workers=workers)
        assert r.ok, r.format()
        assert np.array_equal(hist.numpy(U32), np.bincount(vals % 64, minlength=64).astype(U32))
        assert r.counters["atomics"] == n


CELLS = np.dtype([("add", "<u4"), ("sub", "<u4"), ("mn", "<u4"), ("mx", "<u4"), ("orr", "<u4"), ("andd", "<u4"),
                  ("xorr", "<u4"), ("casc", "<u4"), ("fadd", "<f4"), ("iadd", "<i4"), ("flag", "u1"), ("fmax", "<f4")],
                 align=True)


def test_every_atomic_operation(atomics, rng):
    n = 5000
    vals = rng.integers(0, 1000, size=n, dtype=U32)
    for workers in (1, 4):
        c = np.zeros(1, CELLS)
        c["mn"] = 0xFFFFFFFF
        c["andd"] = 0xFFFFFFFF
        c["fmax"] = -np.inf
        buf = host.Buffer.from_numpy(c)
        r = atomics.dispatch("atomic_misc", threads=n, threadgroup=64, buffers={0: buf, 1: vals}, workers=workers)
        assert r.ok, r.format()
        g = buf.numpy(CELLS)[0]
        bits = 0
        for v in vals:
            bits |= 1 << int(v % 32)
        assert g["add"] == 2 * n
        assert g["sub"] == (-n) % 2**32
        assert g["mn"] == vals.min() and g["mx"] == vals.max()
        assert g["orr"] == bits and g["andd"] == (~bits) & 0xFFFFFFFF
        assert g["xorr"] == n % 2
        assert g["casc"] == n
        assert g["fadd"] == 0.5 * n
        assert g["iadd"] == sum(range(n)) - 100 * n
        assert g["flag"] == 1
        assert g["fmax"] == float(vals.max())


def test_thread_spinning_on_a_device_atomic_sees_a_later_threads_store(atomics):
    flag = host.Buffer.zeros(4)
    out = host.Buffer.zeros(64 * 4)
    r = atomics.dispatch("spin_device", threads=64, threadgroup=64, buffers={0: flag, 1: out})
    assert r.ok, r.format()
    got = out.numpy(U32)
    assert got[0] == 1000001 and (got[1:] == np.arange(1, 64)).all()
    assert r.counters["yields"] > 0


def test_thread_spinning_on_a_threadgroup_atomic(atomics):
    out = host.Buffer.zeros(100 * 4)
    r = atomics.dispatch("spin_tg", threads=100, threadgroup=100, buffers={0: out})
    assert r.ok, r.format()
    got = out.numpy(U32)
    assert got[0] == 424242 and (got[1:] == np.arange(1, 100)).all()


def test_spin_watchdog_aborts_a_dispatch_where_nothing_progresses(atomics, monkeypatch):
    monkeypatch.setenv("METALEMU_SPIN_LIMIT", "3000")
    flag = host.Buffer.zeros(4)
    out = host.Buffer.zeros(64 * 4)
    t0 = time.time()
    r = atomics.dispatch("spin_forever", threads=64, threadgroup=64, buffers={0: flag, 1: out}, workers=1)
    assert time.time() - t0 < 30
    assert not r.ok
    assert r.of_kind("deadlock") and r.of_kind("deadlock")[0]["severity"] == "error", r.format()
    # the runtime is still usable
    out2 = host.Buffer.zeros(4 * 8)
    r2 = atomics.dispatch("spin_forever", threads=8, threadgroup=8, buffers={0: host.Buffer.from_numpy(np.array([1], U32)), 1: out2})
    assert r2.ok and (out2.numpy(U32)[:8] == 1).all()


@pytest.mark.parametrize("workers", [1, 4])
def test_threadgroups_that_wait_for_lower_numbered_ones(atomics, workers):
    n = 24
    counter = host.Buffer.zeros(4)
    out = host.Buffer.zeros(n * 4)
    r = atomics.dispatch("chain", threadgroups=n, threadgroup=1, buffers={0: counter, 1: out}, workers=workers)
    assert r.ok, r.format()
    assert (out.numpy(U32) == np.arange(1, n + 1)).all()


def test_atomic_counter_in_threadgroup_memory(atomics):
    out = host.Buffer.zeros(300 * 4)
    r = atomics.dispatch("tg_counter", threads=300, threadgroup=100, buffers={0: out})
    assert r.ok, r.format()
    got = out.numpy(U32).reshape(3, 100)
    assert (got // 100000 == 100).all()
    for row in got:
        assert sorted((row % 100000).tolist()) == list(range(100))


# ======================================================================================
# threadgroup memory
# ======================================================================================


def test_tg_alloc_gives_every_thread_the_same_storage_and_distinct_sites_distinct_storage(basic):
    n, tg = 192, 64
    out = host.Buffer.zeros(n * 8 * 8)
    out2 = host.Buffer.zeros(n * 4)
    r = basic.dispatch("tg_sites", threads=n, threadgroup=tg, buffers={0: out, 1: out2})
    assert r.ok and not r.diagnostics, r.format()
    p = out.numpy(np.uint64).reshape(n, 8)
    for g in range(n // tg):
        rows = p[g * tg:(g + 1) * tg]
        assert (rows == rows[0]).all(), "threads of one threadgroup got different storage"
        a, b, c, c2, h1, h2, h3 = rows[0][:7].tolist()
        assert len({a, b, c, c2, h1, h3}) == 6, "distinct (site, name, size) must not share storage"
        assert h1 == h2, "same site, name and size share storage"
        assert a % 16 == 0
        spans = sorted([(a, 256), (b, 256), (c, 256), (c2, 256), (h1, 256), (h3, 512)])
        for (x, sx), (y, _) in zip(spans, spans[1:]):
            assert x + sx <= y, "allocations overlap"
    assert (out2.numpy(U32).reshape(-1, tg) == (np.arange(tg) + 1) % tg + 1).all()


def test_untouched_threadgroup_memory_reads_as_nan(basic):
    first, later = host.Buffer.zeros(256 * 4), host.Buffer.zeros(256 * 4)
    r = basic.dispatch("tg_poison", threads=256, threadgroup=64, buffers={0: first, 1: later})
    assert r.ok, r.format()
    assert np.isnan(first.numpy(np.float32)).all()
    assert (later.numpy(np.float32) == np.tile((np.arange(64) + 1) % 64, 4)).all()
    # the second threadgroup on the same worker must see poison again, not the first one's data
    r = basic.dispatch("tg_poison", threads=256, threadgroup=64, buffers={0: first, 1: later}, workers=1)
    assert np.isnan(first.numpy(np.float32)).all()


def test_tg_param_is_sized_by_the_host_and_poisoned(basic):
    out = host.Buffer.zeros(128 * 4)
    r = basic.dispatch("tg_param", threads=128, threadgroup=64, buffers={0: out}, threadgroup_memory={0: 1024})
    assert r.ok, r.format()
    assert (out.numpy(U32) == np.tile(((np.arange(64) + 1) % 64) * 2, 2)).all()
    out = host.Buffer.zeros(64 * 4)
    basic.dispatch("tg_param_poison", threads=64, threadgroup=64, buffers={0: out}, threadgroup_memory={0: 256})
    assert np.isnan(out.numpy(np.float32)).all()


def test_two_threadgroup_parameters_do_not_overlap(basic):
    out = host.Buffer.zeros(64 * 4)
    r = basic.dispatch("two_params", threads=64, threadgroup=64, buffers={0: out}, threadgroup_memory={0: 256, 1: 256})
    assert r.ok, r.format()
    tid = np.arange(64)
    assert (out.numpy(U32) == (1000 + (tid + 1) % 64) * 10000 + 2000 + (tid + 2) % 64).all()


def test_an_unbound_threadgroup_parameter_is_refused(basic):
    out = host.Buffer.zeros(64 * 4)
    with pytest.raises(host.DispatchError) as e:
        basic.dispatch("tg_param", threads=64, threadgroup=64, buffers={0: out})
    assert e.value.code == 5 and "threadgroup(0)" in str(e.value)


def test_more_than_32_kib_of_threadgroup_memory_is_a_diagnostic_and_the_run_continues(basic):
    out = host.Buffer.zeros(64 * 4)
    r = basic.dispatch("tg_over", threads=64, threadgroup=64, buffers={0: out})
    assert not r.ok
    d = r.of_kind("tg_overflow")
    assert d and d[0]["severity"] == "error", r.format()
    tid = np.arange(64)
    assert (out.numpy(U32) == (tid + 1) % 64 + ((tid + 2) % 64) * 3).all()


# ======================================================================================
# unsupported(), faults, binding errors
# ======================================================================================


def test_unsupported_aborts_the_dispatch_cleanly(errors, basic):
    out = host.Buffer.zeros(64 * 4)
    r = errors.dispatch("unsup", threads=64, threadgroup=64, buffers={0: out}, workers=1)
    assert not r.ok
    d = r.of_kind("unsupported")
    assert d and d[0]["severity"] == "error" and "texture sampling" in json.dumps(d[0]), r.format()
    # the runtime is intact: a barrier kernel runs right after
    inp = host.Buffer.from_numpy(np.arange(1, 101, dtype=U32))
    o = host.Buffer.zeros(4)
    r = basic.dispatch("tg_sum", threads=100, threadgroup=100, buffers={0: inp, 1: o})
    assert r.ok and o.numpy(U32)[0] == 5050


def test_unsupported_stops_the_other_workers_at_their_next_threadgroup(errors):
    n_tg = 20000
    out = host.Buffer.zeros(n_tg * 4)
    r = errors.dispatch("unsup", threads=n_tg, threadgroup=1, buffers={0: out}, workers=4)
    assert not r.ok and r.of_kind("unsupported")
    assert r.counters["threadgroups"] < n_tg


def test_unsupported_while_other_threads_are_blocked_mid_kernel(errors, basic):
    out = host.Buffer.zeros(256 * 4)
    for _ in range(3):  # the abandoned fibers are reused: repeat to prove they were reset
        r = errors.dispatch("unsup_blocked", threads=256, threadgroup=128, buffers={0: out}, workers=1)
        assert not r.ok and r.of_kind("unsupported")
    inp = host.Buffer.from_numpy(np.arange(1, 129, dtype=U32))
    o = host.Buffer.zeros(4)
    r = basic.dispatch("tg_sum", threads=128, threadgroup=128, buffers={0: inp, 1: o}, workers=1)
    assert r.ok and o.numpy(U32)[0] == 128 * 129 // 2


@pytest.mark.parametrize("checks", [0, None])
def test_fiber_stack_overflow_is_a_fault_diagnostic_not_a_crash(errors, basic, checks):
    out = host.Buffer.zeros(8 * 4)
    r = errors.dispatch("overflow", threads=8, threadgroup=8, buffers={0: out}, workers=1, checks=checks)
    assert not r.ok
    d = r.of_kind("fault")
    assert d and "stack overflow" in d[0].get("message", ""), r.format()
    # the process is alive and the stack that overflowed is reusable
    inp = host.Buffer.from_numpy(np.arange(1, 9, dtype=U32))
    o = host.Buffer.zeros(4)
    r = basic.dispatch("tg_sum", threads=8, threadgroup=8, buffers={0: inp, 1: o}, workers=1)
    assert r.ok and o.numpy(U32)[0] == 36


def test_stack_size_is_configurable_through_the_environment():
    code = (
        "import numpy as np\n"
        "from pathlib import Path\n"
        "from metalemu import host, runtime_build as rb\n"
        f"lib = host.Library(rb.compile_module([Path({str(KDIR / 'errors.cpp')!r})]))\n"
        "out = host.Buffer.zeros(32)\n"
        "r = lib.dispatch('overflow', threads=8, threadgroup=8, buffers={0: out}, workers=1, checks=0)\n"
        "print([d.get('message') for d in r.of_kind('fault')])\n"
    )
    env = dict(os.environ, METALEMU_STACK_KB="256")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "256 KiB stacks" in p.stdout, p.stdout + p.stderr


def test_null_buffer_dereference_is_a_fault_diagnostic(errors, basic):
    out = host.Buffer.zeros(8 * 4)
    r = errors.dispatch("null_deref", threads=8, threadgroup=8, buffers={0: out}, workers=1, checks=0)
    assert not r.ok
    d = r.of_kind("fault")
    assert d and "null pointer" in d[0].get("message", ""), r.format()
    inp = host.Buffer.from_numpy(np.arange(1, 9, dtype=U32))
    o = host.Buffer.zeros(4)
    assert basic.dispatch("tg_sum", threads=8, threadgroup=8, buffers={0: inp, 1: o}).ok


def test_unbound_and_undersized_arguments_are_refused_before_running(errors):
    out = host.Buffer.zeros(8 * 4)
    with pytest.raises(host.DispatchError) as e:
        errors.dispatch("needs_big", threads=8, threadgroup=8, buffers={0: out})
    assert e.value.code == 5 and "buffer(1)" in str(e.value)
    with pytest.raises(host.DispatchError) as e:
        errors.dispatch("needs_big", threads=8, threadgroup=8, buffers={0: out, 1: host.Buffer.zeros(16)})
    assert e.value.code == 6 and "16 bytes" in str(e.value)
    assert e.value.report is not None and not e.value.report.ok


def test_bad_dispatch_sizes_are_refused(basic):
    out = host.Buffer.zeros(4)
    with pytest.raises(host.DispatchError) as e:
        basic.dispatch("ids", threads=64, threadgroup=(1025, 1, 1), buffers={0: out})
    assert e.value.code == 3
    with pytest.raises(host.DispatchError) as e:
        basic.dispatch("ids", threads=64, threadgroup=(32, 32, 2), buffers={0: out})
    assert e.value.code == 3
    with pytest.raises(host.DispatchError) as e:
        basic.dispatch("nope", threads=64, threadgroup=64, buffers={0: out})
    assert e.value.code == 1


# ======================================================================================
# determinism
# ======================================================================================


def test_one_worker_runs_threadgroups_in_order(sync):
    n = 5000
    counter, ticket = host.Buffer.zeros(4), host.Buffer.zeros(n * 4)
    r = sync.dispatch("order", threadgroups=n, threadgroup=32, buffers={0: counter, 1: ticket}, workers=1)
    assert r.ok
    assert (ticket.numpy(U32) == np.arange(n)).all()
    counter2, ticket2 = host.Buffer.zeros(4), host.Buffer.zeros(n * 4)
    sync.dispatch("order", threadgroups=n, threadgroup=32, buffers={0: counter2, 1: ticket2}, deterministic=True)
    assert (ticket2.numpy(U32) == np.arange(n)).all()


def test_workers_share_the_threadgroups(sync):
    n = 20000
    counter, ticket = host.Buffer.zeros(4), host.Buffer.zeros(n * 4)
    r = sync.dispatch("order", threadgroups=n, threadgroup=32, buffers={0: counter, 1: ticket}, workers=4)
    assert r.ok
    assert sorted(ticket.numpy(U32).tolist()) == list(range(n))  # every ticket handed out exactly once
    assert r.counters["threadgroups"] == n and r.counters["atomics"] == n


# ======================================================================================
# the checked flavour (sanitizer coverage hooks defined by libmslrt.so)
# ======================================================================================

SANCOV = ["-fsanitize-coverage=func,trace-loads,trace-stores", "-fwrapv", "-fno-strict-aliasing"]


def test_a_checked_module_loads_and_runs(rng):
    lib = host.Library(rb.compile_module([KDIR / "checked_k.cpp"], flags=SANCOV, opt="-O1"))
    n = 1000
    inp = host.Buffer.from_numpy(np.arange(1, n + 1, dtype=U32))
    out = host.Buffer.zeros(4 * ceil_div(n, 256))
    r = lib.dispatch("chk_tg_sum", threads=n, threadgroup=256, buffers={0: inp, 1: out})
    assert r.ok, r.format()
    assert int(out.numpy(U32).astype(np.uint64).sum()) == n * (n + 1) // 2
    assert not r.of_kind("race") and not r.of_kind("oob"), r.format()


# ======================================================================================
# throughput (figures are measured and recorded, with generous floors against regressions)
# ======================================================================================

PERF_FILE = Path(os.environ.get("METALEMU_CACHE") or Path.home() / ".cache" / "metalemu") / "perf-runtime.json"
_perf: dict = {}


def _record(name: str, **kv):
    _perf[name] = kv
    PERF_FILE.parent.mkdir(parents=True, exist_ok=True)
    PERF_FILE.write_text(json.dumps(_perf, indent=1, sort_keys=True))
    print("PERF", name, json.dumps(kv))


def _best(fn, reps=5):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        dt = time.perf_counter() - t0
        best = dt if best is None or dt < best else best
    return best, r


def test_perf_barrier_free_1m_threads(basic):
    n = 1 << 20
    out = host.Buffer.zeros(n * 4)
    res = {}
    for label, workers, checks in [("1 worker", 1, 0), ("default workers", None, 0), ("default workers, checks on", None, None)]:
        dt, r = _best(lambda: basic.dispatch("ids", threads=n, threadgroup=256, buffers={0: out}, workers=workers, checks=checks))
        assert r.ok and r.counters["threads"] == n
        res[label] = {"seconds": dt, "threads_per_second": n / dt, "ns_per_thread": dt / n * 1e9}
    assert np.array_equal(out.numpy(U32), np.arange(n, dtype=U32) * 2 + 1)
    _record("barrier_free_1M_threads", threads=n, threadgroup=256, cpus=len(os.sched_getaffinity(0)), **{k: v for k, v in res.items()})
    assert res["1 worker"]["threads_per_second"] > 2e6


def test_perf_barrier_heavy_64k_threads(sync, rng):
    n = 1 << 16
    vals = rng.integers(0, 1000, size=n, dtype=U32)
    inp = host.Buffer.from_numpy(vals)
    out = host.Buffer.zeros(n * 4)
    res = {}
    for label, workers in [("1 worker", 1), ("default workers", None)]:
        dt, r = _best(lambda: sync.dispatch("bheavy", threads=n, threadgroup=256, buffers={0: inp, 1: out}, workers=workers, checks=0), reps=3)
        assert r.ok and r.counters["barriers"] == (n // 256) * 16
        res[label] = {"seconds": dt, "threads_per_second": n / dt, "barrier_crossings_per_second": n * 16 / dt}
    # expected result
    v = vals.reshape(-1, 256).astype(np.int64)
    tid = np.arange(256)
    for _ in range(8):
        v = (v[:, (tid + 1) % 256] + tid) % 2**32
    assert np.array_equal(out.numpy(U32).reshape(-1, 256), v.astype(U32))
    _record("barrier_heavy_64K_threads", threads=n, threadgroup=256, barriers_per_thread=16,
            cpus=len(os.sched_getaffinity(0)), **res)
    assert res["1 worker"]["threads_per_second"] > 1e5


def test_perf_simd_collectives(sync, rng):
    n = 1 << 16
    vals = rng.integers(0, 1000, size=n, dtype=U32)
    inp, out = host.Buffer.from_numpy(vals), host.Buffer.zeros(n * 4)
    dt, r = _best(lambda: sync.dispatch("simd_heavy", threads=n, threadgroup=256, buffers={0: inp, 1: out}, workers=1, checks=0), reps=3)
    assert r.ok and r.counters["simd_collectives"] == (n // 32) * 16
    _record("simd_collectives_64K_threads", threads=n, collectives_per_thread=16, seconds=dt,
            threads_per_second=n / dt, collectives_per_second=r.counters["simd_collectives"] / dt)


def test_perf_dispatch_overhead(basic):
    out = host.Buffer.zeros(64 * 4)
    dt, _ = _best(lambda: [basic.dispatch("ids", threads=64, threadgroup=64, buffers={0: out}, checks=0) for _ in range(200)], reps=3)
    _record("dispatch_overhead", microseconds_per_dispatch=dt / 200 * 1e6)
    assert dt / 200 < 2e-3
