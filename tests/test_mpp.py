"""<metal_tensor> and MetalPerformancePrimitives matmul2d against numpy."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

SRC = Path(__file__).parent / "msl" / "mpp_matmul.metal"
M = N = K = 32

SCOPES = {  # name: (C++ scope type, SOLO, threadgroup size)
    "thr": ("execution_thread", 1, 32),
    "sg": ("execution_simdgroup", 0, 32),
    "sg4": ("execution_simdgroups<4>", 0, 128),
}
CASES = [
    (sc, tl, tr, acc, tg, co)
    for sc, tl, tr, acc, tg, co in itertools.product(SCOPES, (0, 1), (0, 1), (0, 1), (0, 1), (0, 1))
]


def case_name(sc, tl, tr, acc, tg, co):
    return f"mm_{sc}_{tl}{tr}_{'acc' if acc else 'mul'}_{'tg' if tg else 'dev'}_{'coop' if co else 'tens'}"


@pytest.fixture(scope="module")
def lib():
    inst = []
    for c in CASES:
        sc, tl, tr, acc, tg, co = c
        cpp, solo, _ = SCOPES[sc]
        inst.append(f'template [[host_name("{case_name(*c)}")]] kernel void mm_t<{cpp}, {solo}, {tl}, {tr}, {acc}, {tg}, {co}>'
                    "(device const half *, device const half *, device float *, ushort, ushort);")
    mod = build.compile(SRC.read_text() + "\n" + "\n".join(inst), flavour="checked", filename=str(SRC))
    return host.Library(str(mod.path))


def rand_half(rng, *shape):
    return rng.uniform(-1, 1, shape).astype(np.float16)


def run_case(lib, case, seed=0):
    sc, tl, tr, acc, tg, co = case
    rng = np.random.default_rng(seed)
    A = rand_half(rng, M, K)       # logical A[m][k]
    B = rand_half(rng, K, N)       # logical B[k][n]
    C0 = rng.uniform(-1, 1, (M, N)).astype(np.float32)
    a_mem = np.ascontiguousarray(A.T if tl else A)
    b_mem = np.ascontiguousarray(B.T if tr else B)
    ba, bb = host.Buffer.from_numpy(a_mem), host.Buffer.from_numpy(b_mem)
    bc = host.Buffer.from_numpy(C0 if acc else np.full((M, N), -9.0, np.float32))
    r = lib.dispatch(case_name(*case), threads=(SCOPES[sc][2], 1, 1), threadgroup=(SCOPES[sc][2], 1, 1),
                     buffers={0: ba, 1: bb, 2: bc})
    want = A.astype(np.float32) @ B.astype(np.float32) + (C0 if acc else 0)
    return r, bc.numpy(np.float32, (M, N)), want


@pytest.mark.parametrize("case", CASES, ids=[case_name(*c) for c in CASES])
def test_matmul2d_matches_numpy(lib, case):
    r, got, want = run_case(lib, case)
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


# ---- the erisinky pattern: slice(k0, 0) over K, destination cooperative tensor, ragged tokens ------
@pytest.fixture(scope="module")
def full():
    mod = build.compile(str(SRC), flavour="checked")
    return host.Library(str(mod.path))


@pytest.mark.parametrize("K,nt", [(96, 16), (96, 11), (40, 16), (32, 1), (128, 5)])
def test_slice_loop_dynamic_edges(full, K, nt):
    rng = np.random.default_rng(K * 31 + nt)
    X = rand_half(rng, 16, K)
    W = rand_half(rng, 64, K)
    X[nt:] = 0  # rows of the buffer beyond nt exist but are not part of the tensor
    # 32 halves of slack: with K % 32 != 0 the last step reads past X's extent (and the last row past nt*K)
    bx = host.Buffer.from_numpy(np.concatenate([X.reshape(-1), np.ones(32, np.float16)]))
    bw = host.Buffer.from_numpy(W)
    bc = host.Buffer.from_numpy(np.full((16, 64), -7.0, np.float32))
    r = full.dispatch("mm_slice_loop", threads=(32, 1, 1), threadgroup=(32, 1, 1),
                      buffers={0: bx, 1: bw, 2: bc, 3: host.bytes_of(np.array([(K, nt)], dtype=[("K", "<i4"), ("nt", "<i4")])[0])})
    # The weight tile is zero past K, so the past-extent X elements add 0 and the result is the
    # plain product; the read itself is still reported.
    assert r.kinds() == (["mpp_extent"] if K % 32 else []), r.format()
    got = bc.numpy(np.float32, (16, 64))
    want = X.astype(np.float32) @ W.astype(np.float32).T
    np.testing.assert_allclose(got[:nt], want[:nt], rtol=1e-5, atol=1e-5)
    assert np.all(got[nt:] == -7.0), "rows past the destination extent are clipped"


@pytest.mark.parametrize("K", [8, 64, 200])
def test_dynamic_k_uses_the_operand_extent(full, K):
    rng = np.random.default_rng(K)
    A, B = rand_half(rng, 16, K), rand_half(rng, 32, K)
    bc = host.Buffer.zeros(16 * 32 * 4)
    r = full.dispatch("mm_dynamic_k", threads=(32, 1, 1), threadgroup=(32, 1, 1),
                      buffers={0: host.Buffer.from_numpy(A), 1: host.Buffer.from_numpy(B), 2: bc,
                               3: host.bytes_of(np.array([(K, 16)], dtype=[("K", "<i4"), ("nt", "<i4")])[0])})
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(bc.numpy(np.float32, (16, 32)), A.astype(np.float32) @ B.astype(np.float32).T,
                               rtol=1e-5, atol=1e-5)


# ---- the k tail: static K = 32 over a K that is not a multiple of 32 (mpp.h "Edges, k") -------
# Measured on the M5 Max (validation/jobs/erisinky, 2026-12-12): an operand whose k extent is
# shorter than K is read past the extent through its strides, and those elements enter the sum.
@pytest.fixture(scope="module")
def tail():
    return host.Library(str(build.compile(str(Path(__file__).parent / "msl" / "mpp_k_tail.metal"), flavour="checked").path))


def tail_args(K, nt):
    return host.bytes_of(np.array([(K, nt)], dtype=[("K", "<i4"), ("nt", "<i4")])[0])


def tail_left(tail, kernel, K, nt, slack):
    """X [nt][K] followed by `slack` more halves in the same buffer; Wp [64][Kp] has no zero padding."""
    rng = np.random.default_rng(K * 7 + nt)
    Kp = -(-K // 32) * 32
    xmem = rand_half(rng, nt * K + slack)
    Wp = rand_half(rng, 64, Kp)
    bc = host.Buffer.zeros(16 * 64 * 4)
    r = tail.dispatch(kernel, threads=(32, 1, 1), threadgroup=(32, 1, 1),
                      buffers={0: host.Buffer.from_numpy(xmem), 1: host.Buffer.from_numpy(Wp), 2: bc, 3: tail_args(K, nt)})
    padded = np.concatenate([xmem, np.zeros(Kp, np.float16)]).astype(np.float64)
    Xread = np.stack([padded[t * K: t * K + Kp] for t in range(nt)])   # row t, k < Kp, straight from memory
    Xzero = np.zeros((nt, Kp)); Xzero[:, :K] = xmem[:nt * K].reshape(nt, K)
    return r, bc.numpy(np.float32, (16, 64))[:nt], Xread @ Wp.astype(np.float64).T, Xzero @ Wp.astype(np.float64).T


@pytest.mark.parametrize("kernel", ["k_tail_left_coop", "k_tail_left_tens"])
@pytest.mark.parametrize("K,nt", [(80, 16), (40, 3), (112, 9)])
def test_k_tail_reads_the_left_operand_past_its_extent(tail, kernel, K, nt):
    """erisinky's pattern: the last slice's 16 (or 24) columns past the extent are row t+1's first
    elements, and for the last row the slack after the tensor; the M5 Max sums them, so does the emulator."""
    r, got, want, zero_fill = tail_left(tail, kernel, K, nt, slack=32)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    assert np.abs(want - zero_fill).max() > 0.05, "the test must tell the rule from zero-fill"
    assert r.kinds() == ["mpp_extent"], r.format()
    d = r.of_kind("mpp_extent")[0]
    assert d["severity"] == "warning" and d["line"] > 0 and "left operand's k extent is %d" % (K % 32) in d["message"], d


@pytest.mark.parametrize("K,nt", [(64, 16), (96, 5)])
def test_k_tail_full_steps_are_clean(tail, K, nt):
    """K a multiple of 32: no step is short, nothing past an extent is read, no warning."""
    r, got, want, zero_fill = tail_left(tail, "k_tail_left_coop", K, nt, slack=0)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(want, zero_fill)
    assert not r.diagnostics, r.format()


def test_k_tail_past_the_buffer_is_an_oob_read(tail):
    """No slack: the last row's tail runs off the end of the buffer. That memory is undefined on the
    GPU, so the emulator does not model it: the checked flavour reports `oob` against buffer 0."""
    K, nt = 80, 4
    r, got, want, _ = tail_left(tail, "k_tail_left_coop", K, nt, slack=0)
    oob = r.of_kind("oob")
    assert oob and all(d["buffer"] == 0 and d["access"] == "read" and d["severity"] == "error" for d in oob), r.format()
    assert r.has("mpp_extent", "warning")
    np.testing.assert_allclose(got[:nt - 1], want[:nt - 1], rtol=1e-5, atol=1e-5)   # rows whose tail is in the buffer


@pytest.mark.parametrize("K,nt", [(80, 16), (48, 7)])
def test_k_tail_reads_the_right_operand_past_its_extent(tail, K, nt):
    """By analogy (not measured): a right operand short along k is read past its extent the same way."""
    rng = np.random.default_rng(K + nt)
    Kp = -(-K // 32) * 32
    Xp = rand_half(rng, 16, Kp)
    wmem = rand_half(rng, 64 * K + 32)
    bc = host.Buffer.zeros(16 * 64 * 4)
    r = tail.dispatch("k_tail_right", threads=(32, 1, 1), threadgroup=(32, 1, 1),
                      buffers={0: host.Buffer.from_numpy(Xp), 1: host.Buffer.from_numpy(wmem), 2: bc, 3: tail_args(K, nt)})
    padded = np.concatenate([wmem, np.zeros(Kp, np.float16)]).astype(np.float64)
    Wread = np.stack([padded[n * K: n * K + Kp] for n in range(64)])
    want = Xp.astype(np.float64)[:nt] @ Wread.T
    np.testing.assert_allclose(bc.numpy(np.float32, (16, 64))[:nt], want, rtol=1e-5, atol=1e-5)
    assert r.kinds() == ["mpp_extent"] and "right operand's k extent is %d" % (K % 32) in r.of_kind("mpp_extent")[0]["message"], r.format()


# ---- cooperative tensor element map -----------------------------------------------------------
def coop_map(full, name, nthr, N_, M_):
    out = host.Buffer.zeros(nthr * 70 * 4)
    r = full.dispatch(name, threads=(nthr, 1, 1), threadgroup=(nthr, 1, 1), buffers={0: out})
    assert not r.diagnostics, r.format()
    o = out.numpy(np.int32, (nthr, 70))
    return o


@pytest.mark.parametrize("name,nthr,N_,M_", [("coop_map_sg_64_16", 32, 64, 16), ("coop_map_sg4_64_32", 128, 64, 32),
                                             ("coop_map_thr_32_16", 32, 32, 16), ("coop_map_sg_20_16", 32, 20, 16)])
def test_cooperative_map_covers_the_tile_exactly_once(full, name, nthr, N_, M_):
    o = coop_map(full, name, nthr, N_, M_)
    ntile = 1 if name.startswith("coop_map_thr") else nthr
    seen = np.zeros((M_, N_), int)
    for t in range(ntile):
        cap = o[t, 69]
        assert (o[t, :min(cap, 68)] != -2).all()
        for i in range(min(cap, 68)):
            v = o[t, i]
            if v >= 0:
                seen[v & 0xFFFF, v >> 16] += 1
    if N_ * M_ // ntile <= 68:  # every slot visible to the probe
        assert (seen == 1).all(), seen
    else:
        assert seen.max() <= 1


def test_cooperative_layout_the_erisinky_epilogue_relies_on(full):
    """(16, 64) tile, one SIMD-group: capacity 32, 8 quads of 4 consecutive extent-0 elements per
    thread, quads q and q+4 half a row (32) apart on the same row. Documented in mpp.h; code that
    depends on it is not portable to hardware."""
    o = coop_map(full, "coop_map_sg_64_16", 32, 64, 16)
    for t in range(32):
        assert o[t, 69] == 32
        cols, rows = (o[t, :32] >> 16).reshape(8, 4), (o[t, :32] & 0xFFFF).reshape(8, 4)
        assert (cols[:, 1:] - cols[:, :-1] == 1).all() and (cols[:, 0] % 4 == 0).all()
        assert (rows == rows[:, :1]).all()
        assert (cols[4:] - cols[:4] == 32).all() and (rows[4:] == rows[:4]).all()


def test_fresh_destination_is_zero(full):
    bc = host.Buffer.from_numpy(np.full((16, 32), 5.0, np.float32))
    r = full.dispatch("coop_fresh", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: bc})
    assert not r.diagnostics, r.format()
    assert (bc.numpy(np.float32) == 0).all()


# ---- detectors --------------------------------------------------------------------------------
def tile_race(full, name):
    rng = np.random.default_rng(3)
    A = rand_half(rng, 32, 32)
    bc = host.Buffer.zeros(32 * 32 * 4)
    r = full.dispatch(name, threads=(128, 1, 1), threadgroup=(128, 1, 1), buffers={0: host.Buffer.from_numpy(A), 1: bc})
    return r, bc.numpy(np.float32, (32, 32)), A.astype(np.float32) @ A.astype(np.float32)


def test_race_detector_sees_missing_barrier_before_matmul(full):
    r, _, _ = tile_race(full, "mm_tile_race_nobar")
    races = [d for d in r.diagnostics if d["kind"] == "race"]
    assert races and not r.ok
    assert any(d["class"] == "cross-simdgroup" and d["hazard"] == "RAW" for d in races)


def test_no_race_with_the_barrier(full):
    r, got, want = tile_race(full, "mm_tile_race_bar")
    assert not r.diagnostics, r.format()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_divergent_participation_is_reported(full):
    A = host.Buffer.from_numpy(np.ones((32, 32), np.float16))
    r = full.dispatch("mm_divergent", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: A, 1: host.Buffer.zeros(32 * 32 * 4)})
    assert r.has("collective_divergence")


# ---- compile-time constraints -----------------------------------------------------------------
PRE = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
"""


def compile_body(body, extra=""):
    src = PRE + extra + "kernel void k(device float * C [[buffer(0)]], device half * H [[buffer(1)]], ushort t [[thread_index_in_threadgroup]]) {\n" + body + "\n}\n"
    return build.compile(src, flavour="fast")


def test_ok_shapes_compile():
    compile_body("matmul2d<matmul2d_descriptor(16, 8, 32), execution_simdgroup> a;"
                 "matmul2d<matmul2d_descriptor(8, 16, dynamic_extent), execution_simdgroups<4>> b;"
                 "matmul2d<matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> c;"
                 "matmul2d<matmul2d_descriptor(1, 16, 16, false, true, true), execution_thread> d;")


@pytest.mark.parametrize("m,n", [(8, 8), (4, 8), (24, 40), (8, 8)])
def test_m_and_n_both_not_multiples_of_16_is_rejected(m, n):
    with pytest.raises(build.CompileError) as e:
        compile_body(f"matmul2d<matmul2d_descriptor({m}, {n}, dynamic_extent), execution_simdgroups<4>> a;")
    assert "At least one of M or N must be a multiple of 16" in str(e.value) + e.value.stderr


def test_cooperative_tensor_types_must_match_run_arguments():
    body = """
    auto ta = tensor(H, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));
    auto tb = tensor(C, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));
    matmul2d<matmul2d_descriptor(16, 16, 16), execution_simdgroup> mm;
    auto ct = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(ta), float>();
    mm.run(ta, tb, ct);   // right is float, the cooperative tensor was made for half
    """
    with pytest.raises(build.CompileError) as e:
        compile_body(body)
    assert "Input types must match cooperative tensor types" in str(e.value) + e.value.stderr


def test_swapped_operand_order_is_rejected():
    body = """
    auto ta = tensor(H, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));
    auto tb = tensor(C, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));
    matmul2d<matmul2d_descriptor(16, 16, 16), execution_simdgroup> mm;
    auto ct = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
    mm.run(tb, ta, ct);
    """
    with pytest.raises(build.CompileError) as e:
        compile_body(body)
    assert "Input types must match cooperative tensor types" in str(e.value) + e.value.stderr


@pytest.mark.parametrize("types", [("uchar", "half", "float"), ("half", "half", "int"), ("float", "float", "half")])
def test_unsupported_type_triples_are_rejected(types):
    a, b, c = types
    body = f"""
    {a} pa[256]; {b} pb[256]; {c} pc[256];
    auto ta = tensor(pa, dextents<int32_t, 2>(16, 16), array<int, 2>({{1, 16}}));
    auto tb = tensor(pb, dextents<int32_t, 2>(16, 16), array<int, 2>({{1, 16}}));
    matmul2d<matmul2d_descriptor(16, 16, 16), execution_simdgroup> mm;
    auto ct = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), {c}>();
    """
    with pytest.raises(build.CompileError) as e:
        compile_body(body)
    assert "Unsupported type" in str(e.value) + e.value.stderr


def test_every_row_of_apple_type_table_compiles():
    rows = """half,half,half half,int8,half int8,half,half half,half,float half,float,float half,int8,float float,half,float
    float,float,float float,int8,float int8,half,float int8,float,float int8,int8,int32 bfloat,bfloat,bfloat bfloat,bfloat,float
    bfloat,float,float bfloat,int8,bfloat bfloat,int8,float float,bfloat,float int8,bfloat,bfloat int8,bfloat,float
    bfloat,half,bfloat bfloat,half,half bfloat,half,float half,bfloat,bfloat half,bfloat,half half,bfloat,float""".split()
    assert len(rows) == 26
    ty = {"int8": "char", "int32": "int"}
    body = ""
    for i, row in enumerate(rows):
        a, b, c = (ty.get(x, x) for x in row.split(","))
        body += f"{{ {a} pa{i}[256]; {b} pb{i}[256];\n auto ta = tensor(pa{i}, dextents<int32_t, 2>(16, 16), array<int, 2>({{1, 16}}));\n"
        body += f" auto tb = tensor(pb{i}, dextents<int32_t, 2>(16, 16), array<int, 2>({{1, 16}}));\n"
        body += f" matmul2d<matmul2d_descriptor(16, 16, 16), execution_simdgroup> mm; auto ct = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), {c}>(); }}\n"
    compile_body(body)
