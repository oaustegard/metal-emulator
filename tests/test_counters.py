"""Counters the timing model reads, measured by the emulator: SIMD-group coalescing (simd_accesses,
simd_lines), threadgroup bank conflicts, and dynamic operation counts by class (ops=True builds).

Every expected number is derived by hand from the kernel in tests/msl/counters.metal or from
validation/jobs/calib/kernels.metal, not read off a run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "validation"))
from metalemu import build, host, opcount  # noqa: E402
from metalemu import timing_calib as tc  # noqa: E402

MSL = REPO / "tests" / "msl" / "counters.metal"
CALIB = REPO / "validation" / "jobs" / "calib" / "kernels.metal"
P = np.dtype([("n", "<u4"), ("row", "<u4"), ("k", "<u4"), ("cols", "<u4"), ("a", "<f4"), ("b", "<f4"), ("p0", "<u4"), ("p1", "<u4")])


@pytest.fixture(scope="module")
def lib():
    return host.Library(build.compile(MSL, flavour="checked").path)


@pytest.fixture(scope="module")
def ops_lib():
    return host.Library(build.compile(MSL, flavour="checked", ops=True).path)


@pytest.fixture(scope="module")
def calib_ops():
    return host.Library(build.compile(CALIB, flavour="checked", ops=True).path)


def data(n=1 << 17):
    return host.Buffer.from_numpy(np.arange(n, dtype=np.float32))


def run(library, kernel, n=256, tg=256, bufs=None, checks="lines"):
    bufs = bufs if bufs is not None else {0: data(), 1: host.Buffer.zeros(1 << 20)}
    return library.dispatch(kernel, threads=(n, 1, 1), threadgroup=(tg, 1, 1), buffers=bufs, checks=checks)


# ----------------------------------------------------------------------------- coalescing

# (kernel, simd_accesses, simd_lines) on buffer 0 for 256 threads = 8 SIMD-groups of 32 lanes
READS = [
    ("unit_stride", 8, 8),      # 32 lanes x 4 B = one aligned 128-byte line
    ("stride2", 8, 16),         # 8-byte stride: 256 B per instruction, two lines
    ("stride32", 8, 256),       # 128-byte stride: a line per lane
    ("broadcast", 8, 8),        # every lane reads word 0
    ("shifted", 8, 16),         # one word off the line boundary: two lines
    ("four_loads", 32, 32),     # four instructions per SIMD-group, one line each
    ("barrier_loop", 32, 32),   # the same across four barrier releases
]


@pytest.mark.parametrize("kernel,acc,lines", READS)
def test_read_coalescing(lib, kernel, acc, lines):
    c = run(lib, kernel).counters["buffers"]["0"]
    assert (c["simd_accesses"], c["simd_lines"]) == (acc, lines)


@pytest.mark.parametrize("kernel", [k for k, *_ in READS])
def test_the_coalesced_store_is_one_line_per_instruction(lib, kernel):
    c = run(lib, kernel).counters["buffers"]["1"]
    assert (c["simd_accesses"], c["simd_lines"]) == (8, 8)


def test_a_partial_simdgroup_counts_its_active_lanes(lib):
    # 40 threads: SIMD-group 0 has 32 lanes, SIMD-group 1 has 8 (32 contiguous bytes): one line each
    c = run(lib, "unit_stride", n=40, tg=40).counters["buffers"]["0"]
    assert (c["simd_accesses"], c["simd_lines"]) == (2, 2)


def test_distinct_lines_are_per_instruction_not_per_buffer(lib):
    # eight SIMD-groups read the same line: one unique line, but eight instructions that each touched one
    c = run(lib, "broadcast").counters["buffers"]["0"]
    assert c["lines_read"] == 1 and c["simd_lines"] == 8


def test_the_read_span_is_the_address_range_of_the_lines_read(lib):
    # unit_stride: 256 threads read 1 KB from the start of the buffer, 8 lines, a span of 8 lines
    c = run(lib, "unit_stride").counters["buffers"]["0"]
    assert c["span_lines_read"] == c["lines_read"] == 8
    # stride32: one line per lane, 256 lines with no gaps; a span is never below the distinct lines
    c = run(lib, "stride32").counters["buffers"]["0"]
    assert c["span_lines_read"] == c["lines_read"] == 256
    # stride2 reads every line of its 2 KB range; broadcast reads one line, a span of 1
    assert run(lib, "broadcast").counters["buffers"]["0"]["span_lines_read"] == 1
    # a buffer that is only written has no read span
    c = run(lib, "unit_stride").counters["buffers"]["1"]
    assert c["span_lines_read"] == 0 and c["lines_written"] == 8


def test_the_counters_need_the_lines_check(lib):
    r = run(lib, "unit_stride", checks="bounds")
    assert "buffers" not in r.counters and "tg_simd_accesses" not in r.counters


def test_same_counters_with_several_workers_and_with_the_ops_build(lib, ops_lib):
    a = run(lib, "stride2", n=4096).counters["buffers"]
    b = run(ops_lib, "stride2", n=4096).counters["buffers"]
    c = lib.dispatch("stride2", threads=(4096, 1, 1), threadgroup=(256, 1, 1), buffers={0: data(), 1: host.Buffer.zeros(1 << 20)},
                     checks="lines", workers=4).counters["buffers"]
    assert a == b == c and a["0"]["simd_accesses"] == 128 and a["0"]["simd_lines"] == 256


def test_a_full_table_is_folded_and_counted(lib, tmp_path):
    src = tmp_path / "big.metal"
    src.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void many(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint i = 0; i < 300000; i++) s += a[(gid + i * 32) & 65535];
    o[gid] = s;
}
""")
    big = host.Library(build.compile(src, flavour="checked").path)
    r = big.dispatch("many", threads=(32, 1, 1), threadgroup=(32, 1, 1), buffers={0: data(), 1: host.Buffer.zeros(1024)}, checks="lines")
    k = r.counters
    assert k["simd_table_overflows"] >= 1                      # more than 262144 live instructions in one SIMD-group
    assert k["buffers"]["0"]["simd_accesses"] >= 300000        # an instruction split by the fold counts once per part
    assert run(lib, "unit_stride").counters["simd_table_overflows"] == 0      # an ordinary kernel never overflows


# threadgroup memory: tg_* kernels write t[tid] then read t[EXPR]; 8 SIMD-groups, so 16 instructions
TG = [
    ("tg_unit", 0),         # lane i reads word i: 32 banks, one word each
    ("tg_two_way", 8),      # words 0,2,..,62: 16 banks, two distinct words per bank: +1 per read instruction
    ("tg_32_way", 248),     # words 0,32,..,992: one bank, 32 distinct words: +31 per read instruction
    ("tg_broadcast", 0),    # one word read by every lane: no conflict
]


@pytest.mark.parametrize("kernel,conflicts", TG)
def test_threadgroup_bank_conflicts(lib, kernel, conflicts):
    k = run(lib, kernel, bufs={0: host.Buffer.zeros(4096)}).counters
    assert k["tg_simd_accesses"] == 16 and k["tg_bank_conflicts"] == conflicts


# ----------------------------------------------------------------------------- operation counts

def calib_run(library, kernel, n, k=0, cols=0, t=1, es=4):
    p = np.array([(n, n, k, cols, 0.999, 0.001, 0, 0)], dtype=P)[0]
    w = host.Buffer.zeros(max(n * cols * es, 64))
    x = host.Buffer.zeros(max(t * cols * es, 64))
    out = host.Buffer.zeros(max(n * t * 4, 64))
    bufs = {0: p, 1: w, 2: x, 3: out} if cols else {0: p, 1: out}
    return library.dispatch(kernel, threads=(n, 1, 1), threadgroup=(64, 1, 1), buffers=bufs, checks="lines")


def analytic_of(kernel, n, k=0, cols=0):
    job = {"kernel": kernel, "dispatch": {"mode": "threadgroups", "grid": [n // 64, 1, 1], "threadgroup": [64, 1, 1]},
           "buffers": {"0": {"inline": [["u32", n], ["u32", n], ["u32", k], ["u32", cols]]}}}
    return tc.analytic(job)[1]


def test_alu_f32_counts_one_fma_per_iteration(calib_ops):
    n = 64
    r = calib_run(calib_ops, "alu_f32", n, k=4096)
    o = r.counters["ops"]
    assert o["fma"] == n * 4096                                   # exactly 4096 per thread
    assert o["per_thread"]["fma"] == 4096.0
    assert o["fp32"] == pytest.approx(analytic_of("alu_f32", n, 4096)["fp32"], rel=1e-3)
    assert o["fp16"] == 0 and o["transcendental"] == 0 and o["stores"] == n
    assert o["int"] == pytest.approx(analytic_of("alu_f32", n, 4096)["int"], rel=1e-3)   # counter add + compare per iteration
    # conditional branches: the loop latch 4096 times, the guard that skips an empty loop, the early-return test
    assert o["branches"] == n * 4098 and o["per_thread_max"]["branches"] == 4098


def test_alu_f16_counts_half_ops_not_float_plus_conversions(calib_ops):
    # the x86 build promotes half arithmetic to float; the counter attributes it back to fp16
    n = 64
    o = calib_run(calib_ops, "alu_f16", n, k=4096).counters["ops"]
    assert o["fma"] == n * 4096
    assert o["fp16"] == pytest.approx(analytic_of("alu_f16", n, 4096)["fp16"], rel=1e-3)
    assert o["fp32"] == 0 and o["conv"] <= 5 * n               # setup conversions only, none per iteration


def test_alu_u32_has_no_float_ops_and_four_int_ops_per_iteration(calib_ops):
    n = 64
    o = calib_run(calib_ops, "alu_u32", n, k=4096).counters["ops"]
    assert o["fp32"] == o["fp16"] == o["fma"] == o["conv"] == 0
    assert 4 * 4096 * n <= o["int"] <= 4 * 4096 * n * 1.01      # mul, add, counter, compare


MATVEC = [("matvec_f32_1", 1, 4), ("matvec_f32_4", 4, 4), ("matvec_f16_2", 2, 2), ("matvec_f16_8", 8, 2)]


@pytest.mark.parametrize("kernel,t,es", MATVEC)
def test_matvec_float_counts_equal_the_analytic_ones(calib_ops, kernel, t, es):
    n, cols = 128, 256
    o = calib_run(calib_ops, kernel, n, cols=cols, t=t, es=es).counters["ops"]
    a = analytic_of(kernel, n, cols=cols)
    assert o["fp32"] == a["fp32"] == n * cols * t and o["fma"] == o["fp32"]
    assert o["conv"] == a.get("conv", 0)
    assert o["fp16"] == 0
    # the hand count and the optimised IR disagree on loop and address arithmetic only
    assert 0.8 * a["int"] <= o["int"] <= 2.0 * a["int"]


def test_per_thread_average_divides_by_the_dispatched_threads(calib_ops):
    # 100 threads dispatched, 64 rows active: the others return at once and still count in the divisor
    n = 64
    p = np.array([(n, n, 0, 128, 1.0, 1.0, 0, 0)], dtype=P)[0]
    bufs = {0: p, 1: host.Buffer.zeros(n * 128 * 4), 2: host.Buffer.zeros(1024), 3: host.Buffer.zeros(1024)}
    r = calib_ops.dispatch("matvec_f32_1", threads=(100, 1, 1), threadgroup=(100, 1, 1), buffers=bufs, checks="lines")
    o = r.counters["ops"]
    assert r.counters["threads"] == 100
    assert o["fma"] == 64 * 128 and o["per_thread"]["fma"] == pytest.approx(64 * 128 / 100)


CLASSES = opcount.CLASSES


def alu_f32_run(library, dispatched, n, k=4096):
    """alu_f32 with `dispatched` threads in one group, of which the first `n` (p.n) do the loop and the rest return at once."""
    p = np.array([(n, n, k, 0, 0.999, 0.001, 0, 0)], dtype=P)[0]
    return library.dispatch("alu_f32", threads=(dispatched, 1, 1), threadgroup=(dispatched, 1, 1),
                            buffers={0: p, 1: host.Buffer.zeros(max(dispatched * 4, 64))}, checks="lines")


def test_per_thread_max_is_the_work_of_one_working_thread_when_half_the_threads_return_at_once(calib_ops):
    # the shape of sweep_alu_f32_t05: 64 threads dispatched, p.n = 32 of them loop 4096 times, 32 return at the bound check
    half = alu_f32_run(calib_ops, 64, 32).counters
    one = alu_f32_run(calib_ops, 1, 1).counters["ops"]          # a dispatch of exactly one working thread
    full = alu_f32_run(calib_ops, 64, 64).counters["ops"]
    o = half["ops"]
    assert half["threads"] == 64
    assert o["per_thread_max"]["fma"] == 4096                    # by hand: one fused multiply-add per iteration
    assert o["per_thread_max"] == {c: one[c] for c in CLASSES}   # every class: what a lone working thread executes
    assert full["per_thread_max"] == o["per_thread_max"]         # and a full grid shows the same busiest thread
    # the average over the dispatched threads is what the idle half pulled down
    assert o["per_thread"]["fma"] == 2048.0 and o["fma"] == 32 * 4096
    assert o["per_thread"]["int"] < 0.55 * o["per_thread_max"]["int"]
    assert full["per_thread"]["int"] > 0.99 * full["per_thread_max"]["int"]


def test_per_thread_max_keeps_each_threads_count_across_a_barrier(ops_lib):
    # thread i does i fused multiply-adds, waits at a barrier (the fiber is switched out), then does i more
    o = ops_lib.dispatch("ramp_barrier", threads=(64, 1, 1), threadgroup=(64, 1, 1),
                         buffers={0: host.Buffer.zeros(4096)}, checks="lines").counters["ops"]
    assert o["fma"] == 2 * sum(range(64))                        # 4032 over the group
    assert o["per_thread_max"]["fma"] == 2 * 63                  # the last thread: 126, none of the others' work
    assert o["per_thread_max"]["fp32"] == 2 * 63


def test_a_collectives_own_arithmetic_belongs_to_no_thread(ops_lib):
    n = 100
    bufs = {0: data(), 1: host.Buffer.zeros(4096), 2: np.uint32(n)}
    r = run(ops_lib, "sum_then_fmas", bufs=bufs)
    o = r.counters["ops"]
    assert r.counters["simd_collectives"] == 8
    assert o["fma"] == 256 * n and o["fp32"] > o["fma"]          # the sum's adds are in the totals ...
    assert o["per_thread_max"]["fma"] == n and o["per_thread_max"]["fp32"] == n   # ... and in no thread's count


def test_per_thread_max_resets_between_dispatches(calib_ops):
    big = alu_f32_run(calib_ops, 64, 64).counters["ops"]["per_thread_max"]["fma"]
    small = alu_f32_run(calib_ops, 64, 64, k=16).counters["ops"]["per_thread_max"]["fma"]
    assert big == 4096 and small == 16


def test_a_module_without_the_accumulator_reports_no_per_thread_max():
    class R:
        counters = {"threads": 4}
    r = R()
    host._attach_ops(r, ([{"function": "f", **{c: 1 for c in CLASSES}}], [3], None))
    assert r.counters["ops"]["fp32"] == 3 and "per_thread_max" not in r.counters["ops"]
    assert r.counters["ops"]["per_thread"]["fp32"] == 0.75


def test_transcendentals_count_by_call(ops_lib):
    o = run(ops_lib, "trans").counters["ops"]
    assert o["transcendental"] == 5 * 256                        # exp, log, sin, sqrt, pow
    assert o["stores"] == 256


def test_vector_ops_count_lanes(ops_lib):
    bufs = {0: host.Buffer.zeros(256 * 16), 1: host.Buffer.zeros(256 * 16), 2: host.Buffer.zeros(256 * 16)}
    o = run(ops_lib, "vec4", bufs=bufs).counters["ops"]
    assert o["fp32"] == 4 * 256 and o["stores"] == 256          # one float4 add is 4 lanes, one store instruction


def test_fma_calls_and_half_chains(ops_lib):
    n = 100
    o = run(ops_lib, "fmas", bufs={0: data(), 1: host.Buffer.zeros(4096), 2: np.uint32(n)}).counters["ops"]
    assert o["fma"] == 256 * n and o["fp32"] == 256 * n
    h = run(ops_lib, "halfs", bufs={0: host.Buffer.from_numpy(np.ones(256, dtype=np.float16)), 1: host.Buffer.zeros(512),
                                    2: np.uint32(n)}).counters["ops"]
    assert h["fp16"] == 256 * n and h["fma"] == 256 * n and h["fp32"] == 0 and h["conv"] == 0   # y*x + c, one rounding


def test_counters_reset_between_dispatches_and_use_one_worker(ops_lib):
    a = run(ops_lib, "trans").counters["ops"]
    b = run(ops_lib, "trans").counters["ops"]
    assert a == b


def test_a_plain_build_has_no_ops_and_a_different_cache_key():
    plain = build.compile(MSL, flavour="checked")
    instr = build.compile(MSL, flavour="checked", ops=True)
    assert plain.path != instr.path and not plain.ops and instr.ops
    assert "ops" not in run(host.Library(plain.path), "unit_stride").counters      # no counters, so no per_thread_max either
    table = json.loads(instr.path.with_name("ops.json").read_text())
    assert table["classes"] == list(opcount.CLASSES) and len(table["table"]) > 10


# ----------------------------------------------------------------------------- the IR pass itself

LL = """\
define float @f(float %a, float %b, <4 x float> %v, ptr %p) {
entry:
  %m = fmul contract float %a, %b
  %s = fadd contract float %m, %a
  %w = fadd <4 x float> %v, %v
  %e = call float @llvm.exp.f32(float %s)
  %h = call float @expf(float %s)
  %i = add i32 1, 2
  %c = icmp eq i32 %i, 3
  %g = getelementptr float, ptr %p, i32 %i
  %l = load float, ptr %g, align 4
  store float %l, ptr %p, align 4
  %x = fpext half undef to float
  br label %next
next:
  %q = phi float [ %s, %entry ]
  %y = fmul float %q, %q
  ret float %y
}
"""


def test_the_pass_counts_a_known_function_and_inserts_counters_after_phis():
    r = opcount.instrument(LL)
    t = r.table
    assert len(t) == 2
    assert {k: v for k, v in t[0].items() if k != "function" and v} == {
        "fp32": 1 + 4, "fma": 1, "transcendental": 2, "int": 3, "loads": 1, "stores": 1, "conv": 1}
    assert {k: v for k, v in t[1].items() if k != "function" and v} == {"fp32": 1}
    lines = r.ll.split("\n")
    phi = next(i for i, ln in enumerate(lines) if "%q = phi" in ln)
    assert "__oc.p1" in lines[phi + 1] and "@__msl_ops_cnt" in lines[phi + 1]      # after the phi, before the first real instruction
    assert opcount.totals(t, [10, 3])["fp32"] == 10 * 5 + 3


def test_conditional_branches_count_and_unconditional_ones_do_not():
    assert opcount.classify("br i1 %c, label %a, label %b") == {"branches": 1}
    assert opcount.classify("switch i32 %x, label %d [ i32 0, label %a ]") == {"branches": 1}
    assert opcount.classify("br label %a") == {}


def test_the_pass_leaves_a_fused_pair_that_has_another_user_alone():
    ll = LL.replace("%w = fadd <4 x float> %v, %v", "%w = fadd float %m, %m")
    t = opcount.instrument(ll).table[0]
    assert t["fma"] == 0 and t["fp32"] == 3          # mul, add, add: the multiply has two users, so no fusion
