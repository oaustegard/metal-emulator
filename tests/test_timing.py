"""WP-F: the timing model (metalemu.timing) and its calibration against metal-calib (metalemu.timing_calib).

What these tests pin:
  * the model's structure: more traffic, more threadgroups, more ops or more barriers never make a kernel
    faster; no prediction is below the dispatch cost; a missing counter makes a lower bound, never a zero;
  * the stored constants are what `python3 -m metalemu.timing fit` produces from the metal-calib runs;
  * the errors stated in validation/README.md: in-sample, held-out (a third of the cases, chosen by a rule
    fixed before fitting), and leave-one-family-out, which is the honest test of the known matvec gap.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "validation"))
from metalemu import timing as T  # noqa: E402
from metalemu import timing_calib as tc  # noqa: E402

README = REPO / "validation" / "README.md"
LINE = T.LINE


@pytest.fixture(scope="module")
def consts():
    return T.Constants.load()


@pytest.fixture(scope="module")
def cases():
    return tc.load_cases()


@pytest.fixture(scope="module")
def rows(consts):
    # the stored constants are fitted to the emulator-measured counters (validation/data/calib-counters)
    return tc.evaluate(tc.load_cases(counters_dir=tc.CALIB_COUNTERS), consts)


def counters(threads=1024, groups=16, lines_read=0, lines_written=0, barriers=0, collectives=0, atomics=0, tg=(0, 0), **extra):
    n_sg = groups * max(1, threads // groups // 32)
    return {"threads": threads, "threadgroups": groups, "simdgroups": n_sg, "barriers": barriers, "simd_collectives": collectives,
            "atomics": atomics, "tg_bytes": {"read": tg[0], "write": tg[1]}, "tg_alloc": 0,
            "buffers": {"1": {"read": 128 * lines_read, "write": 128 * lines_written, "lines_read": lines_read,
                              "lines_written": lines_written, **extra}}}


# ----------------------------------------------------------------------------- constants

def test_every_constant_has_a_status_and_a_provenance(consts):
    for name, e in consts.entries.items():
        assert e["status"] in ("fitted", "derived", "prior"), name
        assert len(e["provenance"]) > 20, name
        assert e["value"] > 0 and np.isfinite(e["value"]), name
        assert "unit" in e and "role" in e
    # nothing the calib data cannot fix may claim to be fitted
    never_moved = {"c_fp16", "c_trans", "tg_bw_gbs", "barrier_latency_ns", "tg_concurrency",
                   "collective_latency_ns", "simd_concurrency", "atomic_ns"}
    assert "miss_trips" not in consts.entries
    for n in never_moved:
        assert consts.status(n) == "prior", n
    for n in ("chain_us", "chain_rate_gops", "latency_ns"):     # removed: read-after-write costs nothing warm; loops have their own terms
        assert n not in consts.entries, n
    # fitted on the Mac runs, which the provenance names by results directory
    for n in ("t_dispatch_us", "bw_dram_gbs", "t_iter_ns", "t_step_ns", "t_loop_ns", "tg_launch_ns", "peak_rate_gops", "branch_rate_gops",
              "drain_frac", "c_conv", "l1_ns", "mem_latency_us", "l2_cap_mb", "slc_latency_us", "slc_cap_mb", "dram_latency_us",
              "tlb_reach_mb", "tlb_latency_us"):
        assert consts.status(n) == "fitted", n
        for r in tc.DEFAULT_RUNS:
            assert tc._run_label(r) in consts.entries[n]["provenance"], (n, r)
        assert "results.json" not in consts.entries[n]["provenance"], n


def test_the_model_reads_exactly_the_constants_the_file_has(consts):
    src = (REPO / "metalemu" / "timing.py").read_text()
    used = set(re.findall(r'c\["(\w+)"\]', src)) | set(re.findall(r'is_prior\("(\w+)"\)', src))
    used |= set(re.findall(r'prior_ok\("\w+",\s*((?:"\w+",?\s*)+)', src) and
                re.findall(r'"(\w+)"', " ".join(re.findall(r'prior_ok\("\w+",\s*((?:"\w+",?\s*)+)', src))))
    used -= {"dram", "alu", "tg_memory", "barriers", "collectives", "atomics", "constants"}   # term names and a JSON key, not constants
    assert used == set(consts.entries), (used ^ set(consts.entries))


def test_stored_constants_are_what_the_fit_produces():
    cases = tc.load_cases(counters_dir=tc.CALIB_COUNTERS)
    fitted, moved = tc.fit(cases, tc.initial_constants())
    stored = T.Constants.load()
    assert moved and set(moved) <= set(tc.FREE)
    for n in tc.FREE:
        if n in moved:
            assert fitted[n] == pytest.approx(stored[n], rel=2e-3), n
            assert stored.status(n) == "fitted"
        else:
            assert stored.status(n) == "prior" and stored[n] == pytest.approx(tc.initial_constants()[n]), n


# ----------------------------------------------------------------------------- structure

def test_bandwidth_curve_falls_from_cache_to_dram(consts):
    sizes = np.geomspace(1e5, 1e10, 60)
    bw = [T.bandwidth_gbs(s, consts) for s in sizes]
    assert all(a >= b - 1e-9 for a, b in zip(bw, bw[1:]))
    assert consts["bw_dram_gbs"] < bw[0] <= consts["bw_cache_gbs"]
    assert bw[-1] == pytest.approx(consts["bw_dram_gbs"], rel=1e-3)
    assert 500 < T.bandwidth_gbs(256 * 2**20, consts) < 600            # metal-calib: 534 to 560 GB/s past 64 MB


def test_nothing_is_faster_than_the_dispatch_cost(consts):
    for c in (counters(1, 1), counters(32, 1, 1, 1), counters(1024, 4, 0, 0), counters(10**6, 10**4, 10**5, 10**5)):
        p = T.predict(c, {"int": 1}, consts)
        assert p.total_us >= consts["t_dispatch_us"]
    p = T.predict(counters(1, 1, 1, 1), {"int": 6, "fp32": 1}, consts)
    assert p.total_us == pytest.approx(0.9, abs=0.25)                   # the warm one-thread dispatches of sweep4 measured 0.78 to 1.02 us
    assert p.breakdown["dispatch"] == consts["t_dispatch_us"]


def test_monotone_in_every_counter(consts):
    rng = np.random.default_rng(7)
    for _ in range(200):
        threads = int(rng.integers(32, 4_000_000))
        groups = int(rng.integers(1, max(2, threads // 32)))
        lr, lw = int(rng.integers(0, 10**6)), int(rng.integers(0, 10**6))
        ops = {"fp32": int(rng.integers(0, 10**9)), "int": int(rng.integers(0, 10**9)), "ilp": int(rng.integers(1, 6))}
        base = counters(threads, groups, lr, lw, int(rng.integers(0, 1000)), int(rng.integers(0, 1000)), int(rng.integers(0, 1000)),
                        (int(rng.integers(0, 10**6)), int(rng.integers(0, 10**6))))
        t0 = T.predict(base, ops, consts).total_us
        grown = []
        c = copy.deepcopy(base); c["buffers"]["1"]["lines_read"] += int(rng.integers(1, 10**5)); grown.append(("lines", c, ops))
        c = copy.deepcopy(base); c["threadgroups"] += int(rng.integers(1, 10**5)); grown.append(("threadgroups", c, ops))
        c = copy.deepcopy(base); c["barriers"] += int(rng.integers(1, 10**4)); grown.append(("barriers", c, ops))
        c = copy.deepcopy(base); c["simd_collectives"] += int(rng.integers(1, 10**4)); grown.append(("collectives", c, ops))
        c = copy.deepcopy(base); c["atomics"] += int(rng.integers(1, 10**4)); grown.append(("atomics", c, ops))
        c = copy.deepcopy(base); c["tg_bytes"]["read"] += int(rng.integers(1, 10**7)); grown.append(("tg bytes", c, ops))
        grown.append(("fp32 ops", base, {**ops, "fp32": ops["fp32"] + int(rng.integers(1, 10**9))}))
        grown.append(("int ops", base, {**ops, "int": ops["int"] + int(rng.integers(1, 10**9))}))
        for what, c, o in grown:
            assert T.predict(c, o, consts).total_us >= t0 - 1e-9, what
        # more independent chains per thread never slows the ALU term; a serial floor never rises with more threads
        assert T.predict(base, {**ops, "ilp": ops["ilp"] + 3}, consts).total_us <= t0 + 1e-9


def test_the_cache_makes_small_working_sets_cheaper_per_byte(consts):
    small = T.predict(counters(10**6, 16384, 32768, 32768), None, consts)
    big = T.predict(counters(10**6, 16384, 32768 * 64, 32768 * 64), None, consts)
    assert small.breakdown["dram"] / (2 * 32768) < big.breakdown["dram"] / (2 * 32768 * 64)


def test_launch_limit_binds_when_there_are_many_tiny_groups(consts):
    p = T.predict(counters(2 * 10**7, 5 * 10**5, 10**5, 10**5), {"int": 10**7}, consts)
    assert p.binding == "launch"
    assert p.breakdown["launch"] == pytest.approx(5 * 10**5 * consts["tg_launch_ns"] * 1e-3)
    assert p.total_us == pytest.approx(consts["t_dispatch_us"] + p.breakdown["launch"])


def test_a_serial_floor_for_grids_too_small_to_fill_the_gpu(consts):
    ops = {"fp32": 10**6, "ilp": 1}
    one = T.predict(counters(1, 1), ops, consts)
    wide = T.predict(counters(10**6, 10**3), ops, consts)
    assert one.breakdown["alu"] == pytest.approx(10**6 * consts["t_step_ns"] * 1e-3)   # one thread, no loop: steps x t_step
    assert wide.breakdown["alu"] < one.breakdown["alu"]
    assert one.total_us > wide.total_us


def test_a_thread_that_walks_many_lines_waits_for_each(consts):
    ops = {"fp32": 8192 * 100, "ilp": 1}
    few = T.predict(counters(8192, 128, 8192, 0), ops, consts)         # one line per thread: only the floor's first line
    many = T.predict(counters(8192, 128, 8192 * 100, 0), ops, consts)  # 100 lines per thread
    wait = (100 - 1) * T.miss_latency_us(LINE * 8192 * 100, consts)      # no span counter: the span is the lines read
    assert many.breakdown["alu"] - few.breakdown["alu"] == pytest.approx(wait, rel=0.05)
    assert many.total_us > few.total_us + wait
    # the span counter, not the line count, sets the latency of a wait: the same lines scattered over a big buffer wait longer
    near = T.predict(counters(8192, 128, 8192 * 100, 0, span_lines_read=8192 * 100), ops, consts)
    far = T.predict(counters(8192, 128, 8192 * 100, 0, span_lines_read=2**24), ops, consts)
    assert far.breakdown["alu"] - few.breakdown["alu"] == pytest.approx((100 - 1) * T.miss_latency_us(LINE * 2**24, consts), rel=0.05)
    assert far.total_us > near.total_us


def test_miss_latency_rises_with_the_working_set_through_the_cache_levels(consts):
    mb = 2**20
    sizes = [2**k * 1024 for k in range(4, 22)]                       # 16 KB .. 2 GB
    lat = [T.miss_latency_us(s, consts) for s in sizes]
    assert all(b >= a - 1e-12 for a, b in zip(lat, lat[1:]))          # never falls as the working set grows
    assert lat[0] == pytest.approx(consts["mem_latency_us"], rel=0.1)          # the L1/L2-resident floor
    assert T.miss_latency_us(1e12, consts) == pytest.approx(consts["dram_latency_us"] + consts["tlb_latency_us"], rel=0.01)
    assert T.miss_latency_us(consts["slc_cap_mb"] * mb, consts) > T.miss_latency_us(consts["l2_cap_mb"] * mb / 4, consts)
    # the two levels and the TLB term are separable: below the reach the DRAM latency is the whole wait
    assert T.miss_latency_us(consts["tlb_reach_mb"] * mb / 16, consts) < consts["dram_latency_us"] + 0.2 * consts["tlb_latency_us"]


def test_a_thread_waits_for_its_l1_loads_once_per_group_in_flight(consts):
    base = {"int": 1000, "ilp": 1, "loads": 1000}
    one = T.predict(counters(1, 1, 1, 0), base, consts)                       # one thread: nothing to hide the waits
    four = T.predict(counters(1, 1, 1, 0), {**base, "lilp": 4}, consts)       # four loads in flight together: a quarter of the waits
    none = T.predict(counters(1, 1, 1, 0), {"int": 1000, "ilp": 1, "loads": 0}, consts)
    assert one.breakdown["alu"] - none.breakdown["alu"] == pytest.approx(1000 * consts["l1_ns"] * 1e-3)
    assert one.breakdown["alu"] - none.breakdown["alu"] == pytest.approx(4 * (four.breakdown["alu"] - none.breakdown["alu"]))
    unknown = T.predict(counters(1, 1, 1, 0), {"int": 1000, "ilp": 1}, consts)  # no load count: the wait is omitted, so a lower bound
    assert unknown.lower_bound and unknown.breakdown["alu"] == pytest.approx(none.breakdown["alu"])
    assert not one.lower_bound or one.assumptions


def test_a_half_float_conversion_is_not_a_dependent_step(consts):
    with_conv = T.predict(counters(1, 1, 1, 0), {"int": 1000, "conv": 5000, "ilp": 1, "loads": 0}, consts)
    without = T.predict(counters(1, 1, 1, 0), {"int": 1000, "ilp": 1, "loads": 0}, consts)
    assert with_conv.breakdown["alu"] == pytest.approx(without.breakdown["alu"])     # one thread: serial binds, and conversions add no steps


def test_a_dispatch_that_loads_what_the_last_one_stored_costs_no_more(consts):
    # sweep4: once the GPU clock is up, rmw_1k (d[i] += a) measures 0.877 us and copy_1k 0.866 us; the model has no chain term
    in_place = counters(1, 1, 1, 1)
    in_place["buffers"]["1"]["read"] = in_place["buffers"]["1"]["write"] = 4
    apart = copy.deepcopy(in_place)
    apart["buffers"]["2"] = {"read": 0, "write": 4, "lines_read": 0, "lines_written": 1}
    apart["buffers"]["1"].update(write=0, lines_written=0)
    a, b = T.predict(in_place, {"int": 6}, consts), T.predict(apart, {"int": 6}, consts)
    assert "chain" not in a.breakdown and a.total_us == pytest.approx(b.total_us)


def _loop(threads, iters, chain, chains=1, groups=None):
    """Totals and busiest-thread counts of a dependency-chain loop like sweep4's depN kernels: `chain` dependent fp32 ops per
    chain and iteration, plus the counter and compare; ilp as metalemu.timing_calib.HAND sets it."""
    one = {"fp32": iters * chain * chains, "fp16": 0, "int": 2 * iters, "transcendental": 0, "loads": 8, "branches": iters + 2}
    tot = {k: v * threads for k, v in one.items()}
    return counters(threads, groups or max(1, threads // 64)), {**tot, "ilp": (chain * chains + 2) / chain, "per_thread_max": one}


def test_a_loop_iteration_costs_at_least_its_control(consts):
    # few threads: up to some chain length the iteration costs t_iter whatever the chain, then t_step per dependent step
    t = {n: T.predict(*_loop(1024, 4096, n), consts).breakdown["alu"] for n in (1, 2, 4, 8, 16, 32)}
    floor = 4098 * consts["t_iter_ns"] * 1e-3
    assert t[1] == pytest.approx(floor, rel=0.05)
    slope = (t[32] - t[16]) / (16 * 4096) * 1e3
    assert slope == pytest.approx(consts["t_step_ns"], rel=0.02)
    assert all(b >= a - 1e-9 for a, b in zip(t.values(), list(t.values())[1:]))


def test_a_full_gpu_is_bound_by_throughput_plus_a_drain(consts):
    k, o = _loop(2**18, 4096, 32)
    p = T.predict(k, o, consts)
    serial = T.predict(*_loop(1024, 4096, 32), consts).breakdown["alu"]
    tp = (o["fp32"] + consts["c_int"] * o["int"]) / (consts["peak_rate_gops"] * 1e3)
    assert tp > serial
    assert p.breakdown["alu"] == pytest.approx(tp + consts["drain_frac"] * serial, rel=0.01)
    # a loop with one step per iteration is bound by the rate the GPU retires iterations
    k1, o1 = _loop(2**20, 4096, 1)
    assert T.predict(k1, o1, consts).breakdown["alu"] >= o1["branches"] / (consts["branch_rate_gops"] * 1e3)
    # a grid far from full: the serial time alone, no drain
    k2, o2 = _loop(64, 4096, 8)
    assert T.predict(k2, o2, consts).breakdown["alu"] == pytest.approx(T.predict(*_loop(1024, 4096, 8), consts).breakdown["alu"], rel=1e-3)


# ----------------------------------------------------------------------------- missing data

def test_missing_op_counts_give_a_lower_bound_with_alu_none(consts):
    p = T.predict(counters(1024, 4, 100, 100), None, consts)
    assert p.breakdown["alu"] is None and p.lower_bound
    assert any("no op counts" in a for a in p.assumptions)
    q = T.predict(counters(1024, 4, 100, 100), {"fp32": 10**6}, consts)
    assert q.breakdown["alu"] > 0 and q.total_us >= p.total_us
    assert any("ilp not given" in a for a in q.assumptions)


def test_what_the_emulator_reports_today_is_accepted_and_flagged(consts):
    # a real report of metalemu's dispatch (copy_f32 over 4 MB) before the detectors fill in per-buffer counters
    k = {"threads": 1048576, "threadgroups": 16384, "simdgroups": 32768, "barriers": 0, "simdgroup_barriers": 0,
         "simd_collectives": 0, "group_collectives": 0, "atomics": 0, "tg_alloc": 0, "yields": 0}
    p = T.predict({"kernel": "copy_f32", "ok": True, "counters": k}, None, consts)
    assert p.lower_bound and p.breakdown["dram"] is None and p.breakdown["tg_memory"] is None
    assert p.total_us >= consts["t_dispatch_us"] + k["threadgroups"] * consts["tg_launch_ns"] * 1e-3 - 1e-9
    assert any("buffers missing" in a for a in p.assumptions)


def test_zero_is_not_a_stand_in_for_unknown(consts):
    k = counters(1024, 4, 100, 100)
    del k["barriers"]
    p = T.predict(k, None, consts)
    assert p.breakdown["barriers"] is None and p.lower_bound
    k["barriers"] = 0
    assert T.predict(k, None, consts).breakdown["barriers"] == 0.0


def test_placeholder_constants_are_named_and_can_be_refused(consts):
    c = counters(1024, 4, 100, 100, barriers=400, collectives=100, atomics=50, tg=(10**6, 10**6))
    p = T.predict(c, {"fp32": 1000}, consts)
    assert p.breakdown["barriers"] > 0 and p.breakdown["tg_memory"] > 0
    big = counters(2048, 4, 100, 100, barriers=10**6, tg=(10**9, 10**9))
    q = T.predict(big, {"fp32": 1000}, consts)
    assert set(q.prior_terms) >= {"barriers", "tg_memory"} and any("unmeasured" in a for a in q.assumptions)
    r = T.predict(big, {"fp32": 1000}, consts, use_priors=False)
    assert r.breakdown["barriers"] is None and r.breakdown["tg_memory"] is None and r.lower_bound
    assert r.breakdown["dram"] is not None


def test_bad_input_raises_instead_of_guessing(consts):
    with pytest.raises(ValueError, match="threads is required"):
        T.predict({"threadgroups": 1}, None, consts)
    with pytest.raises(ValueError, match=">= 0"):
        T.predict({**counters(), "barriers": -1}, None, consts)
    with pytest.raises(ValueError, match="unknown op-count key"):
        T.predict(counters(), {"fp64": 1}, consts)
    with pytest.raises(ValueError, match="ilp"):
        T.predict(counters(), {"fp32": 1, "ilp": 0}, consts)
    with pytest.raises(ValueError, match="lines_read"):
        T.predict({"threads": 1, "threadgroups": 1, "buffers": {"0": {"read": 1}}}, None, consts)


# ----------------------------------------------------------------------------- the calib cases

def test_case_set_and_holdout_rule(cases):
    # 76 calib and sweep cases (calib_tiny was only measured cold), 8 sweep2 cases, the 6 sweep4 dispatch jobs and the
    # 4 sweep6 chase and reread jobs that analytic() covers
    assert len(cases) == 94
    held = [c for c in cases if c.holdout]
    assert len(held) == 30 and len(held) / len(cases) >= 0.3
    fams: dict = {}
    for c in cases:
        fams.setdefault(c.family, []).append(c)
    for fam, cs in fams.items():
        assert [c.rank for c in cs] == list(range(len(cs)))
        assert [c.order for c in cs] == sorted(c.order for c in cs), fam
        # the rule, stated in HOLDOUT_RULE; the sweep2 cases are all in-sample (each one fixes a constant)
        assert [c.holdout for c in cs] == [i % 3 == 1 and not fam.startswith("sweep2") for i in range(len(cs))], fam
        assert not cs[0].holdout
    assert "calib_tiny" not in {c.name for c in cases} and "dispatch" not in fams
    assert {c.name for c in cases if c.family == "sweep2_dispatch"} == {"sweep2_tiny_store", "sweep2_tiny_copy"}
    assert all(c.counters_source == "analytic" for c in cases)
    assert next(c for c in cases if c.name == "calib_tg_copy_f32_wg32").holdout is False


def test_analytic_counters_follow_the_kernels(cases):
    by = {c.name: c for c in cases}
    cp = by["calib_copy_f32_64mb"].counters
    n = 16 * 2**20
    assert cp["threads"] == n and cp["threadgroups"] == n // 64 and cp["simdgroups"] == n // 32
    assert cp["buffers"]["1"]["lines_read"] == n * 4 // 128 and cp["buffers"]["2"]["lines_written"] == n * 4 // 128
    assert cp["buffers"]["1"]["simd_lines"] == cp["buffers"]["1"]["simd_accesses"]            # coalesced
    mv = by["calib_matvec_f32_3"].counters
    assert mv["buffers"]["1"]["lines_read"] == 8192 * 4096 * 4 // 128
    assert mv["buffers"]["1"]["simd_lines"] == 32 * mv["buffers"]["1"]["simd_accesses"]        # one row per lane: 32 lines per load
    assert mv["buffers"]["2"]["lines_read"] == 3 * 4096 * 4 // 128 and mv["buffers"]["2"]["simd_lines"] == mv["buffers"]["2"]["simd_accesses"]
    assert by["calib_matvec_f32_3"].ops["fp32"] == 8192 * 4096 * 3 and by["calib_matvec_f32_3"].ops["ilp"] == 9
    assert by["calib_matvec_f16_2"].ops["conv"] == 8192 * 4096 * 3
    alu = by["calib_alu_u32"].ops
    assert alu["int"] == 2**22 * (2 + 3 * 4096) and "fp32" not in alu
    for c in cases:
        assert T.predict(c.counters, c.ops, T.Constants.load()).total_us > 0


def test_measured_times_are_the_mean_of_the_two_mac_runs(cases):
    by = {c.name: c for c in cases}
    assert len(by["calib_matvec_f32_1"].measured) == 2
    tri = by["calib_triad_f32_256mb"]                                               # the case the two runs disagree on most (37%)
    assert len(tri.measured) == 2 and tri.meas == pytest.approx(sum(tri.measured) / 2)
    assert "calib_tiny" not in by                                                    # measured cold in both runs: no case
    assert by["calib_alu_f32"].meas == pytest.approx(11463, abs=20)


def test_new_format_results_are_read_like_the_old(cases, tmp_path):
    # a metal_run results.json for the tiny job: gpu_us.median is what the fit takes
    import gen_jobs as gj
    job = next(j for _, j in gj.collect_jobs(REPO / "validation" / "jobs" / "calib") if j["name"] == "calib_tiny")
    doc = {"format": gj.FORMAT_RESULTS, "jobs": {"calib_tiny": {"status": "ok", "timing": {"gpu_us": {"median": 1.31}}}}}
    assert tc.run_time(doc, job) == 1.31
    doc["jobs"]["calib_tiny"]["status"] = "runtime_error"
    assert tc.run_time(doc, job) is None
    f = tmp_path / "results.json"
    f.write_text(json.dumps({"format": gj.FORMAT_RESULTS, "jobs": {"calib_tiny": {"status": "ok", "timing": {"gpu_us": {"median": 1.31}}}}}))
    only = tc.load_cases([f])
    assert [c.name for c in only] == ["calib_tiny"] and only[0].meas == 1.31


# ----------------------------------------------------------------------------- the stated errors

def test_in_sample_error(rows):
    s = tc.summarize(rows)["in_sample"]
    assert s["n"] == 104
    assert s["median_abs"] < 0.05 and s["within_25"] == s["n"]


def test_held_out_error_is_reported_and_small(rows):
    s = tc.summarize(rows)["held_out"]
    assert s["n"] == 47
    # one held-out case misses 25%: sweep_copy_f32_n23, inside the cache-to-DRAM transition that the sweep_copy sizes only bracket
    assert s["median_abs"] < 0.06 and s["max_abs"] < 0.30 and s["within_25"] >= s["n"] - 1
    # the held-out cases are neighbours of fitted ones (the next size, the next width): not a test on unseen kernels
    for r in rows:
        assert r["split"] in ("fit", "held-out")


def test_model_error_is_near_the_measurement_noise(rows):
    s = tc.summarize(rows)
    assert s["run_to_run_median"] < 0.02 and s["run_to_run_max"] < 0.40     # the maximum is the one-thread dispatch case
    assert s["all"]["median_abs"] < 0.06


def test_the_matvec_gap_and_what_the_model_does_about_it(cases, consts):
    n = tc.naive_matvec(cases, consts)
    assert n["measured_us"] == pytest.approx(419, abs=10)
    assert n["roofline_err"] < -0.35                       # unique bytes over streaming bandwidth: about 0.25 ms against 0.42 ms
    assert abs(n["model_err"]) < 0.10                      # each thread's walk over 127 lines of its own row, added to the streaming
    assert n["line_waits"] > 100


@pytest.mark.slow
def test_leave_one_family_out_shows_which_constants_the_data_pins_down(consts):
    # on the bridge run, the sweep2 run and the sweep4 and sweep5 loop runs; the sweep3 and sweep6 runs are not in this
    # fit. The loop runs are needed: the L1 wait sits on the dependent path, so the chases and rereads of sweep2 do not
    # fix the loop floor t_iter, and with sweep_alu left out only the 1- to 4-step loops of sweep4 do.
    runs = [tc.DEFAULT_RUNS[i] for i in (1, 2, 4, 5, 6, 9, 10)]
    assert [r.parent.name for r in runs] == ["2026-12-13-m5max-bridge", "2026-12-13-m5max-sweep2", "2026-12-15-m5max-sweep4-run1",
                                             "2026-12-15-m5max-sweep4-run2", "2026-12-15-m5max-sweep4-run3",
                                             "2026-12-15-m5max-sweep5-run1", "2026-12-15-m5max-sweep5-run2"]
    cases = tc.load_cases(runs, counters_dir=tc.CALIB_COUNTERS)
    lofo = {r["family"]: r for r in tc.leave_family_out(cases, consts)}
    assert len(lofo) == 12
    for fam, r in lofo.items():
        assert r["median_abs"] < 0.25, fam


@pytest.mark.slow
def test_the_fit_report_in_the_readme_is_current(cases, consts):
    text = README.read_text()
    assert tc.REPORT_BEGIN in text and tc.REPORT_END in text
    block = text[text.index(tc.REPORT_BEGIN): text.index(tc.REPORT_END) + len(tc.REPORT_END)]
    cases = tc.load_cases(counters_dir=tc.CALIB_COUNTERS)
    rows = tc.evaluate(cases, consts)
    want = tc.readme_block(rows, tc.summarize(rows), consts, tc.DEFAULT_RUNS, tc.naive_matvec(cases, consts), tc.leave_family_out(cases, consts),
                           sorted({c.counters_source for c in cases}), tc.hold_out_job(cases))
    assert block == want, "validation/README.md is stale: run python3 -m metalemu.timing fit --report validation/README.md"
    for r in rows:
        assert r["case"] in block


def test_cli_predict_and_show(tmp_path, capsys):
    rep = tmp_path / "r.json"
    rep.write_text(json.dumps({"counters": counters(1024, 16, 64, 64)}))
    ops = tmp_path / "o.json"
    ops.write_text(json.dumps({"fp32": 5000, "ilp": 2}))
    assert T.main(["predict", str(rep), "--ops", str(ops), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_us"] >= T.Constants.load()["t_dispatch_us"] and set(out["breakdown"]) >= {"dispatch", "dram", "alu", "launch"} and out["binding"]
    assert T.main(["show"]) == 0
    assert "t_dispatch_us" in capsys.readouterr().out


@pytest.mark.slow
def test_emulator_counters_equal_the_analytic_ones_on_calib_jobs(tmp_path):
    """The emulator's per-buffer 128-byte line counts (MSL_TRACE_LINES) equal analytic() on real calib jobs."""
    import subprocess
    names = "calib_tiny,calib_copy_f32_4mb,calib_alu_f32,calib_tg_copy_f32_wg32,calib_matvec_f32_1,calib_matvec_f16_2"
    r = subprocess.run([sys.executable, str(REPO / "validation" / "run_emulator.py"), str(REPO / "validation" / "jobs" / "calib"),
                        "--out", str(tmp_path), "--only", names], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    # read the reports directly: calib_tiny has no timing case (it was only measured cold), but its counters still count
    for name in names.split(","):
        counters = json.loads((tmp_path / name / "report.json").read_text())["counters"]
        a, _ = tc.analytic(json.loads((REPO / "validation" / "jobs" / "calib" / f"{name}.json").read_text()))
        for k in ("threads", "threadgroups", "simdgroups", "barriers"):
            assert counters[k] == a[k], (name, k)
        for b, ab in a["buffers"].items():
            for k in ("lines_read", "lines_written"):
                assert counters["buffers"][b][k] == ab[k], (name, b, k)


@pytest.mark.slow
def test_emulator_counters_equal_the_analytic_ones_on_sweep2_jobs(tmp_path):
    """Every sweep2 job: the emulator's thread counts, lines, accesses and loads equal analytic()."""
    import subprocess
    r = subprocess.run([sys.executable, str(REPO / "validation" / "run_emulator.py"), str(REPO / "validation" / "jobs" / "sweep2"),
                        "--out", str(tmp_path), "--ops"], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    got = [c for c in tc.load_cases(counters_dir=tmp_path) if c.counters_source == "emulator+ops" and c.family.startswith("sweep2")]
    assert len(got) == 8
    for c in got:
        a, aops = tc.analytic(c.job)
        for k in ("threads", "threadgroups", "simdgroups", "barriers"):
            assert c.counters[k] == a[k], (c.name, k)
        for b, ab in a["buffers"].items():
            for k in ("lines_read", "lines_written", "simd_accesses", "simd_lines"):
                assert c.counters["buffers"][b][k] == ab[k], (c.name, b, k)
        assert c.counters["ops"]["loads"] == pytest.approx(aops["loads"], rel=0.002), c.name
        assert c.ops["int"] == aops["int"], c.name


def test_the_stored_sweep2_counters_are_the_emulators(consts):
    stored = {c.name: c for c in tc.load_cases(counters_dir=tc.CALIB_COUNTERS)}
    for n in ("sweep2_chase_l1_16kb", "sweep2_chase_slc_16mb", "sweep2_chase_dram_512mb", "sweep2_tiny_store", "sweep2_tiny_copy",
              "sweep2_alu2_f32", "sweep2_alu_ilp4_f32", "sweep2_matvec_reread_f32_r0256"):
        assert stored[n].counters_source == "emulator+ops", n
    # the walk of the 16 MB and 512 MB chases touches the same 4096 lines (512 KB), the 16 KB one 128
    assert stored["sweep2_chase_slc_16mb"].counters["buffers"]["1"]["lines_read"] == 4096 == stored["sweep2_chase_dram_512mb"].counters["buffers"]["1"]["lines_read"]
    assert stored["sweep2_chase_l1_16kb"].counters["buffers"]["1"]["lines_read"] == 128


# ----------------------------------------------------------------------------- measured counters and ops

def test_predict_takes_ops_from_the_counters(consts):
    k = counters(1024, 16, 64, 64, simd_accesses=32, simd_lines=32)
    k["ops"] = {"fp32": 5000, "fp16": 0, "fma": 5000, "conv": 0, "int": 100, "transcendental": 0, "loads": 1, "stores": 1,
                "per_thread": {"fp32": 4.9}}
    a = T.predict(k, None, consts)
    b = T.predict({kk: v for kk, v in k.items() if kk != "ops"}, {"fp32": 5000, "int": 100, "loads": 1}, consts)
    assert a.breakdown["alu"] is not None and a.breakdown["alu"] == pytest.approx(b.breakdown["alu"])
    assert any("measured by the emulator" in x for x in a.assumptions)
    assert T.ops_from_counters(k["ops"], 2) == {"fp32": 5000, "fp16": 0, "conv": 0, "int": 100, "transcendental": 0, "loads": 1, "ilp": 2}


def test_the_serial_term_follows_the_busiest_thread_not_the_mean(consts):
    # 64 threads dispatched, 32 of them do 4096 steps and 32 return at once: the mean is 2048 steps, the busiest thread 4096
    k = counters(64, 1)
    totals = {"fp32": 32 * 4096, "int": 0, "loads": 32 * 10, "ilp": 1}
    mean = T.predict(k, totals, consts)
    busiest = T.predict(k, {**totals, "per_thread_max": {"fp32": 4096, "fp16": 0, "int": 0, "transcendental": 0, "loads": 20}}, consts)
    lat, l1 = consts["t_step_ns"] * 1e-3, consts["l1_ns"] * 1e-3
    assert mean.breakdown["alu"] == pytest.approx(2048 * lat + 5 * l1)      # loads / threads = 5 per thread
    assert busiest.breakdown["alu"] == pytest.approx(4096 * lat + 20 * l1)  # the busiest thread's own loads
    assert any("busiest thread" in a for a in busiest.assumptions) and not any("busiest thread" in a for a in mean.assumptions)
    # the totals still set the throughput term: a full grid is limited by it, whatever the busiest thread did
    full = {"fp32": 10**9, "ilp": 1, "per_thread_max": {"fp32": 10, "fp16": 0, "int": 0, "transcendental": 0, "loads": 0}}
    assert T.predict(counters(10**5, 10**3), full, consts).breakdown["alu"] > 100 * 10 * lat


def test_per_thread_max_equal_to_the_mean_changes_nothing(consts):
    k = counters(1024, 4)
    totals = {"fp32": 1024 * 300, "int": 1024 * 700, "transcendental": 1024 * 5, "loads": 1024 * 3, "ilp": 2, "lilp": 2}
    one = {"fp32": 300, "fp16": 0, "int": 700, "transcendental": 5, "loads": 3}
    a, b = T.predict(k, totals, consts), T.predict(k, {**totals, "per_thread_max": one}, consts)
    assert a.breakdown["alu"] == pytest.approx(b.breakdown["alu"]) and a.total_us == pytest.approx(b.total_us)


def test_a_bad_per_thread_max_is_refused(consts):
    with pytest.raises(ValueError):
        T.predict(counters(64, 1), {"fp32": 100, "per_thread_max": {"fp32": -1}}, consts)
    with pytest.raises(ValueError):
        T.predict(counters(64, 1), {"fp32": 100, "per_thread_max": [1, 2]}, consts)


def test_ops_from_counters_carries_the_busiest_thread(consts):
    o = {"fp32": 100, "fp16": 0, "fma": 100, "conv": 0, "int": 10, "transcendental": 0, "loads": 4, "stores": 1,
         "per_thread": {"fp32": 50.0}, "per_thread_max": {"fp32": 100, "fp16": 0, "fma": 100, "conv": 0, "int": 10,
                                                          "transcendental": 0, "loads": 4, "stores": 1}}
    out = T.ops_from_counters(o, 2)
    assert out["per_thread_max"] == {"fp32": 100, "fp16": 0, "conv": 0, "int": 10, "transcendental": 0, "loads": 4}
    assert T.ops_from_counters({k: v for k, v in o.items() if k != "per_thread_max"}, 2).get("per_thread_max") is None


def test_a_grid_with_idle_threads_is_predicted_like_one_without(consts):
    # sweep_alu_f32_t05 dispatches 64 threads of which p.n = 32 loop; t06 has all 64 loop. The Mac measured 54.52 and 54.64 us.
    jobs = REPO / "validation" / "jobs" / "sweep"
    t05, rep05, info05 = T.predict_job(jobs / "sweep_alu_f32_t05.json", consts)
    t06, rep06, info06 = T.predict_job(jobs / "sweep_alu_f32_t06.json", consts)
    assert rep05.counters["threads"] == rep06.counters["threads"] == 64
    assert info05["ops"]["per_thread_max"]["fma"] == info06["ops"]["per_thread_max"]["fma"] == 4096
    assert abs(t05.total_us / t06.total_us - 1) < 0.02, (t05.total_us, t06.total_us)
    assert any("busiest thread" in a for a in t05.assumptions)


def test_measured_lines_set_the_waits(consts):
    cs = {c.name: c for c in tc.load_cases(counters_dir=tc.CALIB_COUNTERS)}
    c = cs["calib_matvec_f32_3"]
    assert c.counters_source == "emulator+ops"
    w = c.counters["buffers"]["1"]
    assert w["simd_lines"] == 32 * w["simd_accesses"] and c.counters["simd_table_overflows"] == 0
    # the lines each thread walks come from the measured unique lines: one line per thread leaves no waits
    short = json.loads(json.dumps(c.counters))
    short["buffers"]["1"]["lines_read"] = short["threads"]
    assert T.predict(short, c.ops, consts).total_us < 0.8 * T.predict(c.counters, c.ops, consts).total_us


@pytest.mark.parametrize("job", ["calib_copy_f32_4mb", "calib_matvec_f32_1"])
def test_predict_job_runs_the_emulator_and_matches_the_mac(job, capsys):
    jobs = REPO / "validation" / "jobs" / "calib"
    # the constants are fitted to the mean of the two Mac runs of the calib jobs, so the prediction is held to that mean
    meas = []
    for run in tc.DEFAULT_RUNS[:2]:
        assert T.main(["predict", "--job", str(jobs / f"{job}.json"), "--measured", str(run), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        meas.append(out["job"]["measured_us"])
    m = sum(meas) / len(meas)
    assert m and out["job"]["ops"] and abs(out["total_us"] / m - 1) < 0.10, (job, out["total_us"], meas)


# ----------------------------------------------------------------------------- sweep3: latency against working-set size

SWEEP3 = {"sweep3_chase_16kb": 97.03, "sweep3_chase_1mb": 272.71, "sweep3_chase_16mb": 710.52,
          "sweep3_chase_128mb": 921.37, "sweep3_chase_512mb": 1374.88, "sweep3_chase_2gb": 1472.94}      # Mac GPU us, 2048 loads each


def test_the_stored_sweep3_counters_are_the_emulators_and_carry_the_span():
    stored = {c.name: c for c in tc.load_cases(counters_dir=tc.CALIB_COUNTERS)}
    for n in SWEEP3:
        c = stored[n]
        assert c.counters_source == "emulator+ops" and c.family == "sweep3_chase", n
        assert c.ops["lilp"] == 1
    # a random walk of 2048 loads touches 2048 lines whatever the buffer, but spans the buffer: the span is the footprint
    big = stored["sweep3_chase_2gb"].counters["buffers"]["1"]
    assert big["lines_read"] == 2048 and big["span_lines_read"] > 0.99 * (2**31 // 128)
    assert stored["sweep3_chase_16kb"].counters["buffers"]["1"]["span_lines_read"] == 128
    spans = [stored[n].counters["buffers"]["1"]["span_lines_read"] for n in SWEEP3]
    assert spans == sorted(spans)


def test_sweep3_is_predicted_within_25_percent_per_job(consts):
    stored = {c.name: c for c in tc.load_cases(counters_dir=tc.CALIB_COUNTERS)}
    for n, meas in SWEEP3.items():
        assert stored[n].meas == pytest.approx(meas, abs=0.01), n
        pred = T.predict(stored[n].counters, stored[n].ops, consts).total_us
        assert abs(pred / meas - 1) < 0.25, (n, pred, meas)


def test_sweep2_and_sweep3_agree_on_the_l2_resident_latency(consts):
    # sweep2's chases walk 512 KB; sweep3's 1 MB chase is the next size up: its latency per dependent miss is the larger
    stored = {c.name: c for c in tc.load_cases(counters_dir=tc.CALIB_COUNTERS)}
    s2 = stored["sweep2_chase_slc_16mb"].counters["buffers"]["1"]
    assert s2["span_lines_read"] == s2["lines_read"] == 4096          # 512 KB, the same lines in every dispatch
    a, b = T.miss_latency_us(LINE * 4096, consts), T.miss_latency_us(LINE * 8192, consts)
    assert a < b < 3 * a
    for n in ("sweep2_chase_slc_16mb", "sweep2_chase_dram_512mb", "sweep3_chase_1mb"):
        assert abs(T.predict(stored[n].counters, stored[n].ops, consts).total_us / stored[n].meas - 1) < 0.10, n


@pytest.mark.slow
def test_the_2gb_chase_is_predicted_from_a_fit_that_never_saw_it():
    cases = tc.load_cases(counters_dir=tc.CALIB_COUNTERS)
    h = tc.hold_out_job(cases)
    assert h["case"] == "sweep3_chase_2gb" and h["meas"] == pytest.approx(1472.94, abs=0.01)
    assert abs(h["err"]) < 0.25, h
