"""Tests for the detectors (WP-D): runtime/src/detect.cpp and metalemu/symbolize.py.

The C++ side is exercised through a fake scheduler (tests/cpp/detect/driver.cpp) that
calls the detect.h API in the order the real scheduler does, and performs memory
accesses from tests/cpp/detect/kernels.cpp, which is compiled with
-fsanitize-coverage=func,trace-loads,trace-stores so the callbacks really fire. This
file builds those with clang++, runs one scenario per driver invocation and checks the
JSON report.
"""
from __future__ import annotations

import copy
import ctypes
import json
import re
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metalemu import symbolize as sz  # noqa: E402

SRC = ROOT / "runtime" / "src"
INC = ROOT / "runtime" / "include"
DET = ROOT / "tests" / "cpp" / "detect"
SANCOV = "-fsanitize-coverage=func,trace-loads,trace-stores"

KERNELS_SRC = (DET / "kernels.cpp").read_text().splitlines()
SITE_LINE = {m.group(1): i for i, ln in enumerate(KERNELS_SRC, 1) for m in [re.search(r"SITE:(\w+)", ln)] if m}
LINE_SITE = {v: k for k, v in SITE_LINE.items()}


# ---------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------
def sh(cmd, **kw):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if p.returncode != 0:
        pytest.fail(f"{' '.join(map(str, cmd))}\n{p.stdout}\n{p.stderr}")
    return p


@pytest.fixture(scope="session")
def build(tmp_path_factory):
    cxx = shutil.which("clang++")
    if not cxx:
        pytest.fail("clang++ is required to build the detector test driver")
    d = tmp_path_factory.mktemp("detect")
    common = ["-std=c++17", "-fPIC", "-g"]
    # libdetect.so: the detectors, built like the runtime (shared, -fPIC), warning-clean.
    p = sh([cxx, *common, "-O2", "-Wall", "-Wextra", "-shared", f"-I{INC}", SRC / "detect.cpp", "-o", d / "libdetect.so", "-pthread"])
    assert p.stderr.strip() == "", f"detect.cpp warnings:\n{p.stderr}"
    # The instrumented kernels (compile and link apart: the one-step driver would try to link a
    # sanitizer runtime that is not installed) and the plain copy for the overhead baseline.
    sh([cxx, *common, "-O1", SANCOV, "-c", DET / "kernels.cpp", "-o", d / "k.o"])
    sh([cxx, "-shared", d / "k.o", "-o", d / "libdetkern.so"])
    sh([cxx, *common, "-O1", "-DPLAIN", "-c", DET / "kernels.cpp", "-o", d / "kp.o"])
    sh([cxx, "-shared", d / "kp.o", "-o", d / "libdetkern_plain.so"])
    p = sh([cxx, "-std=c++17", "-O2", "-g", "-Wall", "-Wextra", f"-I{INC}", DET / "driver.cpp", "-o", d / "driver",
            f"-L{d}", "-ldetect", "-ldetkern", "-ldetkern_plain", "-Wl,-rpath,$ORIGIN", "-pthread", "-ldl"])
    assert p.stderr.strip() == "", f"driver warnings:\n{p.stderr}"
    return d


class Run:
    """One driver scenario: parsed output plus the process facts."""

    def __init__(self, p: subprocess.CompletedProcess):
        self.rc = p.returncode
        self.stderr = p.stderr
        self.stdout = p.stdout
        self.doc = json.loads(p.stdout) if p.stdout.strip().startswith("{") else None
        self.report = self.doc.get("report") if self.doc else None
        self.extra = self.doc.get("extra", {}) if self.doc else {}
        self._sym = None

    @property
    def diags(self):
        return self.report["diagnostics"]

    def kind(self, k):
        return [d for d in self.diags if d["kind"] == k]

    def races(self, space=None, hazard=None, cls=None):
        return [d for d in self.kind("race")
                if (space is None or d["space"] == space) and (hazard is None or d["hazard"] == hazard)
                and (cls is None or d["class"] == cls)]

    @property
    def counters(self):
        return self.report["counters"]

    def symbolized(self):
        if self._sym is None:
            self._sym = sz.symbolize_report(self.report, maps_text=self.doc["maps"])
        return self._sym

    def where(self, d, which="site"):
        """Name of the kernels.cpp access function a PC of `d` is in (via llvm-symbolizer)."""
        i = self.diags.index(d)
        s = self.symbolized()["diagnostics"][i]
        key = "" if which == "site" else which + "_"
        f, ln = s[key + "file"], s[key + "line"]
        assert f is not None and f.endswith("kernels.cpp"), f"unsymbolised {which} pc of {d}: {s}"
        return LINE_SITE[ln]

    def pc_in(self, d, fn, which="site"):
        """The PC lies within 256 bytes after the start of kernels.cpp's `fn` (no debug info needed)."""
        pc = int(d[which + "_pc"], 16)
        start = self.doc["sites"][fn]
        return 0 <= pc - start < 256


@pytest.fixture(scope="session")
def run(build):
    cache = {}

    def _run(scenario: str) -> Run:
        if scenario not in cache:
            p = subprocess.run([str(build / "driver"), scenario], capture_output=True, text=True, timeout=300)
            cache[scenario] = Run(p)
        return cache[scenario]

    return _run


def ok_run(run, name) -> Run:
    r = run(name)
    assert r.rc == 0, f"{name}: rc={r.rc}\n{r.stderr}"
    return r


# ---------------------------------------------------------------------------------------
# Report schema
# ---------------------------------------------------------------------------------------
KINDS = {"oob", "race", "uninit", "barrier_divergence", "collective_divergence", "tg_overflow", "deadlock",
         "fault", "unsupported", "mpp_extent"}
HEX = re.compile(r"^0x[0-9a-f]+$")


def check_schema(r: dict):
    assert set(r) == {"kernel", "ok", "grid", "threadgroup", "diagnostics", "counters"}
    assert isinstance(r["kernel"], str)
    assert isinstance(r["ok"], bool)
    for k in ("grid", "threadgroup"):
        assert len(r[k]) == 3 and all(isinstance(x, int) and x >= 1 for x in r[k])
    assert isinstance(r["counters"], dict)
    errors = 0
    for d in r["diagnostics"]:
        assert isinstance(d["kind"], str) and d["kind"], d
        assert d["severity"] in ("error", "warning"), d
        assert isinstance(d["count"], int) and d["count"] >= 1, d
        errors += d["severity"] == "error"
        if d["kind"] == "race":
            assert d["class"] in ("lockstep", "cross-simdgroup", "cross-threadgroup"), d
            assert d["hazard"] in ("RAW", "WAR", "WAW"), d
            assert d["space"] in ("device", "threadgroup"), d
            assert HEX.match(d["site_pc"]) and HEX.match(d["other_pc"]), d
            assert len(d["threads"]) == 2 and all(t is None or isinstance(t, int) for t in d["threads"]), d
            assert isinstance(d["offset"], int), d
            assert (d["severity"] == "warning") == (d["class"] == "lockstep"), d
            if d["space"] == "device":
                assert isinstance(d["buffer"], int) and len(d["threadgroups"]) == 2, d
            else:
                assert "buffer" not in d and isinstance(d["threadgroup"], int), d
        elif d["kind"] == "oob":
            assert d["space"] in ("device", "threadgroup"), d
            assert isinstance(d["offset"], int) and HEX.match(d["site_pc"]), d
            assert d["access"] in ("read", "write"), d
            assert d["severity"] == "error", d
            if d["space"] == "device":
                assert "buffer" in d and (d["buffer"] is None or isinstance(d["buffer"], int)), d
        elif d["kind"] == "uninit":
            assert d["severity"] == "warning" and d["space"] == "threadgroup" and HEX.match(d["site_pc"]), d
            assert isinstance(d["offset"], int), d
        elif d["kind"] == "unsupported" and "what" in d:  # the detectors' own notice (no source site)
            assert d["severity"] == "warning", d
        else:  # raised by the scheduler through det::report
            assert "file" in d and "line" in d, d
    assert r["ok"] == (errors == 0)


ALL_SCENARIOS = [
    "inbounds", "oob_over", "oob_under", "oob_straddle", "oob_tg", "raw_cross", "war_cross", "waw_cross",
    "raw_lockstep", "war_lockstep", "waw_lockstep", "barrier_removes", "barrier_wrong_flags", "same_thread",
    "read_read", "simd_barrier", "simd_barrier_war", "subword", "subword_clean", "subword_race", "wide",
    "dev_race", "dev_lockstep", "dev_subword", "atomics", "uninit", "lines", "dedup", "multi_worker",
    "report_api", "report_warn", "bad_counters", "inactive", "ambiguous", "sub_buffer", "reuse", "cap",
    "fault_recover", "fault_recover_under", "fault_arena",
]


@pytest.mark.parametrize("scenario", ALL_SCENARIOS)
def test_report_matches_schema(run, scenario):
    r = ok_run(run, scenario)
    report = copy.deepcopy(r.report)
    if scenario == "bad_counters":
        assert report["counters"] == {"scheduler_counters_invalid": True}
        report["counters"] = {}  # the schema check does not care about counters
    check_schema(report)


def _plain(b):
    """a buffer counter without the coalescing and span keys (tests/test_counters.py covers those)"""
    return {k: v for k, v in b.items() if not k.startswith(("simd_", "span_"))}


def test_report_envelope_merges_scheduler_counters(run):
    r = ok_run(run, "inbounds")
    assert r.report["kernel"] == "inbounds"
    assert r.report["grid"] == [1, 1, 1] and r.report["threadgroup"] == [64, 1, 1]
    assert r.counters["threads"] == 64 and r.counters["threadgroups"] == 1 and r.counters["barriers"] == 0


# ---------------------------------------------------------------------------------------
# Compiler facts the callbacks rely on
# ---------------------------------------------------------------------------------------
def test_callback_symbols_are_exported(build):
    nm = sh(["nm", "-D", "--defined-only", build / "libdetect.so"]).stdout
    for n in (1, 2, 4, 8, 16):
        assert f"__sanitizer_cov_load{n}" in nm and f"__sanitizer_cov_store{n}" in nm


def test_load_store_tracing_needs_a_coverage_type(tmp_path):
    """-fsanitize-coverage=trace-loads,trace-stores alone instruments nothing (clang 18)."""
    src = tmp_path / "p.cpp"
    src.write_text("void f(int* a, int* b) { *b = *a; }\n")
    cxx = shutil.which("clang++")

    def undefined(flag):
        sh([cxx, "-O1", flag, "-c", src, "-o", tmp_path / "p.o"])
        return sh(["nm", tmp_path / "p.o"]).stdout

    assert "__sanitizer_cov_load4" not in undefined("-fsanitize-coverage=trace-loads,trace-stores")
    out = undefined(SANCOV)
    assert "__sanitizer_cov_load4" in out and "__sanitizer_cov_store4" in out
    # and that is what detect_ext.h tells the build to use
    assert SANCOV in (SRC / "detect_ext.h").read_text()


def test_callbacks_take_the_address_and_the_return_address_is_the_pc(run):
    """An access's PC lies in the function that made it, just after the callback call."""
    r = ok_run(run, "oob_over")
    w = next(d for d in r.diags if d["access"] == "write")
    rd = next(d for d in r.diags if d["access"] == "read")
    assert r.pc_in(w, "st_f") and r.pc_in(rd, "ld_f")
    assert w["bytes"] == 4 and rd["bytes"] == 4


# ---------------------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------------------
def test_in_bounds_accesses_are_silent(run):
    r = ok_run(run, "inbounds")
    assert r.diags == [] and r.report["ok"] is True


def test_overflow_by_one_element_and_beyond(run):
    r = ok_run(run, "oob_over")
    assert r.report["ok"] is False
    assert len(r.diags) == 2 and len(r.kind("oob")) == 2
    by_off = {d["offset"]: d for d in r.diags}
    w, rd = by_off[4096], by_off[4108]
    for d in (w, rd):
        assert d["buffer"] == 2 and d["space"] == "device" and d["severity"] == "error"
        assert d["size"] == 4096 and d["threads"] == [5] and d["threadgroup"] == 0 and d["count"] == 1
    assert w["access"] == "write" and rd["access"] == "read"
    assert r.where(w) == "st_f" and r.where(rd) == "ld_f"


def test_underflow_has_a_negative_offset(run):
    r = ok_run(run, "oob_under")
    by_off = {d["offset"]: d for d in r.diags}
    assert set(by_off) == {-4, -12, -1}  # a float read, a float write, and the single byte just below
    assert by_off[-4]["access"] == "read" and by_off[-12]["access"] == "write" and by_off[-1]["bytes"] == 1
    assert all(d["buffer"] == 0 and d["threads"] == [9] for d in r.diags)


def test_access_straddling_the_end_is_out_of_bounds(run):
    r = ok_run(run, "oob_straddle")
    # the buffer is 4094 bytes: accesses ending at 4095 and 4096 are out, the one ending at 4094 is fine
    assert sorted((d["offset"], d["bytes"], d["size"]) for d in r.diags) == [(4091, 4, 4094), (4092, 4, 4094)]


def test_buffer_bound_at_an_offset_reports_relative_to_the_binding(run):
    r = ok_run(run, "sub_buffer")
    by_off = {d["offset"]: d for d in r.diags}
    assert set(by_off) == {3072, -1028}  # one past the buffer's end; before its start
    assert all(d["buffer"] == 0 and d["size"] == 3072 for d in r.diags)


def test_neighbouring_buffers_sharing_a_page(run):
    """Two buffers with 64-byte redzones in one page: both still found, each under its own index."""
    r = ok_run(run, "ambiguous")
    got = sorted((d["buffer"], d["offset"], d["access"]) for d in r.diags)
    assert got == [(0, 256, "write"), (1, -4, "read"), (1, 256, "read")]


def test_threadgroup_arena_bounds_and_unallocated_gaps(run):
    r = ok_run(run, "oob_tg")
    assert all(d["space"] == "threadgroup" and d["threads"] == [3] and "buffer" not in d for d in r.diags)
    by_off = {d["offset"]: d for d in r.diags}
    assert set(by_off) == {1024, 512, -8}  # past the arena; inside it but in no allocation; before it
    assert by_off[1024]["size"] == 1024
    assert r.where(by_off[512]) == "st_f3"


def test_atomic_accesses_are_never_races_but_bounds_still_apply(run):
    r = ok_run(run, "atomics")
    assert [d["kind"] for d in r.diags] == ["oob"]
    assert r.diags[0]["offset"] == 4096 and r.diags[0]["buffer"] == 0
    # ignored by the counters too: only the one plain threadgroup read (thread 41) counts
    assert _plain(r.counters["buffers"]["0"]) == {"read": 0, "write": 0, "lines_read": 0, "lines_written": 0}
    assert r.counters["tg_bytes"] == {"read": 4, "write": 0}


def test_no_checks_outside_a_dispatch_or_with_flags_zero(run):
    r = ok_run(run, "inactive")
    assert r.diags == [] and r.report["ok"] is True
    assert "tg_bytes" not in r.counters and "buffers" not in r.counters


# ---------------------------------------------------------------------------------------
# Threadgroup races
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("scenario,hazard,first,second,site,other", [
    ("raw_cross", "RAW", 0, 40, "st_f", "ld_f2"),
    ("war_cross", "WAR", 40, 0, "ld_f", "st_f2"),
    ("waw_cross", "WAW", 0, 40, "st_f", "st_f2"),
])
def test_race_across_simdgroups(run, scenario, hazard, first, second, site, other):
    r = ok_run(run, scenario)
    assert len(r.races()) == 1
    d = r.races()[0]
    assert (d["hazard"], d["class"], d["space"], d["severity"]) == (hazard, "cross-simdgroup", "threadgroup", "error")
    assert d["threads"] == [first, second] and d["offset"] == 0 and d["threadgroup"] == 0 and d["count"] == 1
    assert r.report["ok"] is False
    assert (r.where(d), r.where(d, "other")) == (site, other)  # earlier access first
    assert r.pc_in(d, site) and r.pc_in(d, other, "other")


@pytest.mark.parametrize("scenario,hazard,first,second", [
    ("raw_lockstep", "RAW", 0, 1), ("war_lockstep", "WAR", 1, 0), ("waw_lockstep", "WAW", 0, 1),
])
def test_same_pattern_in_one_simdgroup_is_lockstep(run, scenario, hazard, first, second):
    r = ok_run(run, scenario)
    assert len(r.races()) == 1
    d = r.races()[0]
    assert (d["hazard"], d["class"], d["severity"]) == (hazard, "lockstep", "warning")
    assert d["threads"] == [first, second]
    assert r.report["ok"] is True  # a lockstep race is a warning


def test_a_barrier_between_the_accesses_removes_the_race(run):
    assert ok_run(run, "barrier_removes").diags == []


def test_only_a_barrier_with_the_threadgroup_flag_orders_threadgroup_memory(run):
    r = ok_run(run, "barrier_wrong_flags")
    assert [d["hazard"] for d in r.races()] == ["RAW"]


def test_same_thread_and_read_read_are_not_races(run):
    assert ok_run(run, "same_thread").diags == []
    assert ok_run(run, "read_read").races() == []


def test_simdgroup_barrier_orders_only_its_own_simdgroup(run):
    r = ok_run(run, "simd_barrier")
    # lane 1 (same SIMD-group as the writer) is ordered; threads 40 and 41 (SIMD-group 1) are not.
    assert sorted(d["threads"] for d in r.races()) == [[0, 40], [0, 41]]
    assert all(d["class"] == "cross-simdgroup" and d["hazard"] == "RAW" for d in r.races())


def test_simdgroup_barrier_orders_readers_against_a_later_writer_in_the_group(run):
    r = ok_run(run, "simd_barrier_war")
    by_h = {d["hazard"]: d for d in r.races()}
    assert set(by_h) == {"WAR", "WAW"}
    assert by_h["WAR"]["threads"] == [2, 33] and by_h["WAW"]["threads"] == [0, 33]
    assert all(d["class"] == "cross-simdgroup" for d in by_h.values())
    assert all(33 in d["threads"] for d in r.races())  # thread 0's own write (same group, after the barrier) is fine


def test_adjacent_halves_and_bytes_of_one_word_do_not_race(run):
    r = ok_run(run, "subword")
    # Only the two deliberate neighbour reads: thread 40 reads thread 0's half (other SIMD-group);
    # thread 41 reads thread 62's half (SIMD-group 1 too: lockstep). Threads reading and writing
    # their own half/byte next to a neighbour's produce nothing.
    assert sorted((d["class"], tuple(d["threads"]), d["offset"]) for d in r.races()) == [
        ("cross-simdgroup", (0, 40), 0), ("lockstep", (62, 41), 124)]
    assert all(d["hazard"] == "RAW" for d in r.races())


def test_subword_neighbours_with_barriers_are_clean(run):
    assert ok_run(run, "subword_clean").diags == []


def test_two_threads_writing_the_same_half_race(run):
    r = ok_run(run, "subword_race")
    assert len(r.diags) == 1
    d = r.diags[0]
    assert (d["hazard"], d["threads"], d["offset"]) == ("WAW", [0, 40], 0)  # thread 1 wrote the other half: fine


def test_accesses_wider_than_a_word(run):
    r = ok_run(run, "wide")
    got = sorted((d["offset"], tuple(d["threads"])) for d in r.races())
    assert got == [(12, (0, 40)), (32, (1, 41))]  # a 16-byte store seen by a 4-byte load; an 8-byte store by a 16-byte load


# ---------------------------------------------------------------------------------------
# Device races
# ---------------------------------------------------------------------------------------
def test_device_races_across_and_within_threadgroups(run):
    r = ok_run(run, "dev_race")
    races = r.races("device")
    assert len(races) == 3 and all(d["hazard"] == "RAW" and d["buffer"] == 0 for d in races)
    cross = [d for d in races if d["class"] == "cross-threadgroup"]
    assert len(cross) == 1  # different threadgroups are never ordered, even by a device barrier
    assert cross[0]["threadgroups"] == [0, 1] and cross[0]["threads"] == [0, 0] and cross[0]["offset"] == 0
    within = sorted(d["offset"] for d in races if d["class"] == "cross-simdgroup")
    assert within == [40, 44]  # no barrier / a barrier that does not cover device memory
    # tg 3: a device barrier orders p[20]: no diagnostic at offset 80
    assert all(d["offset"] != 80 for d in races)
    assert r.report["ok"] is False


def test_device_lockstep_and_cross_threadgroup_write_write(run):
    r = ok_run(run, "dev_lockstep")
    got = {(d["class"], d["severity"], tuple(d["threads"]), tuple(d["threadgroups"])) for d in r.races("device")}
    assert got == {("lockstep", "warning", (0, 1), (0, 0)),
                   ("cross-simdgroup", "error", (1, 40), (0, 0)),
                   ("cross-threadgroup", "error", (40, 0), (0, 1))}
    assert all(d["hazard"] == "WAW" for d in r.races("device"))


def test_device_halves_of_a_word_written_by_different_threadgroups(run):
    r = ok_run(run, "dev_subword")
    assert len(r.diags) == 1
    d = r.diags[0]
    # tg 0 wrote the even halves, tg 1 the odd ones (no conflict); tg 2 rewrote half 6.
    assert (d["hazard"], d["class"], d["offset"], d["threadgroups"]) == ("WAW", "cross-threadgroup", 12, [0, 2])
    assert d["threads"] == [3, 0]


def test_race_tracking_is_skipped_with_a_warning_when_the_shadow_would_be_too_big(run):
    r = ok_run(run, "cap")
    assert r.races() == []
    assert [d["kind"] for d in r.diags] == ["unsupported"] and r.diags[0]["severity"] == "warning"
    assert "skipped" in r.diags[0]["what"] and r.report["ok"] is True


def test_workers_in_parallel_are_merged(run):
    """4 OS threads x 8 threadgroups: counters add up exactly and the one real race is found."""
    r = ok_run(run, "multi_worker")
    assert r.report["ok"] is False
    assert {d["kind"] for d in r.diags} == {"race"}
    for d in r.diags:
        assert d["space"] == "device" and d["class"] == "cross-threadgroup" and d["buffer"] == 0
        assert d["offset"] == 0 and 31 in d["threadgroups"]
        assert {r.where(d), r.where(d, "other")} == {"ld_f2", "st_f3"}
    assert r.counters["threads"] == 2048 and r.counters["threadgroups"] == 32  # the scheduler's own
    assert _plain(r.counters["buffers"]["0"]) == {"read": 8192, "write": 8196, "lines_read": 1, "lines_written": 65}
    assert r.counters["tg_bytes"] == {"read": 8192, "write": 8192}


# ---------------------------------------------------------------------------------------
# Uninitialised reads, counters, dedup
# ---------------------------------------------------------------------------------------
def test_uninitialised_threadgroup_reads(run):
    r = ok_run(run, "uninit")
    assert r.report["ok"] is True and all(d["kind"] == "uninit" and d["severity"] == "warning" for d in r.diags)
    by_site = {r.where(d): d for d in r.diags}
    assert set(by_site) == {"ld_f", "ld_f3"}  # the read of a written word (ld_f2) and of the written byte are fine
    assert by_site["ld_f"]["offset"] == 20 and by_site["ld_f"]["count"] == 2  # again in the next threadgroup
    assert by_site["ld_f3"]["offset"] == 28 and by_site["ld_f3"]["bytes"] == 4  # a half-written word


def test_cache_line_counters_are_exact_on_a_strided_pattern(run):
    r = ok_run(run, "lines")
    b = r.counters["buffers"]
    # buffer 0: 32 reads of 4 bytes at stride 128 (32 lines); 32 writes of 4 bytes at stride 32 (8 lines)
    assert _plain(b["0"]) == {"read": 128, "write": 128, "lines_read": 32, "lines_written": 8}
    # buffer 1: 32 reads of 4 bytes in one line, a 16-byte read in it, a 16-byte read across lines 0/1
    assert _plain(b["1"]) == {"read": 160, "write": 0, "lines_read": 2, "lines_written": 0}
    assert r.counters["tg_bytes"] == {"read": 12, "write": 8}
    assert r.counters["threads"] == 64  # the scheduler's counters are kept next to ours


def test_diagnostics_are_deduplicated_with_a_count_and_the_first_instance(run):
    r = ok_run(run, "dedup")
    races = r.races()
    assert len(races) == 2 and all(d["count"] == 100 and d["offset"] == 0 for d in races)  # first instance: word 0
    assert {r.where(d, "other") for d in races} == {"ld_f", "ld_f2"}
    oob = r.kind("oob")
    assert len(oob) == 1 and oob[0]["count"] == 5 and oob[0]["offset"] == 64


def test_dispatches_do_not_leak_into_each_other(run):
    r = ok_run(run, "reuse")
    first = r.extra["first"]
    assert {d["kind"] for d in first["diagnostics"]} == {"oob", "race"}
    assert r.diags == [] and r.report["ok"] is True
    assert r.counters["buffers"]["0"]["write"] == 4


# ---------------------------------------------------------------------------------------
# Diagnostics from the scheduler
# ---------------------------------------------------------------------------------------
def test_scheduler_reports_are_deduplicated_by_kind_and_site(run):
    r = ok_run(run, "report_api")
    assert r.report["ok"] is False
    by = {(d["kind"], d["line"]): d for d in r.diags}
    first = by[("barrier_divergence", 42)]
    assert first["count"] == 2 and first["severity"] == "error" and first["file"] == "k.metal"
    assert first["sites"] == [{"file": "k.metal", "line": 42}, {"file": "k.metal", "line": 50}]  # first instance's detail
    assert by[("barrier_divergence", 57)]["count"] == 1
    assert by[("collective_divergence", 42)]["severity"] == "warning" and by[("collective_divergence", 42)]["lanes"] == [1, 2]
    odd = by[('my "odd" kind', 1)]
    assert odd["file"] == 'we\\ird"file.metal'  # escaping survives the round trip
    assert r.counters == {"threads": 64, "barriers": 3, "simd_collectives": 0}


def test_a_warning_from_the_scheduler_keeps_ok_true(run):
    r = ok_run(run, "report_warn")
    assert r.report["ok"] is True and r.diags[0]["severity"] == "warning"
    assert r.counters == {}


def test_unusable_scheduler_counters_are_flagged_not_dropped_silently(run):
    r = ok_run(run, "bad_counters")
    assert r.counters == {"scheduler_counters_invalid": True}


# ---------------------------------------------------------------------------------------
# Guard pages
# ---------------------------------------------------------------------------------------
def test_guard_page_fault_is_recorded_and_recoverable(run):
    r = ok_run(run, "fault_recover")
    assert r.extra == {"recovered": True}
    assert "guard page after buffer 1" in r.stderr
    assert len(r.diags) == 1
    d = r.diags[0]
    assert (d["kind"], d["space"], d["buffer"], d["guard"], d["access"]) == ("oob", "device", 1, True, "write")
    assert d["offset"] == 8192 and d["threads"] == [11] and HEX.match(d["address"])
    assert d["pc_exact"] is True  # the faulting instruction itself, so symbolised without the -1
    assert r.where(d) == "st_f"
    assert r.report["ok"] is False


def test_guard_page_before_the_buffer(run):
    r = ok_run(run, "fault_recover_under")
    d = r.diags[0]
    assert r.extra == {"recovered": True} and d["guard"] is True and d["offset"] == -4100 and d["access"] == "read"
    assert "guard page before buffer 0" in r.stderr


def test_guard_page_of_the_threadgroup_arena(run):
    r = ok_run(run, "fault_arena")
    d = r.diags[0]
    assert (d["space"], d["guard"], d["offset"]) == ("threadgroup", True, 8192) and "buffer" not in d
    assert "guard page of the threadgroup arena" in r.stderr


def test_without_a_recovery_point_the_process_dies_naming_the_cause(run):
    r = run("fault_death")
    assert r.rc == -signal.SIGSEGV
    assert "guard page after buffer 0" in r.stderr and "offset 8192" in r.stderr and "write" in r.stderr
    assert "kernel fault_death" in r.stderr and "thread 7" in r.stderr
    assert "survived" not in r.stdout


def test_a_fault_outside_every_guard_is_left_to_the_default_action(run):
    r = run("fault_unknown")
    assert r.rc == -signal.SIGSEGV and "not in a known guard page" in r.stderr


# ---------------------------------------------------------------------------------------
# End to end: PCs to .metal-style source lines
# ---------------------------------------------------------------------------------------
def test_report_pcs_symbolise_to_the_access_lines(run):
    r = ok_run(run, "raw_cross")
    s = r.symbolized()["diagnostics"][0]
    assert s["file"].endswith("tests/cpp/detect/kernels.cpp") and s["line"] == SITE_LINE["st_f"]
    assert s["other_line"] == SITE_LINE["ld_f2"] and s["other_file"].endswith("kernels.cpp")
    assert s["function"] == "st_f"
    assert "file" not in r.report["diagnostics"][0]  # the input report is left alone


# ---------------------------------------------------------------------------------------
# symbolize.py on a small -g module
# ---------------------------------------------------------------------------------------
C_SRC = textwrap.dedent("""\
    __attribute__((noinline)) long pc_here(void) { return (long)__builtin_return_address(0); }
    __attribute__((noinline)) long at_a(void) {
      long p = pc_here();
      return p;
    }
    __attribute__((noinline)) long at_b(void) {
      long p = pc_here();
      return p;
    }
    """)


@pytest.fixture(scope="module")
def small_so(tmp_path_factory):
    d = tmp_path_factory.mktemp("with space")  # a path with a space: the symbolizer input is quoted
    (d / "small.c").write_text(C_SRC)
    sh([shutil.which("clang"), "-g", "-O0", "-fPIC", "-shared", d / "small.c", "-o", d / "libsmall x.so"])
    sh([shutil.which("clang"), "-O0", "-fPIC", "-shared", d / "small.c", "-o", d / "libnodebug.so"])
    lib = ctypes.CDLL(str(d / "libsmall x.so"))
    nodebug = ctypes.CDLL(str(d / "libnodebug.so"))
    for l in (lib, nodebug):
        l.at_a.restype = l.at_b.restype = ctypes.c_long
    return d, lib, nodebug


def test_symbolize_finds_file_and_line_of_return_addresses(small_so):
    d, lib, _ = small_so
    pa, pb = lib.at_a(), lib.at_b()
    locs = sz.symbolize_pcs([pa, pb])
    assert locs[pa].file == str(d / "small.c") and locs[pa].line == 3 and locs[pa].function == "at_a"
    assert locs[pb].line == 7 and locs[pb].function == "at_b"
    assert locs[pa].module == str(d / "libsmall x.so")


def test_symbolize_batches_one_run_and_caches(small_so):
    _, lib, _ = small_so
    pcs = [lib.at_a(), lib.at_b(), lib.at_a()]
    s = sz.Symbolizer()
    out = s.symbolize(pcs)
    assert s.runs == 1 and out[pcs[0]].line == 3 and out[pcs[1]].line == 7
    s.symbolize(pcs)
    assert s.runs == 1  # answered from the cache
    s.symbolize([pcs[0]], return_address=False)  # a different lookup address: asked again
    assert s.runs == 2


def test_symbolize_unknown_pc_and_missing_debug_info_degrade_to_none(small_so):
    _, lib, nodebug = small_so
    pn = nodebug.at_a()
    locs = sz.symbolize_pcs([0x10, pn])
    assert locs[0x10].file is None and locs[0x10].line is None
    assert locs[pn].file is None and locs[pn].line is None


def test_symbolize_report_adds_file_and_line_next_to_each_pc(small_so):
    d, lib, _ = small_so
    pa, pb = lib.at_a(), lib.at_b()
    report = {"kernel": "k", "diagnostics": [
        {"kind": "race", "site_pc": hex(pa), "other_pc": hex(pb), "count": 1},
        {"kind": "uninit", "site_pc": hex(pb), "count": 2},
        {"kind": "barrier_divergence", "file": "k.metal", "line": 5, "count": 1},
    ]}
    out = sz.symbolize_report(report)
    race, uninit, sched = out["diagnostics"]
    assert (race["file"], race["line"]) == (str(d / "small.c"), 3)
    assert (race["other_file"], race["other_line"]) == (str(d / "small.c"), 7)
    assert uninit["line"] == 7
    assert sched == {"kind": "barrier_divergence", "file": "k.metal", "line": 5, "count": 1}  # untouched
    assert "file" not in report["diagnostics"][0]  # the input is a copy
    sz.symbolize_report(report, inplace=True)
    assert report["diagnostics"][0]["line"] == 3


def test_symbolize_with_the_maps_of_a_finished_process(small_so):
    d, lib, _ = small_so
    pa = lib.at_a()
    maps = open("/proc/self/maps").read()
    # a real maps dump parses, and a different "process" (empty maps) knows nothing
    assert any(m.path == str(d / "libsmall x.so") for m in sz.parse_maps(maps))
    assert sz.symbolize_pcs([pa], maps_text=maps)[pa].line == 3
    assert sz.symbolize_pcs([pa], maps_text="")[pa].file is None


def test_parse_maps_handles_spaces_and_deleted():
    text = textwrap.dedent("""\
        7f0000000000-7f0000001000 r--p 00000000 fd:01 100  /tmp/a b/lib x.so
        7f0000001000-7f0000002000 r-xp 00001000 fd:01 100  /tmp/a b/lib x.so
        7f0000010000-7f0000011000 r--p 00000000 fd:01 101  /tmp/gone.so (deleted)
        7ffc00000000-7ffc00021000 rw-p 00000000 00:00 0    [stack]
        """)
    ms = sz.parse_maps(text)
    assert [m.path for m in ms] == ["/tmp/a b/lib x.so", "/tmp/a b/lib x.so", "/tmp/gone.so"]
    assert ms[1].offset == 0x1000 and ms[1].start == 0x7F0000001000


def test_symbolize_without_llvm_symbolizer_degrades_to_none(small_so, monkeypatch):
    _, lib, _ = small_so
    monkeypatch.setattr(sz, "find_symbolizer", lambda: None)
    pa = lib.at_a()
    out = sz.symbolize_report({"diagnostics": [{"site_pc": hex(pa)}]})
    assert out["diagnostics"][0]["file"] is None and out["diagnostics"][0]["line"] is None
    assert "llvm-symbolizer not found" in out["symbolizer_error"]


def test_find_symbolizer_finds_a_working_tool():
    tool = sz.find_symbolizer()
    assert tool is not None
    assert "LLVM" in subprocess.run([tool, "--version"], capture_output=True, text=True).stdout


# ---------------------------------------------------------------------------------------
# Overhead
# ---------------------------------------------------------------------------------------
def test_overhead_per_access(build, capsys):
    p = subprocess.run([str(build / "driver"), "bench"], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    bench = json.loads(p.stdout)["bench"]
    with capsys.disabled():
        print("\nns per instrumented access (loop baseline without callbacks: "
              f"{bench['load_no_dispatch']['baseline_ns']:.2f} ns; 'overhead' = total - baseline)")
        for k, v in bench.items():
            print(f"  {k:46s} {v['ns_per_access']:7.2f} ns   overhead {v['overhead_ns']:7.2f} ns")
    # The fast paths must stay fast: an access outside every region, and one inside a buffer that
    # needs only the bounds check. (Generous limits: this guards against an order of magnitude, not noise.)
    assert bench["load_no_dispatch"]["ns_per_access"] < 20
    assert bench["load_out_of_region"]["ns_per_access"] < 25
    assert bench["store_out_of_region"]["ns_per_access"] < 25
    assert bench["device_load_in_region_bounds_only"]["ns_per_access"] < 40
    assert bench["device_load_in_region_all"]["ns_per_access"] < 400
    assert bench["arena_store_all"]["ns_per_access"] < 400
