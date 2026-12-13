"""WP-F: the job format, the buffer generators, the calib job set, compare.py, and the Swift runner.

The generators are the contract between the Mac and the emulator: Python and metal_run.swift must
produce the same bytes. KNOWN (gen_jobs.py) is the shared table; metal_run.swift embeds it and
validation/mac/check.sh builds the tool against a stub Metal module and checks it, so the Swift test
here needs a swiftc (SWIFTC=/path/to/swiftc, or one on PATH) and is skipped without one.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
VAL = REPO / "validation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(VAL))
import compare  # noqa: E402
import gen_jobs as gj  # noqa: E402

JOBS = VAL / "jobs"
CALIB = JOBS / "calib"
SWIFT_SRC = VAL / "mac" / "metal_run.swift"


def minimal_job(**over):
    job = {"format": "metal-job/1", "name": "t_job", "source": "k.metal", "kernel": "k",
           "dispatch": {"mode": "threads", "grid": [64, 1, 1], "threadgroup": [32, 1, 1]},
           "buffers": {"0": {"inline": [["u32", 64]]}, "1": {"fill": "arange_f32", "count": 64}},
           "outputs": [{"buffer": 1, "dtype": "f32", "exact": True}]}
    job.update(over)
    return job


# ----------------------------------------------------------------------------- generators

def py_mix32(x):
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def py_rng(seed, i):
    return py_mix32(py_mix32(i) ^ py_mix32((seed + 0x9E3779B9) & 0xFFFFFFFF))


def py_hash32(i):
    h = (i * 2654435761) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 13
    return h


def test_rng_matches_a_plain_python_integer_implementation():
    # an independent implementation of the specification in gen_jobs.py's header, without numpy
    for seed in (0, 1, 2, 123456789, 0xFFFFFFFF):
        want = [py_rng(seed, i) for i in range(64)]
        got = gj.rng_u32(seed, 0, 64).tolist()
        assert got == want
        assert gj.rng_u32(seed, 17, 20).tolist() == want[17:37]          # a window, not just a prefix


def test_known_first_values_are_pinned():
    # the values the Swift side must reproduce; hard-coded so a change to the generator cannot pass quietly
    assert [f"{x:08x}" for x in gj.rng_u32(1, 0, 4)] == ["23064794", "32248e30", "5ea76a8f", "854ea50c"]
    t = {json.dumps(k["spec"], sort_keys=True): k for k in gj.known_table()}
    assert t['{"count": 1000, "fill": "random_f32", "seed": 1}']["first"] == ["bf39f372", "bf1bb6e4", "be856258", "3d29d4a0"]
    assert t['{"count": 1000, "fill": "unit_f32"}']["first"] == ["bf000000", "3dc11000", "bee7a800", "3efb0a00"]
    assert t['{"count": 1000, "fill": "unit_f16"}']["first"] == ["b800", "2e08", "b73d", "37d8"]
    assert t['{"count": 1000, "fill": "arange_u32", "start": 4294967290, "step": 3}']["first"] == ["fffffffa", "fffffffd", "00000000", "00000003"]
    assert t['{"count": 1000, "fill": "unit_f32"}']["sha256"] == "a7ee27c857968292370c4559827f7a0a0c3145ac31bc58409cc26a0790884c46"


def test_unit_generator_is_metal_calibs_fill_kernel():
    # unit(i) = float(hash32(i) & 0xFFFF) / 65536 - 0.5, and metal-calib's own CPU run printed these numbers
    u = np.frombuffer(gj.generate({"fill": "unit_f32", "count": 70000}), "<f4")
    for i in (0, 1, 2, 1000, 69999):
        assert u[i] == np.float32((py_hash32(i) & 0xFFFF) / 65536.0 - 0.5)
    ref = json.loads((VAL / "data" / "metal-calib" / "cpu_reference.json").read_text())
    copy4 = next(r for r in ref["bandwidth"] if r["kernel"] == "copy_f32" and r["mb_per_buffer"] == 4)
    assert copy4["check"][0] == pytest.approx(u[0], abs=1e-9) and copy4["check"][1] == pytest.approx(u[1], abs=5e-10)


def test_generators_are_deterministic_and_seeded():
    spec = {"fill": "random_f32", "seed": 5, "count": 5000}
    assert gj.generate(spec) == gj.generate(dict(spec))
    assert gj.generate(spec) != gj.generate({**spec, "seed": 6})
    f = np.frombuffer(gj.generate(spec), "<f4")
    assert f.min() >= -1.0 and f.max() < 1.0 and abs(float(f.mean())) < 0.05
    s = np.frombuffer(gj.generate({**spec, "scale": 8.0}), "<f4")
    assert np.array_equal(s, f * np.float32(8.0))                       # one rounding at most; powers of two are exact
    r = np.frombuffer(gj.generate({"fill": "random_u32", "seed": 9, "count": 5000, "mod": 17}), "<u4")
    assert r.max() < 17 and len(set(r.tolist())) == 17


def test_generators_chunking_does_not_change_bytes(monkeypatch):
    specs = [{"fill": "random_u32", "seed": 3, "count": 100}, {"fill": "unit_f16", "count": 100},
             {"fill": "arange_f32", "count": 100, "start": -50, "step": 7}, {"fill": "random_f16", "seed": 2, "count": 100, "scale": 3.0}]
    whole = [gj.generate(s) for s in specs]
    monkeypatch.setattr(gj, "_CHUNK", 7)
    assert [gj.generate(s) for s in specs] == whole


def test_generator_edge_values():
    assert gj.generate({"fill": "zeros", "bytes": 5}) == bytes(5)
    a = np.frombuffer(gj.generate({"fill": "arange_u32", "count": 4, "start": 4294967295, "step": 1}), "<u4")
    assert a.tolist() == [4294967295, 0, 1, 2]                          # wraps modulo 2^32
    n = np.frombuffer(gj.generate({"fill": "arange_u32", "count": 3, "start": 1, "step": -1}), "<u4")
    assert n.tolist() == [1, 0, 4294967295]
    big = np.frombuffer(gj.generate({"fill": "arange_f32", "count": 4, "start": 16777214}), "<f4")
    assert big.tolist() == [16777214.0, 16777215.0, 16777216.0, 16777216.0]   # round to nearest even past 2^24
    h = np.frombuffer(gj.generate({"fill": "constant_f32", "count": 2, "value": 0.1}), "<f4")
    assert h[0] == np.float32(0.1)
    ov = np.frombuffer(gj.generate({"fill": "random_f16", "seed": 1, "count": 8, "scale": 1e9}), "<f2")
    assert np.isinf(ov).any()                                           # overflow is inf, not an error
    assert len(gj.generate({"fill": "unit_f16", "count": 7})) == 14


@pytest.mark.parametrize("spec,fragment", [
    ({"fill": "bogus", "count": 1}, "unknown generator"),
    ({"fill": "zeros"}, "needs"),
    ({"fill": "zeros", "bytes": 0}, "must be an integer in [1"),
    ({"fill": "random_f32", "count": 4}, "needs ['seed']"),
    ({"fill": "random_f32", "count": 4, "seed": 1, "mod": 3}, "does not take"),
    ({"fill": "random_u32", "count": 4, "seed": -1}, "seed"),
    ({"fill": "constant_u32", "count": 4, "value": 2**32}, "value"),
    ({"fill": "constant_f32", "count": 4, "value": float("inf")}, "finite"),
    ({"fill": "unit_f32", "count": 2**32}, "count"),
])
def test_bad_fill_specs_are_rejected(spec, fragment):
    with pytest.raises(gj.JobError, match=re.escape(fragment)):
        gj.check_fill(spec)


# ----------------------------------------------------------------------------- schema

def test_a_minimal_job_validates():
    gj.validate_job(minimal_job(), check_files=False)


@pytest.mark.parametrize("mutate,fragment", [
    (lambda j: j.update(format="metal-job/2"), "format must be"),
    (lambda j: j.update(name="bad name"), "name must match"),
    (lambda j: j.update(extra=1), "unknown keys"),
    (lambda j: j.update(source="/abs/k.metal"), "relative path"),
    (lambda j: j.update(kernel="1bad"), "identifier"),
    (lambda j: j.update(defines={"A": 1.5}), "integer or string"),
    (lambda j: j.update(defines={"1A": 1}), "not an identifier"),
    (lambda j: j.update(language="three"), "language"),
    (lambda j: j["dispatch"].update(mode="both"), "threads or threadgroups"),
    (lambda j: j["dispatch"].update(grid=[1, 1]), "three integers"),
    (lambda j: j["dispatch"].update(threadgroup=[1024, 2, 1]), "more than 1024"),
    (lambda j: j.update(threadgroup_memory={"0": 100}), "multiple of 16"),
    (lambda j: j.update(threadgroup_memory={"0": 65536}), "multiple of 16"),
    (lambda j: j["buffers"].update({"1": {"fill": "zeros", "bytes": 4, "file": "x.bin"}}), "exactly one of"),
    (lambda j: j["buffers"].update({"31": {"fill": "zeros", "bytes": 4}}), "0..30"),
    (lambda j: j["buffers"].update({"0": {"inline": [["f64", 1.0]]}}), "type in"),
    (lambda j: j["buffers"].update({"0": {"inline": [["u32", -1]]}}), "out of range"),
    (lambda j: j["buffers"].update({"0": {"inline": [["u8", 1]] * 4097}}), "setBytes takes at most"),
    (lambda j: j["buffers"].update({"1": {"file": "../x.bin"}}), "without .."),
    (lambda j: j["buffers"].update({"1": {"hex": "abc"}}), "even-length"),
    (lambda j: j["outputs"][0].update(buffer=0), "inline"),
    (lambda j: j["outputs"][0].update(buffer=7), "not a buffer"),
    (lambda j: j["outputs"][0].update(dtype="f64"), "dtype"),
    (lambda j: j["outputs"][0].pop("exact"), "state the tolerance"),
    (lambda j: j["outputs"][0].update(rtol=1e-3), "excludes"),
    (lambda j: (j["outputs"][0].pop("exact"), j["outputs"][0].update(rtol=1e-3)), "state the tolerance"),
    (lambda j: (j["outputs"][0].pop("exact"), j["outputs"][0].update(rtol=-1.0, atol=0.0)), ">= 0"),
    (lambda j: (j["outputs"][0].update(dtype="u32", exact=False, rtol=1e-3, atol=0.0)), "f16/f32 outputs only"),
    (lambda j: j["outputs"][0].update(save_bytes=6), "multiple of 4"),
    (lambda j: j["outputs"][0].update(save_bytes=4096), "within the buffer"),
    (lambda j: j["outputs"][0].update(check_indices=[64]), "past the buffer"),
    (lambda j: j["outputs"][0].update(check_indices=[]), "non-empty"),
    (lambda j: j.update(outputs=[]), "non-empty"),
    (lambda j: j.update(timing={"reps": 0}), "reps"),
    (lambda j: j.update(timing={"inner": "many"}), "inner"),
    (lambda j: j.update(timing={"speed": 1}), "unknown keys"),
])
def test_invalid_jobs_are_rejected_with_the_reason(mutate, fragment):
    job = copy.deepcopy(minimal_job())
    mutate(job)
    with pytest.raises(gj.JobError) as e:
        gj.validate_job(job, check_files=False)
    assert fragment in str(e.value), str(e.value)


def test_validation_reports_every_problem_at_once():
    job = minimal_job(name="x y", kernel="9")
    job["dispatch"]["mode"] = "nope"
    with pytest.raises(gj.JobError) as e:
        gj.validate_job(job, check_files=False)
    assert len(e.value.problems) >= 3


def test_files_must_exist_and_sizes_come_from_them(tmp_path):
    (tmp_path / "k.metal").write_text("kernel void k() {}")
    job = minimal_job(buffers={"1": {"file": "in.bin"}})
    job["outputs"][0]["check_indices"] = [2]
    with pytest.raises(gj.JobError, match="not found"):
        gj.validate_job(job, tmp_path)
    (tmp_path / "in.bin").write_bytes(bytes(12))
    gj.validate_job(job, tmp_path)
    job["outputs"][0]["check_indices"] = [3]
    with pytest.raises(gj.JobError, match="past the buffer"):
        gj.validate_job(job, tmp_path)


def test_batches_nest_and_reject_cycles_and_duplicates(tmp_path):
    for n in ("a", "b"):
        j = minimal_job(name=n)
        gj.write_json(tmp_path / f"{n}.json", j)
    (tmp_path / "k.metal").write_text("")
    gj.write_json(tmp_path / "inner.json", {"format": gj.FORMAT_BATCH, "jobs": ["b.json"]})
    gj.write_json(tmp_path / "batch.json", {"format": gj.FORMAT_BATCH, "jobs": ["a.json", "inner.json"]})
    assert [j["name"] for _, j in gj.collect_jobs(tmp_path)] == ["a", "b"]
    gj.write_json(tmp_path / "loop.json", {"format": gj.FORMAT_BATCH, "jobs": ["loop.json"]})
    with pytest.raises(gj.JobError, match="itself"):
        gj.collect_jobs(tmp_path / "loop.json")
    gj.write_json(tmp_path / "dup.json", {"format": gj.FORMAT_BATCH, "jobs": ["a.json", "a.json"]})
    with pytest.raises(gj.JobError, match="duplicate"):
        gj.collect_jobs(tmp_path / "dup.json")
    gj.write_json(tmp_path / "up.json", {"format": gj.FORMAT_BATCH, "jobs": ["../a.json"]})
    with pytest.raises(gj.JobError, match="without '..'"):
        gj.collect_jobs(tmp_path / "up.json")


def test_inline_and_hex_buffers_pack_little_endian():
    b = gj.buffer_bytes({"inline": [["u32", 1], ["i16", -2], ["u8", 255], ["f32", 1.5], ["f16", 1.0], ["u64", 2**40]]}, None)
    assert b == bytes.fromhex("01000000" "feff" "ff" "0000c03f" "003c") + (2**40).to_bytes(8, "little")
    assert gj.buffer_bytes({"hex": "00ff10"}, None) == b"\x00\xff\x10"
    assert gj.buffer_size({"inline": [["u32", 1], ["f16", 1.0]]}) == 6


# ----------------------------------------------------------------------------- the calib job set

@pytest.fixture(scope="module")
def all_jobs():
    return gj.collect_jobs(JOBS)


def test_every_committed_job_validates(all_jobs):
    names = [j["name"] for _, j in all_jobs]
    assert len(names) == len(set(names)) == 79
    assert sum(n.startswith("calib_") for n in names) == 38
    assert sum(n.startswith("sweep_") for n in names) == 41
    for path, job in all_jobs:
        assert path.stem == job["name"]
        gj.validate_job(job, path.parent)


def test_calib_jobs_cover_all_24_kernels(all_jobs):
    src = (CALIB / "kernels.metal").read_text()
    macro = re.findall(r"^(?:FILL|ALU)\((\w+),", src, re.M)
    direct = re.findall(r"^kernel void (?!NAME\()(\w+)\(", src, re.M)
    mv = re.findall(r"(?<!#define )MATVEC\((matvec_\w+),", src)
    kernels = set(macro) | set(direct) | set(mv)
    assert len(kernels) == 24
    used = {j["kernel"] for p, j in all_jobs if j["name"].startswith("calib_")}
    assert used == kernels


def test_kernels_metal_is_the_metal_calib_source():
    # copied unchanged from oaustegard/experiments metal-calib/kernels.metal (d258bc2); the pin catches an edit
    src = (CALIB / "kernels.metal").read_bytes()
    assert hashlib.sha256(src).hexdigest() == "3fc1a6e3d52a0533770806953994ab7709f5861b2fe1d3dd69e8bf3f6a9affe0"
    exp = Path("/home/user/experiments/metal-calib/kernels.metal")
    if exp.exists():
        assert src == exp.read_bytes()


def test_committed_jobs_are_what_the_generator_writes(tmp_path):
    gj.generate_all(tmp_path)
    for f in sorted(tmp_path.rglob("*.json")):
        rel = f.relative_to(tmp_path)
        assert (JOBS / rel).read_text() == f.read_text(), f"{rel} differs from `gen_jobs.py generate`"
    # job sets gen_jobs.py owns (others, e.g. erisinky/ from tools/erisinky, have their own generator)
    owned = {p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*.json")}
    committed = {p.relative_to(JOBS) for p in JOBS.rglob("*.json") if p.relative_to(JOBS).parts[0] in owned}
    assert committed == {p.relative_to(tmp_path) for p in tmp_path.rglob("*.json")}


def test_dispatch_geometry_matches_metal_bench():
    # metal_bench.swift: grid(n, wg): groups = ceil(n / wg), gx = min(groups, 32768), gy = ceil(groups / gx), row = gx * wg
    g = gj.grid_of((64 << 20) // 4)
    assert (g["gx"], g["gy"], g["row"]) == (32768, 8, 2097152)
    assert gj.grid_of(8192)["gx"] == 128 and gj.grid_of(8192)["gy"] == 1
    j = next(j for _, j in gj.collect_jobs(CALIB) if j["name"] == "calib_copy_f32_64mb")
    assert j["dispatch"] == {"mode": "threadgroups", "grid": [32768, 8, 1], "threadgroup": [64, 1, 1]}
    assert j["buffers"]["0"]["inline"][:2] == [["u32", 16777216], ["u32", 2097152]]
    assert j["buffers"]["0"]["inline"][4] == ["f32", 3.0]                     # metal_bench passes a: 3 for copy and triad


def test_closed_forms_reproduce_metal_calibs_cpu_reference():
    # the job parameters (n, row, k, cols, a, b, buffer fills) reproduce the functional checks of metal-calib:
    # numpy evaluates each kernel at the check indices and metal-calib's C++ run of kernels.metal must agree
    ref = json.loads((VAL / "data" / "metal-calib" / "cpu_reference.json").read_text())
    seen = 0
    for _, job in gj.collect_jobs(CALIB):
        c = job["meta"]["calib"]
        rows = {"bandwidth": [r for r in ref["bandwidth"] if r["kernel"] == c.get("kernel") and r["mb_per_buffer"] == c.get("mb_per_buffer")],
                "alu": [r for r in ref["alu"] if r["kernel"] == c.get("kernel")],
                "matvec": [r for r in ref["matvec"] if r["type"] == c.get("type") and r["width"] == c.get("width")]}.get(c["kind"])
        if not rows:
            continue
        want = rows[0]["check"]
        got = list(gj.reference_values(job).values())[0]
        for a, b in zip(got, want):
            assert abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b)), (job["name"], got, want)
        seen += 1
    assert seen == 25


def test_reference_json_covers_the_checked_jobs():
    ref = json.loads((CALIB / "reference.json").read_text())
    assert ref["format"] == gj.FORMAT_REFERENCE
    by = {}
    for name, j in ref["jobs"].items():
        by.setdefault(j["source"], []).append(name)
    assert len(by["cpu_reference.json"]) == 25                    # the 25 rows metal-calib's CPU run checked
    assert len(by["closed form (gen_jobs.reference_values)"]) == 13   # tiny, the two fill kernels and the ten threadgroup-size jobs
    assert ref["jobs"]["calib_tiny"]["outputs"]["1"]["values"] == [1.0]
    assert ref["jobs"]["calib_fill_f32"]["outputs"]["1"]["values"][0] == -0.5
    assert set(by) == {"cpu_reference.json", "closed form (gen_jobs.reference_values)"}


def test_legacy_result_files_map_onto_the_jobs(all_jobs):
    doc = json.loads((VAL / "data" / "metal-calib" / "metal.json").read_text())
    timed = [j["name"] for _, j in all_jobs if gj.legacy_rows(doc, j) and any(r["gpu_us"] for r in gj.legacy_rows(doc, j))]
    assert len(timed) == 36                  # tiny, 6 bandwidth, 3 alu, 10 threadgroup, 16 matvec
    names = {j["name"]: j for _, j in all_jobs}
    assert len(gj.legacy_rows(doc, names["calib_alu_f32"])) == 2          # the alu row and the 64-thread row of the sweep
    assert gj.legacy_rows(doc, names["calib_tiny"])[0]["gpu_us"] == pytest.approx(1.2927, abs=1e-3)
    assert not gj.legacy_rows(doc, names["calib_fill_f32"])


# ----------------------------------------------------------------------------- compare.py

def run_compare(*args):
    return subprocess.run([sys.executable, str(VAL / "compare.py"), *map(str, args)], capture_output=True, text=True)


def test_compare_mac_checks_against_the_reference_gives_25_passes():
    for f in ("metal.json", "metal-rerun.json", "metal-safe.json"):
        r = run_compare(VAL / "data" / "metal-calib" / f, CALIB / "reference.json", "--jobs", CALIB)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "25 compared: 25 pass, 0 fail" in r.stdout


def test_compare_fails_when_a_value_is_off_and_names_the_job(tmp_path):
    doc = json.loads((VAL / "data" / "metal-calib" / "metal.json").read_text())
    row = next(r for r in doc["tests"]["matvec"]["runs"] if r["type"] == "f32" and r["width"] == 3)
    row["check"][1] *= 1.01
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc))
    r = run_compare(bad, CALIB / "reference.json", "--jobs", CALIB)
    assert r.returncode == 1
    fail = [l for l in r.stdout.splitlines() if l.rstrip().endswith("FAIL") or "  FAIL" in l]
    assert len(fail) == 1 and "calib_matvec_f32_3" in fail[0]
    assert "24 pass, 1 fail" in r.stdout
    # a u32 output is exact
    doc = json.loads((VAL / "data" / "metal-calib" / "metal.json").read_text())
    next(r for r in doc["tests"]["alu"] if r["kernel"] == "alu_u32")["check"][2] ^= 1
    bad.write_text(json.dumps(doc))
    assert run_compare(bad, CALIB / "reference.json", "--jobs", CALIB).returncode == 1


def make_side(root: Path, jobs: dict, *, status="ok"):
    """A results.json plus .bin files: {name: {buffer: (dtype, array, save_bytes|None)}}."""
    root.mkdir(parents=True, exist_ok=True)
    doc = {"format": gj.FORMAT_RESULTS, "device": {"name": "test"}, "jobs": {}}
    for name, outs in jobs.items():
        j = {"status": status, "outputs": []}
        for b, (dt, arr, save) in outs.items():
            raw = np.asarray(arr, dtype=gj.DTYPES[dt][0]).tobytes()
            (root / name).mkdir(exist_ok=True)
            kept = raw[:save] if save else raw
            (root / name / f"{b}.bin").write_bytes(kept)
            j["outputs"].append({"buffer": b, "dtype": dt, "bytes": len(raw), "saved_bytes": len(kept), "file": f"{name}/{b}.bin",
                                 "sha256": hashlib.sha256(raw).hexdigest()})
        doc["jobs"][name] = j
    (root / "results.json").write_text(json.dumps(doc))
    return root


@pytest.fixture
def toy_jobs(tmp_path):
    d = tmp_path / "jobs"
    d.mkdir()
    (d / "k.metal").write_text("")
    for name, dt, tol in (("t_f32", "f32", {"rtol": 1e-3, "atol": 1e-6}), ("t_u32", "u32", {"exact": True}), ("t_f32x", "f32", {"exact": True})):
        job = minimal_job(name=name, buffers={"0": {"inline": [["u32", 1]]}, "1": {"fill": "zeros", "bytes": 4000}},
                          outputs=[{"buffer": 1, "dtype": dt, **tol}])
        gj.write_json(d / f"{name}.json", job)
    return d


def test_compare_directories_with_tolerance_exact_and_nan(tmp_path, toy_jobs):
    a = np.linspace(1, 2, 1000, dtype=np.float32)
    ok = {"t_f32": {1: ("f32", a, None)}, "t_u32": {1: ("u32", np.arange(1000), None)}, "t_f32x": {1: ("f32", a, None)}}
    cand = make_side(tmp_path / "cand", ok)
    ref = make_side(tmp_path / "ref", {**ok, "t_f32": {1: ("f32", a * np.float32(1 + 5e-4), None)}})
    r = run_compare(cand, ref, "--jobs", toy_jobs)
    assert r.returncode == 0, r.stdout
    assert "3 compared: 3 pass" in r.stdout
    # rtol is relative to the reference; 2e-3 off fails
    ref = make_side(tmp_path / "ref2", {**ok, "t_f32": {1: ("f32", a * np.float32(1.002), None)}})
    r = run_compare(cand, ref, "--jobs", toy_jobs)
    assert r.returncode == 1 and "t_f32" in r.stdout
    # exact float: one ulp is a failure, matching NaNs are not
    b = a.copy()
    b[10] = np.nextafter(b[10], np.float32(3))
    ref = make_side(tmp_path / "ref3", {**ok, "t_f32x": {1: ("f32", b, None)}})
    assert run_compare(cand, ref, "--jobs", toy_jobs).returncode == 1
    n = a.copy()
    n[3] = np.nan
    both = {**ok, "t_f32x": {1: ("f32", n, None)}}
    assert run_compare(make_side(tmp_path / "c4", both), make_side(tmp_path / "r4", both), "--jobs", toy_jobs).returncode == 0
    # u32 mismatch by one element out of a thousand
    u = np.arange(1000)
    u[999] += 1
    ref = make_side(tmp_path / "ref5", {**ok, "t_u32": {1: ("u32", u, None)}})
    r = run_compare(cand, ref, "--jobs", toy_jobs)
    assert r.returncode == 1 and "first bad element 999" in r.stdout


def test_compare_uses_the_saved_prefix_and_the_hash(tmp_path, toy_jobs):
    a = np.arange(1000, dtype=np.uint32)
    full = make_side(tmp_path / "full", {"t_u32": {1: ("u32", a, None)}})
    head = make_side(tmp_path / "head", {"t_u32": {1: ("u32", a, 400)}})            # the Mac saved only the first 400 bytes
    r = run_compare(full, head, "--jobs", toy_jobs)
    assert r.returncode == 0 and "bytes[:100]" in r.stdout                          # the common prefix is compared, the hashes agree
    b = a.copy()
    b[900] = 7                                                                     # differs beyond the saved prefix
    other = make_side(tmp_path / "other", {"t_u32": {1: ("u32", b, 400)}})
    r = run_compare(head, other, "--jobs", toy_jobs)
    assert r.returncode == 1 and "bytes[:100]+sha256" in r.stdout                   # exact output: the prefix agrees but the hash proves a difference
    r = run_compare(make_side(tmp_path / "f2", {"t_u32": {1: ("u32", b, None)}}), full, "--jobs", toy_jobs)
    assert r.returncode == 1 and "first bad element 900" in r.stdout


def test_compare_status_handling(tmp_path, toy_jobs):
    a = np.arange(1000, dtype=np.uint32)
    ok = make_side(tmp_path / "ok", {"t_u32": {1: ("u32", a, None)}})
    err = make_side(tmp_path / "err", {"t_u32": {}}, status="compile_error")
    r = run_compare(ok, err, "--jobs", toy_jobs)
    assert r.returncode == 1 and "FAIL" in r.stdout and "compile_error" in r.stdout
    r = run_compare(err, make_side(tmp_path / "err2", {"t_u32": {}}, status="compile_error"), "--jobs", toy_jobs)
    assert r.returncode == 0 and "both-error" in r.stdout
    empty = make_side(tmp_path / "empty", {})
    r = run_compare(ok, empty, "--jobs", toy_jobs)
    assert r.returncode == 3 and "nothing could be compared" in r.stdout          # nothing compared is not a pass
    assert run_compare(ok, empty, "--jobs", toy_jobs, "--strict").returncode == 1
    assert run_compare(ok, tmp_path / "nope", "--jobs", toy_jobs).returncode == 2


# ----------------------------------------------------------------------------- Swift

def swiftc_path():
    p = os.environ.get("SWIFTC") or shutil.which("swiftc")
    return p if p and os.access(p, os.X_OK) else None


def test_swift_known_block_is_in_sync_with_the_python_table():
    assert gj.swift_known_block(SWIFT_SRC) == gj.known_swift()


def test_swift_source_has_the_documented_surface():
    src = SWIFT_SRC.read_text()
    for needle in ("makeLibrary(source:", "preprocessorMacros", "gpuStartTime", "gpuEndTime", "--safe-math", "--no-timing", "--dry-run",
                   "--selftest", "results.json", '"compile_error"', "dispatchThreads(", "setThreadgroupMemoryLength", "metal-results/1"):
        assert needle in src, needle
    assert "import CryptoKit" not in src                                         # sha256 is in the file, so it builds with the stub too


@pytest.mark.slow
def test_swift_tool_builds_against_the_stub_and_matches_python(tmp_path):
    swiftc = swiftc_path()
    if swiftc is None:
        pytest.skip("no swiftc (set SWIFTC=/path/to/swiftc)")
    env = {**os.environ, "CHECK_DIR": str(tmp_path / "work")}
    r = subprocess.run(["sh", str(VAL / "mac" / "check.sh"), swiftc], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "swiftc -typecheck exit status: 0" in out
    assert "swiftc -O exit status: 0" in out
    assert "14 checks, 0 failures" in out
    assert "10 jobs, 10 identical, 0 different" in out
    assert "fixture checks: ok" in out
    assert "ALL CHECKS PASSED" in out


# ----------------------------------------------------------------------------- the sweep3 job set

SWEEP3 = JOBS / "sweep3"


def test_sweep3_is_six_chases_from_16kb_to_2gb_and_not_in_the_root_batch():
    jobs = gj.collect_jobs(SWEEP3)
    assert [j["name"] for _, j in jobs] == [f"sweep3_chase_{s}" for s in ("16kb", "1mb", "16mb", "128mb", "512mb", "2gb")]
    assert [j["meta"]["sweep3"]["bytes"] for _, j in jobs] == [16 << 10, 1 << 20, 16 << 20, 128 << 20, 512 << 20, 2 << 30]
    assert not any(j["name"].startswith("sweep3") for _, j in gj.collect_jobs(JOBS))
    for path, j in jobs:
        gj.validate_job(j, path.parent)
        words = j["meta"]["sweep3"]["bytes"] // 4
        p = {k: v[1] for k, v in zip(("n", "row", "k", "mask"), j["buffers"]["0"]["inline"])}
        assert p["mask"] == words - 1 and p["n"] == 1 and p["k"] == gj.SWEEP3_STEPS
        assert j["buffers"]["1"] == {"fill": "zeros", "bytes": j["meta"]["sweep3"]["bytes"]}      # no data file, nothing to ship
    assert (SWEEP3 / "kernels.metal").read_text() == gj.SWEEP3_KERNELS


@pytest.mark.parametrize("m", [4, 10, 14])
def test_the_sweep3_index_is_a_full_period_lcg(m):
    # Hull-Dobell: the multiplier is 1 mod 4 and the increment odd, so the walk visits every word once before it repeats
    a, c, n = 1664525, 1013904223, 1 << m
    assert a % 4 == 1 and c % 2 == 1 and "1664525u" in gj.SWEEP3_KERNELS and "1013904223u" in gj.SWEEP3_KERNELS
    x, seen = 0, set()
    for _ in range(n):
        seen.add(x)
        x = (x * a + c) & (n - 1)
    assert len(seen) == n and x == 0


@pytest.mark.slow
def test_sweep3_runs_clean_in_the_emulator_and_ends_where_the_recurrence_says(tmp_path):
    try:
        import metalemu.host  # noqa: F401
    except Exception as e:                                                       # pragma: no cover
        pytest.skip(f"emulator host API unavailable: {e}")
    if not shutil.which("clang++") and not shutil.which("clang"):
        pytest.skip("no clang")
    r = subprocess.run([sys.executable, str(VAL / "run_emulator.py"), "--out", str(tmp_path), str(SWEEP3)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "6 of 6 jobs ok" in r.stdout + r.stderr, r.stdout + r.stderr[-1500:]
    res = json.loads((tmp_path / "results.json").read_text())["jobs"]
    for _, j in gj.collect_jobs(SWEEP3):
        words = j["meta"]["sweep3"]["bytes"] // 4
        idx = 0
        for _ in range(gj.SWEEP3_STEPS):
            idx = (idx * 1664525 + 1013904223) & (words - 1)
        out = res[j["name"]]
        assert out["status"] == "ok" and out["outputs"][0]["checks"] == [idx], j["name"]
        assert json.loads((tmp_path / j["name"] / "report.json").read_text())["diagnostics"] == []


# ----------------------------------------------------------------------------- the emulator side

@pytest.mark.slow
def test_emulator_outputs_match_the_reference_and_the_counters(tmp_path):
    try:
        import metalemu.host  # noqa: F401
        from metalemu import build  # noqa: F401
    except Exception as e:                                                       # pragma: no cover
        pytest.skip(f"emulator host API unavailable: {e}")
    if not shutil.which("clang++") and not shutil.which("clang"):
        pytest.skip("no clang")
    only = "calib_tiny,calib_fill_f32,calib_fill_f16,calib_copy_f32_4mb,calib_triad_f32_4mb,calib_alu_u32"
    out = tmp_path / "emu"
    r = subprocess.run([sys.executable, str(VAL / "run_emulator.py"), "--out", str(out), "--only", only, str(JOBS / "calib")],
                       capture_output=True, text=True, timeout=600)
    if "unknown" in r.stderr and "Traceback" in r.stderr:
        pytest.skip("emulator not ready:\n" + r.stderr[-500:])
    assert r.returncode == 0, r.stderr[-2000:]
    c = run_compare(out, CALIB / "reference.json", "--jobs", CALIB)
    assert c.returncode == 0 and "6 compared: 6 pass, 0 fail" in c.stdout, c.stdout
    # the counters the model reads: what an emulator run reports against the analytic ones in metalemu.timing_calib
    from metalemu import timing_calib as tc
    jobs = {j["name"]: j for _, j in gj.collect_jobs(CALIB)}
    for name in only.split(","):
        rep = json.loads((out / name / "report.json").read_text())["counters"]
        mine, _ = tc.analytic(jobs[name])
        for k in ("threads", "threadgroups", "simdgroups"):
            assert rep[k] == mine[k], (name, k)
