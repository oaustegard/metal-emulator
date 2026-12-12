#!/usr/bin/env python3
"""Compare the outputs of two runs of the same job files, per job, with each job's tolerance.

    python3 validation/compare.py CANDIDATE REFERENCE [--jobs PATH] [--only a,b] [--strict] [--times]

A side is any of
  * an output directory of `metal_run` (Mac) or of validation/run_emulator.py (emulator):
    results.json plus <job>/<buffer>.bin;
  * a results.json file (the .bin files are looked up beside it);
  * a reference.json (validation/jobs/calib/reference.json): check values only;
  * a metal-calib result file (metal.json, metal-rerun.json ...): check values of the 25 rows it has.

Typical uses:
    compare.py out/emulator validation/results/2026-12-13-m5max       emulator against the Mac
    compare.py validation/results/2026-12-13-m5max --reference ...    (REFERENCE may be given as a flag)
    compare.py validation/data/metal-calib/metal.json validation/jobs/calib/reference.json

For each output the comparison uses the most it has on both sides: the saved bytes (up to the
shorter of the two), else the check values at the job's check_indices. An output with a tolerance
`exact` must match bit for bit (two NaNs are equal); otherwise |a - b| <= atol + rtol * |b| with b the
REFERENCE value. A job that errored on one side and not the other, or with different statuses, fails;
the same error status on both sides passes (the emulator agrees with the Mac that it does not compile).

Exit status: 0 every compared output passes; 1 some output differs; 2 bad usage or unreadable input;
3 nothing could be compared.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_jobs as gj  # noqa: E402


@dataclass
class OutData:
    buffer: int
    dtype: str | None = None
    data: bytes | None = None            # saved bytes (a prefix of the buffer when save_bytes cut it)
    nbytes: int | None = None            # full size of the buffer
    sha256: str | None = None
    check_indices: list | None = None
    checks: list | None = None

    def values_at(self, indices, dtype):
        """Values at element `indices` as a list (None where this side has no value)."""
        out = []
        known = dict(zip(self.check_indices or [], self.checks or []))
        isz = gj.DTYPES[dtype][1]
        for i in indices:
            if self.data is not None and (i + 1) * isz <= len(self.data):
                out.append(gj.decode(self.data[i * isz:(i + 1) * isz], dtype)[0].item())
            else:
                out.append(known.get(i))
        return out


@dataclass
class JobData:
    status: str = "ok"
    error: str | None = None
    outputs: dict = field(default_factory=dict)
    timing: dict | None = None


@dataclass
class Side:
    path: Path
    kind: str                            # outdir | reference | legacy
    jobs: dict = field(default_factory=dict)
    label: str = ""


def load_side(path: Path, jobdefs: dict[str, dict]) -> Side:
    path = Path(path)
    if path.is_dir():
        res = path / "results.json"
        if res.is_file():
            return _load_results(res, path)
        # a bare directory of <job>/<buffer>.bin
        side = Side(path, "outdir", label=str(path))
        for jd in sorted(p for p in path.iterdir() if p.is_dir()):
            if jd.name in jobdefs:
                outs = {}
                for o in jobdefs[jd.name]["outputs"]:
                    f = jd / f"{o['buffer']}.bin"
                    if f.is_file():
                        b = f.read_bytes()
                        outs[o["buffer"]] = OutData(o["buffer"], o["dtype"], b, None, gj.sha256_hex(b))
                side.jobs[jd.name] = JobData("ok", None, outs)
        return side
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise gj.JobError(f"cannot read: {e}", path) from e
    if doc.get("format") == gj.FORMAT_RESULTS:
        return _load_results(path, path.parent)
    if doc.get("format") == gj.FORMAT_REFERENCE:
        side = Side(path, "reference", label=f"{path.name} (reference values)")
        for name, j in doc["jobs"].items():
            side.jobs[name] = JobData("ok", None, {
                int(b): OutData(int(b), o["dtype"], None, None, None, o["check_indices"], o["values"])
                for b, o in j["outputs"].items()})
        return side
    if "tests" in doc or "backend" in doc:       # metal-calib result file
        side = Side(path, "legacy", label=f"{path.name} (metal-calib result)")
        for name, job in jobdefs.items():
            for row in gj.legacy_rows(doc, job):
                if row.get("check"):
                    o = job["outputs"][0]
                    side.jobs[name] = JobData("ok", None, {
                        o["buffer"]: OutData(o["buffer"], o["dtype"], None, None, None, o["check_indices"], row["check"])})
                    break
        return side
    raise gj.JobError("not a results.json, reference.json or metal-calib result", path)


def _load_results(res: Path, base: Path) -> Side:
    doc = json.loads(res.read_text())
    dev = doc.get("device", {})
    side = Side(res, "outdir", label=f"{base} ({dev.get('name', '?')})")
    for name, j in doc.get("jobs", {}).items():
        jd = JobData(j.get("status", "?"), j.get("error"), {}, j.get("timing"))
        for o in j.get("outputs", []):
            f = base / o["file"] if o.get("file") else None
            data = f.read_bytes() if f is not None and f.is_file() else None
            jd.outputs[o["buffer"]] = OutData(o["buffer"], o.get("dtype"), data, o.get("bytes"), o.get("sha256"),
                                              o.get("check_indices"), o.get("checks"))
        side.jobs[name] = jd
    return side


@dataclass
class Row:
    job: str
    buffer: int | str
    dtype: str
    basis: str
    n: int
    n_bad: int
    max_abs: float | None
    max_rel: float | None
    verdict: str                          # PASS FAIL SKIP BOTH-ERR
    note: str = ""


def _as_array(values, dtype):
    npdt, _, isf = gj.DTYPES[dtype]
    if isf:
        return np.array([np.nan if v is None else v for v in values], dtype=npdt)
    return np.array([-1 if v is None else v for v in values], dtype=np.int64).astype(npdt)


def compare_job(name, job, cand: JobData, ref: JobData) -> list[Row]:
    if cand.status != "ok" or ref.status != "ok":
        if cand.status == ref.status:
            return [Row(name, "-", "-", "status", 0, 0, None, None, "BOTH-ERR", f"both {cand.status}")]
        msg = f"candidate {cand.status}: {(cand.error or '')[:80]!r}; reference {ref.status}: {(ref.error or '')[:80]!r}"
        return [Row(name, "-", "-", "status", 0, 1, None, None, "FAIL", msg)]
    rows = []
    for o in job["outputs"]:
        b, dt = o["buffer"], o["dtype"]
        tol = gj.tolerance_of(o)
        c, r = cand.outputs.get(b), ref.outputs.get(b)
        if c is None or r is None:
            side = "candidate" if c is None else "reference"
            rows.append(Row(name, b, dt, "-", 0, 0, None, None, "SKIP", f"no output {b} in {side}"))
            continue
        res = basis = None
        if c.data is not None and r.data is not None:
            n = min(len(c.data), len(r.data)) // gj.DTYPES[dt][1]
            if n:
                res = gj.compare_arrays(gj.decode(c.data, dt)[:n], gj.decode(r.data, dt)[:n], dt, tol)
                basis = f"bytes[:{n}]"
                full = (c.nbytes is not None and c.nbytes == r.nbytes and len(c.data) == c.nbytes and len(r.data) == r.nbytes)
                if tol.get("exact") and c.sha256 and r.sha256 and c.nbytes == r.nbytes and c.sha256 != r.sha256 and not full and res["ok"]:
                    # the saved prefix matches but the whole buffer does not
                    res = {**res, "ok": False, "n_bad": 1}
                    basis += "+sha256"
        if res is None:
            idx = o.get("check_indices") or []
            cv, rv = c.values_at(idx, dt), r.values_at(idx, dt)
            pairs = [(a, b2) for a, b2 in zip(cv, rv) if a is not None and b2 is not None]
            if pairs:
                res = gj.compare_arrays(_as_array([p[0] for p in pairs], dt), _as_array([p[1] for p in pairs], dt), dt, tol)
                basis = f"{len(pairs)} checks"
        if res is None:
            rows.append(Row(name, b, dt, "-", 0, 0, None, None, "SKIP", "no bytes or check values on both sides"))
            continue
        extra = ""
        if res["n_bad"] and res["first_bad"] is not None:
            extra = f"first bad element {res['first_bad']}"
        rows.append(Row(name, b, dt, basis, res["n"], res["n_bad"], res["max_abs"], res["max_rel"],
                        "PASS" if res["ok"] else "FAIL", extra))
    return rows


def compare_sides(cand: Side, ref: Side, jobdefs: dict[str, dict], only=None, strict=False) -> list[Row]:
    rows: list[Row] = []
    names = [n for n in jobdefs if (only is None or n in only) and (n in cand.jobs or n in ref.jobs)]
    for n in names:
        if n not in cand.jobs or n not in ref.jobs:
            where = "candidate" if n not in cand.jobs else "reference"
            rows.append(Row(n, "-", "-", "-", 0, 1 if strict else 0, None, None, "FAIL" if strict else "SKIP", f"not in {where}"))
            continue
        rows += compare_job(n, jobdefs[n], cand.jobs[n], ref.jobs[n])
    return rows


def _fmt(x, w=9):
    return "-".rjust(w) if x is None else f"{x:.3g}".rjust(w)


def format_table(rows: list[Row]) -> str:
    head = f"{'job':<30} {'buf':>3} {'dtype':>5} {'basis':<16} {'compared':>9} {'bad':>6} {'max abs':>9} {'max rel':>9}  verdict"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r.job:<30} {str(r.buffer):>3} {r.dtype:>5} {r.basis:<16} {r.n:>9} {r.n_bad:>6} {_fmt(r.max_abs)} {_fmt(r.max_rel)}  {r.verdict}"
                     + (f"  {r.note}" if r.note else ""))
    return "\n".join(lines)


def summary(rows: list[Row]) -> tuple[str, int]:
    cnt = {v: sum(r.verdict == v for r in rows) for v in ("PASS", "FAIL", "SKIP", "BOTH-ERR")}
    compared = cnt["PASS"] + cnt["FAIL"] + cnt["BOTH-ERR"]
    line = f"{compared} compared: {cnt['PASS']} pass, {cnt['FAIL']} fail, {cnt['BOTH-ERR']} both-error; {cnt['SKIP']} skipped"
    if cnt["FAIL"]:
        return line, 1
    if compared == 0:
        return line + " (nothing could be compared)", 3
    return line, 0


def time_table(cand: Side, ref: Side, names) -> str:
    out = [f"{'job':<30} {'cand gpu us':>12} {'ref gpu us':>12} {'cand/ref':>9}"]
    for n in names:
        ct = (cand.jobs.get(n) or JobData()).timing
        rt = (ref.jobs.get(n) or JobData()).timing
        c = ct["gpu_us"]["median"] if ct else None
        r = rt["gpu_us"]["median"] if rt else None
        if c is not None or r is not None:
            ratio = c / r if c and r else None
            out.append(f"{n:<30} {_fmt(c, 12)} {_fmt(r, 12)} {_fmt(ratio)}")
    return "\n".join(out)


def load_jobdefs(path: Path) -> dict[str, dict]:
    return {j["name"]: j for _, j in gj.collect_jobs(path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="compare two runs of the same job files", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Typical uses:")[0])
    ap.add_argument("candidate")
    ap.add_argument("reference", nargs="?")
    ap.add_argument("--reference", dest="reference_flag", help="same as the second positional argument")
    ap.add_argument("--jobs", default=str(gj.JOBS_DIR), help="job file, batch or directory with the tolerances (default: validation/jobs)")
    ap.add_argument("--only", help="comma-separated job names")
    ap.add_argument("--strict", action="store_true", help="a job present on one side only is a failure")
    ap.add_argument("--times", action="store_true", help="also print the GPU time of both sides where they have one")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only failures and the summary")
    args = ap.parse_args(argv)
    ref_path = args.reference_flag or args.reference
    if not ref_path:
        ap.error("need a REFERENCE (second argument or --reference)")
    try:
        jobdefs = load_jobdefs(Path(args.jobs))
        cand = load_side(Path(args.candidate), jobdefs)
        ref = load_side(Path(ref_path), jobdefs)
    except gj.JobError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    only = set(args.only.split(",")) if args.only else None
    rows = compare_sides(cand, ref, jobdefs, only, args.strict)
    print(f"candidate: {cand.label}\nreference: {ref.label}")
    one_sided = [r for r in rows if r.verdict == "SKIP" and r.note.startswith("not in")]
    shown = [r for r in rows if r not in one_sided and (r.verdict != "PASS" or not args.quiet)]
    if shown:
        print(format_table(shown))
    if one_sided:
        print(f"({len(one_sided)} jobs on one side only, not shown; --strict makes that a failure)")
    line, code = summary(rows)
    print(line)
    if args.times:
        print(time_table(cand, ref, list(dict.fromkeys(r.job for r in rows if r.buffer != "-"))))
    return code


if __name__ == "__main__":
    sys.exit(main())
