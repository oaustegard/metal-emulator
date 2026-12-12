#!/usr/bin/env python3
"""Run job files through the emulator and write what metal_run.swift writes on the Mac.

    python3 validation/run_emulator.py [--out DIR] [--flavour checked|fast] [--only a,b] [--workers N] JOB|BATCH|DIR ...

Output layout, identical to validation/mac/metal_run.swift's so that compare.py can diff the two:
    DIR/results.json            per-job status, output hashes and check values (no timing: the emulator has no GPU)
    DIR/<job>/<buffer>.bin      each output buffer (the first save_bytes of it when the job says so)
    DIR/<job>/report.json       the dispatch report (counters, diagnostics): the input of metalemu.timing
A compile failure or a dispatch that cannot start is recorded as the job's status and the batch goes on.
Exit status: 0 every job ok, 3 some job did not run, 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gen_jobs as gj  # noqa: E402

OPS = False        # --ops: build with the operation-count pass; report.counters then has "ops" (one worker per dispatch)
CHECKS = "lines"   # MSL_TRACE_LINES: per-buffer distinct 128-byte lines in report.counters (the timing model input)


def _api():
    """(compile, Buffer): the public API of docs/DESIGN.md when metalemu exposes it, else build + host."""
    import metalemu as me
    if hasattr(me, "compile") and hasattr(me, "Buffer") and not OPS:
        return me.compile, me.Buffer
    from metalemu import build, host
    return (lambda src, flavour, defines: host.Library(build.compile(src, flavour=flavour, defines=defines, ops=OPS).path)), host.Buffer


_LIBRARIES: dict = {}     # (source, defines, flavour) -> library or the compile error: one module per distinct source


def run_job(job: dict, job_dir: Path, out_dir: Path, compile_fn, Buffer, flavour: str, workers: int | None) -> dict:
    res: dict = {"kernel": job["kernel"]}
    try:
        src = (job_dir / job["source"]).resolve()
        key = (str(src), json.dumps(job.get("defines") or {}, sort_keys=True), flavour)
        if key not in _LIBRARIES:
            try:
                _LIBRARIES[key] = compile_fn(src, flavour, job.get("defines") or None)
            except Exception as e:                  # CompileError carries the compiler's log in its message
                _LIBRARIES[key] = e
        lib = _LIBRARIES[key]
        if isinstance(lib, Exception):
            return {**res, "status": "compile_error", "error": str(lib)}
        d = job["dispatch"]
        bufs, keep = {}, {}
        for k, spec in job["buffers"].items():
            data = gj.buffer_bytes(spec, job_dir)
            if "inline" in spec or "hex" in spec:
                bufs[int(k)] = data                  # setBytes
            else:
                keep[int(k)] = bufs[int(k)] = Buffer.from_bytes(data)
        kw = {"threads" if d["mode"] == "threads" else "threadgroups": tuple(d["grid"]), "threadgroup": tuple(d["threadgroup"])}
        tgm = {int(k): v for k, v in job.get("threadgroup_memory", {}).items()}
        t0 = time.perf_counter()
        try:
            report = lib.dispatch(job["kernel"], buffers=bufs, threadgroup_memory=tgm or None, workers=workers, checks=CHECKS, **kw)
        except Exception as e:
            return {**res, "status": "runtime_error", "error": str(e)}
        wall_ms = (time.perf_counter() - t0) * 1000
        jd = out_dir / job["name"]
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "report.json").write_text(json.dumps({"kernel": report.kernel, "ok": report.ok, "diagnostics": report.diagnostics,
                                                    "counters": report.counters}, indent=1) + "\n")
        outs = []
        for o in job["outputs"]:
            raw = keep[o["buffer"]].tobytes()
            saved = raw[: o.get("save_bytes", len(raw))]
            (jd / f"{o['buffer']}.bin").write_bytes(saved)
            arr = gj.decode(raw, o["dtype"])
            checks = [arr[i].item() for i in o.get("check_indices", [])]
            checks = [None if isinstance(c, float) and not np.isfinite(c) else c for c in checks]
            outs.append({"buffer": o["buffer"], "dtype": o["dtype"], "bytes": len(raw), "saved_bytes": len(saved),
                         "file": f"{job['name']}/{o['buffer']}.bin", "sha256": gj.sha256_hex(raw),
                         "check_indices": o.get("check_indices", []), "checks": checks})
        return {**res, "status": "ok", "outputs": outs, "diagnostics": report.diagnostics, "emulator_ok": report.ok,
                "emulator_wall_ms": wall_ms}
    except Exception as e:                           # a bad job file or an allocation failure: record it, keep going
        return {**res, "status": "setup_error", "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="out-emulator")
    ap.add_argument("--flavour", default="checked", choices=("checked", "fast"))
    ap.add_argument("--only")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--ops", action="store_true", help="count dynamic operations (counters.ops); slower, one worker thread")
    args = ap.parse_args(argv)
    global OPS
    OPS = args.ops
    try:
        jobs = [j for p in args.paths for j in gj.collect_jobs(Path(p))]
    except gj.JobError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    only = set(args.only.split(",")) if args.only else None
    jobs = [(p, j) for p, j in jobs if only is None or j["name"] in only]
    if not jobs:
        print("no jobs selected", file=sys.stderr)
        return 2
    compile_fn, Buffer = _api()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, failed = {}, 0
    for n, (path, job) in enumerate(jobs, 1):
        print(f"[{n}/{len(jobs)}] {job['name']}", file=sys.stderr, flush=True)
        r = run_job(job, path.parent, out, compile_fn, Buffer, args.flavour, args.workers)
        results[job["name"]] = r
        if r["status"] != "ok":
            failed += 1
            print(f"  {r['status']}: {r.get('error', '')[:300]}", file=sys.stderr)
        (out / "results.json").write_text(json.dumps({
            "format": gj.FORMAT_RESULTS, "tool": "run_emulator", "tool_version": 1,
            "device": {"name": f"metalemu ({args.flavour})"}, "math_mode": "emulator", "timing_enabled": False,
            "args": sys.argv[1:], "jobs": results}, indent=1) + "\n")
    print(f"{len(jobs) - failed} of {len(jobs)} jobs ok; wrote {out}/results.json", file=sys.stderr)
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
