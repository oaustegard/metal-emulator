"""Command line: ``python -m metalemu.cli check FILE | run JOB | time JOB | predict JOB``.

``run`` executes a metal-job/1 file (validation/gen_jobs.py), prints the report and writes each
output buffer to --out. --module PATH uses a precompiled module; otherwise the job's ``source`` is compiled with metalemu.build. ``time`` repeats the dispatch and prints wall-clock figures.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _gen_jobs():
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_jobs  # type: ignore
    return gen_jobs


def _cmd_check(a) -> int:
    from . import build
    res = build.check(Path(a.file))
    text = res.format()
    if text:
        print(text)
    print("ok" if res.ok else "errors found")
    return 0 if res.ok else 1


def _load(a):
    from . import host
    gj = _gen_jobs()
    path = Path(a.job)
    job = gj.load_job(path, check_files=False)
    base = path.parent
    if a.module:
        lib = host.Library(a.module)
    else:
        from . import build
        mod = build.compile(base / job["source"], flavour=a.flavour, defines=job.get("defines") or None)
        lib = host.Library(mod.path)
    return gj, job, base, lib, host


def run_job(path, *, ops: bool = True, checks="lines", flavour: str = "checked", workers=None):
    """Compile and run a metal-job/1 file; -> (job, report). With ``ops`` the module is built with the
    operation-count pass, so ``report.counters["ops"]`` is set (the dispatch then uses one worker);
    ``checks="lines"`` adds the per-buffer line and SIMD-group coalescing counters."""
    from . import build, host
    gj = _gen_jobs()
    path = Path(path)
    job = gj.load_job(path, check_files=False)
    base = path.parent
    mod = build.compile(base / job["source"], flavour=flavour, defines=job.get("defines") or None, ops=ops)
    lib = host.Library(mod.path)
    bufs = {}
    for k, spec in job["buffers"].items():
        data = gj.buffer_bytes(spec, base)
        bufs[int(k)] = data if ("inline" in spec or "hex" in spec) else host.Buffer.from_bytes(data)
    d = job["dispatch"]
    kw = {"threads" if d["mode"] == "threads" else "threadgroups": tuple(d["grid"]), "threadgroup": tuple(d["threadgroup"])}
    tgm = {int(k): v for k, v in job.get("threadgroup_memory", {}).items()}
    rep = lib.dispatch(job["kernel"], buffers=bufs, threadgroup_memory=tgm or None, workers=workers, checks=checks, **kw)
    return job, rep


def _dispatch(gj, job, base, lib, host, workers):
    bufs, keep = {}, {}
    for k, spec in job["buffers"].items():
        data = gj.buffer_bytes(spec, base)
        if "inline" in spec or "hex" in spec:
            bufs[int(k)] = data
        else:
            keep[int(k)] = bufs[int(k)] = host.Buffer.from_bytes(data)
    d = job["dispatch"]
    kw = {"threads" if d["mode"] == "threads" else "threadgroups": tuple(d["grid"]), "threadgroup": tuple(d["threadgroup"])}
    tgm = {int(k): v for k, v in job.get("threadgroup_memory", {}).items()}
    t0 = time.perf_counter()
    rep = lib.dispatch(job["kernel"], buffers=bufs, threadgroup_memory=tgm or None, workers=workers, **kw)
    return rep, keep, time.perf_counter() - t0


def _cmd_run(a) -> int:
    try:
        gj, job, base, lib, host = _load(a)
        rep, keep, _ = _dispatch(gj, job, base, lib, host, a.workers)
    except Exception as e:  # noqa: BLE001 - CLI boundary: report, exit 2
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(rep.format() or "no diagnostics")
    print(json.dumps(rep.counters))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for o in job.get("outputs", []):
            (out / f"{o['buffer']}.bin").write_bytes(keep[o["buffer"]].tobytes())
    return 0 if rep.ok else 1


def _cmd_time(a) -> int:
    try:
        gj, job, base, lib, host = _load(a)
        ts = [_dispatch(gj, job, base, lib, host, a.workers)[2] for _ in range(max(a.repeat, 1))]
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"job": job.get("name"), "repeats": len(ts), "min_ms": min(ts) * 1e3,
                      "median_ms": statistics.median(ts) * 1e3}))
    return 0


def _cmd_predict(a) -> int:
    from . import timing
    return timing.main(["predict", "--job", a.job] + (["--json"] if a.json else []) + (["--measured", a.measured] if a.measured else []))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="metalemu", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="rewrite and syntax-check an MSL file")
    c.add_argument("file")
    for name in ("run", "time"):
        s = sub.add_parser(name)
        s.add_argument("job")
        s.add_argument("--flavour", default="checked", choices=("checked", "fast"))
        s.add_argument("--workers", type=int)
        s.add_argument("--module", help="a precompiled module .so to use instead of compiling the job's source")
        if name == "run":
            s.add_argument("--out")
        else:
            s.add_argument("--repeat", type=int, default=5)
    s = sub.add_parser("predict", help="run a job with the line and op counters and print the predicted M5 Max time")
    s.add_argument("job")
    s.add_argument("--json", action="store_true")
    s.add_argument("--measured", help="a Mac results file to print the measured time from")
    a = p.parse_args(argv)
    return {"check": _cmd_check, "run": _cmd_run, "time": _cmd_time, "predict": _cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
