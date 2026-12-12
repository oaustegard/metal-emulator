#!/usr/bin/env python3
"""Run the erisinky decode-path cases through the emulator (inside the jail) and emit metal-job/1 files.

    sh scripts/jail.sh -C /tmp/jail/erisinky -e PYTHONPATH=/home/user/metal-emulator \
        -e METALEMU_CACHE=/tmp/jail/erisinky-out/cache -e HOME=/tmp/jail/erisinky-out/home \
        -- python3 /home/user/metal-emulator/tools/erisinky/run_all.py --src /tmp/jail/erisinky/src \
        --out /tmp/jail/erisinky-out [--only NAME,NAME] [--no-fast]
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import numpy as np  # noqa: E402

from common import NP_DT  # noqa: E402


def emit_job(case, out_dir: Path, commit: str):
    jd = out_dir / "jobs"
    dd = jd / "data"
    dd.mkdir(parents=True, exist_ok=True)
    name = "erisinky_" + case.name
    bufs = {}
    for i, b in sorted(case.buffers.items()):
        if i in case.inline and len(b) <= 4096:
            bufs[str(i)] = {"hex": b.hex()}
        else:
            fn = f"{name}.b{i}.bin"
            (dd / fn).write_bytes(b)
            bufs[str(i)] = {"file": f"data/{fn}"}
    outs = []
    for o in case.outs:
        if o.buffer in case.inline:
            continue
        ent = {"buffer": o.buffer, "dtype": o.dtype}
        if o.exact:
            ent["exact"] = True
        else:
            ent["rtol"], ent["atol"] = max(o.rtol, 1e-6), max(o.atol, 1e-6)
        if not any(x["buffer"] == o.buffer for x in outs):
            outs.append(ent)
    # one entry per buffer: the Mac compares whole buffers; widen the tolerance to the loosest of the case's outputs
    for ent in outs:
        same = [o for o in case.outs if o.buffer == ent["buffer"]]
        if not all(o.exact for o in same):
            ent.pop("exact", None)
            ent["rtol"] = max(max(o.rtol for o in same if not o.exact), 1e-6)
            ent["atol"] = max(max(o.atol for o in same if not o.exact), 1e-6)
    job = {"format": "metal-job/1", "name": name, "description": case.desc,
           "source": "erisinky/src/kernels.metal", "language": "4.0", "kernel": case.kernel,
           "dispatch": {"mode": "threadgroups", "grid": list(case.grid), "threadgroup": list(case.tg)},
           "buffers": bufs, "outputs": outs,
           "meta": {"erisinky": {"repo": "https://github.com/djkz/erisinky", "commit": commit,
                                 "source_relative_to": "erisinky checkout root"}}}
    if case.tg_mem:
        job["threadgroup_memory"] = {str(k): v for k, v in case.tg_mem.items()}
    (jd / f"{name}.json").write_text(json.dumps(job, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--flavour", default="checked", choices=("checked", "fast"))
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--compile-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from metalemu import build, host
    import cases as C
    import common

    t0 = time.perf_counter()
    src_path = Path(a.src) / "kernels.metal"
    # The decode kernels use no tensor ops, so the two MPP includes are blanked (line numbers preserved): this
    # keeps the drivers independent of the MPP headers, which are being written separately.
    text = "\n".join("" if l.lstrip().startswith("#include <metal_tensor>") or "MetalPerformancePrimitives" in l and l.lstrip().startswith("#include") else l
                     for l in src_path.read_text().split("\n"))
    src = text
    mods = {}
    for fl in (a.flavour,):          # one flavour per process: the runtime's kernel registry is process-global
        t = time.perf_counter()
        m = build.compile(src, flavour=fl, filename=str(src_path))
        mods[fl] = (host.Library(str(m.path)), time.perf_counter() - t)
        print(f"compiled {fl}: {mods[fl][1]:.1f}s, {len(m.kernel_names)} kernels", flush=True)
    if a.compile_only:
        return 0
    cases = C.all_cases()
    only = set(filter(None, a.only.split(",")))
    results = []
    for c in cases:
        if only and c.name not in only:
            continue
        rec = {"name": c.name, "kernel": c.kernel, "grid": c.grid, "tg": c.tg, "desc": c.desc}
        try:
            rec[a.flavour] = common.run_case(mods[a.flavour][0], c, checks=(None if a.flavour == "checked" else 0))
            if a.flavour == "checked":
                emit_job(c, out, a.commit)
        except Exception:
            rec["error"] = traceback.format_exc()
        results.append(rec)
        ck = rec.get(a.flavour)
        if "error" in rec:
            print(rec["error"])
        print(c.name, "ERROR" if "error" in rec else
              f"{ck['seconds']:.2f}s bad={[x['bad'] for x in ck['compare']]} diags={[(d['kind'], d['line'], d['count']) for d in ck['diagnostics']]}", flush=True)
    (out / f"results-{a.flavour}.json").write_text(json.dumps({"compile_s": {k: v[1] for k, v in mods.items()}, "results": results}, indent=1, default=str))
    print(f"total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main() or 0)
