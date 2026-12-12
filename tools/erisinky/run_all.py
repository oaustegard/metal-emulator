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


def check_indices(case, buffer, per_out=24):
    """Element indices (into the buffer, in the output's dtype) the reference.json pins: both ends of every compared span and a spread."""
    idx = set()
    for o in case.outs:
        if o.buffer != buffer:
            continue
        n = o.expected.size
        pts = np.unique(np.linspace(0, n - 1, min(per_out, n)).astype(np.int64))
        idx.update(int(o.start + i) for i in pts)
    return sorted(idx)


def reference_entry(case):
    """metal-reference/1 entry for the job: the numpy reference's values at the check indices."""
    ent = {}
    for ob in sorted({o.buffer for o in case.outs if o.buffer not in case.inline}):
        ids = check_indices(case, ob)
        dt = [o.dtype for o in case.outs if o.buffer == ob][0]
        vals = []
        for i in ids:
            for o in case.outs:
                if o.buffer == ob and o.start <= i < o.start + o.expected.size:
                    v = float(np.asarray(o.expected).reshape(-1)[i - o.start])
                    vals.append(int(v) if dt in ("i32", "u32") else v)
                    break
        ent[str(ob)] = {"dtype": dt, "check_indices": ids, "values": vals}
    return {"source": "NumPy float64 reference (tools/erisinky/cases*.py)", "outputs": ent}


def emit_job(case, out_dir: Path, commit: str):
    jd = out_dir / "jobs"
    dd = jd / "data"
    dd.mkdir(parents=True, exist_ok=True)
    name = "erisinky_" + case.name
    bufs = {}
    for i, b in sorted(case.buffers.items()):
        if i in case.inline and len(b) <= 4096:
            bufs[str(i)] = {"hex": b.hex()}
        elif i in case.fills:
            bufs[str(i)] = dict(case.fills[i])
        elif not any(b):
            bufs[str(i)] = {"fill": "zeros", "bytes": len(b)}
        else:
            fn = f"{name}.b{i}.bin"
            (dd / fn).write_bytes(b)
            bufs[str(i)] = {"file": f"data/{fn}"}
    outs = []
    for o in case.outs:
        if o.buffer in case.inline:
            continue
        ent = {"buffer": o.buffer, "dtype": o.dtype, "check_indices": check_indices(case, o.buffer)}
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
           "source": case.source, "language": "4.0", "kernel": case.kernel,
           "dispatch": {"mode": "threadgroups", "grid": list(case.grid), "threadgroup": list(case.tg)},
           "buffers": bufs, "outputs": outs,
           "meta": {"erisinky": {"repo": "https://github.com/djkz/erisinky", "commit": commit,
                                 "source_relative_to": "erisinky checkout root"}}}
    if case.mac_decides:
        job["meta"]["mac_decides"] = case.mac_decides
    if case.tg_mem:
        job["threadgroup_memory"] = {str(k): v for k, v in case.tg_mem.items()}
    (jd / f"{name}.json").write_text(json.dumps(job, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--unit", default="decode", choices=("decode", "batch"),
                    help="decode: kernels.metal alone; batch: kernels+prefill+batch.metal as one unit (the Rust host concatenates them)")
    ap.add_argument("--flavour", default="checked", choices=("checked", "fast"))
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--unpatched", action="store_true", help="batch unit: do not scalarise the misaligned float4 store")
    ap.add_argument("--compile-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from metalemu import build, host
    import cases as C
    import common

    t0 = time.perf_counter()
    if a.unit == "decode":
        srcs = [str(Path(a.src) / "kernels.metal")]
    else:
        srcs = [str(Path(a.src) / n) for n in ("kernels.metal", "prefill.metal", "batch.metal")]
        if not a.unpatched:
            # Emulator issue (tests/test_regressions.py::test_float4_store_at_8_byte_alignment): k_attn_prefix_h stores float4
            # partials at a 130-float pitch + 2, 8-byte aligned, which hardware accepts and the emulator faults on. The
            # numerical check runs a copy with that one statement written as four scalar stores (same line count);
            # --unpatched runs erisinky's text unchanged and reports the fault.
            old = "*(device float4 *) dst = float4(co[4 * q], co[4 * q + 1], co[4 * q + 2], co[4 * q + 3]) * inv_e8;"
            new = "{ const float4 _v = float4(co[4 * q], co[4 * q + 1], co[4 * q + 2], co[4 * q + 3]) * inv_e8; dst[0] = _v.x; dst[1] = _v.y; dst[2] = _v.z; dst[3] = _v.w; }"
            txt = Path(srcs[2]).read_text()
            assert txt.count(old) == 1
            pd = out / "patched"
            pd.mkdir(exist_ok=True)
            (pd / "batch.metal").write_text(txt.replace(old, new))
            srcs[2] = str(pd / "batch.metal")
    mods = {}
    for fl in (a.flavour,):          # one flavour per process: the runtime's kernel registry is process-global
        t = time.perf_counter()
        m = build.compile(srcs, flavour=fl)
        mods[fl] = (host.Library(str(m.path)), time.perf_counter() - t)
        print(f"compiled {fl}: {mods[fl][1]:.1f}s, {len(m.kernel_names)} kernels", flush=True)
    if a.compile_only:
        return 0
    if a.unit == "batch":
        import cases_batch as CB
        cases = CB.all_cases()
    else:
        cases = C.all_cases()
    only = set(filter(None, a.only.split(",")))
    results = []
    refs = {}
    for c in cases:
        if only and c.name not in only:
            continue
        rec = {"name": c.name, "kernel": c.kernel, "grid": c.grid, "tg": c.tg, "desc": c.desc}
        try:
            rec[a.flavour] = common.run_case(mods[a.flavour][0], c, checks=(None if a.flavour == "checked" else 0))
            if a.flavour == "checked":
                emit_job(c, out, a.commit)
                refs[("erisinky_" + c.name)] = reference_entry(c)
        except Exception:
            rec["error"] = traceback.format_exc()
        results.append(rec)
        ck = rec.get(a.flavour)
        if "error" in rec:
            print(rec["error"])
        print(c.name, "ERROR" if "error" in rec else
              f"{ck['seconds']:.2f}s bad={[x['bad'] for x in ck['compare']]} diags={[(d['kind'], d['line'], d['count']) for d in ck['diagnostics']]}", flush=True)
    if a.flavour == "checked" and not only and not a.unpatched:
        (out / f"reference-{a.unit}.json").write_text(json.dumps(refs, indent=1) + "\n")
    (out / f"results-{a.flavour}-{a.unit}{'-unpatched' if a.unpatched else ''}.json").write_text(json.dumps({"compile_s": {k: v[1] for k, v in mods.items()}, "results": results}, indent=1, default=str))
    print(f"total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main() or 0)
