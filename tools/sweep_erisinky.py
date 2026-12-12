#!/usr/bin/env python3
"""Rewrite and syntax-check every erisinky .metal file; report per-file status.

erisinky is third-party code. The compiler invocations here must run inside the
claude-workspace jail (no network, runs as `nobody`, empty environment):

    mkdir -p /tmp/jail/erisinky-out && chown nobody:nogroup /tmp/jail/erisinky-out
    cp tools/sweep_erisinky.py /tmp/jail/erisinky-out/ && chown nobody:nogroup /tmp/jail/erisinky-out/sweep_erisinky.py
    sh /home/user/claude-workspace/scripts/jail.sh -C /tmp/jail/erisinky \\
        -e PYTHONPATH=/home/user/metal-emulator -- \\
        python3 /tmp/jail/erisinky-out/sweep_erisinky.py \\
        --src /tmp/jail/erisinky/src --out /tmp/jail/erisinky-out

Per file it
  1. rewrites the MSL (metalemu.rewrite) and keeps the C++ in --out,
  2. runs ``clang++ -fsyntax-only`` on it against runtime/include,
  3. sorts every clang error into: rewriter (a defect in the rewritten code:
     syntax errors, redefinitions, our own static_asserts, generated names),
     library (a header the runtime has not provided yet: unknown type, no
     member, ...) or other (to be triaged by hand),
  4. counts kernels three ways: ``kernel void`` found by regex in the source,
     the same count after the preprocessor expanded the macros (what the
     source really defines), and the registrations present in the rewritten
     code after preprocessing. registered == expanded - kernel templates is
     the invariant: a kernel template registers nothing until instantiated.

Exit status 0 when no file has a rewriter-attributable failure, else 1.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
try:
    import metalemu  # noqa: F401
except ImportError:  # run in place from a checkout
    sys.path.insert(0, REPO)

from metalemu.rewrite import rewrite, rewrite_unit  # noqa: E402

DIAG_RE = re.compile(r"^(?P<file>[^\n:]+):(?P<line>\d+):(?P<col>\d+): "
                     r"(?P<sev>fatal error|error|warning|note): (?P<msg>.*)$", re.M)

# erisinky compiles ONE library from these files, concatenated in this order
# (engine.rs, `include_str!`), and dspark.metal on its own. Most files depend
# on the macros, types and helpers of the files before them (kv_share.metal
# does not even include <metal_stdlib>), so syntax is checked per unit, and
# every error is attributed to the file named in its diagnostic.
ENGINE_ORDER = ["kernels.metal", "prefill.metal", "batch.metal", "batch_opt.metal", "verify.metal",
                "kv_share.metal", "bench_kernels.metal", "multistream.metal", "persona.metal"]


def plan_units(names: list) -> list:
    """[(unit name, [files], extra clang flags)]"""
    units = []
    engine = [n for n in ENGINE_ORDER if n in names]
    if engine:
        units.append(("engine", engine, []))
        units.append(("engine+KV8", engine, ["-DKV8=1"]))
    for n in names:
        if n not in ENGINE_ORDER:
            units.append((os.path.splitext(n)[0], [n], []))
    return units


# clang messages that mean "the library has no such name yet"
LIBRARY_RES = [
    (re.compile(r"unknown type name '([\w:<>]+)'"), "unknown type"),
    (re.compile(r"use of undeclared identifier '([\w:]+)'"), "undeclared identifier"),
    (re.compile(r"no template named '([\w:]+)'"), "no template"),
    (re.compile(r"no type named '(\w+)' in"), "no type member"),
    (re.compile(r"no member named '(\w+)' in namespace '([^']+)'"), "no namespace member"),
    (re.compile(r"no member named '(\w+)' in '([^']+)'"), "no member"),
    (re.compile(r"'([^']+)' file not found"), "missing header"),
    (re.compile(r"use of undeclared label"), "undeclared label"),
    (re.compile(r"no namespace named '(\w+)'"), "no namespace"),
    (re.compile(r"unknown namespace '(\w+)'"), "no namespace"),
    (re.compile(r"reference to '([\w:]+)' is ambiguous"), "ambiguous name"),
]
# messages that point at the rewritten text itself
REWRITER_RES = [
    re.compile(r"metal-emulator: unsupported"),
    re.compile(r"__msl|tg_alloc|MSL_SITE|msl::rt::"),
    re.compile(r"^expected "),
    re.compile(r"^redefinition of"),
    re.compile(r"^(unexpected|extraneous|stray)"),
    re.compile(r"^(use of undeclared identifier|unknown type name) '(b|__msl\w*)'"),
    re.compile(r"duplicate '?const"),
]


def strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def count_kernel_void(text: str) -> int:
    return len(re.findall(r"\bkernel\s+void\b", strip_comments(text)))


def make_stub_include(root: str, sources: list) -> str:
    """Empty stand-ins for every system header the sources include, so that
    ``clang -E`` can expand macros without the (possibly unfinished) library."""
    stub = os.path.join(root, "pp-stub")
    names = {"msl/rt.h"}
    for src in sources:
        for m in re.finditer(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]", src, re.M):
            names.add(m.group(1))
    for n in names:
        p = os.path.join(stub, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            open(p, "w").close()
    return stub


def run(cmd: list, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def preprocess(clang: str, path: str, stub: str, lang_cpp: bool = True) -> tuple:
    cmd = [clang, "-E", "-P", "-x", "c++", "-nostdinc", "-nostdinc++", "-I", stub, path]
    r = run(cmd)
    return (r.stdout if r.returncode == 0 else None), r.stderr


def count_registered(pp_text: str) -> tuple:
    names = []
    for m in re.finditer(r"__msl_desc\s*=\s*\{\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+),", pp_text):
        lits = re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(1))
        names.append("".join(lits))
    return len(names), names


def classify(msg: str) -> tuple:
    for rx, label in LIBRARY_RES:
        m = rx.search(msg)
        if m:
            if label == "no namespace member" or label == "no member":
                key = f"{m.group(2)}::{m.group(1)}"
            elif m.groups():
                key = m.group(1)
            else:
                key = msg
            return "library", f"{label}: {key}"
    for rx in REWRITER_RES:
        if rx.search(msg):
            return "rewriter", msg
    return "other", msg


def attribute(log: str, names: set) -> dict:
    """Group clang errors by the .metal file they are reported in."""
    out: dict = {}
    errs = [m for m in DIAG_RE.finditer(log) if m.group("sev") in ("error", "fatal error")]
    # An error on the same line as (or the line after) a missing-library error is
    # a cascade of it ("expected expression" after an unknown type in a cast).
    lib_lines = set()
    for m in errs:
        if classify(m.group("msg"))[0] == "library":
            ln = int(m.group("line"))
            lib_lines.update({(m.group("file"), ln), (m.group("file"), ln + 1)})
    for m in errs:
        f = os.path.basename(m.group("file"))
        key = f if f in names else "(headers)"
        cls, grp = classify(m.group("msg"))
        if cls != "library" and (m.group("file"), int(m.group("line"))) in lib_lines:
            cls, grp = "library", "cascade: " + grp
        e = out.setdefault(key, {"counts": collections.Counter(),
                                 "groups": {"rewriter": collections.Counter(), "library": collections.Counter(),
                                            "other": collections.Counter()},
                                 "first": {"rewriter": [], "library": [], "other": []}})
        e["counts"][cls] += 1
        e["groups"][cls][grp] += 1
        if len(e["first"][cls]) < 6:
            e["first"][cls].append(f"{f}:{m.group('line')}: {m.group('msg')}")
    return out


def check_unit(args, unit: str, files: list, flags: list, sources: dict) -> dict:
    parts = [(sources[f], f) for f in files]
    rw = rewrite_unit(parts)
    tag = unit.replace("+", "-")
    cpp_path = os.path.join(args.out, f"unit-{tag}.cpp")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(rw.cpp)
    cmd = [args.clang, "-std=c++17", "-fsyntax-only", "-w", "-fno-caret-diagnostics",
           "-fno-color-diagnostics", f"-ferror-limit={args.max_errors}",
           "-Xclang", "-ffloat16-excess-precision=none"] + flags + list(args.clang_arg)
    for inc in args.include:
        cmd += ["-I", inc]
    cmd.append(cpp_path)
    r = run(cmd)
    with open(os.path.join(args.out, f"unit-{tag}.log"), "w", encoding="utf-8") as f:
        f.write(r.stderr)
    return {"unit": unit, "files": files, "returncode": r.returncode,
            "rewrite_diags": [f"{d.file}:{d.line}: {d.message}" for d in rw.diagnostics],
            "by_file": attribute(r.stderr, set(files)), "registered_static": len(rw.kernels)}


def count_file(args, path: str, stub: str) -> dict:
    name = os.path.basename(path)
    src = open(path, encoding="utf-8").read()
    res: dict = {"file": name, "lines": src.count("\n") + 1}
    rw = rewrite(src, name)
    res["rewrite_diags"] = [f"{name}:{d.line}: {d.message}" for d in rw.diagnostics]
    cpp_path = os.path.join(args.out, name + ".cpp")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(rw.cpp)
    res["kernel_regex"] = count_kernel_void(src)
    res["templates"] = len(rw.primary_templates)
    pp_orig, e1 = preprocess(args.clang, path, stub)
    pp_new, e2 = preprocess(args.clang, cpp_path, stub)
    if pp_orig is None or pp_new is None:
        res["kernels_expanded"] = res["registered"] = res["expected"] = None
        res["pp_error"] = (e1 or e2)[:500]
    else:
        res["kernels_expanded"] = count_kernel_void(pp_orig)
        res["registered"], names = count_registered(pp_new)
        res["expected"] = res["kernels_expanded"] - res["templates"]
        res["duplicate_host_names"] = [n for n, c in collections.Counter(names).items() if c > 1]
        res["host_names"] = names
    res["static_registered"] = len(rw.kernels)
    return res


def status(res: dict, errs: dict) -> str:
    c = errs["counts"] if errs else collections.Counter()
    bad = (c["rewriter"] > 0 or res["rewrite_diags"]
           or (res["registered"] is not None and res["registered"] != res["expected"])
           or res.get("duplicate_host_names"))
    if bad:
        return "FAIL(rewriter)"
    if not errs or sum(c.values()) == 0:
        return "PASS"
    if c["other"]:
        return "FAIL(other)"
    return "lib-missing"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="/tmp/jail/erisinky/src", help="directory with the .metal files")
    ap.add_argument("--out", default="/tmp/jail/erisinky-out", help="where the rewritten C++ and logs go")
    ap.add_argument("--include", action="append", default=None,
                    help="include directory (repeatable; default: <repo>/runtime/include)")
    ap.add_argument("--clang", default="clang++")
    ap.add_argument("--clang-arg", action="append", default=[], metavar="ARG",
                    help="extra argument for every syntax check (repeatable), e.g. --clang-arg=-include")
    ap.add_argument("--max-errors", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--json", default="", help="also write the full result here")
    ap.add_argument("--no-kv8", action="store_true", help="skip the -DKV8=1 variant of the engine unit")
    ap.add_argument("files", nargs="*", help="file names to check (default: all)")
    args = ap.parse_args(argv)
    if not args.include:
        args.include = [os.path.join(REPO, "runtime", "include")]
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.src, "*.metal")))
    if args.files:
        paths = [p for p in paths if os.path.basename(p) in args.files]
    if not paths:
        print(f"no .metal files under {args.src}", file=sys.stderr)
        return 2
    sources = {os.path.basename(p): open(p, encoding="utf-8").read() for p in paths}
    stub = make_stub_include(args.out, list(sources.values()))
    units = plan_units(sorted(sources))
    if args.no_kv8:
        units = [u for u in units if u[0] != "engine+KV8"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        counts = list(ex.map(lambda p: count_file(args, p, stub), paths))
        unit_res = list(ex.map(lambda u: check_unit(args, u[0], u[1], u[2], sources), units))
    by_name = {r["file"]: r for r in counts}
    primary = {}      # file -> its error record from the first unit that holds it
    for u in unit_res:
        for f in u["files"]:
            primary.setdefault(f, (u["unit"], u["by_file"].get(f)))

    hdr = (f"{'file':20s} {'lines':>6s} {'unit':10s} {'status':15s} {'rw-diag':>7s} {'rw-err':>6s} "
           f"{'lib-err':>7s} {'other':>6s} | {'regex':>5s} {'expanded':>8s} {'templ':>5s} {'expect':>6s} {'regist':>6s}")
    print(hdr)
    print("-" * len(hdr))
    tot = collections.Counter()
    bad_files = 0
    for r in counts:
        unit, errs = primary[r["file"]]
        st = status(r, errs)
        c = errs["counts"] if errs else collections.Counter()
        print(f"{r['file']:20s} {r['lines']:6d} {unit:10s} {st:15s} {len(r['rewrite_diags']):7d} {c['rewriter']:6d} "
              f"{c['library']:7d} {c['other']:6d} | {r['kernel_regex']:5d} {r['kernels_expanded']!s:>8s} "
              f"{r['templates']:5d} {r['expected']!s:>6s} {r['registered']!s:>6s}")
        for k in ("lines", "kernel_regex", "templates"):
            tot[k] += r[k]
        for k in ("kernels_expanded", "expected", "registered"):
            tot[k] += r[k] or 0
        for k in ("rewriter", "library", "other"):
            tot["err_" + k] += c[k]
        tot["rw_diag"] += len(r["rewrite_diags"])
        bad_files += st.startswith("FAIL")
        r["status"], r["unit"] = st, unit
        r["errors"] = ({k: c[k] for k in ("rewriter", "library", "other")})
        r["error_groups"] = {k: dict(v.most_common()) for k, v in errs["groups"].items()} if errs else {}
        r["first_errors"] = errs["first"] if errs else {}
    print("-" * len(hdr))
    print(f"{'total':20s} {tot['lines']:6d} {'':10s} {'':15s} {tot['rw_diag']:7d} {tot['err_rewriter']:6d} "
          f"{tot['err_library']:7d} {tot['err_other']:6d} | {tot['kernel_regex']:5d} {tot['kernels_expanded']:8d} "
          f"{tot['templates']:5d} {tot['expected']:6d} {tot['registered']:6d}")

    print("\nunits (one clang invocation each; the engine library is the concatenation in engine.rs order):")
    for u in unit_res:
        agg = collections.Counter()
        for rec in u["by_file"].values():
            agg.update(rec["counts"])
        print(f"  {u['unit']:12s} files={len(u['files']):2d} clang exit={u['returncode']} "
              f"rewriter={agg['rewriter']} library={agg['library']} other={agg['other']} "
              f"rewrite-diags={len(u['rewrite_diags'])} registrations={u['registered_static']}")

    for r in counts:
        notes = []
        for d in r["rewrite_diags"][:5]:
            notes.append(f"  rewrite: {d}")
        for cls in ("rewriter", "other"):
            for line in r["first_errors"].get(cls, []):
                notes.append(f"  {cls}: {line}")
        if r.get("duplicate_host_names"):
            notes.append(f"  duplicate host names: {r['duplicate_host_names'][:5]}")
        if r.get("pp_error"):
            notes.append(f"  preprocess: {r['pp_error']}")
        if notes:
            print(f"\n{r['file']} (unit {r['unit']})")
            print("\n".join(notes))

    lib = collections.Counter()
    for u in unit_res[:1] + [x for x in unit_res if x["unit"] not in ("engine", "engine+KV8")]:
        for rec in u["by_file"].values():
            lib.update(rec["groups"]["library"])
    if lib:
        print("\nmissing-library errors (engine unit + standalone units), by name:")
        for k, v in lib.most_common():
            print(f"  {v:6d}  {k}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"files": counts, "units": unit_res}, f, indent=1, default=list)
    return 1 if bad_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
