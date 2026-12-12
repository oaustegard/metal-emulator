"""Compile and run the C++ tests of the MSL stdlib headers (tests/cpp/stdlib)."""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
CPP = ROOT / "tests" / "cpp" / "stdlib"
FLAGS = ["-std=c++17", "-Xclang", "-ffloat16-excess-precision=none", "-O2", "-fwrapv",
         "-fno-strict-aliasing", "-fno-math-errno", "-Wall", "-Wextra", "-I", str(ROOT / "runtime/include")]
SWZ_TYPES = ["float", "half", "int", "uint", "short", "uchar", "bool"]
CXX = "clang++"

OUT = Path(tempfile.mkdtemp(prefix="stdlib_tests_"))


def build_and_run(src: Path, name: str, extra=()):
    exe = OUT / name
    c = subprocess.run([CXX, *FLAGS, *extra, str(src), "-o", str(exe)], capture_output=True, text=True)
    if c.returncode != 0:
        return ("compile failed", c.stdout + c.stderr)
    if c.stderr.strip():
        return ("warnings", c.stderr)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        return ("test failed", r.stdout + r.stderr)
    return ("ok", r.stdout)


CASES = {}
for p in sorted(CPP.glob("test_*.cpp")):
    if p.stem == "test_swizzle_all":
        for t in SWZ_TYPES:
            CASES[f"{p.stem}[{t}]"] = (p, [f"-DSWZ_T={t}"])
    else:
        CASES[p.stem] = (p, [])


@pytest.fixture(scope="session")
def results():
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        futs = {k: ex.submit(build_and_run, src, k.replace("[", "_").replace("]", ""), extra)
                for k, (src, extra) in CASES.items()}
        return {k: f.result() for k, f in futs.items()}


@pytest.mark.parametrize("case", sorted(CASES))
def test_cpp(case, results):
    status, out = results[case]
    assert status == "ok", f"{status}\n{out}"
    assert " 0 failures" in out


PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"


def compiles(body: str) -> bool:
    src = OUT / "snippet.cpp"
    src.write_text(PRELUDE + body)
    return subprocess.run([CXX, *FLAGS, "-fsyntax-only", str(src)], capture_output=True).returncode == 0


def test_snippet_baseline_compiles():
    assert compiles("float4 f(float4 v){ float4 a = v; a.xy = float2(1); return a + v.wzyx; }")


@pytest.mark.parametrize("body", [
    "void f(float4 v){ auto t = v.xy; (void)t; }",
    "void f(float4 v){ v.xx = float2(1); }",
    "float4 f(float4 a, half4 b){ return a + b; }",
    "float4 f(half4 h){ return as_type<float4>(h); }",
    "int4 f(int4 a){ return a * 0.5f; }",
], ids=["auto-swizzle", "repeated-swizzle-assign", "float4+half4", "as_type-size-mismatch", "int4*float"])
def test_must_not_compile(body):
    assert not compiles(body)


def test_gen_vec_check():
    r = subprocess.run([sys.executable, str(ROOT / "tools/gen_vec.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_call_in_vector_add():
    src = OUT / "add.cpp"
    src.write_text(PRELUDE + "float4 add(float4 a, float4 b){return a+b;}\n")
    r = subprocess.run([CXX, *FLAGS, "-S", "-o", "-", str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    body = r.stdout.split("add")[1] if "add" in r.stdout else r.stdout
    assert "call" not in body.split(".cfi_endproc")[0]
    assert "addps" in r.stdout


def test_include_only_compiles_fast():
    src = OUT / "only.cpp"
    src.write_text("#include <metal_stdlib>\n")
    import time
    t = time.time()
    r = subprocess.run([CXX, *FLAGS, "-fsyntax-only", str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert time.time() - t < 3.0


def _values():
    rng = np.random.default_rng(1234)
    edge = np.array([0, -0.0, 1, -1, 0.5, 255, 256, 255.5, 254.5, 0.4999, -0.4999, 1e-8, 5.96e-8, 2.98e-8, 2.99e-8,
                     6.1e-5, 6.0e-5, 65504, 65519, 65520, 65536, 1e5, -65520, 2147483520, 2147483648, 2.2e9, -2147483648,
                     -2.2e9, 4.3e9, 1e30, -1e30, np.inf, -np.inf, np.nan, 3.4028235e38, 1e-45, 1.0009765625,
                     1.00048828125, 1.0004883, 2049, 2050, 2051, 0.1, 0.3], dtype=np.float32)
    bits = rng.integers(0, 2 ** 32, 3000, dtype=np.uint64).astype(np.uint32)
    rand = rng.standard_normal(3000).astype(np.float32) * np.float32(10) ** rng.integers(-8, 6, 3000).astype(np.float32)
    ints = rng.uniform(-300, 300, 2000).astype(np.float32)
    halfs = rng.integers(0, 2 ** 16, 2000, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float32)
    return np.concatenate([edge, bits.view(np.float32), rand, ints, halfs])


def test_conversions_against_numpy():
    vals = _values()
    assert len(vals) >= 10000
    exe = OUT / "conv_dump"
    c = subprocess.run([CXX, *FLAGS, str(CPP / "conv_dump.cpp"), "-o", str(exe)], capture_output=True, text=True)
    assert c.returncode == 0, c.stderr
    inp = "\n".join("%08x" % b for b in vals.view(np.uint32)) + "\n"
    r = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True)
    rows = [l.split() for l in r.stdout.splitlines()]
    assert len(rows) == len(vals)
    got_h = np.array([int(x[1], 16) for x in rows], dtype=np.uint16)
    got_back = np.array([int(x[2], 16) for x in rows], dtype=np.uint32)
    got_i = np.array([int(x[3]) for x in rows], dtype=np.int64)
    got_u = np.array([int(x[4]) for x in rows], dtype=np.int64)

    with np.errstate(all="ignore"):
        h = vals.astype(np.float16)
    want_h = h.view(np.uint16)
    nan = np.isnan(vals)
    assert np.array_equal(got_h[~nan], want_h[~nan]), np.flatnonzero(got_h[~nan] != want_h[~nan])[:5]
    assert all((int(g) & 0x7C00) == 0x7C00 and (int(g) & 0x3FF) != 0 for g in got_h[nan])
    want_back = h.astype(np.float32).view(np.uint32)
    assert np.array_equal(got_back[~nan], want_back[~nan])

    with np.errstate(all="ignore"):
        v = np.where(nan, 0.0, vals.astype(np.float64))
    v = np.where(np.isinf(v), np.sign(v) * 1e300, v)
    with np.errstate(all="ignore"):
        want_i = np.clip(np.trunc(v), -2147483648, 2147483647).astype(np.int64)
    assert np.array_equal(got_i, want_i), np.flatnonzero(got_i != want_i)[:5]
    want_u = np.clip(np.trunc(v), 0, 255).astype(np.int64)
    assert np.array_equal(got_u, want_u), np.flatnonzero(got_u != want_u)[:5]
