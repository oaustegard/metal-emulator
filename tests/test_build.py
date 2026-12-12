import ctypes
import json
import subprocess
from pathlib import Path

import pytest

from metalemu import build
from metalemu.build import CompileError, check, compile as mcompile, runtime_include_dir

MSL = Path(__file__).parent / "msl"

pytestmark = [
    pytest.mark.skipif(not (runtime_include_dir() / "metal_stdlib").exists(),
                       reason="runtime/include/metal_stdlib (work package A) is absent"),
]

SCALE = """
#include <metal_stdlib>
using namespace metal;
struct P { uint n; float k; };
kernel void scale(device const float * in [[buffer(0)]], device float * out [[buffer(1)]],
                  constant P & p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) out[gid] = in[gid] * p.k + 0.5;
}
template <int N, typename T>
kernel void tk(device T * o [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    threadgroup T buf[N];
    buf[tid % N] = T(N);
    o[tid] = buf[tid % N];
}
#define INST(A) template [[host_name("tk_" #A)]] kernel void tk<A, int>(device int *, uint);
INST(2) INST(8)
"""


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def undefined(so):
    return subprocess.run(["nm", "-D", "--undefined-only", str(so)], capture_output=True, text=True).stdout


def test_compile_and_cache(cache):
    m = mcompile(SCALE, "fast", cache=cache, filename="scale.metal")
    assert m.path.exists() and not m.from_cache
    assert m.kernel_names == ["scale", "tk_2", "tk_8"]     # macro-built names expanded
    m2 = mcompile(SCALE, "fast", cache=cache, filename="scale.metal")
    assert m2.from_cache and m2.path == m.path
    assert mcompile(SCALE, "fast", defines={"MY_FLAG": 1}, cache=cache, filename="scale.metal").path != m.path
    assert mcompile(SCALE, "checked", cache=cache, filename="scale.metal").path != m.path


def test_flavours_instrument_only_when_checked(cache):
    fast = mcompile(SCALE, "fast", cache=cache, filename="s.metal")
    chk = mcompile(SCALE, "checked", cache=cache, filename="s.metal")
    assert "__sanitizer_cov_load" not in undefined(fast.path)
    assert "__sanitizer_cov_load" in undefined(chk.path)


def test_module_loads_and_registers(cache):
    m = mcompile(SCALE, "checked", cache=cache, filename="s.metal")
    if not m.linked:
        pytest.skip("libmslrt.so (work package C, metalemu.runtime_build) is unavailable")
    ctypes.CDLL(m.runtime_lib, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(m.path))   # noqa: F841 - dlopen runs the registrars
    rt = ctypes.CDLL(m.runtime_lib)
    rt.msl_kernel_names_json.restype = ctypes.c_char_p
    names = {k["name"] for k in json.loads(rt.msl_kernel_names_json())}
    assert {"scale", "tk_2", "tk_8"} <= names


def test_compile_error_names_metal_line(cache):
    with pytest.raises(CompileError) as e:
        mcompile(MSL / "bad_type.metal", "fast", cache=cache)
    assert "bad_type.metal:6" in str(e.value)
    assert e.value.errors and e.value.errors[0].line == 6


def test_unsupported_raises_before_clang(cache):
    with pytest.raises(CompileError) as e:
        mcompile(MSL / "unsupported_texture.metal", "fast", cache=cache)
    assert "texture2d" in str(e.value)


def test_check_reports_diagnostics():
    ok = check(SCALE, filename="s.metal")
    assert ok.ok, ok.format()
    bad = check(MSL / "bad_type.metal")
    assert not bad.ok and any(d.line == 6 and "undefined_name" in d.message for d in bad.diagnostics)
    tex = check(MSL / "unsupported_texture.metal")
    assert not tex.ok and tex.diagnostics[0].origin == "rewrite"


def test_unit_of_two_files(cache):
    m = mcompile([MSL / "unit_a.metal", MSL / "unit_b.metal"], "fast", cache=cache)
    assert m.kernel_names == ["ta_7"]
