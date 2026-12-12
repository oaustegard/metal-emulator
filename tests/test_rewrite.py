import re
from pathlib import Path

import pytest

from metalemu.build import check, runtime_include_dir
from metalemu.rewrite import rewrite, rewrite_unit, BUILTIN_ATTRS

MSL = Path(__file__).parent / "msl"
STUB = MSL / "stub"


def rw(name):
    return rewrite((MSL / name).read_text(), name)


def test_line_mapping_is_one_to_one():
    src = (MSL / "kernels_basic.metal").read_text()
    r = rewrite(src, "kernels_basic.metal")
    lines = r.cpp.split("\n")
    assert lines[r.line_offset - 1] == '#line 1 "kernels_basic.metal"'
    assert len(lines) - r.line_offset == len(src.split("\n"))
    # untouched lines map to themselves
    assert lines[r.line_offset] == "#include <metal_stdlib>"
    assert lines[r.line_offset + 1] == "using namespace metal;"


def test_clang_diagnostic_names_metal_line():
    res = check(MSL / "bad_type.metal", include_dirs=[])
    errs = [d for d in res.diagnostics if d.severity == "error"]
    assert not res.ok and errs
    assert errs[0].file.endswith("bad_type.metal") and errs[0].line == 6


def test_address_spaces_erased_and_constant_becomes_const():
    cpp = rw("kernels_basic.metal").cpp
    assert "device" not in re.sub(r'"[^"]*"', "", cpp.replace("/* ", "")).split("#line")[1].replace("host_name", "")
    assert "const P & p" in cpp
    assert "float * q = (float *) sh[0];" in cpp
    c = rewrite("void f(device const float4 * p){ auto q = (device const float4 *) p; }", "x.metal").cpp
    assert "(const float4 *) p" in c


def test_threadgroup_variables():
    cpp = rw("kernels_basic.metal").cpp
    assert 'float (&sh)[4][2] = *reinterpret_cast<float(*)[4][2]>(::msl::rt::tg_alloc(sizeof(float[4][2]), alignof(float), "sh", MSL_SITE()))' in cpp
    assert 'float &total = *reinterpret_cast<float*>(::msl::rt::tg_alloc(sizeof(float)' in cpp
    assert 'uint (&b)[2]' in cpp and 'uint &a = ' in cpp
    assert 'T (&buf)[N] = *reinterpret_cast<T(*)[N]>' in cpp
    assert cpp.count("tg_alloc(") == 5


def test_threadgroup_in_macro_and_program_scope_error():
    r = rewrite("#define D threadgroup float s[8];\nthreadgroup float g[4];\n", "m.metal")
    assert "float (&s)[8] =" in r.cpp
    assert not r.ok and "program-scope" in r.diagnostics[0].message


def test_constant_globals():
    cpp = rw("kernels_basic.metal").cpp
    assert "static const float LUT[4] = { 0.5f, 1e-6f, 2.f, 4.0f };" in cpp
    assert "static const uint KK = 3;" in cpp


def test_kernel_signature_and_registration():
    r = rw("kernels_basic.metal")
    names = sorted(k.host_name for k in r.kernels if k.host_name)
    assert names == ["renamed", "scale", "tgsum", "tk_4_f"]
    assert sum(1 for k in r.kernels if k.host_name is None) == 1   # the INST macro
    assert "kernel void" not in r.cpp.split("#line")[1].replace("kernel void tk", "")
    assert "static_cast<const float *>(__msl_b[0])" in r.cpp
    assert "*static_cast<const P *>(__msl_b[2])" in r.cpp
    assert "::msl::builtin_as<uint>(::msl::rt::Builtin::thread_position_in_grid)" in r.cpp
    assert "static_cast<float *>(::msl::rt::tg_param(0))" in r.cpp
    assert "register_kernel" in r.cpp and "dropped [[max_total_threads_per_threadgroup(64)]]" in r.cpp
    assert "[[" not in re.sub(r'/\*.*?\*/', "", r.cpp.split("#line")[1])
    scale = next(k for k in r.kernels if k.host_name == "scale")
    assert [(p.kind, p.index) for p in scale.params] == [
        ("buffer", 0), ("buffer", 1), ("buffer", 2), ("builtin", "thread_position_in_grid")]
    assert scale.params[2].declared_type == "constant P &"


def test_primary_template_registers_nothing_until_instantiated():
    r = rw("kernels_basic.metal")
    assert "unused" in r.primary_templates
    assert all(k.function != "unused" for k in r.kernels)
    assert 'tk<4, float>(' in r.cpp
    assert '"tk_" #A "_i"' in r.cpp          # macro-built host name stays a macro expression
    assert any(k.in_macro and k.host_name is None for k in r.kernels)


def test_float_literals():
    c = rewrite("float a = 0.5, b = 1e-6, c = 2., d = .5, e = 1.5f, f = 0x1p3, g = 1.0h; int i = 10; uint u = 0xFFu;", "l.metal").cpp
    for s in ("0.5f", "1e-6f", "2.f", ".5f", "1.5f", "0x1p3f", "1.0f16", "= 10;", "0xFFu"):
        assert s in c
    assert "0.5ff" not in c and "1.5ff" not in c


def test_comments_strings_directives_untouched():
    src = '#define X 0.5\n// device float 1.0\nconst char* s = "device 1.0 threadgroup";\n/* constant */ int a;\n#if 1\n#endif\n'
    c = rewrite(src, "c.metal").cpp.split('#line 1 "c.metal"\n')[1]
    assert '"device 1.0 threadgroup"' in c and "// device float 1.0" in c and "/* constant */" in c
    assert "#define X 0.5f" in c and "#if 1\n#endif" in c


@pytest.mark.parametrize("name,what", [("unsupported_texture.metal", "texture2d"),
                                       ("unsupported_stage_in.metal", "stage_in"),
                                       ("unsupported_misc.metal", "function_constant")])
def test_unsupported_is_loud(name, what):
    r = rw(name)
    assert not r.ok
    assert what in " ".join(d.message for d in r.diagnostics)
    assert "static_assert(false" in r.cpp and name in r.cpp


def test_visible_function_flagged():
    r = rw("unsupported_misc.metal")
    assert any("visible" in d.message for d in r.diagnostics)


def test_unit_instantiation_in_later_file():
    r = rewrite_unit([((MSL / "unit_a.metal").read_text(), "unit_a.metal"),
                      ((MSL / "unit_b.metal").read_text(), "unit_b.metal")])
    assert r.ok and [k.host_name for k in r.kernels] == ["ta_7"]
    assert '#line 1 "unit_a.metal"' in r.cpp and '#line 1 "unit_b.metal"' in r.cpp


def test_builtin_names_exist_in_rt_h():
    rt = (runtime_include_dir() / "msl" / "rt.h").read_text()
    for n in BUILTIN_ATTRS:
        assert re.search(rf"\b{n}\b", rt), n


def test_brace_imbalance_across_else_does_not_leak():
    src = "#if A\nvoid f() {\n#else\nvoid g() {\n#endif\n threadgroup float x[2]; }\n"
    assert "tg_alloc" in rewrite(src, "i.metal").cpp


def test_rewritten_snippet_compiles_with_stub():
    import subprocess
    r = rewrite((MSL / "kernels_basic.metal").read_text(), "kernels_basic.metal")
    p = Path(__file__).parent / "_stub_check.cpp"
    p.write_text(r.cpp)
    try:
        # only the pieces of the stub that exist: scalar kernels, so use the real library when present
        inc = ["-I", str(runtime_include_dir())]
        res = subprocess.run(["clang++", "-std=c++17", "-fsyntax-only", "-Xclang", "-ffloat16-excess-precision=none", *inc, str(p)],
                             capture_output=True, text=True)
    finally:
        p.unlink()
    if res.returncode != 0 and set(re.findall(r"undeclared identifier '(\w+)'", res.stderr)) == {"mem_flags"} \
            and res.stderr.count("error:") == res.stderr.count("'mem_flags'"):
        pytest.skip("runtime/include/metal_stdlib does not yet provide mem_flags/threadgroup_barrier (sync.h)")
    assert res.returncode == 0, res.stderr[:3000]
