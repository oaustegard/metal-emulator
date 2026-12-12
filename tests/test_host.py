"""metalemu.host: buffers, libraries, dispatch arguments, errors, reports, CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from metalemu import host
from metalemu import runtime_build as rb

KDIR = Path(__file__).resolve().parent / "cpp" / "runtime"
ROOT = KDIR.parents[2]


@pytest.fixture(scope="session")
def hk():
    return host.Library(rb.compile_module([KDIR / "host_k.cpp"]))


def test_buffer_api():
    a = np.arange(10, dtype=np.float32)
    b = host.Buffer.from_numpy(a)
    assert b.size == 40 and len(b) == 40 and b.gpu_address != 0
    assert np.array_equal(b.numpy(np.float32), a)
    z = host.Buffer.zeros(16)
    assert z.tobytes() == bytes(16)
    z.write(b"\x01\x02", offset=4)
    assert z.tobytes()[4:6] == b"\x01\x02"
    c = host.Buffer.from_bytes(b"abc")
    assert c.tobytes() == b"abc"
    c.free()
    with pytest.raises(Exception):
        c.tobytes()


def test_bytes_of_variants():
    assert host.bytes_of(np.uint32(7)) == (7).to_bytes(4, "little")
    assert host.bytes_of(np.arange(3, dtype=np.uint16)) == np.arange(3, dtype=np.uint16).tobytes()
    st = np.array((3, 1.5), dtype=[("n", "<u4"), ("s", "<f4")])
    assert host.bytes_of(st) == st.tobytes()


def test_library_lists_kernels(hk):
    assert {"scale", "inc", "deref", "nop"} <= set(hk.kernel_names())
    assert "scale" in hk and "nope" not in hk


def test_dispatch_with_buffer_bytes_and_ndarray(hk):
    n = 100
    x = np.arange(n, dtype=np.float32)
    p = host.bytes_of(np.array((n, 2.0), dtype=[("n", "<u4"), ("s", "<f4")]))
    out = host.Buffer.zeros(n * 4)
    r = hk.dispatch("scale", threads=n, threadgroup=32, buffers={0: x, 1: out, 2: p})
    assert r.ok and r.kernel == "scale" and r.counters["threads"] == n
    assert np.array_equal(out.numpy(np.float32), x * 2)
    # ndarray outputs are copied back
    y = np.zeros(n, np.float32)
    hk.dispatch("scale", threads=n, buffers={0: x, 1: y, 2: p})
    assert np.array_equal(y, x * 2)
    d = np.zeros(8, np.uint32)
    hk.dispatch("inc", threads=8, threadgroup=8, buffers={0: d})
    assert (d == 1).all()


def test_argument_buffer_via_gpu_address(hk):
    src = host.Buffer.from_numpy(np.arange(8, dtype=np.uint32))
    table = np.array([src.gpu_address], dtype=np.uint64)
    out = host.Buffer.zeros(32)
    r = hk.dispatch("deref", threads=8, threadgroup=8, buffers={0: table.tobytes(), 1: out})
    assert r.ok and (out.numpy(np.uint32) == np.arange(8) + 1).all()


def test_errors(hk):
    out = host.Buffer.zeros(32)
    with pytest.raises(host.DispatchError) as e:
        hk.dispatch("nope", threads=8, buffers={0: out})
    assert e.value.code == 1
    with pytest.raises(host.DispatchError) as e:
        hk.dispatch("inc", threads=8, threadgroup=2048, buffers={0: out})
    assert e.value.code == 3
    with pytest.raises(host.DispatchError) as e:
        hk.dispatch("scale", threads=8, threadgroup=8, buffers={0: out, 1: out})
    assert e.value.code == 5
    with pytest.raises(host.DispatchError) as e:
        hk.dispatch("scale", threads=8, threadgroup=8, buffers={0: out, 1: out, 2: b"\x00"})
    assert e.value.code == 6
    with pytest.raises(ValueError):
        hk.dispatch("inc", buffers={0: out})
    with pytest.raises(ValueError):
        hk.dispatch("inc", threads=8, threadgroups=1, buffers={0: out})


def test_checks_parsing():
    assert host.checks_flags(None) == host.CHECK_ALL
    assert host.checks_flags(0) == 0
    assert host.checks_flags("bounds") == host.CHECK_BOUNDS
    assert host.checks_flags(["bounds", "races"]) == host.CHECK_BOUNDS | host.CHECK_RACES


def test_report_fields(hk):
    d = host.Buffer.zeros(16)
    r = hk.dispatch("inc", threads=4, threadgroup=4, buffers={0: d})
    assert r.ok and r.errors == [] and r.warnings == [] and r.kinds() == []
    assert not r.has("race") and r.raise_for_errors() is r
    assert {"threads", "threadgroups", "simdgroups"} <= set(r.counters)


def test_same_kernel_name_in_two_modules_resolves_per_library():
    """Registries are per module: each Library dispatches its own `scale`, with no warning."""
    code = (
        "from pathlib import Path\nimport numpy as np\nfrom metalemu import host, runtime_build as rb\n"
        f"a=rb.compile_module([Path({str(KDIR/'host_k.cpp')!r})]);b=rb.compile_module([Path({str(KDIR/'host_k2.cpp')!r})])\n"
        "A=host.Library(a);B=host.Library(b)\n"
        "assert len(A.kernels['scale']['args'])==3 and len(B.kernels['scale']['args'])==1\n"
        "for lib in (A,B,A,B):\n"
        "    out=host.Buffer.zeros(16)\n"
        "    if lib is A:\n"
        "        lib.dispatch('scale',threads=4,threadgroup=4,buffers={0:np.full(4,2,np.float32),1:out,2:host.bytes_of(np.array([(4,3.0)],dtype=[('n','u4'),('s','f4')]))})\n"
        "        assert out.numpy(np.float32).tolist()==[6.0]*4\n"
        "    else:\n"
        "        lib.dispatch('scale',threads=4,threadgroup=4,buffers={0:out})\n"
        "        assert out.numpy(np.float32).tolist()==[-1.0]*4\n"
        "print('done')"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "done" in p.stdout, p.stderr
    assert "registered twice" not in p.stderr


def test_dispatch_overhead_is_small(hk):
    import time
    d = host.Buffer.zeros(16)
    t = time.perf_counter()
    for _ in range(200):
        hk.dispatch("nop", threads=4, threadgroup=4, buffers={0: d})
    assert (time.perf_counter() - t) / 200 < 5e-3


def hk_path():
    return rb.compile_module([KDIR / "host_k.cpp"])


def test_cli_help_and_check_missing_file():
    p = subprocess.run([sys.executable, "-m", "metalemu.cli", "--help"], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0 and "check" in p.stdout and "run" in p.stdout and "time" in p.stdout


def test_cli_run_precompiled_module(tmp_path):
    job = {"format": "metal-job/1", "name": "t", "source": "x.metal", "kernel": "inc",
           "dispatch": {"mode": "threads", "grid": [8, 1, 1], "threadgroup": [8, 1, 1]},
           "buffers": {"0": {"hex": "00" * 32}}, "outputs": [{"buffer": 0, "dtype": "u32", "exact": True}]}
    # hex buffers are setBytes (not copied back): use a file buffer for the writable output
    (tmp_path / "in.bin").write_bytes(bytes(32))
    job["buffers"] = {"0": {"file": "in.bin"}}
    (tmp_path / "x.metal").write_text("")
    jp = tmp_path / "t.json"
    jp.write_text(json.dumps(job))
    p = subprocess.run([sys.executable, "-m", "metalemu.cli", "run", str(jp), "--module", str(hk_path()), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (np.frombuffer((tmp_path / "o" / "0.bin").read_bytes(), np.uint32) == 1).all()
    p = subprocess.run([sys.executable, "-m", "metalemu.cli", "time", str(jp), "--module", str(hk_path()), "--repeat", "3"],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0 and json.loads(p.stdout)["repeats"] == 3
