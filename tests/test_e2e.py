"""End to end: MSL source -> rewrite -> checked module -> dispatch -> report."""
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

SRC = Path(__file__).parent / "msl" / "e2e_basic.metal"


@pytest.fixture(scope="module")
def lib():
    return host.Library(str(build.compile(str(SRC), flavour="checked").path))


def test_reduce_exact(lib):
    n = 4096
    x = host.Buffer.from_numpy(np.arange(n, dtype=np.float32))
    out = host.Buffer.zeros(16 * 4)
    p = np.array([(n, 0.5)], dtype=[("n", "<u4"), ("scale", "<f4")])[0]
    r = lib.dispatch("reduce", threads=(n, 1, 1), threadgroup=(256, 1, 1),
                     buffers={0: x, 1: out, 2: host.bytes_of(p)})
    want = (np.arange(n, dtype=np.float32) * 0.5).reshape(16, 256).sum(1)
    assert r.ok and not r.diagnostics
    np.testing.assert_array_equal(out.numpy(np.float32), want)


def test_race_found_with_lines(lib):
    o = host.Buffer.zeros(256 * 4)
    r = lib.dispatch("racy", threads=(256, 1, 1), threadgroup=(256, 1, 1), buffers={0: o})
    races = [d for d in r.diagnostics if d["kind"] == "race"]
    assert not r.ok and races
    assert all(d["class"] == "cross-simdgroup" for d in races)
    assert {d["line"] for d in races} <= {18, 19}


def test_oob_found_with_offset(lib):
    o = host.Buffer.zeros(256 * 4)
    r = lib.dispatch("oob", threads=(256, 1, 1), threadgroup=(64, 1, 1), buffers={0: o})
    (d,) = [d for d in r.diagnostics if d["kind"] == "oob"]
    assert not r.ok and d["offset"] == 1024 and d["line"] == 22
