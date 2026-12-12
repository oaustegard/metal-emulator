"""Emulator false positives and gaps found by running third-party kernels (tools/erisinky).

Each test is a minimal standalone reproduction of something the emulator reported or did wrongly on
code that is correct on hardware. Fixed ones are plain tests; a new one is added as strict xfail
until fixed.
"""
from pathlib import Path

import numpy as np
import pytest

from metalemu import build, host

MSL = Path(__file__).parent / "msl"


@pytest.fixture(scope="module")
def lasttg():
    return host.Library(str(build.compile(str(MSL / "lasttg_fence.metal"), flavour="checked").path))


def _run(lib, ntg=16):
    partial, out, ctr = host.Buffer.zeros(4 * ntg), host.Buffer.zeros(4), host.Buffer.zeros(4)
    rep = lib.dispatch("last_tg_sum", threadgroups=(ntg, 1, 1), threadgroup=(32, 1, 1),
                       buffers={0: partial, 1: out, 2: ctr})
    return rep, float(out.numpy(np.float32)[0])


def test_last_tg_idiom_computes_the_sum(lasttg):
    """The value is right (the emulator runs the idiom correctly); only the report is wrong."""
    rep, s = _run(lasttg)
    assert s == sum(range(1, 17))


def test_last_tg_idiom_reports_no_race(lasttg):
    """The fence + atomic counter handoff is a release/acquire edge (detect.cpp, "Happens-before through atomics")."""
    rep, _ = _run(lasttg)
    assert not rep.of_kind("race"), rep.format()
