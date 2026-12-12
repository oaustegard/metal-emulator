"""Emulator false positives and gaps found by running third-party kernels (tools/erisinky).

Each test is a minimal standalone reproduction of something the emulator reports or does wrongly on
code that is correct on hardware. They are xfail (strict) with the reason; when the emulator is fixed
the strict xfail turns into a failure that says to remove the marker.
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


@pytest.mark.xfail(strict=True, reason=(
    "false positive: cross-threadgroup device race (RAW) on the partials of the last-threadgroup-done idiom. "
    "DESIGN.md 'Detector blind spots': atomic fences are not modelled as release/acquire, so a "
    "flag-and-fence handoff between threadgroups is reported as a race. Seen in erisinky k_mv (post=1), "
    "k_ctrl_apply and k_attn (kernels.metal last_tg)."))
def test_last_tg_idiom_reports_no_race(lasttg):
    rep, _ = _run(lasttg)
    assert not rep.of_kind("race"), rep.format()
