"""Shared pieces of the erisinky decode-path drivers.

erisinky is third-party code: everything here that compiles or runs its kernels
must run inside the claude-workspace jail (see run_jailed.sh). A case is one
dispatch with a NumPy reference; the same case is run through the emulator and
written out as a metal-job/1 file for the Mac.
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# model constants of erisinky's kernels.metal
E, NH, NKV, HD, NREL, EXT, NEXP, TOPK, FF = 2304, 24, 8, 128, 16, 1024, 128, 8, 1152


# ------------------------------------------------------------------ packing
def pk(*fields) -> bytes:
    """Pack a 4-byte-aligned argument struct: ints are u32 (or i32 when negative), floats f32."""
    out = b""
    for f in fields:
        if isinstance(f, (float, np.floating)):
            out += struct.pack("<f", f)
        elif isinstance(f, (list, tuple, np.ndarray)):
            out += pk(*np.asarray(f).ravel().tolist())
        elif f < 0:
            out += struct.pack("<i", f)
        else:
            out += struct.pack("<I", f)
    return out


def f32b(a) -> bytes:
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def bf16_bytes(a) -> bytes:
    u = np.ascontiguousarray(a, dtype="<f4").view("<u4")
    # round to nearest even, as the converters do
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype("<u2").tobytes()


def bf16_to_f32(b: bytes) -> np.ndarray:
    return (np.frombuffer(b, "<u2").astype("<u4") << 16).view("<f4")


def pad_to(b: bytes, n: int) -> bytes:
    assert len(b) <= n, (len(b), n)
    return b + bytes(n - len(b))


def put(buf: bytearray, byte_off: int, data: bytes) -> None:
    buf[byte_off:byte_off + len(data)] = data


# ------------------------------------------------------------------ GGML blocks
def _f16_cols(rng, shape, lo, hi) -> np.ndarray:
    return rng.uniform(lo, hi, size=shape).astype("<f2")


def make_q4k(rng, rows, nb):
    a = rng.integers(0, 256, size=(rows, nb, 144), dtype=np.uint8)
    a[..., 0:2] = _f16_cols(rng, (rows, nb, 1), 0.002, 0.02).view(np.uint8)
    a[..., 2:4] = _f16_cols(rng, (rows, nb, 1), 0.001, 0.02).view(np.uint8)
    return a


def dq_q4k(a):
    rows, nb, _ = a.shape
    d = a[..., 0:2].copy().view("<f2")[..., 0].astype(np.float64)
    dm = a[..., 2:4].copy().view("<f2")[..., 0].astype(np.float64)
    sc, qs = a[..., 4:16].astype(np.int64), a[..., 16:144]
    out = np.zeros((rows, nb, 8, 32))
    for j in range(8):
        if j < 4:
            s, m = sc[..., j] & 63, sc[..., j + 4] & 63
        else:
            s = (sc[..., j + 4] & 0xF) | ((sc[..., j - 4] >> 6) << 4)
            m = (sc[..., j + 4] >> 4) | ((sc[..., j] >> 6) << 4)
        q = qs[..., (j // 2) * 32:(j // 2) * 32 + 32].astype(np.int64)
        nib = (q & 0xF) if j % 2 == 0 else (q >> 4)
        out[..., j, :] = (d * s)[..., None] * nib - (dm * m)[..., None]
    return out.reshape(rows, nb * 256)


def make_q6k(rng, rows, nb):
    a = rng.integers(0, 256, size=(rows, nb, 210), dtype=np.uint8)
    a[..., 192:208] = rng.integers(-24, 25, size=(rows, nb, 16), dtype=np.int8).view(np.uint8)
    a[..., 208:210] = _f16_cols(rng, (rows, nb, 1), 0.001, 0.01).view(np.uint8)
    return a


def dq_q6k(a):
    rows, nb, _ = a.shape
    ql, qh = a[..., 0:128].astype(np.int64), a[..., 128:192].astype(np.int64)
    sc = a[..., 192:208].copy().view(np.int8).astype(np.float64)
    d = a[..., 208:210].copy().view("<f2")[..., 0].astype(np.float64)
    y = np.zeros((rows, nb, 256))
    for n in range(2):
        for l in range(32):
            i = l // 16
            qlo, qhh, s = ql[..., n * 64:n * 64 + 64], qh[..., n * 32:n * 32 + 32], sc[..., n * 8:n * 8 + 8]
            q1 = ((qlo[..., l] & 0xF) | (((qhh[..., l] >> 0) & 3) << 4)) - 32
            q2 = ((qlo[..., l + 32] & 0xF) | (((qhh[..., l] >> 2) & 3) << 4)) - 32
            q3 = ((qlo[..., l] >> 4) | (((qhh[..., l] >> 4) & 3) << 4)) - 32
            q4 = ((qlo[..., l + 32] >> 4) | (((qhh[..., l] >> 6) & 3) << 4)) - 32
            b = n * 128
            y[..., b + l] = d * s[..., i] * q1
            y[..., b + l + 32] = d * s[..., i + 2] * q2
            y[..., b + l + 64] = d * s[..., i + 4] * q3
            y[..., b + l + 96] = d * s[..., i + 6] * q4
    return y.reshape(rows, nb * 256)


def make_q8_0(rng, rows, nb):
    a = rng.integers(0, 256, size=(rows, nb, 34), dtype=np.uint8)
    a[..., 0:2] = _f16_cols(rng, (rows, nb, 1), 0.002, 0.03).view(np.uint8)
    return a


def dq_q8_0(a):
    rows, nb, _ = a.shape
    d = a[..., 0:2].copy().view("<f2")[..., 0].astype(np.float64)
    q = a[..., 2:34].copy().view(np.int8).astype(np.float64)
    return (d[..., None] * q).reshape(rows, nb * 32)


def make_q5_0(rng, rows, nb):
    a = rng.integers(0, 256, size=(rows, nb, 22), dtype=np.uint8)
    a[..., 0:2] = _f16_cols(rng, (rows, nb, 1), 0.002, 0.03).view(np.uint8)
    return a


def dq_q5_0(a):
    rows, nb, _ = a.shape
    d = a[..., 0:2].copy().view("<f2")[..., 0].astype(np.float64)
    qh = a[..., 2:6].copy().view("<u4")[..., 0].astype(np.int64)
    qs = a[..., 6:22].astype(np.int64)
    y = np.zeros((rows, nb, 32))
    for j in range(16):
        x0 = ((qs[..., j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16
        x1 = ((qs[..., j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16
        y[..., j] = x0 * d
        y[..., j + 16] = x1 * d
    return y.reshape(rows, nb * 32)


# ------------------------------------------------------------------ cases
@dataclass
class Out:
    buffer: int
    dtype: str                  # f32 | f16 | i32 | u32
    expected: np.ndarray        # compared with the buffer's elements [start : start+len]
    start: int = 0              # element index into the buffer
    atol: float = 1e-4          # absolute, scaled below by max|expected| when rel_to_max
    rtol: float = 1e-3
    exact: bool = False
    label: str = ""


@dataclass
class Case:
    name: str
    kernel: str
    grid: Tuple[int, int, int]          # threadgroups, as erisinky's dispatch() takes them
    tg: Tuple[int, int, int]
    buffers: Dict[int, bytes]           # index -> initial contents
    outs: List[Out]
    desc: str = ""
    tg_mem: Dict[int, int] = field(default_factory=dict)
    inline: Tuple[int, ...] = (5,)      # buffers set as bytes (<= 4096), the rest are files
    note: str = ""
    source: str = "erisinky/src/kernels.metal"   # job `source`, relative to the job file (batch cases: the batch unit)
    fills: Dict[int, dict] = field(default_factory=dict)   # buffer -> gen_jobs `fill` spec (buffers[i] must equal generate(spec))
    mac_decides: str = ""               # non-empty: the reference and the emulator may disagree on an edge; the Mac run decides


NP_DT = {"f32": "<f4", "f16": "<f2", "i32": "<i4", "u32": "<u4"}


def compare(out: Out, buf_bytes: bytes) -> dict:
    arr = np.frombuffer(buf_bytes, NP_DT[out.dtype])
    n = out.expected.size
    got = arr[out.start:out.start + n].astype(np.float64)
    want = np.asarray(out.expected, dtype=np.float64).reshape(-1)
    if out.dtype in ("i32", "u32"):
        bad = int((got != want).sum())
        return {"label": out.label, "n": n, "max_abs": float(np.abs(got - want).max()) if n else 0.0,
                "max_rel": 0.0, "bad": bad, "ok": bad == 0}
    scale = float(np.abs(want).max()) or 1.0
    err = np.abs(got - want)
    rel = err / np.maximum(np.abs(want), 1e-2 * scale)
    ok_el = err <= out.atol * scale + out.rtol * np.abs(want)
    bad = int((~ok_el | ~np.isfinite(got)).sum())
    return {"label": out.label, "n": n, "max_abs": float(err.max()), "max_rel": float(rel.max()),
            "scale": scale, "bad": bad, "ok": bad == 0}


def summarize_diags(report) -> List[dict]:
    """Group a report's diagnostics by (kind, severity, class, hazard, space, file, line)."""
    groups: Dict[tuple, dict] = {}
    for d in report.diagnostics:
        key = (d.get("kind"), d.get("severity"), d.get("class"), d.get("hazard"), d.get("space"),
               d.get("file"), d.get("line"))
        g = groups.setdefault(key, {"kind": key[0], "severity": key[1], "class": key[2], "hazard": key[3],
                                    "space": key[4], "file": key[5], "line": key[6], "count": 0,
                                    "message": d.get("message")})
        g["count"] += int(d.get("count") or 1)
    return list(groups.values())


def run_case(lib, case: Case, checks=None, deterministic: bool = False) -> dict:
    from metalemu import host
    bufs = {i: host.Buffer.from_bytes(b) for i, b in case.buffers.items()}
    t0 = time.perf_counter()
    rep = lib.dispatch(case.kernel, threadgroups=case.grid, threadgroup=case.tg, buffers=bufs,
                       threadgroup_memory=case.tg_mem or None, checks=checks, deterministic=deterministic)
    wall = time.perf_counter() - t0
    cmp_ = [compare(o, bufs[o.buffer].tobytes()) for o in case.outs]
    warm = []                                   # three more dispatches on fresh buffers: the first call pays one-time costs
    for _ in range(3):
        b2 = {i: host.Buffer.from_bytes(b) for i, b in case.buffers.items()}
        t1 = time.perf_counter()
        lib.dispatch(case.kernel, threadgroups=case.grid, threadgroup=case.tg, buffers=b2,
                     threadgroup_memory=case.tg_mem or None, checks=checks, deterministic=deterministic)
        warm.append(time.perf_counter() - t1)
    return {"seconds": wall, "warm_seconds": min(warm), "ok_report": rep.ok, "diagnostics": summarize_diags(rep),
            "compare": cmp_, "counters": getattr(rep, "counters", None)}
