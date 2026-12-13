#!/usr/bin/env python3
"""Job format v1: schema, buffer generators, and the generated job sets.

A job is one kernel dispatch described in JSON (see validation/README.md). The same
file runs on the Mac (validation/mac/metal_run.swift) and through the emulator, so
every buffer a job names must come out bit-identical on both sides. This module is
the Python half of that promise: `generate()` implements each generator exactly as
metal_run.swift does, and KNOWN pins the first values the Swift side must match.

    python3 validation/gen_jobs.py generate            write validation/jobs/{calib,sweep,sweep2,sweep3}
    python3 validation/gen_jobs.py check [PATH ...]    validate job, batch or directory
    python3 validation/gen_jobs.py known [--swift]     the known-value table
    python3 validation/gen_jobs.py hashes PATH [--only a,b]   sha256 of each input buffer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOBS_DIR = HERE / "jobs"
DATA_DIR = HERE / "data" / "metal-calib"

FORMAT_JOB = "metal-job/1"
FORMAT_BATCH = "metal-batch/1"
FORMAT_RESULTS = "metal-results/1"
FORMAT_REFERENCE = "metal-reference/1"

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# dtype -> (numpy dtype, bytes, is_float)
DTYPES = {
    "u8": (np.dtype("<u1"), 1, False), "i8": (np.dtype("<i1"), 1, False),
    "u16": (np.dtype("<u2"), 2, False), "i16": (np.dtype("<i2"), 2, False),
    "u32": (np.dtype("<u4"), 4, False), "i32": (np.dtype("<i4"), 4, False),
    "f16": (np.dtype("<f2"), 2, True), "f32": (np.dtype("<f4"), 4, True),
}
INLINE_TYPES = set(DTYPES) | {"u64", "i64"}
MAX_SETBYTES = 4096          # Metal's setBytes limit
MAX_TG_BYTES = 32768         # threadgroup memory limit on Apple GPUs
MAX_TG_THREADS = 1024


class JobError(ValueError):
    """A job, batch or reference file that does not follow the format."""

    def __init__(self, problems, where=None):
        if isinstance(problems, str):
            problems = [problems]
        self.problems = list(problems)
        self.where = str(where) if where is not None else None
        prefix = f"{self.where}: " if self.where else ""
        super().__init__(prefix + "; ".join(self.problems))


# --------------------------------------------------------------------------- RNG
#
# Counter-based, so element i does not depend on element i-1 and a buffer of any
# size is a vectorised expression in numpy and a loop in Swift.
#
#   mix32(x):  x ^= x >> 16;  x *= 0x7feb352d;  x ^= x >> 15;  x *= 0x846ca68b;  x ^= x >> 16
#   rng_u32(seed, i) = mix32( mix32(i) ^ mix32(seed + 0x9E3779B9) )        (all uint32, wrapping)
#
# mix32 is Chris Wellons' "lowbias32". random_f32 maps r = rng_u32 to
#   float(int(r >> 8) - 2^23) * 2^-23 * scale            exact until the final multiply
# so every value is k * 2^-23 in [-1, 1) before scaling, and Swift and numpy round the
# one multiplication by `scale` the same way (IEEE binary32).

_M1 = np.uint32(0x7FEB352D)
_M2 = np.uint32(0x846CA68B)
_GOLD = 0x9E3779B9


def mix32(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> np.uint32(16))
    x = x * _M1
    x = x ^ (x >> np.uint32(15))
    x = x * _M2
    x = x ^ (x >> np.uint32(16))
    return x


def rng_u32(seed: int, start: int, count: int) -> np.ndarray:
    """rng_u32(seed, i) for i in [start, start + count)."""
    with np.errstate(over="ignore"):
        idx = (np.arange(start, start + count, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        s = mix32(np.array([(seed + _GOLD) & 0xFFFFFFFF], dtype=np.uint32))[0]
        return mix32(mix32(idx) ^ s)


def calib_hash32(idx: np.ndarray) -> np.ndarray:
    """hash32 from metal-calib/kernels.metal, so `unit_*` reproduces its fill kernels."""
    with np.errstate(over="ignore"):
        h = idx * np.uint32(2654435761)
        h = h ^ (h >> np.uint32(15))
        h = h * np.uint32(2246822519)
        h = h ^ (h >> np.uint32(13))
    return h


def _u32_range(v, what):
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 0xFFFFFFFF:
        raise JobError(f"{what} must be an integer in [0, 2^32), got {v!r}")
    return v


def _f32(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise JobError(f"{what} must be a number, got {v!r}")
    with np.errstate(over="ignore"):
        x = np.float32(v)
    if not np.isfinite(x):
        raise JobError(f"{what} is not a finite float32: {v!r}")
    return x


# generator name -> (element dtype, required keys, optional keys)
GENERATORS = {
    "zeros": (None, {"bytes"}, set()),
    "constant_u32": ("u32", {"count", "value"}, set()),
    "constant_f32": ("f32", {"count", "value"}, set()),
    "arange_u32": ("u32", {"count"}, {"start", "step"}),
    "arange_f32": ("f32", {"count"}, {"start", "step"}),
    "random_u32": ("u32", {"count", "seed"}, {"mod"}),
    "random_f32": ("f32", {"count", "seed"}, {"scale"}),
    "random_f16": ("f16", {"count", "seed"}, {"scale"}),
    "unit_f32": ("f32", {"count"}, set()),
    "unit_f16": ("f16", {"count"}, set()),
}


def fill_size(spec: dict) -> int:
    """Bytes a `fill` spec produces."""
    name = spec["fill"]
    dtype, _, _ = GENERATORS[name]
    if name == "zeros":
        return spec["bytes"]
    return spec["count"] * DTYPES[dtype][1]


def check_fill(spec: dict, where: str = "fill"):
    name = spec.get("fill")
    if name not in GENERATORS:
        raise JobError(f"{where}: unknown generator {name!r} (known: {', '.join(sorted(GENERATORS))})")
    dtype, req, opt = GENERATORS[name]
    keys = set(spec) - {"fill"}
    if keys - req - opt:
        raise JobError(f"{where}: {name} does not take {sorted(keys - req - opt)}")
    if req - keys:
        raise JobError(f"{where}: {name} needs {sorted(req - keys)}")
    for k in ("count", "bytes"):
        if k in spec and (not isinstance(spec[k], int) or isinstance(spec[k], bool) or not 1 <= spec[k] < 2**32):
            raise JobError(f"{where}: {k} must be an integer in [1, 2^32), got {spec[k]!r}")
    if "seed" in spec:
        _u32_range(spec["seed"], f"{where}: seed")
    if "mod" in spec and (not isinstance(spec["mod"], int) or isinstance(spec["mod"], bool) or not 1 <= spec["mod"] <= 2**32):
        raise JobError(f"{where}: mod must be an integer in [1, 2^32]")
    if name == "constant_u32":
        _u32_range(spec["value"], f"{where}: value")
    if name == "constant_f32":
        _f32(spec["value"], f"{where}: value")
    if "scale" in spec:
        _f32(spec["scale"], f"{where}: scale")
    for k in ("start", "step"):
        if k in spec and (not isinstance(spec[k], int) or isinstance(spec[k], bool) or abs(spec[k]) >= 2**40):
            raise JobError(f"{where}: {k} must be an integer with |{k}| < 2^40")


_CHUNK = 1 << 22


def _chunk_values(name: str, spec: dict, start: int, n: int) -> np.ndarray:
    """Elements [start, start + n) of generator `name` as a little-endian array."""
    with np.errstate(over="ignore", invalid="ignore"):
        if name == "constant_u32":
            return np.full(n, spec["value"], dtype="<u4")
        if name == "constant_f32":
            return np.full(n, _f32(spec["value"], "value"), dtype="<f4")
        if name in ("arange_u32", "arange_f32"):
            v = np.int64(spec.get("start", 0)) + np.arange(start, start + n, dtype=np.int64) * np.int64(spec.get("step", 1))
            if name == "arange_u32":
                return (v & np.int64(0xFFFFFFFF)).astype("<u4")
            return v.astype(np.float32).astype("<f4")
        if name in ("random_u32", "random_f32", "random_f16"):
            r = rng_u32(spec["seed"], start, n)
            if name == "random_u32":
                if "mod" in spec:
                    r = r % np.uint32(spec["mod"]) if spec["mod"] < 2**32 else r
                return r.astype("<u4")
            f = ((r >> np.uint32(8)).astype(np.int64) - np.int64(8388608)).astype(np.float32) * np.float32(2.0**-23)
            f = f * _f32(spec.get("scale", 1.0), "scale")
            return f.astype("<f4") if name == "random_f32" else f.astype(np.float16).astype("<f2")
        if name in ("unit_f32", "unit_f16"):
            idx = (np.arange(start, start + n, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            h = calib_hash32(idx)
            f = (h & np.uint32(0xFFFF)).astype(np.float32) / np.float32(65536.0) - np.float32(0.5)
            return f.astype("<f4") if name == "unit_f32" else f.astype(np.float16).astype("<f2")
    raise JobError(f"unknown generator {name!r}")


def generate(spec: dict) -> bytes:
    """The bytes of a `fill` spec, exactly as metal_run.swift generates them."""
    check_fill(spec)
    name = spec["fill"]
    if name == "zeros":
        return bytes(spec["bytes"])
    dtype, _, _ = GENERATORS[name]
    count = spec["count"]
    out = np.empty(count, dtype=DTYPES[dtype][0])
    for s in range(0, count, _CHUNK):
        n = min(_CHUNK, count - s)
        out[s:s + n] = _chunk_values(name, spec, s, n)
    return out.tobytes()


def pack_inline(items) -> bytes:
    """Little-endian bytes of an `inline` list of [type, value] pairs."""
    out = bytearray()
    for it in items:
        t, v = it
        if t == "f32":
            out += struct.pack("<f", float(_f32(v, "inline f32")))
        elif t == "f16":
            out += np.float16(np.float64(v)).astype("<f2").tobytes()
        else:
            fmt = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i", "u64": "<Q", "i64": "<q"}[t]
            out += struct.pack(fmt, v)
    return bytes(out)


def buffer_bytes(spec: dict, base_dir: Path | None) -> bytes:
    """Initial contents of one buffer spec (file, fill, inline or hex)."""
    if "file" in spec:
        return (Path(base_dir or ".") / spec["file"]).read_bytes()
    if "fill" in spec:
        return generate(spec)
    if "inline" in spec:
        return pack_inline(spec["inline"])
    if "hex" in spec:
        return bytes.fromhex(spec["hex"])
    raise JobError("buffer spec has none of file, fill, inline, hex")


def buffer_size(spec: dict, base_dir: Path | None = None) -> int | None:
    """Size in bytes without generating anything; None if it cannot be known (missing file)."""
    if "fill" in spec:
        return fill_size(spec)
    if "inline" in spec:
        return sum(DTYPES[t][1] if t in DTYPES else 8 for t, _ in spec["inline"])
    if "hex" in spec:
        return len(spec["hex"]) // 2
    if "file" in spec:
        p = Path(base_dir or ".") / spec["file"]
        return p.stat().st_size if p.exists() else None
    return None


# ----------------------------------------------------------------- validation

JOB_KEYS = {"format", "name", "description", "source", "defines", "language", "kernel", "dispatch",
            "threadgroup_memory", "buffers", "outputs", "timing", "meta"}
TIMING_KEYS = {"enabled", "warmup", "reps", "inner", "target_ms", "max_inner"}
OUTPUT_KEYS = {"buffer", "dtype", "exact", "rtol", "atol", "save_bytes", "check_indices"}
BUFFER_KINDS = ("file", "fill", "inline", "hex")
TIMING_DEFAULTS = {"enabled": True, "warmup": 2, "reps": 9, "inner": "auto", "target_ms": 20.0, "max_inner": 256}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def validate_job(job: dict, base_dir: Path | None = None, check_files: bool = True) -> None:
    """Raise JobError listing every problem. With check_files, `source` and `file` buffers must exist."""
    p: list[str] = []
    if not isinstance(job, dict):
        raise JobError("a job is a JSON object")
    if job.get("format") != FORMAT_JOB:
        p.append(f"format must be {FORMAT_JOB!r}, got {job.get('format')!r}")
    extra = set(job) - JOB_KEYS
    if extra:
        p.append(f"unknown keys {sorted(extra)}")
    name = job.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        p.append(f"name must match {NAME_RE.pattern}, got {name!r}")

    def rel(path, what, dotdot=False):
        if (not isinstance(path, str) or not path or path.startswith("/") or "\\" in path
                or (not dotdot and ".." in Path(path).parts)):
            p.append(f"{what} must be a relative path{'' if dotdot else ' without ..'}, got {path!r}")
            return False
        return True

    src = job.get("source")
    if rel(src, "source", dotdot=True) and check_files and base_dir is not None and not (Path(base_dir) / src).is_file():
        p.append(f"source file {src!r} not found next to the job")
    if not isinstance(job.get("kernel"), str) or not IDENT_RE.match(job.get("kernel", "")):
        p.append(f"kernel must be an identifier, got {job.get('kernel')!r}")
    defs = job.get("defines", {})
    if not isinstance(defs, dict):
        p.append("defines must be an object")
    else:
        for k, v in defs.items():
            if not IDENT_RE.match(k):
                p.append(f"define name {k!r} is not an identifier")
            if isinstance(v, bool) or not isinstance(v, (int, str)):
                p.append(f"define {k} must be an integer or string, got {v!r}")
    if "language" in job and not (isinstance(job["language"], str) and re.fullmatch(r"\d+\.\d+", job["language"])):
        p.append(f"language must look like '3.2', got {job['language']!r}")

    d = job.get("dispatch")
    if not isinstance(d, dict) or set(d) != {"mode", "grid", "threadgroup"}:
        p.append("dispatch must be {mode, grid, threadgroup}")
    else:
        if d["mode"] not in ("threads", "threadgroups"):
            p.append(f"dispatch.mode must be threads or threadgroups, got {d['mode']!r}")
        for k in ("grid", "threadgroup"):
            v = d[k]
            if not (isinstance(v, list) and len(v) == 3 and all(_is_int(x) and x >= 1 for x in v)):
                p.append(f"dispatch.{k} must be three integers >= 1, got {v!r}")
            elif k == "threadgroup" and v[0] * v[1] * v[2] > MAX_TG_THREADS:
                p.append(f"dispatch.threadgroup has {v[0] * v[1] * v[2]} threads, more than {MAX_TG_THREADS}")
            elif k == "grid" and max(v) >= 2**31:
                p.append("dispatch.grid dimension too large")

    tgm = job.get("threadgroup_memory", {})
    if not isinstance(tgm, dict):
        p.append("threadgroup_memory must be an object index -> bytes")
    else:
        for k, v in tgm.items():
            if not (k.isdigit() and int(k) < 31):
                p.append(f"threadgroup_memory index {k!r} must be an integer 0..30 as a string")
            if not (_is_int(v) and 16 <= v <= MAX_TG_BYTES and v % 16 == 0):
                p.append(f"threadgroup_memory[{k}] must be a multiple of 16 in [16, {MAX_TG_BYTES}], got {v!r}")

    bufs = job.get("buffers")
    sizes: dict[int, int | None] = {}
    inline_idx: set[int] = set()
    if not isinstance(bufs, dict) or not bufs:
        p.append("buffers must be a non-empty object index -> spec")
        bufs = {}
    for k, spec in bufs.items():
        if not (isinstance(k, str) and k.isdigit() and int(k) < 31 and str(int(k)) == k):
            p.append(f"buffer index {k!r} must be an integer 0..30 as a string")
            continue
        i = int(k)
        if not isinstance(spec, dict):
            p.append(f"buffers[{k}] must be an object")
            continue
        kinds = [x for x in BUFFER_KINDS if x in spec]
        if len(kinds) != 1:
            p.append(f"buffers[{k}] needs exactly one of {', '.join(BUFFER_KINDS)}")
            continue
        kind = kinds[0]
        try:
            if kind == "fill":
                check_fill(spec, f"buffers[{k}]")
            elif kind == "file":
                if set(spec) != {"file"}:
                    raise JobError(f"buffers[{k}]: file takes no other keys")
                if rel(spec["file"], f"buffers[{k}].file") is False:
                    continue
            elif kind == "inline":
                if set(spec) != {"inline"}:
                    raise JobError(f"buffers[{k}]: inline takes no other keys")
                items = spec["inline"]
                if not isinstance(items, list) or not items:
                    raise JobError(f"buffers[{k}].inline must be a non-empty list of [type, value]")
                for it in items:
                    if not (isinstance(it, list) and len(it) == 2 and it[0] in INLINE_TYPES):
                        raise JobError(f"buffers[{k}].inline item {it!r} must be [type, value], type in {sorted(INLINE_TYPES)}")
                    t, v = it
                    if t in ("f32", "f16"):
                        _f32(v, f"buffers[{k}].inline")
                    else:
                        bits = int(t[1:])
                        lo, hi = (0, 2**bits - 1) if t[0] == "u" else (-2**(bits - 1), 2**(bits - 1) - 1)
                        if not _is_int(v) or not lo <= v <= hi:
                            raise JobError(f"buffers[{k}].inline {t} value {v!r} out of range")
                inline_idx.add(i)
            elif kind == "hex":
                if set(spec) != {"hex"}:
                    raise JobError(f"buffers[{k}]: hex takes no other keys")
                if not (isinstance(spec["hex"], str) and re.fullmatch(r"([0-9a-fA-F]{2})+", spec["hex"])):
                    raise JobError(f"buffers[{k}].hex must be an even-length hex string")
                inline_idx.add(i)
        except JobError as e:
            p.extend(e.problems)
            continue
        size = buffer_size(spec, base_dir)
        if size is None:
            if check_files:
                p.append(f"buffers[{k}]: file {spec['file']!r} not found next to the job")
        elif size < 1:
            p.append(f"buffers[{k}] is empty")
        elif i in inline_idx and size > MAX_SETBYTES:
            p.append(f"buffers[{k}] is inline ({size} bytes); setBytes takes at most {MAX_SETBYTES}")
        sizes[i] = size

    outs = job.get("outputs")
    if not isinstance(outs, list) or not outs:
        p.append("outputs must be a non-empty list")
        outs = []
    seen_out = set()
    for n, o in enumerate(outs):
        w = f"outputs[{n}]"
        if not isinstance(o, dict):
            p.append(f"{w} must be an object")
            continue
        if set(o) - OUTPUT_KEYS:
            p.append(f"{w}: unknown keys {sorted(set(o) - OUTPUT_KEYS)}")
        b = o.get("buffer")
        if not _is_int(b) or b not in sizes:
            p.append(f"{w}.buffer {b!r} is not a buffer of the job")
            continue
        if b in inline_idx:
            p.append(f"{w}.buffer {b} is inline (setBytes) and cannot be captured")
        if b in seen_out:
            p.append(f"{w}.buffer {b} listed twice")
        seen_out.add(b)
        dt = o.get("dtype")
        if dt not in DTYPES:
            p.append(f"{w}.dtype must be one of {sorted(DTYPES)}, got {dt!r}")
            continue
        _, isz, isf = DTYPES[dt]
        exact = o.get("exact")
        has_tol = "rtol" in o or "atol" in o
        if exact is True and has_tol:
            p.append(f"{w}: exact excludes rtol/atol")
        elif exact is not True and not (("rtol" in o) and ("atol" in o)):
            p.append(f"{w}: state the tolerance: exact=true, or both rtol and atol")
        elif exact is not None and not isinstance(exact, bool):
            p.append(f"{w}.exact must be a boolean")
        if (has_tol or exact is False) and not isf:
            p.append(f"{w}: rtol/atol apply to f16/f32 outputs only; use exact for {dt}")
        for k in ("rtol", "atol"):
            if k in o and (isinstance(o[k], bool) or not isinstance(o[k], (int, float)) or o[k] < 0):
                p.append(f"{w}.{k} must be a number >= 0")
        size = sizes[b]
        if size is not None and size % isz:
            p.append(f"{w}: buffer {b} is {size} bytes, not a multiple of {dt}'s {isz}")
        if "save_bytes" in o:
            sb = o["save_bytes"]
            if not _is_int(sb) or sb < isz or sb % isz or (size is not None and sb > size):
                p.append(f"{w}.save_bytes must be a multiple of {isz} within the buffer, got {sb!r}")
        if "check_indices" in o:
            ci = o["check_indices"]
            if not (isinstance(ci, list) and ci and all(_is_int(x) and x >= 0 for x in ci)):
                p.append(f"{w}.check_indices must be a non-empty list of element indices")
            elif size is not None and max(ci) >= size // isz:
                p.append(f"{w}.check_indices has an index past the buffer ({size // isz} elements)")

    t = job.get("timing", {})
    if not isinstance(t, dict):
        p.append("timing must be an object")
    else:
        if set(t) - TIMING_KEYS:
            p.append(f"timing: unknown keys {sorted(set(t) - TIMING_KEYS)}")
        if "enabled" in t and not isinstance(t["enabled"], bool):
            p.append("timing.enabled must be a boolean")
        for k, lo in (("warmup", 0), ("reps", 1), ("max_inner", 1)):
            if k in t and not (_is_int(t[k]) and t[k] >= lo):
                p.append(f"timing.{k} must be an integer >= {lo}")
        if "inner" in t and not (t["inner"] == "auto" or (_is_int(t["inner"]) and t["inner"] >= 1)):
            p.append("timing.inner must be 'auto' or an integer >= 1")
        if "target_ms" in t and (isinstance(t["target_ms"], bool) or not isinstance(t["target_ms"], (int, float)) or t["target_ms"] <= 0):
            p.append("timing.target_ms must be a number > 0")
    if "meta" in job and not isinstance(job["meta"], dict):
        p.append("meta must be an object")
    if p:
        raise JobError(p, job.get("name"))


def timing_settings(job: dict) -> dict:
    """The job's timing block with defaults filled in."""
    return {**TIMING_DEFAULTS, **job.get("timing", {})}


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise JobError(f"not valid JSON: {e}", path) from e


def load_job(path: Path, check_files: bool = True) -> dict:
    path = Path(path)
    job = load_json(path)
    try:
        validate_job(job, path.parent, check_files)
    except JobError as e:
        raise JobError(e.problems, path) from e
    return job


def collect_jobs(path: Path, _seen=None) -> list[tuple[Path, dict]]:
    """Resolve a job file, a batch file (which may list other batches) or a directory
    (its batch.json) to [(job_path, job)], in order, names unique."""
    path = Path(path)
    _seen = _seen if _seen is not None else set()
    if path.is_dir():
        if not (path / "batch.json").is_file():
            # no batch file: every job file in the directory, in name order (other JSON files, such as a
            # reference.json, are not jobs and are skipped)
            out = []
            for f in sorted(path.glob("*.json")):
                if isinstance(load_json(f), dict) and load_json(f).get("format") in (FORMAT_JOB, FORMAT_BATCH):
                    out += collect_jobs(f, _seen)
            if not out:
                raise JobError("directory has no batch.json and no job files", path)
            return out
        path = path / "batch.json"
    real = path.resolve()
    if real in _seen:
        raise JobError("batch includes itself", path)
    doc = load_json(path)
    out: list[tuple[Path, dict]] = []
    if isinstance(doc, dict) and doc.get("format") == FORMAT_BATCH:
        if set(doc) - {"format", "description", "jobs"}:
            raise JobError(f"unknown keys {sorted(set(doc) - {'format', 'description', 'jobs'})}", path)
        entries = doc.get("jobs")
        if not (isinstance(entries, list) and entries and all(isinstance(e, str) for e in entries)):
            raise JobError("batch.jobs must be a non-empty list of relative paths", path)
        for e in entries:
            if e.startswith("/") or ".." in Path(e).parts:
                raise JobError(f"batch entry {e!r} must be a relative path without '..'", path)
            out += collect_jobs(path.parent / e, _seen | {real})
    else:
        out.append((path, load_job(path)))
    names = [j["name"] for _, j in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise JobError(f"duplicate job names {sorted(dup)}", path)
    return out


def output_dtype(job: dict, buffer: int) -> str:
    for o in job["outputs"]:
        if o["buffer"] == buffer:
            return o["dtype"]
    raise KeyError(buffer)


def expected_outputs(job: dict) -> dict[int, dict]:
    return {o["buffer"]: o for o in job["outputs"]}


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def input_hashes(job: dict, base_dir: Path) -> dict[str, dict]:
    """What `metal_run --dry-run` reports: bytes and sha256 of every buffer as created."""
    return {k: {"bytes": len(b), "sha256": sha256_hex(b)}
            for k, b in ((k, buffer_bytes(s, base_dir)) for k, s in sorted(job["buffers"].items(), key=lambda kv: int(kv[0])))}


# ------------------------------------------------------------- known values
#
# Each entry: a generator spec, the first element bit patterns (hex, element width) and the
# sha256 of the whole buffer. metal_run.swift carries the same table (between the BEGIN/END
# KNOWN markers) and checks it with `metal_run --selftest`; tests/test_jobs.py checks that
# the two tables are identical and that this module reproduces them.

KNOWN_SPECS = [
    {"fill": "zeros", "bytes": 64},
    {"fill": "constant_u32", "count": 40, "value": 3735928559},
    {"fill": "constant_f32", "count": 40, "value": 1.5},
    {"fill": "arange_u32", "count": 1000},
    {"fill": "arange_u32", "count": 1000, "start": 4294967290, "step": 3},
    {"fill": "arange_f32", "count": 1000, "start": 16777210, "step": 1},
    {"fill": "random_u32", "count": 1000, "seed": 1},
    {"fill": "random_u32", "count": 1000, "seed": 2, "mod": 1000},
    {"fill": "random_f32", "count": 1000, "seed": 1},
    {"fill": "random_f32", "count": 1000, "seed": 7, "scale": 0.1},
    {"fill": "random_f16", "count": 1000, "seed": 3, "scale": 4.0},
    {"fill": "unit_f32", "count": 1000},
    {"fill": "unit_f16", "count": 1000},
]


def known_table() -> list[dict]:
    table = []
    for spec in KNOWN_SPECS:
        data = generate(spec)
        name = spec["fill"]
        dtype = GENERATORS[name][0] or "u8"
        npdt, isz, _ = DTYPES[dtype]
        words = np.frombuffer(data, dtype=npdt.newbyteorder("<"))[:4].view(f"<u{isz}")
        table.append({"spec": spec, "first": [f"{int(w):0{2 * isz}x}" for w in words], "sha256": sha256_hex(data)})
    return table


def known_swift() -> str:
    """The Swift literal for metal_run.swift's KNOWN block (kept in sync by a test)."""
    lines = ["let knownValues: [(spec: String, first: [String], sha256: String)] = ["]
    for k in known_table():
        spec = json.dumps(k["spec"], sort_keys=True, separators=(",", ":"))
        first = ", ".join(f'"{w}"' for w in k["first"])
        lines.append(f'    (spec: #"{spec}"#, first: [{first}], sha256: "{k["sha256"]}"),')
    lines.append("]")
    return "\n".join(lines)


def sync_swift(path: Path) -> bool:
    """Rewrite the KNOWN block of metal_run.swift from this module. True if the file changed."""
    text = path.read_text()
    m = re.search(r"(// BEGIN KNOWN[^\n]*\n)(.*?)(// END KNOWN)", text, re.S)
    if not m:
        raise JobError("no BEGIN KNOWN / END KNOWN markers", path)
    new = text[:m.start(2)] + known_swift() + "\n" + text[m.start(3):]
    if new != text:
        path.write_text(new)
    return new != text


def swift_known_block(path: Path) -> str:
    m = re.search(r"// BEGIN KNOWN[^\n]*\n(.*?)// END KNOWN", path.read_text(), re.S)
    if not m:
        raise JobError("no BEGIN KNOWN / END KNOWN markers", path)
    return m.group(1).rstrip("\n")


# ------------------------------------------------------------ compare helpers

def decode(data: bytes, dtype: str) -> np.ndarray:
    npdt, isz, _ = DTYPES[dtype]
    n = len(data) // isz
    return np.frombuffer(data[: n * isz], dtype=npdt)


def compare_arrays(got: np.ndarray, want: np.ndarray, dtype: str, tol: dict) -> dict:
    """Compare two decoded arrays under a tolerance block {exact | rtol, atol}.
    Returns {ok, n, n_bad, max_abs, max_rel, first_bad}. |got - want| <= atol + rtol * |want|;
    both NaN is equal, equal infinities are equal; exact means bit-identical."""
    n = min(len(got), len(want))
    got, want = got[:n], want[:n]
    isf = DTYPES[dtype][2]
    if tol.get("exact") is True:
        _, isz, _ = DTYPES[dtype]
        gb = got.view(f"<u{isz}")
        wb = want.view(f"<u{isz}")
        bad = gb != wb
        if isf:   # two NaNs are equal whatever their payload
            bad &= ~(np.isnan(got) & np.isnan(want))
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64)) if n else np.zeros(0)
        diff = np.where(bad, np.nan_to_num(diff, nan=np.inf), 0.0)
        max_abs = float(diff.max()) if n else 0.0
        max_rel = None
    else:
        g = got.astype(np.float64)
        w = want.astype(np.float64)
        same = (g == w) | (np.isnan(g) & np.isnan(w))
        with np.errstate(invalid="ignore", over="ignore"):
            err = np.abs(g - w)
            bad = ~same & ~(err <= tol["atol"] + tol["rtol"] * np.abs(w))
            err = np.where(same, 0.0, err)
            rel = np.where(same, 0.0, err / np.maximum(np.abs(w), 1e-300))
        max_abs = float(np.nanmax(err)) if n else 0.0
        max_rel = float(np.nanmax(rel)) if n else 0.0
    nb = int(bad.sum())
    first = int(np.argmax(bad)) if nb else None
    return {"ok": nb == 0, "n": n, "n_bad": nb, "max_abs": max_abs, "max_rel": max_rel, "first_bad": first}


def tolerance_of(out: dict) -> dict:
    return {"exact": True} if out.get("exact") is True else {"rtol": out["rtol"], "atol": out["atol"]}


# ----------------------------------------------------------------- calib set
#
# Everything below reproduces metal-calib/metal_bench.swift as job files.

SRC = "kernels.metal"
ALU_N = 1 << 22
ALU_K = 4096
MV_ROWS, MV_COLS = 8192, 4096


def grid_of(n: int, wg: int = 64) -> dict:
    """metal_bench.swift's grid(): groups of wg threads, at most 32768 groups in x, the rest in y;
    kernels index element i = g.y * row + g.x with row = gx * wg."""
    groups = max(1, -(-n // wg))
    gx = min(groups, 32768)
    gy = -(-groups // gx)
    return {"gx": gx, "gy": gy, "wg": wg, "row": gx * wg}


def params_buffer(n, row, k=0, cols=0, a=0.0, b=0.0) -> dict:
    """The 32-byte `struct P` of kernels.metal, bound with setBytes at buffer 0."""
    return {"inline": [["u32", n], ["u32", row], ["u32", k], ["u32", cols], ["f32", a], ["f32", b], ["u32", 0], ["u32", 0]]}


def dispatch_of(g: dict) -> dict:
    return {"mode": "threadgroups", "grid": [g["gx"], g["gy"], 1], "threadgroup": [g["wg"], 1, 1]}


def _job(name, desc, kernel, g, buffers, outputs, timing=None, source=SRC, meta=None) -> dict:
    job = {"format": FORMAT_JOB, "name": name, "description": desc, "source": source, "kernel": kernel,
           "dispatch": dispatch_of(g), "buffers": {str(k): v for k, v in buffers.items()}, "outputs": outputs}
    if timing:
        job["timing"] = timing
    if meta:
        job["meta"] = meta
    return job


F32_TOL = {"rtol": 1e-4, "atol": 1e-4}
HEAD = 1 << 20     # bytes of a large output kept as .bin; the sha256 still covers all of it


def _out(buffer, dtype, size_bytes, indices, exact=False, tol=None):
    o = {"buffer": buffer, "dtype": dtype}
    o.update({"exact": True} if exact else (tol or F32_TOL))
    if size_bytes > HEAD:
        o["save_bytes"] = HEAD
    o["check_indices"] = indices
    return o


def calib_jobs() -> list[dict]:
    jobs: list[dict] = []
    cpu_note = "metal-calib/metal_bench.swift"

    # tiny: the dispatch-cost kernel. 1000 dispatches per command buffer, as in metal_bench.
    g = grid_of(1, 1)
    jobs.append(_job("calib_tiny", f"One thread adds p.a to d[0]; per-dispatch cost, {cpu_note} 'dispatch' test.", "tiny", g,
                     {0: params_buffer(1, g["row"], a=1.0), 1: {"fill": "zeros", "bytes": 16}},
                     [_out(1, "f32", 16, [0], exact=True)],
                     timing={"inner": 1000},
                     meta={"calib": {"kind": "dispatch"}}))

    # fill kernels: functional only, they are the inputs of everything else
    for ft, dt, size in (("f32", "f32", 4), ("f16", "f16", 2)):
        n = 1 << 18
        g = grid_of(n)
        jobs.append(_job(f"calib_fill_{ft}", f"fill_{ft}: d[i] = {ft}(unit(i)); the hash the other jobs' unit_{ft} generator reproduces.",
                         f"fill_{ft}", g,
                         {0: params_buffer(n, g["row"]), 1: {"fill": "zeros", "bytes": n * size}},
                         [_out(1, dt, n * size, [0, 1, n - 1], exact=True)],
                         meta={"calib": {"kind": "fill"}}))

    # bandwidth: copy (8 B/element) and triad (12 B/element)
    for mb in (4, 64, 256):
        n = (mb << 20) // 4
        g = grid_of(n)
        jobs.append(_job(f"calib_copy_f32_{mb}mb", f"copy_f32, {mb} MB per buffer.", "copy_f32", g,
                         {0: params_buffer(n, g["row"], a=3.0), 1: {"fill": "unit_f32", "count": n}, 2: {"fill": "zeros", "bytes": n * 4}},
                         [_out(2, "f32", n * 4, [0, 1, n - 1], exact=True)],
                         meta={"calib": {"kind": "bandwidth", "kernel": "copy_f32", "mb_per_buffer": mb}}))
    for mb in (4, 64, 256):
        n = (mb << 20) // 4
        g = grid_of(n)
        jobs.append(_job(f"calib_triad_f32_{mb}mb", f"triad_f32 (d = s1 + 3 s2), {mb} MB per buffer.", "triad_f32", g,
                         {0: params_buffer(n, g["row"], a=3.0), 1: {"fill": "unit_f32", "count": n}, 2: {"fill": "unit_f32", "count": n},
                          3: {"fill": "zeros", "bytes": n * 4}},
                         [_out(3, "f32", n * 4, [0, 1, n - 1], exact=True)],
                         meta={"calib": {"kind": "bandwidth", "kernel": "triad_f32", "mb_per_buffer": mb}}))

    # arithmetic: 4M threads x 4096 dependent multiply-adds
    for kernel, dt, tol in (("alu_f32", "f32", F32_TOL), ("alu_f16", "f32", {"rtol": 1e-3, "atol": 1e-3}), ("alu_u32", "u32", None)):
        g = grid_of(ALU_N)
        jobs.append(_job(f"calib_{kernel}", f"{kernel}: {ALU_K} dependent multiply-adds per thread, {ALU_N} threads.", kernel, g,
                         {0: params_buffer(ALU_N, g["row"], k=ALU_K, a=0.999, b=0.001), 1: {"fill": "zeros", "bytes": ALU_N * 4}},
                         [_out(1, dt, ALU_N * 4, [1, 2, ALU_N - 1], exact=tol is None, tol=tol)],
                         meta={"calib": {"kind": "alu", "kernel": kernel}}))

    # threadgroup-size sweep (64 is calib_alu_f32 / calib_copy_f32_64mb)
    for wg in (32, 128, 256, 512, 1024):
        g = grid_of(ALU_N, wg)
        jobs.append(_job(f"calib_tg_alu_f32_wg{wg}", f"alu_f32 at {wg} threads per threadgroup.", "alu_f32", g,
                         {0: params_buffer(ALU_N, g["row"], k=ALU_K, a=0.999, b=0.001), 1: {"fill": "zeros", "bytes": ALU_N * 4}},
                         [_out(1, "f32", ALU_N * 4, [1, 2, ALU_N - 1])],
                         meta={"calib": {"kind": "threadgroup", "kernel": "alu_f32", "threads_per_group": wg}}))
    n = (64 << 20) // 4
    for wg in (32, 128, 256, 512, 1024):
        g = grid_of(n, wg)
        jobs.append(_job(f"calib_tg_copy_f32_wg{wg}", f"copy_f32, 64 MB per buffer, at {wg} threads per threadgroup.", "copy_f32", g,
                         {0: params_buffer(n, g["row"]), 1: {"fill": "unit_f32", "count": n}, 2: {"fill": "zeros", "bytes": n * 4}},
                         [_out(2, "f32", n * 4, [0, 1, n - 1], exact=True)],
                         meta={"calib": {"kind": "threadgroup", "kernel": "copy_f32", "threads_per_group": wg}}))

    # matrix-vector product, 1..8 token columns, f32 and f16 weights
    for ft, size in (("f32", 4), ("f16", 2)):
        for t in range(1, 9):
            g = grid_of(MV_ROWS)
            jobs.append(_job(f"calib_matvec_{ft}_{t}", f"y = W x for {t} token column(s); W {MV_ROWS} x {MV_COLS} in {ft}.", f"matvec_{ft}_{t}", g,
                             {0: params_buffer(MV_ROWS, g["row"], cols=MV_COLS),
                              1: {"fill": f"unit_{ft}", "count": MV_ROWS * MV_COLS},
                              2: {"fill": f"unit_{ft}", "count": MV_COLS * 8},
                              3: {"fill": "zeros", "bytes": MV_ROWS * 8 * 4}},
                             [_out(3, "f32", MV_ROWS * 8 * 4, [0, MV_ROWS - 1, (t - 1) * MV_ROWS], tol={"rtol": 1e-4, "atol": 1e-3})],
                             meta={"calib": {"kind": "matvec", "type": ft, "width": t}}))
    return jobs


def sweep_jobs() -> list[dict]:
    """Extension jobs with no metal-calib counterpart: they fill the gaps the model's tiny-grid
    floor and bandwidth curve have no data for. Run on the Mac, they are the held-out test."""
    jobs: list[dict] = []
    src = "../calib/kernels.metal"
    for k in range(10, 27):
        n = 1 << k
        g = grid_of(n)
        jobs.append(_job(f"sweep_copy_f32_n{k:02d}", f"copy_f32 of 2^{k} elements ({n * 4} bytes per buffer).", "copy_f32", g,
                         {0: params_buffer(n, g["row"]), 1: {"fill": "unit_f32", "count": n}, 2: {"fill": "zeros", "bytes": n * 4}},
                         [_out(2, "f32", n * 4, [0, 1, n - 1], exact=True)], source=src,
                         meta={"sweep": {"kernel": "copy_f32", "log2_elements": k}}))
    for k in range(5, 22):
        n = 1 << k
        g = grid_of(n)
        jobs.append(_job(f"sweep_alu_f32_t{k:02d}", f"alu_f32 on 2^{k} threads, {ALU_K} dependent multiply-adds each.", "alu_f32", g,
                         {0: params_buffer(n, g["row"], k=ALU_K, a=0.999, b=0.001), 1: {"fill": "zeros", "bytes": n * 4}},
                         [_out(1, "f32", n * 4, [0, 1, n - 1])], source=src,
                         meta={"sweep": {"kernel": "alu_f32", "log2_threads": k}}))
    for rows in (64, 128, 256, 512, 1024, 2048, 4096):
        g = grid_of(rows)
        jobs.append(_job(f"sweep_matvec_f32_r{rows:04d}", f"matvec_f32_1 with {rows} rows of {MV_COLS}; {MV_ROWS} rows is calib_matvec_f32_1.",
                         "matvec_f32_1", g,
                         {0: params_buffer(rows, g["row"], cols=MV_COLS),
                          1: {"fill": "unit_f32", "count": rows * MV_COLS}, 2: {"fill": "unit_f32", "count": MV_COLS * 8},
                          3: {"fill": "zeros", "bytes": rows * 8 * 4}},
                         [_out(3, "f32", rows * 8 * 4, [0, rows - 1], tol={"rtol": 1e-4, "atol": 1e-3})], source=src,
                         meta={"sweep": {"kernel": "matvec_f32_1", "rows": rows}}))
    return jobs


SWEEP2_KERNELS = """// Kernels of the sweep2 job set: they separate terms the calib and sweep jobs leave entangled in the timing model
// (docs/DESIGN.md "Timing model"). Buffer 0 is the parameter block of ../calib/kernels.metal.
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// Dependent loads: p.k steps, each reads one word of a zero-filled buffer and moves p.pad0 words on (mask p.cols).
// One thread per row of the grid. The time per step is the load-to-use latency at the working-set size p.cols + 1 words.
kernel void chase(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]],
                  uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    uint idx = (i * 17u) & p.cols;
    for (uint j = 0u; j < p.k; j++) { idx = (idx + s[idx] + p.pad0) & p.cols; }
    d[i] = idx;
}

// One thread that only stores: no load, so nothing waits on an earlier dispatch's store.
kernel void tiny_store(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0u && g.y == 0u) { d[0] = p.a; }
}

// One thread that loads one buffer and stores another: a load no earlier dispatch stored to.
kernel void tiny_copy(constant P &p [[buffer(0)]], const device float *s [[buffer(1)]], device float *d [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0u && g.y == 0u) { d[0] = s[0] + p.a; }
}

// The chain of alu_f32 with two dependent multiply-adds per loop iteration instead of one.
kernel void alu2_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x = float(i & 1023u) / 1024.0f;
    float a = p.a;
    float b = p.b;
    for (uint j = 0u; j < p.k; j++) { x = x * a + b; x = x * b + a; }
    d[i] = x;
}

// Four independent chains of alu_f32: the same loop control, four times the arithmetic, no longer dependency path.
kernel void alu_ilp4_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x0 = float(i & 1023u) / 1024.0f;
    float x1 = x0 + 0.25f;
    float x2 = x0 + 0.5f;
    float x3 = x0 + 0.75f;
    float a = p.a;
    float b = p.b;
    for (uint j = 0u; j < p.k; j++) { x0 = x0 * a + b; x1 = x1 * a + b; x2 = x2 * a + b; x3 = x3 * a + b; }
    d[i] = x0 + x1 + x2 + x3;
}

// matvec_f32_1 that reads the same 32 words of its row again and again: every load of w hits the L1, no new cache line
// is ever fetched, and the loop has the same instructions as matvec_f32_1.
kernel void matvec_reread_f32(constant P &p [[buffer(0)]], const device float *w [[buffer(1)]], const device float *x [[buffer(2)]],
                              device float *y [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
    uint r = g.y * p.row + g.x;
    if (r >= p.n) { return; }
    float acc = 0.0f;
    uint base = r * p.cols;
    for (uint c = 0u; c < p.cols; c++) { acc += float(w[base + (c & 31u)]) * float(x[c]); }
    y[r] = acc;
}
"""


def sweep2_jobs() -> list[dict]:
    """Ten small jobs that separate model terms the calib and sweep data leave entangled: the dispatch floor from the
    memory round trip and from a read-after-write across dispatches, the cost of one dependent ALU step from the
    wait for a load, and a load that hits the L1 from one that fetches a new line."""
    jobs: list[dict] = []
    src = "kernels.metal"
    steps = 4096
    for name, words in (("l1_16kb", 1 << 12), ("slc_16mb", 1 << 22), ("dram_512mb", 1 << 27)):
        g = grid_of(1, 1)
        jobs.append(_job(f"sweep2_chase_{name}", f"One thread, {steps} dependent loads, 128-byte steps through a {words * 4}-byte buffer: "
                         "the time per load is the load-to-use latency of that working set.", "chase", g,
                         {0: {"inline": [["u32", 1], ["u32", g["row"]], ["u32", steps], ["u32", words - 1], ["f32", 0.0], ["f32", 0.0], ["u32", 32], ["u32", 0]]},
                          1: {"fill": "zeros", "bytes": words * 4}, 2: {"fill": "zeros", "bytes": 4}},
                         [_out(2, "u32", 4, [0], exact=True)], source=src, meta={"sweep2": {"kind": "chase", "bytes": words * 4}}))
    g1 = grid_of(1, 1)
    p1 = params_buffer(1, g1["row"], a=1.5)
    jobs.append(_job("sweep2_tiny_store", "One thread stores one word; it loads nothing.", "tiny_store", g1,
                     {0: p1, 1: {"fill": "zeros", "bytes": 16}}, [_out(1, "f32", 16, [0], exact=True)], source=src,
                     meta={"sweep2": {"kind": "dispatch", "variant": "store only"}}))
    jobs.append(_job("sweep2_tiny_copy", "One thread loads one word of one buffer and stores another buffer.", "tiny_copy", g1,
                     {0: p1, 1: {"fill": "zeros", "bytes": 16}, 2: {"fill": "zeros", "bytes": 16}},
                     [_out(2, "f32", 16, [0], exact=True)], source=src, meta={"sweep2": {"kind": "dispatch", "variant": "load and store, different buffers"}}))
    n = 1 << 14
    g = grid_of(n)
    pa = params_buffer(n, g["row"], k=ALU_K, a=0.999, b=0.001)
    for kernel, what in (("alu2_f32", "two dependent multiply-adds per iteration"), ("alu_ilp4_f32", "four independent chains")):
        jobs.append(_job(f"sweep2_{kernel}", f"{kernel} on 2^14 threads, {ALU_K} iterations: {what}.", kernel, g,
                         {0: pa, 1: {"fill": "zeros", "bytes": n * 4}}, [_out(1, "f32", n * 4, [0, 1, n - 1])], source=src,
                         meta={"sweep2": {"kind": "alu", "variant": what}}))
    rows = 256
    g = grid_of(rows)
    jobs.append(_job("sweep2_matvec_reread_f32_r0256", f"matvec_f32_1 loop over {MV_COLS} columns that rereads 32 words of each row: loads hit the L1.",
                     "matvec_reread_f32", g,
                     {0: params_buffer(rows, g["row"], cols=MV_COLS), 1: {"fill": "unit_f32", "count": rows * MV_COLS},
                      2: {"fill": "unit_f32", "count": MV_COLS}, 3: {"fill": "zeros", "bytes": rows * 4}},
                     [_out(3, "f32", rows * 4, [0, rows - 1], tol={"rtol": 1e-4, "atol": 1e-3})], source=src,
                     meta={"sweep2": {"kind": "matvec", "variant": "L1 hits only"}}))
    return jobs


SWEEP3_KERNELS = """// Kernels of the sweep3 job set: dependent loads through a working set the walk really covers, so the time per step is the
// latency of the memory level that holds the buffer (docs/DESIGN.md "Timing model", validation/README.md "sweep3").
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// One thread walks p.k steps through a buffer of p.cols + 1 words. The index moves by the full-period LCG idx*1664525 + 1013904223
// (modulo the power of two p.cols + 1: multiplier = 1 mod 4 and an odd increment, so the walk visits every word once per period, a
// pseudo-random single cycle with no stride a prefetcher could follow). The buffer is zero-filled and each step adds the word it
// loads, so the next address waits for the load. The walk starts where the previous dispatch stopped (d[0], zero on a fresh buffer):
// a pass of repeated dispatches keeps reaching lines it has not touched since the buffer was filled, until it has gone round the cycle.
kernel void chase_lcg(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    uint idx = d[0];
    for (uint j = 0u; j < p.k; j++) { idx = (idx * 1664525u + 1013904223u + s[idx]) & p.cols; }
    d[0] = idx;
}
"""

SWEEP3_STEPS = 2048
SWEEP3_SIZES = (("16kb", 1 << 14), ("1mb", 1 << 20), ("16mb", 1 << 24), ("128mb", 1 << 27), ("512mb", 1 << 29), ("2gb", 1 << 31))


def sweep3_jobs() -> list[dict]:
    """Six pointer chases through buffers of 16 KB to 2 GB. The index follows a full-period LCG, so one walk covers the buffer
    in a pseudo-random order; every dispatch continues where the last stopped, so a pass of dispatches keeps meeting lines it has
    not touched for a long time. Not fitted: the next Mac run measures them."""
    jobs: list[dict] = []
    g = grid_of(1, 1)
    for name, nbytes in SWEEP3_SIZES:
        words = nbytes // 4
        jobs.append(_job(f"sweep3_chase_{name}", f"One thread, {SWEEP3_STEPS} dependent loads per dispatch through a {nbytes}-byte buffer in a pseudo-random "
                         "single-cycle order (full-period LCG index); each dispatch continues where the last stopped.", "chase_lcg", g,
                         {0: {"inline": [["u32", 1], ["u32", g["row"]], ["u32", SWEEP3_STEPS], ["u32", words - 1], ["f32", 0.0], ["f32", 0.0], ["u32", 0], ["u32", 0]]},
                          1: {"fill": "zeros", "bytes": nbytes}, 2: {"fill": "zeros", "bytes": 16}},
                         [_out(2, "u32", 16, [0], exact=True)], source="kernels.metal", meta={"sweep3": {"kind": "chase", "bytes": nbytes}}))
    return jobs


# Where each calib job's number lives in a metal-calib result file (metal.json and friends).
# locator: (section, selector); used by compare.py for check values and by timing_calib for times.
def legacy_locators(job: dict) -> list[tuple]:
    c = job.get("meta", {}).get("calib")
    if not c:
        return []
    k = c["kind"]
    if k == "dispatch":
        return [("dispatch", None)]
    if k == "bandwidth":
        locs = [("bandwidth", {"kernel": c["kernel"], "mb_per_buffer": c["mb_per_buffer"]})]
        if c["kernel"] == "copy_f32" and c["mb_per_buffer"] == 64:      # also the 64-thread row of the sweep
            locs.append(("threadgroup", {"kernel": "copy_f32", "threads_per_group": 64}))
        return locs
    if k == "alu":
        locs = [("alu", {"kernel": c["kernel"]})]
        if c["kernel"] == "alu_f32":
            locs.append(("threadgroup", {"kernel": "alu_f32", "threads_per_group": 64}))
        return locs
    if k == "threadgroup":
        return [("threadgroup", {"kernel": c["kernel"], "threads_per_group": c["threads_per_group"]})]
    if k == "matvec":
        return [("matvec", {"type": c["type"], "width": c["width"]})]
    return []


def legacy_rows(doc: dict, job: dict) -> list[dict]:
    """The rows of a metal-calib result `doc` that measured `job`'s configuration."""
    tests = doc.get("tests", doc)
    rows = []
    for section, sel in legacy_locators(job):
        if section == "dispatch":
            d = tests.get("dispatch")
            if d and "rebind" in d:
                rows.append({"section": "dispatch", "gpu_us": d["rebind"]["us_per_dispatch"]["gpu"], "check": None})
        elif section == "bandwidth":
            for r in tests.get("bandwidth", []):
                if r.get("kernel") == sel["kernel"] and r.get("mb_per_buffer") == sel["mb_per_buffer"]:
                    rows.append({"section": section, "gpu_us": _med_us(r), "check": r.get("check")})
        elif section == "alu":
            for r in tests.get("alu", []):
                if r.get("kernel") == sel["kernel"]:
                    rows.append({"section": section, "gpu_us": _med_us(r), "check": r.get("check")})
        elif section == "threadgroup":
            for r in tests.get("threadgroup", {}).get("rows", []):
                if r.get("threads_per_group") == sel["threads_per_group"] and sel["kernel"] in r:
                    rows.append({"section": section, "gpu_us": _med_us(r[sel["kernel"]]), "check": None})
        elif section == "matvec":
            for r in tests.get("matvec", {}).get("runs", []):
                if r.get("type") == sel["type"] and r.get("width") == sel["width"]:
                    rows.append({"section": section, "gpu_us": _med_us(r), "check": r.get("check")})
    return rows


def _med_us(row: dict):
    v = row.get("gpu_ms", {}).get("median")
    return None if v is None else v * 1000.0


# ------------------------------------------------------------ closed-form references

def _unit_f32(idx: np.ndarray) -> np.ndarray:
    h = calib_hash32(idx.astype(np.uint32))
    return (h & np.uint32(0xFFFF)).astype(np.float32) / np.float32(65536.0) - np.float32(0.5)


def reference_values(job: dict) -> dict[int, list] | None:
    """Closed-form check values for the calib kernels, from numpy; {buffer: [value at each check index]}.
    None for a job with no closed form here (the sweep and extension jobs)."""
    c = job.get("meta", {}).get("calib")
    if not c:
        return None
    out = job["outputs"][0]
    idx = np.array(out["check_indices"], dtype=np.int64)
    kind = c["kind"]
    P = {i: v for i, v in enumerate(job["buffers"]["0"]["inline"])}
    p = {"n": P[0][1], "row": P[1][1], "k": P[2][1], "cols": P[3][1], "a": np.float32(P[4][1]), "b": np.float32(P[5][1])}
    if kind == "dispatch":
        vals = [float(np.float32(p["a"]))]
    elif kind == "fill":
        vals = _unit_f32(idx).astype(np.float16 if c.get("type") == "f16" or job["kernel"] == "fill_f16" else np.float32).astype(np.float64)
    elif kind == "bandwidth":
        u = _unit_f32(idx)
        vals = u if c["kernel"] == "copy_f32" else (u + p["a"] * u)
    elif kind == "alu" or (kind == "threadgroup" and c["kernel"] == "alu_f32"):
        kern = job["kernel"]
        vals = []
        for i in idx:
            if kern == "alu_u32":
                x = np.uint32(i)
                with np.errstate(over="ignore"):
                    for _ in range(p["k"]):
                        x = x * np.uint32(1664525) + np.uint32(1013904223)
                vals.append(int(x))
            else:
                # f16: the fused multiply-add rounds once to half per iteration (what the Mac and metal-calib's
                # CPU reference compute), so x, a, b are widened, combined in f32 and narrowed again.
                ft = np.float16 if kern == "alu_f16" else np.float32
                x = ft(np.float32(int(i) & 1023) / np.float32(1024.0))
                a, b = np.float32(ft(p["a"])), np.float32(ft(p["b"]))
                for _ in range(p["k"]):
                    x = ft(np.float32(x) * a + b)
                vals.append(float(np.float32(x)))
    elif kind == "threadgroup":      # copy
        vals = _unit_f32(idx)
    elif kind == "matvec":
        rows, cols = p["n"], p["cols"]
        half = c["type"] == "f16"
        vals = []
        for i in idx:
            t, r = divmod(int(i), rows)
            w = _unit_f32(np.arange(r * cols, (r + 1) * cols))
            x = _unit_f32(np.arange(t * cols, (t + 1) * cols))
            if half:
                w, x = w.astype(np.float16).astype(np.float32), x.astype(np.float16).astype(np.float32)
            vals.append(float(np.dot(w.astype(np.float64), x.astype(np.float64))))
    else:
        return None
    return {out["buffer"]: [float(v) if not isinstance(v, int) else v for v in np.asarray(vals).tolist()]}


# ------------------------------------------------------------------ writing

def dumps(doc, indent: int = 0) -> str:
    """JSON with one key per line and arrays of scalars (or of short scalar arrays) on one line."""
    pad = " " * (indent + 1)
    if isinstance(doc, dict):
        if not doc:
            return "{}"
        items = [f"{pad}{json.dumps(k)}: {dumps(v, indent + 1)}" for k, v in doc.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(doc, list):
        flat = all(not isinstance(x, (dict, list)) or (isinstance(x, list) and all(not isinstance(y, (dict, list)) for y in x)) for x in doc)
        if flat:
            return json.dumps(doc)
        items = [f"{pad}{dumps(v, indent + 1)}" for v in doc]
        return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
    return json.dumps(doc)


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(doc) + "\n")


def reference_doc(jobs: list[dict], cpu_ref: dict) -> dict:
    """validation/jobs/calib/reference.json: check values per job, from metal-calib's CPU run where
    it has one (copy, triad, alu, matvec) and from the closed form for the rest (tiny, fill)."""
    out = {}
    for job in jobs:
        c = job.get("meta", {}).get("calib", {})
        o = job["outputs"][0]
        values = src = None
        kind = c.get("kind")
        sel = None
        if kind == "bandwidth":
            sel = ("bandwidth", lambda r, c=c: r["kernel"] == c["kernel"] and r["mb_per_buffer"] == c["mb_per_buffer"])
        elif kind == "alu":
            sel = ("alu", lambda r, c=c: r["kernel"] == c["kernel"])
        elif kind == "matvec":
            sel = ("matvec", lambda r, c=c: r["type"] == c["type"] and r["width"] == c["width"])
        if sel:
            rows = [r for r in cpu_ref[sel[0]] if sel[1](r)]
            if len(rows) == 1:
                values, src = rows[0]["check"], "cpu_reference.json"
        if values is None:
            ref = reference_values(job)
            if ref:
                values, src = ref[o["buffer"]], "closed form (gen_jobs.reference_values)"
        if values is None:
            continue
        out[job["name"]] = {"source": src, "outputs": {str(o["buffer"]): {"dtype": o["dtype"], "check_indices": o["check_indices"], "values": values}}}
    return {"format": FORMAT_REFERENCE,
            "description": "Check values for the metal-calib jobs: metal-calib's CPU run (kernels.metal compiled as C++), "
                           "and closed forms for kernels it did not check. compare.py compares a Mac or emulator run against it.",
            "jobs": out}


def generate_all(root: Path = JOBS_DIR) -> list[Path]:
    """Write validation/jobs/{calib,sweep} and their batch files. Returns the files written."""
    written = []
    calib, sweep = calib_jobs(), sweep_jobs()
    for sub, jobs in (("calib", calib), ("sweep", sweep)):
        d = root / sub
        for j in jobs:
            validate_job(j, d, check_files=False)
            write_json(d / f"{j['name']}.json", j)
            written.append(d / f"{j['name']}.json")
        write_json(d / "batch.json", {"format": FORMAT_BATCH,
                                      "description": f"The {sub} job set (see validation/README.md).",
                                      "jobs": [f"{j['name']}.json" for j in jobs]})
        written.append(d / "batch.json")
    write_json(root / "batch.json", {"format": FORMAT_BATCH, "description": "calib, then sweep.", "jobs": ["calib/batch.json", "sweep/batch.json"]})
    written.append(root / "batch.json")
    # sweep2 is a separate batch, not part of the root one: it is the next Mac run, kept apart from the measured sets
    d = root / "sweep2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernels.metal").write_text(SWEEP2_KERNELS)
    sweep2 = sweep2_jobs()
    for j in sweep2:
        validate_job(j, d, check_files=False)
        write_json(d / f"{j['name']}.json", j)
        written.append(d / f"{j['name']}.json")
    write_json(d / "batch.json", {"format": FORMAT_BATCH, "description": "Jobs that separate timing-model terms (validation/README.md).",
                                  "jobs": [f"{j['name']}.json" for j in sweep2]})
    written.append(d / "batch.json")
    # sweep3 likewise: pointer chases through a random cycle at six sizes, for the next Mac run
    d = root / "sweep3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernels.metal").write_text(SWEEP3_KERNELS)
    sweep3 = sweep3_jobs()
    for j in sweep3:
        validate_job(j, d, check_files=False)
        write_json(d / f"{j['name']}.json", j)
        written.append(d / f"{j['name']}.json")
    write_json(d / "batch.json", {"format": FORMAT_BATCH, "description": "Pointer chases at 16 KB to 2 GB (validation/README.md).",
                                  "jobs": [f"{j['name']}.json" for j in sweep3]})
    written.append(d / "batch.json")
    cpu_ref = json.loads((DATA_DIR / "cpu_reference.json").read_text())
    write_json(root / "calib" / "reference.json", reference_doc(calib, cpu_ref))
    written.append(root / "calib" / "reference.json")
    return written


# ---------------------------------------------------------------------- CLI

def _cmd_check(args) -> int:
    paths = [Path(p) for p in (args.paths or [JOBS_DIR])]
    bad = 0
    total = 0
    for p in paths:
        try:
            jobs = collect_jobs(p)
        except JobError as e:
            print(f"FAIL {e}")
            bad += 1
            continue
        total += len(jobs)
        for path, job in jobs:
            sizes = sum(buffer_size(s, path.parent) or 0 for s in job["buffers"].values())
            print(f"ok   {job['name']:<32} {job['kernel']:<14} {sizes / 2**20:9.2f} MiB in buffers")
    print(f"{total} jobs, {bad} bad inputs")
    return 1 if bad else 0


def _cmd_hashes(args) -> int:
    only = set(args.only.split(",")) if args.only else None
    res = {}
    for path, job in collect_jobs(Path(args.path)):
        if only is None or job["name"] in only:
            res[job["name"]] = {"buffers": input_hashes(job, path.parent)}
    json.dump({"jobs": res}, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


def _cmd_known(args) -> int:
    if args.sync_swift:
        print("updated" if sync_swift(Path(args.sync_swift)) else "already in sync")
    elif args.swift:
        print(known_swift())
    else:
        print(json.dumps(known_table(), indent=1))
    return 0


def _cmd_generate(args) -> int:
    for p in generate_all(Path(args.root)):
        print(p)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--root", default=str(JOBS_DIR))
    g.set_defaults(fn=_cmd_generate)
    c = sub.add_parser("check")
    c.add_argument("paths", nargs="*")
    c.set_defaults(fn=_cmd_check)
    k = sub.add_parser("known")
    k.add_argument("--swift", action="store_true")
    k.add_argument("--sync-swift", metavar="FILE", help="rewrite the KNOWN block of metal_run.swift")
    k.set_defaults(fn=_cmd_known)
    h = sub.add_parser("hashes")
    h.add_argument("path")
    h.add_argument("--only")
    h.set_defaults(fn=_cmd_hashes)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
