"""The Python host API over libmslrt.so (ctypes): buffers, libraries, dispatch, reports.

    import numpy as np
    from metalemu import host
    x = host.Buffer.from_numpy(np.arange(1024, dtype=np.float32))
    y = host.Buffer.zeros(1024 * 4)                     # size in bytes
    lib = host.Library("module.so")                     # a module built by build.py
    r = lib.dispatch("scale", threads=(1024, 1, 1), threadgroup=(256, 1, 1),
                     buffers={0: x, 1: y, 2: host.bytes_of(params)}, threadgroup_memory={0: 4096})
    y.numpy(np.float32); r.ok; r.diagnostics; r.counters

Keys of ``buffers=`` are ``[[buffer(i)]]`` indices; keys of ``threadgroup_memory=``
are ``[[threadgroup(i)]]`` indices, in bytes. A ``bytes`` value is a ``setBytes``
argument; a numpy array is copied in before the dispatch and, when writable,
copied back after it.
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import runtime_build

# ---- flags of msl_dispatch_desc (runtime/include/msl/rt.h) -------------------------
CHECK_BOUNDS = 1
CHECK_RACES = 2
CHECK_UNINIT = 4
TRACE_LINES = 8
DETERMINISTIC = 16
CHECK_ALL = CHECK_BOUNDS | CHECK_RACES | CHECK_UNINIT

_CHECK_NAMES = {
    "none": 0,
    "bounds": CHECK_BOUNDS,
    "races": CHECK_RACES,
    "uninit": CHECK_UNINIT,
    "lines": TRACE_LINES,
    "trace_lines": TRACE_LINES,
    "deterministic": DETERMINISTIC,
    "all": CHECK_ALL,
}

_RC_MESSAGES = {
    1: "unknown kernel",
    2: "a grid or threadgroup dimension is zero or too large",
    3: "threadgroup size over the limit (1024 threads, at most 1024 per dimension)",
    4: "bad arguments",
    5: "an argument the kernel declares is not bound",
    6: "a buffer is smaller than the parameter it is bound to",
}


class DispatchError(RuntimeError):
    """msl_dispatch refused to start. ``code`` is its return value; ``report`` the
    report it left behind when it has one (unbound or undersized arguments)."""

    def __init__(self, message: str, code: int, report: Optional["Report"] = None):
        super().__init__(message)
        self.code = code
        self.report = report


# ---- the runtime library --------------------------------------------------------------


class _Desc(ctypes.Structure):  # msl_dispatch_desc
    _fields_ = [
        ("grid", ctypes.c_uint32 * 3),
        ("threadgroup", ctypes.c_uint32 * 3),
        ("by_threads", ctypes.c_uint32),
        ("nbuffers", ctypes.c_uint32),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("buffer_sizes", ctypes.POINTER(ctypes.c_uint64)),
        ("n_tg_params", ctypes.c_uint32),
        ("tg_param_sizes", ctypes.POINTER(ctypes.c_uint32)),
        ("workers", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ops_thread", ctypes.c_void_p),        # an ops=True module's per-thread accumulator and the busiest thread's counts
        ("ops_thread_max", ctypes.c_void_p),
        ("ops_classes", ctypes.c_uint32),
        ("ops_score_mask", ctypes.c_uint32),
    ]


_rt: Optional[ctypes.CDLL] = None
_rt_lock = threading.Lock()


def runtime() -> ctypes.CDLL:
    """Builds (once per source hash) and loads libmslrt.so with RTLD_GLOBAL, so that
    modules loaded afterwards resolve ``msl::rt`` symbols against it."""
    global _rt
    if _rt is None:
        with _rt_lock:
            if _rt is None:
                path = runtime_build.build_runtime()
                lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                lib.msl_dispatch.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Desc)]
                lib.msl_dispatch.restype = ctypes.c_int
                lib.msl_dispatch_in.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_Desc)]
                lib.msl_dispatch_in.restype = ctypes.c_int
                lib.msl_last_report_json.argtypes = []
                lib.msl_last_report_json.restype = ctypes.c_char_p
                lib.msl_kernel_names_json.argtypes = []
                lib.msl_kernel_names_json.restype = ctypes.c_char_p
                lib.msl_buffer_alloc.argtypes = [ctypes.c_uint64]
                lib.msl_buffer_alloc.restype = ctypes.c_void_p
                lib.msl_buffer_free.argtypes = [ctypes.c_void_p]
                lib.msl_buffer_free.restype = None
                lib.path = path  # type: ignore[attr-defined]
                _rt = lib
    return _rt


# ---- buffers ----------------------------------------------------------------------------


class Buffer:
    """Device memory: ``size`` usable bytes with 4 KiB redzones and guard pages on both
    sides, zero-filled, freed when the object is collected."""

    def __init__(self, nbytes: int):
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("size must be >= 0")
        rt = runtime()
        ptr = rt.msl_buffer_alloc(nbytes)
        if not ptr:
            raise MemoryError(f"cannot allocate a {nbytes} byte buffer")
        self._ptr: Optional[int] = int(ptr)
        self._size = nbytes
        self._free = rt.msl_buffer_free

    @classmethod
    def zeros(cls, nbytes: int) -> "Buffer":
        return cls(nbytes)

    @classmethod
    def from_numpy(cls, array) -> "Buffer":
        a = np.ascontiguousarray(array)
        b = cls(a.nbytes)
        if a.nbytes:
            ctypes.memmove(b._ptr, a.ctypes.data, a.nbytes)
        return b

    @classmethod
    def from_bytes(cls, data) -> "Buffer":
        data = bytes(data)
        b = cls(len(data))
        if data:
            ctypes.memmove(b._ptr, data, len(data))
        return b

    @property
    def size(self) -> int:
        return self._size

    @property
    def gpu_address(self) -> int:
        """The address a kernel sees, usable inside another buffer (argument buffers)."""
        self._check()
        return self._ptr  # type: ignore[return-value]

    def __len__(self) -> int:
        return self._size

    def _check(self) -> None:
        if self._ptr is None:
            raise ValueError("buffer was freed")

    def numpy(self, dtype=np.uint8, shape=None) -> np.ndarray:
        """A writable view of the buffer (no copy). It keeps the buffer alive."""
        self._check()
        dt = np.dtype(dtype)
        n = self._size // dt.itemsize
        if n == 0:
            return np.empty(shape if shape is not None else 0, dtype=dt)
        raw = (ctypes.c_char * (n * dt.itemsize)).from_address(self._ptr)  # type: ignore[arg-type]
        raw._owner = self  # type: ignore[attr-defined]
        arr = np.frombuffer(raw, dtype=dt, count=n)
        return arr.reshape(shape) if shape is not None else arr

    def tobytes(self) -> bytes:
        self._check()
        return ctypes.string_at(self._ptr, self._size) if self._size else b""

    def write(self, data, offset: int = 0) -> None:
        self._check()
        a = np.ascontiguousarray(data) if not isinstance(data, (bytes, bytearray)) else data
        n = len(a) if isinstance(a, (bytes, bytearray)) else a.nbytes
        if offset < 0 or offset + n > self._size:
            raise ValueError("write past the end of the buffer")
        if isinstance(a, (bytes, bytearray)):
            ctypes.memmove(self._ptr + offset, bytes(a), n)  # type: ignore[operator]
        else:
            ctypes.memmove(self._ptr + offset, a.ctypes.data, n)  # type: ignore[operator]

    def free(self) -> None:
        if self._ptr is not None:
            ptr, self._ptr = self._ptr, None
            self._free(ptr)

    def __del__(self):  # pragma: no cover - interpreter shutdown ordering
        try:
            self.free()
        except Exception:
            pass

    def __repr__(self) -> str:
        return f"Buffer(size={self._size}, gpu_address={hex(self._ptr) if self._ptr else None})"


def bytes_of(value) -> bytes:
    """Packs a numpy scalar (including structured ones), numpy array, ctypes struct or
    bytes-like object into the bytes of a ``constant T&`` argument."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return np.ascontiguousarray(value).tobytes() if isinstance(value, np.ndarray) else value.tobytes()
    if isinstance(value, (ctypes.Structure, ctypes.Union, ctypes.Array)) or hasattr(value, "_type_"):
        return bytes(value)
    raise TypeError(f"cannot pack {type(value).__name__} into kernel argument bytes")


class _TempPool:
    """Reuses the small temporary buffers made for ``bytes`` arguments: each dispatch
    would otherwise map and unmap a few pages per argument."""

    def __init__(self, per_size: int = 8):
        self._free: Dict[int, List[Buffer]] = {}
        self._per = per_size
        self._lock = threading.Lock()

    def get(self, data: bytes) -> Buffer:
        n = len(data)
        buf = None
        if n <= 1 << 16:
            with self._lock:
                lst = self._free.get(n)
                if lst:
                    buf = lst.pop()
        if buf is None:
            buf = Buffer(n)
        if n:
            ctypes.memmove(buf._ptr, data, n)
        return buf

    def put(self, buf: Buffer) -> None:
        n = buf.size
        if n <= 1 << 16:
            with self._lock:
                lst = self._free.setdefault(n, [])
                if len(lst) < self._per:
                    lst.append(buf)


_temp_pool = _TempPool()


# ---- reports -------------------------------------------------------------------------------


@dataclass
class Report:
    """What one dispatch found. ``ok`` is true when no diagnostic has severity ``error``."""

    kernel: str
    ok: bool
    diagnostics: List[Dict[str, Any]]
    counters: Dict[str, Any]
    raw: str
    data: Dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> List[Dict[str, Any]]:
        return [d for d in self.diagnostics if d.get("severity") == "error"]

    @property
    def warnings(self) -> List[Dict[str, Any]]:
        return [d for d in self.diagnostics if d.get("severity") == "warning"]

    def kinds(self) -> List[str]:
        return [d.get("kind", "?") for d in self.diagnostics]

    def has(self, kind: str, severity: Optional[str] = None) -> bool:
        return any(d.get("kind") == kind and (severity is None or d.get("severity") == severity)
                   for d in self.diagnostics)

    def of_kind(self, kind: str) -> List[Dict[str, Any]]:
        return [d for d in self.diagnostics if d.get("kind") == kind]

    def raise_for_errors(self) -> "Report":
        if not self.ok:
            raise DispatchError("kernel '%s' reported errors:\n%s" % (self.kernel, self.format()), 0, self)
        return self

    def format(self) -> str:
        lines = []
        for d in self.diagnostics:
            loc = ""
            if d.get("file"):
                loc = f"{d['file']}:{d.get('line', '?')}: "
            extra = d.get("message") or d.get("what") or ""
            n = d.get("count", 1)
            lines.append(f"{loc}{d.get('severity', '?')}: {d.get('kind', '?')}"
                         f"{(' x%d' % n) if n and n > 1 else ''}{(': ' + str(extra)) if extra else ''}")
        return "\n".join(lines)


def _parse_report(raw: Optional[bytes], kernel: str) -> Report:
    text = (raw or b"{}").decode("utf-8", "replace")
    try:
        data = json.loads(text)
    except ValueError as e:  # a malformed report is a bug in the runtime, not an empty result
        raise RuntimeError(f"libmslrt returned an unparsable report: {e}\n{text[:400]}") from e
    diags = data.get("diagnostics", [])
    ok = data.get("ok")
    if ok is None:
        ok = not any(d.get("severity") == "error" for d in diags)
    return Report(kernel=data.get("kernel", kernel), ok=bool(ok), diagnostics=diags,
                  counters=data.get("counters", {}), raw=text, data=data)


# ---- PC symbolisation ------------------------------------------------------------------------


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


def _symbolizer() -> Optional[List[str]]:
    exe = os.environ.get("METALEMU_SYMBOLIZER") or shutil.which("llvm-symbolizer")
    if not exe:
        cands = sorted(glob.glob("/usr/lib/llvm-*/bin/llvm-symbolizer") + glob.glob("/opt/homebrew/opt/llvm/bin/llvm-symbolizer"))
        exe = cands[-1] if cands else None
    return [exe, "--demangle", "--inlining=false"] if exe else None


_sym_cache: Dict[Tuple[str, int], Optional[Tuple[str, int, int, str]]] = {}


def _symbolize_pcs(pcs: Iterable[int]) -> Dict[int, Tuple[str, int, int, str]]:
    """Maps return addresses inside loaded modules to (file, line, column, function). Soft:
    an address it cannot resolve is left out."""
    out: Dict[int, Tuple[str, int, int, str]] = {}
    sym = _symbolizer()
    if not sym:
        return out
    try:
        libdl = ctypes.CDLL(None)
        dladdr = libdl.dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    except (OSError, AttributeError):
        return out
    by_obj: Dict[str, List[Tuple[int, int]]] = {}
    for pc in set(pcs):
        info = _DlInfo()
        # the callback's return address is after the call: look one byte back for the line
        if not dladdr(pc - 1, ctypes.byref(info)) or not info.dli_fname:
            continue
        key = (info.dli_fname.decode(), pc)
        if key in _sym_cache:
            if _sym_cache[key]:
                out[pc] = _sym_cache[key]  # type: ignore[assignment]
            continue
        by_obj.setdefault(info.dli_fname.decode(), []).append((pc, pc - 1 - (info.dli_fbase or 0)))
    for obj, items in by_obj.items():
        try:
            r = subprocess.run([*sym, "-e", obj, *[hex(off) for _, off in items]], capture_output=True,
                               text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        blocks = r.stdout.split("\n\n")
        for (pc, _), blk in zip(items, blocks):
            lines = [ln for ln in blk.strip().splitlines() if ln]
            if len(lines) < 2:
                _sym_cache[(obj, pc)] = None
                continue
            func, loc = lines[0], lines[1]
            parts = loc.rsplit(":", 2)
            try:
                res = (parts[0], int(parts[1]), int(parts[2]), func)
            except (ValueError, IndexError):
                _sym_cache[(obj, pc)] = None
                continue
            if res[1] == 0:
                _sym_cache[(obj, pc)] = None
                continue
            _sym_cache[(obj, pc)] = res
            out[pc] = res
    return out


def _symbolize_with_module(todo: List[Dict[str, Any]]) -> bool:
    """Resolves program counters with metalemu.symbolize (maps + llvm-symbolizer, inline-aware).
    Returns whether it produced any location; never raises."""
    try:
        import copy

        from . import symbolize as _sz
    except ImportError:
        return False
    try:
        res = _sz.symbolize_report({"diagnostics": copy.deepcopy(todo)})
    except Exception:  # a symbolizer that cannot run must not break a dispatch report
        return False
    got = False
    for d, r in zip(todo, res.get("diagnostics", [])):
        for k, v in r.items():
            if v is not None and d.get(k) is None:
                d[k] = v
                got = got or k.endswith("line")
    return got


def symbolize(report: Report) -> Report:
    """Adds ``file`` / ``line`` / ``function`` (and ``other_*`` for ``other_pc``) to diagnostics
    that carry only program counters. Uses metalemu.symbolize when it can resolve them, else a
    dladdr + llvm-symbolizer fallback; a PC neither resolves is left without a location."""
    todo = [d for d in report.diagnostics
            if any(k.endswith("_pc") and isinstance(d.get(k), str) for k in d)
            and not (d.get("line") and "other_pc" not in d)]
    if not todo:
        return report
    _symbolize_with_module(todo)
    if all(d.get("line") for d in todo):
        return report
    want = []
    for d in todo:
        for k in ("site_pc", "other_pc"):
            v = d.get(k)
            if isinstance(v, str) and v.startswith("0x") and not (k == "site_pc" and d.get("line")):
                want.append(int(v, 16))
    res = _symbolize_pcs(want)
    for d in todo:
        v = d.get("site_pc")
        if isinstance(v, str) and v.startswith("0x") and int(v, 16) in res and not d.get("line"):
            f, ln, col, fn = res[int(v, 16)]
            d["file"], d["line"], d["column"], d["function"] = f, ln, col, fn
        v = d.get("other_pc")
        if isinstance(v, str) and v.startswith("0x") and int(v, 16) in res and not d.get("other_line"):
            f, ln, col, fn = res[int(v, 16)]
            d["other_file"], d["other_line"], d["other_column"], d["other_function"] = f, ln, col, fn
    return report


# ---- libraries ----------------------------------------------------------------------------------


def _kernel_table(module: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Kernels by name: those of `module` (a realpath), or, with None, the latest of each name."""
    raw = runtime().msl_kernel_names_json()
    out: Dict[str, Dict[str, Any]] = {}
    for k in json.loads(raw or b"[]"):  # in registration order
        if module is None or k.get("module") == module:
            out[k["name"]] = k
    return out


def checks_flags(checks: Union[None, bool, int, str, Iterable[str]], default: int = CHECK_ALL) -> int:
    """``None`` -> the default; ``True`` -> bounds+races+uninit; ``False`` -> 0; an int is taken
    as is; a name or an iterable of names (bounds, races, uninit, lines, deterministic, all,
    none) is OR-ed."""
    if checks is None:
        return default
    if isinstance(checks, bool):
        return CHECK_ALL if checks else 0
    if isinstance(checks, int):
        return checks
    names = [checks] if isinstance(checks, str) else list(checks)
    flags = 0
    for n in names:
        try:
            flags |= _CHECK_NAMES[n.lower()]
        except KeyError:
            raise ValueError(f"unknown check {n!r}; choose from {sorted(_CHECK_NAMES)}") from None
    return flags


def _dim3(v, what: str) -> Tuple[int, int, int]:
    if isinstance(v, (int, np.integer)):
        t: Tuple[int, ...] = (int(v),)
    else:
        t = tuple(int(x) for x in v)
    if not 1 <= len(t) <= 3:
        raise ValueError(f"{what} must be 1 to 3 integers")
    t = t + (1,) * (3 - len(t))
    if any(x < 1 for x in t):
        raise ValueError(f"{what} must be positive, got {t}")
    return t  # type: ignore[return-value]


def default_threadgroup(grid: Tuple[int, int, int]) -> Tuple[int, int, int]:
    x, y, z = grid
    if y == 1 and z == 1:
        return (min(x, 256), 1, 1)
    if z == 1:
        return (min(x, 16), min(y, 16), 1)
    return (min(x, 8), min(y, 8), min(z, 4))


_loaded: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _attach_ops(report, ops) -> None:
    """counters.ops: dynamic operation totals of the instrumented module, their averages over the dispatched
    threads under "per_thread", and the counts of the busiest thread under "per_thread_max" (absent when the
    module has no per-thread accumulator); see metalemu/opcount.py and DESIGN.md "Operation counts"."""
    from . import opcount
    tot = opcount.totals(ops[0], list(ops[1]))
    threads = report.counters.get("threads")
    out: Dict[str, Any] = dict(tot)
    out["per_thread"] = {k: v / threads for k, v in tot.items()} if threads else None
    if ops[2] is not None:
        out["per_thread_max"] = opcount.thread_counts(list(ops[2][1]))
    report.counters["ops"] = out


class Library:
    """A compiled module (.so) and the kernels it registered."""

    def __init__(self, module_path, default_checks: int = CHECK_ALL):
        rt = runtime()
        self.path = str(Path(module_path).resolve())
        self.default_checks = default_checks
        self._cdll = ctypes.CDLL(self.path)
        self._ops = None   # (table, counter array, per-thread arrays or None) of a module built with ops=True
        ops_json = Path(self.path).with_name("ops.json")
        if ops_json.exists():
            doc = json.loads(ops_json.read_text())
            n = max(len(doc["table"]), 1)
            thr = None     # (accumulator, busiest thread's counts); a module built before they existed has neither
            try:
                k = len(doc["classes"])
                thr = ((ctypes.c_uint64 * k).in_dll(self._cdll, "__msl_ops_thr"),
                       (ctypes.c_uint64 * k).in_dll(self._cdll, "__msl_ops_thr_max"))
            except ValueError:
                pass
            self._ops = (doc["table"], (ctypes.c_uint64 * n).in_dll(self._cdll, "__msl_ops_cnt"), thr)
        # The runtime keys its registry by (module, kernel), so builds of one source coexist.
        self.kernels: Dict[str, Dict[str, Any]] = _kernel_table(self.path)
        self._rt = rt

    def kernel_names(self) -> List[str]:
        return list(self.kernels)

    def __contains__(self, name: str) -> bool:
        return name in self.kernels

    def dispatch(
        self,
        name: str,
        *,
        threads=None,
        threadgroups=None,
        threadgroup=None,
        buffers: Optional[Mapping[int, Any]] = None,
        threadgroup_memory: Optional[Mapping[int, int]] = None,
        workers: Optional[int] = None,
        checks=None,
        deterministic: bool = False,
        symbolize_pcs: bool = True,
    ) -> Report:
        """Runs kernel ``name`` and returns its :class:`Report`.

        ``threads=`` is dispatchThreads (the last threadgroup of a dimension may be smaller);
        ``threadgroups=`` is dispatchThreadgroups. ``workers`` defaults to the CPU count;
        ``deterministic=True`` (or MSL_DETERMINISTIC in ``checks``) runs one worker in a fixed order.
        Raises :class:`DispatchError` when the dispatch could not start."""
        if (threads is None) == (threadgroups is None):
            raise ValueError("pass exactly one of threads= and threadgroups=")
        by_threads = threads is not None
        grid = _dim3(threads if by_threads else threadgroups, "threads" if by_threads else "threadgroups")
        if threadgroup is None:
            if not by_threads:
                raise ValueError("threadgroups= needs threadgroup=")
            tg = default_threadgroup(grid)
        else:
            tg = _dim3(threadgroup, "threadgroup")

        flags = checks_flags(checks, self.default_checks)
        if deterministic:
            flags |= DETERMINISTIC

        # ---- buffers ----
        bufs = dict(buffers or {})
        nb = (max(bufs) + 1) if bufs else 0
        ptrs = (ctypes.c_void_p * max(nb, 1))()
        sizes = (ctypes.c_uint64 * max(nb, 1))()
        temps: List[Buffer] = []
        pooled: List[Buffer] = []
        writeback: List[Tuple[np.ndarray, Buffer]] = []
        keep: List[Any] = []
        try:
            for idx, val in bufs.items():
                if not isinstance(idx, (int, np.integer)) or idx < 0 or idx > 30:
                    raise ValueError(f"buffer index {idx!r} must be an int 0..30")
                if isinstance(val, Buffer):
                    val._check()
                    ptrs[idx] = val._ptr
                    sizes[idx] = val.size
                    keep.append(val)
                elif isinstance(val, (bytes, bytearray, memoryview)):
                    b = _temp_pool.get(bytes(val))
                    pooled.append(b)
                    ptrs[idx], sizes[idx] = b._ptr, b.size
                elif isinstance(val, np.ndarray):
                    b = Buffer.from_numpy(val)
                    temps.append(b)
                    if val.flags.writeable:
                        writeback.append((val, b))
                    ptrs[idx], sizes[idx] = b._ptr, b.size
                elif val is None:
                    pass
                else:
                    b = _temp_pool.get(bytes_of(val))
                    pooled.append(b)
                    ptrs[idx], sizes[idx] = b._ptr, b.size

            tgm = dict(threadgroup_memory or {})
            ntg = (max(tgm) + 1) if tgm else 0
            tg_sizes = (ctypes.c_uint32 * max(ntg, 1))()
            for i, n in tgm.items():
                if not isinstance(i, (int, np.integer)) or i < 0 or i > 30:
                    raise ValueError(f"threadgroup_memory index {i!r} must be an int 0..30")
                tg_sizes[i] = int(n)

            desc = _Desc()
            for i in range(3):
                desc.grid[i] = grid[i]
                desc.threadgroup[i] = tg[i]
            desc.by_threads = 1 if by_threads else 0
            desc.nbuffers = nb
            desc.buffers = ptrs
            desc.buffer_sizes = sizes
            desc.n_tg_params = ntg
            desc.tg_param_sizes = tg_sizes
            desc.workers = int(workers) if workers else 0
            desc.flags = flags
            if self._ops is not None:   # the counters are plain globals: one worker
                desc.workers = 1
                ctypes.memset(self._ops[1], 0, ctypes.sizeof(self._ops[1]))
                if self._ops[2] is not None:    # the runtime keeps each thread's counts in the accumulator
                    from . import opcount
                    acc, best = self._ops[2]
                    desc.ops_thread = ctypes.addressof(acc)
                    desc.ops_thread_max = ctypes.addressof(best)
                    desc.ops_classes = len(acc)
                    desc.ops_score_mask = opcount.score_mask()

            rc = self._rt.msl_dispatch_in(self.path.encode(), name.encode(), ctypes.byref(desc))
            if rc != 0:
                msg = _RC_MESSAGES.get(rc, f"error {rc}")
                report = None
                if rc in (5, 6):
                    report = _parse_report(self._rt.msl_last_report_json(), name)
                    detail = "; ".join(str(d.get("message", "")) for d in report.diagnostics if d.get("message"))
                    msg = f"{msg}: {detail}" if detail else msg
                elif rc == 1:
                    msg = f"unknown kernel '{name}' (known: {', '.join(sorted(self.kernels)) or 'none'})"
                raise DispatchError(f"dispatch of '{name}' failed: {msg}", rc, report)
            report = _parse_report(self._rt.msl_last_report_json(), name)
            if self._ops is not None:
                _attach_ops(report, self._ops)
            for arr, b in writeback:
                arr[...] = b.numpy(arr.dtype).reshape(arr.shape)
        finally:
            for b in pooled:
                _temp_pool.put(b)
        if symbolize_pcs and any("site_pc" in d for d in report.diagnostics):
            symbolize(report)
        return report
