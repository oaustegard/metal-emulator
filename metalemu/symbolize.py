"""Turn the program counters in a detector report into source file:line.

The detectors (runtime/src/detect.cpp) report the PC of an access as the return
address of the sanitizer-coverage callback, an absolute address in the process.
This module maps it to a module-relative offset (from /proc/<pid>/maps) and asks
``llvm-symbolizer`` for the source location. Modules are built with ``-g`` and
``#line`` directives, so the answer is a ``.metal`` file and line.

    from metalemu.symbolize import symbolize_report
    report = symbolize_report(report)       # adds file/line next to every *_pc

Failure degrades to ``None``: a PC that no module covers, a module without debug
info, or a missing llvm-symbolizer yields ``file``/``line`` of ``None``, never an
empty string or 0.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = [
    "Loc",
    "Mapping",
    "Symbolizer",
    "SymbolizerNotFound",
    "find_symbolizer",
    "parse_maps",
    "symbolize_pcs",
    "symbolize_report",
]

# Frames from these places are implementation, not the user's kernel: when a PC sits in an
# inlined helper, report the innermost frame outside them as the source line.
DEFAULT_SKIP = ("/runtime/include/msl/", "/usr/include/", "/usr/lib/gcc/", "/usr/lib/llvm")

_CANDIDATES = (
    "llvm-symbolizer-18",
    "llvm-symbolizer",
    "/usr/lib/llvm-18/bin/llvm-symbolizer",
)


class SymbolizerNotFound(RuntimeError):
    pass


def find_symbolizer() -> Optional[str]:
    """Path of an llvm-symbolizer, or None. ``LLVM_SYMBOLIZER`` overrides the search."""
    env = os.environ.get("LLVM_SYMBOLIZER")
    if env and os.access(env, os.X_OK):
        return env
    for c in _CANDIDATES:
        p = c if os.path.isabs(c) else shutil.which(c)
        if p and os.access(p, os.X_OK):
            return p
    return None


@dataclass(frozen=True)
class Mapping:
    start: int
    end: int
    perms: str
    offset: int
    path: str


_MAPS_RE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+([0-9a-f]+)\s+\S+\s+\d+\s*(.*)$")


def parse_maps(text: str) -> list[Mapping]:
    """Parse the contents of /proc/<pid>/maps (file-backed mappings only)."""
    out = []
    for line in text.splitlines():
        m = _MAPS_RE.match(line)
        if not m:
            continue
        path = m.group(5).strip()
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if not path.startswith("/"):
            continue
        out.append(Mapping(int(m.group(1), 16), int(m.group(2), 16), m.group(3), int(m.group(4), 16), path))
    return out


@dataclass
class Loc:
    """Where a PC is in the source."""

    file: Optional[str]
    line: Optional[int]
    column: Optional[int] = None
    function: Optional[str] = None
    frames: list = field(default_factory=list)  # innermost first: dicts of file, line, column, function
    module: Optional[str] = None
    offset: Optional[int] = None  # module-relative address handed to llvm-symbolizer


_UNKNOWN = Loc(None, None)


def _is_et_exec(path: str) -> bool:
    """A non-PIE executable is linked at its load address: its PCs are not module-relative."""
    try:
        with open(path, "rb") as f:
            h = f.read(18)
        return len(h) == 18 and h[:4] == b"\x7fELF" and int.from_bytes(h[16:18], "little") == 2
    except OSError:
        return False


class Symbolizer:
    """Maps PCs to source locations; keeps a cache across calls.

    ``maps_text`` is the text of /proc/<pid>/maps taken while the modules were loaded
    (for a report read after the process is gone); by default /proc/self/maps is
    read afresh for every batch, so modules loaded since are covered.
    """

    def __init__(self, tool: Optional[str] = None, maps_text: Optional[str] = None,
                 pid: Optional[int] = None, skip: Iterable[str] = DEFAULT_SKIP):
        self.tool = tool or find_symbolizer()
        self._maps_text = maps_text
        self._pid = pid
        self.skip = tuple(skip)
        self.cache: dict[tuple, Loc] = {}
        self._exec: dict[str, bool] = {}
        self.runs = 0  # llvm-symbolizer invocations, for tests
        self.error: Optional[str] = None

    # -- address -> module ----------------------------------------------------------
    def _maps(self) -> list[Mapping]:
        if self._maps_text is not None:
            return parse_maps(self._maps_text)
        try:
            with open(f"/proc/{self._pid or 'self'}/maps") as f:
                return parse_maps(f.read())
        except OSError as e:
            self.error = f"cannot read maps: {e}"
            return []

    @staticmethod
    def _bases(maps: list[Mapping]) -> dict[str, int]:
        base: dict[str, int] = {}
        for m in maps:
            if m.offset == 0 and (m.path not in base or m.start < base[m.path]):
                base[m.path] = m.start
        return base

    def locate(self, pc: int, maps: Optional[list[Mapping]] = None) -> Optional[tuple[str, int]]:
        """(module path, module-relative address) for an absolute PC, or None."""
        maps = self._maps() if maps is None else maps
        return self._locate(pc, maps, self._bases(maps))

    def _locate(self, pc: int, maps, bases) -> Optional[tuple[str, int]]:
        for m in maps:
            if m.start <= pc < m.end:
                if self._exec.setdefault(m.path, _is_et_exec(m.path)):
                    return m.path, pc
                base = bases.get(m.path)
                return (m.path, pc - base) if base is not None else None
        return None

    # -- the batch call -------------------------------------------------------------
    def symbolize(self, pcs: Iterable[int], return_address: bool = True) -> dict[int, Loc]:
        """Locations of absolute PCs, all modules in one llvm-symbolizer run.

        ``return_address``: the PCs are return addresses (as the detectors report them),
        so look up ``pc - 1``, which lies inside the call instruction and so on its line.
        """
        pcs = list(dict.fromkeys(int(p) for p in pcs))
        result: dict[int, Loc] = {}
        maps = self._maps()
        bases = self._bases(maps)
        todo: list[tuple[int, str, int, tuple]] = []  # pc, module, rel, cache key
        for pc in pcs:
            loc = self._locate(pc - 1 if return_address else pc, maps, bases)
            if loc is None:
                result[pc] = Loc(None, None)
                continue
            mod, rel = loc
            try:
                st = os.stat(mod)
                key = (mod, st.st_size, st.st_mtime_ns, rel)
            except OSError:
                key = (mod, None, None, rel)
            hit = self.cache.get(key)
            if hit is not None:
                result[pc] = hit
            else:
                todo.append((pc, mod, rel, key))
        if todo:
            self._run(todo, result)
        return result

    def _run(self, todo, result) -> None:
        if not self.tool:
            self.error = "llvm-symbolizer not found (tried llvm-symbolizer-18, llvm-symbolizer, /usr/lib/llvm-18/bin)"
            for pc, *_ in todo:
                result[pc] = Loc(None, None)
            return
        lines = "".join(f'"{mod}" 0x{rel:x}\n' for _pc, mod, rel, _k in todo)
        try:
            self.runs += 1
            p = subprocess.run([self.tool, "--output-style=JSON", "--inlines"], input=lines,
                               capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            self.error = f"llvm-symbolizer failed: {e}"
            for pc, *_ in todo:
                result[pc] = Loc(None, None)
            return
        out = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if p.returncode != 0 or len(out) != len(todo):
            self.error = (f"llvm-symbolizer returned {len(out)} answers for {len(todo)} addresses "
                          f"(exit {p.returncode}): {p.stderr.strip()[:200]}")
        for i, (pc, mod, rel, key) in enumerate(todo):
            loc = Loc(None, None, module=mod, offset=rel)
            if i < len(out):
                try:
                    loc = self._parse(json.loads(out[i]), mod, rel)
                except (ValueError, KeyError, TypeError):
                    pass
            # Only cache real answers: a transient failure must not stick.
            if loc.file is not None or p.returncode == 0:
                self.cache[key] = loc
            result[pc] = loc

    def _parse(self, obj: dict, mod: str, rel: int) -> Loc:
        frames = []
        for fr in obj.get("Symbol") or []:
            f = fr.get("FileName") or None
            ln = fr.get("Line") or None  # 0 means unknown
            frames.append({"file": f, "line": ln, "column": fr.get("Column") or None,
                           "function": fr.get("FunctionName") or None})
        known = [f for f in frames if f["file"] and f["line"]]
        if not known:
            return Loc(None, None, frames=frames, module=mod, offset=rel)
        pick = next((f for f in known if not any(s in f["file"] for s in self.skip)), known[0])
        return Loc(pick["file"], pick["line"], pick["column"], pick["function"], frames, mod, rel)


# ---------------------------------------------------------------------------------
def _pc_value(v) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        try:
            return int(v, 16) if v.lower().startswith("0x") else int(v)
        except ValueError:
            return None
    return None


def _walk(node, fn) -> None:
    if isinstance(node, dict):
        fn(node)
        for v in node.values():
            _walk(v, fn)
    elif isinstance(node, list):
        for v in node:
            _walk(v, fn)


def symbolize_pcs(pcs: Iterable[int], maps_text: Optional[str] = None, return_address: bool = True,
                  symbolizer: Optional[Symbolizer] = None) -> dict[int, Loc]:
    sym = symbolizer or Symbolizer(maps_text=maps_text)
    return sym.symbolize(pcs, return_address=return_address)


def symbolize_report(report: dict, maps_text: Optional[str] = None, symbolizer: Optional[Symbolizer] = None,
                     return_address: bool = True, inplace: bool = False) -> dict:
    """Add source locations next to every ``*_pc`` field of a report.

    PCs are return addresses of the detectors' callbacks (looked up at ``pc - 1``), except in
    diagnostics marked ``"pc_exact": true`` (a faulting instruction), which are looked up as is.

    ``site_pc`` gets ``file`` and ``line``; any other ``<name>_pc`` gets ``<name>_file`` and
    ``<name>_line`` (``other_pc`` -> ``other_file``/``other_line``). A function name is added as
    ``function`` / ``<name>_function`` when known. Unresolvable PCs get ``None`` values. If
    llvm-symbolizer is missing or fails, the report keeps these ``None`` values and gains a
    top-level ``symbolizer_error``.

    Returns a copy unless ``inplace``.
    """
    sym = symbolizer or Symbolizer(maps_text=maps_text)
    out = report if inplace else copy.deepcopy(report)

    holders: list[tuple[dict, str, int, bool]] = []

    def collect(d: dict) -> None:
        exact = d.get("pc_exact") is True  # a faulting instruction's address, not a return address
        for k, v in list(d.items()):
            if k.endswith("_pc"):
                pc = _pc_value(v)
                if pc is not None:
                    holders.append((d, k, pc, exact))

    _walk(out, collect)
    locs: dict[tuple[int, bool], Loc] = {}
    for exact in (False, True):
        want = [pc for _d, _k, pc, ex in holders if ex == exact]
        if want:
            for pc, loc in sym.symbolize(want, return_address=return_address and not exact).items():
                locs[(pc, exact)] = loc
    for d, k, pc, exact in holders:
        loc = locs.get((pc, exact), _UNKNOWN)
        stem = k[: -len("_pc")]
        prefix = "" if stem == "site" else stem + "_"
        d[prefix + "file"] = loc.file
        d[prefix + "line"] = loc.line
        if loc.function is not None:
            d[prefix + "function"] = loc.function
    if sym.error:
        out["symbolizer_error"] = sym.error
    return out
