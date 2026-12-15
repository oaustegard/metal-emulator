"""Compile MSL to a loadable module (work package B).

``compile`` runs the rewriter, writes the C++ into a content-addressed cache
directory, compiles it with clang++ and links a shared object against
``libmslrt.so``. ``check`` is the same front half ending in
``clang++ -fsyntax-only``: it is what ``metalemu check`` calls.

Layout of one cache entry (``~/.cache/metalemu/modules/<key>/``)::

    module.cpp   the rewritten source (its ``#line`` names the .metal file)
    module.o     object file
    module.so    the loadable module
    meta.json    flags, kernels, registered host names

The key hashes the rewritten source, the full flag list, the compiler
version, the runtime library path and the contents of every header under
``runtime/include`` (and of ``include_dirs``), so a change to any of them
builds a new module instead of loading a stale one.

Two flavours: ``fast`` (no instrumentation) and ``checked``
(``-fsanitize-coverage=func,trace-loads,trace-stores``: every load and store calls
a ``__sanitizer_cov_*`` hook that ``libmslrt.so`` defines, which is how the
detectors see memory accesses). The object is compiled with ``-c`` and linked
in a separate step: with ``-fsanitize-coverage`` on a link command the clang
driver would otherwise look for a sanitizer runtime that is not installed.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

from .rewrite import KernelInfo, Rewritten, RewriteDiag, rewrite, rewrite_unit

__all__ = ["compile", "check", "Module", "CheckResult", "CompileError", "Diagnostic",
           "runtime_include_dir", "cache_dir"]

REPO_ROOT = Path(__file__).resolve().parent.parent
FLAVOURS = ("fast", "checked")
_DIAG_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+): "
                      r"(?P<sev>fatal error|error|warning|note|remark): (?P<msg>.*)$", re.M)

Source = Union[str, os.PathLike]


@dataclass
class Diagnostic:
    file: str
    line: int
    col: int
    severity: str          # error | fatal error | warning | note | remark
    message: str
    origin: str = "clang"  # clang | rewrite

    def __str__(self) -> str:
        loc = f"{self.file}:{self.line}" + (f":{self.col}" if self.col else "")
        return f"{loc}: {self.severity}: {self.message}"


class CompileError(Exception):
    """The rewritten source did not compile. ``str(e)`` carries clang's
    diagnostics, which name .metal lines (the rewriter's ``#line``)."""

    def __init__(self, message: str, diagnostics: Sequence[Diagnostic] = (), stderr: str = "",
                 cpp_path: Optional[Path] = None):
        super().__init__(message)
        self.diagnostics = list(diagnostics)
        self.stderr = stderr
        self.cpp_path = cpp_path

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity in ("error", "fatal error")]


@dataclass
class Module:
    path: Path                         # the .so
    kernels: list                      # list[KernelInfo] known statically
    kernel_names: list                 # every registered host name, macros expanded
    cpp_path: Path
    key: str
    flavour: str
    flags: list
    runtime_lib: Optional[str]         # None: not linked, symbols resolve at load time
    from_cache: bool = False
    ops: bool = False                  # built with the operation-count pass (metalemu/opcount.py)
    warnings: list = field(default_factory=list)

    @property
    def linked(self) -> bool:
        return self.runtime_lib is not None


@dataclass
class CheckResult:
    ok: bool
    diagnostics: list
    rewritten: Rewritten

    def format(self) -> str:
        return "\n".join(str(d) for d in self.diagnostics)


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #

def runtime_include_dir() -> Path:
    return REPO_ROOT / "runtime" / "include"


def cache_dir() -> Path:
    env = os.environ.get("METALEMU_CACHE")
    root = Path(env) if env else Path.home() / ".cache" / "metalemu"
    return root / "modules"


def _clang() -> str:
    exe = os.environ.get("METALEMU_CXX") or shutil.which("clang++")
    if not exe:
        raise RuntimeError("clang++ not found on PATH (set METALEMU_CXX)")
    return exe


_compiler_id_memo: dict = {}


def _compiler_id(clang: str) -> str:
    if clang not in _compiler_id_memo:
        r = subprocess.run([clang, "--version"], capture_output=True, text=True)
        _compiler_id_memo[clang] = (r.stdout or r.stderr).strip()
    return _compiler_id_memo[clang]


_header_memo: dict = {}


def _tree_hash(root: Path) -> str:
    """Hash of every file under ``root`` (relative path + bytes), memoised on
    (path, size, mtime) so a call costs a directory walk, not a re-read."""
    root = Path(root)
    if not root.exists():
        return "absent"
    files = sorted(p for p in root.rglob("*") if p.is_file())
    sig = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
    memo = _header_memo.get(str(root))
    if memo and memo[0] == sig:
        return memo[1]
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    digest = h.hexdigest()
    _header_memo[str(root)] = (sig, digest)
    return digest


def _runtime_lib(runtime_lib) -> Optional[str]:
    """Resolve the libmslrt.so to link against.

    ``"auto"``: ``metalemu.runtime_build.libmslrt_path()`` (work package C; its
    ``build_runtime()`` is used when that name is not there). When
    that module does not exist yet the module is built unlinked
    (``-Wl,--unresolved-symbols=ignore-all``) and resolves the runtime at load time.
    ``None``: never link. A path: link against it."""
    if runtime_lib is None:
        return None
    if runtime_lib != "auto":
        return str(Path(runtime_lib).resolve())
    try:
        from . import runtime_build  # type: ignore[attr-defined]
    except ImportError:
        return None
    fn = getattr(runtime_build, "libmslrt_path", None) or getattr(runtime_build, "build_runtime", None)
    if fn is None:
        return None
    path = fn()   # a build failure must surface, not degrade to "unlinked"
    return None if path is None else str(path)


# --------------------------------------------------------------------------- #
# flags
# --------------------------------------------------------------------------- #

def _cflags(flavour: str, defines: Optional[Mapping], include_dirs: Iterable, opt: str,
            extra_flags: Sequence[str]) -> list:
    if flavour not in FLAVOURS:
        raise ValueError(f"flavour must be one of {FLAVOURS}, not {flavour!r}")
    flags = ["-std=c++20", "-fPIC", "-g",
             "-Xclang", "-ffloat16-excess-precision=standard",
             # MSL integers wrap; kernels punch through pointer casts (uchar* as uint*, half* as half4*)
             "-fwrapv", "-fno-strict-aliasing", "-fno-math-errno",
             "-fno-color-diagnostics",
             # Metal compiles with fast math by default, which contracts a*b+c into fma
             "-ffp-contract=fast",
             # a large thread-local frame must hit the fiber stack guard page, not jump past it
             "-fstack-clash-protection"]
    if platform.machine() in ("x86_64", "AMD64"):
        # half conversions and fma inline instead of libcalls. Not -march=native:
        # clang 18.1.3 crashes in codegen on half vector code with avx512fp16.
        flags += ["-mf16c", "-mfma", "-mavx2"]
    if opt:
        flags.append(opt)
    if flavour == "checked":
        flags.append("-fsanitize-coverage=func,trace-loads,trace-stores")
    flags += ["-I", str(runtime_include_dir())]
    for d in include_dirs:
        flags += ["-I", str(Path(d))]
    for name, value in sorted((defines or {}).items()):
        flags.append(f"-D{name}" if value is None else f"-D{name}={value}")
    flags += list(extra_flags)
    return flags


def _parse_diagnostics(text: str) -> list:
    return [Diagnostic(m.group("file"), int(m.group("line")), int(m.group("col")),
                       m.group("sev"), m.group("msg"))
            for m in _DIAG_RE.finditer(text)]


def _rewrite_diagnostics(rw: Rewritten) -> list:
    return [Diagnostic(d.file or rw.filename, d.line, 0, d.severity, d.message, origin="rewrite")
            for d in rw.diagnostics]


# --------------------------------------------------------------------------- #
# front half: source -> rewritten C++
# --------------------------------------------------------------------------- #

def _read(source: Source, filename: Optional[str]) -> tuple:
    """-> (text, name). ``source`` is a path, or MSL text."""
    if isinstance(source, os.PathLike):
        p = Path(source)
        return p.read_text(encoding="utf-8"), filename or str(p)
    if isinstance(source, str):
        if "\n" not in source and len(source) < 4096 and Path(source).is_file():
            return Path(source).read_text(encoding="utf-8"), filename or source
        return source, filename or "kernel.metal"
    raise TypeError(f"expected a path or MSL source text, got {type(source).__name__}")


def _rewrite_any(source, filename: Optional[str]) -> Rewritten:
    if isinstance(source, (list, tuple)):
        if not source:
            raise ValueError("no sources")
        return rewrite_unit([_read(s, None) for s in source])
    text, name = _read(source, filename)
    return rewrite(text, name)


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #

def check(source, defines: Optional[Mapping] = None, include_dirs: Iterable = (), *,
          filename: Optional[str] = None, max_errors: int = 50,
          extra_flags: Sequence[str] = ()) -> CheckResult:
    """Rewrite and ``clang++ -fsyntax-only``. Never raises for a bad kernel:
    the problems come back as diagnostics (``ok`` is False when any is an error)."""
    rw = _rewrite_any(source, filename)
    diags = _rewrite_diagnostics(rw)
    if any(d.severity == "error" for d in diags):
        return CheckResult(False, diags, rw)
    flags = _cflags("fast", defines, include_dirs, "", extra_flags)
    with tempfile.TemporaryDirectory(prefix="metalemu-check-") as tmp:
        cpp = Path(tmp) / "check.cpp"
        cpp.write_text(rw.cpp, encoding="utf-8")
        r = subprocess.run([_clang(), *flags, "-fsyntax-only", f"-ferror-limit={max_errors}", str(cpp)],
                           capture_output=True, text=True)
    diags += _parse_diagnostics(r.stderr)
    ok = r.returncode == 0 and not any(d.severity in ("error", "fatal error") for d in diags)
    if r.returncode != 0 and ok:  # clang failed without a parseable diagnostic
        diags.append(Diagnostic(rw.filename or "<unit>", 0, 0, "error", r.stderr.strip()[-2000:]))
        ok = False
    return CheckResult(ok, diags, rw)


# --------------------------------------------------------------------------- #
# compile
# --------------------------------------------------------------------------- #

def _registered_names(clang: str, cpp: Path, flags: Sequence[str]) -> list:
    """Host names of every registration after macro expansion (``-E``)."""
    pp_flags = [f for f in flags if not f.startswith(("-fsanitize", "-g", "-O"))]
    r = subprocess.run([clang, *pp_flags, "-E", "-P", str(cpp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise CompileError("preprocessing failed while listing kernels:\n" + r.stderr[-3000:],
                           _parse_diagnostics(r.stderr), r.stderr, cpp)
    names = []
    for m in re.finditer(r"__msl_desc\s*=\s*\{\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+),", r.stdout):
        names.append("".join(re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(1))))
    return names


# The counts should describe the kernel's operations, not how this x86 compiler packed or reassociated
# them: no vectorising, and no unrolling by a runtime trip count (an unrolled affine loop folds to fewer
# multiplies). Loops with a small constant trip count still unroll fully, as on a GPU.
OPS_IR_FLAGS = ["-mllvm", "-unroll-runtime=false", "-mllvm", "-unroll-allow-partial=false",
                "-fno-vectorize", "-fno-slp-vectorize"]


def _detir_id() -> str:
    """Identity of the detector IR pass, so editing it rebuilds the modules that went through it."""
    return hashlib.sha256((Path(__file__).parent / "detir.py").read_bytes()).hexdigest()[:16]


def _opcount_id() -> str:
    """Identity of the operation-count pass, so editing it rebuilds the ops modules."""
    return hashlib.sha256((Path(__file__).parent / "opcount.py").read_bytes()).hexdigest()[:16]


def _compile_ir(clang: str, flags: Sequence[str], cpp: Path, obj: Path, tmp: Path, *, ops: bool, det: bool):
    """C++ -> optimised IR -> instrumented IR -> object. Returns the CompletedProcess of the failing
    step, or of the last one. ``ops``: the operation-count pass, which writes ``ops.json`` (static counts
    per counter) into ``tmp``. ``det``: the detector pass (metalemu/detir.py: atomics, memcpy, integer
    division, buffer attribution), applied last so the counters do not count its guards."""
    ll = tmp / "module.ll"
    first = [*flags, *OPS_IR_FLAGS] if ops else list(flags)
    r = subprocess.run([clang, *first, "-S", "-emit-llvm", str(cpp), "-o", str(ll)], capture_output=True, text=True)
    if r.returncode != 0:
        return r
    text = ll.read_text()
    if ops:
        from . import opcount
        inst = opcount.instrument(text)
        text = inst.ll
        (tmp / "ops.json").write_text(json.dumps({"version": 1, "classes": list(opcount.CLASSES), "table": inst.table,
                                                  "functions": inst.functions, "blocks": inst.blocks}))
    if det:
        from . import detir
        text = detir.instrument(text).ll
    ill = tmp / "module.inst.ll"
    ill.write_text(text)
    # sanitizer-coverage calls are already in the IR; passing the flag again would instrument twice
    f2 = [f for f in flags if not f.startswith("-fsanitize")] + ["-Wno-unused-command-line-argument"]
    if det and not ops and os.environ.get("METALEMU_DET_REOPT") != "1":
        # The IR is already optimised; only the inserted calls are new. Code generation alone.
        f2 += ["-Xclang", "-disable-llvm-passes"]
    return subprocess.run([clang, *f2, "-c", str(ill), "-o", str(obj)], capture_output=True, text=True)


def compile(source, flavour: str = "checked", defines: Optional[Mapping] = None,
            include_dirs: Iterable = (), opt: str = "-O2", *, filename: Optional[str] = None,
            runtime_lib="auto", extra_flags: Sequence[str] = (),
            cache: Optional[Path] = None, ops: bool = False) -> Module:
    """Rewrite ``source`` (a path, MSL text, or a list of paths compiled as one
    unit) and build a loadable module. Raises :class:`CompileError`.

    ``ops=True`` builds through LLVM IR: clang emits the optimised IR, ``metalemu.opcount``
    puts a counter increment in every basic block, and the instrumented IR is compiled to the
    module. The counters are plain globals, so such a module must run on one worker (``host``
    does that). The static per-block counts are written to ``ops.json`` next to ``module.so``."""
    include_dirs = [Path(d) for d in include_dirs]
    clang = _clang()
    rw = _rewrite_any(source, filename)
    rdiags = _rewrite_diagnostics(rw)
    if any(d.severity == "error" for d in rdiags):
        raise CompileError("unsupported MSL:\n" + "\n".join(str(d) for d in rdiags), rdiags)
    flags = _cflags(flavour, defines, include_dirs, opt, extra_flags)
    lib = _runtime_lib(runtime_lib)

    h = hashlib.sha256()
    for part in (rw.cpp, "\0".join(flags) + ("\0ops2 " + " ".join(OPS_IR_FLAGS) + " " + _opcount_id() if ops else "") +
                                  ("\0detir " + _detir_id() + os.environ.get("METALEMU_DET_REOPT", "") if flavour == "checked" else ""), _compiler_id(clang), lib or "unlinked",
                 _tree_hash(runtime_include_dir()), *(_tree_hash(d) for d in include_dirs)):
        h.update(part.encode("utf-8"))
        h.update(b"\x01")
    key = h.hexdigest()[:20]

    root = Path(cache) if cache else cache_dir()
    entry = root / key
    so = entry / "module.so"
    if so.exists() and (entry / "meta.json").exists():
        meta = json.loads((entry / "meta.json").read_text())
        return Module(path=so, kernels=rw.kernels, kernel_names=meta["kernel_names"],
                      cpp_path=entry / "module.cpp", key=key, flavour=flavour, flags=flags,
                      runtime_lib=lib, from_cache=True, ops=ops)

    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=root))
    try:
        cpp = tmp / "module.cpp"
        obj = tmp / "module.o"
        out = tmp / "module.so"
        cpp.write_text(rw.cpp, encoding="utf-8")
        if ops or flavour == "checked":
            r = _compile_ir(clang, flags, cpp, obj, tmp, ops=ops, det=flavour == "checked")
        else:
            r = subprocess.run([clang, *flags, "-c", str(cpp), "-o", str(obj)], capture_output=True, text=True)
        diags = _parse_diagnostics(r.stderr)
        if r.returncode != 0:
            shown = r.stderr if len(r.stderr) < 12000 else r.stderr[:12000] + "\n... (truncated)"
            raise CompileError(f"clang++ failed ({sum(d.severity in ('error', 'fatal error') for d in diags)} errors):\n{shown}",
                               diags, r.stderr, cpp)
        link = [clang, "-shared", str(obj), "-o", str(out), "-Wl,-Bsymbolic"]
        if lib:
            link += [lib, f"-Wl,-rpath,{Path(lib).parent}"]
        else:
            link.append("-Wl,--unresolved-symbols=ignore-all")
        r2 = subprocess.run(link, capture_output=True, text=True)
        if r2.returncode != 0:
            raise CompileError("link failed:\n" + r2.stderr[-4000:], _parse_diagnostics(r2.stderr), r2.stderr, cpp)
        if all(k.host_name is not None for k in rw.kernels):
            names = [k.host_name for k in rw.kernels]
        else:   # a macro builds some host names: only the preprocessor knows them
            names = _registered_names(clang, cpp, flags)
        meta = {"flags": flags, "runtime_lib": lib, "flavour": flavour, "kernel_names": names,
                "kernels": [k.function for k in rw.kernels]}
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        try:
            os.replace(tmp, entry)
        except OSError:
            # another process won the race with the same content: keep theirs
            if not so.exists():
                raise
            shutil.rmtree(tmp, ignore_errors=True)
        return Module(path=so, kernels=rw.kernels, kernel_names=names, cpp_path=entry / "module.cpp",
                      key=key, flavour=flavour, flags=flags, runtime_lib=lib, from_cache=False, ops=ops,
                      warnings=[d for d in diags if d.severity == "warning"])
    except CompileError as e:
        # keep the failing C++ for inspection; nothing is cached for a failed build
        keep = root / f"failed-{key}.cpp"
        try:
            shutil.copyfile(tmp / "module.cpp", keep)
            e.cpp_path = keep
        except OSError:
            pass
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
