"""Builds libmslrt.so from runtime/src and links hand-written or generated modules to it.

The library is cached by a hash of its sources, the compiler and the flags under
``~/.cache/metalemu`` (override with ``METALEMU_CACHE``). The runtime itself is
never built with sanitizer coverage: only kernel modules are.

    from metalemu import runtime_build
    lib = runtime_build.build_runtime()            # Path to libmslrt-<hash>.so
    mod = runtime_build.compile_module(["k.cpp"])  # a module linked to it

``link_args()`` gives the flags a module build (build.py) needs to link against
the same library the host loads.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_SRC = ROOT / "runtime" / "src"
RUNTIME_INCLUDE = ROOT / "runtime" / "include"

RUNTIME_FLAGS = ["-std=c++17", "-O2", "-g", "-fPIC", "-shared", "-pthread", "-Wall", "-Wextra",
                 "-Wno-unused-parameter"]


class BuildError(RuntimeError):
    pass


def cache_dir() -> Path:
    d = Path(os.environ.get("METALEMU_CACHE") or Path.home() / ".cache" / "metalemu")
    d.mkdir(parents=True, exist_ok=True)
    return d


def compiler() -> str:
    cxx = os.environ.get("CXX")
    if cxx:
        return cxx
    for c in ("clang++", "clang++-18", "g++"):
        if shutil.which(c):
            return c
    raise BuildError("no C++ compiler found (clang++ or g++); set CXX")


def _compiler_id(cxx: str) -> str:
    try:
        out = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as e:  # pragma: no cover
        raise BuildError(f"cannot run {cxx}: {e}") from e
    return out.splitlines()[0] if out else cxx


def runtime_sources() -> list[Path]:
    """The .cpp files that make up libmslrt.so. detect.cpp (WP-D) replaces detect_stub.cpp."""
    srcs = sorted(RUNTIME_SRC.glob("*.cpp")) + sorted(RUNTIME_SRC.glob("*.S"))
    if (RUNTIME_SRC / "detect.cpp").exists():
        srcs = [s for s in srcs if s.name != "detect_stub.cpp"]
    return srcs


def uses_stub() -> bool:
    """True while the detectors are the no-op stub."""
    return not (RUNTIME_SRC / "detect.cpp").exists()


def _inputs() -> list[Path]:
    files = runtime_sources() + sorted(RUNTIME_SRC.glob("*.h")) + [RUNTIME_INCLUDE / "msl" / "rt.h"]
    return [f for f in files if f.exists()]


def source_hash() -> str:
    cxx = compiler()
    h = hashlib.sha256()
    h.update(_compiler_id(cxx).encode())
    h.update(platform.machine().encode())
    h.update(" ".join(RUNTIME_FLAGS).encode())
    for f in _inputs():
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def library_name(h: str | None = None) -> str:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return f"libmslrt-{h or source_hash()}.{ext}"


@contextlib.contextmanager
def _lock(name: str):
    path = cache_dir() / f".{name}.lock"
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _run(cmd: Sequence[str]) -> None:
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(f"{' '.join(cmd)}\n{r.stdout}{r.stderr}")


def build_runtime(force: bool = False, verbose: bool = False) -> Path:
    """Compiles runtime/src into libmslrt-<hash>.so (once per source hash) and returns its path."""
    h = source_hash()
    out = cache_dir() / library_name(h)
    if out.exists() and not force:
        return out
    with _lock("runtime-" + h):
        if out.exists() and not force:
            return out
        cxx = compiler()
        srcs = runtime_sources()
        incl = ["-iquote", str(RUNTIME_SRC), "-I", str(RUNTIME_INCLUDE)]
        with tempfile.TemporaryDirectory(prefix="mslrt-", dir=cache_dir()) as tmp:
            objs = []

            def compile_one(src: Path) -> Path:
                obj = Path(tmp) / (src.stem + ".o")
                flags = [f for f in RUNTIME_FLAGS if f not in ("-shared",)]
                cmd = [cxx, *flags, *incl, "-c", str(src), "-o", str(obj)]
                if verbose:
                    print(" ".join(cmd))
                _run(cmd)
                return obj

            with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
                objs = list(ex.map(compile_one, srcs))
            tmp_out = Path(tmp) / out.name
            link = [cxx, "-shared", "-pthread", "-g", *map(str, objs), "-o", str(tmp_out),
                    f"-Wl,-soname,{out.name}"]
            if platform.system() != "Darwin":
                link.append("-Wl,-z,defs")
            if verbose:
                print(" ".join(link))
            _run(link)
            os.replace(tmp_out, out)
    return out


def libmslrt_path() -> Path:
    """The library build.py links modules against (it looks for this name first)."""
    return build_runtime()


def link_args(lib: Path | None = None) -> list[str]:
    """Flags that link a module to the runtime library the host will load."""
    lib = lib or build_runtime()
    return ["-L" + str(lib.parent), "-l:" + lib.name, "-Wl,-rpath," + str(lib.parent)]


def include_args() -> list[str]:
    return ["-I", str(RUNTIME_INCLUDE)]


def compile_module(
    sources: Iterable[str | os.PathLike],
    out: str | os.PathLike | None = None,
    flags: Sequence[str] = (),
    opt: str = "-O1",
    include_dirs: Sequence[str | os.PathLike] = (),
    force: bool = False,
) -> Path:
    """Compiles C++ sources (what the rewriter would emit, or hand-written test kernels)
    into a shared module linked to libmslrt.so. Cached by content hash unless ``out`` is given."""
    srcs = [Path(s).resolve() for s in sources]
    lib = build_runtime()
    cxx = compiler()
    incs: list[str] = []
    for d in include_dirs:
        incs += ["-I", str(d)]
    for s in srcs:
        incs += ["-I", str(s.parent)]
    cmd_flags = ["-std=c++17", opt, "-g", "-fPIC", "-shared", "-Wall", "-Wno-unused-function", *flags]
    h = hashlib.sha256()
    h.update(lib.name.encode())
    h.update(" ".join(cmd_flags + incs).encode())
    for s in srcs:
        h.update(s.name.encode())
        h.update(s.read_bytes())
    # headers next to the sources and in runtime/include take part in the hash
    for d in {s.parent for s in srcs}:
        for hdr in sorted(d.glob("*.h")):
            h.update(hdr.read_bytes())
    for hdr in sorted(RUNTIME_INCLUDE.rglob("*.h")):
        h.update(hdr.read_bytes())
    target = Path(out) if out else cache_dir() / "modules" / f"{srcs[0].stem}-{h.hexdigest()[:16]}.so"
    if target.exists() and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with _lock("module-" + target.stem):
        if target.exists() and not force:
            return target
        with tempfile.TemporaryDirectory(prefix="mslmod-", dir=target.parent) as tmp:
            tmp_out = Path(tmp) / target.name
            _run([cxx, *cmd_flags, *include_args(), *incs, *map(str, srcs), "-o", str(tmp_out), *link_args(lib)])
            os.replace(tmp_out, target)
    return target


if __name__ == "__main__":  # python -m metalemu.runtime_build [--force] [-v]
    import argparse

    ap = argparse.ArgumentParser(description="build libmslrt.so into the metalemu cache")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    print(build_runtime(force=a.force, verbose=a.verbose))
