"""Detector instrumentation of LLVM IR for the ``checked`` flavour.

``-fsanitize-coverage=trace-loads,trace-stores`` calls back for plain loads and stores of 1 to 16
bytes and for nothing else. ``instrument(ll_text)`` takes the optimised textual IR of a module (as
``clang -S -emit-llvm`` writes it, sanitizer-coverage calls included), and closes the gaps:

  atomicrmw, cmpxchg   ``__msl_det_access(p, size, READ|WRITE|ATOMIC, base)`` before the instruction:
                       races skip it (atomics are not races), bounds and uninitialised reads apply
  llvm.memcpy/memmove  a read of the source range and a write of the destination range, with the length
  llvm.memset          a write of the destination range
  sdiv udiv srem urem  a guard when the divisor is not a constant that rules out a trap: a zero divisor
                       (and INT_MIN / -1 for the signed ones) is replaced by 1, the result is then
                       replaced by a defined one, and ``__msl_det_div`` records a ``fault`` diagnostic.
                       Metal does not trap on integer division; the host would die of SIGFPE.
                         x / 0 = 0      x % 0 = x      INT_MIN / -1 = INT_MIN      INT_MIN % -1 = 0
                       (the ARM64 results, wrapping for the overflow case; "Mac decides": the
                       validation probe ``probe_int_div_edge`` measures what the GPU returns)
  base attribution     a load or store whose address is a ``getelementptr`` chain on some pointer value
                       (a kernel argument, say) is routed through ``__msl_det_access`` with that value
                       as ``base``: an access that derives from a pointer into bound buffer B but lands
                       in another mapping is out of bounds in B even when it jumped over the redzone.
                       A pointer that is not reached through GEPs from another value (an induction
                       pointer, an ``inttoptr``) has no base and keeps the plain callback.

The inserted calls carry the ``!dbg`` of the instruction they guard, so the callback's return address
symbolises to the same ``.metal`` line.

Static limits: loads and stores wider than 16 bytes (the sanitizer does not call back for them) stay
invisible; ``llvm.memcpy.element.unordered.atomic`` is ignored; a pointer reached through a constant
expression is not attributed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MODE_WRITE, MODE_READ, MODE_ATOMIC = 1, 2, 4
_ID = r"%[\w.$-]+"
_DBG_RE = re.compile(r",\s*(!dbg\s+!\d+)\s*$")
_FUNC_RE = re.compile(r"^define\b")
_GEP_RE = re.compile(
    rf"^\s*({_ID})\s*=\s*getelementptr\s+(?:inbounds\s+|nuw\s+|nusw\s+)*"
    r"(?:\{[^}]*\}|<[^>]*>|\[[^\]]*\]|[^,\s]+)\s*,\s*ptr\s+(?:\w+(?:\([^)]*\))?\s+)*(" + _ID + r"|@[\w.$-]+)")
_LOCAL_DEF_RE = re.compile(rf"^\s*({_ID})\s*=\s*(alloca|inttoptr)\b")
_COV_RE = re.compile(
    r"^(?P<head>\s*)(?P<tail>(?:tail\s+)?)call\s+void\s+@__sanitizer_cov_(?P<k>load|store)(?P<n>1|2|4|8|16)\s*"
    rf"\(ptr\s+(?:\w+(?:\([^)]*\))?\s+)*(?P<p>{_ID}|@[\w.$-]+)\)(?P<rest>.*)$")
_RMW_RE = re.compile(
    rf"^\s*(?:{_ID}\s*=\s*)?(?P<op>atomicrmw|cmpxchg)\s+(?P<mods>(?:volatile\s+|weak\s+)*)"
    rf"(?:(?:add|sub|and|nand|or|xor|max|min|umax|umin|xchg|fadd|fsub|fmax|fmin|uinc_wrap|udec_wrap)\s+)?"
    rf"(?:volatile\s+)?ptr\s+(?P<p>{_ID}|@[\w.$-]+)\s*,\s*(?P<ty>[^%@,]+?)\s+")
_MEM_RE = re.compile(
    r"^(?P<head>\s*)(?:tail\s+|notail\s+)?call\s+void\s+@llvm\.(?P<op>memcpy|memmove|memset)(?:\.inline)?"
    r"\.p0(?:\.p0)?\.i(?P<w>32|64)\s*\((?P<args>.*)\)\s*(?:#\d+\s*)?(?:,\s*!.*)?$")
_DIV_RE = re.compile(
    rf"^(?P<head>\s*)(?P<res>{_ID})\s*=\s*(?P<op>sdiv|udiv|srem|urem)(?P<ex>\s+exact)?\s+"
    r"(?P<ty><\d+\s*x\s*i\d+>|i\d+)\s+(?P<rest>.*)$")
_INT_RE = re.compile(r"-?\d+")


@dataclass
class Stats:
    covered: int = 0        # sancov callbacks rerouted with a base
    rmw: int = 0
    mem: int = 0
    div: int = 0
    functions: int = 0


@dataclass
class Instrumented:
    ll: str
    stats: Stats = field(default_factory=Stats)


def _type_bytes(ty: str) -> int:
    ty = ty.strip()
    m = re.fullmatch(r"<(\d+)\s*x\s*(.+)>", ty)
    if m:
        return int(m.group(1)) * _type_bytes(m.group(2))
    m = re.fullmatch(r"i(\d+)", ty)
    if m:
        return (int(m.group(1)) + 7) // 8
    return {"half": 2, "bfloat": 2, "float": 4, "double": 8, "ptr": 8, "fp128": 16, "x86_fp80": 10}.get(ty, 1)


def _split_args(s: str) -> list:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _value_of(arg: str):
    """The pointer or integer value of a call operand: its last token when that is a plain %name / @name /
    integer, else None."""
    tok = arg.split()[-1] if arg.split() else ""
    return tok if re.fullmatch(rf"{_ID}|@[\w.$-]+|-?\d+", tok) else None


def _operand(text: str):
    """-> (first operand, remainder after its comma). Vector constants contain commas."""
    text = text.lstrip()
    if text.startswith("<"):
        depth = 0
        for i, ch in enumerate(text):
            depth += ch == "<"
            depth -= ch == ">"
            if depth == 0:
                end = i + 1
                break
        else:
            return None, text
        op = text[:end]
        rest = text[end:].lstrip()
    else:
        m = re.match(r"[^,]*", text)
        op = m.group(0).strip()
        rest = text[m.end():].lstrip()
    if rest.startswith(","):
        rest = rest[1:].lstrip()
    return op, rest


class _Func:
    def __init__(self, lines):
        self.gep_base = {}
        self.local = set()
        for ln in lines:
            m = _GEP_RE.match(ln)
            if m:
                self.gep_base[m.group(1)] = m.group(2)
                continue
            m = _LOCAL_DEF_RE.match(ln)
            if m:
                self.local.add(m.group(1))

    def root(self, name: str):
        """-> (root value, is_local). is_local: a stack object, a global or an integer-derived pointer, which
        no bound buffer can contain."""
        seen = 0
        while name in self.gep_base and seen < 64:
            name = self.gep_base[name]
            seen += 1
        return name, (name in self.local or name.startswith("@"))


class _Emitter:
    def __init__(self):
        self.n = 0
        self.decls = set()
        self.stats = Stats()

    def tmp(self) -> str:
        self.n += 1
        return f"%msl.det.{self.n}"


def _access_call(em: _Emitter, indent: str, ptr: str, size: str, mode: int, base: str, dbg: str) -> str:
    return f"{indent}call void @__msl_det_access(ptr {ptr}, i64 {size}, i32 {mode}, ptr {base}){dbg}"


def _guard_div(em: _Emitter, m: re.Match, dbg: str):
    """Replacement lines for one division, or None to leave it alone."""
    op, ty, head, res = m.group("op"), m.group("ty"), m.group("head"), m.group("res")
    a, rest = _operand(m.group("rest"))
    if a is None:
        return None
    b, _ = _operand(rest)
    if not b:
        return None
    signed = op in ("sdiv", "srem")
    vec = re.fullmatch(r"<(\d+)\s*x\s*(i\d+)>", ty)
    lanes = int(vec.group(1)) if vec else 1
    ity = vec.group(2) if vec else ty
    bits = int(ity[1:])
    # a constant divisor that cannot trap needs no guard
    if re.fullmatch(r"-?\d+", b):
        v = int(b)
        if v != 0 and not (signed and v == -1):
            return None
    elif b.startswith("<"):
        vals = [int(x) for x in re.findall(r"\bi\d+\s+(-?\d+)", b)]
        if vals and all(v != 0 and not (signed and v == -1) for v in vals):
            return None
    elif b in ("undef", "poison"):
        return None

    def const(v):
        if not vec:
            return str(v)
        return "<" + ", ".join(f"{ity} {v}" for _ in range(lanes)) + ">"

    cty = f"<{lanes} x i1>" if vec else "i1"
    t = em.tmp
    dz, ov, bad, b1, q = t(), t(), t(), t(), t()
    out = [f"{head}{dz} = icmp eq {ty} {b}, {'zeroinitializer' if vec else '0'}"]
    if signed:
        o1, o2 = t(), t()
        mn = -(1 << (bits - 1))
        out += [f"{head}{o1} = icmp eq {ty} {b}, {const(-1)}",
                f"{head}{o2} = icmp eq {ty} {a}, {const(mn)}",
                f"{head}{ov} = and {cty} {o1}, {o2}",
                f"{head}{bad} = or {cty} {dz}, {ov}"]
    else:
        bad = dz
    out += [f"{head}{b1} = select {cty} {bad}, {ty} {const(1)}, {ty} {b}",
            f"{head}{q} = {op}{m.group('ex') or ''} {ty} {a}, {b1}{dbg}"]
    dzv = "zeroinitializer" if vec else "0"
    out.append(f"{head}{res} = select {cty} {dz}, {ty} {a if op in ('srem', 'urem') else dzv}, {ty} {q}{dbg}")
    if vec:
        red = f"llvm.vector.reduce.or.v{lanes}i1"
        em.decls.add(f"declare i1 @{red}(<{lanes} x i1>)")
        dza, ova = t(), t()
        out.append(f"{head}{dza} = call i1 @{red}(<{lanes} x i1> {dz})")
        dzx = t()
        out.append(f"{head}{dzx} = zext i1 {dza} to i32")
        if signed:
            out.append(f"{head}{ova} = call i1 @{red}(<{lanes} x i1> {ov})")
            ovx = t()
            out.append(f"{head}{ovx} = zext i1 {ova} to i32")
        else:
            ovx = "0"
    else:
        dzx = t()
        out.append(f"{head}{dzx} = zext i1 {dz} to i32")
        if signed:
            ovx = t()
            out.append(f"{head}{ovx} = zext i1 {ov} to i32")
        else:
            ovx = "0"
    kind = {"sdiv": 0, "udiv": 1, "srem": 2, "urem": 3}[op]
    out.append(f"{head}call void @__msl_det_div(i32 {dzx}, i32 {ovx}, i32 {kind}){dbg}")
    em.stats.div += 1
    return out


def instrument(ll: str) -> Instrumented:
    lines = ll.split("\n")
    em = _Emitter()
    out: list = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if not _FUNC_RE.match(ln):
            out.append(ln)
            i += 1
            continue
        j = i
        while j < n and lines[j] != "}":
            j += 1
        body = lines[i:j + 1]
        em.stats.functions += 1
        fn = _Func(body)
        out.append(body[0])
        for ln2 in body[1:]:
            out.extend(_rewrite_line(ln2, fn, em))
        i = j + 1
    decls = ["", "declare void @__msl_det_access(ptr, i64, i32, ptr)", "declare void @__msl_det_div(i32, i32, i32)"]
    decls += sorted(em.decls)
    return Instrumented("\n".join(out) + "\n".join(decls) + "\n", em.stats)


def _rewrite_line(ln: str, fn: _Func, em: _Emitter) -> list:
    if "__sanitizer_cov_" in ln:
        m = _COV_RE.match(ln)
        if m:
            p = m.group("p")
            root, is_local = fn.root(p)
            if root != p and not is_local:
                mode = MODE_WRITE if m.group("k") == "store" else MODE_READ
                em.stats.covered += 1
                return [f"{m.group('head')}{m.group('tail')}call void @__msl_det_access(ptr {p}, i64 {m.group('n')}, "
                        f"i32 {mode}, ptr {root}){m.group('rest')}"]
        return [ln]
    dm = _DBG_RE.search(ln)
    dbg = f", {dm.group(1)}" if dm else ""
    if "atomicrmw" in ln or "cmpxchg" in ln:
        m = _RMW_RE.match(ln)
        if m:
            p = m.group("p")
            root, is_local = fn.root(p)
            if not is_local:
                indent = re.match(r"\s*", ln).group(0)
                size = _type_bytes(m.group("ty"))
                em.stats.rmw += 1
                return [_access_call(em, indent, p, str(size), MODE_READ | MODE_WRITE | MODE_ATOMIC, root, dbg), ln]
        return [ln]
    if "@llvm.mem" in ln:
        m = _MEM_RE.match(ln)
        if m:
            args = _split_args(m.group("args"))
            indent = m.group("head")
            if len(args) >= 3:
                dst, ln_arg = _value_of(args[0]), args[2]
                src = _value_of(args[1]) if m.group("op") != "memset" else None
                length = _value_of(ln_arg)
                pre = []
                if length is None or length == "0":
                    return [ln]
                if not re.fullmatch(r"-?\d+", length) and m.group("w") == "32":
                    z = em.tmp()
                    pre.append(f"{indent}{z} = zext i32 {length} to i64")
                    length = z
                for ptr, mode in ((src, MODE_READ), (dst, MODE_WRITE)):
                    if ptr is None or not ptr.startswith("%"):
                        continue
                    root, is_local = fn.root(ptr)
                    if is_local:
                        continue
                    pre.append(_access_call(em, indent, ptr, length, mode, root, dbg))
                if pre:
                    em.stats.mem += 1
                return pre + [ln]
        return [ln]
    if "sdiv" in ln or "udiv" in ln or "srem" in ln or "urem" in ln:
        m = _DIV_RE.match(ln)
        if m:
            g = _guard_div(em, m, dbg)
            if g is not None:
                return g
        return [ln]
    return [ln]
