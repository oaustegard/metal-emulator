"""Dynamic operation counts by class: an LLVM IR pass for the ``ops=True`` build.

``instrument(ll_text)`` takes the textual LLVM IR of a module (``clang -S -emit-llvm``, after the
optimiser, so what the backend would receive), and returns the IR with one counter increment at the
top of every basic block that does arithmetic, plus a table of what that block executes once. The
module keeps its counters in ``@__msl_ops_cnt`` (an exported ``[N x i64]``), so after a dispatch the
dynamic total is ``sum(cnt[i] * table[i])``. The counters are plain (not atomic, not thread-local), so
an instrumented module must be dispatched with one worker thread; ``host.Library`` does that.

Next to each counter increment the pass adds the block's per-class counts to ``@__msl_ops_thr``
(``[len(CLASSES) x i64]``, the running thread's counts so far). The runtime (``msl_dispatch_desc.ops_thread``)
saves and restores that accumulator as threads switch, starts every thread at zero, and when a thread ends
copies its counts to ``@__msl_ops_thr_max`` if it did more fp32 + fp16 + int + transcendental work than any
thread before it. After a dispatch ``@__msl_ops_thr_max`` is what the busiest thread executed. The body of a
SIMD-group or threadgroup collective is not attributed to any thread.

What is counted (IR level, before instruction selection; docs/DESIGN.md "Operation counts"):

  fp32            fadd fsub fmul fdiv frem fneg fcmp on float or double; fabs, copysign, floor, ceil,
                  trunc, round, rint, minnum, maxnum and the like; a fused multiply-add counts once
  fp16            the same on half and bfloat
  fma             sub-count of fp32 + fp16: llvm.fma and llvm.fmuladd, and an fmul with the
                  ``contract`` flag whose only use is an fadd/fsub with ``contract`` in the same block
                  (the pair the backend turns into one FMA: the build uses -ffp-contract=fast).
                  The fused pair counts one fp32 (or fp16) op and one fma, not two
  conv            fpext fptrunc sitofp uitofp fptosi fptoui (float<->float and float<->int)
  int             add sub mul udiv sdiv urem srem shl lshr ashr and or xor icmp select, integer
                  llvm.* intrinsics (smin umax abs ctlz ...), and a getelementptr with a
                  non-constant index (address arithmetic). zext sext trunc bitcast ptrtoint inttoptr,
                  getelementptr with constant indices, extract/insertelement and shufflevector are free
  transcendental  llvm.exp exp2 exp10 log log2 log10 sin cos tan pow sqrt, and libm calls of the same
                  names (expf, logf, sinf, powf, tanhf, erff, atan2f, ...)
  loads, stores   one per load / store instruction (a vector access is one); atomicrmw and cmpxchg
                  count one of each
  branches        one per conditional branch (``br i1``) and ``switch`` executed: a loop's latch, an if.
                  Unconditional branches are free. Not an ALU op: the timing model reads it as loop iterations

A vector operation counts once per lane. Calls into libmslrt.so (the scheduler, the detectors) are
declarations in the module and count nothing; inlined header code is part of the kernel and counts.
Blind spots: llvm.memcpy / memset (no ALU, no load/store counts), inline asm, and calls through
pointers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

CLASSES = ("fp32", "fp16", "fma", "conv", "int", "transcendental", "loads", "stores", "branches")
COUNTER_SYMBOL = "__msl_ops_cnt"
SIZE_SYMBOL = "__msl_ops_n"
THREAD_SYMBOL = "__msl_ops_thr"            # the running thread's counts so far, one i64 per class
THREAD_MAX_SYMBOL = "__msl_ops_thr_max"    # the busiest thread's counts, written by the runtime
SCORE_CLASSES = ("fp32", "fp16", "int", "transcendental")   # their sum picks the busiest thread

_FLAG_WORDS = {"nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "fast", "nuw", "nsw", "exact", "disjoint",
               "samesign", "nneg"}
_INT_BIN = {"add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor"}
_FP_BIN = {"fadd", "fsub", "fmul", "fdiv", "frem"}
_CONV = {"fpext", "fptrunc", "sitofp", "uitofp", "fptosi", "fptoui"}
_FREE = {"zext", "sext", "trunc", "bitcast", "ptrtoint", "inttoptr", "addrspacecast", "extractelement", "insertelement",
         "shufflevector", "extractvalue", "insertvalue", "phi", "br", "ret", "switch", "unreachable", "alloca", "freeze",
         "fence", "resume", "landingpad", "invoke"}
_TRANS_INTR = {"exp", "exp2", "exp10", "log", "log2", "log10", "sin", "cos", "tan", "pow", "sqrt", "asin", "acos", "atan",
               "sinh", "cosh", "tanh"}
_FP_INTR = {"fabs", "copysign", "floor", "ceil", "trunc", "round", "roundeven", "rint", "nearbyint", "minnum", "maxnum",
            "minimum", "maximum", "canonicalize", "is.fpclass"}
_INT_INTR = {"smin", "smax", "umin", "umax", "abs", "ctlz", "cttz", "ctpop", "bswap", "bitreverse", "fshl", "fshr",
             "sadd.sat", "uadd.sat", "ssub.sat", "usub.sat", "sadd.with.overflow", "uadd.with.overflow",
             "ssub.with.overflow", "usub.with.overflow", "smul.with.overflow", "umul.with.overflow", "abs"}
_NOOP_INTR = ("dbg.", "lifetime.", "assume", "expect", "invariant.", "memcpy", "memmove", "memset", "prefetch",
              "experimental.noalias", "donothing", "sideeffect", "stacksave", "stackrestore", "objectsize", "trap",
              "ptrmask", "type.test", "var.annotation", "ssa.copy", "launder", "strip", "noalias")
_LIBM = {f + s for f in ("exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "asin",
                          "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "pow", "sqrt",
                          "cbrt", "hypot", "erf", "erfc", "tgamma", "lgamma", "fmod", "remainder")
         for s in ("", "f", "l")} | {"sincosf", "sincos", "__sincosf", "__expf", "__logf", "__sinf", "__cosf", "__powf"}

_NAME = r"%(?:[\w.$-]+|\"[^\"]*\")"
_DEF_RE = re.compile(rf"^\s+({_NAME})\s*=\s*(.*)$")
_LABEL_RE = re.compile(r"^(?:([\w.$-]+)|\"([^\"]*)\"):")
_VEC_RE = re.compile(r"<(\d+) x ([\w.]+)>")
_CALLEE_RE = re.compile(r"@(\"[^\"]*\"|[\w.$-]+)\s*\(")
_USE_RE = re.compile(_NAME)


@dataclass
class BlockCounts:
    function: str
    counts: dict

    def any(self) -> bool:
        return any(self.counts.values())


@dataclass
class Instrumented:
    ll: str
    table: list          # one dict per counter index: counts executed by one pass over the block
    functions: int
    blocks: int          # blocks seen
    counted_blocks: int  # blocks that got a counter


def _strip_meta(s: str) -> str:
    # drop ", !dbg !12" style trailers and attributes after the operands
    i = s.find(", !")
    return s[:i] if i >= 0 else s


def _elem_lanes(type_text: str) -> tuple:
    """-> (element type name, lanes) from the first type in type_text."""
    m = _VEC_RE.search(type_text)
    if m and type_text.lstrip().startswith("<"):
        return m.group(2), int(m.group(1))
    tok = type_text.split()[0] if type_text.split() else ""
    return tok.rstrip(","), 1


def _is_fp(el: str) -> Optional[str]:
    if el in ("float", "double", "fp128", "x86_fp80"):
        return "fp32"
    if el in ("half", "bfloat"):
        return "fp16"
    return None


def _skip_flags(rest: str) -> str:
    toks = rest.split()
    i = 0
    while i < len(toks) and toks[i] in _FLAG_WORDS:
        i += 1
    return " ".join(toks[i:])


def _intrinsic_class(name: str):
    """llvm.<op>.<suffix> -> ('trans'|'fp'|'int'|'fma'|None, ...)."""
    base = name[len("llvm."):]
    if base.startswith(_NOOP_INTR):
        return None
    if base.startswith("fma.") or base.startswith("fmuladd."):
        return "fma"
    if base.startswith("vector.reduce."):
        return "reduce"
    for t in _TRANS_INTR:
        if base.startswith(t + "."):
            return "trans"
    for t in _FP_INTR:
        if base.startswith(t + "."):
            return "fp"
    for t in _INT_INTR:
        if base.startswith(t + "."):
            return "int"
    return None


def classify(line: str, fused_mul: bool = False, fuse_add: bool = False, half: bool = False, free: bool = False) -> dict:
    """Counts of one IR instruction line (after the SSA name) as a dict class -> n. ``half``: a float
    operation that is really half arithmetic promoted to float (counts as fp16); ``free``: a promotion
    conversion that costs nothing on a GPU with native half (not counted)."""
    out: dict = {}
    if free:
        return out

    def add(k, n=1):
        out[k] = out.get(k, 0) + n

    body = _strip_meta(line).strip()
    for pre in ("tail ", "musttail ", "notail "):
        if body.startswith(pre):
            body = body[len(pre):]
    op, _, rest = body.partition(" ")
    if op == "br" and rest.lstrip().startswith("i1 ") or op == "switch":
        add("branches")                   # a conditional branch: a loop's back edge or an if; no ALU op
        return out
    if op in _FREE or not op:
        return out
    if op in ("load", "store"):
        add("loads" if op == "load" else "stores")
        if " atomic " in " " + body + " " and op == "load":
            pass
        return out
    if op in ("atomicrmw", "cmpxchg"):
        add("loads")
        add("stores")
        return out
    if op in _FP_BIN or op == "fneg":
        rest = _skip_flags(rest)
        el, lanes = _elem_lanes(rest)
        cls = _is_fp(el)
        if not cls:
            return out
        if op == "fmul" and fused_mul:
            return out
        if half:
            cls = "fp16"
        add(cls, lanes)
        if fuse_add:
            add("fma", lanes)
        return out
    if op == "fcmp":
        toks = _skip_flags(rest).split(None, 1)
        el, lanes = _elem_lanes(toks[1] if len(toks) > 1 else "")
        cls = _is_fp(el)
        if cls:
            add(cls, lanes)
        return out
    if op == "icmp":
        toks = _skip_flags(rest).split(None, 1)
        _, lanes = _elem_lanes(toks[1] if len(toks) > 1 else "")
        add("int", lanes)
        return out
    if op in _CONV:
        m = re.search(r"\bto\s+(<\d+ x [\w.]+>|[\w.]+)", rest)
        _, lanes = _elem_lanes(m.group(1)) if m else (None, 1)
        add("conv", lanes)
        return out
    if op in _INT_BIN:
        _, lanes = _elem_lanes(_skip_flags(rest))
        add("int", lanes)
        return out
    if op == "select":
        m = re.match(r"(?:\S+\s+)?i1\s+\S+,\s*(<\d+ x [\w.]+>|[\w.]+)", _skip_flags(rest))
        _, lanes = _elem_lanes(m.group(1)) if m else (None, 1)
        mv = _VEC_RE.search(rest)
        add("int", lanes if m else (int(mv.group(1)) if mv else 1))
        return out
    if op == "getelementptr":
        args = [a.strip() for a in rest.split(",")[1:]]
        # operands after the base pointer; a constant index is "iNN <number>" with no %name
        idx = args[1:] if args else []
        if any("%" in a for a in idx):
            add("int")
        return out
    if op == "call":
        m = _CALLEE_RE.search(body)
        if not m:
            return out
        callee = m.group(1).strip('"')
        head = body[len("call"):m.start()]
        head = _skip_flags(head.strip())
        mv = _VEC_RE.search(head[-40:]) if head.rstrip().endswith(">") else None
        if mv:
            lanes, el = int(mv.group(1)), mv.group(2)
        else:
            toks = head.split()
            el, lanes = (toks[-1] if toks else ""), 1
        if callee.startswith("llvm."):
            kind = _intrinsic_class(callee)
            if kind == "fma":
                cls = "fp16" if half else _is_fp(el)
                if cls:
                    add(cls, lanes)
                    add("fma", lanes)
            elif kind == "trans":
                add("transcendental", lanes)
            elif kind == "fp":
                cls = _is_fp(el)
                if cls:
                    add(cls, lanes)
            elif kind == "int":
                add("int", lanes)
            elif kind == "reduce":
                # lanes of the first vector argument, one op per element pair
                ma = re.search(r"\(\s*(?:\w+\s+)*<(\d+) x ([\w.]+)>", body[m.end() - 1:])
                if ma:
                    n = max(int(ma.group(1)) - 1, 0)
                    cls = _is_fp(ma.group(2))
                    add(cls or "int", n)
            return out
        if callee in _LIBM:
            add("transcendental", lanes)
        return out
    return out


def _block_lines(lines: list):
    """Yield (kind, index, text) over a function body: 'label' | 'inst' | 'other'."""
    for i, ln in enumerate(lines):
        if not ln.strip() or ln.lstrip().startswith(";"):
            yield "other", i, ln
        elif ln[0] not in " \t" and _LABEL_RE.match(ln):
            yield "label", i, ln
        elif ln[0] in " \t":
            yield "inst", i, ln
        else:
            yield "other", i, ln


def _leading_flags(r: str) -> set:
    flags = set()
    for t in _strip_meta(r).split()[1:]:
        if t not in _FLAG_WORDS:
            break
        flags.add(t)
    return flags


def _defname(line: str):
    m = _DEF_RE.match(line)
    return m.group(1) if m else None


def _skip_tail(r: str) -> str:
    """The instruction text without leading tail/notail markers."""
    for pre in ("tail ", "musttail ", "notail "):
        if r.startswith(pre):
            return r[len(pre):]
    return r


def _is_dbg(ln: str) -> bool:
    return "@llvm.dbg." in ln


def _instrument_function(body: list, fname: str, table: list, stats: dict) -> list:
    """body: the lines between `define ... {` and `}` (exclusive). Returns the new lines."""
    # use counts of every SSA name outside debug intrinsics
    uses: dict = {}
    for ln in body:
        if not ln.startswith((" ", "\t")) or _is_dbg(ln):
            continue
        m = _DEF_RE.match(ln)
        text = m.group(2) if m else ln
        for n in _USE_RE.findall(_strip_meta(text)):
            uses[n] = uses.get(n, 0) + 1
    # blocks
    blocks: list = []        # list of (start_index_of_first_inst_slot, [inst line indexes])
    cur = None
    entry_open = True
    for kind, i, ln in _block_lines(body):
        if kind == "label":
            cur = {"label": i, "insts": []}
            blocks.append(cur)
            entry_open = False
        elif kind == "inst":
            if cur is None and entry_open:
                cur = {"label": None, "insts": []}
                blocks.append(cur)
                entry_open = False
            if cur is not None:
                cur["insts"].append(i)
    # fusion candidates: name -> block id for single-use contract fmul
    fmul_in_block: dict = {}
    for bi, b in enumerate(blocks):
        for i in b["insts"]:
            m = _DEF_RE.match(body[i])
            if m:
                r = m.group(2)
                if r.startswith("fmul ") and {"contract", "fast"} & _leading_flags(r):
                    fmul_in_block[m.group(1)] = (bi, i)
    fused_muls: set = set()
    fused_adds: set = set()
    for bi, b in enumerate(blocks):
        for i in b["insts"]:
            m = _DEF_RE.match(body[i])
            if not m:
                continue
            r = m.group(2)
            if not (r.startswith("fadd ") or r.startswith("fsub ")):
                continue
            if not ({"contract", "fast"} & _leading_flags(r)):
                continue
            for n in _USE_RE.findall(_strip_meta(r)):
                src = fmul_in_block.get(n)
                if src and src[0] == bi and uses.get(n, 0) == 1 and n not in fused_muls:
                    fused_muls.add(n)
                    fused_adds.add(i)
                    break
    # half arithmetic the x86 build promotes to float: fpext half -> float op(s) -> fptrunc to half
    users: dict = {}
    for bi, b in enumerate(blocks):
        for i in b["insts"]:
            ln = body[i]
            if _is_dbg(ln):
                continue
            m = _DEF_RE.match(ln)
            text = m.group(2) if m else ln
            for n in set(_USE_RE.findall(_strip_meta(text))):
                if not m or n != m.group(1):
                    users.setdefault(n, []).append(i)
    half_ops: set = set()      # SSA names of float ops that are promoted half ops
    free_lines: set = set()    # line indexes of promotion conversions
    float_op_re = re.compile(r"(fadd|fsub|fmul|fdiv|fneg|call [^@]*@llvm\.(?:fma|fmuladd)\.)")
    for b in blocks:
        for i in reversed(b["insts"]):
            m = _DEF_RE.match(body[i])
            if not m or not float_op_re.match(_skip_tail(m.group(2))):
                continue
            us = users.get(m.group(1), [])
            if len(us) != 1 or us[0] not in b["insts"]:
                continue
            u = body[us[0]]
            um = _DEF_RE.match(u)
            if um and re.match(r"fptrunc\b[^,]*\bto\s+(<\d+ x )?(half|bfloat)", _skip_tail(um.group(2))):
                half_ops.add(m.group(1))
                free_lines.add(us[0])
            elif um and um.group(1) in half_ops:
                half_ops.add(m.group(1))
    for b in blocks:
        for i in b["insts"]:
            m = _DEF_RE.match(body[i])
            if m and re.match(r"fpext\s+(<\d+ x )?(half|bfloat)", m.group(2)):
                us = users.get(m.group(1), [])
                if us and all(_defname(body[u]) in half_ops for u in us):
                    free_lines.add(i)
    out = list(body)
    inserts: dict = {}   # line index -> text to place before that line
    for bi, b in enumerate(blocks):
        counts: dict = {}
        first_real = None
        for i in b["insts"]:
            ln = body[i]
            if first_real is None and not re.match(r"^\s+(?:%\S+\s*=\s*)?(phi|landingpad)\b", ln):
                first_real = i
            m = _DEF_RE.match(ln)
            text = m.group(2) if m else ln.strip()
            name = m.group(1) if m else None
            for k, v in classify(text, fused_mul=name in fused_muls, fuse_add=i in fused_adds,
                                 half=name in half_ops,
                                 free=i in free_lines).items():
                counts[k] = counts.get(k, 0) + v
        stats["blocks"] += 1
        if first_real is None or not any(counts.values()):
            continue
        idx = len(table)
        table.append({"function": fname, **{k: counts.get(k, 0) for k in CLASSES}})
        stats["counted"] += 1
        inserts[first_real] = idx
    res: list = []
    for i, ln in enumerate(out):
        if i in inserts:
            k = inserts[i]
            res.append(f"  %__oc.p{k} = getelementptr inbounds [__NBLK__ x i64], ptr @{COUNTER_SYMBOL}, i64 0, i64 {k}")
            res.append(f"  %__oc.v{k} = load i64, ptr %__oc.p{k}, align 8")
            res.append(f"  %__oc.n{k} = add i64 %__oc.v{k}, 1")
            res.append(f"  store i64 %__oc.n{k}, ptr %__oc.p{k}, align 8")
            for j, cls in enumerate(CLASSES):
                c = table[k][cls]
                if not c:
                    continue
                res.append(f"  %__oc.q{k}_{j} = getelementptr inbounds [{len(CLASSES)} x i64], ptr @{THREAD_SYMBOL}, i64 0, i64 {j}")
                res.append(f"  %__oc.w{k}_{j} = load i64, ptr %__oc.q{k}_{j}, align 8")
                res.append(f"  %__oc.a{k}_{j} = add i64 %__oc.w{k}_{j}, {c}")
                res.append(f"  store i64 %__oc.a{k}_{j}, ptr %__oc.q{k}_{j}, align 8")
        res.append(ln)
    return res


def instrument(ll: str) -> Instrumented:
    """Instrument every defined function of the module text ``ll``."""
    lines = ll.split("\n")
    out: list = []
    table: list = []
    stats = {"blocks": 0, "counted": 0}
    nfun = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("define ") and ln.rstrip().endswith("{"):
            m = re.search(r"@(\"[^\"]*\"|[\w.$-]+)\s*\(", ln)
            fname = m.group(1).strip('"') if m else "?"
            j = i + 1
            while j < len(lines) and lines[j] != "}":
                j += 1
            out.append(ln)
            out.extend(_instrument_function(lines[i + 1:j], fname, table, stats))
            nfun += 1
            i = j
            continue
        out.append(ln)
        i += 1
    n = max(len(table), 1)
    text = "\n".join(out).replace("__NBLK__", str(n))
    text += (f"\n@{COUNTER_SYMBOL} = dso_local global [{n} x i64] zeroinitializer, align 64\n"
             f"@{SIZE_SYMBOL} = dso_local constant i32 {len(table)}, align 4\n"
             f"@{THREAD_SYMBOL} = dso_local global [{len(CLASSES)} x i64] zeroinitializer, align 64\n"
             f"@{THREAD_MAX_SYMBOL} = dso_local global [{len(CLASSES)} x i64] zeroinitializer, align 64\n")
    return Instrumented(text, table, nfun, stats["blocks"], stats["counted"])


def score_mask() -> int:
    """Bit i set when CLASSES[i] counts toward the busiest thread (``msl_dispatch_desc.ops_score_mask``)."""
    return sum(1 << i for i, c in enumerate(CLASSES) if c in SCORE_CLASSES)


def thread_counts(counters) -> dict:
    """The per-class counts of ``@__msl_ops_thr_max``, a sequence of ints in CLASSES order."""
    return {c: int(v) for c, v in zip(CLASSES, counters)}


def totals(table: list, counters) -> dict:
    """Dynamic totals: sum over blocks of executions * static counts. ``counters`` is a sequence of ints."""
    out = {k: 0 for k in CLASSES}
    for row, c in zip(table, counters):
        if c:
            for k in CLASSES:
                out[k] += c * row[k]
    return out
