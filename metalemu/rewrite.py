"""MSL -> C++17 token-level rewriter (work package B).

Turns Metal Shading Language source into C++17 that compiles against
``runtime/include`` (see docs/DESIGN.md and runtime/include/msl/rt.h).

The rewriter is deliberately not a C++ parser. It tokenizes (keeping comments,
strings and preprocessor lines intact), tracks just enough structure (brace
scope kind, parenthesis depth, statement start) to recognise the handful of
constructs that differ between MSL and C++, and edits tokens in place. Every
edit keeps the number of newlines of the text it replaces, so the output has
exactly the line structure of the input and one ``#line 1 "file.metal"`` after
the preamble maps every output line to its source line.

Preprocessor directives stay where they are. The C preprocessor runs *after*
this rewriter, so ``#define`` bodies are rewritten as well (erisinky builds
kernels, explicit instantiations and ``threadgroup`` arrays inside macros).

Rewrite rules (each has a test in tests/test_rewrite.py):

* address-space qualifiers (``device``, ``constant``, ``thread``,
  ``threadgroup``, ``threadgroup_imageblock``) are erased from pointer and
  reference types, casts and template arguments, except
* ``threadgroup T name[dims];`` (also scalars, several declarators) in a block
  becomes a reference bound to ``::msl::rt::tg_alloc(...)``;
* ``constant T name = ...;`` at namespace scope becomes ``static const``;
* ``kernel`` functions lose the keyword and their parameter attributes, and get
  a thunk + ArgDesc table + static registration (``::msl::rt::register_kernel``)
  in a block emitted right after the function; explicit instantiations
  ``template [[host_name("x")]] kernel void f<1>(types...);`` become one such
  block each, with the attributes of the primary template;
* unsuffixed floating literals get an ``f`` suffix, ``h`` becomes ``f16``;
* anything with no C++ meaning here (textures, samplers, ``[[stage_in]]``,
  visible functions, function constants, program-scope threadgroup variables)
  becomes ``static_assert(false, "...")`` naming the ``.metal`` line, or a call
  to ``::msl::rt::unsupported`` when it is only detectable at run time.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "rewrite", "rewrite_unit", "Rewritten", "KernelInfo", "ParamInfo", "RewriteDiag",
    "BUILTIN_ATTRS", "ADDRESS_SPACES",
]

# --------------------------------------------------------------------------- #
# public data model
# --------------------------------------------------------------------------- #

ADDRESS_SPACES = frozenset({
    "device", "constant", "thread", "threadgroup", "threadgroup_imageblock",
})

#: MSL built-in attribute -> ::msl::rt::Builtin enumerator (rt.h).
BUILTIN_ATTRS = {n: n for n in (
    "thread_position_in_grid", "threadgroup_position_in_grid",
    "thread_position_in_threadgroup", "threads_per_threadgroup",
    "dispatch_threads_per_threadgroup", "threadgroups_per_grid",
    "threads_per_grid", "thread_index_in_threadgroup",
    "thread_index_in_simdgroup", "simdgroup_index_in_threadgroup",
    "simdgroups_per_threadgroup", "threads_per_simdgroup",
    "thread_index_in_quadgroup", "quadgroup_index_in_threadgroup",
    "quadgroups_per_threadgroup", "thread_execution_width",
)}
#: valid MSL built-ins with no Builtin enumerator: detected at run time.
_RUNTIME_UNSUPPORTED_BUILTINS = frozenset({
    "grid_origin", "grid_size", "dispatch_quadgroups_per_threadgroup",
    "dispatch_simdgroups_per_threadgroup",
})
#: attributes dropped silently (they carry no semantics for a CPU run).
_FUNCTION_ATTRS = frozenset({
    "kernel", "host_name", "max_total_threads_per_threadgroup",
    "max_total_simdgroups_per_threadgroup",
    "required_threads_per_threadgroup",
})
_STRIP_ATTRS = (_FUNCTION_ATTRS | frozenset(BUILTIN_ATTRS)
                | _RUNTIME_UNSUPPORTED_BUILTINS | {"buffer", "threadgroup"})
#: attributes with no CPU meaning that must stop the build.
_UNSUPPORTED_ATTRS = frozenset({
    "stage_in", "texture", "sampler", "function_constant", "visible",
    "intersection", "stitchable", "vertex", "fragment", "mesh", "object",
    "position", "point_size", "user", "color", "instance_id", "vertex_id",
    "base_vertex", "base_instance", "clip_distance", "render_target_array_index",
    "viewport_array_index", "sample_mask", "sample_id", "depth", "stencil",
    "early_fragment_tests", "raster_order_group", "imageblock_data", "payload",
    "amplification_id", "amplification_count", "primitive_id", "front_facing",
    "barycentric_coord", "patch_id", "thread_index_in_patch", "shared_memory",
    "user_annotation", "mesh_grid_properties", "primitive_data",
})
_TEXTURE_TYPE_RE = re.compile(
    r"^(texture(1d|2d|3d|cube)(_array|_ms|_ms_array)?|depth(2d|cube)(_array|_ms|_ms_array)?"
    r"|sampler|imageblock|acceleration_structure|intersection_function_table"
    r"|visible_function_table|instance_acceleration_structure|primitive_acceleration_structure"
    r"|texture_buffer|argument_buffer)$")

_CV = frozenset({"const", "volatile", "restrict", "__restrict"})
_CXX_TYPE_KW = frozenset({"int", "char", "short", "long", "unsigned", "signed",
                          "float", "double", "bool", "void", "auto"})
_DECL_SPECIFIERS = frozenset({"static", "constexpr", "const", "inline", "extern",
                              "volatile", "typename"})
_NON_NAME_PREV = (_CV | ADDRESS_SPACES | frozenset({
    "unsigned", "signed", "long", "short", "struct", "class", "enum", "union",
    "typename", "::", "<", ",", "(", "template"}))


@dataclass
class ParamInfo:
    name: str
    declared_type: str     # as written, address space included
    kind: str              # buffer | builtin | threadgroup | unsupported
    index: Union[int, str, None]   # buffer/threadgroup index; builtin: its name
    attribute: str = ""    # raw attribute text, e.g. "buffer(2)"


@dataclass
class KernelInfo:
    host_name: Optional[str]       # None when a macro builds the name (see in_macro)
    function: str
    params: list
    line: int
    template_args: Optional[str] = None
    in_macro: bool = False


@dataclass
class RewriteDiag:
    line: int
    message: str
    severity: str = "error"
    file: str = ""


@dataclass
class Rewritten:
    cpp: str
    kernels: list
    diagnostics: list = field(default_factory=list)
    filename: str = ""
    line_offset: int = 0           # cpp line L maps to source line L - line_offset
    primary_templates: list = field(default_factory=list)  # kernel templates (no instantiation registers nothing)

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #

_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUM_RE = re.compile(r"\.?[0-9](?:[eEpP][+-]|[0-9A-Za-z_.]|'[0-9A-Za-z_])*")
_STR_RE = re.compile(r'(?:u8|u|U|L)?"(?:[^"\\\n]|\\.)*"', re.S)
_CHR_RE = re.compile(r"(?:u8|u|U|L)?'(?:[^'\\\n]|\\.)*'")
_RAW_OPEN_RE = re.compile(r'(?:u8|u|U|L)?R"([^()\\ \t\n]{0,16})\(')
_PUNCT = sorted("""<<= >>= ... ->* :: -> ++ -- << >> <= >= == != && || += -= *= /= %= &= |= ^=
## [[ .* { } [ ] ( ) < > ; : , . ? + - * / % & | ^ ! ~ = # \\ @ $""".split(),
                key=len, reverse=True)
_PUNCT_RE = re.compile("|".join(re.escape(p) for p in _PUNCT))
_WS_RE = re.compile(r"(?:[ \t\r\f\v]+|\n|\\\n)+")


class Tok:
    """One token. ``new`` replaces ``text`` on output; ``pre``/``post`` add
    text around it. All edits keep the newline count (see ``blank``)."""
    __slots__ = ("kind", "text", "line", "new", "pre", "post", "done", "macro",
                 "children", "dname", "body_start", "mparams")

    def __init__(self, kind: str, text: str, line: int, macro: bool = False):
        self.kind = kind          # ws lc bc id num str chr punct dir
        self.text = text
        self.line = line
        self.new = None
        self.pre = ""
        self.post = ""
        self.done = False
        self.macro = macro
        self.children = None
        self.dname = ""
        self.body_start = 0
        self.mparams = ()

    def out(self) -> str:
        if self.children is not None:
            return self.pre + "".join(c.out() for c in self.children) + self.post
        return self.pre + (self.text if self.new is None else self.new) + self.post


def _blank(tok: Tok, keep_space: bool = False) -> None:
    """Remove a token's text but keep its line breaks."""
    if tok.kind == "ws":
        return
    nl = tok.text.count("\n")
    if nl == 0:
        tok.new = ""
    else:
        tok.new = (" \\\n" if tok.macro else "\n") * nl


def _scan_directive_end(src: str, i: int) -> int:
    """End (exclusive, before the newline) of the logical line starting at ``#`` at i."""
    n = len(src)
    j = i
    while j < n:
        c = src[j]
        if c == "\n":
            return j
        if c == "\\" and j + 1 < n and src[j + 1] == "\n":
            j += 2
            continue
        if c == "/" and src.startswith("/*", j):
            k = src.find("*/", j + 2)
            j = n if k < 0 else k + 2
            continue
        if c == "/" and src.startswith("//", j):
            j += 2
            while j < n:
                if src[j] == "\n":
                    if src[j - 1] == "\\":
                        j += 1
                        continue
                    return j
                j += 1
            return n
        if c == '"':
            m = _STR_RE.match(src, j)
            if m:
                j = m.end()
                continue
        j += 1
    return n


def _lex(src: str, line: int = 1, macro: bool = False, directives: bool = True) -> list:
    toks: list = []
    i, n = 0, len(src)
    at_line_start = True
    while i < n:
        c = src[i]
        # whitespace / line continuations
        if c in " \t\r\f\v\n" or (c == "\\" and src.startswith("\\\n", i)):
            m = _WS_RE.match(src, i)
            text = m.group(0)
            toks.append(Tok("ws", text, line, macro))
            if "\n" in text.replace("\\\n", ""):
                at_line_start = True
            line += text.count("\n")
            i = m.end()
            continue
        if c == "/" and src.startswith("//", i):
            j = i + 2
            while j < n:
                if src[j] == "\n":
                    if src[j - 1] == "\\":
                        j += 1
                        continue
                    break
                j += 1
            toks.append(Tok("lc", src[i:j], line, macro))
            line += src.count("\n", i, j)
            i = j
            continue
        if c == "/" and src.startswith("/*", i):
            k = src.find("*/", i + 2)
            j = n if k < 0 else k + 2
            toks.append(Tok("bc", src[i:j], line, macro))
            line += src.count("\n", i, j)
            i = j
            continue
        if c == "#" and directives and at_line_start:
            j = _scan_directive_end(src, i)
            raw = src[i:j]
            d = Tok("dir", raw, line, False)
            m = re.match(r"#[ \t]*([A-Za-z_]*)", raw)
            d.dname = m.group(1) if m else ""
            if d.dname == "define":
                kids = _lex(raw, line, macro=True, directives=False)
                d.children = kids
                _find_macro_body(d)
            else:
                d.children = [Tok("raw", raw, line, False)]
            toks.append(d)
            line += raw.count("\n")
            i = j
            continue
        at_line_start = False
        m = _RAW_OPEN_RE.match(src, i)
        if m:
            close = ")" + m.group(1) + '"'
            k = src.find(close, m.end())
            j = n if k < 0 else k + len(close)
            toks.append(Tok("str", src[i:j], line, macro))
            line += src.count("\n", i, j)
            i = j
            continue
        m = _STR_RE.match(src, i)
        if m:
            toks.append(Tok("str", m.group(0), line, macro))
            line += m.group(0).count("\n")
            i = m.end()
            continue
        m = _ID_RE.match(src, i)
        if m:
            # string / char literal prefixes were handled above; plain identifier
            toks.append(Tok("id", m.group(0), line, macro))
            i = m.end()
            continue
        if c in "0123456789" or (c == "." and i + 1 < n and src[i + 1] in "0123456789"):
            m = _NUM_RE.match(src, i)
            toks.append(Tok("num", m.group(0), line, macro))
            i = m.end()
            continue
        if c == "'":
            m = _CHR_RE.match(src, i)
            if m:
                toks.append(Tok("chr", m.group(0), line, macro))
                i = m.end()
                continue
        m = _PUNCT_RE.match(src, i)
        if m:
            toks.append(Tok("punct", m.group(0), line, macro))
            i = m.end()
            continue
        toks.append(Tok("punct", c, line, macro))
        i += 1
    return toks


def _find_macro_body(d: Tok) -> None:
    """Locate the macro body inside a ``#define`` directive's children."""
    kids = d.children
    k = 0
    # '#', optional ws, 'define', ws, NAME
    sig_seen = 0
    while k < len(kids):
        t = kids[k]
        if t.kind not in ("ws", "lc", "bc"):
            sig_seen += 1
            if sig_seen == 3:  # '#', 'define', NAME
                break
        k += 1
    k += 1
    params: list = []
    if k < len(kids) and kids[k].text == "(":
        k += 1
        while k < len(kids) and kids[k].text != ")":
            if kids[k].kind == "id":
                params.append(kids[k].text)
            k += 1
        k += 1
    d.body_start = k
    d.mparams = tuple(params)


# --------------------------------------------------------------------------- #
# stream: the significant tokens of one region (the file, or one macro body)
# --------------------------------------------------------------------------- #

class _Stream:
    def __init__(self, toks: list):
        self.toks = toks
        self.sig: list = []
        self.dirs_before: dict = {}
        pend: list = []
        for i, t in enumerate(toks):
            if t.kind == "dir":
                pend.append(t)
            elif t.kind not in ("ws", "lc", "bc"):
                if pend:
                    self.dirs_before[len(self.sig)] = pend
                    pend = []
                self.sig.append(i)
        if pend:
            self.dirs_before[len(self.sig)] = pend

    def __len__(self) -> int:
        return len(self.sig)

    def tok(self, sp: int) -> Tok:
        return self.toks[self.sig[sp]]

    def text(self, sp: int) -> str:
        return self.toks[self.sig[sp]].text if 0 <= sp < len(self.sig) else ""

    def line(self, sp: int) -> int:
        if sp >= len(self.sig):
            sp = len(self.sig) - 1
        return self.toks[self.sig[sp]].line if sp >= 0 else 0

    def has_dir_between(self, a: int, b: int) -> bool:
        """Any directive between sig positions a and b (a < b)."""
        return any(k in self.dirs_before for k in range(a + 1, b + 1))

    def blank_range(self, a: int, b: int) -> None:
        """Blank sig positions a..b inclusive (and the comments between)."""
        for i in range(self.sig[a], self.sig[b] + 1):
            t = self.toks[i]
            if t.kind != "dir":
                _blank(t)

    def join(self, poss, drop=frozenset(), override: Optional[dict] = None) -> str:
        """Source text of sig positions ``poss`` with whitespace normalised.
        ``drop`` removes tokens by text, ``override`` maps sig position -> text
        ('' drops it)."""
        out: list = []
        prev_i = None
        for sp in poss:
            i = self.sig[sp]
            t = self.toks[i]
            text = t.text
            if override is not None and sp in override:
                text = override[sp]
            if t.text in drop or text == "":
                continue
            if prev_i is not None:
                gap = any(self.toks[k].kind in ("ws", "lc", "bc") or
                          (self.toks[k].text in drop and self.toks[k].kind == "id")
                          for k in range(prev_i + 1, i))
                if gap:
                    out.append(" ")
            out.append(text)
            prev_i = i
        return "".join(out)

    def erase_map(self, poss) -> dict:
        """sig position -> replacement for erasing address spaces from a type:
        ``constant`` (read-only memory) becomes ``const`` unless a const is adjacent."""
        poss = list(poss)
        m: dict = {}
        kept: list = []
        for idx, k in enumerate(poss):
            w = self.text(k)
            if w in ADDRESS_SPACES:
                if w == "constant":
                    prevw = kept[-1] if kept else ""
                    nxt = next((self.text(x) for x in poss[idx + 1:]
                                if self.text(x) not in ADDRESS_SPACES), "")
                    if prevw in ("const", "constexpr") or nxt in ("const", "constexpr"):
                        m[k] = ""
                    else:
                        m[k] = "const"
                        kept.append("const")
                else:
                    m[k] = ""
            else:
                kept.append(w)
        return m


# --------------------------------------------------------------------------- #
# walker state
# --------------------------------------------------------------------------- #

class _State:
    __slots__ = ("frames", "parens", "stmt", "stmt_first", "has_as", "scope")

    def __init__(self, base: str):
        self.frames: list = [(base, [])]
        self.parens: list = []
        self.stmt: list = []
        self.stmt_first: Optional[Tok] = None
        self.has_as = False        # an address-space qualifier was erased in this statement
        self.scope: list = []      # enclosing namespace headers (statement texts)

    @property
    def top(self) -> str:
        return self.frames[-1][0]

    def copy(self) -> "_State":
        s = _State.__new__(_State)
        s.frames = [(k, list(p)) for k, p in self.frames]
        s.parens = list(self.parens)
        s.stmt = list(self.stmt)
        s.stmt_first = self.stmt_first
        s.has_as = self.has_as
        s.scope = list(self.scope)
        return s

    def become(self, other: "_State") -> None:
        self.frames, self.parens = other.frames, other.parens
        self.stmt, self.stmt_first = other.stmt, other.stmt_first
        self.has_as, self.scope = other.has_as, other.scope

    def reset_stmt(self) -> None:
        self.stmt = []
        self.stmt_first = None
        self.has_as = False


def _classify_brace(st: _State) -> str:
    stmt = st.stmt
    top = st.top
    prev = stmt[-1] if stmt else None
    if "namespace" in stmt and "(" not in stmt:
        return "ns"
    if stmt and stmt[0] == "extern" and len(stmt) == 2:
        return "ns"
    if "(" not in stmt and any(t in ("struct", "class", "union", "enum") for t in stmt):
        return "type"
    if prev == ")" or prev in ("const", "noexcept", "override", "final", "mutable", "else", "do", "try"):
        return "block"
    if prev == "]":
        return "block" if ("(" in stmt or top in ("block", "macro")) else "init"
    if prev is None:
        return "init" if top == "init" else "block"
    if prev in ("=", ",", "(", "[", "return", "?", "&&", "||", "{") or top == "init":
        return "init"
    return "block" if top in ("block", "macro", "ns") else "init"


# --------------------------------------------------------------------------- #
# float literal fixing
# --------------------------------------------------------------------------- #

def _fix_float_literal(t: str) -> str:
    low = t.lower()
    if low.startswith("0x"):
        if "p" not in low:
            return t                      # hex integer
        if low[-1] in "fl":
            return t
        if low[-1] == "h":
            return t[:-1] + "f16"
        return t + "f"
    if low.startswith("0b"):
        return t
    if "." not in low and "e" not in low:
        return t                          # decimal / octal integer (+ suffixes)
    if low.endswith("f16") or low.endswith("bf16"):
        return t
    if low[-1] in "fl":
        return t
    if low[-1] == "h":
        return t[:-1] + "f16"
    return t + "f"


# --------------------------------------------------------------------------- #
# the rewriter
# --------------------------------------------------------------------------- #

class _P:
    """One kernel parameter."""
    __slots__ = ("name", "type_sps", "kind", "index", "attr", "stream", "bad")

    def __init__(self):
        self.name = ""
        self.type_sps: list = []
        self.kind = ""
        self.index = None          # str expression for buffer/threadgroup, name for builtin
        self.attr = ""
        self.stream = None
        self.bad = ""


class _Primary:
    def __init__(self, name, params, line, attrs_text):
        self.name, self.params, self.line, self.attrs_text = name, params, line, attrs_text


def _escape_path(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def _cstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


class _Rewriter:
    """State shared by every file of one translation unit: the registry of
    kernel templates (an instantiation may sit in a later file than its
    template, as in erisinky's concatenated library) and the unique-name counter."""

    def __init__(self, filename: str = ""):
        self.filename = filename
        self.diags: list = []
        self.kernels: list = []
        self.primaries: dict = {}          # name -> [_Primary]
        self.primary_kernels: list = []
        self.pending_inst: list = []
        self.nk = 0                        # kernel block counter
        self.as_funcs: list = []           # namespace-scope function definitions that had address spaces erased
        self.units: list = []              # (filename, tokens)
        # per-region context
        self.s: Optional[_Stream] = None
        self.st: Optional[_State] = None
        self.macro_params: tuple = ()
        self.in_macro = False
        self._cur = 0

    # ------------------------------------------------------------ plumbing
    def flag(self, line: int, msg: str, at: Optional[Tok] = None) -> None:
        self.diags.append(RewriteDiag(line, msg, file=self.filename))
        text = f"metal-emulator: unsupported: {msg} ({self.filename}:{line})"
        anchor = at if at is not None else (self.st.stmt_first if self.st else None)
        if anchor is None:
            anchor = self.s.tok(min(self._cur, len(self.s) - 1)) if self.s is not None and len(self.s) else None
        if anchor is not None:
            anchor.pre += f"static_assert(false, {_cstr(text)}); "

    def add(self, source: str, filename: str) -> None:
        self.filename = filename
        toks = _lex(source.replace("\r\n", "\n"))
        self.walk(_Stream(toks), "ns", (), False)
        self.units.append((filename, toks))

    # ----------------------------------------- address-space overload folding
    def note_as_function(self, sp: int) -> None:
        """A namespace-scope function definition whose parameters had address spaces erased: remember
        it so finish() can fold overloads that became identical (``f(device T*)`` / ``f(threadgroup T*)``)."""
        s, st = self.s, self.st
        close = self.match_close(sp, "{", "}")
        first = st.stmt_first
        if close < 0 or first is None or s.has_dir_between(sp, close):
            return
        try:
            start = s.toks.index(first)
        except ValueError:
            return
        k = st.stmt.index("(")
        name = st.stmt[k - 1] if k > 0 else "?"
        self.as_funcs.append({"key": (tuple(st.scope), tuple(st.stmt)), "name": name, "stream": s,
                              "start": start, "open": s.sig[sp], "end": s.sig[close],
                              "line": first.line, "file": self.filename, "first": first})

    @staticmethod
    def _fn_body(rec: dict) -> str:
        toks = rec["stream"].toks
        parts = []
        for i in range(rec["open"], rec["end"] + 1):
            t = toks[i]
            if t.kind in ("ws", "lc", "bc"):
                continue
            x = t.text if t.new is None else t.new
            if x.strip():
                parts.append(x.strip())
        return " ".join(parts)

    @staticmethod
    def _fn_header(rec: dict) -> str:
        toks = rec["stream"].toks
        parts = []
        for i in range(rec["start"], rec["open"]):
            t = toks[i]
            if t.kind in ("ws", "lc", "bc"):
                continue
            x = t.text if t.new is None else t.new
            if x.strip():
                parts.append(x.strip())
        return " ".join(parts)

    def fold_as_overloads(self) -> None:
        seen: dict = {}
        for rec in self.as_funcs:
            key = (rec["key"][0], self._fn_header(rec))
            prior = seen.get(key)
            if prior is None:
                seen[key] = rec
                continue
            if self._fn_body(prior) == self._fn_body(rec):
                toks = rec["stream"].toks
                for i in range(rec["start"], rec["end"] + 1):
                    t = toks[i]
                    if t.kind == "ws":
                        continue
                    t.pre = t.post = ""
                    _blank(t)
            else:
                saved = self.filename
                self.filename = rec["file"]
                self.flag(rec["line"], (
                    f"'{rec['name']}' is overloaded on address space only (other definition: {prior['file']}:"
                    f"{prior['line']}) and the bodies differ; address spaces are erased, so such overloads "
                    "cannot be emulated"), at=rec["first"])
                self.filename = saved

    def finish(self) -> Rewritten:
        self.resolve_instantiations()
        self.fold_as_overloads()
        single = len(self.units) == 1
        pre = self.preamble(self.units[0][0] if single else None)
        parts = [pre]
        for fn, toks in self.units:
            body = "".join(t.out() for t in toks)
            if not single:
                parts.append(f'#line 1 "{_escape_path(fn)}"\n')
            parts.append(body)
            if not body.endswith("\n"):
                parts.append("\n")
        self.kernels.sort(key=lambda k: (k.line, k.function))
        return Rewritten(cpp="".join(parts), kernels=self.kernels, diagnostics=self.diags,
                         filename=self.units[0][0] if single else "",
                         line_offset=pre.count("\n") if single else 0,
                         primary_templates=self.primary_kernels)

    def preamble(self, filename: Optional[str] = None) -> str:
        pre = (
            '#include "msl/rt.h"\n'
            "namespace __msl_gen { struct Reg { explicit Reg(const ::msl::rt::KernelDesc* d) "
            "{ ::msl::rt::register_kernel(d); } }; }\n"
            "#define __MSL_STR2(x) #x\n"
            "#define __MSL_STR(x) __MSL_STR2(x)\n"
            "#define __MSL_CAT2(a, b) a##b\n"
            "#define __MSL_CAT(a, b) __MSL_CAT2(a, b)\n"
            "#define __MSL_NS __MSL_CAT(__msl_km_, __COUNTER__)\n"
        )
        if filename is not None:
            pre += f'#line 1 "{_escape_path(filename)}"\n'
        return pre

    # --------------------------------------------------------------- walker
    def walk(self, s: _Stream, base: str, mparams: tuple, in_macro: bool) -> None:
        saved = (self.s, self.st, self.macro_params, self.in_macro)
        self.s, self.st, self.macro_params, self.in_macro = s, _State(base), mparams, in_macro
        snaps: list = []
        sp = 0
        n = len(s)
        while True:
            for d in s.dirs_before.get(sp, ()):
                self.handle_dir(d, snaps)
            if sp >= n:
                break
            sp = self.step(sp)
        self.s, self.st, self.macro_params, self.in_macro = saved

    def handle_dir(self, d: Tok, snaps: list) -> None:
        st = self.st
        if d.dname in ("if", "ifdef", "ifndef"):
            snaps.append(st.copy())
        elif d.dname in ("else", "elif", "elifdef", "elifndef"):
            if snaps:
                st.become(snaps[-1].copy())
        elif d.dname == "endif":
            if snaps:
                snaps.pop()
        elif d.dname == "define":
            body = d.children[d.body_start:]
            self.walk(_Stream(body), "macro", d.mparams, True)

    def step(self, sp: int) -> int:
        """Process the token at sig position sp; return the next position."""
        s, st = self.s, self.st
        self._cur = sp
        t = s.tok(sp)
        text = t.text
        kind = t.kind
        if t.done:
            self.feed(sp)
            return sp + 1
        if kind == "num":
            nt = _fix_float_literal(text)
            if nt != text:
                t.new = nt
            self.feed(sp)
            return sp + 1
        # statement-start constructs at namespace scope (kernels, instantiations)
        if text in ("template", "kernel", "inline", "static", "extern", "[[") and \
                st.top in ("ns", "macro") and not st.parens and \
                (not st.stmt or (st.stmt[-1] == ")" and self.macro_call_resync())):
            r = self.ns_statement(sp)
            if r is not None:
                return r
        if kind == "punct" and text == "[[":
            return self.attribute(sp)
        if kind == "id" and text in ADDRESS_SPACES:
            return self.address_space(sp)
        self.feed(sp)
        return sp + 1

    def macro_call_resync(self) -> bool:
        """Previous statement ended with ')' (a macro invocation without ';'):
        start a fresh statement so the next declaration is recognised."""
        self.st.reset_stmt()
        return True

    def feed(self, sp: int) -> None:
        st = self.st
        t = self.s.tok(sp)
        text = t.text
        if t.kind in ("str", "chr"):
            text = '""'
        if text in ("(", "["):
            st.parens.append(text)
        elif text in (")", "]"):
            if st.parens:
                st.parens.pop()
        elif text == "{":
            kind = _classify_brace(st)
            if kind == "block" and st.top == "ns" and st.has_as and "(" in st.stmt and not self.in_macro:
                self.note_as_function(sp)
            if kind == "ns":
                st.scope.append(tuple(st.stmt))
            st.frames.append((kind, st.parens))
            st.parens = []
            st.reset_stmt()
            return
        elif text == "}":
            if len(st.frames) > 1:
                k, saved = st.frames.pop()
                if k == "ns" and st.scope:
                    st.scope.pop()
                st.parens = saved
            st.reset_stmt()
            return
        elif text == ";" and not st.parens:
            st.reset_stmt()
            return
        if not st.stmt:
            st.stmt_first = t
        st.stmt.append(text)

    # ---------------------------------------------------------- attributes
    def parse_attr(self, s: _Stream, sp: int):
        """``[[ a, b(args) ]]`` at sig position sp -> ([(name, argtext, line)], end_sp)
        where end_sp is the position of the final ``]``."""
        n = len(s)
        depth = 2
        k = sp + 1
        while k < n:
            t = s.text(k)
            if t == "[":
                depth += 1
            elif t == "[[":
                depth += 2
            elif t == "]":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        end = min(k, n - 1)
        inner = list(range(sp + 1, max(sp + 1, end - 1)))
        items: list = []
        cur: list = []
        pdepth = 0
        for k in inner:
            t = s.text(k)
            if t in ("(", "[", "{"):
                pdepth += 1
            elif t in (")", "]", "}"):
                pdepth -= 1
            if pdepth == 0 and t == ",":
                items.append(cur)
                cur = []
            else:
                cur.append(k)
        if cur:
            items.append(cur)
        out = []
        for it in items:
            if not it:
                continue
            name_parts = []
            j = 0
            while j < len(it) and s.text(it[j]) != "(":
                name_parts.append(s.text(it[j]))
                j += 1
            name = "".join(name_parts)
            if name.startswith("metal::"):
                name = name[len("metal::"):]
            arg = ""
            if j < len(it):
                inner_a = it[j + 1:-1] if s.text(it[-1]) == ")" else it[j + 1:]
                arg = s.join(inner_a)
            out.append((name, arg, s.line(it[0])))
        return out, end

    def attribute(self, sp: int) -> int:
        s = self.s
        attrs, end = self.parse_attr(s, sp)
        names = [a[0] for a in attrs]
        if names and all(n in _STRIP_ATTRS for n in names):
            s.blank_range(sp, end)
        else:
            bad = [a for a in attrs if a[0] in _UNSUPPORTED_ATTRS]
            if bad:
                self.flag(bad[0][2], f"attribute [[{bad[0][0]}]]")
                s.blank_range(sp, end)
            # other attributes (C++ [[...]]) stay as they are
        return end + 1

    # --------------------------------------------------- address spaces
    def unmatched_angle(self) -> bool:
        depth = 0
        pd = 0
        for t in self.st.stmt:
            if t in ("(", "["):
                pd += 1
            elif t in (")", "]"):
                pd -= 1
            elif pd == 0:
                if t == "<":
                    depth += 1
                elif t == ">":
                    depth -= 1
                elif t == ">>":
                    depth -= 2
        return depth > 0

    def address_space(self, sp: int) -> int:
        s, st = self.s, self.st
        t = s.tok(sp)
        text = t.text
        top = st.top
        eligible = not st.parens and not self.unmatched_angle()
        if eligible and text == "threadgroup":
            if top in ("block", "macro"):
                r = self.threadgroup_decl(sp)
                if r is not None:
                    return r
            elif top in ("ns", "type", "init"):
                d = self.parse_decl(sp)
                if d is not None:
                    self.flag(t.line, "program-scope threadgroup variable", at=t if not st.stmt else None)
        elif eligible and text == "constant" and top in ("ns", "macro") and \
                (not st.stmt or (st.stmt[-1] == ")" and self.macro_call_resync())) and \
                all(x in _DECL_SPECIFIERS for x in st.stmt):
            d = self.parse_decl(sp)
            if d is not None:
                prior = set(st.stmt)
                type_words = {s.text(k) for k in d["type"]}
                has_const = bool((prior | type_words) & {"const", "constexpr"})
                new = ("" if "static" in prior else "static ") + ("" if has_const else "const")
                new = new.strip()
                t.new = new
                t.done = True
                # keep the statement bookkeeping, drop the qualifier
                if new == "":
                    self.eat_space_after(sp)
                self.feed(sp)
                return sp + 1
        # plain qualifier: erase it (constant memory is read-only: it becomes const)
        st.has_as = True
        if text == "constant":
            prevw = s.text(sp - 1) if sp > 0 else ""
            nxtw = s.text(sp + 1)
            if prevw in ("const", "constexpr") or nxtw in ("const", "constexpr"):
                _blank(t)
                self.eat_space_after(sp)
            else:
                t.new = "const"
        else:
            _blank(t)
            self.eat_space_after(sp)
        t.done = True
        return sp + 1       # an erased qualifier is not a statement token

    def eat_space_after(self, sp: int) -> None:
        s = self.s
        i = s.sig[sp]
        if i + 1 < len(s.toks):
            nx = s.toks[i + 1]
            if nx.kind == "ws" and "\n" not in nx.text and "\\" not in nx.text:
                nx.new = ""

    # ----------------------------------------------- declarations
    def parse_decl(self, sp: int):
        """Strictly parse ``QUAL type declarator[, declarator]... ;`` starting at the
        qualifier at sig position sp. Returns None unless it is an object declaration
        (not a pointer/reference/function)."""
        s = self.s
        n = len(s)
        p = sp + 1
        angle = 0
        name_pos = None
        while p < n:
            t = s.text(p)
            if t == ";":
                break
            if angle == 0 and t in ("(", "{", "*", "&", "&&", "}", ")"):
                return None
            if t == "<":
                angle += 1
            elif t == ">":
                angle -= 1
            elif t == ">>":
                angle -= 2
            elif angle == 0 and s.tok(p).kind == "id" and t not in _CV and t not in ADDRESS_SPACES:
                nxt = s.text(p + 1) if p + 1 < n else ""
                if p + 1 >= n or nxt in ("[", "=", ",", ";", "{"):
                    name_pos = p
                    break
            p += 1
        if name_pos is None:
            return None
        type_sps = [k for k in range(sp + 1, name_pos)]
        if not type_sps:
            return None
        if all(s.text(k) in _CV or s.text(k) in ("static", "constexpr", "typename") for k in type_sps):
            return None
        decls = []
        q = name_pos
        while True:
            if s.tok(q).kind != "id":
                return None
            name = s.text(q)
            q += 1
            dims = []
            while q < n and s.text(q) == "[":
                depth = 1
                a = q + 1
                q += 1
                while q < n and depth:
                    if s.text(q) in ("[", "[["):
                        depth += 1 if s.text(q) == "[" else 2
                    elif s.text(q) == "]":
                        depth -= 1
                    q += 1
                dims.append((a, q - 2))   # inner sig range, inclusive
            init = None
            if q < n and s.text(q) in ("=", "{"):
                a = q
                depth = 0
                while q < n:
                    t = s.text(q)
                    if t in ("(", "[", "{"):
                        depth += 1
                    elif t in (")", "]", "}"):
                        depth -= 1
                    elif depth == 0 and t in (",", ";"):
                        break
                    q += 1
                init = (a, q - 1)
            decls.append({"name": name, "dims": dims, "init": init, "line": s.line(q - 1)})
            if q < n and s.text(q) == ",":
                q += 1
                if q < n and s.text(q) in ("*", "&"):
                    return None
                continue
            if q >= n or s.text(q) == ";":
                break
            return None
        return {"type": type_sps, "decls": decls, "end": q}

    def site(self, k: int) -> str:
        if k == 0:
            return "MSL_SITE()"
        return ("::msl::rt::Site{__builtin_FILE(), (uint32_t)__builtin_LINE(), "
                f"(uint32_t)__builtin_COLUMN() + {k}u}}")

    def threadgroup_decl(self, sp: int) -> Optional[int]:
        s, st = self.s, self.st
        d = self.parse_decl(sp)
        if d is None:
            return None
        first = s.tok(sp)
        T = s.join(d["type"], drop=ADDRESS_SPACES)
        parts = []
        for k, dc in enumerate(d["decls"]):
            if dc["init"] is not None:
                self.flag(first.line, "initializer on a threadgroup variable", at=first)
            dims = "".join("[" + s.join(range(a, b + 1)) + "]" for a, b in dc["dims"])
            nm = dc["name"]
            alloc = f'::msl::rt::tg_alloc(sizeof({T}{dims}), alignof({T}), "{nm}", {self.site(k)})'
            if dims:
                parts.append(f"{T} (&{nm}){dims} = *reinterpret_cast<{T}(*){dims}>({alloc})")
            else:
                parts.append(f"{T} &{nm} = *reinterpret_cast<{T}*>({alloc})")
        end = d["end"]
        has_semi = end < len(s) and s.text(end) == ";"
        last_sp = end if has_semi else end - 1
        s.blank_range(sp, last_sp)
        first.new = "; ".join(parts) + (";" if has_semi else "")
        first.done = True
        st.reset_stmt()
        return end + (1 if has_semi else 0)

    # ------------------------------------------------ kernels
    def match_close(self, sp: int, open_t: str, close_t: str) -> int:
        """sig position of the bracket closing the one at sp (-1 if none)."""
        s = self.s
        depth = 0
        n = len(s)
        k = sp
        while k < n:
            t = s.text(k)
            if t == open_t:
                depth += 1
            elif t == close_t:
                depth -= 1
                if depth == 0:
                    return k
            k += 1
        return -1

    def match_angle(self, sp: int) -> int:
        """sig position of the '>' closing the '<' at sp (-1 if it does not close)."""
        s = self.s
        n = len(s)
        depth = 0
        pd = 0
        for k in range(sp, n):
            t = s.text(k)
            if t in ("(", "[", "{"):
                pd += 1
            elif t in (")", "]", "}"):
                pd -= 1
                if pd < 0:
                    return -1
            elif pd == 0:
                if t == "<":
                    depth += 1
                elif t == ">":
                    depth -= 1
                elif t == ">>":
                    depth -= 2
                elif t == ";":
                    return -1
                if depth <= 0:
                    return k
        return -1

    def split_params(self, a: int, b: int) -> list:
        """Split sig positions [a, b) at top-level commas -> list of (a, b)."""
        s = self.s
        out = []
        depth = 0
        angle = 0
        start = a
        for k in range(a, b):
            t = s.text(k)
            if t == "[[":
                depth += 2
            elif t in ("(", "[", "{"):
                depth += 1
            elif t in (")", "]", "}"):
                depth -= 1
            elif depth == 0:
                if t == "<":
                    angle += 1
                elif t == ">":
                    angle -= 1
                elif t == ">>":
                    angle -= 2
                elif t == "," and angle <= 0:
                    out.append((start, k))
                    start = k + 1
        if start < b or out:
            out.append((start, b))
        return out

    def parse_param(self, a: int, b: int) -> _P:
        s = self.s
        p = _P()
        p.stream = s
        attrs: list = []
        pos: list = []
        k = a
        while k < b:
            t = s.text(k)
            if t == "[[":
                names, end = self.parse_attr(s, k)
                attrs += names
                k = end + 1
                continue
            if t == "=":
                break
            pos.append(k)
            k += 1
        # name: last identifier that completes a declarator
        if len(pos) >= 2:
            last, prev = s.text(pos[-1]), s.text(pos[-2])
            if s.tok(pos[-1]).kind == "id" and last not in _CV and last not in _CXX_TYPE_KW \
                    and last not in ADDRESS_SPACES and prev not in _NON_NAME_PREV:
                p.name = last
                pos = pos[:-1]
        p.type_sps = pos
        for name, arg, line in attrs:
            if name == "buffer":
                p.kind, p.index, p.attr = "buffer", arg or "0", f"buffer({arg})"
            elif name == "threadgroup":
                p.kind, p.index, p.attr = "threadgroup", arg or "0", f"threadgroup({arg})"
            elif name in BUILTIN_ATTRS or name in _RUNTIME_UNSUPPORTED_BUILTINS:
                p.kind, p.index, p.attr = "builtin", name, name
            elif name in _UNSUPPORTED_ATTRS:
                p.kind, p.bad = "unsupported", f"attribute [[{name}]]"
                p.attr = name
        first_id = next((s.text(k) for k in pos if s.tok(k).kind == "id"
                         and s.text(k) not in _CV and s.text(k) not in ADDRESS_SPACES), "")
        if first_id and _TEXTURE_TYPE_RE.match(first_id):
            p.kind, p.bad = "unsupported", f"parameter of type {first_id}"
        return p

    def ptype(self, p: _P, drop=frozenset()) -> str:
        return p.stream.join(p.type_sps, drop=drop)

    def ns_statement(self, sp: int) -> Optional[int]:
        s, st = self.s, self.st
        n = len(s)
        p = sp
        header_end = None
        if s.text(p) == "template":
            if s.text(p + 1) == "<":
                q = self.match_angle(p + 1)
                if q < 0:
                    return None
                header_end = q
                p = q + 1
            else:
                return self.explicit_instantiation(sp)
        attrs: list = []
        attr_spans: list = []
        kernel_sp = None
        while p < n:
            t = s.text(p)
            if t == "[[":
                names, end = self.parse_attr(s, p)
                attrs += names
                attr_spans.append((p, end))
                p = end + 1
            elif t == "kernel":
                kernel_sp = p
                p += 1
            elif t in ("inline", "static", "extern", "constexpr"):
                p += 1
            else:
                break
        is_kernel = kernel_sp is not None or any(a[0] == "kernel" for a in attrs)
        if not is_kernel:
            bad = [a for a in attrs if a[0] in ("visible", "stitchable", "intersection")]
            if bad:
                self.flag(bad[0][2], f"function attribute [[{bad[0][0]}]]", at=s.tok(sp))
            return None
        line = s.tok(sp).line
        first_tok = s.tok(sp)
        # inside a macro body the name may be built with ##: `k_##NAME##_f`
        pasted = False
        e = p + 2
        if self.in_macro and s.text(p) == "void" and s.tok(p + 1).kind == "id" and s.text(e) == "##":
            while s.text(e) == "##" and e + 1 < n and s.tok(e + 1).kind in ("id", "num"):
                e += 2
            pasted = s.text(e) == "("
        if not pasted and (s.text(p) != "void" or s.tok(p + 1).kind != "id" or s.text(p + 2) not in ("(", "<")):
            self.flag(line, "kernel declaration form (expected 'kernel void name(...)')", at=first_tok)
            return None
        name = s.text(p + 1) if not pasted else "".join(s.text(k) for k in range(p + 1, e))
        if not pasted and s.text(p + 2) == "<":
            self.flag(line, "explicit specialization of a kernel template", at=first_tok)
            return None
        lp = e if pasted else p + 2
        rp = self.match_close(lp, "(", ")")
        if rp < 0:
            return None
        params = [self.parse_param(a, b) for a, b in self.split_params(lp + 1, rp)]
        if len(params) == 1 and not params[0].type_sps and not params[0].kind:
            params = []
        # trailing attributes, qualifiers, then '{' or ';'
        q = rp + 1
        while q < n and s.text(q) == "[[":
            names, end = self.parse_attr(s, q)
            attrs += names
            q = end + 1
        while q < n and s.text(q) in ("const", "noexcept", "override", "final"):
            q += 1
        # blank the 'kernel' keyword
        if kernel_sp is not None:
            kt = s.tok(kernel_sp)
            _blank(kt)
            self.eat_space_after(kernel_sp)
            kt.done = True
        macro_name = name in self.macro_params if self.in_macro else False
        host_attr = next((a for a in attrs if a[0] == "host_name"), None)
        dropped = [f"{a[0]}({a[1]})" if a[1] else a[0] for a in attrs
                   if a[0] in ("max_total_threads_per_threadgroup", "max_total_simdgroups_per_threadgroup",
                               "required_threads_per_threadgroup")]
        bad_params = [x for x in params if x.kind == "unsupported"]
        missing = [x for x in params if not x.kind]
        has_dir = s.has_dir_between(lp, rp)
        if bad_params or missing or has_dir:
            if bad_params:
                self.flag(line, f"kernel {name}: {bad_params[0].bad}", at=first_tok)
            elif missing:
                self.flag(line, f"kernel {name}: parameter without an MSL attribute", at=first_tok)
            else:
                self.flag(line, f"kernel {name}: preprocessor conditional inside the parameter list", at=first_tok)
            return None
        is_template = header_end is not None
        if is_template:
            self.primaries.setdefault(name, []).append(_Primary(name, params, line, dropped))
            self.primary_kernels.append(name)
            if q < n and s.text(q) == "{":
                pass
            return None
        # a definition: find the body end and attach the registration block
        if q < n and s.text(q) == "{":
            close = self.match_close(q, "{", "}")
            if close < 0:
                self.flag(line, f"kernel {name}: unbalanced braces", at=first_tok)
                return None
            if host_attr is not None:
                host_expr = host_attr[1] or '""'
                host_name = self._literal_string(host_attr[1])
            elif macro_name:
                host_expr, host_name = "#" + name, None
            elif pasted:
                # the pasted identifier only exists after preprocessing: stringise it there
                host_expr, host_name = f"__MSL_STR({name})", None
            else:
                host_expr, host_name = _cstr(name), name
            block = self.kernel_block(host_expr, name, params, None, line, dropped)
            s.tok(close).post += " " + block
            self.kernels.append(self.kernel_info(host_name, name, params, line, None))
        return None

    @staticmethod
    def _literal_string(argtext: str) -> Optional[str]:
        try:
            parts = re.findall(r'"(?:[^"\\]|\\.)*"', argtext)
            rest = re.sub(r'"(?:[^"\\]|\\.)*"', "", argtext).strip()
            if not parts or rest:
                return None
            return "".join(ast.literal_eval(x) for x in parts)
        except Exception:
            return None

    def kernel_info(self, host_name, name, params, line, targs, types_from=None) -> KernelInfo:
        infos = []
        for i, p in enumerate(params):
            tp = types_from[i] if types_from is not None and i < len(types_from) else p
            index: Union[int, str, None] = p.index
            if p.kind in ("buffer", "threadgroup"):
                try:
                    index = int(str(p.index), 0)
                except ValueError:
                    index = p.index
            infos.append(ParamInfo(p.name, self.ptype(tp), p.kind, index, p.attr))
        return KernelInfo(host_name=host_name, function=name, params=infos, line=line,
                          template_args=targs, in_macro=self.in_macro)

    # ---- the generated registration block ----------------------------------
    def kernel_block(self, host_expr: str, fn: str, params: list, targs: Optional[str],
                     line: int, dropped: list, types_from: Optional[list] = None) -> str:
        """Namespace holding the thunk, the ArgDesc table and the registrar."""
        args: list = []
        descs: list = []
        for i, p in enumerate(params):
            tp = types_from[i] if types_from is not None and i < len(types_from) else p
            ts = tp.stream
            decl = ts.join(tp.type_sps)
            toks = [ts.text(k) for k in tp.type_sps]
            space = next((x for x in toks if x in ADDRESS_SPACES), "")
            emap = ts.erase_map(tp.type_sps)
            er = [k for k in tp.type_sps if emap.get(k, ts.text(k)) != ""]
            er_text = ts.join(er, override=emap)
            body = list(er)
            while body and emap.get(body[-1], ts.text(body[-1])) in _CV:
                body.pop()
            shape = "value"
            if body and ts.text(body[-1]) == "*":
                shape = "ptr"
            elif body and ts.text(body[-1]) in ("&", "&&"):
                shape = "ref"
            core = body[:-1] if shape != "value" else body
            inner = ts.join(core, override=emap)
            kind = p.kind
            sizeof = "0"
            is_ptr = 1 if shape == "ptr" else 0
            if kind == "buffer":
                if shape == "ptr":
                    expr = f"static_cast<{er_text}>(__msl_b[{p.index}])"
                else:
                    expr = f"*static_cast<{inner} *>(__msl_b[{p.index}])"
                sizeof = "0" if inner.replace("const", "").strip() in ("", "void") else f"sizeof({inner})"
                idx_expr = f"{p.index}"
            elif kind == "threadgroup":
                if shape == "ptr":
                    expr = f"static_cast<{er_text}>(::msl::rt::tg_param({p.index}))"
                else:
                    expr = f"*static_cast<{inner} *>(::msl::rt::tg_param({p.index}))"
                idx_expr = f"{p.index}"
            else:  # builtin
                plain = ts.join([x for x in body if emap.get(x, ts.text(x)) not in _CV
                                 and ts.text(x) not in ("&", "&&")], override=emap)
                if p.index in BUILTIN_ATTRS:
                    enum = f"::msl::rt::Builtin::{BUILTIN_ATTRS[p.index]}"
                    expr = f"::msl::builtin_as<{plain}>({enum})"
                    idx_expr = f"static_cast<uint32_t>({enum})"
                else:
                    expr = (f"[]() -> {plain} {{ ::msl::rt::unsupported({_cstr('builtin [[' + p.index + ']]')}, "
                            "MSL_SITE()); }()")
                    idx_expr = "0xFFFFFFFFu"
            args.append(expr)
            ak = {"buffer": "buffer", "builtin": "builtin", "threadgroup": "threadgroup"}[kind]
            descs.append("{" + ", ".join([
                _cstr(p.name), _cstr(decl), f"::msl::rt::ArgKind::{ak}", idx_expr, sizeof,
                str(is_ptr), "1" if space == "constant" else "0"]) + "}")
        call = fn + (f"<{targs}>" if targs else "")
        ns = "__MSL_NS" if self.in_macro else f"__msl_k_{self.nk}"
        self.nk += 1
        line_expr = "__LINE__" if self.in_macro else str(line)
        note = "".join(f"/* dropped [[{d}]] */ " for d in dropped)
        table = ("static const ::msl::rt::ArgDesc __msl_args[] = { " + ", ".join(descs) + " };"
                 if descs else "static const ::msl::rt::ArgDesc* const __msl_args = nullptr;")
        return (f"{note}namespace {ns} {{ static void __msl_thunk(void* const* __msl_b) {{ {call}({', '.join(args)}); }} "
                f"{table} static const ::msl::rt::KernelDesc __msl_desc = {{ {host_expr}, &__msl_thunk, "
                f"__msl_args, {len(descs)}, __FILE__, {line_expr} }}; "
                "static const ::__msl_gen::Reg __msl_reg(&__msl_desc); }")

    # ---- explicit instantiation --------------------------------------------
    def explicit_instantiation(self, sp: int) -> Optional[int]:
        s = self.s
        n = len(s)
        p = sp + 1
        attrs: list = []
        while p < n and s.text(p) == "[[":
            names, end = self.parse_attr(s, p)
            attrs += names
            p = end + 1
        if s.text(p) != "kernel":
            return None                       # an ordinary explicit instantiation
        line = s.tok(sp).line
        first = s.tok(sp)
        p += 1
        if s.text(p) != "void" or s.tok(p + 1).kind != "id" or s.text(p + 2) != "<":
            self.flag(line, "kernel instantiation form (expected 'template [[host_name(..)]] kernel void f<args>(types);')",
                      at=first)
            return None
        name = s.text(p + 1)
        lt = p + 2
        gt = self.match_angle(lt)
        if gt < 0 or s.text(gt + 1) != "(":
            self.flag(line, "kernel instantiation form", at=first)
            return None
        rp = self.match_close(gt + 1, "(", ")")
        if rp < 0:
            return None
        end = rp
        if rp + 1 < n and s.text(rp + 1) == ";":
            end = rp + 1
        targs = s.join(range(lt + 1, gt))
        types = [self.parse_param(a, b) for a, b in self.split_params(gt + 2, rp)]
        if len(types) == 1 and not types[0].type_sps:
            types = []
        host = next((a for a in attrs if a[0] == "host_name"), None)
        self.pending_inst.append({
            "first": first, "stream": s, "sp": sp, "end": end, "has_semi": end != rp, "name": name,
            "targs": targs, "types": types, "host": host, "line": line, "in_macro": self.in_macro,
            "macro_params": self.macro_params, "attrs": attrs, "file": self.filename,
        })
        self.st.reset_stmt()
        # the walker resumes after the statement; tokens are blanked at resolve time
        return end + 1

    def resolve_instantiations(self) -> None:
        for inst in self.pending_inst:
            s: _Stream = inst["stream"]
            first: Tok = inst["first"]
            line = inst["line"]
            name = inst["name"]
            self.in_macro = inst["in_macro"]
            self.filename = inst["file"]
            cands = [c for c in self.primaries.get(name, []) if len(c.params) == len(inst["types"])]
            diag = None
            if not self.primaries.get(name):
                diag = f"kernel instantiation of '{name}': no kernel template of that name precedes it"
            elif not cands:
                diag = f"kernel instantiation of '{name}': parameter count matches no kernel template"
            elif inst["host"] is None:
                diag = f"kernel instantiation of '{name}': MSL requires [[host_name(...)]] on an instantiation"
            if diag:
                self.diags.append(RewriteDiag(line, diag, file=self.filename))
                first.pre += f"static_assert(false, {_cstr('metal-emulator: unsupported: ' + diag + ' (' + self.filename + ':' + str(line) + ')')}); "
                continue
            prim = cands[0]
            host_expr = inst["host"][1] or '""'
            host_name = self._literal_string(inst["host"][1])
            block = self.kernel_block(host_expr, name, prim.params, inst["targs"], line, prim.attrs_text,
                                      types_from=inst["types"])
            s.blank_range(inst["sp"], inst["end"])
            nl = first.text.count("\n")
            first.new = block + ((" \\\n" if first.macro else "\n") * nl if nl else "")
            first.done = True
            # keep a terminating ';' out: the block is a complete declaration
            self.kernels.append(self.kernel_info(host_name, name, prim.params, line, inst["targs"],
                                                 types_from=inst["types"]))


def rewrite(source: str, filename: str = "<string>.metal") -> Rewritten:
    """Rewrite MSL ``source`` to C++17. ``filename`` is what ``#line`` and
    ``__builtin_FILE()`` report (use the .metal path)."""
    rw = _Rewriter(filename)
    rw.add(source, filename)
    return rw.finish()


def rewrite_unit(parts) -> Rewritten:
    """Rewrite several MSL files as one translation unit, in order, the way
    erisinky concatenates them into one Metal library: kernel templates may be
    instantiated in a later file; each file keeps its own ``#line`` name."""
    rw = _Rewriter()
    parts = list(parts)
    for source, filename in parts:
        rw.add(source, filename)
    if not parts:
        raise ValueError("rewrite_unit: no sources")
    return rw.finish()


def _main(argv=None) -> int:  # pragma: no cover - debugging aid
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: python -m metalemu.rewrite file.metal", file=sys.stderr)
        return 2
    path = argv[0]
    with open(path, encoding="utf-8") as f:
        r = rewrite(f.read(), path)
    sys.stdout.write(r.cpp)
    for d in r.diagnostics:
        print(f"{path}:{d.line}: {d.severity}: {d.message}", file=sys.stderr)
    return 0 if r.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
