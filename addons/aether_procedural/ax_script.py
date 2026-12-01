"""Aether Script (AX) snippets compiled to vectorized numpy (Attribute Wrangle, Group Expression, @-group patterns).

Every value is either a Python constant, a per-element array (n,) / (n, k), or a constant row (1, k).
Control flow (if / for / while / foreach) runs on masks, so a snippet is executed once for all elements.
"""

import fnmatch
import math
import re

import numpy as np

from . import noise as NZ


class ScriptError(Exception):
    pass


TOKEN = re.compile(r"""
 (?P<ws>\s+|//[^\n]*|/\*.*?\*/|\#[^\n]*)
|(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
|(?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
|(?P<attr>[fivpsu234]?@[A-Za-z_][A-Za-z0-9_]*)
|(?P<id>[A-Za-z_][A-Za-z0-9_]*)
|(?P<op>\+\+|--|\+=|-=|\*=|/=|%=|==|!=|<=|>=|&&|\|\||[-+*/%<>=!?:;,.(){}\[\]])
""", re.S | re.X)

TYPES = {"float", "int", "vector", "vector2", "vector4", "string", "matrix", "matrix3"}
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%="}
COMP = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3, "u": 0, "v": 1}
CONSTS = {"PI": "math.pi", "M_PI": "math.pi", "M_E": "math.e", "E": "math.e"}
MASKED = {"removepoint", "removeprim", "setpointgroup", "setprimgroup", "setpointattrib", "setprimattrib",
          "setdetailattrib", "setvertexattrib", "addpoint", "addprim", "addvertex", "printf", "print", "warning",
          "error"}
VECTOR_NAMES = {"P", "N", "Cd", "v", "up", "uv", "rest", "force", "accel", "scale", "center", "w", "dir", "tangentu",
                "tangentv", "bitangent"}
VECTOR4_NAMES = {"orient", "rot"}
STRING_NAMES = {"name", "path", "shop_materialpath", "instance", "class_name"}
INT_NAMES = {"id", "class", "copynum", "sourceprim", "iteration"}


def tokenize(src):
    out, pos, line = [], 0, 1
    while pos < len(src):
        m = TOKEN.match(src, pos)
        if not m:
            raise ScriptError(f"line {line}: unexpected character {src[pos]!r}")
        kind = m.lastgroup
        text = m.group()
        if kind != "ws":
            out.append((kind, text, line))
        line += text.count("\n")
        pos = m.end()
    out.append(("end", "", line))
    return out


# --------------------------------------------------------------------- translator
class Translator:
    def __init__(self, src):
        self.t = tokenize(src)
        self.i = 0
        self.lines = []
        self.ind = 1
        self.k = 0

    # tokens
    def peek(self, o=0):
        return self.t[min(self.i + o, len(self.t) - 1)]

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def at(self, text, o=0):
        k, v, _ = self.peek(o)
        return v == text and k in ("op", "id")

    def expect(self, text):
        k, v, ln = self.next()
        if v != text:
            raise ScriptError(f"line {ln}: expected '{text}' but found '{v or 'end of code'}'")

    def emit(self, s):
        self.lines.append("    " * self.ind + s)

    def uid(self):
        self.k += 1
        return self.k

    # program
    def program(self):
        while self.peek()[0] != "end":
            self.statement()
        return self.lines

    def statement(self):
        k, v, ln = self.peek()
        self.emit(f"R.line = {ln}")
        if v == "{" and k == "op":
            self.next()
            while not self.at("}"):
                if self.peek()[0] == "end":
                    raise ScriptError(f"line {ln}: missing '}}'")
                self.statement()
            self.next()
            return
        if v == ";" and k == "op":
            self.next()
            return
        if k == "id" and v == "if":
            return self.s_if()
        if k == "id" and v == "for":
            return self.s_for()
        if k == "id" and v == "foreach":
            return self.s_foreach()
        if k == "id" and v == "while":
            return self.s_while()
        if k == "id" and v in ("break", "continue", "return"):
            raise ScriptError(f"line {ln}: '{v}' is not supported in Aether wrangles (use if blocks instead)")
        self.simple()
        self.expect(";")

    def block(self):
        uid = self.uid()
        self.emit("if R.any(_M):")
        self.ind += 1
        self.emit("pass")
        self.statement()
        self.ind -= 1
        return uid

    def s_if(self):
        self.next()
        self.expect("(")
        c = self.expr()
        self.expect(")")
        k = self.uid()
        self.emit(f"_S{k} = _M")
        self.emit(f"_C{k} = R.cond({c})")
        self.emit(f"_M = R.mand(_S{k}, _C{k})")
        self.block()
        if self.at("else"):
            self.next()
            self.emit(f"_M = R.mand(_S{k}, ~_C{k})")
            self.block()
        self.emit(f"_M = _S{k}")

    def s_for(self):
        self.next()
        self.expect("(")
        if not self.at(";"):
            self.simple()
        self.expect(";")
        cond = "1" if self.at(";") else self.expr()
        self.expect(";")
        step_start = self.i
        depth = 0
        while not (self.at(")") and depth == 0):
            if self.at("("):
                depth += 1
            if self.at(")"):
                depth -= 1
            if self.peek()[0] == "end":
                raise ScriptError("for: missing ')'")
            self.next()
        step_end = self.i
        self.expect(")")
        k = self.uid()
        self.emit(f"_S{k} = _M")
        self.emit(f"for _I{k} in range(R.MAXLOOP):")
        self.ind += 1
        self.emit(f"_M = R.mand(_M, R.cond({cond}))")
        self.emit("if not R.any(_M):")
        self.emit("    break")
        self.statement()
        if step_end > step_start:
            body_end = self.i
            self.i = step_start
            self.simple()
            self.i = body_end
        self.ind -= 1
        self.emit(f"_M = _S{k}")

    def s_while(self):
        self.next()
        self.expect("(")
        cond = self.expr()
        self.expect(")")
        k = self.uid()
        self.emit(f"_S{k} = _M")
        self.emit(f"for _I{k} in range(R.MAXLOOP):")
        self.ind += 1
        self.emit(f"_M = R.mand(_M, R.cond({cond}))")
        self.emit("if not R.any(_M):")
        self.emit("    break")
        self.statement()
        self.ind -= 1
        self.emit(f"_M = _S{k}")

    def s_foreach(self):
        self.next()
        self.expect("(")
        if self.peek()[1] in TYPES:
            self.next()
        name = self.next()[1]
        self.expect(";")
        arr = self.expr()
        self.expect(")")
        k = self.uid()
        self.emit(f"_A{k} = {arr}")
        self.emit(f"_S{k} = _M")
        self.emit(f"for _I{k} in range(R.arrwidth(_A{k})):")
        self.ind += 1
        self.emit(f"V[{name!r}] = R.col(_A{k}, _I{k})")
        self.emit(f"_M = R.mand(_S{k}, R.valid(_A{k}, _I{k}))")
        self.block()
        self.ind -= 1
        self.emit(f"_M = _S{k}")

    # simple statements: declarations, assignments, ++/--, calls
    def simple(self):
        k, v, ln = self.peek()
        if k == "id" and v in TYPES and self.peek(1)[0] == "id":
            self.next()
            while True:
                name = self.next()[1]
                if self.at("["):
                    self.next()
                    self.expect("]")
                val = "None"
                if self.at("="):
                    self.next()
                    val = self.expr()
                    val = self._vector_call(val, v in ("vector", "vector4"))
                self.emit(f"V[{name!r}] = R.decl({v!r}, {val}, _M, V.get({name!r}))")
                if self.at(","):
                    self.next()
                    continue
                break
            return
        if self.at("++") or self.at("--"):
            op = self.next()[1]
            lv = self.lvalue()
            self.store(lv, f"R.bin({op[0]!r}, {self.read(lv)}, 1)")
            return
        save = self.i
        lv = None
        try:
            lv = self.lvalue()
        except ScriptError:
            lv = None
        if lv is not None and (self.peek()[1] in ASSIGN or self.at("++") or self.at("--")) and self.peek()[0] == "op":
            op = self.next()[1]
            if op in ("++", "--"):
                self.store(lv, f"R.bin({op[0]!r}, {self.read(lv)}, 1)")
                return
            rhs = self.expr()
            rhs = self._vector_call(rhs, self._is_vector(lv))
            if op != "=":
                rhs = f"R.bin({op[0]!r}, {self.read(lv)}, {rhs})"
            self.store(lv, rhs)
            return
        self.i = save
        self.emit(self.expr())

    @staticmethod
    def _is_vector(lv):
        kind, name, prefix, comp = lv
        if comp is not None:
            return False
        if kind == "attr":
            return prefix in ("v", "p", "3", "4") or (not prefix and (name in VECTOR_NAMES or name in VECTOR4_NAMES))
        return False

    @staticmethod
    def _vector_call(code, is_vec):
        """`@Cd = rand(@ptnum)` picks the vector overload in Aether Script; mirror that for the common generators."""
        if not is_vec:
            return code
        m = re.match(r"R\.fn\('(rand|random|noise|snoise|onoise|anoise|curlnoise)', ", code)
        if m and _balanced_end(code, len("R.fn")) == len(code) - 1:
            return code.replace(f"R.fn('{m.group(1)}'", f"R.fn('v{m.group(1)}'", 1)
        return code

    def lvalue(self):
        k, v, ln = self.next()
        if k == "attr":
            prefix, name = v.split("@", 1)
            base = ("attr", name, prefix)
        elif k == "id" and v not in TYPES and not self.at("("):
            base = ("var", v, "")
        else:
            raise ScriptError(f"line {ln}: cannot assign to '{v}'")
        comp = None
        if self.at(".") and self.peek(1)[0] == "id" and self.peek(1)[1] in COMP:
            self.next()
            comp = str(COMP[self.next()[1]])
        elif self.at("["):
            self.next()
            comp = self.expr()
            self.expect("]")
        return base + (comp,)

    def read(self, lv):
        kind, name, prefix, comp = lv
        base = f"R.get({name!r}, {prefix!r})" if kind == "attr" else f"R.var(V, {name!r})"
        return base if comp is None else f"R.comp({base}, {comp})"

    def store(self, lv, val):
        kind, name, prefix, comp = lv
        if kind == "attr":
            if comp is not None:
                val = f"R.setcomp(R.get({name!r}, {prefix!r}), {comp}, {val})"
            self.emit(f"R.set({name!r}, {prefix!r}, {val}, _M)")
        else:
            if comp is not None:
                val = f"R.setcomp(R.var(V, {name!r}), {comp}, {val})"
            self.emit(f"V[{name!r}] = R.merge(_M, V.get({name!r}), {val})")

    # expressions (return Python source)
    def expr(self):
        c = self.e_or()
        if self.at("?"):
            self.next()
            a = self.expr()
            self.expect(":")
            b = self.expr()
            return f"R.where({c}, {a}, {b})"
        return c

    def e_or(self):
        a = self.e_and()
        while self.at("||"):
            self.next()
            a = f"R.lor({a}, {self.e_and()})"
        return a

    def e_and(self):
        a = self.e_eq()
        while self.at("&&"):
            self.next()
            a = f"R.land({a}, {self.e_eq()})"
        return a

    def e_eq(self):
        a = self.e_rel()
        while self.peek()[1] in ("==", "!=") and self.peek()[0] == "op":
            op = self.next()[1]
            a = f"R.bin({op!r}, {a}, {self.e_rel()})"
        return a

    def e_rel(self):
        a = self.e_add()
        while self.peek()[1] in ("<", ">", "<=", ">=") and self.peek()[0] == "op":
            op = self.next()[1]
            a = f"R.bin({op!r}, {a}, {self.e_add()})"
        return a

    def e_add(self):
        a = self.e_mul()
        while self.peek()[1] in ("+", "-") and self.peek()[0] == "op":
            op = self.next()[1]
            a = f"R.bin({op!r}, {a}, {self.e_mul()})"
        return a

    def e_mul(self):
        a = self.e_unary()
        while self.peek()[1] in ("*", "/", "%") and self.peek()[0] == "op":
            op = self.next()[1]
            a = f"R.bin({op!r}, {a}, {self.e_unary()})"
        return a

    def e_unary(self):
        if self.at("-"):
            self.next()
            return f"R.neg({self.e_unary()})"
        if self.at("+"):
            self.next()
            return self.e_unary()
        if self.at("!"):
            self.next()
            return f"R.lnot({self.e_unary()})"
        if self.at("(") and self.peek(1)[1] in TYPES and self.peek(2)[1] == ")":
            self.next()
            typ = self.next()[1]
            self.next()
            return f"R.cast({typ!r}, {self.e_unary()})"
        return self.e_post()

    def e_post(self):
        a = self.primary()
        while True:
            if self.at(".") and self.peek(1)[0] == "id":
                self.next()
                sw = self.next()[1]
                if len(sw) == 1 and sw in COMP:
                    a = f"R.comp({a}, {COMP[sw]})"
                elif all(c in COMP for c in sw):
                    a = f"R.swiz({a}, {[COMP[c] for c in sw]})"
                else:
                    raise ScriptError(f"unknown component '.{sw}'")
            elif self.at("["):
                self.next()
                idx = self.expr()
                self.expect("]")
                a = f"R.index({a}, {idx})"
            else:
                return a

    def primary(self):
        k, v, ln = self.next()
        if k == "num":
            return v if re.fullmatch(r"\d+", v) else repr(float(v))
        if k == "str":
            return repr(bytes(v[1:-1], "utf-8").decode("unicode_escape"))
        if k == "attr":
            prefix, name = v.split("@", 1)
            return f"R.get({name!r}, {prefix!r})"
        if k == "op" and v == "(":
            e = self.expr()
            self.expect(")")
            return e
        if k == "op" and v == "{":
            items = []
            while not self.at("}"):
                items.append(self.expr())
                if self.at(","):
                    self.next()
            self.next()
            return f"R.vec([{', '.join(items)}])"
        if k == "id":
            if self.at("("):
                self.next()
                args = []
                while not self.at(")"):
                    if self.peek()[0] == "end":
                        raise ScriptError(f"line {ln}: missing ')' after {v}(")
                    args.append(self.expr())
                    if self.at(","):
                        self.next()
                self.next()
                if v in TYPES:
                    return f"R.cast({v!r}, {', '.join(args)})" if len(args) == 1 else f"R.vec([{', '.join(args)}])"
                if v in MASKED:
                    return f"R.fnm({v!r}, _M{''.join(', ' + a for a in args)})"
                return f"R.fn({v!r}{''.join(', ' + a for a in args)})"
            if v in CONSTS:
                return CONSTS[v]
            return f"R.var(V, {v!r})"
        raise ScriptError(f"line {ln}: unexpected '{v or 'end of code'}'")


def _balanced_end(code, start):
    depth = 0
    q = None
    for i in range(start, len(code)):
        ch = code[i]
        if q:
            if ch == q and code[i - 1] != "\\":
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0:
                return i
    return -1


_CACHE = {}


def compile_snippet(src):
    fn = _CACHE.get(("s", src))
    if fn is None:
        lines = Translator(src).program()
        code = "def _ax(R, V, _M):\n    pass\n" + "\n".join(lines) + "\n"
        ns = {"math": math, "np": np}
        exec(compile(code, "<ax_script>", "exec"), ns)
        fn = ns["_ax"]
        if len(_CACHE) > 500:
            _CACHE.clear()
        _CACHE[("s", src)] = fn
    return fn


def compile_expr(src):
    fn = _CACHE.get(("e", src))
    if fn is None:
        tr = Translator(src)
        e = tr.expr()
        if tr.peek()[0] != "end":
            raise ScriptError(f"unexpected '{tr.peek()[1]}' in expression")
        code = f"def _ax(R, V, _M):\n    return R.cond({e})\n"
        ns = {"math": math, "np": np}
        exec(compile(code, "<ax_script>", "exec"), ns)
        fn = ns["_ax"]
        _CACHE[("e", src)] = fn
    return fn


# --------------------------------------------------------------------- arrays (nearpoints / pcfind results)
class VArr:
    """Per-element variable-length int arrays, padded with -1."""
    __slots__ = ("data",)

    def __init__(self, data):
        self.data = np.asarray(data, np.int64)


def _arr(x):
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    return x


def _num(x):
    if isinstance(x, np.ndarray) and x.dtype == bool:
        return x.astype(np.int64)
    return x


def _align(a, b):
    a, b = _num(_arr(a)), _num(_arr(b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.ndim == 1 and b.ndim == 2:
            a = a[:, None]
        elif a.ndim == 2 and b.ndim == 1:
            b = b[:, None]
    return a, b


def _is_int(x):
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return True
    return isinstance(x, np.ndarray) and x.dtype.kind in "iu"


def _vlen(v):
    v = np.asarray(v, np.float64)
    return np.linalg.norm(v, axis=-1) if v.ndim >= 1 and v.shape[-1] in (2, 3, 4) and v.ndim == 2 else np.abs(v)


def _normalize(v):
    v = np.asarray(v, np.float64)
    L = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(L, 1e-12)


# --------------------------------------------------------------------- runtime
class Runtime:
    MAXLOOP = 100000

    def __init__(self, geo, cls, inputs, node=None, ctx=None):
        self.g = geo
        self.cls = cls
        self.n = geo.count(cls) if cls != "detail" else 1
        self.inputs = inputs
        self.node, self.ctx = node, ctx
        self.A = {}
        self.written = []
        self.line = 0
        self.warnings = []
        self.missing = []
        self.rm_pts = None
        self.rm_prims = None
        self.rm_prim_pts = None
        self.scatter = []
        self.new_P = []
        self.n_new_pts = 0
        self.new_prims = 0
        self.new_prim_closed = []
        self.new_verts = []
        self._trees = {}
        self.frame = ctx.frame if ctx else 1.0
        self.fps = ctx.fps if ctx else 24.0

    # ---------------------------------------------------- control flow
    def cond(self, c):
        c = np.asarray(_arr(c))
        if c.dtype == object:
            c = np.vectorize(bool)(c)
        if c.ndim == 2:
            c = np.any(c != 0, axis=1)
        c = c != 0
        return np.broadcast_to(c, (self.n,)).copy()

    def mand(self, s, c):
        c = np.broadcast_to(np.asarray(c, bool), (self.n,))
        return c.copy() if s is None else (s & c)

    def any(self, m):
        return self.n > 0 if m is None else bool(np.any(m))

    # ---------------------------------------------------- operators
    def bin(self, op, a, b):
        if op in ("==", "!="):
            if (isinstance(a, str) or (isinstance(a, np.ndarray) and a.dtype == object)) or \
               (isinstance(b, str) or (isinstance(b, np.ndarray) and b.dtype == object)):
                r = np.asarray(a == b) if not isinstance(a, str) else np.asarray(b == a)
                return r if op == "==" else ~r
        if op == "+" and (isinstance(a, str) or isinstance(b, str) or
                          (isinstance(a, np.ndarray) and a.dtype == object)):
            return np.char.add(np.asarray(a, str), np.asarray(b, str)).astype(object) \
                if not (isinstance(a, str) and isinstance(b, str)) else a + b
        ints = _is_int(a) and _is_int(b)
        a, b = _align(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                if ints:
                    return np.trunc(np.asarray(a, np.float64) / np.where(np.asarray(b) == 0, 1, b)).astype(np.int64)
                r = np.asarray(a, np.float64) / b
                return np.where(np.isfinite(r), r, 0.0) if isinstance(r, np.ndarray) else (r if math.isfinite(r) else 0.0)
            if op == "%":
                return np.fmod(a, np.where(np.asarray(b) == 0, 1, b))
            if op == "<":
                return np.asarray(a < b)
            if op == ">":
                return np.asarray(a > b)
            if op == "<=":
                return np.asarray(a <= b)
            if op == ">=":
                return np.asarray(a >= b)
            if op == "==":
                r = np.asarray(a == b)
                return np.all(r, axis=-1) if r.ndim == 2 else r
            if op == "!=":
                r = np.asarray(a != b)
                return np.any(r, axis=-1) if r.ndim == 2 else r
        raise ScriptError(f"operator {op}")

    def neg(self, x):
        return -_num(_arr(x))

    def lnot(self, x):
        return ~self.cond(x)

    def land(self, a, b):
        return self.cond(a) & self.cond(b)

    def lor(self, a, b):
        return self.cond(a) | self.cond(b)

    def where(self, c, a, b):
        c = self.cond(c)
        a, b = _align(a, b)
        A, B = np.asarray(a), np.asarray(b)
        cc = c[:, None] if (A.ndim == 2 or B.ndim == 2) else c
        return np.where(cc, A, B)

    def comp(self, x, i):
        if isinstance(x, VArr):
            return self.index(x, i)
        x = np.asarray(x)
        if x.ndim == 2:
            if isinstance(i, (int, np.integer)):
                return x[:, int(i)] if int(i) < x.shape[1] else np.zeros(len(x))
            idx = np.broadcast_to(np.asarray(i, np.int64), (len(x),))
            return x[np.arange(len(x)), np.clip(idx, 0, x.shape[1] - 1)]
        return x

    def swiz(self, x, idx):
        x = np.asarray(x)
        if x.ndim != 2:
            x = np.broadcast_to(np.atleast_1d(x)[:, None], (np.atleast_1d(x).shape[0], 4))
        return x[:, [min(i, x.shape[1] - 1) for i in idx]]

    def setcomp(self, x, i, v):
        x = np.asarray(x, np.float64)
        if x.ndim != 2:
            raise ScriptError("component assignment needs a vector")
        out = np.array(np.broadcast_to(x, (max(len(x), self._len(v)), x.shape[1])), np.float64)
        v = np.broadcast_to(np.asarray(_num(_arr(v)), np.float64), (len(out),))
        out[:, int(i)] = v
        return out

    @staticmethod
    def _len(v):
        return len(v) if isinstance(v, np.ndarray) and v.ndim >= 1 else 1

    def index(self, x, i):
        if isinstance(x, VArr):
            d = x.data
            idx = np.broadcast_to(np.asarray(_num(_arr(i)), np.int64), (len(d),))
            ok = (idx >= 0) & (idx < d.shape[1])
            out = np.full(len(d), -1, np.int64)
            out[ok] = d[np.arange(len(d))[ok], idx[ok]]
            return out
        return self.comp(x, i)

    def vec(self, items):
        items = [_num(_arr(v)) for v in items]
        if all(isinstance(v, (int, float, np.integer, np.floating)) for v in items):
            return np.array([items], np.float64)
        arrs = [np.asarray(v, np.float64) for v in items]
        arrs = [a[:, 0] if a.ndim == 2 else a for a in arrs]
        arrs = np.broadcast_arrays(*[np.atleast_1d(a) for a in arrs])
        return np.stack(arrs, axis=1)

    def cast(self, typ, x):
        x = _num(_arr(x))
        if typ == "int":
            return np.trunc(np.asarray(x, np.float64)).astype(np.int64) if isinstance(x, np.ndarray) else int(x)
        if typ == "float":
            if isinstance(x, np.ndarray):
                return (x[:, 0] if x.ndim == 2 else x).astype(np.float64)
            return float(x)
        if typ in ("vector", "vector4", "vector2"):
            k = {"vector": 3, "vector4": 4, "vector2": 2}[typ]
            return self._to_shape(x, k)
        if typ == "string":
            if isinstance(x, np.ndarray):
                return np.array([str(v) for v in x.reshape(len(x), -1)[:, 0]], object)
            return str(x)
        return x

    def _to_shape(self, x, k):
        a = np.asarray(x, np.float64)
        if a.ndim == 0:
            return np.full((1, k), float(a))
        if a.ndim == 1:
            return np.repeat(a[:, None], k, axis=1)
        if a.shape[1] == k:
            return a
        if a.shape[1] > k:
            return a[:, :k]
        pad = np.zeros((len(a), k - a.shape[1]))
        return np.concatenate([a, pad], axis=1)

    # ---------------------------------------------------- variables
    def var(self, V, name):
        if name in V:
            return V[name]
        raise ScriptError(f"line {self.line}: unknown variable '{name}'")

    def decl(self, typ, val, M, old):
        k = {"float": 0, "int": 0, "vector": 3, "vector4": 4, "vector2": 2, "string": -1, "matrix": 16,
             "matrix3": 9}[typ]
        if val is None:
            if typ == "string":
                val = np.full(self.n, "", object)
            elif k:
                val = np.zeros((self.n, k))
                if typ.startswith("matrix"):
                    d = 4 if typ == "matrix" else 3
                    val[:, ::d + 1] = 1.0
            else:
                val = np.zeros(self.n, np.int64 if typ == "int" else np.float64)
        elif isinstance(val, VArr):
            return val
        elif typ == "int":
            val = self.cast("int", val)
        elif typ == "float":
            val = self.cast("float", val)
        elif typ in ("vector", "vector4", "vector2"):
            val = self.cast(typ, val)
        elif typ == "string":
            val = val if isinstance(val, np.ndarray) else np.full(self.n, val, object)
        like = None
        if isinstance(val, VArr):
            return val
        if typ == "string":
            like = np.full(self.n, "", object)
        elif k and not typ.startswith("matrix"):
            like = np.zeros((self.n, k))
        else:
            like = np.zeros(self.n, np.int64 if typ == "int" else np.float64)
        v = self._shape_like(val, like)
        if old is not None and M is not None:
            return self.merge(M, old, v)
        return v

    def merge(self, M, old, new):
        if isinstance(new, VArr):
            return new
        if old is None:
            if isinstance(new, np.ndarray) and new.ndim >= 1 and len(new) == self.n:
                return new
            if isinstance(new, str):
                return np.full(self.n, new, object)
            a = np.asarray(_num(_arr(new)))
            if a.ndim == 2:
                return np.array(np.broadcast_to(a, (self.n, a.shape[1])))
            return np.array(np.broadcast_to(a, (self.n,)))
        new = self._shape_like(new, np.asarray(old))
        if M is None:
            return new
        o = np.asarray(old)
        if o.dtype.kind in "iu" and new.dtype.kind == "f":
            o = o.astype(np.float64)
        m = M[:, None] if o.ndim == 2 else M
        return np.where(m, new, o)

    def _shape_like(self, v, like):
        if isinstance(v, str):
            return np.full(like.shape[:1] or (self.n,), v, object)
        v = np.asarray(_num(_arr(v)))
        n = like.shape[0] if like.ndim else self.n
        if like.dtype == object:
            if v.dtype != object:
                v = np.array([str(x) for x in np.atleast_1d(v).reshape(-1)], object)
            return np.array(np.broadcast_to(v, (n,)), object)
        if like.ndim == 2:
            k = like.shape[1]
            if v.ndim == 0:
                return np.full((n, k), v, np.float64)
            if v.ndim == 1:
                return np.array(np.broadcast_to(v[:, None], (n, k)), np.float64)
            if v.shape[1] != k:
                v = self._to_shape(v, k)
            return np.array(np.broadcast_to(v, (n, k)), np.float64)
        if v.ndim == 2:
            v = v[:, 0]
        out = np.array(np.broadcast_to(v, (n,)))
        if like.dtype.kind in "iu" and out.dtype.kind == "f":
            out = np.trunc(out).astype(like.dtype)
        return out

    # ---------------------------------------------------- attributes
    SPECIAL = {"ptnum", "primnum", "vtxnum", "elemnum", "numpt", "numprim", "numvtx", "numelem", "Frame", "Time",
               "TimeInc", "FPS"}

    def _special(self, name):
        g, n, c = self.g, self.n, self.cls
        if name == "elemnum":
            return np.arange(n)
        if name == "numelem":
            return n
        if name == "ptnum":
            return np.arange(n) if c == "point" else (g.verts.copy() if c == "vertex" else np.zeros(n, np.int64))
        if name == "primnum":
            return np.arange(n) if c == "prim" else (g.vert_prim() if c == "vertex" else np.zeros(n, np.int64))
        if name == "vtxnum":
            return np.arange(n) if c == "vertex" else np.zeros(n, np.int64)
        if name == "numpt":
            return g.npoints
        if name == "numprim":
            return g.nprims
        if name == "numvtx":
            return g.nverts
        if name == "Frame":
            return float(self.frame)
        if name == "Time":
            return float(self.frame) / self.fps
        if name == "TimeInc":
            return 1.0 / self.fps
        if name == "FPS":
            return self.fps
        return 0

    def _default(self, name, prefix):
        n = self.n
        if prefix == "s" or (not prefix and name in STRING_NAMES):
            return np.full(n, "", object)
        if prefix in ("v", "3") or (not prefix and name in VECTOR_NAMES):
            return np.zeros((n, 3))
        if prefix in ("p", "4") or (not prefix and name in VECTOR4_NAMES):
            return np.zeros((n, 4))
        if prefix in ("u", "2"):
            return np.zeros((n, 2))
        if prefix == "i" or (not prefix and name in INT_NAMES):
            return np.zeros(n, np.int64)
        return np.zeros(n)

    def _from_class(self, g, src, arr):
        """Promote an attribute array of class src onto this run class."""
        c = self.cls
        if src == c:
            return arr
        if src == "detail":
            a = np.asarray(arr)
            if a.dtype == object:
                return np.full(self.n, a.reshape(-1)[0] if a.size else "", object)
            a = a.reshape(1, -1) if a.ndim >= 1 and a.size > 1 else a.reshape(1)
            return np.array(np.broadcast_to(a, (self.n,) + a.shape[1:]))
        if c == "detail":
            a = np.asarray(arr)
            return a[:1] if len(a) else self._default("", "")[:1]
        vp = g.vert_prim()
        if src == "point" and c == "vertex":
            return arr[g.verts]
        if src == "prim" and c == "vertex":
            return arr[vp]
        if arr.dtype == object:
            if src == "point" and c == "prim":
                return arr[g.verts[g.starts[:-1]]] if g.nprims else np.zeros(0, object)
            if src == "prim" and c == "point":
                out = np.full(g.npoints, "", object)
                out[g.verts] = arr[vp]
                return out
            return np.full(self.n, "", object)
        a = np.asarray(arr, np.float64)
        if src == "point" and c == "prim":
            per_v, idx, cnt = a[g.verts], vp, g.sizes()
            n = g.nprims
        elif src == "vertex" and c == "prim":
            per_v, idx, cnt = a, vp, g.sizes()
            n = g.nprims
        elif src in ("prim", "vertex") and c == "point":
            per_v = a[vp] if src == "prim" else a
            idx = g.verts
            cnt = np.bincount(g.verts, minlength=g.npoints)
            n = g.npoints
        else:
            return a
        out = np.zeros((n,) + a.shape[1:])
        np.add.at(out, idx, per_v)
        cnt = np.maximum(cnt, 1)
        return out / (cnt.reshape((-1,) + (1,) * (out.ndim - 1)))

    def _load(self, g, name, prefix):
        c = self.cls
        if name == "P":
            if c == "point":
                return g.P.astype(np.float64)
            return self._from_class(g, "point", g.P.astype(np.float64))
        if name.startswith("group_"):
            gname = name[6:]
            if c == "point":
                return g.pgroups.get(gname, np.zeros(g.npoints, bool)).astype(np.int64)
            if c == "prim":
                return g.rgroups.get(gname, np.zeros(g.nprims, bool)).astype(np.int64)
            return np.zeros(self.n, np.int64)
        for src in (c, "point", "vertex", "prim", "detail"):
            d = g.attrs(src)
            if name in d:
                a = d[name]
                a = a if a.dtype == object else (a.astype(np.float64) if a.dtype.kind == "f" else
                                                 a.astype(np.int64) if a.dtype.kind in "iub" else a)
                out = self._from_class(g, src, a)
                if prefix in ("v", "3") and np.ndim(out) == 1:
                    out = np.repeat(np.asarray(out, np.float64)[:, None], 3, 1)
                return out
        return None

    def get(self, name, prefix=""):
        if name in self.A:
            return self.A[name]
        if name in self.SPECIAL:
            return self._special(name)
        m = re.match(r"opinput(\d)_(\w+)", name)
        if m:
            i, nm = int(m.group(1)), m.group(2)
            g = self.inputs[i] if i < len(self.inputs) and self.inputs[i] is not None else None
            if g is None:
                return self._default(nm, prefix)
            v = self._load(g, nm, prefix) if g.count(self.cls if self.cls != "detail" else "detail") else None
            if v is None:
                return self._default(nm, prefix)
            v = np.asarray(v)
            if len(v) != self.n:
                idx = np.clip(np.arange(self.n), 0, max(len(v) - 1, 0))
                v = v[idx] if len(v) else self._default(nm, prefix)
            return v
        v = self._load(self.g, name, prefix)
        if v is None:
            v = self._default(name, prefix)
        self.A[name] = v
        return v

    def set(self, name, prefix, value, M):
        if name in self.SPECIAL or name.startswith("opinput"):
            raise ScriptError(f"line {self.line}: @{name} is read-only")
        exists = name in self.A or self._load(self.g, name, prefix) is not None
        old = self.get(name, prefix)
        if not exists and not prefix and not name.startswith("group_"):
            v = np.asarray(_num(_arr(value))) if not isinstance(value, str) else None
            if v is not None and v.ndim == 2 and np.ndim(old) == 1:
                old = np.zeros((self.n, v.shape[1]))
            elif isinstance(value, str) or (v is not None and v.dtype == object):
                old = np.full(self.n, "", object)
        new = self.merge(M, old, value)
        if name.startswith("group_"):
            new = (np.asarray(new) != 0).astype(np.int64)
        self.A[name] = new
        if name not in self.written:
            self.written.append(name)

    # ---------------------------------------------------- functions with side effects
    def fnm(self, name, M, *a):
        m = np.ones(self.n, bool) if M is None else M
        if name in ("printf", "print"):
            if len(self.warnings) < 6 and m.any():
                first = int(np.argmax(m))
                vals = [(np.asarray(x)[first] if isinstance(x, np.ndarray) and np.ndim(x) and len(x) == self.n
                         else x) for x in a[1:]]
                fmt = str(a[0]) if a else ""
                try:
                    self.warnings.append(_cformat(fmt, vals).strip())
                except Exception:
                    self.warnings.append(fmt.strip())
            return 0
        if name == "warning":
            if m.any():
                self.warnings.append(str(a[0]) if a else "warning")
            return 0
        if name == "error":
            if m.any():
                raise ScriptError(str(a[0]) if a else "error()")
            return 0
        if name == "removepoint":
            pts = np.broadcast_to(np.asarray(_num(_arr(a[1])), np.int64), (self.n,))[m]
            if self.rm_pts is None:
                self.rm_pts = np.zeros(self.g.npoints, bool)
            pts = pts[(pts >= 0) & (pts < self.g.npoints)]
            self.rm_pts[pts] = True
            return 0
        if name == "removeprim":
            prs = np.broadcast_to(np.asarray(_num(_arr(a[1])), np.int64), (self.n,))[m]
            if self.rm_prims is None:
                self.rm_prims = np.zeros(self.g.nprims, bool)
                self.rm_prim_pts = np.zeros(self.g.nprims, bool)
            prs = prs[(prs >= 0) & (prs < self.g.nprims)]
            self.rm_prims[prs] = True
            if len(a) > 2 and a[2]:
                self.rm_prim_pts[prs] = True
            return 0
        if name in ("setpointgroup", "setprimgroup"):
            gname = str(a[1])
            idx = np.broadcast_to(np.asarray(_num(_arr(a[2])), np.int64), (self.n,))[m]
            val = np.broadcast_to(np.asarray(_num(_arr(a[3] if len(a) > 3 else 1))), (self.n,))[m]
            self.scatter.append(("pgroup" if name == "setpointgroup" else "rgroup", gname, idx, val != 0, "set"))
            return 0
        if name in ("setpointattrib", "setprimattrib", "setvertexattrib"):
            cls = {"setpointattrib": "point", "setprimattrib": "prim", "setvertexattrib": "vertex"}[name]
            aname = str(a[1])
            idx = np.broadcast_to(np.asarray(_num(_arr(a[2])), np.int64), (self.n,))[m]
            val = a[3]
            mode = str(a[4]) if len(a) > 4 else "set"
            v = np.asarray(_num(_arr(val))) if not isinstance(val, str) else np.full(self.n, val, object)
            if v.ndim == 0 or len(v) != self.n:
                v = np.broadcast_to(v.reshape((1,) + v.shape[1:]) if v.ndim else v, (self.n,) + v.shape[1:])
            self.scatter.append((cls, aname, idx, np.asarray(v)[m], mode))
            return 0
        if name == "setdetailattrib":
            aname, val = str(a[1]), a[2]
            mode = str(a[3]) if len(a) > 3 else "set"
            v = np.asarray(_num(_arr(val))) if not isinstance(val, str) else np.full(self.n, val, object)
            if v.ndim == 0:
                v = np.broadcast_to(v, (self.n,))
            elif v.ndim == 2 and len(v) == 1:
                v = np.broadcast_to(v, (self.n, v.shape[1]))
            self.scatter.append(("detail", aname, None, np.asarray(v)[m], mode))
            return 0
        if name == "addpoint":
            src = a[1]
            sv = np.asarray(_num(_arr(src)))
            k = int(m.sum())
            ids = np.full(self.n, -1, np.int64)
            if k == 0:
                return ids
            if sv.ndim == 2 and sv.shape[1] >= 3:
                P = np.broadcast_to(sv[:, :3], (self.n, 3))[m]
            else:
                pt = np.broadcast_to(sv.astype(np.int64), (self.n,))[m]
                P = self.g.P[np.clip(pt, 0, max(self.g.npoints - 1, 0))].astype(np.float64)
            base = self.g.npoints + self.n_new_pts
            ids[m] = base + np.arange(k)
            self.new_P.append(P)
            self.n_new_pts += k
            return ids
        if name == "addprim":
            typ = str(a[1]) if len(a) > 1 else "poly"
            closed = typ != "polyline"
            k = int(m.sum())
            ids = np.full(self.n, -1, np.int64)
            if k == 0:
                return ids
            base = self.g.nprims + self.new_prims
            ids[m] = base + np.arange(k)
            self.new_prims += k
            self.new_prim_closed.append(np.full(k, closed))
            for p in a[2:]:
                pts = np.broadcast_to(np.asarray(_num(_arr(p)), np.int64), (self.n,))[m]
                self.new_verts.append((ids[m], pts))
            return ids
        if name == "addvertex":
            prs = np.broadcast_to(np.asarray(_num(_arr(a[1])), np.int64), (self.n,))[m]
            pts = np.broadcast_to(np.asarray(_num(_arr(a[2])), np.int64), (self.n,))[m]
            self.new_verts.append((prs, pts))
            return prs
        raise ScriptError(f"unknown function {name}()")

    # ---------------------------------------------------- pure functions
    def _input(self, i):
        i = int(np.asarray(i).reshape(-1)[0]) if not isinstance(i, str) else 0
        if i < len(self.inputs) and self.inputs[i] is not None:
            return self.inputs[i]
        from .geo import Geo
        return Geo()

    def _kd(self, i):
        key = ("kd", i)
        if key not in self._trees:
            from mathutils.kdtree import KDTree
            g = self._input(i)
            kd = KDTree(max(g.npoints, 1))
            for j, p in enumerate(g.P):
                kd.insert(p, j)
            kd.balance()
            self._trees[key] = kd
        return self._trees[key]

    def _bvh(self, i):
        key = ("bvh", i)
        if key not in self._trees:
            from mathutils.bvhtree import BVHTree
            from .geo import triangles
            g = self._input(i)
            tp, _, tprim = triangles(g)
            self._trees[key] = (BVHTree.FromPolygons(g.P.tolist(), tp.tolist(), all_triangles=True)
                                if len(tp) else None, tprim)
        return self._trees[key]

    def _pos(self, v):
        v = np.asarray(_num(_arr(v)), np.float64)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        return np.broadcast_to(v[:, :3], (self.n, 3)) if len(v) in (1, self.n) else v[:, :3]

    def fn(self, name, *a):
        f = FUNCS.get(name)
        if f is not None:
            return f(*[_num(_arr(x)) for x in a])
        g = getattr(self, "f_" + name, None)
        if g is None:
            raise ScriptError(f"line {self.line}: unknown function {name}()")
        return g(*a)

    def f_ch(self, path, *_):
        return self._channel(path)

    f_chf = f_ch
    f_chi = lambda self, p: int(self._channel(p))
    f_chs = lambda self, p: str(self._channel(p))

    def f_chv(self, path):
        v = self._channel(path)
        return np.array([list(v)], np.float64) if isinstance(v, (tuple, list)) else np.array([[v, v, v]], np.float64)

    def f_chramp(self, name, u, *_):
        from .params import eval_ramp
        name = str(name)
        node = self.node
        r = next((x for x in getattr(node, "ramps", ()) if x.name == name), None) if node is not None else None
        if r is None and node is not None and "/" in name:
            from . import cook
            rn, rprop = cook.resolve_parm(node, name)
            if rn is not None:
                r = next((x for x in getattr(rn, "ramps", ()) if x.name == rprop), None)
        if r is None and name not in self.missing:
            self.missing.append(f"ramp:{name}")
        uu = _f(u)
        if uu.ndim == 2:
            uu = uu[:, 0]
        return eval_ramp(r, uu)

    def _channel(self, path):
        path = str(path)
        node = self.node
        if node is not None:
            for sp in getattr(node, "spares", ()):
                if sp.name == path:
                    return sp.value()
            if "/" in path or (path in node.bl_rna.properties and path not in ("name", "label")):
                from . import cook
                n, prop = cook.resolve_parm(node, path)
                if n is not None:
                    return n.parm_value(prop, self.ctx)
        if path not in self.missing:
            self.missing.append(path)
        return 0.0

    def f_point(self, i, name, pt, *_):
        g = self._input(i)
        pt = np.asarray(_num(_arr(pt)), np.int64)
        if not g.npoints:
            return np.zeros(np.shape(pt))
        pt = np.clip(pt, 0, g.npoints - 1)
        name = str(name)
        if name == "P":
            return g.P[pt].astype(np.float64).reshape(np.shape(pt) + (3,))
        a = g.point.get(name)
        if a is None:
            return np.zeros(np.shape(pt))
        return a[pt] if a.dtype == object else a[pt].astype(np.float64)

    def f_prim(self, i, name, pr, *_):
        g = self._input(i)
        pr = np.asarray(_num(_arr(pr)), np.int64)
        if not g.nprims:
            return np.zeros(np.shape(pr))
        pr = np.clip(pr, 0, g.nprims - 1)
        name = str(name)
        a = g.prim.get(name)
        if a is None:
            if name == "P":
                return g.prim_centers()[pr].astype(np.float64)
            return np.zeros(np.shape(pr))
        return a[pr] if a.dtype == object else a[pr].astype(np.float64)

    def f_detail(self, i, name, *_):
        a = self._input(i).detail.get(str(name))
        if a is None:
            return 0.0
        a = np.asarray(a)
        if a.dtype == object:
            return str(a.reshape(-1)[0]) if a.size else ""
        return float(a) if a.size == 1 else a.reshape(1, -1).astype(np.float64)

    def f_npoints(self, i):
        return self._input(i).npoints

    def f_nprims(self, i):
        return self._input(i).nprims

    def f_nvertices(self, i):
        return self._input(i).nverts

    def f_primpoints(self, i, pr):
        g = self._input(i)
        pr = np.broadcast_to(np.asarray(_num(_arr(pr)), np.int64), (self.n,))
        sizes = g.sizes()
        w = int(sizes.max()) if len(sizes) else 0
        out = np.full((self.n, max(w, 1)), -1, np.int64)
        ok = (pr >= 0) & (pr < g.nprims)
        for j in range(w):
            has = ok.copy()
            has[ok] = sizes[pr[ok]] > j
            out[has, j] = g.verts[g.starts[pr[has]] + j]
        return VArr(out)

    def f_neighbours(self, i, pt):
        g = self._input(i)
        e = g.edges()
        pt = np.broadcast_to(np.asarray(_num(_arr(pt)), np.int64), (self.n,))
        if not len(e):
            return VArr(np.full((self.n, 1), -1))
        a = np.concatenate([e[:, 0], e[:, 1]])
        b = np.concatenate([e[:, 1], e[:, 0]])
        order = np.argsort(a, kind="stable")
        a, b = a[order], b[order]
        starts = np.searchsorted(a, np.arange(g.npoints + 1))
        deg = np.diff(starts)
        w = int(deg.max()) if len(deg) else 1
        out = np.full((self.n, max(w, 1)), -1, np.int64)
        ok = (pt >= 0) & (pt < g.npoints)
        for j in range(w):
            has = ok.copy()
            has[ok] = deg[pt[ok]] > j
            out[has, j] = b[starts[pt[has]] + j]
        return VArr(out)

    f_neighbors = f_neighbours

    def f_nearpoint(self, i, pos, maxdist=1e30):
        kd = self._kd(int(i))
        P = self._pos(pos)
        out = np.full(len(P), -1, np.int64)
        md = float(np.asarray(maxdist).reshape(-1)[0])
        for j, p in enumerate(P):
            co, idx, d = kd.find(p)
            if idx is not None and d <= md:
                out[j] = idx
        return out

    def f_nearpoints(self, i, pos, maxdist=1e30, maxpts=16):
        kd = self._kd(int(i))
        P = self._pos(pos)
        k = int(np.asarray(maxpts).reshape(-1)[0])
        md = float(np.asarray(maxdist).reshape(-1)[0])
        out = np.full((len(P), max(k, 1)), -1, np.int64)
        for j, p in enumerate(P):
            hits = kd.find_n(p, k)
            r = [h[1] for h in hits if h[2] <= md]
            out[j, :len(r)] = r
        return VArr(out)

    def f_pcfind(self, i, chan, pos, radius, maxpts=16):
        return self.f_nearpoints(i, pos, radius, maxpts)

    def f_len(self, x):
        if isinstance(x, VArr):
            return (x.data >= 0).sum(1)
        if isinstance(x, np.ndarray) and x.dtype == object:
            return np.array([len(s) for s in x])
        if isinstance(x, str):
            return len(x)
        return np.asarray(x).shape[-1] if np.ndim(x) == 2 else 1

    def arrwidth(self, x):
        return x.data.shape[1] if isinstance(x, VArr) else (np.asarray(x).shape[-1] if np.ndim(x) == 2 else 1)

    def col(self, x, j):
        return x.data[:, j] if isinstance(x, VArr) else np.asarray(x)[:, j]

    def valid(self, x, j):
        return x.data[:, j] >= 0 if isinstance(x, VArr) else np.ones(self.n, bool)

    def f_minpos(self, i, pos):
        bvh, _ = self._bvh(int(i))
        P = self._pos(pos)
        if bvh is None:
            return P.copy()
        out = P.copy()
        for j, p in enumerate(P):
            hit = bvh.find_nearest(p)
            if hit[0] is not None:
                out[j] = hit[0]
        return out

    def f_xyzdist(self, i, pos, *_):
        bvh, _ = self._bvh(int(i))
        P = self._pos(pos)
        out = np.zeros(len(P))
        if bvh is None:
            return out
        for j, p in enumerate(P):
            hit = bvh.find_nearest(p)
            out[j] = hit[3] if hit[0] is not None else 1e30
        return out

    def f_relbbox(self, i, pos):
        g = self._input(i)
        lo, hi = g.bbox()
        d = np.where(hi - lo == 0, 1, hi - lo)
        return (self._pos(pos) - lo) / d

    f_relpointbbox = f_relbbox

    def f_getbbox_min(self, i):
        return np.asarray(self._input(i).bbox()[0], np.float64).reshape(1, 3)

    def f_getbbox_max(self, i):
        return np.asarray(self._input(i).bbox()[1], np.float64).reshape(1, 3)

    def f_getbbox_center(self, i):
        lo, hi = self._input(i).bbox()
        return ((np.asarray(lo, np.float64) + hi) * 0.5).reshape(1, 3)

    def f_getbbox_size(self, i):
        lo, hi = self._input(i).bbox()
        return (np.asarray(hi, np.float64) - lo).reshape(1, 3)

    def f_sprintf(self, fmt, *a):
        n = self.n
        cols = []
        for x in a:
            if isinstance(x, np.ndarray) and x.ndim >= 1 and len(x) == n:
                cols.append(x)
            else:
                cols.append(np.asarray([x] * n, object) if not isinstance(x, np.ndarray) else
                            np.repeat(x.reshape(1, -1) if x.ndim else x.reshape(1), n, 0))
        return np.array([_cformat(str(fmt), [c[j] for c in cols]) for j in range(n)], object)

    def f_itoa(self, x):
        x = np.asarray(x)
        return np.array([str(int(v)) for v in x.reshape(-1)], object) if x.ndim else str(int(x))

    def f_atof(self, s):
        return np.array([_atof(v) for v in s], np.float64) if isinstance(s, np.ndarray) else _atof(s)

    def f_atoi(self, s):
        return (np.array([int(_atof(v)) for v in s], np.int64) if isinstance(s, np.ndarray) else int(_atof(s)))

    def f_match(self, pat, s):
        if isinstance(s, np.ndarray):
            return np.array([fnmatch.fnmatchcase(str(v), str(pat)) for v in s])
        return fnmatch.fnmatchcase(str(s), str(pat))

    def f_concat(self, *a):
        out = a[0]
        for x in a[1:]:
            out = self.bin("+", out, x)
        return out

    def f_strlen(self, s):
        return self.f_len(s)

    def f_startswith(self, s, p):
        return np.array([str(v).startswith(str(p)) for v in s]) if isinstance(s, np.ndarray) else str(s).startswith(p)

    def f_endswith(self, s, p):
        return np.array([str(v).endswith(str(p)) for v in s]) if isinstance(s, np.ndarray) else str(s).endswith(p)

    def f_inpointgroup(self, i, name, pt):
        g = self._input(i)
        m = g.pgroups.get(str(name))
        pt = np.asarray(_num(_arr(pt)), np.int64)
        if m is None:
            return np.zeros(np.shape(pt), np.int64)
        return m[np.clip(pt, 0, len(m) - 1)].astype(np.int64)

    def f_inprimgroup(self, i, name, pr):
        g = self._input(i)
        m = g.rgroups.get(str(name))
        pr = np.asarray(_num(_arr(pr)), np.int64)
        if m is None:
            return np.zeros(np.shape(pr), np.int64)
        return m[np.clip(pr, 0, len(m) - 1)].astype(np.int64)


def _atof(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def _cformat(fmt, vals):
    fmt = fmt.replace("%g", "%s").replace("%v", "%s")
    conv = []
    for v in vals:
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if isinstance(v, np.generic):
            v = v.item()
        conv.append(v)
    need = len(re.findall(r"%[-+ #0]*\d*(?:\.\d+)?[sdifeEgGxX]", fmt))
    try:
        return fmt % tuple(int(v) if isinstance(v, float) and re.search(r"%[-+ #0]*\d*d", fmt) and v.is_integer()
                           else v for v in conv[:need])
    except TypeError:
        return fmt % tuple(conv[:need])


# --------------------------------------------------------------------- pure math library (radians)
def _f(x):
    return np.asarray(x, np.float64)


def _fit(v, a, b, c, d):
    v, a, b, c, d = map(_f, (v, a, b, c, d))
    t = np.clip(np.where(b - a == 0, 0.0, (v - a) / np.where(b - a == 0, 1, b - a)), 0, 1)
    return c + (d - c) * t


def _efit(v, a, b, c, d):
    v, a, b, c, d = map(_f, (v, a, b, c, d))
    return c + (d - c) * np.where(b - a == 0, 0.0, (v - a) / np.where(b - a == 0, 1, b - a))


def _align_many(*xs):
    xs = [_f(x) for x in xs]
    if any(x.ndim == 2 for x in xs):
        xs = [x[:, None] if x.ndim == 1 else x for x in xs]
    return xs


def _lerp(a, b, t):
    a, b, t = _align_many(a, b, t)
    return a + (b - a) * t


def _smooth(a, b, v, *_):
    t = np.clip((_f(v) - a) / np.where(_f(b) - a == 0, 1, _f(b) - a), 0, 1)
    return t * t * (3 - 2 * t)


def _rand(*s):
    seed = sum(_f(x) * (1.0 + 0.7531 * i) for i, x in enumerate(s)) if s else _f(0)
    if np.ndim(seed) == 2:
        seed = seed[:, 0] * 1.0 + seed[:, 1] * 57.13 + (seed[:, 2] * 113.7 if seed.shape[1] > 2 else 0)
    return NZ.hash01(seed, 0.0)


def _vrand(*s):
    r = _rand(*s)
    return np.stack([np.atleast_1d(r), np.atleast_1d(NZ.hash01(_f(r) * 1000.0, 1.0)),
                     np.atleast_1d(NZ.hash01(_f(r) * 1000.0, 2.0))], 1)


def _p3(x):
    x = _f(x)
    if x.ndim == 0:
        return np.array([[float(x), 0.0, 0.0]])
    if x.ndim == 1:
        return np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1)
    return x[:, :3] if x.shape[1] >= 3 else np.concatenate([x, np.zeros((len(x), 3 - x.shape[1]))], 1)


def _noise(x, *_):
    return 0.5 + 0.5 * np.clip(NZ.perlin(_p3(x)) * 0.9, -1, 1)


def _snoise(x, *_):
    return NZ.perlin(_p3(x))


def _onoise(x, turb=3, rough=0.5, *_):
    return NZ.fbm(_p3(x), octaves=int(np.asarray(turb).reshape(-1)[0]), roughness=float(np.asarray(rough).reshape(-1)[0]))


def _vnoise(x, *_):
    P = _p3(x)
    return np.stack([_noise(P), _noise(P + (31.4, 7.7, 2.9)), _noise(P + (-5.3, 19.1, 11.7))], 1)


def _vsnoise(x, *_):
    P = _p3(x)
    return NZ.vfbm(P, octaves=1)


def _curl(x, *_):
    P = _p3(x)
    e = 1e-3

    def F(Q):
        return np.stack([NZ.perlin(Q), NZ.perlin(Q + (31.4, 7.7, 2.9)), NZ.perlin(Q + (-5.3, 19.1, 11.7))], 1)
    dx, dy, dz = np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e])
    Fx = (F(P + dx) - F(P - dx)) / (2 * e)
    Fy = (F(P + dy) - F(P - dy)) / (2 * e)
    Fz = (F(P + dz) - F(P - dz)) / (2 * e)
    return np.stack([Fy[:, 2] - Fz[:, 1], Fz[:, 0] - Fx[:, 2], Fx[:, 1] - Fy[:, 0]], 1)


def _dot(a, b):
    a, b = _f(a), _f(b)
    return np.sum(a * b, axis=-1)


def _cross(a, b):
    a, b = np.broadcast_arrays(_f(a), _f(b))
    return np.cross(a, b)


def _dist(a, b):
    a, b = _f(a), _f(b)
    return np.linalg.norm(a - b, axis=-1) if (a.ndim == 2 or b.ndim == 2) else np.abs(a - b)


def _quaternion(angle, axis=None):
    if axis is None:
        v = _f(angle)
        ang = np.linalg.norm(v, axis=-1)
        ax = v / np.maximum(ang[..., None], 1e-12)
    else:
        ang = _f(angle)
        ax = _normalize(axis)
    ang = np.atleast_1d(ang)
    ax = np.atleast_2d(ax)
    s = np.sin(ang * 0.5)
    return np.concatenate([ax * s[:, None], np.cos(ang * 0.5)[:, None]], 1)


def _qmultiply(a, b):
    a, b = np.broadcast_arrays(np.atleast_2d(_f(a)), np.atleast_2d(_f(b)))
    x1, y1, z1, w1 = a.T
    x2, y2, z2, w2 = b.T
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], 1)


def _qrotate(q, v):
    q, v = np.atleast_2d(_f(q)), np.atleast_2d(_f(v))
    n = max(len(q), len(v))
    q, v = np.broadcast_to(q, (n, 4)), np.broadcast_to(v, (n, 3))
    u, w = q[:, :3], q[:, 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _dihedral(a, b):
    a, b = _normalize(a), _normalize(b)
    a, b = np.broadcast_arrays(np.atleast_2d(a), np.atleast_2d(b))
    ax = np.cross(a, b)
    c = np.clip(np.sum(a * b, -1), -1, 1)
    ang = np.arccos(c)
    L = np.linalg.norm(ax, axis=-1)
    alt = np.cross(a, np.where(np.abs(a[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]))
    ax = np.where(L[:, None] < 1e-9, alt, ax)
    return _quaternion(ang, ax)


def _avg(*a):
    if len(a) == 1:
        x = _f(a[0])
        return x.mean(-1) if x.ndim == 2 else x
    xs = _align_many(*a)
    return sum(xs) / len(xs)


def _minmax(f):
    def g(*a):
        xs = _align_many(*a) if len(a) > 1 else [_f(a[0])]
        if len(xs) == 1:
            x = xs[0]
            return f.reduce(x, axis=-1) if x.ndim == 2 else x
        out = xs[0]
        for x in xs[1:]:
            out = f(out, x)
        return out
    return g


def _clamp(v, a, b):
    v, a, b = _align_many(v, a, b)
    return np.minimum(np.maximum(v, a), b)


FUNCS = {
    "sin": lambda x: np.sin(_f(x)), "cos": lambda x: np.cos(_f(x)), "tan": lambda x: np.tan(_f(x)),
    "asin": lambda x: np.arcsin(np.clip(_f(x), -1, 1)), "acos": lambda x: np.arccos(np.clip(_f(x), -1, 1)),
    "atan": lambda x, y=None: np.arctan(_f(x)) if y is None else np.arctan2(_f(x), _f(y)),
    "atan2": lambda y, x: np.arctan2(_f(y), _f(x)), "sinh": lambda x: np.sinh(_f(x)), "cosh": lambda x: np.cosh(_f(x)),
    "tanh": lambda x: np.tanh(_f(x)),
    "sqrt": lambda x: np.sqrt(np.maximum(_f(x), 0)), "exp": lambda x: np.exp(_f(x)),
    "log": lambda x: np.log(np.maximum(_f(x), 1e-30)), "log10": lambda x: np.log10(np.maximum(_f(x), 1e-30)),
    "pow": lambda a, b: np.power(*_align_many(a, b)), "abs": lambda x: np.abs(x), "sign": lambda x: np.sign(x),
    "floor": lambda x: np.floor(_f(x)), "ceil": lambda x: np.ceil(_f(x)), "frac": lambda x: _f(x) - np.floor(_f(x)),
    "round": lambda x: np.round(_f(x)), "rint": lambda x: np.rint(_f(x)), "trunc": lambda x: np.trunc(_f(x)),
    "min": _minmax(np.minimum), "max": _minmax(np.maximum), "clamp": _clamp,
    "fit": _fit, "fit01": lambda v, a, b: _fit(v, 0, 1, a, b), "fit10": lambda v, a, b: _fit(v, 1, 0, a, b),
    "fit11": lambda v, a, b: _fit(v, -1, 1, a, b), "efit": _efit, "lerp": _lerp, "smooth": _smooth,
    "length": _vlen, "length2": lambda v: _vlen(v) ** 2, "normalize": _normalize, "dot": _dot, "cross": _cross,
    "distance": _dist, "distance2": lambda a, b: _dist(a, b) ** 2, "radians": lambda x: np.radians(_f(x)),
    "degrees": lambda x: np.degrees(_f(x)), "avg": _avg, "sum": lambda x: _f(x).sum(-1) if np.ndim(x) == 2 else x,
    "rand": _rand, "random": _rand, "vrand": _vrand, "vrandom": _vrand, "nrandom": lambda *a: _rand(*a),
    "noise": _noise, "snoise": _snoise, "onoise": _onoise, "anoise": _onoise, "xnoise": _noise,
    "vnoise": _vnoise, "vsnoise": _vsnoise, "vonoise": lambda x, *a: NZ.vfbm(_p3(x), octaves=3),
    "vanoise": lambda x, *a: NZ.vfbm(_p3(x), octaves=3), "curlnoise": _curl, "vcurlnoise": _curl,
    "quaternion": _quaternion, "qmultiply": _qmultiply, "qrotate": _qrotate, "dihedral": _dihedral,
    "select": lambda c, a, b: np.where(*_align_many(np.asarray(c) != 0, a, b)),
    "isnan": lambda x: np.isnan(_f(x)), "isfinite": lambda x: np.isfinite(_f(x)),
}


def _set(self, *a):
    return self.vec(list(a))


Runtime.f_set = _set


# --------------------------------------------------------------------- entry points
def run_snippet(src, geo, cls, inputs, node=None, ctx=None, mask=None):
    """Run an Aether Script snippet over a geometry class; returns (geo, runtime)."""
    fn = compile_snippet(src)
    R = Runtime(geo, cls, inputs, node, ctx)
    M = None if mask is None else np.asarray(mask, bool).copy()
    try:
        with np.errstate(all="ignore"):
            fn(R, {}, M)
    except ScriptError:
        raise
    except Exception as e:
        raise ScriptError(f"line {R.line}: {type(e).__name__}: {e}")
    return finish(R), R


def eval_mask(geo, expr, cls="point", inputs=None, node=None, ctx=None):
    """Group pattern '@P.y>0', '@name=piece*', '@Cd.x<0.5 && @P.z>1' -> bool mask over cls."""
    text = expr.strip()
    m = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*([^=<>!].*)", text)
    if m and not re.fullmatch(r"[-+]?[\d.]+(?:\s*-\s*[\d.]+)?", m.group(2).strip()):
        name, pat = m.group(1), m.group(2).strip().strip('"')
        R = Runtime(geo, cls, inputs or [geo], node, ctx)
        vals = R.get(name, "s")
        if not isinstance(vals, np.ndarray) or vals.dtype != object:
            vals = np.asarray(vals).astype(str)
        pats = pat.split()
        return np.array([any(fnmatch.fnmatchcase(str(v), p) for p in pats) for v in vals], bool)
    if m:
        a, *rest = m.group(2).replace(" ", "").split("-")
        R = Runtime(geo, cls, inputs or [geo], node, ctx)
        v = np.asarray(R.get(m.group(1), ""), np.float64)
        v = v[:, 0] if v.ndim == 2 else v
        if rest:
            return (v >= float(a)) & (v <= float(rest[0]))
        return np.isclose(v, float(a))
    src = text if text.startswith("@") else "@" + text
    fn = compile_expr(src)
    R = Runtime(geo, cls, inputs or [geo], node, ctx)
    with np.errstate(all="ignore"):
        return fn(R, {}, None)


def finish(R):
    """Write attribute changes, scattered writes, created points/prims and removals into a new Geo."""
    g = R.g
    c = R.cls
    for name in R.written:
        arr = R.A[name]
        if name.startswith("group_"):
            gname = name[6:]
            if c == "point":
                g.pgroups[gname] = np.asarray(arr) != 0
            elif c == "prim":
                g.rgroups[gname] = np.asarray(arr) != 0
            continue
        arr = _storage(np.asarray(arr))
        if c == "point":
            if name == "P":
                g.P = arr.reshape(-1, 3).astype(np.float32)
            else:
                g.point[name] = arr
        elif c == "prim":
            if name != "P":
                g.prim[name] = arr
        elif c == "vertex":
            if name != "P":
                g.vertex[name] = arr
        else:
            if name == "P":
                continue
            g.detail[name] = arr[0] if arr.ndim >= 1 and len(arr) else arr
    for kind, name, idx, val, mode in R.scatter:
        if kind in ("pgroup", "rgroup"):
            d = g.pgroups if kind == "pgroup" else g.rgroups
            n = g.npoints if kind == "pgroup" else g.nprims
            cur = d.get(name, np.zeros(n, bool)).copy()
            ok = (idx >= 0) & (idx < n)
            cur[idx[ok]] = val[ok]
            d[name] = cur
        elif kind == "detail":
            if not len(val):
                continue
            v = val
            if mode == "add":
                g.detail[name] = _storage(np.asarray(v.sum(0)))
            elif mode == "max":
                g.detail[name] = _storage(np.asarray(v.max(0)))
            elif mode == "min":
                g.detail[name] = _storage(np.asarray(v.min(0)))
            else:
                g.detail[name] = _storage(np.asarray(v[-1]))
        else:
            d = g.attrs(kind)
            n = g.count(kind)
            v = np.asarray(val)
            if name == "P" and kind == "point":
                cur = g.P.astype(np.float64).copy()
            elif name in d:
                cur = d[name].copy()
                if cur.dtype.kind in "iu" and v.dtype.kind == "f":
                    cur = cur.astype(np.float64)
            else:
                cur = np.zeros((n,) + v.shape[1:], v.dtype if v.dtype == object else np.float64)
                if v.dtype == object:
                    cur[:] = ""
            ok = (idx >= 0) & (idx < n)
            if v.ndim == 2 and cur.ndim == 1:
                cur = np.repeat(cur[:, None], v.shape[1], 1)
            if mode == "add":
                np.add.at(cur, idx[ok], v[ok])
            else:
                cur[idx[ok]] = v[ok]
            if name == "P" and kind == "point":
                g.P = cur.astype(np.float32)
            else:
                d[name] = _storage(cur)
    if R.n_new_pts:
        newP = np.concatenate(R.new_P).astype(np.float32)
        k = len(newP)
        g.P = np.concatenate([g.P, newP])
        for name, a in list(g.point.items()):
            pad = np.zeros((k,) + a.shape[1:], a.dtype)
            if a.dtype == object:
                pad[:] = ""
            g.point[name] = np.concatenate([a, pad])
        for name, a in list(g.pgroups.items()):
            g.pgroups[name] = np.concatenate([a, np.zeros(k, bool)])
        if R.rm_pts is not None:
            R.rm_pts = np.concatenate([R.rm_pts, np.zeros(k, bool)])
    if R.new_prims:
        base = g.nprims
        closed = np.concatenate(R.new_prim_closed)
        if R.new_verts:
            prs = np.concatenate([p for p, _ in R.new_verts])
            pts = np.concatenate([q for _, q in R.new_verts])
        else:
            prs = pts = np.zeros(0, np.int64)
        ok = (prs >= base) & (pts >= 0) & (pts < g.npoints)
        prs, pts = prs[ok], pts[ok]
        order = np.argsort(prs, kind="stable")
        prs, pts = prs[order], pts[order]
        counts = np.bincount(prs - base, minlength=R.new_prims)
        keep = counts >= 2
        sizes = counts
        g.starts = np.concatenate([g.starts, g.starts[-1] + np.cumsum(sizes)]).astype(np.int64)
        g.verts = np.concatenate([g.verts, pts]).astype(np.int64)
        g.closed = np.concatenate([g.closed, closed & (counts >= 3)])
        k = R.new_prims
        for name, a in list(g.prim.items()):
            pad = np.zeros((k,) + a.shape[1:], a.dtype)
            if a.dtype == object:
                pad[:] = ""
            if name == "material_index":
                pad[:] = -1
            g.prim[name] = np.concatenate([a, pad])
        for name, a in list(g.vertex.items()):
            pad = np.zeros((len(pts),) + a.shape[1:], a.dtype)
            g.vertex[name] = np.concatenate([a, pad])
        for name, a in list(g.rgroups.items()):
            g.rgroups[name] = np.concatenate([a, np.zeros(k, bool)])
        if R.rm_prims is not None:
            R.rm_prims = np.concatenate([R.rm_prims, np.zeros(k, bool)])
            R.rm_prim_pts = np.concatenate([R.rm_prim_pts, np.zeros(k, bool)])
        if not keep.all():
            drop = np.concatenate([np.zeros(base, bool), ~keep])
            R.rm_prims = drop if R.rm_prims is None else (R.rm_prims | drop)
            if R.rm_prim_pts is None:
                R.rm_prim_pts = np.zeros(g.nprims, bool)
    if R.rm_prims is not None and R.rm_prims.any():
        drop_pts = np.zeros(g.npoints, bool)
        if R.rm_prim_pts is not None and R.rm_prim_pts.any():
            drop_pts[g.verts[np.repeat(R.rm_prim_pts & R.rm_prims, g.sizes())]] = True
        g = g.keep_prims(~R.rm_prims, drop_points=False)
        if drop_pts.any():
            used = np.zeros(g.npoints, bool)
            used[g.verts] = True
            drop_pts &= ~used
            if R.rm_pts is None:
                R.rm_pts = drop_pts
            else:
                R.rm_pts = R.rm_pts | drop_pts
    if R.rm_pts is not None and R.rm_pts.any():
        g = g.keep_points(~R.rm_pts)
    return g


def _storage(a):
    if a.dtype == object:
        return a
    if a.dtype.kind == "f":
        return a.astype(np.float32)
    if a.dtype.kind in "iu":
        return a.astype(np.int32)
    if a.dtype == bool:
        return a.astype(np.int32)
    return a


def spare_names(src):
    """Channel names referenced by ch*("name") and chramp("name", ...) calls."""
    out = []
    for m in re.finditer(r"\bch([fivs]?|ramp)\s*\(\s*[\"']([^\"'/]+)[\"']", src or ""):
        kind = {"": "FLOAT", "f": "FLOAT", "i": "INT", "v": "VECTOR", "s": "STRING", "ramp": "RAMP"}[m.group(1)]
        if m.group(2) not in [o[0] for o in out]:
            out.append((m.group(2), kind))
    return out
