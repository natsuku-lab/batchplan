#!/usr/bin/env python3
"""Writes the type stubs of the extension module, python/batchplan/_native/.

From the built module and the Rust source of the bindings, python/src.

    (cd python && uv run python ../scripts/stubs.py)          # rewrite the stubs
    (cd python && uv run python ../scripts/stubs.py --check)  # fail where they differ; stubtest

The built module says what there is: each class, function, method, property and constant, its
parameters, their defaults and its docs. python/src says each one's Rust type, and the Python type
follows from how a value of it crosses: PyO3's conversions for what a function declares, `Field`'s
for a value class's fields (`value_class!`), whose `**changes` become a keyword per field.
The extension supplies the Field conversions' PyO3 inspection hints. scripts/stubs.toml describes
the remaining dynamic signatures. An item with no type, an `Any`, and a table entry that names
nothing or an item python/src types each fail the run.
"""

import difflib
import inspect
import re
import subprocess
import sys
import types
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "python" / "src"
STUBS = ROOT / "python" / "batchplan" / "_native"
TABLE = ROOT / "scripts" / "stubs.toml"
HEADER = "# Written by scripts/stubs.py from the built module and python/src: do not edit.\n"

# A number in, as PyO3 extracts one: anything with `__float__`, or with `__index__` for an
# integer, as NumPy's scalars have.
FLOAT = ("SupportsFloat | SupportsIndex", "float")
INDEX = ("SupportsIndex", "int")

# The Rust types PyO3 converts, as (in, out); its containers are in `Types.pyo3`.
PRIMITIVES = {
    **{t: FLOAT for t in ("f32", "f64")},
    **{t: INDEX for t in ("u8", "u16", "u32", "u64", "usize", "i32", "i64", "isize")},
    "bool": ("bool", "bool"),
    "String": ("str", "str"),
    "str": ("str", "str"),
    "PathBuf": ("StrPath", "Path"),
    "()": ("None", "None"),
}

# Methods PyO3 makes, or whose types Python sets.
DUNDERS = {
    "__repr__": "(self) -> str",
    "__str__": "(self) -> str",
    "__len__": "(self) -> int",
    "__hash__": "(self) -> int",
    "__int__": "(self) -> int",
    "__eq__": "(self, value: builtins.object, /) -> bool",
    "__ne__": "(self, value: builtins.object, /) -> bool",
    "__lt__": "(self, value: Self, /) -> bool",
    "__le__": "(self, value: Self, /) -> bool",
    "__gt__": "(self, value: Self, /) -> bool",
    "__ge__": "(self, value: Self, /) -> bool",
}
OVERRIDES = {"__repr__", "__str__", "__eq__", "__ne__", "__hash__"}
# The comparisons, which PyO3 adds wherever a class compares: they raise `TypeError` but where
# it orders (`#[pyclass(ord)]`) or defines them.
ORDER = {"__lt__", "__le__", "__gt__", "__ge__"}

# An unhashable class's `__hash__`, as typeshed has it, in each checker's words.
UNHASHABLE = "# type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]"

# Where each name a stub may use comes from.
IMPORTS = {
    "collections": ("abc",),  # `abc.Sequence`, as `batchplan.Sequence` is a class
    "collections.abc": ("Callable", "Iterable", "Iterator", "Mapping"),
    "pathlib": ("Path",),
    "types": ("MappingProxyType",),
    "typing": ("ClassVar", "SupportsFloat", "SupportsIndex", "final", "overload"),
    "batchplan._types": ("JsonValue", "BodyModel", "WorldModel", "GeomData", "BodyData"),
    "_typeshed": ("StrPath",),
    "numpy.typing": ("ArrayLike", "NDArray"),
    "typing_extensions": ("Never", "Self", "disjoint_base", "override"),
}


class Unknown(Exception):
    """A Rust type this script has no Python type for."""


# --- Reading python/src ----------------------------------------------------------------------


def blank(text):
    """`text` with its comments and the insides of its literals as spaces.

    So no bracket or comma in them counts. Offsets stay `text`'s.
    """
    out = list(text)
    i, n = 0, len(text)

    def wipe(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            wipe(i, j)
            i = j
        elif text.startswith("/*", i):
            j = text.index("*/", i) + 2
            wipe(i, j)
            i = j
        elif text[i] == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            wipe(i + 1, j)
            i = j + 1
        elif m := re.match(r"'(\\u\{[0-9a-fA-F]+\}|\\.|[^\\'])'", text[i : i + 12]):
            wipe(i + 1, i + m.end() - 1)
            i += m.end()
        else:
            i += 1
    return "".join(out)


def close(code, i):
    """The index of the bracket that closes the one at `i` (`<` counts only after `<`)."""
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    stack = [pairs[code[i]]]
    for j in range(i + 1, len(code)):
        c = code[j]
        if c == "<" and stack[-1] == ">":
            stack.append(">")
        elif c in "([{":
            stack.append(pairs[c])
        elif c == stack[-1] and not (c == ">" and code[j - 1] in "-="):
            stack.pop()
            if not stack:
                return j
    raise ValueError(f"no bracket closes {code[i]!r} at {i}")


def split(code, start, end):
    """The spans of `code[start:end]` between its top-level commas, empty ones left out."""
    spans, depth, a = [], 0, start
    for j in range(start, end):
        c = code[j]
        if c in "([{<":
            depth += 1
        elif c in ")]}>" and not (c == ">" and code[j - 1] in "-="):
            depth -= 1
        elif c == "," and depth == 0:
            spans.append((a, j))
            a = j + 1
    spans.append((a, end))
    return [(a, b) for a, b in spans if code[a:b].strip()]


def top(code, start, end):
    """`code[start:end]` with what is inside its brackets as spaces: its top level."""
    out, j = [], start
    while j < end:
        if code[j] in "([{":
            k = close(code, j)
            out.append(code[j] + re.sub(r"[^\n]", " ", code[j + 1 : k]) + code[k])
            j = k + 1
        else:
            out.append(code[j])
            j += 1
    return "".join(out)


def attributes(code, text, start, end):
    """The attributes in `code[start:end]`, each as the text inside `#[..]`."""
    found = []
    for m in re.finditer(r"#\[", code[start:end]):
        at = start + m.end() - 1
        found.append(text[at + 1 : close(code, at)].strip())
    return found


def rust_type(text):
    """A Rust type without lifetimes, references, `mut`, `pub(crate)` or spaces.

    `Option<&Bound<'_, PyAny>>` as `Option<Bound<PyAny>>`.
    """
    text = text.replace("pub(crate)", "")
    text = re.sub(r"'\w+\s*,?\s*", "", text)
    text = re.sub(r"&\s*(mut\s+)?", "", text)
    return re.sub(r"\s+", "", text)


def generic(t):
    """`Vec<A>` as ("Vec", ["A"]), a tuple `(A,B)` as ("", ["A", "B"]), else (t, [])."""
    if t.startswith("(") and t.endswith(")") and t != "()":
        outer, inner = "", t[1:-1]
    elif m := re.fullmatch(r"([\w:]+)<(.*)>", t):
        outer, inner = m[1].split("::")[-1], m[2]
    else:
        return t, []
    return outer, [inner[a:b] for a, b in split(inner, 0, len(inner))]


class Fn:
    """A Rust function PyO3 binds: its Python name and kind, its parameters' and return's types."""

    def __init__(self, name, kind, params, ret):  # noqa: D107 (its class says)
        self.name = name
        self.kind = kind  # "new", "getter", "staticmethod", "classattr" or "method"
        self.params = params  # [(name, Rust type)], the receiver and `Python` left out
        self.ret = ret

    @classmethod
    def read(cls, code, text, start, attrs, rust_name):
        """The function whose name ends at `start`."""
        options = " ".join(a for a in attrs if a.startswith("pyo3"))
        renamed = re.search(r'\bname\s*=\s*"(\w+)"', options)
        kind = next(
            (k for k in ("new", "getter", "staticmethod", "classattr") if k in attrs),
            "method",
        )
        name = renamed[1] if renamed else rust_name
        if kind == "new":
            name = "__new__"
        elif kind == "getter" and not renamed:
            name = rust_name.removeprefix("get_")
        j = start
        if code[j] == "<":
            j = close(code, j) + 1
        open_ = code.index("(", j)
        end = close(code, open_)
        params = []
        for a, b in split(code, open_ + 1, end):
            if ":" not in code[a:b]:
                continue  # self
            pname, ptype = code[a:b].split(":", 1)
            ptype = rust_type(ptype)
            if ptype.startswith("Python") or "Self>" in ptype:
                continue  # the interpreter, or the receiver as `slf`
            params.append((pname.replace("mut ", "").strip(), ptype))
        brace = code.index("{", end)
        tail = text[end + 1 : brace].strip()
        ret = rust_type(tail.removeprefix("->")) if tail else "()"
        return cls(name, kind, params, ret)


def functions_in(code, text, start, end):
    """The functions of a block: `impl X { .. }`, or `value_class!`'s `methods { .. }`."""
    flat = top(code, start, end)
    found, last = [], 0
    for m in re.finditer(r"\bfn\s+(\w+)\s*", flat):
        attrs = attributes(code, text, start + last, start + m.start())
        found.append(Fn.read(code, text, start + m.end(), attrs, m[1]))
        last = m.end()
    return found


class Class:
    """A Rust type PyO3 makes a class of."""

    def __init__(self, file, rust_name, py_name):  # noqa: D107 (its class says)
        self.file = file
        self.rust_name = rust_name
        self.py_name = py_name
        self.module = ""  # the submodule it is registered in, "" for `batchplan._native`
        self.inner = None  # the Rust value a tuple struct wraps
        self.value = False  # declared by `value_class!`: its fields cross by `Field`
        self.other = None  # what a `value_class!`'s `or` takes too
        self.changes = {}  # typed keywords of a custom constructor or replace
        self.fields = {}  # Python name to Rust type
        self.variants = {}  # an enum's: variant name to its fields, as `fields`
        self.fns = {}  # Python name to `Fn`
        self.variant = False  # an enum's variant: its fields are its constructor's parameters
        self.matched = False  # an enum whose variants are classes, as a `match` reads them
        self.options = set()  # the words of its `#[pyclass(..)]`: `eq`, `ord`, `get_all`


def read_value_class(code, text, file, at):
    """The class a `value_class! {` declares, its brace at `at`."""
    head = re.compile(
        r"\s*(?:#\[[^\]]*\]\s*)*(\w+)\(([\w:]+)\)\s*(?:in\s+\"\s*\"\s*)?(?:or\s+([\w:]+)\s*)?\{"
    ).match(code, at + 1)
    c = Class(file, head[1], head[1])
    c.value = True
    c.inner = rust_type(head[2])
    c.other = head[3] and rust_type(head[3])
    fields_end = close(code, head.end() - 1)
    field = re.compile(r'\s*(?:#\[[^\]]*\]\s*)*(\w+)\s*(?:as\s+(")[^"]*"\s*)?:(.+)', re.S)
    for a, b in split(code, head.end(), fields_end):
        m = field.fullmatch(code, a, b)
        name = text[m.end(2) : text.index('"', m.end(2))] if m[2] else m[1]
        c.fields[name] = rust_type(m[3])
    methods = re.compile(r"(?:\s*hidden\s*\{[^}]*\})?\s*methods\s*\{").match(code, fields_end + 1)
    if methods:
        for f in functions_in(code, text, methods.end(), close(code, methods.end() - 1)):
            c.fns[f.name] = f
    return c


def read_pyclass(code, text, file, m):
    """The class a `#[pyclass(..)]` at match `m` declares."""
    rest = re.compile(
        r"(?:\s*#\[[^\]]*\])*\s*(?:pub(?:\(\w+\))?\s+)?(struct|enum)\s+(\w+)\s*"
    ).match(code, m.end())
    renamed = re.search(r'\bname\s*=\s*"(\w+)"', text[m.start() : m.end()])
    c = Class(file, rest[2], renamed[1] if renamed else rest[2])
    c.options = set(re.findall(r"\b\w+\b", code[m.start() : m.end()]))
    j = rest.end()
    if rest[1] == "struct" and code[j] == "(":
        end = close(code, j)
        c.inner = rust_type(text[j + 1 : end])
        read = re.compile(r";\s*read\(\w+,\s*\w+\)\s*\{").match(code, end + 1)
        if read:
            fields_end = close(code, read.end() - 1)
            for a, b in split(code, read.end(), fields_end):
                name, rtype = code[a:b].split("=", 1)[0].split(":", 1)
                name = name.strip()
                c.fns[name] = Fn(name, "getter", [], rust_type(rtype))
            macro = code.rindex("data_class!", 0, m.start())
            for fn in functions_in(code, text, fields_end + 1, close(code, code.index("{", macro))):
                c.fns[fn.name] = fn
    elif rest[1] == "struct" and code[j] == "{":
        for a, b in split(code, j + 1, close(code, j)):
            name, rtype = code[a:b].replace("pub(crate)", "").split(":", 1)
            c.fields[name.strip()] = rust_type(rtype)
    elif rest[1] == "enum":
        for a, b in split(code, j + 1, close(code, j)):
            a += len(top(code, a, b)) - len(top(code, a, b).lstrip())
            v = re.compile(r"(?:#\[[^\]]*\]\s*)*(\w+)\s*([({]?)").match(code, a)
            fields = {}
            if v[2]:
                spans = split(code, v.end(), close(code, v.end() - 1))
                for k, (fa, fb) in enumerate(spans):
                    if v[2] == "{":
                        name, rtype = code[fa:fb].split(":", 1)
                        fields[name.strip()] = rust_type(rtype)
                    else:
                        fields[f"_{k}"] = rust_type(code[fa:fb])
            c.variants[v[1]] = fields
        unknown = re.match(r"\s*mirrors [\w:]+;\s*unknown (\w+)\(", code[close(code, j) + 1 :])
        if code[close(code, j) + 1 :].lstrip().startswith("mirrors "):
            macro = code.rindex("mirror_enum!", 0, m.start())
            end = close(code, code.index("{", macro))
            methods = re.compile(r"\bmethods\s*\{").search(code, close(code, j), end)
            if methods:
                for fn in functions_in(code, text, methods.end(), close(code, methods.end() - 1)):
                    c.fns[fn.name] = fn
        if unknown:
            c.variants[unknown[1]] = {"description": "String"}
    return c


def read_source():
    """The classes, functions and hand-written `Field`s of python/src."""
    classes, functions, impls = [], [], []
    for path in sorted(SRC.glob("*.rs")):
        text = path.read_text()
        code = blank(text)
        file = path.stem
        for m in re.finditer(r"\bvalue_class!\s*\{", code):
            if file != "field":  # the macro's own definition
                classes.append(read_value_class(code, text, file, m.end() - 1))
        for m in re.finditer(r"#\[pyclass(\([^\]]*\))?\]", code):
            if file != "field":
                classes.append(read_pyclass(code, text, file, m))
        for m in re.finditer(r"change_fields!\s*\{\s*(\w+)\([^)]*\)\s*\{", code):
            cls = next(c for c in classes if c.file == file and c.rust_name == m[1])
            # Only the declarations, before each field's conversion.
            fields = top(code, m.end(), close(code, m.end() - 1))
            for field in re.finditer(r"(?:^|,)\s*(\w+)\s*:\s*([^;=]+?)(?:;\s*\w+)?\s*=>", fields):
                cls.changes[field[1]] = rust_type(field[2])
        for m in re.finditer(r"#\[pymethods\]\s*impl\s+(\w+)\s*\{", code):
            c = next(c for c in classes if c.file == file and c.rust_name == m[1])
            for f in functions_in(code, text, m.end(), close(code, m.end() - 1)):
                c.fns[f.name] = f
        for m in re.finditer(r"#\[pyfunction\]", code):
            fn = re.compile(r"\bfn\s+(\w+)\s*").search(code, m.end())
            attrs = attributes(code, text, m.start(), fn.start())
            f = Fn.read(code, text, fn.end(), attrs, fn[1])
            f.file = file
            functions.append(f)
        for m in re.finditer(r"\bimpl\s+(?:\$crate::field::)?Field\s+for\s+([^{$]+?)\s*\{", code):
            impls.append(rust_type(m[1]))
    return classes, functions, impls


# --- Python types ----------------------------------------------------------------------------


class Types:
    """The Python types of python/src's Rust types, and scripts/stubs.toml's."""

    def __init__(self, classes, impls, table):  # noqa: D107 (its class says)
        self.classes = classes
        self.table = table.get("types", {})
        self.used = set()
        self.values = {c.inner: c for c in classes if c.value}
        self.hand = {rust_type(k): v for k, v in table["fields"].items()}
        self.missing = [
            f"Field for `{t}` must publish its inspection hints in _field_hints"
            for t in impls
            if t not in self.hand
        ]

    def wrapper(self, rust):
        """The class that holds a `rust` as `struct X(rust)`, if one does."""
        found = [c for c in self.classes if c.inner == rust and not c.value]
        return found[0] if len(found) == 1 else None

    def entry(self, key, at, out=False):
        """scripts/stubs.toml's type for `key`, its classes named as `at`'s module names them."""
        if key not in self.table:
            return None
        self.used.add(key)
        return self.qualify(self.table[key], at, out)

    def qualify(self, text, at, out=False):
        """`text` with each class named as `at`'s module names it.

        `datagen.Origin` in the main module, `_native.Pose` in a submodule.
        """

        def one(m):
            module, name = m[1] or "", m[2]
            found = [c for c in self.classes if c.py_name == name and c.module == module]
            return self.name(found[0], at, out) if found else m[0]

        return re.sub(r"\b(?:(datagen|npy|lerobot|sdf)\.)?([A-Z]\w*)\b", one, text)

    def name(self, c, at, out=False):
        """How a stub of `at`'s module names class `c`.

        What a call gives (`out`) of an enum whose variants are classes is the union of its
        variants, so that a `match` on it is checked whole.
        """
        here = at.module if at else ""
        if c.module == here:
            name = c.py_name
        elif here == "":
            name = f"{c.module}.{c.py_name}"
        else:
            name = f"_native.{c.module + '.' if c.module else ''}{c.py_name}"
        return " | ".join(f"{name}.{v}" for v in c.variants) if out and c.matched else name

    def cls(self, rust, at):
        """The class of the Rust type `rust` (`crate::world::Pose`, `Pose`) in `at`'s file."""
        *path, last = rust.split("::")
        found = [c for c in self.classes if c.rust_name == last]
        if path[:1] == ["crate"]:
            found = [c for c in found if c.file == path[1]]
        if len(found) > 1 and at:
            found = [c for c in found if c.file == at.file] or found
        return found[0] if len(found) == 1 else None

    def field(self, rust, out, at, variants=None):
        """What `Field` takes a `rust` from (`out` False) or gives one as."""
        if variants is None:
            variants = out
        if rust in self.hand:
            return self.qualify(self.hand[rust]["out" if out else "in"], at, variants)
        if c := self.values.get(rust):
            name = self.name(c, at)
            return name if out or not c.other else f"{name} | {self.field(c.other, False, at)}"
        outer, inner = generic(rust)
        if outer in ("Option", "Vec", "HashMap", "BTreeMap") and not inner:
            raise Unknown(rust)  # its arguments left to Rust to infer
        if outer == "Option":
            return f"{self.field(inner[0], out, at, variants)} | None"
        if outer == "Vec":
            item = self.field(inner[0], out, at, variants)
            return f"tuple[{item}, ...]" if out else f"Iterable[{item}]"
        if outer in ("HashMap", "BTreeMap") and inner[0] == "String":
            value = self.field(inner[1], out, at, variants)
            return f"MappingProxyType[str, {value}]" if out else f"Mapping[str, {value}]"
        if outer == "" and inner and not out:
            return f"Iterable[{' | '.join(dict.fromkeys(self.field(t, False, at) for t in inner))}]"
        if outer == "" and inner:
            return f"tuple[{', '.join(self.field(t, out, at, variants) for t in inner)}]"
        if c := self.wrapper(rust):
            return self.name(c, at, variants)
        raise Unknown(rust)

    def pyo3(self, rust, out, at):
        """What PyO3 takes a `rust` from (`out` False) or gives one as."""
        outer, inner = generic(rust)
        if outer == "Arrays":
            return "Iterable[ArrayLike]"
        if outer == "Iter":
            return f"Iterator[{self.pyo3(inner[0], True, at)}]"
        if outer == "Items":
            return f"Iterable[{self.pyo3(inner[0], False, at)}]"
        if outer == "Tuple":
            item = self.pyo3(inner[0], out, at)
            return f"tuple[{item}, ...]"
        if outer == "Either":
            return " | ".join(self.pyo3(t, out, at) for t in inner)
        if outer in self.hand and not all(self.hand[outer].values()):
            return self.field(outer, out, at)
        if outer in ("ArrayLike", "ArrayInput"):
            return "ArrayLike"
        if outer in ("In", "Out"):
            return self.field(inner[0], outer == "Out" and out, at, variants=out)
        if outer in ("PyResult", "PyRef", "PyRefMut", "Bound", "Py", "Deferred") and inner:
            return self.pyo3(inner[0], out, at)
        if outer == "Option":
            return f"{self.pyo3(inner[0], out, at)} | None"
        if outer == "Vec":
            item = self.pyo3(inner[0], out, at)
            return f"list[{item}]" if out else f"abc.Sequence[{item}]"
        if outer in ("HashMap", "BTreeMap"):
            return f"dict[{self.pyo3(inner[0], out, at)}, {self.pyo3(inner[1], out, at)}]"
        if outer == "" and inner:
            return f"tuple[{', '.join(self.pyo3(t, out, at) for t in inner)}]"
        if m := re.fullmatch(r"\[(.+);\d+\]", rust):
            item = self.pyo3(m[1], out, at)
            return f"list[{item}]" if out else f"abc.Sequence[{item}]"
        if re.fullmatch(r"(?:PyReadonlyArray|PyArray)(?:\d|Dyn)", outer):
            dtype = {"bool": "bool_", "i64": "int64", "f32": "float32"}[inner[0]]
            return f"NDArray[np.{dtype}]"
        if re.fullmatch(r"PyArrayLike\d", outer):
            return "ArrayLike"
        if rust in PRIMITIVES:
            return PRIMITIVES[rust][out]
        if rust == "Error":
            return "Error"
        if rust == "Self":
            return self.name(at, at)
        if c := self.cls(rust, at):
            return self.name(c, at, out)
        raise Unknown(rust)


# --- Writing the stubs -----------------------------------------------------------------------


def docstring(text, indent):
    """`text` as a docstring at `indent`, or nothing."""
    if not text or not text.strip():
        return ""
    lines = text.replace("\\", "\\\\").replace('"""', '\\"""').strip().split("\n")
    if len(lines) == 1:
        return f'{indent}"""{lines[0]}"""\n'
    body = "\n".join((indent + line).rstrip() for line in lines[1:])
    return f'{indent}"""{lines[0]}\n{body}\n{indent}"""\n'


def literal(value):
    """A default as a stub writes it: the value where it is a literal, else `...`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    return "..."


def body(text, indent):
    """A `def`'s or `class`'s body: its docstring, else `...` on its line."""
    doc = docstring(text, indent + "    ")
    return f"\n{doc}" if doc else " ...\n"


class Writer:
    """The stub of one module of the extension."""

    def __init__(self, types_, classes, functions, module, name, problems):  # noqa: D107
        self.types = types_
        self.classes = classes
        self.functions = functions
        self.module = module
        self.name = name  # "" for `batchplan._native`, else the submodule's
        self.problems = problems

    def typed(self, key, at, convert, out=False):
        """`convert()`'s type, else the table's for `key`.

        A problem where neither has one, and where both do: the table holds only what python/src
        cannot type.
        """
        entry = self.types.entry(key, at, out)
        try:
            found = convert()
        except Unknown as e:
            if entry is None:
                self.problems.append(f"{key}: no type for Rust `{e}`")
                return "Never"
            found = entry.replace("object", "builtins.object")  # a property may be `object`
        else:
            if entry is not None:
                self.problems.append(f"{key}: python/src types it `{found}`: drop its table entry")
        if re.search(r"\bAny\b", found):
            self.problems.append(f"{key}: `Any`, in `{found}`")
        return found

    def key(self, owner, name):
        """The table's key for a member `name` of `owner` (None: of the module)."""
        module = f"{self.name}." if self.name else ""
        return f"{module}{owner.py_name}.{name}" if owner else f"{module}{name}"

    def parameter(self, key, name, rtype, at):
        """A parameter's declared Rust conversion, or its dynamic type from the table."""

        if at.variant:
            key = key.removesuffix(".__new__")  # one type for the field and its parameter
        return self.typed(
            f"{key}.{name}", at, lambda: self.types.pyo3(rtype or "(none)", False, at)
        )

    def keywords(self, key, owner, named, at):
        """What `**changes` takes: a value class's fields, or the table's keywords."""
        if owner and owner.changes:
            if self.types.table.get(f"{key}.changes") is not None:
                self.problems.append(f"{key}.changes: python/src types it: drop its table entry")
            return [
                f"{n}: {self.types.pyo3(t, False, at)}"
                for n, t in owner.changes.items()
                if n not in named
            ]
        if owner and owner.value:
            # A constructor may accept more than the stored field, e.g. hand indices for grips.
            fields = [
                (n, f"{key}.{n}" if f"{key}.{n}" in self.types.hand else t)
                for n, t in owner.fields.items()
                if n not in named
            ]
            return [
                f"{n}: {self.typed(f'{key}.{n}', at, lambda t=t: self.types.field(t, False, at))}"
                for n, t in fields
            ]
        given = self.types.table.get(f"{key}.changes")
        if not isinstance(given, dict):
            self.problems.append(f"{key}.changes: no keywords (a table of names and types)")
            return []
        self.types.used.add(f"{key}.changes")
        if any(re.search(r"\bAny\b", t) for t in given.values()):
            self.problems.append(f"{key}.changes: `Any`")
        return [f"{n}: {self.types.qualify(t, at)}" for n, t in given.items() if n not in named]

    def signature(self, key, func, fn, owner, at, target_form=None):
        """`(params) -> return` for runtime callable `func`, bound from Rust function `fn`."""
        params = list(inspect.signature(func).parameters.values())
        rust = dict(fn.params)
        positional = [t for _, t in fn.params]
        if fn.kind == "new":
            params.insert(0, inspect.Parameter("cls", inspect.Parameter.POSITIONAL_OR_KEYWORD))
        receiver = 1 if params and params[0].name in ("self", "cls") else 0
        parts, star = [], False
        for k, p in enumerate(params):
            if k < receiver:
                parts.append(p.name)
                continue
            if p.kind == p.VAR_KEYWORD and rust.get(p.name, "").endswith("PyDict>>"):
                keywords = self.keywords(key, owner, {q.name for q in params}, at)
                if target_form == "target":
                    keywords = [kw for kw in keywords if not kw.startswith("targets:")]
                if keywords and not star:
                    parts.append("*")
                    star = True
                parts += [f"{word} = ..." for word in keywords]
                continue
            rtype = rust.get(p.name)
            if rtype is None and p.kind == p.POSITIONAL_ONLY and k - receiver < len(positional):
                rtype = positional[k - receiver]
            text = f"{p.name}: {self.parameter(key, p.name, rtype, at)}"
            if target_form == "targets" and p.name == "target":
                text = "target: None"
            if p.default is not p.empty:
                text += f" = {literal(p.default)}"
            if p.kind == p.VAR_POSITIONAL:
                text, star = "*" + text, True
            elif p.kind == p.VAR_KEYWORD:
                text = "**" + text
            elif p.kind == p.KEYWORD_ONLY and not star:
                parts.append("*")
                star = True
            parts.append(text)
            last = k + 1 == len(params) or params[k + 1].kind != p.POSITIONAL_ONLY
            if p.kind == p.POSITIONAL_ONLY and last:
                parts.append("/")
        if fn.kind == "new":
            ret = "Self"
        else:
            ret = self.typed(f"{key}.return", at, lambda: self.types.pyo3(fn.ret, True, at), True)
        return f"({', '.join(parts)}) -> {ret}"

    def function(self, name, func, fn, indent, owner=None, decorators=()):
        """A `def` for runtime callable `func`, bound from Rust function `fn`."""
        key = self.key(owner, name)
        if owner and name in DUNDERS:
            sig = DUNDERS[name]
        elif fn is None:
            self.problems.append(f"{key}: no function in python/src")
            sig = "() -> Never"
        else:
            at = owner or self.context(fn)
            if key == "IkProblem.__new__":
                return "".join(
                    f"{indent}@overload\n{indent}def {name}"
                    f"{self.signature(key, func, fn, owner, at, form)}: ...\n"
                    for form in ("target", "targets")
                )
            sig = self.signature(key, func, fn, owner, at)
        doc = None if name.startswith("__") else func.__doc__
        lines = "".join(f"{indent}@{d}\n" for d in decorators)
        return f"{lines}{indent}def {name}{sig}:{body(doc, indent)}"

    def context(self, fn):
        """What a module's function names types from: its file, and this module."""
        c = Class(fn.file, "", "")
        c.module = self.name
        return c

    def rust_class(self, cls):
        """The class of python/src behind runtime class `cls` of this module."""
        found = [c for c in self.classes if c.py_name == cls.__name__ and c.module == self.name]
        if not found:
            self.problems.append(f"{self.key(None, cls.__name__)}: no class in python/src")
        return found[0] if found else None

    def klass(self, cls, rust, indent=""):
        """A class of the runtime module, an enum's variants as classes within it."""
        bases = [b.__name__ for b in cls.__bases__ if b is not object]
        # A class that cannot be subclassed (no Py_TPFLAGS_BASETYPE) is final; an enum's, whose
        # variants are its subclasses, is a disjoint base (PEP 800), its layout its own.
        final = f"{indent}@disjoint_base\n" if cls.__flags__ & (1 << 10) else f"{indent}@final\n"
        head = (
            f"{final}{indent}class {cls.__name__}{'(' + ', '.join(bases) + ')' if bases else ''}:"
        )
        inner = indent + "    "
        out = [docstring(cls.__doc__, inner)]
        members = vars(cls)
        if "__new__" not in members and cls.__new__ is object.__new__:
            out.append(f"{inner}def __new__(cls, _: Never, /) -> Self: ...\n")
        if "__match_args__" in members:
            out.append(f"{inner}__match_args__ = {members['__match_args__']!r}\n")
        # In the order python/src declares them, the rest by name: PyO3 keeps a class's
        # properties in a hash map, whose order changes from run to run.
        declared = ["__new__", *rust.fields, *rust.fns, *rust.variants]
        ranks = {n: k for k, n in reversed(list(enumerate(declared)))}
        for name in sorted(members, key=lambda n: (ranks.get(n, len(ranks)), n)):
            value = members[name]
            if name in (
                "__doc__",
                "__module__",
                "__match_args__",
                "__dict__",
                "__weakref__",
            ):
                continue
            fn = rust.fns.get(name)
            if name == "__new__":
                out.append(self.function(name, cls, fn, inner, rust))
            elif name == "replace" and rust.value:
                changes = [("changes", "Option<Bound<PyDict>>")]
                out.append(
                    self.function(name, value, Fn(name, "method", changes, "Self"), inner, rust)
                )
            elif isinstance(value, type):
                variant = Class(rust.file, name, f"{rust.py_name}.{name}")
                variant.module = rust.module
                variant.fields = rust.variants[name]
                variant.variant = True
                variant.fns["__new__"] = Fn("__new__", "new", list(variant.fields.items()), "")
                out.append(self.klass(value, variant, inner))
            elif name == "__hash__" and value is None:
                out.append(f"{inner}__hash__: ClassVar[None]  {UNHASHABLE}\n")
            elif name in ORDER and "ord" not in rust.options and name not in rust.fns:
                continue
            elif name == "__delitem__" and name not in rust.fns:
                continue  # PyO3's beside `__setitem__`, which raises
            elif name == "__getitem__" and rust.variant:
                items = " | ".join(self.prop_type(f, rust) for f in rust.fields) or "Never"
                out.append(f"{inner}def __getitem__(self, key: SupportsIndex, /) -> {items}: ...\n")
            elif isinstance(value, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                overrides = any(name in vars(base) for base in cls.__mro__[1:])
                out.append(self.prop(name, value, rust, inner, overrides))
            elif isinstance(value, staticmethod):
                out.append(self.function(name, value.__func__, fn, inner, rust, ("staticmethod",)))
            elif callable(value):
                decorators = ("override",) if name in OVERRIDES else ()
                out.append(self.function(name, value, fn, inner, rust, decorators))
            elif fn and fn.kind == "classattr":
                ty = self.types.pyo3(fn.ret, True, rust)
                out.append(f"{inner}{name}: ClassVar[{ty}]\n")
            elif isinstance(value, cls):
                out.append(f"{inner}{name}: ClassVar[{cls.__name__}]\n")
            else:
                self.problems.append(f"{self.key(rust, name)}: a {type(value).__name__}")
        text = "".join(out)
        return f"{head}\n{text}" if text else f"{head} ...\n"

    def prop(self, name, value, rust, indent, overrides):
        """A property: a value class's field, a getter, a `get_all` struct's or variant's field."""
        override = f"{indent}@override\n" if overrides else ""
        return (
            f"{indent}@property\n{override}{indent}def {name}(self) -> {self.prop_type(name, rust)}:"
            f"{body(value.__doc__, indent)}"
        )

    def prop_type(self, name, rust):
        """A property's type."""
        fn = rust.fns.get(name)

        def convert():
            if fn is not None:
                return self.types.pyo3(fn.ret, True, rust)
            if rust.value:
                return self.types.field(rust.fields[name], True, rust)
            return self.types.pyo3(rust.fields[name], True, rust)

        return self.typed(self.key(rust, name), rust, convert, True)

    def rust_function(self, name):
        """The Rust function of this module's runtime function `name`."""
        found = [f for f in self.functions if f.name == name]
        if len(found) > 1:  # `handover` is a task's and `datagen`'s: by the file's name
            submodules = {
                n for n, v in vars(self.module).items() if isinstance(v, types.ModuleType)
            }
            found = [
                f
                for f in found
                if f.file == self.name or (not self.name and f.file not in submodules)
            ]
        return found[0] if found else None

    def write(self):
        """The stub's text."""
        out = []
        for name, value in sorted(vars(self.module).items()):
            if name.startswith("_") and name != "__version__":
                continue
            if isinstance(value, types.ModuleType):
                out.append(f"from . import {name} as {name}\n")
            elif isinstance(value, type) and issubclass(value, BaseException):
                base = value.__bases__[0].__name__
                out.append(f"class {name}({base}):{body(value.__doc__, '')}")
            elif isinstance(value, type):
                if rust := self.rust_class(value):
                    out.append(self.klass(value, rust))
            elif callable(value):
                fn = self.rust_function(name)
                out.append(self.function(name, value, fn, ""))
            else:
                out.append(f"{name}: {type(value).__name__}\n")
        out.append(f"__all__ = {list(self.module.__all__)!r}\n")
        text = "\n".join(out)
        words = set(re.findall(r"\w+", text))
        imports = [
            f"from {module} import {', '.join(n for n in names if n in words)}"
            for module, names in IMPORTS.items()
            if words.intersection(names)
        ]
        if "builtins" in words:
            imports.append("import builtins")
        if "np" in words:
            imports.append("import numpy as np")
        if "_native" in words:
            imports.append("from batchplan import _native")
        return HEADER + "\n".join(imports) + "\n\n" + text


def formatted(text, path):
    """`text` as ruff formats the Python package's files."""
    ruff = [sys.executable, "-m", "ruff", "format", "--stdin-filename", str(path), "-"]
    return subprocess.run(ruff, input=text, capture_output=True, text=True, check=True).stdout


def place(classes, modules):
    """Sets each class's module and whether it is an enum whose variants are classes.

    Its module is the one that has it, by its file's name where several do.
    """
    for c in classes:
        found = [n for n, m in modules.items() if isinstance(getattr(m, c.py_name, None), type)]
        if len(found) > 1:
            found = [n for n in found if n == c.file] or [n for n in found if n == ""]
        c.module = found[0] if found else ""
        cls = getattr(modules[c.module], c.py_name, None)
        c.matched = bool(c.variants) and all(
            isinstance(getattr(cls, v, None), type) for v in c.variants
        )


def stubtest(modules):
    """The exit status of mypy's stubtest on the stubs, against the built module."""
    from mypy import stubtest  # only the check needs mypy

    # The submodules are attributes, which stubtest imports by name.
    for name, module in modules.items():
        if name:
            sys.modules[f"batchplan._native.{name}"] = module
    return stubtest.test_stubs(stubtest.parse_options(["batchplan._native", "--concise"]))


def main():
    import batchplan._native as native

    classes, functions, impls = read_source()
    table = tomllib.loads(TABLE.read_text())

    def hint(text):
        for prefix in (
            "numpy.typing.",
            "collections.abc.",
            "builtins.",
            "typing.",
            "batchplan._types.",
            "types.",
            "batchplan.",
        ):
            text = text.replace(prefix, "")
        return (
            text.replace("numpy.", "np.")
            .replace("pathlib.Path", "Path")
            .replace("str | os.PathLike[str]", "StrPath")
        )

    table["fields"] = {
        key: {"in": hint(in_), "out": hint(out)}
        for key, (in_, out) in native._field_hints().items()
    }
    types_ = Types(classes, impls, table)
    modules = {"": native} | {
        n: m for n, m in sorted(vars(native).items()) if isinstance(m, types.ModuleType)
    }
    place(classes, modules)
    problems, written = list(types_.missing), {}
    for name, module in modules.items():
        writer = Writer(types_, classes, functions, module, name, problems)
        path = STUBS / f"{name or '__init__'}.pyi"
        written[path] = formatted(writer.write(), path)
    problems += [f"scripts/stubs.toml names nothing: {k}" for k in set(types_.table) - types_.used]
    if problems:
        sys.exit("\n".join(sorted(problems)))
    if "--check" in sys.argv:
        diff = []
        for path, text in written.items():
            old = path.read_text() if path.exists() else ""
            diff += difflib.unified_diff(
                old.splitlines(),
                text.splitlines(),
                str(path),
                "written",
                lineterm="",
                n=1,
            )
        if diff:
            sys.exit("\n".join(diff[:80]) + "\nthe stubs are stale: run scripts/stubs.py")
        sys.exit(stubtest(modules))
    STUBS.mkdir(exist_ok=True)
    for path, text in written.items():
        path.write_text(text)


if __name__ == "__main__":
    main()
