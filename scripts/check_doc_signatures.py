"""
Check the documentation's Python code against the package's API, without running it.

Most of the documentation's code blocks are fragments: they need the reader's data and
cannot be executed. What can be checked without running them is whether they use the
package as it is. This script reads every Python code block of the README and of the
pages Sphinx builds, every code cell of the notebooks (a line of IPython, such as
``%matplotlib inline``, is read as ``pass``, and a cell in another language, such as
``%%bash``, is skipped), and every docstring example that the doctests skip, and reports

- an import of a ``temporalcv`` name that does not exist;
- an import or attribute of a name that leaves the top level in 3.0.0
  (``from temporalcv import compute_mae``): it is imported from its module
  (ADR 0003, decision 1);
- a call to a ``temporalcv`` function, class or method whose arguments the signature
  does not accept (``inspect.signature(...).bind``);
- a call that passes by position a parameter that is keyword-only from 3.0.0: more
  positional arguments than the prefix ``keyword_only_after`` records (ADR 0003,
  decision 2), counting those before an unpacked ``*args`` or ``**options``;
- an attribute that a ``temporalcv`` module, class or result dataclass does not have;
- a keyword, result field or attribute that ADR 0003 renamed (decision 4), such as
  ``dm_test(..., h=2)`` or ``result.h``: it works with a warning until 3.0.0, and the
  pages show the canon's name. The package records the old names (``renamed_keywords``,
  ``RenamedField``, ``RenamedAttribute``), and the scan reads them there;
- a signature stub (``def name(...)`` shown without a body) whose parameters or
  defaults differ from the real signature;
- a dataclass shown with its fields, where the fields are not those of the class;
- a call quoted inline in a sentence or a table (```f(x, key=1)```) with a keyword the
  callable does not take, or more positional arguments than it takes, or than it keeps by
  position from 3.0.0, or with a keyword that ADR 0003 renamed. Such a mention is often
  abbreviated, so a missing argument is not reported there, and ``...`` ends the arguments
  that are counted. A decision record quotes the calls it changes as well as those it
  makes, so only its keywords are checked, and an old keyword it quotes is not reported.

A name is only checked where the code says what it is: a name imported from
``temporalcv``, a variable assigned from a call to a ``temporalcv`` class, or one
assigned from a function whose return annotation is a ``temporalcv`` class. A fragment
often leaves its imports out, so a name that the page neither imports nor defines is
taken for the package's when exactly one public object has that name. Anything else
is left alone, so the check has no opinion about the reader's own variables.

The design is the scan of the 2026-12-08 audits
(``docs/audits/2026-12-08/evidence/tooling/e12_ast_bind_scan.py``), which flagged 36
blocks. It needs no network and no optional dependency, and it executes none of the
code it reads: running every block is planned for release 2.6.0.

A block that shows a call that is wrong on purpose carries a marker on the line before
its opening fence, with the reason::

    <!-- signature-scan: skip (shows the 2.4 call that 2.5 refuses) -->

Usage::

    python scripts/check_doc_signatures.py            # exit 1 if anything is flagged
    python scripts/check_doc_signatures.py --verbose  # also list what was not checked
"""

from __future__ import annotations

import argparse
import ast
import builtins
import collections.abc
import dataclasses
import doctest
import functools
import importlib
import inspect
import json
import pkgutil
import re
import sys
import textwrap
import types
import typing
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "temporalcv"

# Pages read besides ``docs/``. ``CHANGELOG.md`` is left out: it quotes calls of
# earlier releases, which the current signatures are not meant to accept.
ROOT_PAGES = (
    "README.md",
    "SPECIFICATION.md",
    "CONTRIBUTING.md",
    "notebooks/README.md",
    "examples/README.rst",
)
# Decision records, which quote in their prose the calls they change
RECORDS = ("docs/adr/",)
# What Sphinx does not build (docs/conf.py), and what a build writes into ``docs/``.
EXCLUDED_DOCS = ("audits", "plans", "_build", "auto_examples", "sg_execution_times.rst")

FENCE_OPEN = re.compile(r"^(?P<indent>\s*)(?P<mark>`{3,}|~{3,})\s*(?P<info>.*?)\s*$")
PYTHON_INFO = re.compile(r"^(python3?|py|pycon|\{code(-block)?\}\s+(python3?|py|pycon))\b")
SKIP_MARKER = re.compile(r"<!--\s*signature-scan:\s*skip\s*\((?P<reason>[^)]+)\)\s*-->")
BARE_SKIP_MARKER = re.compile(r"<!--\s*signature-scan:\s*skip\b")
RST_CODE = re.compile(r"^(?P<indent>\s*)\.\.\s+(code-block|code|sourcecode)::\s*(?P<info>\S*)\s*$")
# A ``def`` or ``class`` header shown without its colon and body
STUB_HEADER_END = re.compile(r"(\)|\)\s*->\s*[^:\n]+?|^\s*class\s+\w+)\s*$")


@dataclasses.dataclass(frozen=True)
class Block:
    """One piece of code: a fence of a page, or the examples of a docstring."""

    file: str
    line: int  # 1-based line of the code's first line in ``file``
    code: str
    skip_reason: str | None = None


@dataclasses.dataclass(frozen=True)
class Finding:
    file: str
    line: int
    kind: str  # "import", "call", "keyword", "renamed", "attribute" or "stub"
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: [{self.kind}] {self.message}"


@dataclasses.dataclass
class Report:
    findings: list[Finding] = dataclasses.field(default_factory=list)
    files: int = 0
    blocks: int = 0
    docstrings: int = 0
    parsed: int = 0
    stubs: int = 0
    imports: int = 0
    calls: int = 0
    attributes: int = 0
    stub_signatures: int = 0
    listings: int = 0
    inline: int = 0
    skipped: list[tuple[str, int, str]] = dataclasses.field(default_factory=list)
    unparsed: list[tuple[str, int, str]] = dataclasses.field(default_factory=list)
    unresolved_stubs: list[tuple[str, int, str]] = dataclasses.field(default_factory=list)

    @property
    def flagged_blocks(self) -> int:
        return len({(f.file, self._block_of.get((f.file, f.line), f.line)) for f in self.findings})

    _block_of: dict[tuple[str, int], int] = dataclasses.field(default_factory=dict)

    def add(self, finding: Finding, block: Block) -> None:
        self.findings.append(finding)
        self._block_of[(finding.file, finding.line)] = block.line


# ---------------------------------------------------------------------------------------
# Reading the code
# ---------------------------------------------------------------------------------------


def doctest_source(text: str) -> tuple[str, list[int]]:
    """
    The statements of the ``>>>`` examples in ``text``, and the line of each source line.

    The second item maps a line of the returned source (0-based) to its line in ``text``.
    """
    lines: list[str] = []
    origin: list[int] = []
    for example in doctest.DocTestParser().get_examples(text):
        for offset, line in enumerate(example.source.rstrip("\n").split("\n")):
            lines.append(line)
            origin.append(example.lineno + offset)
    return "\n".join(lines), origin


def markdown_blocks(path: Path, root: Path) -> Iterator[Block]:
    """Every Python fence of a Markdown file. A ``>>>`` transcript is reduced to its code."""
    rel = path.relative_to(root).as_posix()
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        opened = FENCE_OPEN.match(lines[i])
        if not opened:
            i += 1
            continue
        mark, info = opened["mark"], opened["info"]
        closing = re.compile(rf"^\s*{re.escape(mark[0])}{{{len(mark)},}}\s*$")
        start = i
        i += 1
        body: list[str] = []
        while i < len(lines) and not closing.match(lines[i]):
            body.append(lines[i])
            i += 1
        i += 1
        if not PYTHON_INFO.match(info):
            continue
        before = lines[start - 1] if start else ""
        marker = SKIP_MARKER.search(before)
        if BARE_SKIP_MARKER.search(before) and not marker:
            raise ValueError(f"{rel}:{start}: a signature-scan skip marker must give its reason")
        code = textwrap.dedent("\n".join(body))
        yield Block(rel, start + 2, code, marker["reason"].strip() if marker else None)


def rst_blocks(path: Path, root: Path) -> Iterator[Block]:
    """Every ``.. code-block:: python`` of a reStructuredText file."""
    rel = path.relative_to(root).as_posix()
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        directive = RST_CODE.match(lines[i])
        i += 1
        if not directive:
            continue
        # options (":linenos:") and blank lines, then the indented body
        while i < len(lines) and (not lines[i].strip() or lines[i].strip().startswith(":")):
            i += 1
        start = i
        base = len(directive["indent"])
        body: list[str] = []
        while i < len(lines) and (
            not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > base
        ):
            body.append(lines[i])
            i += 1
        if PYTHON_INFO.match(directive["info"]):
            yield Block(rel, start + 1, textwrap.dedent("\n".join(body)).rstrip())


INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def inline_calls(path: Path) -> Iterator[tuple[int, str, ast.Call]]:
    """Inline code spans of a Markdown page that are one call, such as ``f(x, key=1)``."""
    closing: re.Pattern[str] | None = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if closing is not None:
            if closing.match(line):
                closing = None
            continue
        opened = FENCE_OPEN.match(line)
        if opened:
            mark = opened["mark"]
            closing = re.compile(rf"^\s*{re.escape(mark[0])}{{{len(mark)},}}\s*$")
            continue
        for span in INLINE_CODE.findall(line):
            if "(" not in span:
                continue
            try:
                expression = ast.parse(span.strip(), mode="eval").body
            except SyntaxError:
                continue
            if isinstance(expression, ast.Call):
                yield number, span.strip(), expression


def docstring_blocks(path: Path, root: Path) -> Iterator[tuple[Block, list[int], str]]:
    """
    The examples of every docstring that has an example the doctests skip.

    Yields the block, the file line of each of its source lines, and the dotted name
    of the module, whose globals the examples see.
    """
    rel = path.relative_to(root).as_posix()
    source = path.read_text(encoding="utf-8")
    module = ".".join(path.relative_to(root / "src").with_suffix("").parts)
    module = module.removesuffix(".__init__")
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not (node.body and isinstance(node.body[0], ast.Expr)):
            continue
        constant = node.body[0].value
        if not (isinstance(constant, ast.Constant) and isinstance(constant.value, str)):
            continue
        text = constant.value
        if "+SKIP" not in text:
            continue
        code, origin = doctest_source(text)
        if not code.strip():
            continue
        first = constant.lineno
        file_lines = [first + line for line in origin]
        yield Block(rel, file_lines[0], code), file_lines, module


# A line of IPython that is not Python: a magic (``%matplotlib inline``) or a shell command
# (``!pip install``), but not an operator (``% 2``, ``!= 0``) that continues an expression.
IPYTHON_LINE = re.compile(r"^(%{1,2}[A-Za-z_]|![^=])")
# Cell magics whose body is Python
PYTHON_CELL_MAGICS = ("time", "timeit", "capture", "prun")


def notebook_code(source: str) -> str | None:
    """
    A code cell as Python: each IPython line becomes ``pass`` at its indent, so that a suite
    keeps a statement. ``None`` for a cell whose magic runs another language (``%%bash``).
    """
    lines = source.split("\n")
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if first.startswith("%%") and first[2:].split()[:1] not in [[m] for m in PYTHON_CELL_MAGICS]:
        return None
    python = []
    for line in lines:
        code = line.lstrip()
        python.append(line[: len(line) - len(code)] + "pass" if IPYTHON_LINE.match(code) else line)
    return "\n".join(python)


def notebook_blocks(path: Path, root: Path) -> Iterator[Block]:
    """Every code cell of a notebook that is Python, named by its number among the cells."""
    rel = path.relative_to(root).as_posix()
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for number, cell in enumerate(cells, start=1):
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        code = notebook_code("".join(source) if isinstance(source, list) else source)
        if code is not None:
            yield Block(f"{rel} cell {number}", 1, code)


def pages(root: Path) -> list[Path]:
    """
    The README, the other root pages, every page of ``docs/`` that Sphinx builds, and the
    notebooks, which CI executes.
    """
    docs = root / "docs"
    found = [
        path
        for path in sorted([*docs.rglob("*.md"), *docs.rglob("*.rst")])
        if path.relative_to(docs).parts[0] not in EXCLUDED_DOCS
    ]
    notebooks = sorted((root / "notebooks").glob("*.ipynb"))
    return [root / name for name in ROOT_PAGES if (root / name).exists()] + found + notebooks


def page_blocks(path: Path, root: Path) -> Iterator[Block]:
    if path.suffix == ".ipynb":
        return notebook_blocks(path, root)
    return rst_blocks(path, root) if path.suffix == ".rst" else markdown_blocks(path, root)


def repair_stub(code: str) -> str | None:
    """
    Make a signature stub parse: ``def f(a, b) -> T`` becomes ``def f(a, b) -> T: ...``.

    Returns ``None`` when the code is not a stub, or still does not parse.
    """
    if not re.search(r"^\s*(def|class)\s", code, re.MULTILINE):
        return None
    repaired: list[str] = []
    depth = 0
    in_header = False
    for line in code.split("\n"):
        stripped = line.strip()
        if depth == 0 and re.match(r"(async\s+def|def|class)\s", stripped):
            in_header = True
        depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
        if in_header and depth == 0 and stripped and not stripped.endswith(":"):
            if STUB_HEADER_END.search(line):
                line = line.rstrip() + ": ..."
            in_header = False
        elif in_header and depth == 0 and stripped.endswith(":"):
            in_header = False
        repaired.append(line)
    text = "\n".join(repaired)
    # A class header followed only by stubs has ``...`` bodies now; one left empty gets one.
    text = re.sub(r"^(\s*class\s+\w+[^\n]*?):\s*\.\.\.\s*$\n(?=\s+\S)", r"\1:\n", text, flags=re.M)
    try:
        ast.parse(text)
    except SyntaxError:
        return None
    return text


# ---------------------------------------------------------------------------------------
# What the package has
# ---------------------------------------------------------------------------------------


def is_ours(obj: object) -> bool:
    """Whether ``obj`` is a module, class or function defined in the package."""
    if isinstance(obj, types.ModuleType):
        return obj.__name__.split(".")[0] == PACKAGE
    module = getattr(obj, "__module__", None)
    return isinstance(module, str) and module.split(".")[0] == PACKAGE


def public_api() -> dict[str, list[object]]:
    """Every object named in an ``__all__`` of the package, by name."""
    package = importlib.import_module(PACKAGE)
    names = [PACKAGE] + [m.name for m in pkgutil.walk_packages(package.__path__, f"{PACKAGE}.")]
    found: dict[str, list[object]] = {}
    for module_name in names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:  # an optional dependency is absent
            continue
        for name in getattr(module, "__all__", []):
            if module_name == PACKAGE and name in moved_names():
                continue  # its own module lists it, and reading it here would warn
            obj = getattr(module, name, None)
            if obj is not None and all(obj is not other for other in found.get(name, [])):
                found.setdefault(name, []).append(obj)
    return found


@functools.cache
def moved_names() -> dict[str, str]:
    """The names that leave the top level in 3.0.0, and the module of each (ADR 0003).

    Read from the package's table, which must exist: a scan without it would pass every page.
    """
    moved: dict[str, str] = importlib.import_module(PACKAGE)._MOVED
    return moved


def resolve_import(module: str, name: str) -> object:
    if module == PACKAGE and name in moved_names():
        module = moved_names()[name]  # read from its module: the top level would warn
    mod = importlib.import_module(module)
    if hasattr(mod, name):
        return getattr(mod, name)
    return importlib.import_module(f"{module}.{name}")


def returned_class(func: object) -> type | None:
    """The package class a function is annotated to return, if it is one."""
    if inspect.isclass(func):
        return func if is_ours(func) else None
    try:
        hints = typing.get_type_hints(func)
    except Exception:  # noqa: BLE001 - an annotation that does not resolve says nothing
        return None
    annotation = hints.get("return")
    return annotation if inspect.isclass(annotation) and is_ours(annotation) else None


def has_attribute(cls: type, name: str) -> bool | None:
    """
    Whether instances of ``cls`` have ``name``; ``None`` when that cannot be told.

    It can be told for a dataclass and for a named tuple, whose instances carry their
    fields and what the class defines. Another class may set attributes in ``__init__``
    or ``fit``, which only running it would show.
    """
    if hasattr(cls, name):
        return True
    if hasattr(cls, "__getattr__"):
        return None
    if dataclasses.is_dataclass(cls):
        return name in {f.name for f in dataclasses.fields(cls)}
    if issubclass(cls, tuple) and hasattr(cls, "_fields"):
        return name in cls._fields
    return None


def field_annotation(cls: type, name: str) -> object | None:
    """The annotation of ``instance.name`` for a field or a property of ``cls``, if it resolves."""
    static = inspect.getattr_static(cls, name, None)
    try:
        if isinstance(static, property) and static.fget is not None:
            return typing.get_type_hints(static.fget).get("return")
        return typing.get_type_hints(cls).get(name)
    except Exception:  # noqa: BLE001 - an annotation that does not resolve says nothing
        return None


def element_annotation(annotation: object) -> object | None:
    """What ``x[i]`` or ``for item in x`` gives when ``x`` is annotated as a list or a dict."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (list, collections.abc.Sequence) and len(args) == 1:
        return args[0]
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return args[0]
    return None


def signature_of(obj: object) -> inspect.Signature | None:
    try:
        return inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def positional_prefix(obj: object) -> int | None:
    """
    How many parameters a callable keeps by position in 3.0.0, or None if it is not decorated.

    ``keyword_only_after`` records it on the function (``temporalcv._keyword_only``); a class
    has it on its ``__init__``.
    """
    if inspect.isclass(obj):
        obj = getattr(obj, "__init__", None)
    prefix = getattr(obj, "_positional_prefix", None)
    return prefix if isinstance(prefix, int) and not isinstance(prefix, bool) else None


def renamed_keywords_of(target: object) -> dict[str, str]:
    """
    The old keywords a callable takes until 3.0.0, each with its new name (ADR 0003, decision
    4). For a class, those of its ``__init__``.
    """
    renamed = importlib.import_module(f"{PACKAGE}._renamed")
    if inspect.isclass(target):
        target = getattr(target, "__init__", None)
    found = getattr(target, renamed.RENAMED_ATTRIBUTE, None)
    return dict(found) if isinstance(found, dict) else {}


def renamed_attribute(cls: type, name: str) -> str | None:
    """The new name of a result field or an attribute that ADR 0003 renamed, if ``name`` is one."""
    renamed = importlib.import_module(f"{PACKAGE}._renamed")
    attribute = inspect.getattr_static(cls, name, None)
    if isinstance(attribute, (renamed.RenamedField, renamed.RenamedAttribute)):
        return str(attribute.new)
    return None


def positional_names(signature: inspect.Signature) -> list[str]:
    """The parameters a call can fill by position, in order."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [name for name, p in signature.parameters.items() if p.kind in kinds]


def repeated_parameters(keywords: list[ast.keyword], renamed: dict[str, str]) -> list[str]:
    """
    The keywords of a call that name one parameter twice: an old name beside its new one.

    The call raises ``TypeError``. Mapping the old names onto the new would merge the two, so
    this is checked first.
    """
    seen: dict[str, str] = {}
    repeated: list[str] = []
    for keyword in keywords:
        if keyword.arg is None:
            continue
        parameter = renamed.get(keyword.arg, keyword.arg)
        if parameter in seen:
            repeated.append(
                f"{seen[parameter]} and {keyword.arg} are two names of {parameter}: pass "
                f"{parameter} only"
            )
        else:
            seen[parameter] = keyword.arg
    return repeated


def leading_positional(args: list[ast.expr], *, until_ellipsis: bool = False) -> int:
    """How many arguments come by position before an unpacked one (or a ``...``)."""
    for n, arg in enumerate(args):
        if isinstance(arg, ast.Starred):
            return n
        if until_ellipsis and isinstance(arg, ast.Constant) and arg.value is Ellipsis:
            return n
    return len(args)


def receives_instance(target: object, signature: inspect.Signature) -> bool:
    """Whether ``target`` is a method reached through its class, so a call passes ``self``."""
    if not inspect.isfunction(target) or next(iter(signature.parameters), None) != "self":
        return False
    enclosing = target.__qualname__.rpartition(".")[0]
    return bool(enclosing) and not enclosing.endswith("<locals>")


def method_signature(cls: type, name: str) -> inspect.Signature | None:
    """The signature of ``instance.name``, without ``self``. ``None`` if it is not a method."""
    static = inspect.getattr_static(cls, name, None)
    if static is None or isinstance(static, property):
        return None
    attribute = getattr(cls, name)
    if not callable(attribute):
        return None
    signature = signature_of(attribute)
    if signature is None:
        return None
    if isinstance(static, (staticmethod, classmethod)) or inspect.ismethod(attribute):
        return signature
    parameters = list(signature.parameters.values())
    return signature.replace(parameters=parameters[1:]) if parameters else signature


# ---------------------------------------------------------------------------------------
# Checking one block
# ---------------------------------------------------------------------------------------


class Scope:
    """What the code of a page has said its names are."""

    def __init__(
        self,
        seed: dict[str, object] | None = None,
        public: dict[str, object] | None = None,
    ) -> None:
        self.objects: dict[str, object] = dict(seed or {})  # modules, classes, functions
        self.instances: dict[str, type] = {}  # variables known to hold an instance
        self.elements: dict[str, object] = {}  # variables known to hold a list of them
        # Public names of the package that the page uses without importing or defining
        self.public: dict[str, object] = public or {}

    def named(self, name: str) -> object | None:
        """The package object a bare name stands for, if the page says or implies one."""
        if name in self.objects:
            return self.objects[name]
        if name in self.instances or name in self.elements:
            return None
        return self.public.get(name)

    def forget(self, name: str) -> None:
        self.objects.pop(name, None)
        self.instances.pop(name, None)
        self.elements.pop(name, None)

    def copy(self) -> Scope:
        other = Scope(self.objects, self.public)
        other.instances = dict(self.instances)
        other.elements = dict(self.elements)
        return other

    def keep_what_agrees(self, branches: list[Scope]) -> None:
        """After branches that may or may not run: a name keeps a meaning all of them give it."""
        for table in ("objects", "instances", "elements"):
            merged = dict(getattr(branches[0], table))
            for branch in branches[1:]:
                other = getattr(branch, table)
                merged = {k: v for k, v in merged.items() if k in other and other[k] is v}
            setattr(self, table, merged)


def dotted(node: ast.expr) -> list[str] | None:
    """``a.b.c`` as ``["a", "b", "c"]``; ``None`` for anything else."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return [node.id, *reversed(parts)]


class BlockChecker:
    def __init__(self, block: Block, scope: Scope, report: Report, lines: list[int] | None) -> None:
        self.block = block
        self.scope = scope
        self.report = report
        self.lines = lines

    def line(self, node: ast.AST) -> int:
        lineno = getattr(node, "lineno", 1)
        if self.lines is not None:
            return self.lines[min(lineno, len(self.lines)) - 1]
        return self.block.line + lineno - 1

    def flag(self, node: ast.AST, kind: str, message: str) -> None:
        self.report.add(Finding(self.block.file, self.line(node), kind, message), self.block)

    # -- names ---------------------------------------------------------------------------

    def read_imports(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] != PACKAGE:
                    for alias in node.names:
                        self.scope.forget(alias.asname or alias.name)
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        if node.module == PACKAGE:
                            self.flag(
                                node,
                                "import",
                                f"'from {PACKAGE} import *' takes the names that leave the top "
                                "level in 3.0.0: import each name from its module "
                                "(ADR 0003, decision 1)",
                            )
                        continue
                    self.report.imports += 1
                    try:
                        obj = resolve_import(node.module, alias.name)
                    except ImportError as exc:
                        if isinstance(exc, ModuleNotFoundError) and not str(exc.name).startswith(
                            PACKAGE
                        ):
                            continue  # an optional dependency is absent here
                        self.flag(
                            node,
                            "import",
                            f"cannot import {alias.name!r} from {node.module!r}",
                        )
                        self.scope.forget(alias.asname or alias.name)
                        continue
                    if node.module == PACKAGE and alias.name in moved_names():
                        self.flag(
                            node,
                            "import",
                            f"{alias.name!r} leaves the top level in 3.0.0: "
                            f"from {moved_names()[alias.name]} import {alias.name} "
                            "(ADR 0003, decision 1)",
                        )
                    self.scope.forget(alias.asname or alias.name)
                    self.scope.objects[alias.asname or alias.name] = obj
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if alias.name.split(".")[0] != PACKAGE:
                        self.scope.forget(bound)
                        continue
                    self.report.imports += 1
                    try:
                        module = importlib.import_module(alias.name)
                    except ImportError as exc:
                        if isinstance(exc, ModuleNotFoundError) and not str(exc.name).startswith(
                            PACKAGE
                        ):
                            continue
                        self.flag(node, "import", f"cannot import {alias.name!r}")
                        continue
                    self.scope.forget(bound)
                    self.scope.objects[bound] = (
                        module if alias.asname else importlib.import_module(PACKAGE)
                    )

    def resolve(self, node: ast.expr, *, report: bool) -> object | None:
        """The package object an expression names, following attributes of modules and classes."""
        parts = dotted(node)
        if parts is None:
            return None
        obj = self.scope.named(parts[0])
        if obj is None:
            return None
        path = parts[0]
        for part in parts[1:]:
            if not (isinstance(obj, types.ModuleType) or inspect.isclass(obj)):
                return None
            is_package = isinstance(obj, types.ModuleType) and obj.__name__ == PACKAGE
            if is_package and part in moved_names():
                home = moved_names()[part]
                if report:
                    self.report.attributes += 1
                    self.flag(
                        node,
                        "attribute",
                        f"{path}.{part} leaves the top level in 3.0.0: "
                        f"from {home} import {part} (ADR 0003, decision 1)",
                    )
                obj = getattr(importlib.import_module(home), part)
                path = f"{path}.{part}"
                continue
            if not hasattr(obj, part):
                if isinstance(obj, types.ModuleType):
                    try:
                        obj = importlib.import_module(f"{obj.__name__}.{part}")
                        path = f"{path}.{part}"
                        continue
                    except ImportError:
                        pass
                if report:
                    owner = obj.__name__
                    self.report.attributes += 1
                    self.flag(
                        node, "attribute", f"{owner} has no attribute {part!r} ({path}.{part})"
                    )
                return None
            obj = getattr(obj, part)
            path = f"{path}.{part}"
        return obj if is_ours(obj) or isinstance(obj, types.MethodType) else None

    def value_class(self, value: ast.expr) -> type | None:
        """The package class of the value of an assignment, where the code says it."""
        if not isinstance(value, ast.Call):
            return None
        func = value.func
        target = self.resolve(func, report=False)
        if target is not None:
            return returned_class(target)
        # instance.method(...): the method's return annotation, and ``fit`` returning self
        if isinstance(func, ast.Attribute):
            owner = self.expression_class(func.value)
            if owner is not None:
                method = getattr(owner, func.attr, None)
                if method is None:
                    return None
                returned = returned_class(method)
                if returned is not None:
                    return returned
                try:
                    annotation = inspect.signature(method).return_annotation
                except (TypeError, ValueError):
                    return None
                if annotation in ("Self", owner.__name__) or annotation is owner:
                    return owner
                if getattr(annotation, "__name__", None) == "Self":
                    return owner
        return None

    def annotation(self, node: ast.expr) -> object | None:
        """The class or annotation of an expression, where the code and the hints say it."""
        if isinstance(node, ast.Name):
            return self.scope.instances.get(node.id) or self.scope.elements.get(node.id)
        if isinstance(node, ast.Call):
            return self.value_class(node)
        if isinstance(node, ast.Attribute):
            owner = self.annotation(node.value)
            if inspect.isclass(owner) and is_ours(owner):
                return field_annotation(owner, node.attr)
            return None
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            return element_annotation(self.annotation(node.value))
        return None

    def expression_class(self, node: ast.expr) -> type | None:
        found = self.annotation(node)
        return found if inspect.isclass(found) and is_ours(found) else None

    # -- checks --------------------------------------------------------------------------

    def bind(
        self,
        node: ast.Call,
        signature: inspect.Signature,
        shown: str,
        prefix: int | None,
        renamed: dict[str, str],
    ) -> None:
        for keyword in node.keywords:
            if keyword.arg in renamed:
                new = renamed[keyword.arg]
                self.flag(
                    keyword,
                    "renamed",
                    f"{shown}({keyword.arg}=...) is deprecated: pass {new}=... "
                    "(ADR 0003, decision 4)",
                )
        repeated = repeated_parameters(node.keywords, renamed)
        if repeated:
            self.report.calls += 1
            for message in repeated:
                self.flag(node, "call", f"{shown}: {message}")
            return
        explicit = leading_positional(node.args)
        if explicit == len(node.args) and all(k.arg is not None for k in node.keywords):
            self.report.calls += 1
            keywords = {renamed.get(k.arg, k.arg): None for k in node.keywords if k.arg is not None}
            try:
                signature.bind(*[None] * len(node.args), **keywords)
            except TypeError as exc:
                names = ", ".join(signature.parameters)
                self.flag(node, "call", f"{shown}({names}): {exc}")
                return
        # An unpacked ``*args`` or ``**kwargs`` hides the rest of the call, not what precedes it.
        if prefix is not None and explicit > prefix:
            passed = positional_names(signature)[prefix:explicit]
            self.flag(
                node,
                "keyword",
                f"{shown} takes {', '.join(passed)} by keyword from 3.0.0: pass "
                f"{', '.join(f'{name}=...' for name in passed)} (ADR 0003, decision 2)",
            )

    def check_call(self, node: ast.Call) -> None:
        func = node.func
        target = self.resolve(func, report=True)
        if target is not None:
            if isinstance(target, types.ModuleType):
                self.report.calls += 1
                self.flag(node, "call", f"{target.__name__} is a module, and is called")
                return
            signature = signature_of(target)
            if signature is not None:
                shown = getattr(target, "__qualname__", "?")
                prefix = positional_prefix(target)
                if prefix is not None and receives_instance(target, signature):
                    prefix += 1  # ``Class.method(instance, ...)`` passes the receiver itself
                self.bind(node, signature, shown, prefix, renamed_keywords_of(target))
            return
        if isinstance(func, ast.Attribute):
            owner = self.expression_class(func.value)
            if owner is None:
                return
            known = has_attribute(owner, func.attr)
            if known is False or (known is None and not hasattr(owner, func.attr)):
                if known is False or not self.sets_attributes_dynamically(owner):
                    self.report.calls += 1
                    self.flag(node, "call", f"{owner.__name__} has no method {func.attr!r}")
                return
            if dataclasses.is_dataclass(owner) and func.attr in {
                f.name for f in dataclasses.fields(owner)
            }:
                annotation = field_annotation(owner, func.attr)
                if annotation is not None and typing.get_origin(annotation) in (list, dict, tuple):
                    self.report.calls += 1
                    self.flag(
                        node, "call", f"{owner.__name__}.{func.attr} is a field, and is called"
                    )
                return
            signature = method_signature(owner, func.attr)
            if signature is not None:
                method = getattr(owner, func.attr, None)
                prefix = positional_prefix(method)
                shown = f"{owner.__name__}.{func.attr}"
                self.bind(node, signature, shown, prefix, renamed_keywords_of(method))

    @staticmethod
    def sets_attributes_dynamically(cls: type) -> bool:
        return hasattr(cls, "__getattr__")

    def check_attribute(self, node: ast.Attribute, *, written: bool = False) -> None:
        """
        Check an attribute that is read, or with ``written``, set or deleted.

        An old name is reported either way. Only a read is checked against the class: code may
        set an attribute that the class does not define.
        """
        owner = self.expression_class(node.value)
        if owner is None:
            return
        new = renamed_attribute(owner, node.attr)
        if new is not None:
            self.report.attributes += 1
            self.flag(
                node,
                "renamed",
                f"{owner.__name__}.{node.attr} is deprecated: use {new} (ADR 0003, decision 4)",
            )
            return
        if written:
            return
        known = has_attribute(owner, node.attr)
        if known is None:
            return
        self.report.attributes += 1
        if known is False:
            self.flag(node, "attribute", f"{owner.__name__} has no attribute {node.attr!r}")

    def run(self, tree: ast.Module) -> None:
        self.read_imports(tree)
        self.statements(tree.body)

    def statements(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        """
        Check a statement against what is known before it, then record what it assigns.

        A compound statement is followed in order: its header, then each of its bodies.
        A body that may not run, or one of several alternatives, leaves a name with a
        meaning only if every path gives it that meaning.
        """
        bodies: list[list[ast.stmt]] = []
        header: list[ast.AST] = []
        for _, value in ast.iter_fields(statement):
            values = value if isinstance(value, list) else [value]
            if values and all(isinstance(v, ast.stmt) for v in values):
                bodies.append(values)
            elif values and all(isinstance(v, (ast.excepthandler, ast.match_case)) for v in values):
                for handler in values:
                    header += [
                        n for n in ast.iter_child_nodes(handler) if not isinstance(n, ast.stmt)
                    ]
                    bodies.append(handler.body)
            else:
                header += [v for v in values if isinstance(v, ast.AST)]

        called: set[int] = set()
        nodes = [n for part in header for n in ast.walk(part)]
        for node in nodes:
            if isinstance(node, ast.Call):
                self.check_call(node)
                called.add(id(node.func))
        for node in nodes:
            if isinstance(node, ast.Attribute) and id(node) not in called:
                self.check_attribute(node, written=not isinstance(node.ctx, ast.Load))
        self.record_assignments(statement, nodes)

        if not bodies:
            return
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            outer = self.scope
            self.scope = outer.copy()
            for name in [a.arg for a in ast.walk(statement) if isinstance(a, ast.arg)]:
                self.scope.forget(name)
            for body in bodies:
                self.statements(body)
            self.scope = outer  # what a function binds stays inside it
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for body in bodies:
                self.statements(body)
            return
        before = self.scope.copy()
        after: list[Scope] = [before]  # none of the bodies may run
        for body in bodies:
            self.scope = before.copy()
            self.statements(body)
            after.append(self.scope)
        self.scope = before.copy()
        self.scope.keep_what_agrees(after)

    def record_assignments(self, statement: ast.stmt, nodes: list[ast.AST]) -> None:
        simple: dict[str, object | None] = {}
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                simple[target.id] = self.annotation(statement.value)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            if statement.value is not None:
                simple[statement.target.id] = self.annotation(statement.value)
        elif isinstance(statement, (ast.For, ast.AsyncFor)) and isinstance(
            statement.target, ast.Name
        ):
            simple[statement.target.id] = element_annotation(self.annotation(statement.iter))
        stored: list[str] = []
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stored.append(statement.name)
        for node in nodes:
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                stored.append(node.id)
            elif isinstance(node, ast.alias) and not isinstance(
                statement, (ast.Import, ast.ImportFrom)
            ):
                stored.append(node.asname or node.name)
        for name in stored:
            if name not in simple:
                self.scope.forget(name)
        for name, found in simple.items():
            self.scope.forget(name)
            if inspect.isclass(found) and is_ours(found):
                self.scope.instances[name] = found
            elif element_annotation(found) is not None:
                self.scope.elements[name] = found


# ---------------------------------------------------------------------------------------
# Signature stubs
# ---------------------------------------------------------------------------------------


def literal(node: ast.expr | None) -> tuple[bool, object]:
    """``(True, value)`` for a literal default, ``(False, None)`` otherwise."""
    if node is None:
        return False, None
    try:
        return True, ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return False, None


def stub_parameters(node: ast.FunctionDef) -> list[tuple[str, ast.expr | None]]:
    """``(name, default)`` of each parameter of a stub, without ``self`` and ``cls``."""
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults += list(args.defaults)
    pairs = list(zip([a.arg for a in positional], defaults))
    if args.vararg:
        pairs.append((f"*{args.vararg.arg}", None))
    pairs += list(zip([a.arg for a in args.kwonlyargs], args.kw_defaults))
    if args.kwarg:
        pairs.append((f"**{args.kwarg.arg}", None))
    if pairs and pairs[0][0] in ("self", "cls"):
        pairs = pairs[1:]
    return pairs


def real_parameters(signature: inspect.Signature) -> list[tuple[str, object]]:
    pairs: list[tuple[str, object]] = []
    for parameter in signature.parameters.values():
        name = parameter.name
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            name = f"*{name}"
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            name = f"**{name}"
        pairs.append((name, parameter.default))
    return pairs


class StubChecker:
    """Compare the ``def`` and ``class`` headers of a page with the real signatures."""

    def __init__(self, api: dict[str, list[object]], report: Report) -> None:
        self.api = api
        self.report = report
        self.classes: list[type] = []  # classes the page has shown, latest last

    def unique(self, name: str) -> object | None:
        found = self.api.get(name, [])
        return found[0] if len(found) == 1 else None

    def check(self, block: Block, tree: ast.Module) -> None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                cls = self.unique(node.name)
                if not inspect.isclass(cls):
                    self.report.unresolved_stubs.append((block.file, block.line, node.name))
                    continue
                self.classes.append(cls)
                for member in node.body:
                    if isinstance(member, ast.FunctionDef):
                        self.method(block, member, [cls])
            elif isinstance(node, ast.FunctionDef):
                first = node.args.args[0].arg if node.args.args else ""
                if first in ("self", "cls"):
                    self.method(block, node, list(reversed(self.classes)))
                    continue
                func = self.unique(node.name)
                if func is None or inspect.isclass(func):
                    self.report.unresolved_stubs.append((block.file, block.line, node.name))
                    continue
                signature = signature_of(func)
                if signature is not None:
                    self.compare(block, node, signature, node.name)

    def listing(self, block: Block, tree: ast.Module) -> None:
        """A dataclass shown as ``class Name:`` with its fields must show the fields it has."""
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            shown = [
                member.target.id
                for member in node.body
                if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name)
            ]
            cls = self.unique(node.name)
            if not shown or not inspect.isclass(cls) or not dataclasses.is_dataclass(cls):
                continue
            self.classes.append(cls)
            self.report.listings += 1
            real = [f.name for f in dataclasses.fields(cls)]
            if shown != real:
                unknown = [name for name in shown if name not in real]
                missing = [name for name in real if name not in shown]
                detail = "; ".join(
                    part
                    for part in (
                        f"it has no field {', '.join(unknown)}" if unknown else "",
                        f"not shown: {', '.join(missing)}" if missing else "",
                        "the order differs" if not unknown and not missing else "",
                    )
                    if part
                )
                self.report.add(
                    Finding(
                        block.file,
                        block.line + node.lineno - 1,
                        "stub",
                        f"{node.name} is shown with fields ({', '.join(shown)}): {detail}",
                    ),
                    block,
                )

    def method(self, block: Block, node: ast.FunctionDef, candidates: list[type]) -> None:
        for cls in candidates:
            target: object = cls if node.name == "__init__" else None
            if target is None and inspect.getattr_static(cls, node.name, None) is not None:
                signature = method_signature(cls, node.name)
            elif target is not None:
                signature = signature_of(cls)
            else:
                continue
            if signature is not None:
                self.compare(block, node, signature, f"{cls.__name__}.{node.name}")
            return
        owner = candidates[0].__name__ if len(candidates) == 1 else None
        if owner is not None:
            self.report.stub_signatures += 1
            self.report.add(
                Finding(
                    block.file,
                    block.line + node.lineno - 1,
                    "stub",
                    f"{owner} has no method {node.name!r}",
                ),
                block,
            )
        else:
            self.report.unresolved_stubs.append((block.file, block.line, node.name))

    def compare(
        self, block: Block, node: ast.FunctionDef, signature: inspect.Signature, shown: str
    ) -> None:
        self.report.stub_signatures += 1
        documented = stub_parameters(node)
        real = real_parameters(signature)
        line = block.line + node.lineno - 1
        if [name for name, _ in documented] != [name for name, _ in real]:
            self.report.add(
                Finding(
                    block.file,
                    line,
                    "stub",
                    f"{shown} is shown with parameters ({', '.join(n for n, _ in documented)}); "
                    f"it has ({', '.join(n for n, _ in real)})",
                ),
                block,
            )
            return
        for (name, default), (_, real_default) in zip(documented, real):
            is_literal, value = literal(default)
            if default is None:
                if real_default is not inspect.Parameter.empty and not name.startswith("*"):
                    message = (
                        f"{shown}: {name} is shown as required; its default is {real_default!r}"
                    )
                else:
                    continue
            elif real_default is inspect.Parameter.empty:
                message = f"{shown}: {name} is shown with a default; it is required"
            elif is_literal and isinstance(
                real_default, (bool, int, float, str, tuple, type(None))
            ):
                same = type(value) is type(real_default) and value == real_default
                same = same or (
                    isinstance(value, (int, float))
                    and isinstance(real_default, (int, float))
                    and not isinstance(value, bool)
                    and not isinstance(real_default, bool)
                    and value == real_default
                )
                if same:
                    continue
                message = f"{shown}: {name}={value!r} is shown; the default is {real_default!r}"
            else:
                continue
            self.report.add(Finding(block.file, line, "stub", message), block)


# ---------------------------------------------------------------------------------------
# The whole scan
# ---------------------------------------------------------------------------------------


def names_bound(tree: ast.AST) -> set[str]:
    """Every name the code imports, assigns, defines or takes as a parameter."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    return bound


def implied_names(api: dict[str, list[object]], bound: set[str]) -> dict[str, object]:
    """Public names with one meaning that the page leaves unbound and Python does not define."""
    return {
        name: objects[0]
        for name, objects in api.items()
        if len(objects) == 1 and name not in bound and not hasattr(builtins, name)
    }


def parse(code: str) -> tuple[ast.Module | None, bool, list[int] | None]:
    """The tree of a block, whether it is a stub, and a line map if it was a transcript."""
    if re.search(r"^\s*>>> ", code, re.MULTILINE):
        source, origin = doctest_source(code)
        try:
            return ast.parse(source), False, [line + 1 for line in origin]
        except SyntaxError:
            return None, False, None
    try:
        return ast.parse(code), False, None
    except SyntaxError:
        repaired = repair_stub(code)
        if repaired is None:
            return None, False, None
        return ast.parse(repaired), True, None


def check_inline_calls(
    path: Path, root: Path, api: dict[str, list[object]], report: Report
) -> None:
    """
    Check the calls a page quotes inline against the one public callable of that name.

    Only what the mention says is checked: its keywords, and that it does not give more
    positional arguments than the callable takes. ``cw_test(loss="absolute")`` in a
    sentence is shorthand, not a complete call.
    """
    rel = path.relative_to(root).as_posix()
    for number, span, call in inline_calls(path):
        if not isinstance(call.func, ast.Name) or len(api.get(call.func.id, [])) != 1:
            continue
        if not call.args and not call.keywords:
            continue  # ``name()`` only names the function
        signature = signature_of(api[call.func.id][0])
        if signature is None:
            continue
        # ``...`` abbreviates what follows it. A decision record quotes calls of either API, so
        # only its keywords are checked, and the old names it quotes are taken for the new.
        record = rel.startswith(RECORDS)
        renamed = renamed_keywords_of(api[call.func.id][0])
        # The keywords that are written out are checked even beside an unpacked argument
        for message in repeated_parameters(call.keywords, renamed):
            report.add(
                Finding(rel, number, "call", f"`{span}`: {call.func.id}: {message}"),
                Block(rel, number, span),
            )
        for keyword in call.keywords:
            if keyword.arg in renamed and not record:
                new = renamed[keyword.arg]
                report.add(
                    Finding(
                        rel,
                        number,
                        "renamed",
                        f"`{span}`: {call.func.id}({keyword.arg}=...) is deprecated: pass "
                        f"{new}=... (ADR 0003, decision 4)",
                    ),
                    Block(rel, number, span),
                )
        unpacked = any(isinstance(a, ast.Starred) for a in call.args) or any(
            k.arg is None for k in call.keywords
        )
        if unpacked or repeated_parameters(call.keywords, renamed):
            continue
        report.inline += 1
        concrete = leading_positional(call.args, until_ellipsis=True)
        keywords = {renamed.get(k.arg, k.arg): None for k in call.keywords if k.arg is not None}
        try:
            signature.bind_partial(*[None] * (0 if record else concrete), **keywords)
        except TypeError as exc:
            names = ", ".join(signature.parameters)
            report.add(
                Finding(rel, number, "call", f"`{span}`: {call.func.id}({names}): {exc}"),
                Block(rel, number, span),
            )
            continue
        prefix = positional_prefix(api[call.func.id][0])
        if prefix is None or concrete <= prefix or record:
            continue
        passed = positional_names(signature)[prefix:concrete]
        report.add(
            Finding(
                rel,
                number,
                "keyword",
                f"`{span}`: {call.func.id} takes {', '.join(passed)} by keyword from 3.0.0 "
                "(ADR 0003, decision 2)",
            ),
            Block(rel, number, span),
        )


def scan(root: Path = ROOT) -> Report:
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    api = public_api()
    report = Report()

    for path in pages(root):
        report.files += 1
        parsed = [(block, *parse(block.code)) for block in page_blocks(path, root)]
        bound: set[str] = set()
        for _, tree, is_stub, _ in parsed:
            if tree is not None and not is_stub:
                bound |= names_bound(tree)
        scope = Scope(public=implied_names(api, bound))
        stubs = StubChecker(api, report)
        for block, tree, is_stub, line_map in parsed:
            report.blocks += 1
            if block.skip_reason is not None:
                report.skipped.append((block.file, block.line, block.skip_reason))
                continue
            if tree is None:
                first = next((ln.strip() for ln in block.code.splitlines() if ln.strip()), "")
                report.unparsed.append((block.file, block.line, first[:70]))
                continue
            report.parsed += 1
            if is_stub:
                report.stubs += 1
                stubs.check(block, tree)
                continue
            lines = None if line_map is None else [block.line + n - 1 for n in line_map]
            stubs.listing(block, tree)
            BlockChecker(block, scope, report, lines).run(tree)
        if path.suffix == ".md":
            check_inline_calls(path, root, api, report)

    for path in sorted((root / "src" / PACKAGE).rglob("*.py")):
        for block, file_lines, module_name in docstring_blocks(path, root):
            report.blocks += 1
            report.docstrings += 1
            try:
                tree = ast.parse(block.code)
            except SyntaxError:
                report.unparsed.append((block.file, block.line, block.code.splitlines()[0][:70]))
                continue
            report.parsed += 1
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            seed = {name: obj for name, obj in vars(module).items() if is_ours(obj)}
            BlockChecker(block, Scope(seed), report, file_lines).run(tree)
    return report


def summary(report: Report) -> str:
    return (
        f"{report.blocks} code blocks ({report.blocks - report.docstrings} in "
        f"{report.files} pages, {report.docstrings} docstrings with skipped examples): "
        f"{report.parsed} parsed "
        f"({report.stubs} of them signature stubs), {len(report.unparsed)} not Python as "
        f"written, {len(report.skipped)} skipped by a marker.\n"
        f"Checked: {report.imports} imports, {report.calls} calls, "
        f"{report.attributes} attributes, {report.stub_signatures} stub signatures, "
        f"{report.listings} dataclass listings, {report.inline} inline calls.\n"
        f"Flagged: {len(report.findings)} findings in {report.flagged_blocks} blocks."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository to scan")
    parser.add_argument(
        "--verbose", action="store_true", help="list the blocks that were not checked"
    )
    args = parser.parse_args(argv)
    report = scan(args.root.resolve())

    for finding in sorted(report.findings, key=lambda f: (f.file, f.line)):
        print(finding)
    if args.verbose:
        for label, entries in (
            ("skipped by a marker", report.skipped),
            ("not Python as written", report.unparsed),
            ("stub of a name the scan could not place", report.unresolved_stubs),
        ):
            for file, line, text in entries:
                print(f"{file}:{line}: ({label}) {text}")
    print(summary(report))
    return 1 if report.findings else 0


if __name__ == "__main__":
    sys.exit(main())
