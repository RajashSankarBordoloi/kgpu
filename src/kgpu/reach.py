"""What a script reaches, from reading the code (never running it): the project files it imports, and the library
calls in the code it runs.

A project holds many scripts. Whether one of them uses both GPUs depends on what that script calls, not on what the
rest of the project contains, and importing a file that defines a setup function is not calling it. So this follows
the names a script uses: through its imports, re-exports (`from .x import y`, `import *`), functions and classes.

It is an estimate. Calls made through strings, config files or object attributes are not seen; a script then looks
like plain single-process code, which is the safe answer (it runs once, and the dashboard points out an idle GPU).
"""

from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath

from kgpu.packing import import_paths

_Def = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_SHELL_LINE = re.compile(r"^([ \t]*)[!%].*$", re.MULTILINE)  # a notebook's `!pip install x` and `%magic` lines
OUTPUT_NAME = re.compile(r"(^|[-_])(outputs?|out|save|logs?|logging|results?|runs?|cache)([-_]|$)", re.IGNORECASE)
_WRITES = re.compile(
    r"save|dump|write|^to_(csv|json|parquet|pickle|feather)$|^(makedirs|mkdir|FileHandler|urlretrieve)$"
)


@dataclass(frozen=True)
class Reach:
    files: tuple[str, ...]  # the entry and every project file it imports, directly or not
    calls: frozenset[str]  # library names called in the code that runs, e.g. "torch.distributed.init_process_group"
    options: frozenset[tuple[str, str]]  # text passed by keyword in that code, e.g. ("device_map", "auto")
    strings: frozenset[str]  # every string in that code, e.g. "LOCAL_RANK"
    written: frozenset[str]  # the strings among them that name something the code writes or downloads
    gives_gpus: bool  # it starts programs and chooses which GPU each of them sees (CUDA_VISIBLE_DEVICES)
    unparsed: tuple[str, ...]  # files this Python cannot parse; their code is not in `calls`


GPU_CHOICE = "CUDA_VISIBLE_DEVICES"
STARTERS = frozenset(
    {*(f"subprocess.{f}" for f in ("Popen", "run", "call", "check_call", "check_output", "getoutput")),
     "os.system", "os.popen", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell"}
)  # fmt: skip


@dataclass
class _Module:
    rel: str
    tree: ast.Module
    package: str  # dotted name of the folder, for relative imports
    defs: dict[str, _Def] = field(default_factory=dict)
    names: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (module, attribute or "")
    stars: list[str] = field(default_factory=list)  # modules imported with *
    imports: list[str] = field(default_factory=list)  # every module it imports, and `from` names (maybe modules)
    assigned: dict[str, list[ast.expr]] = field(default_factory=dict)  # variable -> every value it is given


@dataclass(frozen=True)
class _Ref:
    """What a name stands for: a project module (`rel`), something defined in it (`rel` + `name`), or a library
    name (`dotted`)."""

    rel: str = ""
    name: str = ""
    dotted: str = ""


class _Reader:
    def __init__(self, root: Path, files: Iterable[str], entry: str) -> None:
        self.root = root
        self.sources = {f for f in files if f.endswith(".py")}
        # The order Python searches in the job: the script's own folder, src/ of a src layout, the project folder.
        # Then the folders above the script, which scripts in tools/ or scripts/ often add to sys.path themselves.
        above = [p.as_posix() for p in PurePosixPath(entry).parents if p.as_posix() != "."]
        self.bases = list(dict.fromkeys([_parent(entry), *import_paths(self.sources), "", *above]))
        self.folders = {parent.as_posix() for f in self.sources for parent in PurePosixPath(f).parents}
        self.modules: dict[str, _Module | None] = {}
        self.unparsed: set[str] = set()

    def module(self, rel: str) -> _Module | None:
        if rel not in self.modules:
            self.modules[rel] = None  # also ends import cycles
            try:
                with warnings.catch_warnings():  # about the user's code (e.g. "\d" in a string): not kgpu's to print
                    warnings.simplefilter("ignore")
                    tree = ast.parse(self._source(rel))
            except (OSError, SyntaxError, ValueError, RecursionError):
                self.unparsed.add(rel)
                return None
            self.modules[rel] = self._index(rel, tree)
        return self.modules[rel]

    def _source(self, rel: str) -> str | bytes:
        source = (self.root / rel).read_bytes()
        if not rel.endswith(".ipynb"):
            return source  # bytes: Python reads the file's own encoding line
        from kgpu.job.bootstrap import notebook_script  # one conversion, shared with the job

        return _SHELL_LINE.sub(r"\1pass", notebook_script(source.decode("utf-8")))

    def _index(self, rel: str, tree: ast.Module) -> _Module:
        module = _Module(rel, tree, _parent(rel).replace("/", "."))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                module.imports += [alias.name for alias in node.names]
                for alias in node.names:
                    if alias.asname:
                        module.names[alias.asname] = (alias.name, "")
                    else:  # `import a.b` binds the name a
                        top = alias.name.split(".")[0]
                        module.names[top] = (top, "")
            elif isinstance(node, ast.ImportFrom):
                source = self._absolute(module, node)
                module.imports += [source, *(f"{source}.{alias.name}" for alias in node.names)]
                for alias in node.names:
                    if alias.name == "*":
                        module.stars.append(source)
                    else:
                        module.names[alias.asname or alias.name] = (source, alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        module.assigned.setdefault(target.id, []).append(node.value)
        for statement in _top_level(tree):
            if isinstance(statement, _DEFS):
                module.defs[statement.name] = statement
        return module

    @staticmethod
    def _absolute(module: _Module, node: ast.ImportFrom) -> str:
        """The imported module, a relative one marked with a leading "/" (its folder in the project)."""
        if not node.level:
            return node.module or ""
        folder = module.package.split(".") if module.package else []
        folder = folder[: len(folder) - (node.level - 1)] if node.level > 1 else folder
        return "/" + ".".join([*folder, *([node.module] if node.module else [])])

    def find(self, dotted: str) -> str | None:
        """The project file of a module name, or None for a library."""
        bases = [""] if dotted.startswith("/") else self.bases
        path = dotted.lstrip("/").replace(".", "/")
        for base in bases:
            stem = f"{base}/{path}".strip("/")
            for candidate in (f"{stem}/__init__.py", f"{stem}.py"):
                if candidate.lstrip("/") in self.sources:
                    return candidate.lstrip("/")
        return None

    def is_folder(self, dotted: str) -> bool:
        """A project folder without __init__.py is importable too (a namespace package)."""
        path = dotted.lstrip("/").replace(".", "/")
        bases = [""] if dotted.startswith("/") else self.bases
        return any(f"{base}/{path}".strip("/") in self.folders for base in bases)

    def member(self, module_name: str, attribute: str, depth: int = 0) -> _Ref | None:
        """What `attribute` of the module `module_name` is."""
        if depth > 20:
            return None
        rel = self.find(module_name)
        if rel is None:
            submodule = self.find(f"{module_name}.{attribute}")
            if submodule:
                return _Ref(rel=submodule)
            if module_name.startswith("/") or self.is_folder(module_name):
                return None
            return _Ref(dotted=f"{module_name}.{attribute}")
        found = self.lookup(rel, attribute, depth + 1)
        if found is None:
            submodule = self.find(f"{module_name}.{attribute}")
            found = _Ref(rel=submodule) if submodule else None
        return found

    def lookup(self, rel: str, name: str, depth: int = 0) -> _Ref | None:
        """What the bare name `name` is inside the file `rel`."""
        module = self.module(rel)
        if module is None or depth > 20:
            return None
        if name in module.defs:
            return _Ref(rel=rel, name=name)
        if name in module.names:
            source, attribute = module.names[name]
            if attribute:
                return self.member(source, attribute, depth + 1)
            target = self.find(source)
            return _Ref(rel=target) if target else _Ref(dotted=source)
        for star in module.stars:
            target = self.find(star)
            found = self.lookup(target, name, depth + 1) if target else None
            if found:
                return found
        return None

    def resolve(self, rel: str, node: ast.expr) -> _Ref | None:
        """What a name or a dotted expression (`utils.dist.setup`) is inside the file `rel`."""
        if isinstance(node, ast.Name):
            return self.lookup(rel, node.id)
        if not isinstance(node, ast.Attribute):
            return None
        owner = self.resolve(rel, node.value)
        if owner is None or owner.name:  # unknown, or an attribute of a class: the class is followed as a whole
            return None
        if owner.dotted:
            dotted = f"{owner.dotted}.{node.attr}"
            submodule = self.find(dotted)  # `import pkg.sub` with a pkg/ that has no __init__.py
            return _Ref(rel=submodule) if submodule else _Ref(dotted=dotted)
        found = self.lookup(owner.rel, node.attr)
        if found:
            return found
        path = PurePosixPath(owner.rel)
        if path.name != "__init__.py":
            return None
        submodule = self.find("/" + ".".join([*path.parent.parts, node.attr]))
        return _Ref(rel=submodule) if submodule else None

    def constant(self, rel: str, node: ast.expr) -> str | None:
        """The text of a string, or of a variable that is only ever assigned that one string in the file."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        module = self.module(rel)
        if not isinstance(node, ast.Name) or module is None:
            return None
        values = {
            value.value if isinstance(value, ast.Constant) else None for value in module.assigned.get(node.id, [])
        }
        value = values.pop() if len(values) == 1 else None
        return value if isinstance(value, str) else None

    def texts(self, rel: str, node: ast.AST) -> Iterator[str]:
        """The strings in an expression, and in what its variables are assigned in the file."""
        module = self.module(rel)
        for part in ast.walk(node):
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                yield part.value
            elif isinstance(part, ast.Name) and module:
                for value in module.assigned.get(part.id, []):
                    yield from (
                        c.value for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    )

    def written(self, rel: str, node: ast.AST) -> Iterator[str]:
        """The strings that `node` shows to be outputs: passed to a call that saves or downloads, or given to a
        variable, parameter or option with a name like output_dir."""
        labelled: list[tuple[str, ast.expr | None]] = []
        if isinstance(node, ast.Assign):
            labelled = [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            labelled = [(node.target.id, node.value)]
        elif isinstance(node, ast.arguments):
            positional = [*node.posonlyargs, *node.args]
            given = positional[len(positional) - len(node.defaults) :]
            labelled = [
                (a.arg, d) for a, d in zip([*given, *node.kwonlyargs], [*node.defaults, *node.kw_defaults], strict=True)
            ]
        elif isinstance(node, ast.Call):
            labelled = [(k.arg or "", k.value) for k in node.keywords]
        joined = [node.left, node.right] if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) else []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join":
            joined = node.args
        if joined:  # output_dir / "x.pt", os.path.join(args.output_dir, "x.pt")
            folder = joined[0]
            label = folder.attr if isinstance(folder, ast.Attribute) else getattr(folder, "id", "")
            labelled += [(label, part) for part in joined[1:]]
        for label, expression in labelled:
            if expression is not None and OUTPUT_NAME.search(label):
                yield from self.texts(rel, expression)
        if not isinstance(node, ast.Call):
            return
        function = node.func
        name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        options = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        values = [*node.args, *(k.value for k in node.keywords)]
        mode = [v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        writes = (
            bool(_WRITES.search(name))
            or (name == "open" and any(re.fullmatch(r"[rbt]*[wax][wabxt+]*", m) for m in mode))
            or (name == "add_argument" and any(OUTPUT_NAME.search(o.lstrip("-")) for o in options))
            or any(k.arg == "download" and getattr(k.value, "value", None) is True for k in node.keywords)
        )
        if writes:
            for part in [*values, *([function.value] if isinstance(function, ast.Attribute) else [])]:
                yield from self.texts(rel, part)

    def chooses_gpus(self, rel: str, node: ast.AST, own: set[int]) -> bool:
        """Whether `node` writes GPU_CHOICE into the environment of another program: a dict, or a command line. Setting
        it in os.environ chooses for the script itself. `own`: what was passed to os.environ.update()."""
        if isinstance(node, ast.Call):
            ref = self.resolve(rel, node.func)
            name = ref.dotted if ref else ""
            if name == "os.environ.update":
                own.update(id(argument) for argument in node.args)
                return False
            if name in STARTERS:
                return any(f"{GPU_CHOICE}=" in text for text in self.texts(rel, node))
            return any(k.arg == GPU_CHOICE for k in node.keywords)  # dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        if isinstance(node, ast.Dict):
            return id(node) not in own and any(isinstance(k, ast.Constant) and k.value == GPU_CHOICE for k in node.keys)
        for target in node.targets if isinstance(node, ast.Assign) else []:
            if isinstance(target, ast.Subscript) and getattr(target.slice, "value", None) == GPU_CHOICE:
                ref = self.resolve(rel, target.value)
                return ref is None or ref.dotted != "os.environ"
        return False

    def imported(self, rel: str) -> Iterator[str]:
        """The project files that `rel` imports, with the packages they are in (Python runs their __init__.py)."""
        module = self.module(rel)
        if module is None:
            return
        for name in module.imports:
            parts = name.split(".")
            for end in range(1, len(parts) + 1):
                target = self.find(".".join(parts[:end]))
                if target:
                    yield target


def reach(root: Path, files: Iterable[str], entry: str) -> Reach:
    """Follow the script `entry` through the project's files. Asked several times before a run, read once."""
    root = root.resolve()
    sources = sorted({entry, *(f for f in files if f.endswith(".py"))})
    return _reach(root, tuple((f, *_stamp(root / f)) for f in sources), entry)


def _stamp(path: Path) -> tuple[int, int]:
    """Changes when the file does."""
    try:
        found = path.stat()
    except OSError:
        return 0, 0
    return found.st_mtime_ns, found.st_size


@lru_cache(maxsize=2)
def _reach(root: Path, stamped: tuple[tuple[str, int, int], ...], entry: str) -> Reach:
    files = [f for f, _, _ in stamped if f.endswith(".py")]
    reader = _Reader(root, files, entry)
    reader.sources.add(entry)
    reached: dict[str, None] = {}
    queue = [entry]
    while queue:
        rel = queue.pop()
        if rel not in reached:
            reached[rel] = None
            queue.extend(reader.imported(rel))

    calls: set[str] = set()
    options: set[tuple[str, str]] = set()
    strings: set[str] = set()
    written: set[str] = set()
    seen: set[tuple[str, str]] = set()
    chooses, own = False, set[int]()
    work: list[tuple[str, ast.AST]] = []
    script = reader.module(entry)
    if script:
        work.append((entry, script.tree))
    for rel in reached:  # importing a file runs its top-level code, but not the functions it defines
        module = reader.module(rel) if rel != entry else None
        if module:
            work += [(rel, s) for s in _top_level(module.tree) if not isinstance(s, (*_DEFS, ast.If, ast.Try))]
    while work:
        rel, tree = work.pop()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name | ast.Attribute):
                ref = reader.resolve(rel, node)
                if ref and ref.name and (ref.rel, ref.name) not in seen:
                    seen.add((ref.rel, ref.name))
                    target = reader.module(ref.rel)
                    if target:
                        work.append((ref.rel, target.defs[ref.name]))
            called = [node.func] if isinstance(node, ast.Call) else node.bases if isinstance(node, ast.ClassDef) else []
            for expression in called:
                ref = reader.resolve(rel, expression)
                if ref and ref.dotted:
                    calls.add(ref.dotted)
                elif ref is None and isinstance(expression, ast.Attribute):
                    calls.add(f"?.{expression.attr}")  # a method of an object that is not known, e.g. self.dist.x()
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
            written.update(reader.written(rel, node))
            chooses = chooses or reader.chooses_gpus(rel, node, own)
            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    value = reader.constant(rel, keyword.value)
                    if keyword.arg and value is not None:
                        options.add((keyword.arg, value))
    return Reach(
        tuple(sorted(reached)),
        frozenset(calls),
        frozenset(options),
        frozenset(strings),
        frozenset(written),
        chooses and bool(calls & STARTERS),
        tuple(sorted(reader.unparsed)),
    )


def _parent(rel: str) -> str:
    parent = PurePosixPath(rel).parent.as_posix()
    return "" if parent == "." else parent


def _top_level(tree: ast.Module) -> Iterator[ast.stmt]:
    """A module's own statements, looking inside top-level `if` and `try` blocks (optional imports, fallbacks)."""
    queue: list[ast.stmt] = list(tree.body)
    while queue:
        statement = queue.pop(0)
        yield statement
        if isinstance(statement, ast.If):
            queue += [] if _is_main_guard(statement) else [*statement.body, *statement.orelse]
        elif isinstance(statement, ast.Try):
            handlers = [s for h in statement.handlers for s in h.body]
            queue += [*statement.body, *handlers, *statement.orelse, *statement.finalbody]


def _is_main_guard(statement: ast.If) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(statement.test))
