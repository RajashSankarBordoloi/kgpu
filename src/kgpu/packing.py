"""Turn a local project into the script Kaggle runs.

A project is zipped deterministically (sorted names, fixed timestamps), so the same files always give the same
SHA-256: that hash identifies the code in run records and manifests. The pushed script is the job config, the
zip as base64, the runtime helpers and the bootstrap. Kaggle accepts at most 1,048,576 UTF-16 code units of
script (measured to the exact unit), which leaves room for about 0.75 MB of zipped code.
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
import tomllib
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any

from kgpu.errors import UsageError
from kgpu.protocol import config_line

KAGGLE_SCRIPT_LIMIT = 1_048_576  # UTF-16 code units; 1,048,577 is rejected
MAX_TOTAL_BYTES = 200 * 1024 * 1024
PROJECT_MARKERS = ("kgpu.toml", "pyproject.toml", ".git")

EXCLUDED_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__", ".kgpu", "outputs", "node_modules",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints", ".idea", ".vscode",
        "wandb", "mlruns", "lightning_logs",
    }
)  # fmt: skip
# Never shipped, even if listed by git: credentials and private keys.
SECRET_PATTERNS = ("kaggle.json", "access_token", "access_token.txt", ".env", ".env.*", "*.pem", "*.key", "id_rsa*")
EXCLUDED_FILE_PATTERNS = ("*.pyc", "*.pyo", ".DS_Store", "Thumbs.db", *SECRET_PATTERNS)

RUNTIME_MODULES = ("__init__.py", "protocol.py", "metrics.py", "ckpt.py")  # shipped verbatim: `import kgpu` in jobs
# Shipped with runs only; installed apart from the package (bootstrap.install_runtime)
WATCH_MODULES = ("job/usage.py", "job/started.py")


@dataclass(frozen=True)
class Bundle:
    root: Path
    files: tuple[str, ...]  # POSIX paths relative to root
    zip_bytes: bytes
    sha256: str
    file_hashes: dict[str, str]  # path -> sha256 of the file content
    size: int = 0  # bytes of the files themselves

    @property
    def raw_bytes(self) -> int:
        return len(self.zip_bytes)


NOT_A_PROJECT_HINT = "cd into your project's folder first, or start one with `kgpu init my-project`."


def _home() -> Path | None:
    try:
        return Path.home().resolve()
    except RuntimeError:  # no home folder could be determined
        return None


def check_project_folder(root: Path) -> None:
    """Refuse the folders that are never a project: kgpu would read, and upload, everything below them."""
    root = root.resolve()
    if root == _home():
        raise UsageError(f"{root} is your home folder, not a project: kgpu would send everything in it.",
                         NOT_A_PROJECT_HINT)  # fmt: skip
    if root.parent == root:
        raise UsageError(f"{root} is the top of a drive, not a project: kgpu would send everything on it.",
                         NOT_A_PROJECT_HINT)  # fmt: skip


def find_project_root(start: Path) -> Path:
    """Nearest directory at or above `start` holding kgpu.toml, pyproject.toml or .git; else `start` itself.
    The search stops below the home folder: a dotfiles repository makes it look like a project, and it is not."""
    start = start.resolve()
    home = _home()
    for d in (start, *start.parents):
        if d == home:
            break
        if any((d / marker).exists() for marker in PROJECT_MARKERS):
            return d
    return start


def excluded(rel: str) -> bool:
    """Never sent anywhere (code or data): caches, VCS folders, secrets."""
    parts = rel.split("/")
    if any(p in EXCLUDED_DIRS for p in parts[:-1]):
        return True
    return any(fnmatch.fnmatch(parts[-1], pat) for pat in EXCLUDED_FILE_PATTERNS)


def _git_files(root: Path) -> list[str] | None:
    """Tracked + untracked-not-ignored files, as git itself decides (exact .gitignore semantics)."""
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    files: list[str] = []
    for rel in out.decode("utf-8", "replace").split("\0"):
        if rel and (root / rel).is_file():
            files.append(rel)
        elif rel and (root / rel / ".git").exists():  # a submodule or a clone: git names only its folder
            files += [f"{rel.rstrip('/')}/{f}" for f in _git_files(root / rel) or []]
    return files


def ignored_files(root: Path) -> Iterator[str]:
    """Files git ignores, without those kgpu never sends anyway (environments, caches, credentials)."""
    if not (root / ".git").exists():
        return
    try:
        out = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return
    items = out.decode("utf-8", "replace").split("\0")
    folders_named = {item for item in items if item.endswith("/")}
    for item in items:  # git can name a folder and also the files in it
        if any(f"{parent.as_posix()}/" in folders_named for parent in PurePosixPath(item).parents):
            continue
        if not item or excluded(f"{item}x" if item.endswith("/") else item):
            continue
        if not item.endswith("/"):
            yield item
            continue
        for folder, folders, names in os.walk(root / item):  # git names a fully ignored folder, not its files
            base = Path(folder).relative_to(root).as_posix()
            folders[:] = sorted(d for d in folders if not excluded(f"{base}/{d}/x"))
            yield from (f"{base}/{name}" for name in sorted(names) if not excluded(f"{base}/{name}"))


def _walk(root: Path, base: str = "", keep: Callable[[str], bool] = lambda rel: True) -> list[str]:
    """Files below root/base, without caches, environments and credentials. A folder listed on purpose may itself have
    such a name (outputs/3-train): only what is inside it is judged."""
    found: list[str] = []
    total = 0  # stop as soon as the files are too big, rather than list (and later read) all of them
    top = root / base if base else root
    for folder, folders, names in os.walk(top):
        inside = Path(folder).relative_to(top)
        folders[:] = sorted(
            d for d in folders if d not in EXCLUDED_DIRS and keep(_join(base, (inside / d).as_posix()) + "/")
        )
        for name in names:
            rel = _join(base, (inside / name).as_posix())
            if excluded((inside / name).as_posix()) or not keep(rel):
                continue
            with contextlib.suppress(OSError):  # e.g. a broken link: reading it later reports the problem
                total += os.path.getsize(os.path.join(folder, name))
            found.append(rel)
            if total > MAX_TOTAL_BYTES:
                raise _too_big(root, found)
    return found


def _join(base: str, rel: str) -> str:
    return f"{base}/{rel}" if base else rel


def matches(name: str, pattern: str) -> bool:
    """A pattern without "/" is about the file's name, in any folder ("*.pt"); one with "/" about the whole path."""
    return fnmatch.fnmatchcase(name if "/" in pattern else name.rsplit("/", 1)[-1], pattern)


_WILD = re.compile(r"[*?\[]")
IGNORED_SHOWN = 3  # files named in a message
SEND_HINT = 'Paths start at the project folder, as in send = ["src", "configs/*.yaml", "!notes"]. See: kgpu files'


def _as_on_disk(root: Path, path: str) -> str:
    """The path with the capital letters its folders and file really have. Windows and macOS accept any, and so the
    folders are read: asking the system for the real path does not correct the letters on macOS."""
    here, found = root, []
    for part in path.split("/"):
        try:
            names = os.listdir(here)
        except OSError:
            return path
        real = part if part in names else next((n for n in names if n.lower() == part.lower()), None)
        if real is None:
            return path
        found.append(real)
        here = here / real
    return "/".join(found)


def _listed_path(root: Path, text: str) -> str:
    """An entry of `send` as a path from the project folder, spelled as on the disk (Kaggle's Linux minds the case)."""
    path = re.sub(r"^(\./)+", "", text.strip().replace("\\", "/")).rstrip("/") or "."
    if path.startswith(("/", "~")) or ":" in path or ".." in path.split("/"):
        raise UsageError(f"send in kgpu.toml: {text!r} is not inside the project folder.", SEND_HINT)
    if path == "." or _is_pattern(root, path):
        return path
    return _as_on_disk(root, path)


def _is_pattern(root: Path, path: str) -> bool:
    return bool(_WILD.search(path)) and not (root / path).exists()  # a folder can be called "[old]"


def _below(name: str, path: str) -> bool:
    return name == path or name.startswith(f"{path}/")


def _in_folder(root: Path, folder: str, listed: list[str] | None) -> list[str]:
    """A folder named in `send`: what git lists in it, or if git ignores the folder, all of it."""
    known = [f for f in listed or [] if f.startswith(f"{folder}/")]
    if not known:
        known = [f"{folder}/{f}" for f in _git_files(root / folder) or []]  # a clone of its own
    if known:
        return [f for f in known if not excluded(f[len(folder) + 1 :])]
    return _walk(root, folder)


def _choose(root: Path, send: tuple[str, ...]) -> set[str]:
    """What `send` in kgpu.toml asks for. Entries that start with "!" are left out; if there are only such entries,
    everything else is sent."""
    left_out = [(text, _listed_path(root, text[1:])) for text in send if text.startswith("!")]
    asked = [(text, _listed_path(root, text)) for text in send if not text.startswith("!")] or [(".", ".")]
    for text, path in left_out:  # a slip here would send what was meant to stay
        if not _is_pattern(root, path) and not (root / path).exists():
            raise UsageError(f"send in kgpu.toml: there is no {text[1:]!r} to leave out.", SEND_HINT)

    def stays(name: str) -> bool:
        plain = name.rstrip("/")
        return not any(matches(plain, p) if _is_pattern(root, p) else _below(plain, p) for _, p in left_out)

    listed = _git_files(root)
    files: set[str] = set()
    for text, path in asked:
        if path == "." or _is_pattern(root, path):

            def hit(name: str, pattern: str = path) -> bool:
                return stays(name) and (name.endswith("/") or pattern == "." or matches(name, pattern))

            found = _walk(root, keep=hit) if listed is None else [f for f in listed if not excluded(f) and hit(f)]
        elif (root / path).is_file():
            if any(fnmatch.fnmatch(path.rsplit("/", 1)[-1], secret) for secret in SECRET_PATTERNS):
                raise UsageError(f"send in kgpu.toml: kgpu never sends {path}, because such files hold credentials.",
                                 "Pass a token to the job with --secret NAME.")  # fmt: skip
            found = [path]
        else:
            found = _in_folder(root, path, listed) if (root / path).is_dir() else []
        if not found:
            ignored = [f for f in ignored_files(root) if hit(f)] if _is_pattern(root, path) else []
            raise _only_ignored(text, ignored) if ignored else UsageError(
                f"send in kgpu.toml: {text!r} matches no file.", SEND_HINT)  # fmt: skip
        files.update(f for f in found if stays(f))
    return files


def _only_ignored(text: str, files: list[str]) -> UsageError:
    """A pattern never picks up what git ignores: that is often private, or too big. A name does, being no accident."""
    more = f" and {len(files) - IGNORED_SHOWN} more" if len(files) > IGNORED_SHOWN else ""
    return UsageError(
        f"send in kgpu.toml: {text!r} matches only files that git ignores: {', '.join(files[:IGNORED_SHOWN])}{more}.",
        f'Name them one by one, such as "{files[0]}", or name their folder if git ignores all of it.',
    )


def collect_files(
    root: Path, skip: tuple[Path, ...] = (), send: tuple[str, ...] = (), also: tuple[str, ...] = ()
) -> list[str]:
    """Project files to send as code. `skip`: folders sent another way (--data uploads), left out here. `send`: the
    user's choice (kgpu.toml). `also`: files the run cannot do without, such as the script itself."""
    if send:
        files = _choose(root, send)
    else:
        listed = _git_files(root)
        files = set(_walk(root) if listed is None else [f for f in listed if not excluded(f)])
    skipped = tuple(
        f"{d.resolve().relative_to(root.resolve()).as_posix()}/"
        for d in skip
        if d.resolve().is_relative_to(root.resolve())
    )
    files = {f for f in files if not f.startswith(skipped)}
    return sorted(files | {f for f in also if (root / f).is_file()})


def _too_big(root: Path, files: Iterable[str]) -> UsageError:
    sizes: list[tuple[int, str]] = []
    for rel in files:
        with contextlib.suppress(OSError):
            sizes.append(((root / rel).stat().st_size, rel))
    largest = ", ".join(f"{rel} ({size / 2**20:.0f} MB)" for size, rel in sorted(sizes, reverse=True)[:3])
    return UsageError(
        f"The project is over {MAX_TOTAL_BYTES // 2**20} MB of files. Largest: {largest}.",
        'Send data with --data, or say in kgpu.toml what to send, such as send = ["!checkpoints"].',
    )


def build_bundle(
    root: Path, skip: tuple[Path, ...] = (), send: tuple[str, ...] = (), also: tuple[str, ...] = ()
) -> Bundle:
    check_project_folder(root)
    files = collect_files(root, skip, send, also)
    if not files:
        raise UsageError(f"No files to send in {root}.")
    total = 0
    hashes: dict[str, str] = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            data = (root / rel).read_bytes()
            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise _too_big(root, files)
            hashes[rel] = hashlib.sha256(data).hexdigest()
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data, compresslevel=9)
    blob = buf.getvalue()
    return Bundle(root, tuple(files), blob, hashlib.sha256(blob).hexdigest(), hashes, total)


def utf16_units(text: str) -> int:
    """Length as Kaggle counts it: UTF-16 code units (characters outside the BMP count twice)."""
    return len(text.encode("utf-16-le")) // 2


def runtime_sources() -> dict[str, str]:
    pkg = resources.files("kgpu")
    return {name: (pkg / name).read_text(encoding="utf-8") for name in RUNTIME_MODULES}


def render_job_script(config: dict[str, Any], payload_b64: str) -> str:
    protocol = resources.files("kgpu").joinpath("protocol.py").read_text(encoding="utf-8")
    watching = {name: (resources.files("kgpu") / name).read_text(encoding="utf-8") for name in WATCH_MODULES}
    runtime = {**runtime_sources(), **watching}
    bootstrap = resources.files("kgpu.job").joinpath("bootstrap.py").read_text(encoding="utf-8")
    # Values travel as JSON text inside Python string literals (repr), then json.loads (see protocol.config_line).
    header = (
        "# Generated by kgpu: your project, packed. Edit your local files instead of this script.\n"
        "import json as _kgpu_json\n"
        f"{config_line(config)}\n"
        f"KGPU_RUNTIME = _kgpu_json.loads({json.dumps(runtime, sort_keys=True)!r})\n"
        f'KGPU_PAYLOAD = "{payload_b64}"\n\n'
    )
    # protocol.py first, so the bootstrap's protocol names exist; the `from __future__` lines are dropped because
    # Python only allows them at the very top of a file.
    return header + _strip_future(protocol) + "\n" + _strip_future(bootstrap)


def _strip_future(source: str) -> str:
    return "\n".join(line for line in source.splitlines() if not line.startswith("from __future__ import"))


def inline_script(config: dict[str, Any], bundle: Bundle, headroom: int = 0) -> str | None:
    """The full script with the code inline, or None when it would exceed Kaggle's size limit. `headroom` keeps
    room for a later rewrite of the config line (a chained run's job pushes its successor with a larger config)."""
    script = render_job_script(config, base64.b64encode(bundle.zip_bytes).decode("ascii"))
    return script if utf16_units(script) + headroom <= KAGGLE_SCRIPT_LIMIT else None


_SLUG_BAD = re.compile(r"[^a-z0-9]+")


def notebook_slug(project_name: str) -> str:
    """kgpu-<project>, lowercase letters, digits and single dashes (Kaggle derives slugs from titles this way)."""
    core = _SLUG_BAD.sub("-", project_name.lower()).strip("-") or "project"
    return f"kgpu-{core}"[:50].rstrip("-")


def pyproject_dependencies(root: Path) -> list[str] | None:
    """What pyproject.toml's [project] table lists under dependencies, installed in the job with pip (no build: a
    build of the project itself fails for common layouts, e.g. `uv init --app` with several top-level folders).
    None when the dependencies are dynamic: only the build backend knows them."""
    path = root / "pyproject.toml"
    if not path.is_file():
        return []
    with path.open("rb") as fh:
        project = tomllib.load(fh).get("project")
    if not isinstance(project, dict):
        return []
    if "dependencies" in (project.get("dynamic") or []):
        return None
    return [str(d) for d in project.get("dependencies") or []]


def import_paths(files: Iterable[str]) -> list[str]:
    """Folders to put on the job's import path ahead of the project folder: src/ for a src layout (packages in
    src/<name>/). Not when src/ is itself a package (`from src.models import Net`): its modules would then also
    be importable on their own and could shadow installed packages."""
    names = set(files)
    if "src/__init__.py" not in names and any(re.fullmatch(r"src/[^/]+/__init__\.py", f) for f in names):
        return ["src"]
    return []


_MODULE_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


def module_entry(files: Iterable[str], module: str, paths: Iterable[str] = ()) -> str:
    """The project file `python -m module` runs: a/b.py, else a/b/__main__.py, in the project folder and then in
    each import path (src/ for a src layout)."""
    if not _MODULE_NAME.fullmatch(module):
        raise UsageError(f"{module} is not a module name.", "Give it as you would to `python -m`, e.g. -m pkg.train")
    names = set(files)
    rel = module.replace(".", "/")
    tried = []
    for base in ("", *paths):
        for candidate in (f"{rel}.py", f"{rel}/__main__.py"):
            path = f"{base}/{candidate}" if base else candidate
            if path in names:
                return path
            tried.append(path)
    raise UsageError(f"No module {module} in the project (looked for {', '.join(tried)}).",
                     "Give the module as you would to `python -m` from the project folder.")  # fmt: skip
