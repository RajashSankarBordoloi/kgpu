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
import functools
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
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
# Settings and notes of coding assistants. Not sent as code unless `send` names them; as data (--data) they go along.
TOOL_DIRS = frozenset({".claude", ".codex", ".cursor", ".gemini", ".remember", ".windsurf"})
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


def _no_code(rel: str) -> bool:
    """Not sent with the code: what is never sent, and the folders of other tools."""
    return excluded(rel) or not TOOL_DIRS.isdisjoint(rel.split("/")[:-1])


GIT_TIMEOUT_S = 120
# Set by git for the hooks and aliases it starts: they would make it answer for another repository.
GIT_PLACES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX",
              "GIT_NAMESPACE")  # fmt: skip


def _git(folder: Path | str, *args: str) -> str | None:
    """What git says there, or None if it is not installed or answers with an error."""
    env = {name: value for name, value in os.environ.items() if name not in GIT_PLACES}
    try:
        out = subprocess.run(["git", *args], cwd=folder, env=env, capture_output=True, check=True,
                             timeout=GIT_TIMEOUT_S).stdout  # fmt: skip
    except subprocess.TimeoutExpired:
        raise UsageError(f"git did not answer within {GIT_TIMEOUT_S // 60} minutes, so kgpu cannot tell which files "
                         f"stay here ({folder}).", "Try `git status` there.") from None  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return out.decode("utf-8", "replace")


def in_repository(root: Path) -> bool:
    """Whether a git repository says what is ignored here: the project's own, or one around it (below the home folder,
    as in find_project_root). Not one that git cannot read, and not one that ignores the project as a whole: its rules
    say nothing about the files in it."""
    root, home = root.resolve(), _home()
    for d in (root, *root.parents):
        if d == home:
            return False
        if (d / ".git").exists():
            inside = _git(root, "rev-parse", "--show-prefix")  # "" at the top of the repository
            if not inside or not inside.strip():
                return inside is not None
            return _git(root, "check-ignore", "--no-index", "-q", ".") is None
    return False


def _ls_files(root: Path, *options: str) -> list[str] | None:
    """`git ls-files` with git's own reading of .gitignore. It needs a repository; where there is none, an empty one
    elsewhere stands in, and nothing is written into the project. None: nothing is ignored, or git does not run on this
    computer. It is not even started without need: on a Mac without git that opens a window."""
    command = ("ls-files", *options, "--exclude-standard", "-z")
    out = _git(root, *command) if in_repository(root) else None
    if out is None and _gitignore(root):
        try:
            with tempfile.TemporaryDirectory(prefix="kgpu-git-", ignore_cleanup_errors=True) as empty:
                if _git(empty, "init", "-q", "--bare", "--template=", empty) is not None:
                    out = _git(root, f"--git-dir={empty}", "--work-tree=.", *command)
        except OSError:  # no place for temporary files
            return None
    return None if out is None else [name for name in out.split("\0") if name]


def _git_files(root: Path) -> list[str] | None:
    """Tracked + untracked-not-ignored files, as git itself decides. None as in _ls_files."""
    listed = _ls_files(root, "--cached", "--others")
    if listed is None:
        return None
    files: list[str] = []
    for rel in listed:
        if (root / rel).is_file():
            files.append(rel)
        elif (root / rel / ".git").exists():  # a submodule or a clone: git names only its folder
            folder, inside = rel.rstrip("/"), _git_files(root / rel)
            files += _walk(root, folder) if inside is None else [f"{folder}/{f}" for f in inside]
    return files


def _project_files(root: Path) -> list[str] | None:
    """The files that git does not ignore. None: nothing is ignored."""
    files = _git_files(root)
    if files is None and (rules := _gitignore(root)):
        raise UsageError(
            f"{rules} says which files stay on this computer, but only git can read it, and git does not run here.",
            'Install git (https://git-scm.com), or name in kgpu.toml what to send, such as send = ["train.py", "src"]: '
            "kgpu then sends all that is in these folders.",
        )
    return files


def _asks_for_more(gitignore: Path) -> bool:
    """Whether it lists anything besides folders that kgpu never sends, as the one from `kgpu init` does not."""
    try:
        lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return gitignore.exists()
    known = {f"{folder}/" for folder in EXCLUDED_DIRS}
    return any(line.strip() and not line.startswith("#") and line.strip() not in known for line in lines)


def _gitignore(root: Path) -> str:
    """The first .gitignore that changes what is sent from the project, or ""."""
    root, home = root.resolve(), _home()
    for folder, folders, names in os.walk(root):
        folders[:] = sorted(d for d in folders if d not in EXCLUDED_DIRS)
        if ".gitignore" in names and _asks_for_more(Path(folder) / ".gitignore"):
            return (Path(folder) / ".gitignore").relative_to(root).as_posix()
    above = [d for d in (root, *root.parents) if home is None or not home.is_relative_to(d)]
    top = next((i for i, d in enumerate(above) if (d / ".git").exists()), 0)  # the repository around it
    return next((str(d / ".gitignore") for d in above[1 : top + 1] if _asks_for_more(d / ".gitignore")), "")


def ignored_files(root: Path) -> Iterator[str]:
    """Files git ignores, without those kgpu never sends anyway (environments, caches, credentials)."""
    items = _ls_files(root, "--others", "--ignored", "--directory") or []
    folders_named = {item for item in items if item.endswith("/")}
    for item in items:  # git can name a folder and also the files in it
        if any(f"{parent.as_posix()}/" in folders_named for parent in PurePosixPath(item).parents):
            continue
        if excluded(f"{item}x" if item.endswith("/") else item):
            continue
        if not item.endswith("/"):
            yield item
            continue
        for folder, folders, names in os.walk(root / item):  # git names a fully ignored folder, not its files
            base = Path(folder).relative_to(root).as_posix()
            folders[:] = sorted(d for d in folders if not excluded(f"{base}/{d}/x"))
            yield from (f"{base}/{name}" for name in sorted(names) if not excluded(f"{base}/{name}"))


_Judge = Callable[[str], bool]  # of a path from the project folder


def tool_files(root: Path) -> Iterator[str]:
    """Files in the folders of other tools (TOOL_DIRS), which are not sent."""
    for folder, folders, names in os.walk(root):
        folders[:] = sorted(d for d in folders if d not in EXCLUDED_DIRS)
        inside = Path(folder).relative_to(root)
        if not TOOL_DIRS.isdisjoint(inside.parts):
            yield from (rel for name in sorted(names) if not excluded(rel := (inside / name).as_posix()))


def _walk(
    root: Path, base: str = "", keep: _Judge = lambda rel: True, elsewhere: _Judge = lambda rel: False
) -> list[str]:
    """Files below root/base, without caches, environments and credentials. A folder listed on purpose may itself have
    such a name (outputs/3-train): only what is inside it is judged. `elsewhere`: goes to Kaggle another way, so its
    size does not count."""
    found: list[str] = []
    total = 0  # stop as soon as the files are too big, rather than list (and later read) all of them
    top = root / base if base else root
    for folder, folders, names in os.walk(top):
        inside = Path(folder).relative_to(top)
        folders[:] = sorted(
            d
            for d in folders
            if d not in EXCLUDED_DIRS | TOOL_DIRS and keep(_join(base, (inside / d).as_posix()) + "/")
        )
        for name in names:
            rel = _join(base, (inside / name).as_posix())
            if _no_code((inside / name).as_posix()) or not keep(rel):
                continue
            if not elsewhere(rel):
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


def _leaves_out(name: str, pattern: str) -> bool:
    """A pattern after "!" is about folders too: "!data*" leaves out data/ with all that is in it."""
    parts = name.split("/")
    return any(matches("/".join(parts[:end]), pattern) for end in range(1, len(parts) + 1))


_WILD = re.compile(r"[*?\[]")
IGNORED_SHOWN = 3  # files named in a message
MAX_LISTED = 50_000  # ignored files looked at; a folder of a million images is not read to the end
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


def _in_folder(root: Path, folder: str, listed: list[str] | None, elsewhere: _Judge) -> list[str]:
    """A folder named in `send`: what git lists in it, or if git ignores the folder, all of it."""
    known = [f for f in listed or [] if f.startswith(f"{folder}/")]
    if not known and (root / folder / ".git").exists():
        known = [f"{folder}/{f}" for f in _git_files(root / folder) or []]  # a clone of its own
    if known:
        return [f for f in known if not _no_code(f[len(folder) + 1 :])]
    return _walk(root, folder, elsewhere=elsewhere)


def _sendable(root: Path, listed: list[str] | None, keep: _Judge, elsewhere: _Judge) -> list[str]:
    """What can go along of the files that git lists, or of all files if nothing is ignored."""
    if listed is None:
        return _walk(root, keep=keep, elsewhere=elsewhere)
    files = [f for f in listed if not _no_code(f) and keep(f)]
    if not (root / ".git").exists():  # a folder that is no project can be endless: say so now, not after reading it
        total = 0
        for i, rel in enumerate(files):
            if not elsewhere(rel):
                with contextlib.suppress(OSError):
                    total += (root / rel).stat().st_size
            if total > MAX_TOTAL_BYTES:
                raise _too_big(root, files[: i + 1])
    return files


def kept_out(root: Path, send: Iterable[str]) -> _Judge:
    """Whether an entry of `send` with a "!" keeps a file or folder out."""
    entries = [_listed_path(root, text[1:]) for text in send if text.startswith("!")]
    judges = [(path, _leaves_out if _is_pattern(root, path) else _below) for path in entries]
    return lambda name: any(judge(name.rstrip("/"), path) for path, judge in judges)


def _choose(root: Path, send: tuple[str, ...], elsewhere: _Judge) -> set[str]:
    """What `send` in kgpu.toml asks for. Entries that start with "!" are left out; if there are only such entries,
    everything else is sent. `elsewhere`: what goes to Kaggle another way."""
    left_out = [(text, _listed_path(root, text[1:])) for text in send if text.startswith("!")]
    asked = [(text, _listed_path(root, text)) for text in send if not text.startswith("!")] or [(".", ".")]
    for text, path in left_out:  # a slip here would send what was meant to stay
        if not _is_pattern(root, path) and not (root / path).exists():
            raise UsageError(f"send in kgpu.toml: there is no {text[1:]!r} to leave out.", SEND_HINT)

    out = kept_out(root, send)
    git_files = functools.cache(lambda: _git_files(root))
    project_files = functools.cache(lambda: _project_files(root))
    files: set[str] = set()
    for text, path in asked:
        if path == "." or _is_pattern(root, path):

            def hit(name: str, pattern: str = path) -> bool:
                return not out(name) and (name.endswith("/") or pattern == "." or matches(name, pattern))

            found = _sendable(root, project_files(), hit, elsewhere)
        elif (root / path).is_file():
            if any(fnmatch.fnmatch(path.rsplit("/", 1)[-1], secret) for secret in SECRET_PATTERNS):
                raise UsageError(f"send in kgpu.toml: kgpu never sends {path}, because such files hold credentials.",
                                 "Pass a token to the job with --secret NAME.")  # fmt: skip
            found = [path]
        else:
            found = _in_folder(root, path, git_files(), elsewhere) if (root / path).is_dir() else []
        if not found:
            ignored = [f for f in ignored_files(root) if hit(f)] if _is_pattern(root, path) else []
            raise _only_ignored(text, ignored) if ignored else UsageError(
                f"send in kgpu.toml: {text!r} matches no file.", SEND_HINT)  # fmt: skip
        files.update(f for f in found if not out(f))
    return files


def idle_exclusions(root: Path, send: Iterable[str]) -> list[str]:
    """Patterns such as "!notes*" that nothing in the project matches: a slip, or meant for files that come later. A
    name without a pattern stops the run instead (_choose)."""
    texts = [text for text in send if text.startswith("!")]
    patterns = {text: path for text in texts if _is_pattern(root, path := _listed_path(root, text[1:]))}
    seen = 0
    for folder, folders, names in os.walk(root):
        if not patterns or seen > MAX_LISTED:
            return []
        folders[:] = [d for d in folders if d not in EXCLUDED_DIRS]
        inside = Path(folder).relative_to(root)
        for name in (*folders, *names):
            seen += 1
            path = (inside / name).as_posix()
            patterns = {text: pattern for text, pattern in patterns.items() if not matches(path, pattern)}
    return list(patterns)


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
    skipped = tuple(
        f"{d.resolve().relative_to(root.resolve()).as_posix()}/"
        for d in skip
        if d.resolve().is_relative_to(root.resolve())
    )

    def elsewhere(name: str) -> bool:
        return name.startswith(skipped)

    files = (
        _choose(root, send, elsewhere)
        if send
        else set(_sendable(root, _project_files(root), lambda name: True, elsewhere))
    )
    files = {f for f in files if not elsewhere(f)}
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
