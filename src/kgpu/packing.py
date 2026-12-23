"""Turn a local project into the script Kaggle runs.

A project is zipped deterministically (sorted names, fixed timestamps), so the same files always give the same
SHA-256: that hash identifies the code in run records and manifests. The pushed script is the job config, the
zip as base64, the runtime helpers and the bootstrap. Kaggle accepts at most 1,048,576 UTF-16 code units of
script (measured to the exact unit during research), which leaves room for about 0.75 MB of zipped code.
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
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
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
USAGE_MODULE = "job/usage.py"  # shipped with runs only; installed apart from the package (bootstrap.install_runtime)


@dataclass(frozen=True)
class Bundle:
    root: Path
    files: tuple[str, ...]  # POSIX paths relative to root
    zip_bytes: bytes
    sha256: str
    file_hashes: dict[str, str]  # path -> sha256 of the file content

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


def collect_files(root: Path, skip: tuple[Path, ...] = ()) -> list[str]:
    """Project files to send as code. `skip`: folders sent another way (--data uploads), left out here."""
    candidates = _git_files(root)
    if candidates is None:
        candidates = []
        total = 0  # stop as soon as the folder is too big, rather than list (and later read) all of it
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
            for name in filenames:
                rel = Path(dirpath, name).relative_to(root).as_posix()
                if excluded(rel):
                    continue
                with contextlib.suppress(OSError):  # e.g. a broken link: reading it later reports the problem
                    total += os.path.getsize(os.path.join(dirpath, name))
                candidates.append(rel)
                if total > MAX_TOTAL_BYTES:
                    raise _too_big(root, candidates)
    skipped = tuple(
        f"{d.resolve().relative_to(root.resolve()).as_posix()}/"
        for d in skip
        if d.resolve().is_relative_to(root.resolve())
    )
    return sorted(p for p in candidates if not excluded(p) and not p.startswith(skipped))


def _too_big(root: Path, files: Iterable[str]) -> UsageError:
    sizes: list[tuple[int, str]] = []
    for rel in files:
        with contextlib.suppress(OSError):
            sizes.append(((root / rel).stat().st_size, rel))
    largest = ", ".join(f"{rel} ({size / 2**20:.0f} MB)" for size, rel in sorted(sizes, reverse=True)[:3])
    return UsageError(
        f"The project is over {MAX_TOTAL_BYTES // 2**20} MB of files. Largest: {largest}.",
        "Move data and checkpoints out (use --data), or add them to .gitignore.",
    )


def build_bundle(root: Path, skip: tuple[Path, ...] = ()) -> Bundle:
    check_project_folder(root)
    files = collect_files(root, skip)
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
    return Bundle(root, tuple(files), blob, hashlib.sha256(blob).hexdigest(), hashes)


def utf16_units(text: str) -> int:
    """Length as Kaggle counts it: UTF-16 code units (characters outside the BMP count twice)."""
    return len(text.encode("utf-16-le")) // 2


def runtime_sources() -> dict[str, str]:
    pkg = resources.files("kgpu")
    return {name: (pkg / name).read_text(encoding="utf-8") for name in RUNTIME_MODULES}


def render_job_script(config: dict[str, Any], payload_b64: str) -> str:
    protocol = resources.files("kgpu").joinpath("protocol.py").read_text(encoding="utf-8")
    runtime = {**runtime_sources(), USAGE_MODULE: (resources.files("kgpu") / USAGE_MODULE).read_text(encoding="utf-8")}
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
