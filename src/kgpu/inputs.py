"""What a run reads besides its code: `--data` inputs.

- a local folder: uploaded as a private dataset `kgpu-<project>-<folder>`, skipped when its content is unchanged;
- `owner/slug`: an existing Kaggle dataset;
- `competition:<slug>`: a competition's data (you must have joined it on kaggle.com);
- `model:<owner>/<model>/<framework>/<variation>[/<version>]`: a Kaggle model.

Kaggle mounts each read-only under /kaggle/input. The mount path is not stable (datasets appeared at
/kaggle/input/<slug> and /kaggle/input/datasets/<owner>/<slug>; models at /kaggle/input/models/<owner>/<model>/
<framework>/<variation>/<version>), so the job finds each one by the end of its path (see job/bootstrap.py).

Upload shape (measured): one request per file costs ~1.5 s, so each top-level subfolder goes up as one zip, which
Kaggle unpacks into a folder of the same name (the layout is kept); top-level files go up as they are, in parallel.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kgpu.errors import KaggleRefusedError, UsageError
from kgpu.files import atomic_write_text
from kgpu.packing import excluded

if TYPE_CHECKING:
    from kgpu.kaggle_client import Kaggle

UPLOAD_THREADS = 8
READY_TIMEOUT_S = 1800.0  # Kaggle processes a new dataset version before it can be mounted (17 s for a small one)
READY_POLL_S = 5.0
SLUG_MIN, SLUG_MAX = 6, 50  # Kaggle's dataset slug length limits (kaggle package validation)

_OWNER_SLUG = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$")
_SLUG_BAD = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Input:
    kind: str  # "local", "dataset", "competition" or "model"
    ref: str  # local: absolute folder path; otherwise the Kaggle reference
    mount: tuple[str, ...]  # the end of the mount's path under /kaggle/input, as path parts
    name: str  # key in the job's KGPU_INPUTS map


def parse_input(text: str, root: Path) -> Input:
    """Classify one --data value. A path that exists locally wins over an owner/slug look-alike."""
    if text.startswith("competition:"):
        slug = text.split(":", 1)[1].strip("/")
        if not slug or "/" in slug:
            raise UsageError(f"Cannot read {text!r}.", "Use competition:<slug>, e.g. competition:titanic.")
        return Input("competition", slug, (slug,), slug)
    if text.startswith("model:"):
        parts = tuple(p for p in text.split(":", 1)[1].split("/") if p)
        if len(parts) not in (4, 5) or (len(parts) == 5 and not parts[4].isdigit()):
            raise UsageError(
                f"Cannot read {text!r}.", "Use model:<owner>/<model>/<framework>/<variation>[/<version number>]."
            )
        return Input("model", "/".join(parts), ("models", *parts), parts[1])
    path = (root / text).resolve() if not Path(text).is_absolute() else Path(text).resolve()
    if path.is_dir():
        return Input("local", str(path), (), path.name)
    if path.exists():
        raise UsageError(f"{text} is a file; --data takes a folder.", "Put the file in a folder and pass the folder.")
    if _OWNER_SLUG.match(text):
        slug = text.split("/", 1)[1]
        return Input("dataset", text, (slug,), slug)
    raise UsageError(
        f"{text!r} is neither a local folder nor a Kaggle input.",
        "Use a folder, owner/dataset, competition:<slug> or model:<owner>/<model>/<framework>/<variation>.",
    )


def dataset_slug(project: str, folder: str) -> str:
    """kgpu-<project>-<folder>: lowercase letters, digits and single dashes, within Kaggle's length limits."""
    core = "-".join(part for part in (_SLUG_BAD.sub("-", s.lower()).strip("-") for s in (project, folder)) if part)
    slug = f"kgpu-{core}"[:SLUG_MAX].rstrip("-")
    return slug if len(slug) >= SLUG_MIN else (slug + "-data")[:SLUG_MAX]


# -- content hashing ----------------------------------------------------------------------------------------------


class HashCache:
    """File hashes keyed by (size, mtime), so an unchanged folder of many GB is not re-read on every run, plus the
    content digest last uploaded to each dataset. Stored in <project>/.kgpu/inputs.json."""

    def __init__(self, path: Path) -> None:
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self.files: dict[str, list[Any]] = data.get("files", {})
        self.datasets: dict[str, dict[str, Any]] = data.get("datasets", {})

    def sha256(self, path: Path) -> str:
        stat = path.stat()
        key = str(path)
        cached = self.files.get(key)
        if cached and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
            return str(cached[2])
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                digest.update(chunk)
        self.files[key] = [stat.st_size, stat.st_mtime_ns, digest.hexdigest()]
        return digest.hexdigest()

    def save(self) -> None:
        atomic_write_text(self.path, json.dumps({"files": self.files, "datasets": self.datasets}, sort_keys=True))


def folder_files(folder: Path) -> list[str]:
    """Files to upload, as POSIX paths relative to the folder (secrets and caches left out, as for code)."""
    found = []
    for path in folder.rglob("*"):
        if path.is_file():
            rel = path.relative_to(folder).as_posix()
            if not excluded(rel):
                found.append(rel)
    return sorted(found)


def folder_digest(folder: Path, files: list[str], cache: HashCache) -> str:
    lines = "".join(f"{rel}\0{cache.sha256(folder / rel)}\n" for rel in files)
    return hashlib.sha256(lines.encode()).hexdigest()


# -- upload -------------------------------------------------------------------------------------------------------


def upload_parts(folder: Path, files: list[str], workdir: Path) -> list[Path]:
    """What to send: each top-level file, and one zip per top-level subfolder (Kaggle unpacks <name>.zip into
    <name>/, verified)."""
    tops = sorted({rel.split("/", 1)[0] for rel in files if "/" in rel})
    loose = [rel for rel in files if "/" not in rel]
    clash = sorted({t for t in tops if f"{t}.zip" in loose})
    if clash:
        raise UsageError(
            f"{folder} has both a folder and a zip named {clash[0]!r}; Kaggle unpacks zips, so they would collide.",
            "Rename one of them.",
        )
    parts = [folder / rel for rel in loose]
    for top in tops:
        archive = workdir / f"{top}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for rel in files:
                if rel.startswith(top + "/"):
                    zf.write(folder / rel, rel[len(top) + 1 :])
        parts.append(archive)
    return parts


def wait_ready(kaggle: Kaggle, ref: str, timeout_s: float = READY_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        status = kaggle.dataset_status(ref)
        if status == "READY":
            return
        if status == "FAILED":
            raise KaggleRefusedError(f"Kaggle could not process dataset {ref}.", "Check it on kaggle.com/datasets.")
        if time.monotonic() > deadline:
            raise KaggleRefusedError(f"Dataset {ref} was still {status} after {timeout_s / 60:.0f} min.")
        time.sleep(READY_POLL_S)


VERSION_SETTLE_S = 120.0  # GetDataset's version number lagged behind READY by up to a minute


def upload_files(
    kaggle: Kaggle, parts: list[Path], ref: str, notes: str, on_bytes: Callable[[int], None] | None
) -> int | None:
    """Upload files as a new version of the private dataset `ref` (created if missing) and wait until Kaggle can
    mount it. -> the new version number, or None if Kaggle had not reported it yet."""
    from kagglesdk.datasets.types.dataset_api_service import ApiDatasetNewFile

    before = kaggle.dataset_version(ref) if kaggle.dataset_status(ref) is not None else 0
    with ThreadPoolExecutor(UPLOAD_THREADS) as pool:
        tokens = list(pool.map(lambda p: kaggle.upload_blob(p, on_bytes), parts))
    new_files = []
    for token in tokens:
        item = ApiDatasetNewFile()
        item.token = token
        new_files.append(item)
    kaggle.create_dataset(ref, ref.split("/", 1)[1], new_files, notes)
    wait_ready(kaggle, ref)
    deadline = time.monotonic() + VERSION_SETTLE_S
    while True:
        version = kaggle.dataset_version(ref)
        if version is not None and version > (before or 0):
            return version
        if time.monotonic() > deadline:
            return None
        time.sleep(READY_POLL_S)


def upload_folder(
    kaggle: Kaggle, folder: Path, files: list[str], ref: str, notes: str, on_bytes: Callable[[int], None] | None
) -> int | None:
    with tempfile.TemporaryDirectory(prefix="kgpu-upload-") as tmp:
        return upload_files(kaggle, upload_parts(folder, files, Path(tmp)), ref, notes, on_bytes)


CODE_FILE = "kgpu_code_{sha}.bin"  # not .zip: Kaggle unpacks uploaded zips, and the job wants the archive itself


def upload_code(kaggle: Kaggle, archive: bytes, sha256: str, project: str, cache: HashCache,
                info: Callable[[str], None]) -> tuple[str, str, int | None]:  # fmt: skip
    """A code bundle too large to inline goes up as one file of the private dataset kgpu-<project>-code (skipped
    when that exact archive is already its newest version). Kaggle mounts a dataset's newest version only (version
    pins are ignored), so the job checks the archive's SHA-256, and fetches this version itself if a newer one was
    mounted. -> (dataset ref, file name, version; None if Kaggle does not say it)."""
    ref = f"{kaggle.username}/{dataset_slug(project, 'code')}"
    name = CODE_FILE.format(sha=sha256[:16])
    if cache.datasets.get(ref, {}).get("digest") == sha256 and kaggle.dataset_status(ref) == "READY":
        info(f"your code has not changed: using {ref}")
        return ref, name, cache.datasets[ref].get("version") or kaggle.dataset_version(ref)
    info(f"sending your code as a private dataset, because it is large ({len(archive) / 1e6:.1f} MB): {ref}")
    with tempfile.TemporaryDirectory(prefix="kgpu-code-") as tmp:
        path = Path(tmp) / name
        path.write_bytes(archive)
        version = upload_files(kaggle, [path], ref, f"kgpu code {sha256[:12]}", None)
    cache.datasets[ref] = {"digest": sha256, "version": version}
    cache.save()
    return ref, name, version


# -- resolve all inputs of a run ----------------------------------------------------------------------------------


@dataclass
class Resolved:
    dataset_sources: list[str] = field(default_factory=list)
    competition_sources: list[str] = field(default_factory=list)
    model_sources: list[str] = field(default_factory=list)
    mounts: list[dict[str, Any]] = field(default_factory=list)  # for the job: {"name", "path": [parts]}
    provenance: list[dict[str, Any]] = field(default_factory=list)  # for the manifest
    local_folders: list[Path] = field(default_factory=list)  # never also packed as code


def resolve(
    kaggle: Kaggle,
    inputs: list[Input],
    project: str,
    cache: HashCache,
    info: Callable[[str], None],
    on_bytes: Callable[[int], None] | None = None,
) -> Resolved:
    """Upload what changed and translate every input into push sources plus mount hints for the job."""
    out = Resolved()
    names = [i.name for i in inputs]
    for item in inputs:
        name = item.name if names.count(item.name) == 1 else f"{item.name}-{item.kind}"
        if item.kind == "local":
            folder = Path(item.ref)
            ref = f"{kaggle.username}/{dataset_slug(project, folder.name)}"
            files = folder_files(folder)
            if not files:
                raise UsageError(f"{folder} has no files to upload.")
            digest = folder_digest(folder, files, cache)
            known = cache.datasets.get(ref, {})
            if known.get("digest") == digest and kaggle.dataset_status(ref) == "READY":
                info(f"data {folder.name}: unchanged, using {ref} version {known.get('version')}")
                version = known.get("version")
            else:
                size = sum((folder / rel).stat().st_size for rel in files)
                info(f"data {folder.name}: uploading {len(files)} files, {size / 1e6:.1f} MB to private dataset {ref}")
                version = upload_folder(kaggle, folder, files, ref, f"kgpu upload, content {digest[:12]}", on_bytes)
                cache.datasets[ref] = {"digest": digest, "version": version}
                cache.save()
            out.dataset_sources.append(ref)
            out.mounts.append({"name": name, "path": [ref.split("/", 1)[1]]})
            out.provenance.append({"kind": "local", "folder": folder.name, "dataset": ref, "version": version,
                                   "sha256": digest})  # fmt: skip
            out.local_folders.append(folder)
            continue
        target = {"dataset": out.dataset_sources, "competition": out.competition_sources, "model": out.model_sources}
        target[item.kind].append(item.ref)
        out.mounts.append({"name": name, "path": list(item.mount)})
        out.provenance.append({"kind": item.kind, "ref": item.ref})
    return out
