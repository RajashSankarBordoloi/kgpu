"""Files a script needs that git ignores. kgpu sends what git lists, so such a file is missing on Kaggle and the run
stops there with "No such file", after the wait for a GPU.

Projects also ignore old outputs, checkpoints and logs, which nobody wants to hear about. So a file is reported only
when the script (or its arguments) names it, and nothing in the script writes or downloads it. It is an estimate from
reading the code: a path that is put together from pieces, or read from a config file, is not seen.
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kgpu.packing import excluded
from kgpu.reach import OUTPUT_NAME, reach

MAX_LISTED = 50_000  # ignored files looked at; a folder of a million images is not read to the end
SMALL_BYTES = 50_000_000  # up to here, adding the files to git is a reasonable way to send them
_FILE_NAME = re.compile(r"[^/*]+\.\w{1,12}")
_DATA_FOLDER = re.compile(r"data(set)?s?", re.IGNORECASE)


@dataclass(frozen=True)
class NotSent:
    files: tuple[str, ...]
    size: int
    chosen: bool = False  # the project says in kgpu.toml what to send

    def __str__(self) -> str:
        first, *more = self.files
        others = f" and {len(more)} more file{'s' if len(more) > 1 else ''}" if more else ""
        size = f"{self.size / 1e6:.1f} MB" if self.size >= 1e5 else f"{self.size / 1e3:.1f} KB"
        them = "them" if more else "it"
        if self.chosen:
            return (
                f"{first}{others} ({size}) {'are' if more else 'is'} not sent, but your script seems to use {them}: "
                f"add {them} to `send` in kgpu.toml"
            )
        return (
            f"{first}{others} ({size}) {'are' if more else 'is'} git-ignored, so kgpu does not send {them}, "
            f"but your script seems to use {them}: {self._fix()}"
        )

    def _fix(self) -> str:
        folder = os.path.commonpath([PurePosixPath(f).parent.as_posix() for f in self.files]).replace("\\", "/")
        targets = [folder] if len(self.files) > 1 and folder not in ("", ".") else list(self.files)
        if self.size > SMALL_BYTES or len(targets) > 3:
            return "send the data folder with --data"
        names = " ".join(f'"{t}"' if " " in t else t for t in targets)
        return f"`git add -f {names}` lets kgpu send {'them' if len(self.files) > 1 else 'it'} (no commit needed)"


def _ignored_files(root: Path) -> Iterator[str]:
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
    for item in out.decode("utf-8", "replace").split("\0"):
        if not item or excluded(f"{item}x" if item.endswith("/") else item):
            continue
        if not item.endswith("/"):
            yield item
            continue
        for folder, folders, names in os.walk(root / item):  # git names a fully ignored folder, not its files
            base = Path(folder).relative_to(root).as_posix()
            folders[:] = sorted(d for d in folders if not excluded(f"{base}/{d}/x"))
            yield from (f"{base}/{name}" for name in sorted(names) if not excluded(f"{base}/{name}"))


def _normal(text: str, root: Path) -> str:
    """A path as written in code, relative to the project; "" when it is somewhere else."""
    path = text.strip().replace("\\", "/")
    base = root.as_posix()
    if path.lower().startswith(f"{base.lower()}/"):
        path = path[len(base) + 1 :]
    elif path.startswith(("/", "~")) or ":" in path:
        return ""
    return re.sub(r"^(\.{1,2}/)+", "", path).rstrip("/")


def _argument_values(args: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """The values in the script's arguments, and whether the option's name says it is an output."""
    option = ""
    for arg in args:
        name, equals, value = arg.partition("=") if arg.startswith("-") else (option, "=", arg)
        if equals:
            yield value, bool(OUTPUT_NAME.search(name))
        option = "" if equals else name


def find_not_sent(
    root: Path,
    files: Iterable[str],
    entry: str,
    args: Iterable[str] = (),
    skip: tuple[Path, ...] = (),
    left_out: Iterable[str] | None = None,
) -> NotSent | None:
    """The files that the script `entry` seems to need, but that git ignores. `skip`: folders sent another way (--data).
    `left_out`: files that the user's own choice leaves out (None: there is no such choice)."""
    root, sent = root.resolve(), set(files)
    skipped = tuple(f"{d.resolve().relative_to(root).as_posix()}/" for d in skip if d.resolve().is_relative_to(root))
    ignored: list[str] = [rel for rel in left_out or () if rel not in sent]
    for rel in _ignored_files(root):
        if rel not in sent and not rel.startswith(skipped):
            ignored.append(rel)
        if len(ignored) >= MAX_LISTED:
            break
    ignored = list(dict.fromkeys(ignored))
    if not ignored:
        return None

    code = reach(root, [*sent, *(f for f in ignored if f.endswith(".py"))], entry)
    needed = set(code.files) & set(ignored)
    written = {_normal(text, root) for text in code.written}
    named = {_normal(text, root) for text in code.strings if len(text) < 300 and "\n" not in text} - written
    values = [(_normal(text, root), output) for text, output in _argument_values(args)]
    given = {path for path, output in values if not output}
    written |= {path for path, output in values if output}

    file_names = {n for n in named if _FILE_NAME.fullmatch(n)}
    named = {n for n in named if not any(OUTPUT_NAME.search(part) for part in n.split("/")[:-1])}
    paths = {n for n in given | named if n and (n in given or "/" in n or _DATA_FOLDER.fullmatch(n))}
    here = PurePosixPath(entry).parent.as_posix()
    if here != ".":
        paths |= {f"{here}/{p}" for p in paths}
    patterns = [p for p in paths if "/" in p.split("*")[0] and "*" in p]
    outputs = {folder for folder in written if folder}
    folders: dict[str, list[str]] = {}  # a folder the script names -> the ignored files in it
    for rel in ignored:
        parts = rel.split("/")
        above = ["/".join(parts[:end]) for end in range(1, len(parts))]
        result = any(OUTPUT_NAME.search(p) for p in parts[:-1]) or not outputs.isdisjoint(above)
        if (
            rel in paths
            or (parts[-1] in file_names and not result)  # an old run's best.pt is no input
            or any(fnmatch.fnmatchcase(rel, p) for p in patterns)
        ):
            needed.add(rel)
        for folder in above:
            if folder in paths:
                folders.setdefault(folder, []).append(rel)
    # Innermost first: when the script names something inside a folder, it needs that, not the whole folder.
    for _, inside in sorted(folders.items(), key=lambda item: -item[0].count("/")):
        if needed.isdisjoint(inside):
            needed.update(inside)
    if not needed:
        return None
    size = sum((root / rel).stat().st_size for rel in needed if (root / rel).is_file())
    return NotSent(tuple(sorted(needed)), size, left_out is not None)
