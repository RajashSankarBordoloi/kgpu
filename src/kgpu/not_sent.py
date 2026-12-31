"""Files a script needs that git ignores. kgpu sends what git lists, so such a file is missing on Kaggle and the run
stops there with "No such file", after the wait for a GPU.

Projects also ignore old outputs, checkpoints and logs, which nobody wants to hear about. So a file is reported only
when the script (or its arguments) names it, and nothing in the script writes or downloads it. It is an estimate from
reading the code: a path that is put together from pieces, or read from a config file, is not seen.
"""

from __future__ import annotations

import fnmatch
import itertools
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from kgpu.packing import MAX_LISTED, TOOL_DIRS, ignored_files, in_repository, tool_files
from kgpu.reach import OUTPUT_NAME, reach

SMALL_BYTES = 50_000_000  # up to here, adding the files to git is a reasonable way to send them
_FILE_NAME = re.compile(r"[^/*]+\.\w{1,12}")
_DATA_FOLDER = re.compile(r"data(set)?s?", re.IGNORECASE)


@dataclass(frozen=True)
class NotSent:
    files: tuple[str, ...]
    size: int
    chosen: bool = False  # the project says in kgpu.toml what to send
    addable: bool = True  # `git add` would send them: they are ignored, and the project is in a git repository
    of_tools: bool = False  # among them are files in the folders of other tools, such as .claude/
    on_purpose: bool = False  # `send` leaves them out with a "!": no advice to send them, they can be private
    whole: str = ""  # the folder with all these files, if git ignores everything in it

    def __str__(self) -> str:
        first, *more = self.files
        others = f" and {len(more)} more file{'s' if len(more) > 1 else ''}" if more else ""
        size = f"{self.size / 1e6:.1f} MB" if self.size >= 1e5 else f"{self.size / 1e3:.1f} KB"
        them = "them" if more else "it"
        if self.on_purpose:
            return (
                f"{first}{others} ({size}): your script seems to use {them}, but `send` in kgpu.toml leaves {them} "
                f"out, so {'they' if more else 'it'} will not be there on Kaggle"
            )
        if self.chosen:
            return (
                f"{first}{others} ({size}) {'are' if more else 'is'} not sent, but your script seems to use {them}: "
                f"add {them} to `send` in kgpu.toml"
            )
        why = "not sent by default" if self.of_tools else f"git-ignored, so kgpu does not send {them}"
        are = "are" if more else "is"
        return f"{first}{others} ({size}) {are} {why}, but your script seems to use {them}: {self._fix()}"

    def _fix(self) -> str:
        if not self.addable:
            chosen = [self.whole] if self.whole and len(self.files) > 1 else list(self.files)
            if self.size > SMALL_BYTES or len(chosen) > 3:
                return "send the data folder with --data"
            them = "them" if len(self.files) > 1 else "it"
            return f"send = {json.dumps(['.', *chosen], ensure_ascii=False)} in kgpu.toml sends {them}, too"
        folder = _folder_of(self.files)
        targets = [folder] if len(self.files) > 1 and folder not in ("", ".") else list(self.files)
        if self.size > SMALL_BYTES or len(targets) > 3:
            return "send the data folder with --data"
        names = " ".join(f'"{t}"' if " " in t else t for t in targets)
        return f"`git add -f {names}` lets kgpu send {'them' if len(self.files) > 1 else 'it'} (no commit needed)"


def by_reason(root: Path, found: NotSent, kept_out: Callable[[str], bool]) -> list[NotSent]:
    """The files that the user keeps out on purpose apart from the others: the advice is not the same."""
    mine = tuple(f for f in found.files if kept_out(f))
    others = tuple(f for f in found.files if f not in mine)
    return [
        replace(found, files=files, size=_size(root, files), on_purpose=on_purpose)
        for files, on_purpose in ((others, False), (mine, True))
        if files
    ]


def _size(root: Path, files: Iterable[str]) -> int:
    return sum((root / rel).stat().st_size for rel in files if (root / rel).is_file())


def _folder_of(files: Iterable[str]) -> str:
    """The innermost folder that has all of them."""
    return os.path.commonpath([PurePosixPath(f).parent.as_posix() for f in files]).replace("\\", "/")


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
    for rel in ignored_files(root):
        if rel not in sent and not rel.startswith(skipped):
            ignored.append(rel)
        if len(ignored) >= MAX_LISTED:
            break
    ignored = list(dict.fromkeys(ignored))
    tools = [rel for rel in itertools.islice(tool_files(root), MAX_LISTED) if rel not in sent]
    if not ignored and not tools:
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
    tools_named = TOOL_DIRS & named
    tool_paths = [p for p in paths if not TOOL_DIRS.isdisjoint(p.split("/"))]
    folders: dict[str, list[str]] = {}  # a folder the script names -> the ignored files in it
    for rel in dict.fromkeys([*ignored, *tools]):
        parts = rel.split("/")
        if not TOOL_DIRS.isdisjoint(parts):  # can hold copies of the project: only the path itself counts
            in_pieces = parts[-1] in file_names and not tools_named.isdisjoint(parts)  # join(".claude", "a.md")
            if in_pieces or any(rel == p or rel.startswith(f"{p}/") or fnmatch.fnmatchcase(rel, p) for p in tool_paths):
                needed.add(rel)
            continue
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
    of_tools = any(not TOOL_DIRS.isdisjoint(rel.split("/")) for rel in needed)
    folder = _folder_of(needed)
    whole = "" if folder in ("", ".") or any(rel.startswith(f"{folder}/") for rel in sent) else folder
    return NotSent(
        tuple(sorted(needed)),
        _size(root, needed),
        chosen=left_out is not None,
        addable=not of_tools and in_repository(root),
        of_tools=of_tools,
        whole=whole,
    )
