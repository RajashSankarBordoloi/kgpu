"""Run numbers: 1, 2, 3, ... in each project, so that a run can be named without its long id.

A number is a small file, <state dir>/numbers/<number>, that holds the run's id. Creating the file claims the number:
only one of two kgpu commands that start at the same moment can create it. Records from before kgpu 0.7.0 stay as they
are and get their numbers, oldest first, when they are first needed.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from pathlib import Path

from kgpu.files import read_file

KGPU_FOLDER = "_kgpu"  # in each results folder: the log and kgpu's own files. It also marks the folder as a run's
RUN_ID_DIGITS = 8  # a run id begins with its date (20261218-...), so fewer digits are always a number
_FOLDER = re.compile(r"(\d+)-")
_READ_TRIES = 20  # another process may have created the file and not written it yet


def is_number(key: str) -> bool:
    return key.isascii() and key.isdigit() and len(key) < RUN_ID_DIGITS


def folder_name(number: int, program: str) -> str:
    """The results folder of a run: 12-train for train.py, `-m pkg.train` or scripts/train.py."""
    last = re.split(r"[/\\]", program)[-1].removesuffix(".py").rsplit(".", 1)[-1].split(" ")[-1]
    return f"{number}-{re.sub(r'[^A-Za-z0-9_-]+', '-', last).strip('-')[:40] or 'run'}"


class Numbers:
    def __init__(self, folder: Path, outputs: Path) -> None:
        self.folder = folder
        self.outputs = outputs

    def table(self) -> dict[str, int]:
        """{run id: number}. If two processes numbered the same run, both use the lower number."""
        found: dict[str, int] = {}
        for number in sorted(self._claimed(), reverse=True):
            run_id = self._read(number)
            if run_id:
                found[run_id] = number
        return found

    def give(self, run_ids: Iterable[str]) -> dict[str, int]:
        """Number those of these runs that have none yet, in the given order. -> the whole table"""
        known = self.table()
        missing = [run_id for run_id in run_ids if run_id not in known]
        if not missing:
            return known
        self.folder.mkdir(parents=True, exist_ok=True)
        number = max([0, *self._claimed(), *self._in_outputs()])
        for run_id in missing:
            while True:
                number += 1
                try:
                    with (self.folder / str(number)).open("x", encoding="utf-8") as fh:
                        fh.write(run_id)
                    break
                except FileExistsError:
                    continue  # another kgpu command took it
        return self.table()

    def _claimed(self) -> list[int]:
        return [int(p.name) for p in self.folder.glob("*") if is_number(p.name)] if self.folder.is_dir() else []

    def _in_outputs(self) -> list[int]:
        """Numbers of results folders. They outlive the records if someone deletes the state folder."""
        if not self.outputs.is_dir():
            return []
        found = [(p, _FOLDER.match(p.name)) for p in self.outputs.iterdir()]
        return [int(m[1]) for p, m in found if m and is_number(m[1]) and (p / KGPU_FOLDER).is_dir()]

    def _read(self, number: int) -> str:
        for _ in range(_READ_TRIES):
            text = read_file(self.folder / str(number)).strip()
            if text:
                return text
            time.sleep(0.01)
        return ""
