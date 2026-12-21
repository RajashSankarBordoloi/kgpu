"""`kgpu sweep`: the sweep file (sweep.toml) that names two single-GPU experiments for one 2x T4 session."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kgpu.errors import UsageError

EXPERIMENTS_PER_SESSION = 2
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_TOP_KEYS = {"script", "experiment"}
_EXPERIMENT_KEYS = {"name", "args"}
_USAGE = "Usage: kgpu sweep sweep.toml (see the sweep section of the README)"


@dataclass(frozen=True)
class Experiment:
    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class SweepFile:
    script: str
    experiments: tuple[Experiment, Experiment]


def _experiment(table: Any, index: int) -> Experiment:
    where = f"[[experiment]] #{index}"
    if not isinstance(table, dict):
        raise UsageError(f"{where} must be a table.", _USAGE)
    for key in table:
        if key not in _EXPERIMENT_KEYS:
            raise UsageError(
                f"Unknown key '{key}' in {where}.", f"Allowed keys: {', '.join(sorted(_EXPERIMENT_KEYS))}."
            )
    name = table.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise UsageError(
            f"{where} needs a name: letters, digits, '-' or '_', starting with a letter or digit (got {name!r}).",
            "The name is also the folder of the experiment's outputs.",
        )
    args = table.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise UsageError(f"'args' in {where} must be a list of strings.", _USAGE)
    return Experiment(name=name, args=tuple(args))


def read_sweep_file(path: Path) -> SweepFile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UsageError(f"{path} not found.", _USAGE) from None
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"{path} is not valid TOML: {exc}", _USAGE) from None
    for key in data:
        if key not in _TOP_KEYS:
            raise UsageError(f"Unknown key '{key}' in {path.name}.", f"Allowed keys: {', '.join(sorted(_TOP_KEYS))}.")
    script = data.get("script")
    if not isinstance(script, str) or not script:
        raise UsageError(f"{path.name} needs a 'script' (the file to run, e.g. script = \"train.py\").", _USAGE)
    tables = data.get("experiment", [])
    if not isinstance(tables, list):  # `experiment = 1` instead of [[experiment]] tables
        tables = []
    if len(tables) != EXPERIMENTS_PER_SESSION:
        raise UsageError(
            f"{path.name} must list exactly two [[experiment]] tables (found {len(tables)}).",
            "A sweep runs two experiments per 2x T4 session.",
        )
    experiments = tuple(_experiment(t, i) for i, t in enumerate(tables, start=1))
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise UsageError(f"Experiment names must be unique (got {', '.join(names)}).", _USAGE)
    return SweepFile(script=script, experiments=(experiments[0], experiments[1]))
