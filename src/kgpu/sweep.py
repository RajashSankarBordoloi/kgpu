"""`kgpu sweep`: the sweep file (sweep.toml) that lists single-GPU experiments for one 2x T4 session."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kgpu.errors import UsageError
from kgpu.results import ResultSpec

MIN_EXPERIMENTS, MAX_EXPERIMENTS = 2, 100
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_TOP_KEYS = {"script", "experiment", "result"}
_RESULT_KEYS = {"name", "best", "pattern"}
_EXPERIMENT_KEYS = {"name", "args"}
_USAGE = "How to write it: https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/sweeps.md"
_EXAMPLE = f"""
  script = "train.py"

  [[experiment]]
  name = "lr-1e-3"
  args = ["--lr", "1e-3"]

  [[experiment]]
  name = "lr-3e-4"
  args = ["--lr", "3e-4"]

{_USAGE}"""


@dataclass(frozen=True)
class Experiment:
    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class SweepFile:
    script: str
    experiments: tuple[Experiment, ...]
    result: ResultSpec | None = None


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


def _result(table: Any) -> ResultSpec:
    usage = 'e.g. name = "val_loss" and best = "min" (see the sweep section of the README)'
    if not isinstance(table, dict):
        raise UsageError("[result] must be a table.", usage)
    for key in table:
        if key not in _RESULT_KEYS:
            raise UsageError(f"Unknown key '{key}' in [result].", f"Allowed keys: {', '.join(sorted(_RESULT_KEYS))}.")
    name, best, pattern = table.get("name"), table.get("best"), table.get("pattern")
    if not isinstance(name, str) or not name:
        raise UsageError("[result] needs a name: the value that decides.", usage)
    if best not in ("min", "max"):
        raise UsageError(f"[result] needs best = \"min\" or best = \"max\" (got {best!r}).",
                         "Say whether a lower or a higher value is better: kgpu does not guess it.")  # fmt: skip
    if pattern is None:
        return ResultSpec(name, best)
    try:
        compiled = re.compile(pattern if isinstance(pattern, str) else "")
    except re.error as exc:
        raise UsageError(f"[result]'s pattern is not a valid regular expression: {exc}", usage) from None
    if "value" not in compiled.groupindex and (compiled.groups != 1 or "step" in compiled.groupindex):
        raise UsageError("[result]'s pattern needs one pair of brackets around the number, or a group called value.",
                         r"e.g. pattern = 'val loss ([\d.]+)', or 'step (?P<step>\d+): val loss (?P<value>[\d.]+)'"
                         )  # fmt: skip
    return ResultSpec(name, best, compiled)


def read_sweep_file(path: Path) -> SweepFile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UsageError(
            f"There is no {path.name} in {path.parent.name}/. It lists the experiments:", _EXAMPLE
        ) from None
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
    if not MIN_EXPERIMENTS <= len(tables) <= MAX_EXPERIMENTS:
        raise UsageError(
            f"{path.name} must list {MIN_EXPERIMENTS} to {MAX_EXPERIMENTS} [[experiment]] tables, not {len(tables)}.",
            "A sweep runs them two at a time, one on each T4. For a single one use `kgpu run`.",
        )
    experiments = tuple(_experiment(t, i) for i, t in enumerate(tables, start=1))
    names = [e.name for e in experiments]
    repeated = sorted({n for n in names if [m.lower() for m in names].count(n.lower()) > 1})
    if repeated:
        raise UsageError(
            f"Experiment names must be unique, also without looking at upper and lower case ({', '.join(repeated)}).",
            "The name is the folder of the experiment's outputs.",
        )
    return SweepFile(
        script=script, experiments=experiments, result=_result(data["result"]) if "result" in data else None
    )
