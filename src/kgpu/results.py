"""The table of a sweep's results (`kgpu compare`, and at the end of `kgpu sweep`), read from the run's saved log.

Which value counts, and whether lower or higher is better, only the user knows: sweep.toml's [result] table says it.
Without it the table shows each experiment's newest values in the sweep's order, and ranks nothing. Because the log is
read afterwards, [result] can be added or changed when a sweep is long over.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from kgpu.events import read_line
from kgpu.progress import duration
from kgpu.protocol import EventType
from kgpu.style import DOCS

STILL_RUNNING = "still running"
UNNAMED = "arguments"  # the column of values without a name
SPREADSHEET = "results.csv"  # in a sweep's results folder
NEWEST_SHOWN = 4  # without [result]: how many of the logged values the table shows


@dataclass(frozen=True)
class ResultSpec:
    """sweep.toml's [result]: a value the program gives to kgpu.log(), or with `pattern` one it prints."""

    name: str
    best: str  # "min" or "max"
    pattern: re.Pattern[str] | None = None


@dataclass
class Row:
    name: str
    run: str = ""
    argv: list[str] = field(default_factory=list)  # the script's arguments
    ended: str = STILL_RUNNING
    ok: bool = False
    seconds: float | None = None
    newest: dict[str, float] = field(default_factory=dict)  # every value it logged: the last one
    series: list[tuple[Any, float]] = field(default_factory=list)  # (step, value) of the result, in order
    best: float | None = None
    best_step: Any = None
    logged_at: dict[str, tuple[Any, Any]] = field(default_factory=dict)  # (step, total_steps) of each newest value

    @property
    def args(self) -> str:
        return " ".join(self.argv)

    @property
    def ran(self) -> bool:
        return not self.ended.startswith("not run")

    @property
    def last(self) -> float | None:
        return self.series[-1][1] if self.series else None


_LABEL = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]{0,31})\] (.*)", re.DOTALL)


def _printed(pattern: re.Pattern[str], text: str) -> Iterable[tuple[Any, float]]:
    """(step, value) of each match: the group called `value`, or the only group; `step` if there is such a group."""
    for match in pattern.finditer(text):
        groups = match.groupdict()
        try:
            yield groups.get("step"), float(groups["value"] if "value" in groups else match.group(1))
        except (TypeError, ValueError):
            continue  # it matched something that is no number


def _take(row: Row, event_data: dict[str, Any], spec: ResultSpec | None) -> None:
    for key, raw in (event_data.get("values") or {}).items():
        if not isinstance(raw, int | float):
            continue
        row.newest[key] = float(raw)
        row.logged_at[key] = (event_data.get("step"), event_data.get("total_steps"))
        if spec is not None and spec.pattern is None and key == spec.name:
            row.series.append((event_data.get("step"), float(raw)))


def read_rows(log: str, run_id: str, args: list[str], spec: ResultSpec | None = None) -> list[Row]:
    """One row per experiment of a sweep, or a single row for a normal run, from the run's saved log."""
    rows: dict[str, Row] = {}
    single = Row(run_id, run_id, list(args))
    for raw in log.split("\n"):  # not at carriage returns: what follows one is still that experiment's
        text = raw.split("] ", 1)[1] if raw.startswith(("[stdout] ", "[stderr] ")) else raw
        label = _LABEL.match(text)
        row = rows.get(label.group(1)) if label else None
        if label and row is not None:
            text = label.group(2)
        printed, event = read_line(text)
        if printed and spec is not None and spec.pattern is not None:
            for shown in printed.split("\r"):
                (row or single).series.extend(_printed(spec.pattern, shown))
        if event is None:
            continue
        d, name = event.data, event.data.get("experiment")
        if event.type == EventType.PHASE:
            for waiting in d.get("experiments") or []:
                rows.setdefault(waiting, Row(waiting, run_id, ended="not run"))
        elif event.type == EventType.START and name:
            started = rows.setdefault(name, Row(name, run_id))
            started.ended, started.argv = STILL_RUNNING, [str(c) for c in (d.get("cmd") or [])[2:]]
        elif event.type == EventType.METRIC:
            _take(rows.get(str(name), row or single), d, spec)
        elif event.type == EventType.EXPERIMENT_END and name in rows:
            one = rows[name]
            one.seconds, one.ok = d.get("seconds"), d.get("exit") == 0 and not d.get("time_limit")
            if d.get("not_run"):
                one.ended = f"not run: {d['not_run']}"
            else:
                one.ended = "time limit" if d.get("time_limit") else "done" if one.ok else f"exit {d.get('exit')}"
        elif event.type == EventType.DONE:
            single.ok, single.seconds = d.get("exit") == 0, d.get("seconds")
            single.ended = "done" if single.ok else f"exit {d.get('exit')}"
            for one in rows.values():  # kgpu before 0.6.0 did not say how each experiment ended
                if one.ended == STILL_RUNNING:
                    one.ended, one.ok = "done" if single.ok else "ended", single.ok
    found = list(rows.values()) or [single]
    for row in found:
        _judge(row, spec)
    return found


def _judge(row: Row, spec: ResultSpec | None) -> None:
    """The best value and its step. The first one, if a value is reached again; never NaN or infinity."""
    usable = [(step, value) for step, value in row.series if math.isfinite(value)]
    if spec is not None and usable:
        row.best_step, row.best = (min if spec.best == "min" else max)(usable, key=lambda pair: pair[1])


def ranked(rows: list[Row], spec: ResultSpec | None) -> list[Row]:
    """Best first with [result], those without a value last; otherwise the given order."""
    if spec is None:
        return rows
    sign = 1 if spec.best == "min" else -1
    return sorted(rows, key=lambda r: (r.best is None, sign * (r.best or 0.0)))


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.5g}"


_NUMBER = re.compile(r"-\.?\d")
_ASSIGNED = re.compile(r"[A-Za-z_][\w.]*=")


def settings(argv: Sequence[str]) -> tuple[dict[str, str], str]:
    """(value by name, what has no name) of a script's arguments: --lr 1e-3, --lr=1e-3 and lr=1e-3 all set lr. An
    option without a value says yes. Only as typed: the script's own defaults are not known."""
    named: dict[str, list[str]] = {}
    unnamed: list[str] = []
    name: str | None = None  # the option that the next values belong to
    for arg in argv:
        if arg.startswith("-") and arg.strip("-") and not _NUMBER.match(arg):
            key, given, value = arg.lstrip("-").partition("=")
            named.setdefault(key, []).extend([value] if given else [])
            name = None if given else key
        elif name is not None:
            named[name].append(arg)
        elif _ASSIGNED.match(arg):
            key, _, value = arg.partition("=")
            named.setdefault(key, []).append(value)
        else:
            unnamed.append(arg)
    return {key: " ".join(values) or "yes" for key, values in named.items()}, " ".join(unnamed)


def differing(rows: Sequence[Row]) -> tuple[list[str], list[list[str]]]:
    """(the settings that are not the same in all rows, each row's values of them). A dash: this row does not set it.
    Values without a name, such as a config file, come last and together."""
    read = [settings(row.argv) for row in rows]
    names = list(dict.fromkeys(name for named, _ in read for name in named))
    names = [name for name in names if len({named.get(name) for named, _ in read}) > 1]
    cells = [[named.get(name, "-") for name in names] for named, _ in read]
    if len({unnamed for _, unnamed in read}) > 1:
        return [*names, UNNAMED], [[*line, unnamed or "-"] for line, (_, unnamed) in zip(cells, read, strict=True)]
    return names, cells


def table(rows: list[Row], spec: ResultSpec | None) -> tuple[list[str], list[list[str]]]:
    """(column names, cells) with everything but the single settings, for results.csv and --json."""
    runs = len({row.run for row in rows}) > 1
    head = ["experiment"]
    if spec is not None:
        steps = any(row.best_step is not None for row in rows)
        head += [f"best {spec.name}", *(["at step"] if steps else []), "last"]
    else:
        logged = list(dict.fromkeys(key for row in rows for key in row.newest))[:NEWEST_SHOWN]
        head += [f"last {key}" for key in logged]
    head += ["time", "ended", *(["run"] if runs else []), "args"]
    cells = []
    for row in rows:
        line = [row.name]
        if spec is not None:
            line += [_number(row.best), *([str(row.best_step) if row.best_step is not None else "-"] if steps else []),
                     _number(row.last)]  # fmt: skip
        else:
            line += [_number(row.newest.get(key)) for key in logged]
        line += [
            duration(row.seconds) if row.seconds else "-",
            row.ended.split(" (")[0],
            *([row.run] if runs else []),
            row.args,
        ]
        cells.append(line)
    return head, cells


def short_table(rows: Sequence[Row], spec: ResultSpec | None) -> tuple[list[str], list[list[str]]]:
    """For the screen: the name, and the result with its step (or without [result], the newest values)."""
    if spec is not None:
        steps = any(row.best_step is not None for row in rows)
        cells = []
        for row in rows:
            at = str(row.best_step) if row.best_step is not None else "-"
            cells.append([row.name, _number(row.best), *([at] if steps else [])])
        return ["experiment", f"best {spec.name}", *(["at step"] if steps else [])], cells
    logged = list(dict.fromkeys(key for row in rows for key in row.newest))[:NEWEST_SHOWN]
    return ["experiment", *logged], [[row.name, *(_number(row.newest.get(key)) for key in logged)] for row in rows]


def as_csv(rows: list[Row], spec: ResultSpec | None) -> str:
    out = io.StringIO()
    head, cells = table(rows, spec)
    names, values = differing(rows)
    head += [f"--{name}" if name in head else name for name in names]  # a script can have an option called --time
    cells = [line + more for line, more in zip(cells, values, strict=True)]
    csv.writer(out, lineterminator="\n").writerows([head, *cells])
    return out.getvalue()


def hint(rows: list[Row], spec: ResultSpec | None) -> str | None:
    """What to say when the result was not found anywhere, or was not chosen."""
    logged = list(dict.fromkeys(key for row in rows for key in row.newest))
    if spec is None:
        return f"to rank them, add a [result] table to sweep.toml: {DOCS}sweeps.md"
    if any(row.series for row in rows):
        return None
    if spec.pattern is not None:
        return f"no printed line matches [result]'s pattern: {spec.pattern.pattern}"
    known = f"logged: {', '.join(logged)}" if logged else "nothing was logged with kgpu.log(); use a pattern instead"
    return f"no value called {spec.name!r} was logged ({known})"
