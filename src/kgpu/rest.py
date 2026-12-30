"""`kgpu sweep --rest`: run what is left of a sweep in a new session.

Left are the experiments of sweep.toml without a finished result: they failed, were stopped by the time limit, never
ran, or were added to the file since. Results are only put side by side when they come from the same code, arguments,
data and hardware. If any of these changed, --rest says what and starts nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from kgpu.errors import UsageError
from kgpu.reach import reach
from kgpu.results import STILL_RUNNING, ResultSpec, Row, read_rows
from kgpu.runs import Prepared, RunRecord, RunStore
from kgpu.sweep import SweepFile

NEW_SWEEP = "To run everything with the present files, start a new sweep: kgpu sweep"
NAMES_SHOWN = 5


def family(store: RunStore, record: RunRecord) -> list[RunRecord]:
    """A sweep and the --rest runs that belong to it, oldest first."""
    first = record.rest_of or record.run_id
    return [r for r in store.all() if r.run_id == first or r.rest_of == first]


def merged_rows(store: RunStore, records: Sequence[RunRecord], spec: ResultSpec | None) -> list[Row]:
    """One row per experiment over a sweep and its --rest runs: its finished run, or else the newest try that ran."""
    rows: dict[str, Row] = {}
    for record in records:
        for row in _own_rows(store, record, spec):
            if row.name not in rows or (row.ran and not rows[row.name].ok):
                rows[row.name] = row
    return list(rows.values())


def _own_rows(store: RunStore, record: RunRecord, spec: ResultSpec | None) -> list[Row]:
    """A sweep session's experiments, also when it ended before it could name them (e.g. cancelled in the queue)."""
    text = store.read_log(record.run_id)
    read = {row.name: row for row in read_rows(text, record.run_id, record.args, spec) if row.name != record.run_id}
    for e in record.experiments or []:
        row = read.setdefault(e["name"], Row(e["name"], record.run_id, ended="not run"))
        row.argv = list(e["args"])  # one that did not start has none in the log
    for row in read.values():
        if record.finished and row.ended == STILL_RUNNING:
            row.ended = "cut off when the session ended"
    return list(read.values())


def what_is_left(sweep: SweepFile, records: Sequence[RunRecord], rows: Sequence[Row]) -> SweepFile:
    """The sweep file with only the experiments that still need to run."""
    before = {e["name"]: list(e["args"]) for record in records for e in record.experiments or []}
    changed = [e.name for e in sweep.experiments if e.name in before and before[e.name] != list(e.args)]
    if changed:
        raise UsageError(
            f"The arguments of {names(changed)} are not the same as in the sweep that --rest continues.",
            "Give changed experiments a new name: --rest runs experiments that were added.",
        )
    finished = {row.name for row in rows if row.ok}
    return replace(sweep, experiments=tuple(e for e in sweep.experiments if e.name not in finished))


def check_same_files(
    prepared: Prepared, first: RunRecord, sweep_path: str, allow_changes: bool = False
) -> tuple[list[str], list[str]]:
    """Refuses when a file of the first sweep changed or is gone, or when the script now uses a file that is new, unless
    the user allows it (after fixing the bug that made experiments fail, say). The sweep file itself may change: it
    lists the experiments and says how to rank them. -> (the changes that were allowed, new files the script does not
    seem to use, such as notes, logs or plots)."""
    now, then = dict(prepared.bundle.file_hashes), dict(first.bundle_files)
    for hashes in (now, then):
        hashes.pop(sweep_path, None)
    new = now.keys() - then.keys()
    used = new & set(reach(prepared.root, prepared.bundle.files, prepared.entry).files)
    different = sorted({f for f in then if now.get(f) != then[f]} | used)
    if different and not allow_changes:
        raise UsageError(
            f"The project changed since the sweep that --rest continues: {names(different)}.",
            f"If that does not affect the results, add --allow-changes. {NEW_SWEEP}",
        )
    if (prepared.program, prepared.plan.gpu) != (first.entry, first.gpu):
        raise UsageError(
            "The script or the kind of session (GPU or CPU) is not the same as in the first sweep.", NEW_SWEEP
        )
    if prepared.plan.accelerator != first.accelerator:
        raise UsageError(
            f"The first sweep ran on {first.accelerator or 'T4s'}, and this one asks for "
            f"{prepared.plan.accelerator or 'T4s'}: --rest needs the same GPU.",
            f"Add --accelerator {first.accelerator}." if first.accelerator else "Leave out --accelerator.",
        )
    return different, sorted(new - used)


def check_same_inputs(prepared: Prepared, first: RunRecord) -> None:
    """After staging: only then is it known which version of a local folder the job gets."""
    now: list[dict[str, Any]] = prepared.config.get("inputs") or []
    if now != (first.inputs or []):
        raise UsageError("The data (--data) is not the same as in the sweep that --rest continues.", NEW_SWEEP)


def names(items: Sequence[str]) -> str:
    more = f" and {len(items) - NAMES_SHOWN} more" if len(items) > NAMES_SHOWN else ""
    return ", ".join(items[:NAMES_SHOWN]) + more
