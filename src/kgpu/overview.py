"""`kgpu runs`: every run of a project in one table, and `kgpu runs 12`: one run in detail.

Both are made from the run records and saved logs, so they also work without a connection. A line is a list of
(text, style) pairs; a style is one of rich's, and is dropped when the output has no colours. Meaning never depends on
colour alone: each outcome has a mark and a word.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from kgpu import cause, results
from kgpu.events import parse_event
from kgpu.progress import duration
from kgpu.protocol import EventType
from kgpu.runs import RunRecord, RunStore, smoke_verdict

Line = list[tuple[str, str]]
OK, BAD, PARTLY, LIVE, NEUTRAL = "ok", "bad", "partly", "live", "neutral"
QUIET = "grey50"  # readable on dark and on light backgrounds; "dim" is too dark in some terminals
STYLES = {OK: "green", BAD: "red", PARTLY: "yellow", LIVE: "green", NEUTRAL: QUIET}
SYMBOLS = {OK: "✓", BAD: "✗", PARTLY: "!", LIVE: "●", NEUTRAL: "-"}
WORDS = {OK: "OK", BAD: "FAILED", PARTLY: "!", LIVE: "*", NEUTRAL: "-"}  # for terminals without these symbols
SHOWN = 20  # runs in the table without --all
NOT_A_RESULT = {"lr", "learning_rate", "epoch", "step"}  # logged to be looked at, not to judge the run by
NAMES_SHOWN = 3
VALUES_SHOWN = 4
WHAT_MIN = 16
GB = 1024.0  # MiB
SIGNALS = {-9: "killed (often: out of memory)", 137: "killed (often: out of memory)", -11: "crashed (memory error)"}


@dataclass(frozen=True)
class Outcome:
    mark: str
    text: str
    cause: cause.Cause | None = None


def symbols(encoding: str | None) -> dict[str, str]:
    try:
        "".join(SYMBOLS.values()).encode(encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return WORDS
    return SYMBOLS


def read_log(store: RunStore, record: RunRecord) -> str:
    path = store.log_path(record.run_id)
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def outcome(record: RunRecord, log: str) -> Outcome:
    """How a run went, in a few words that are true for it: a value it reported, or why it ended."""
    if not record.finished:
        waiting = record.state in ("PUSHED", "QUEUED") and not record.session_id
        return Outcome(LIVE, "waiting for a machine" if waiting else "running")
    if record.no_gpu:
        return Outcome(BAD, "Kaggle gave it no GPUs")
    if record.state.startswith("CANCEL"):
        return Outcome(NEUTRAL, "cancelled")
    if record.launch == "sweep":
        rows = [row for row in results.read_rows(log, record.run_id, record.args) if row.name != record.run_id]
        total = max(len(rows), len(record.experiments or []))
        good = sum(row.ok for row in rows)
        if total:
            mark = OK if good == total else PARTLY if good else BAD
            return Outcome(mark, f"{good} of {total} worked")
    if record.smoke and smoke_verdict(record, log)[0]:
        return Outcome(OK, "no errors")
    if record.time_limit_reached:
        return Outcome(PARTLY, "stopped by the time limit")
    if record.exit_code in (0, None) and record.state == "COMPLETE":
        value = next(iter(_values(log)), None)
        return Outcome(OK, f"{value[0]} {_number(value[1])}" if value else "done")
    if record.exit_code in SIGNALS:
        return Outcome(BAD, SIGNALS[record.exit_code])
    if record.exit_code == 0:
        return Outcome(BAD, "Kaggle could not finish it")  # the program ended well, its session did not
    found = cause.find(log)
    if found is not None:
        return Outcome(BAD, found.kind, found)
    if any(h.get("what") == "bootstrap_error" for h in record.history):
        return Outcome(BAD, "could not start")
    return Outcome(BAD, "failed" if record.exit_code is None else f"exit code {record.exit_code}")


def _values(log: str) -> list[tuple[str, float]]:
    """The last value of everything the program logged, results before settings such as the learning rate."""
    rows = results.read_rows(log, "", [])
    newest = rows[0].newest if len(rows) == 1 else {}
    return sorted(newest.items(), key=lambda item: item[0] in NOT_A_RESULT)


def _number(value: float) -> str:
    return f"{value:.4g}"


def program_seconds(record: RunRecord) -> float | None:
    """How long the user's program ran, without Kaggle's start-up; the session's length if that is all we know."""
    took = next((h.get("seconds") for h in reversed(record.history) if h.get("what") == "done"), None)
    return float(took) if isinstance(took, int | float) else record.session_s


def cost(record: RunRecord) -> str:
    if not record.gpu:
        return "free test" if record.smoke else "free"
    used = record.gpu_time_s
    if used is None:
        return "-" if record.finished else ""  # recorded by a kgpu that did not measure it yet
    return f"{used / 3600:.2f}"


def started(record: RunRecord) -> datetime | None:
    return datetime.fromisoformat(record.history[0]["at"]).astimezone() if record.history else None


def day_or_time(at: datetime | None, now: datetime) -> str:
    if at is None:
        return ""
    if at.date() == now.date():
        return f"{at:%H:%M}"
    return f"{at.day} {at:%b}" if at.year == now.year else f"{at:%Y-%m-%d}"


def what(record: RunRecord) -> str:
    if record.launch == "sweep":
        many = f"sweep of {len(record.experiments)}" if record.experiments else "sweep"
        return many + (" (the rest)" if record.rest_of else "")
    return " ".join([record.entry, *record.args])


def table(
    store: RunStore, records: Sequence[RunRecord], marks: Mapping[str, str], now: datetime, width: int | None
) -> list[Line]:
    """Newest first. `width`: the terminal's; None when the output goes to a file, where nothing is cut off."""
    numbers = store.numbers()
    head = ["#", "when", "what", "result", "time", "GPU hours"]
    rows: list[tuple[list[str], str]] = []
    for record in reversed(records):
        result = outcome(record, read_log(store, record))
        seconds = program_seconds(record) if record.finished else None
        cells = [
            str(numbers[record.run_id]),
            day_or_time(started(record), now),
            what(record),
            f"{marks[result.mark]} {result.text}",
            duration(seconds) if seconds else "",
            cost(record),
        ]
        rows.append((cells, result.mark))
    widths = [max(len(cells[i]) for cells in (head, *(c for c, _ in rows))) for i in range(len(head))]
    if width is not None:
        too_wide = sum(widths) + 2 * (len(head) - 1) - (width - 1)
        widths[2] = max(min(widths[2], WHAT_MIN), widths[2] - max(0, too_wide))
    lines = [[(_row(head, widths), QUIET)]]
    for cells, mark in rows:
        padded = _cells(cells, widths)
        symbol, rest = padded[3].split(" ", 1)
        lines.append(
            [(padded[0], "bold"), (f"  {padded[1]}  {padded[2]}  ", ""), (symbol, STYLES[mark]),
             (" " + "  ".join([rest, *padded[4:]]).rstrip(), "")]
        )  # fmt: skip
    return lines


def _cells(cells: Sequence[str], widths: Sequence[int]) -> list[str]:
    cut = [c if len(c) <= w else c[: w - 3] + "..." for c, w in zip(cells, widths, strict=True)]
    return [cut[0].rjust(widths[0]), *(c.ljust(w) for c, w in zip(cut[1:], widths[1:], strict=True))]


def _row(cells: Sequence[str], widths: Sequence[int]) -> str:
    return "  ".join(_cells(cells, widths)).rstrip()


def details(
    store: RunStore, record: RunRecord, marks: Mapping[str, str], now: datetime, width: int | None = None
) -> list[Line]:
    """One run: what it was, how it went, what it cost, where everything is. `width` as in table()."""
    numbers = store.numbers()
    log = read_log(store, record)
    number, result, at = numbers[record.run_id], outcome(record, log), started(record)
    day = "" if at is None else f"today at {at:%H:%M}" if at.date() == now.date() else f"{at.day} {at:%b %Y at %H:%M}"
    lines: list[Line] = [
        [(f"Run {number}", "bold"), ("   ", ""), (marks[result.mark], STYLES[result.mark]), (f" {result.text}", "")],
        [],
    ]
    seconds = program_seconds(record) if record.finished else None
    took = duration(seconds) if seconds else ""
    price = cost(record)
    used = "" if price in ("", "-") else f"{price} GPU hours" if record.gpu else "no GPU time"
    facts: list[tuple[str, str]] = [
        ("Started", day),
        ("Command", record.command or ""),
        ("Program", "" if record.command else what(record)),  # recorded by a kgpu before 0.7.0
        ("Took", ", ".join(t for t in (took, used) if t)),
        *gpu_use(log),
        ("Error", "" if result.cause is None else result.cause.text),
        ("Where", "" if result.cause is None else result.cause.place),
        *failed_experiments(record, log),
        ("Values", "   ".join(f"{k} {_number(v)}" for k, v in _values(log)[:VALUES_SHOWN])),
        ("Code", code_changes(store, record, numbers)),
        ("Chain", f"part {record.chain_index} of up to {record.chain_total}" if record.chain_total > 1 else ""),
        ("Went on", f"as run {numbers[record.successor]}" if record.successor in numbers else ""),
        ("Results", _shown_path(store, record)),
        ("Online", record.ref.url),
        ("Full log", f"kgpu logs {number}"),
    ]
    shown = [(name, text) for name, text in facts if text]
    column = max(len(name) for name, _ in shown)
    room = max(20, width - column - 5) if width else 0
    for name, text in shown:
        # continued below its own column; a word longer than the line (a link) stays whole, so it can be clicked
        parts = textwrap.wrap(text, room, break_long_words=False, break_on_hyphens=False) if room else [text]
        for i, part in enumerate(parts):
            label = f"  {'' if i else name:<{column}}  "
            lines.append([(label, QUIET), (part, STYLES[BAD] if name == "Error" else "")])
    return lines


def _shown_path(store: RunStore, record: RunRecord) -> str:
    if not record.outputs_dir:
        return ""
    folder = store.results_dir(record)
    if not folder.is_dir():
        return ""
    try:
        return folder.relative_to(store.root).as_posix() + "/"
    except ValueError:
        return str(folder)


def code_changes(store: RunStore, record: RunRecord, numbers: Mapping[str, int]) -> str:
    """Which files differ from the run of the same script before this one: often why its result is different."""
    before = [r for r in store.all() if r.run_id < record.run_id and r.entry == record.entry]
    if not before:
        return ""
    then, now = before[-1].bundle_files, record.bundle_files
    changed = sorted(f for f in then.keys() | now.keys() if then.get(f) != now.get(f))
    if not changed:
        return f"same files as run {numbers[before[-1].run_id]}"
    more = f" and {len(changed) - NAMES_SHOWN} more" if len(changed) > NAMES_SHOWN else ""
    return f"{', '.join(changed[:NAMES_SHOWN])}{more} changed since run {numbers[before[-1].run_id]}"


def failed_experiments(record: RunRecord, log: str) -> list[tuple[str, str]]:
    if record.launch != "sweep" or not record.finished:
        return []
    found = []
    for row in results.read_rows(log, record.run_id, record.args):
        if row.ran and not row.ok and row.name != record.run_id:
            why = cause.find(log, row.name)
            found.append(
                (row.name, f"{why.text} ({why.place})" if why and why.place else why.text if why else row.ended)
            )
    return found


def gpu_use(log: str) -> list[tuple[str, str]]:
    """Per GPU: how busy it was on average, the most memory it held, and its highest temperature."""
    seen: dict[int, list[dict[str, Any]]] = {}
    totals: dict[int, float] = {}
    for raw in log.splitlines():
        event = parse_event(raw.split("] ", 1)[-1])
        if event is None or event.type not in (EventType.SESSION, EventType.SAMPLE):
            continue
        for gpu in event.data.get("gpus") or []:
            if event.type == EventType.SESSION:
                totals[int(gpu["index"])] = float(gpu.get("mem_total_mib") or 0)
            else:
                seen.setdefault(int(gpu["index"]), []).append(gpu)
    words = []
    for index, samples in sorted(seen.items()):
        busy = _known(samples, "util")
        memory, heat = _known(samples, "mem_used_mib"), _known(samples, "temp_c")
        parts = [f"{sum(busy) / len(busy):.0f}% busy on average"] if busy else []
        if memory:
            total = f" of {totals[index] / GB:.0f}" if totals.get(index) else ""
            parts.append(f"at most {max(memory) / GB:.1f}{total} GB")
        if heat:
            parts.append(f"up to {max(heat):.0f} C")
        if parts:
            words.append((f"GPU {index}", ", ".join(parts)))
    return words


def _known(samples: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(s[key]) for s in samples if isinstance(s.get(key), int | float) and math.isfinite(s[key])]
