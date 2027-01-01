"""`kgpu runs`: every run of a project in one table, and `kgpu runs 12`: one run in detail.

Both are made from the run records and saved logs, so they also work without a connection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from typing import Any

from kgpu import cause, results, style
from kgpu.events import machine_words, parse_event
from kgpu.progress import duration
from kgpu.protocol import EventType
from kgpu.runs import RunRecord, RunStore, own_exit_code, smoke_verdict, waited_s
from kgpu.style import BAD, LIVE, NEUTRAL, OK, PARTLY, QUIET, STYLES, Line

SHOWN = 20  # runs in the table without --all
NOT_A_RESULT = {"lr", "learning_rate", "epoch", "step"}  # logged to be looked at, not to judge the run by
NAMES_SHOWN = 3
VALUES_SHOWN = 4
WHAT_MIN = 16
GB = 1024.0  # MiB
WAITS_COMPARED = 5  # earlier runs that say how long a machine usually takes
NOTABLE_WAIT_S = 60.0  # a shorter wait is not worth a line afterwards
SIGNALS = {-9: "killed (often: out of memory)", 137: "killed (often: out of memory)", -11: "crashed (memory error)"}


@dataclass(frozen=True)
class Outcome:
    mark: str
    text: str
    cause: cause.Cause | None = None
    own_code: bool = False  # the program ended with an exit code of its own: no verdict


NOT_FINISHED = ", not finished"


def cut_off(record: RunRecord) -> bool:
    """The time limit ended the program. A free test can pass all the same."""
    return record.time_limit_reached or (record.deadline_signal_sent and record.exit_code != 0)


def outcome(record: RunRecord, log: str) -> Outcome:
    """How a run went, in a few words that are true for it: a value it reported, or why it ended."""
    if not record.finished:
        waiting = record.state in ("PUSHED", "QUEUED") and not record.session_id
        return Outcome(LIVE, "waiting for a machine" if waiting else "running")
    if record.wrong_gpus:
        return Outcome(BAD, "not the GPU asked for")
    if record.no_gpu:
        return Outcome(BAD, "Kaggle gave it no GPUs")
    if record.state.startswith("CANCEL"):
        return Outcome(NEUTRAL, "cancelled")
    if record.launch == "sweep":
        rows = [row for row in results.read_rows(log, record.run_id, record.args) if row.name != record.run_id]
        total = max(len(rows), len(record.experiments or []))
        good = sum(row.ok for row in rows)
        if total:
            return sweep_outcome(good, total)
    programs = started_programs(record)
    passed = record.smoke and smoke_verdict(record, log)[0]
    ended_well = record.state == "COMPLETE" and record.exit_code == 0 and not record.time_limit_reached
    if programs.failed and (passed or ended_well):
        return Outcome(PARTLY, f"{programs.failed} program{'s' if programs.failed > 1 else ''} failed")
    if passed:
        return Outcome(OK, f"no errors{NOT_FINISHED}" if cut_off(record) else "no errors")
    if record.time_limit_reached:
        return Outcome(PARTLY, "stopped by the time limit")
    if record.exit_code in (0, None) and record.state == "COMPLETE":
        value = next(iter(values(log)), None)
        # "last": in a list of runs, a bare "score 0.3" reads like the result, and can be that of the last item only.
        return Outcome(OK, f"last {value[0]} {_number(value[1])}" if value else "done")
    if record.exit_code in SIGNALS:
        return Outcome(BAD, SIGNALS[record.exit_code])
    if record.exit_code == 0:
        return Outcome(BAD, "Kaggle could not finish it")  # the program ended well, its session did not
    found = cause.find(log)
    if found is not None:
        return Outcome(BAD, found.kind, found)
    if any(h.get("what") == "bootstrap_error" for h in record.history):
        return Outcome(BAD, "could not start")
    if own_exit_code(record, log):
        return Outcome(PARTLY, _exit_words(record.exit_code), own_code=True)
    return Outcome(BAD, "failed" if record.exit_code is None else f"exit code {record.exit_code}")


@dataclass(frozen=True)
class StartedPrograms:
    """The Python programs that the run's program started, if any of them failed (job/started.py)."""

    count: int = 0
    failed: int = 0
    errors: tuple[str, ...] = ()  # "dot.py: ValueError: bad shape (2 times)"

    @property
    def text(self) -> str:
        """For the end of a sentence."""
        if self.count == 1:
            return "the Python program it started failed"
        which = f"all {self.count}" if self.failed == self.count else f"{self.failed} of the {self.count}"
        return f"{which} Python programs it started failed"

    @property
    def sentence(self) -> str:
        return self.text[0].upper() + self.text[1:]


def started_programs(record: RunRecord) -> StartedPrograms:
    found = next((h["started"] for h in reversed(record.history) if isinstance(h.get("started"), dict)), None)
    if not found or not found.get("failed"):
        return StartedPrograms()
    errors, told = [], 0
    for kind in found.get("errors") or []:
        times = int(kind.get("times") or 1)
        told += times
        whose = f"{kind['experiment']}: " if kind.get("experiment") else ""
        errors.append(
            f"{whose}{kind.get('program')}: {kind.get('error') or _exit_words(kind.get('exit'))}"
            + (f" ({times} times)" if times > 1 else "")
        )
    if told < found["failed"]:
        errors.append(f"and {found['failed'] - told} more")
    return StartedPrograms(int(found.get("count") or 0), int(found["failed"]), tuple(errors))


def _exit_words(code: Any) -> str:
    if code in SIGNALS:
        return SIGNALS[code]
    return f"ended by signal {-code}" if isinstance(code, int) and code < 0 else f"ended with exit code {code}"


def why(record: RunRecord, log: str) -> str:
    """Why a run failed, in one line: its program's error, or what kept the program from starting. "" if not known."""
    if record.wrong_gpus:
        return f"Kaggle gave {record.wrong_gpus}, not {record.accelerator}"
    result = outcome(record, log)
    if result.mark != BAD or record.no_gpu:
        return ""
    if result.cause is not None:
        return result.cause.text
    messages = [str(h["message"]) for h in record.history if h.get("what") == "bootstrap_error" and h.get("message")]
    return cause.of_start(messages[-1], log) if messages else record.failure


def sweep_outcome(good: int, total: int) -> Outcome:
    return Outcome(OK if good == total else PARTLY if good else BAD, f"{good} of {total} worked")


def values(log: str) -> list[tuple[str, float]]:
    """The last value of everything the program logged, results before settings such as the learning rate."""
    row = _only_row(log)
    return sorted(row.newest.items(), key=lambda item: item[0] in NOT_A_RESULT) if row else []


def last_values(log: str, most: int) -> str:
    """Such as "loss 0.5   acc 0.9  (step 13 of 13)". A program can log one value per item, and the last item's value
    is not the result: the step says what it is."""
    row, parts = _only_row(log), []
    if row is None:
        return ""
    for (step, total), group in groupby(values(log)[:most], key=lambda item: row.logged_at[item[0]]):
        of = "" if total is None else f" of {total}"
        at = "" if step is None else f"  (step {step}{of})"
        parts.append("   ".join(f"{name} {_number(value)}" for name, value in group) + at)
    return "   ".join(parts)


def _only_row(log: str) -> results.Row | None:
    """None for a sweep: each of its experiments has values of its own."""
    rows = results.read_rows(log, "", [])
    return rows[0] if len(rows) == 1 else None


def _number(value: float) -> str:
    return f"{value:.4g}"


def program_seconds(record: RunRecord) -> float | None:
    """How long the user's program ran, without Kaggle's start-up; the session's length if that is all we know."""
    took = next((h.get("seconds") for h in reversed(record.history) if h.get("what") == "done"), None)
    return float(took) if isinstance(took, int | float) else record.session_s


LENT_HOURS = "not known: Kaggle can count a lent GPU faster than the time it ran (see kgpu quota)"
NOT_KNOWN = "?"  # after the hours of a run on a lent GPU, in the table


def cost(record: RunRecord) -> str:
    """For a column headed "GPU hours"."""
    if not record.gpu:
        return "free test" if record.smoke else "free"
    used = record.gpu_time_s
    if used is None and record.lent and record.finished and record.session_s:
        return f"{record.session_s / 3600:.2f}{NOT_KNOWN}"
    if used is None:
        return "-" if record.finished else ""  # recorded by a kgpu that did not measure it yet
    return f"{used / 3600:.2f}"


def price(record: RunRecord) -> str:
    """The same for a sentence. The time on a lent GPU is not called GPU hours, see RunRecord.lent."""
    hours = cost(record)
    if hours in ("", "-"):
        return ""
    if hours.endswith(NOT_KNOWN):
        return f"{hours.removesuffix(NOT_KNOWN)} h of machine time"
    return f"{hours} GPU hours"


def lent_hours(record: RunRecord) -> tuple[str, str]:
    """The line that goes with it."""
    return "GPU hours", LENT_HOURS if cost(record).endswith(NOT_KNOWN) else ""


def _asked_for(record: RunRecord) -> str:
    if record.accelerator is None:
        return ""
    gpus = next((h["gpus"] for h in record.history if h.get("what") == "session" and h.get("gpus")), None)
    return record.accelerator + (f"; Kaggle gave {machine_words(gpus)}" if gpus else "")


def started(record: RunRecord) -> datetime | None:
    return datetime.fromisoformat(record.history[0]["at"]).astimezone() if record.history else None


def _waiting(store: RunStore, record: RunRecord, now: datetime) -> list[tuple[str, str]]:
    """The time in Kaggle's queue: so far, with what earlier runs on the same kind of machine waited, or in the end."""
    waited = waited_s(record, now)
    if waited is None:
        return []
    if record.state not in ("PUSHED", "QUEUED"):
        return [("Waited", f"{duration(waited)} for a machine")] if waited >= NOTABLE_WAIT_S else []
    others = [
        r for r in store.all()
        if (r.gpu, r.accelerator) == (record.gpu, record.accelerator) and r.session_id and r.run_id != record.run_id
    ]  # fmt: skip
    before = sorted(w for r in others[-WAITS_COMPARED:] if (w := waited_s(r)) is not None)
    usual = ""
    if before:
        kind = "GPU run" if record.gpu else "run without a GPU"
        which = f"the last {len(before)} {kind.replace('run', 'runs', 1)}" if len(before) > 1 else f"the last {kind}"
        shortest, longest = duration(before[0]), duration(before[-1])
        usual = f"; {which} waited {shortest}" + (f" to {longest}" if longest != shortest else "")
    return [("Waiting", f"{duration(waited)} so far, free{usual}")]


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
        result = outcome(record, store.read_log(record.run_id))
        seconds = program_seconds(record) if record.finished else None if record.session_id else waited_s(record, now)
        cells = [
            str(numbers[record.run_id]),
            day_or_time(started(record), now),
            what(record),
            f"{marks[result.mark]} {result.text}",
            duration(seconds) if seconds else "",  # of a run that waits: for how long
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
    store: RunStore,
    record: RunRecord,
    marks: Mapping[str, str],
    now: datetime,
    width: int | None = None,
    advice: Sequence[str] = (),
) -> list[Line]:
    """One run: what it was, how it went, what it cost, where everything is. `width` as in table()."""
    numbers = store.numbers()
    log = store.read_log(record.run_id)
    number, result, at = numbers[record.run_id], outcome(record, log), started(record)
    programs = started_programs(record)
    day = "" if at is None else f"today at {at:%H:%M}" if at.date() == now.date() else f"{at.day} {at:%b %Y at %H:%M}"
    lines: list[Line] = [
        [(f"Run {number}", "bold"), ("   ", ""), (marks[result.mark], STYLES[result.mark]), (f" {result.text}", "")],
        [],
    ]
    seconds = program_seconds(record) if record.finished else None
    took = duration(seconds) if seconds else ""
    used = price(record) if record.gpu else "no GPU time"
    items: list[tuple[str, str]] = [
        ("Started", day),
        ("Command", record.command or ""),
        ("Program", "" if record.command else what(record)),  # recorded by a kgpu before 0.7.0
        ("Took", ", ".join(t for t in (took, used) if t)),
        lent_hours(record),
        ("Asked for", _asked_for(record)),
        *_waiting(store, record, now),
        *gpu_use(log),
        ("Error", why(record, log)),
        ("Where", "" if result.cause is None else result.cause.place),
        *failed_experiments(record, log),
        ("Programs", "\n".join([programs.sentence, *programs.errors]) if programs.failed else ""),
        ("Values", last_values(log, VALUES_SHOWN)),
        ("Code", code_changes(store, record, numbers)),
        ("Chain", f"part {record.chain_index} of up to {record.chain_total}" if record.chain_total > 1 else ""),
        ("Attempt", f"{record.gpu_attempt}, after a session without GPUs" if record.gpu_attempt > 1 else ""),
        ("Went on", f"as run {numbers[record.successor]}" if record.successor in numbers else ""),
        ("Advice", "\n".join(advice)),
        ("Results", shown_path(store, record)),
        ("Online", record.ref.url),
        ("Full log", f"kgpu logs {number}"),
    ]
    return lines + style.facts(items, width, {"Error": STYLES[BAD]})


def shown_path(store: RunStore, record: RunRecord, planned: bool = False) -> str:
    """The run's results folder, or nothing if it has none. `planned`: also before it exists."""
    folder = store.results_dir(record)
    if not planned and not (record.outputs_dir and folder.is_dir()):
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
    """Per GPU, while the program ran: how busy it was on average, the most memory it held, its highest temperature."""
    seen: dict[int, list[dict[str, Any]]] = {}
    totals: dict[int, float] = {}
    started = False  # installing packages before that is not the program's doing
    for raw in log.splitlines():
        event = parse_event(raw.split("] ", 1)[-1])
        if event is not None and event.type == EventType.START and not started:
            seen, started = {}, True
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
