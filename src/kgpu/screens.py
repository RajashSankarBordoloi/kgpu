"""What a run says when it starts, when it ends and when the user stops watching it. Each screen answers the same
questions: what is happening, what it costs, where the results are, what to do next."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kgpu import cause, results, style
from kgpu.dashboard import as_shown, track
from kgpu.diagnose import Diagnoser
from kgpu.events import parse_event
from kgpu.known_errors import advice
from kgpu.launch import LaunchPlan
from kgpu.numbering import KGPU_FOLDER
from kgpu.overview import (
    NOT_FINISHED,
    Outcome,
    cut_off,
    last_values,
    lent_hours,
    outcome,
    price,
    program_seconds,
    shown_path,
    started_programs,
    what,
    why,
)
from kgpu.progress import duration
from kgpu.protocol import EventType, stop_after
from kgpu.runs import GPU_ONLY_ERRORS, RunRecord, RunStore, smoke_verdict
from kgpu.style import BAD, DOT, NEUTRAL, NO_BREAK, OK, PARTLY, QUIET, STYLES, Line

FILES_SHOWN = 4
FOLDERS_SHOWN = 3
VALUES_SHOWN = 4
FEW_FILES = 5  # up to here, the folders say nothing new
LAST_LINES = 4  # of the program, when nothing says why it ended
LASTING = 0.25  # advice is repeated at the end if it held for this part of the time the program ran
KILLED = (-9, 137)
BY_THE_USER = "Canceled by request."  # what Kaggle says after `kgpu stop` and its own Cancel button


def start(
    record: RunRecord, number: int, plan: LaunchPlan, before: str, sends: str, installs: str, results: str,
    width: int | None, warn_margin_s: int | None = None
) -> list[Line]:  # fmt: skip
    """`sends`: see sending(). `results`: the folder they will come to. `warn_margin_s`: as in the settings."""
    title: Line = [(f"Run {number}", "bold"), (f"   {what(record)}{', free test' if record.smoke else ''}", "")]
    items = [
        (("GPUs", gpus(plan)) if record.gpu else ("Where", "Kaggle, without a GPU")),
        ("Cost", limit(record)),
        ("Time", "" if warn_margin_s is None else time_to_work(record, warn_margin_s)),
        ("Before", before),
        ("Sends", sends),
        ("Installs", installs),
        ("Results", f"{results} when it ends"),
        ("Online", record.ref.url),
    ]
    return [[], title, *style.facts(items, width), []]


def by_folder(files: Iterable[str]) -> list[tuple[str, list[str]]]:
    """The project's top folders with their files, the fullest first; files outside of folders come last, as ""."""
    found: dict[str, list[str]] = {}
    for name in files:
        found.setdefault(name.split("/", 1)[0] if "/" in name else "", []).append(name)
    return sorted(found.items(), key=lambda item: (item[0] == "", -len(item[1]), item[0]))


def sending(files: Sequence[str], size: int) -> str:
    """How much goes to Kaggle, from where, and that nobody else sees it: enough to notice what should not go."""
    total = f"{len(files)} file{'s' if len(files) != 1 else ''}, {size_words(size)}, privately"
    folders = [f"{name}/ {len(inside)}" for name, inside in by_folder(files) if name]
    if not folders or len(files) <= FEW_FILES:
        return total
    more = ", ..." if len(folders) > FOLDERS_SHOWN else ""
    return f"{total} ({', '.join(folders[:FOLDERS_SHOWN])}{more})"


def gpus(plan: LaunchPlan) -> str:
    if plan.accelerator:
        return f"{plan.accelerator}, {_on_lent(plan)}"
    if plan.launch == "sweep":
        return "one experiment on each"
    if plan.launch == "torchrun":
        return f"both: {plan.reason.split(': ', 1)[-1]}"
    if plan.reason.startswith("single process"):
        return "one (DistributedDataParallel or kgpu sweep would use both)"
    return plan.reason


def _on_lent(plan: LaunchPlan) -> str:
    """Nothing about how many there are: that is known when the job starts."""
    if plan.launch == "sweep":
        return "one experiment on each"
    if plan.launch == "torchrun":
        return f"one process on each: {plan.reason.split(': ', 1)[-1]}"
    if plan.reason.startswith("single process"):
        return "one process (DistributedDataParallel or kgpu sweep would use several)"
    return plan.reason


def limit(record: RunRecord) -> str:
    longest = duration(record.time_limit_s)
    if not record.gpu:
        return f"free, at most {longest}"
    if record.chain_total > 1:
        longest = f"{record.chain_total} runs of {longest}"
    left = record.quota_left_s
    if record.accelerator:
        of = "GPU hours" if left is None else f"{left / 3600:.1f} GPU hours left"
        return f"at most {longest} on it; Kaggle can count a lent GPU faster than that against your {of}"
    return f"at most {longest}" + ("" if left is None else f" of your {left / 3600:.1f} GPU hours left")


def time_to_work(record: RunRecord, warn_margin_s: int) -> str:
    """The limit is when Kaggle stops the run. A program gets less than that, which decides how much fits into it."""
    seconds = stop_after(record.time_limit_s, warn_margin_s)
    if seconds <= 0:
        return ""
    whole = seconds - seconds % 60 if seconds >= 3600 else seconds  # never more than it gets
    who = "experiments are" if record.launch == "sweep" else "your script is"
    each = " each" if record.chain_total > 1 else ""
    return f"{duration(record.time_limit_s)} at most{each}; {who} asked to stop after {exact(whole)}"


def without_you(record: RunRecord, number: int, width: int | None) -> list[Line]:
    """After Ctrl-C, and with --detach."""
    began = next((h["at"] for h in reversed(record.history) if h.get("what") == "session"), None)
    if began is None:
        title: Line = [(f"Run {number} stays in Kaggle's queue.", "bold"), (" Waiting is free.", "")]
    else:
        used = (datetime.now(UTC) - datetime.fromisoformat(began)).total_seconds()
        so_far = f" {duration(used)} of GPU time so far." if record.gpu else ""
        title = [(f"Run {number} goes on without you.", "bold"), (so_far, "")]
    commands = [
        ("Watch it", f"kgpu attach {number}"),
        ("See all runs", "kgpu runs"),
        ("Cancel it", f"kgpu stop {number}"),
    ]
    return [[], title, [], *style.facts(commands, width), []]


def end(
    store: RunStore,
    record: RunRecord,
    marks: Mapping[str, str],
    width: int | None,
    table: Table | None = None,
    counts: Outcome | None = None,
    hint: str | None = None,
) -> list[Line]:
    """`table`, `counts`: a sweep's results, over all its sessions."""
    number, log = store.number(record.run_id), store.read_log(record.run_id)
    result = counts or outcome(record, log)
    said, after = _headline(record, number, result, log)
    used = _price(record)
    title: Line = [(f"{marks[result.mark]} ", STYLES[result.mark]), (said, "bold"), (after, "")]
    if used:
        title.append((f"{marks[DOT]}{used}", ""))
    lines: list[Line] = [[], title, []]
    why = [_cut(line, width) for line in _why(record, result, log, width)]
    if why:
        lines += [*why, []]
    if table:
        lines += [*table.lines, []]
    logged = last_values(log, VALUES_SHOWN) if result.mark in (OK, PARTLY) and record.launch != "sweep" else ""
    items = [
        ("Last values", logged),
        *(table.facts if table else []),
        lent_hours(record),
        ("Results", _results(store, record, short=result.mark == BAD)),
        ("All settings", spreadsheet(store, record) if table and table.settings_left_out else ""),
        ("Next", _next(record, result, log) or (hint or "")),
        ("Full log", f"kgpu logs {number}" if result.mark == BAD or result.own_code else ""),
    ]
    lines += style.facts(items, width)
    for text in lasting_advice(log):
        lines += [[], *style.remark(text, width, marks[PARTLY])]
    return [*lines, []]


def spreadsheet(store: RunStore, record: RunRecord) -> str:
    folder = shown_path(store, record)
    return (
        f"{folder}{results.SPREADSHEET}"
        if folder and (store.results_dir(record) / results.SPREADSHEET).is_file()
        else ""
    )


def _cut(line: Line, width: int | None) -> Line:
    """Quoted code and output stay on one line: enough to recognise them. Everything else wraps."""
    if width is None or len(line) != 1 or line[0][1] != QUIET or len(line[0][0]) < width:
        return line
    return [(line[0][0][: width - 4] + "...", QUIET)]


def _price(record: RunRecord) -> str:
    if not record.gpu:
        return "free test, no GPU used" if record.smoke else "no GPU used"
    return "no GPU time used" if record.gpu_time_s == 0 else price(record)


def exact(seconds: float) -> str:
    """As measured, not as an estimate: 22 s, 3 min 22 s, 1 h 9 min."""
    whole = round(seconds)
    if 60 <= whole < 3600 and whole % 60:
        return f"{whole // 60} min {whole % 60} s"
    return duration(whole)


def _headline(record: RunRecord, number: int, result: Outcome, log: str) -> tuple[str, str]:
    seconds = program_seconds(record)
    took = exact(seconds) if seconds else ""
    inside, after = (f" in {took}", f" after {took}") if took else ("", "")
    run = f"Run {number}"
    if record.wrong_gpus:
        return f"{run} got {record.wrong_gpus}, not {record.accelerator}", ""
    if record.no_gpu:
        return f"{run} got no GPUs from Kaggle", ", so your program did not start"
    if record.state.startswith("CANCEL"):
        return f"{run} was cancelled", after
    if result.own_code:
        return f"{run} {result.text}", after
    if record.launch == "sweep" and result.text.endswith("worked"):
        return f"{run} finished", f"{inside}: {result.text.replace(' worked', ' experiments worked')}"
    if record.smoke and result.mark == OK:
        return f"{run}: no errors", inside + (NOT_FINISHED if cut_off(record) else "")
    programs = started_programs(record)
    if result.mark == PARTLY and not record.time_limit_reached and programs.failed:
        return f"{run} finished", f"{inside}, but {programs.text}"
    if result.mark == PARTLY:
        return f"{run} reached its time limit", after
    if result.mark == OK:
        return f"{run} finished", inside
    if record.exit_code in KILLED:
        return f"{run} was killed", after
    if record.exit_code == 0:
        return f"{run} ended, but Kaggle could not finish the session", ""
    return f"{run} {result.text if result.text == 'could not start' else 'failed'}", after


def _why(record: RunRecord, result: Outcome, log: str, width: int | None) -> list[Line]:
    lines = _why_it_ended(record, result, log, width)
    programs = started_programs(record)
    if not programs.failed or result.cause is not None:  # a cause that the log shows says more
        return lines
    if record.time_limit_reached or result.mark != PARTLY:  # else the headline says it
        lines = [*lines, [(f"  {programs.sentence}:", "")]]
    lines += [[(f"  {part}", STYLES[PARTLY])] for text in programs.errors for part in _wrapped(text, width)]
    if record.smoke and any(known in text for known in GPU_ONLY_ERRORS for text in programs.errors):
        lines.append([("  A free test has no GPU, so an error about a missing GPU is expected here.", "")])
    return lines


def _why_it_ended(record: RunRecord, result: Outcome, log: str, width: int | None) -> list[Line]:
    if record.wrong_gpus:
        text = "Your program did not start. Kaggle gives T4s, without saying why, when it does not lend you a GPU."
        return [[(f"  {part}", "")] for part in _wrapped(text, width)]
    if record.smoke and result.mark == OK:
        if record.exit_code == 0 and not record.time_limit_reached:
            return []
        reason = smoke_verdict(record, log)[1]
        return [[(f"  It {reason}.", "")]]
    if record.state.startswith("CANCEL") and record.failure and record.failure != BY_THE_USER:
        return [[(f"  {record.failure}", "")]]
    if result.mark == PARTLY and record.time_limit_reached and record.launch != "sweep":
        longest = duration(record.time_limit_s)
        text = f"Its limit is {longest}. kgpu asks a script to stop before that, so that it can save."
        return [[(f"  {part}", "")] for part in _wrapped(text, width)]
    if result.own_code:
        code = record.exit_code
        text = f"kgpu found no Python error in its log. What {code} means is up to your program."
        return [*([(f"  {part}", "")] for part in _wrapped(text, width)), *_last_printed(log)]
    if result.mark != BAD or record.no_gpu or record.launch == "sweep":
        return []
    found = result.cause
    if found is not None:
        lines: list[Line] = [[(f"  {part}", STYLES[BAD])] for part in _wrapped(found.text, width)]
        if found.place:
            lines += (
                [[(f"  {found.place}", "")], [(f"    {found.code}", QUIET)]]
                if found.code
                else [[("  ", ""), (found.place, "")]]
            )
        return lines
    said = why(record, log)
    lines = [[(f"  {part}", "")] for part in _wrapped(said, width)] if said else []
    if record.exit_code in KILLED:
        lines.append([("  Often this means that the machine's memory (RAM) was full.", "")])
    return lines + _last_printed(log)


def _wrapped(text: str, width: int | None) -> list[str]:
    return style.wrapped(text, width - 3) if width else [text]


def _last_printed(log: str) -> list[Line]:
    last = _last_lines(log)
    return [[("  The last lines it printed:", "")], *([(f"    {text}", QUIET)] for text in last)] if last else []


def _last_lines(log: str) -> list[str]:
    printed = []
    for text in cause.program_lines(log):
        shown = as_shown(text)
        if shown and shown.strip():
            printed.append(shown.rstrip())
    return printed[-LAST_LINES:]


WRONG_GPUS = (
    "check that you joined the competition, that it lends this GPU and that the name is right; most of these "
    "competitions want --no-internet"
)


def _next(record: RunRecord, result: Outcome, log: str) -> str:
    if record.wrong_gpus:
        return WRONG_GPUS
    if record.no_gpu:
        return "try again later, or use --gpus 0 for a run without a GPU"
    if record.smoke and result.mark == OK:
        needs_one = any(error in log for error in GPU_ONLY_ERRORS)
        free = "" if needs_one else "\nadd --gpus 0 if your script needs no GPU: that is free"
        return f"{_real_run(record)}{free}\nGPU speed and GPU memory were not tested"
    if result.own_code:
        return advice(log) or (f"check what {record.exit_code} means before a run with a GPU" if record.smoke else "")
    if result.mark == PARTLY and started_programs(record).failed:
        if record.smoke:
            return "find out why before a run with a GPU"
        if not record.time_limit_reached:
            return "find out why, and check that the results are complete"
    if result.mark == PARTLY and record.launch != "sweep" and record.chain_total == 1:
        return f"give it more time with --time, or save checkpoints and use --chain:\n{style.DOCS}long-runs.md"
    if record.launch == "sweep" and result.mark != OK and result.text.endswith("worked"):
        return "kgpu sweep --rest runs only what has no result yet"
    if result.mark in (BAD, NEUTRAL) and record.launch != "sweep":
        if fix := advice(log):
            return fix
        if result.cause is not None:
            return "fix it, then run the same command again"
    return ""


def _real_run(record: RunRecord) -> str:
    """The free test's command as a real run."""
    ours, dashes, theirs = (record.command or f"kgpu run {what(record)}").partition(" -- ")
    return re.sub(r" --smoke\b| --time[ =]\S+", "", ours).replace("kgpu try", "kgpu run", 1) + dashes + theirs


def _results(store: RunStore, record: RunRecord, short: bool) -> str:
    """`short`: only the folder. After a failure the cause has to stay near the end of the screen."""
    folder = shown_path(store, record)
    if not folder:
        return ""
    found = _files(store.results_dir(record))
    if record.launch == "sweep":
        return folder
    if not found:
        return "" if short else "none: your program saved no files"
    if short:
        return folder
    listed, more = _listing(found)
    width = max(len(name) for name, _ in listed)
    lines = [folder, *(f"  {name:<{width}}  {what_is_there}" for name, what_is_there in listed)]
    return "\n".join([*lines, *([f"  and {more} more file{'s' if more > 1 else ''}"] if more > 0 else [])])


def _listing(found: Sequence[tuple[str, int]]) -> tuple[list[tuple[str, str]], int]:
    """The lines for the screen, and how many files they leave out. Files first, then folders in one line each: hundreds
    of pictures in a folder would hide the result next to it. If everything is in one folder, its content is listed."""
    top = posixpath.commonpath([posixpath.dirname(name) for name, _ in found])
    folders: dict[str, list[tuple[str, int]]] = {}
    for name, size in found:
        inside, slash, _ = name.removeprefix(f"{top}/").partition("/")
        folders.setdefault(posixpath.join(top, inside) + "/" if slash else "", []).append((name, size))
    files = folders.pop("", [])
    for name in [name for name, content in folders.items() if len(content) == 1]:
        files += folders.pop(name)  # its only file says more than the folder
    files = _biggest_first(files)[:FILES_SHOWN]
    totals = _biggest_first((name, sum(size for _, size in content)) for name, content in folders.items())
    lines = [(name, size_words(size)) for name, size in files]
    left_out = len(found) - len(files)
    for name, size in totals[:FOLDERS_SHOWN]:
        lines.append((name, f"{len(folders[name])} files, {size_words(size)}"))
        left_out -= len(folders[name])
    return lines, left_out


def _biggest_first(sizes: Iterable[tuple[str, int]]) -> list[tuple[str, int]]:
    return sorted(sizes, key=lambda item: (-item[1], item[0]))


def _files(folder: Path) -> list[tuple[str, int]]:
    """The run's own files."""
    found = []
    for path in folder.rglob("*"):
        name = path.relative_to(folder)
        if path.is_file() and name.parts[0] != KGPU_FOLDER:
            found.append((name.as_posix(), path.stat().st_size))
    return found


def size_words(size: float) -> str:
    for unit in ("bytes", "KB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def lasting_advice(log: str) -> list[str]:
    """What would make the program faster, if it was so for a good part of the run and not only for a moment."""
    diagnoser, samples = Diagnoser(), 0
    held: dict[str, int] = {}
    texts: dict[str, str] = {}
    for raw in log.splitlines():
        event = parse_event(raw.split("] ", 1)[-1])
        if event is None:
            continue
        track(diagnoser, event)
        if event.type != EventType.SAMPLE:
            continue
        samples += diagnoser.running
        for found in diagnoser.update(event.data):
            if found.level == "warn":
                held[found.key] = held.get(found.key, 0) + 1
                texts[found.key] = found.message
    if len(diagnoser.used) > 1:  # the second GPU got its work later
        held.pop("one_gpu_idle", None)
    counted = {"slow_format"}  # known only from the counts at the end
    return [texts[key] for key in held if key in counted or held[key] >= LASTING * max(1, samples)]


@dataclass
class Table:
    """A sweep's experiments, or several runs: the lines, what to say below them, and whether settings were left out."""

    lines: list[Line]
    facts: list[tuple[str, str]]
    settings_left_out: bool = False


def experiments(
    store: RunStore,
    rows: Sequence[results.Row],
    spec: results.ResultSpec | None,
    marks: Mapping[str, str],
    width: int | None,
) -> Table:
    """The best first if the user said what counts. The settings that differ get a column each, but only if all of them
    fit: with some of them hidden, two experiments could look the same. Otherwise the winner's are written out below."""
    numbers = store.numbers()
    runs = any(row.name == row.run for row in rows)  # normal runs, which have no names of their own
    several = len({row.run for row in rows}) > 1 and not all(row.name == row.run for row in rows)
    head, body = results.short_table(rows, spec)
    names, values = results.differing(rows)

    def lay(settings: bool) -> list[tuple[str, str]]:
        cells = [["", head[0], *(names if settings else []), *head[1:], "time", *(["run"] if several else [])]]
        for rank, (row, line, its) in enumerate(zip(rows, body, values, strict=True), start=1):
            first = str(rank) if row.ok and spec is not None and row.best is not None else marks[_mark(row)]
            name = f"run {numbers.get(row.run, row.run)}" if row.name == row.run else row.name
            took = duration(row.seconds) if row.seconds else "-"
            run = [str(numbers.get(row.run, row.run))] if several else []
            cells.append([first, name, *(its if settings else []), *line[1:], took, *run])
        widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
        padded = [[text.ljust(w) for text, w in zip(line, widths, strict=True)] for line in cells]
        return [(f"  {first}", f"  {'  '.join(others)}") for first, *others in padded]

    laid = lay(True)
    fits = width is None or max(len(a + b.rstrip()) for a, b in laid) < width
    if not fits:
        laid = lay(False)
    lines: list[Line] = [[("".join(laid[0]).rstrip(), QUIET)]]
    whole = True
    for rank, (row, (first, others)) in enumerate(zip(rows, laid[1:], strict=True), start=1):
        if runs and not (fits and names):  # their arguments are all that tells them apart
            others += f"  {row.args}"
            if width is not None and len(first + others) >= width:
                others, whole = others[: max(0, width - len(first) - 4)] + "...", False
        lines.append([(first, STYLES[_mark(row)]), (others.rstrip(), "bold" if spec and rank == 1 else "")])
    best = ""
    if not fits and spec is not None and rows[0].best is not None and not (runs and whole):
        pairs = [value if name == results.UNNAMED else f"{name} {value}"
                 for name, value in zip(names, values[0], strict=True) if value != "-"]  # fmt: skip
        best = ", ".join(pair.replace(" ", NO_BREAK) for pair in pairs)
    return Table(lines, [("Best settings", best), *_without_result(store, rows)], settings_left_out=not fits)


def _mark(row: results.Row) -> str:
    if row.ok:
        return OK
    return NEUTRAL if not row.ran else PARTLY if row.ended == "time limit" else BAD


def _without_result(store: RunStore, rows: Sequence[results.Row]) -> list[tuple[str, str]]:
    """Why experiments failed or did not finish, each reason once."""
    reasons: dict[str, dict[str, list[str]]] = {"Failed": {}, "Not finished": {}}
    logs: dict[str, str] = {}
    numbers = store.numbers()
    for row in rows:
        if row.ok:
            continue
        log = logs.setdefault(row.run, store.read_log(row.run))
        found = cause.find(log, None if row.name == row.run else row.name)
        why = f"{found.kind}{f', {found.place}' if found.place else ''}" if found else row.ended
        name = f"run {numbers.get(row.run, row.run)}" if row.name == row.run else row.name
        reasons["Failed" if _mark(row) == BAD else "Not finished"].setdefault(why, []).append(name)
    return [(kind, "\n".join(f"{', '.join(who)}: {why}" for why, who in found.items()))
            for kind, found in reasons.items()]  # fmt: skip
