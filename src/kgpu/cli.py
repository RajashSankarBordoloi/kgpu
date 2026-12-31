"""Command-line entry point: one function per command; all Kaggle work goes through runs.py / kaggle_client.py."""

from __future__ import annotations

import argparse
import contextlib
import difflib
import errno
import logging
import os
import stat
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kgpu import __version__, parser, style
from kgpu.config import Settings, default_warn_margin, load_settings, parse_duration
from kgpu.dashboard import JsonReporter, PlainReporter, Reporter, RichReporter, metric_words
from kgpu.errors import (
    EXIT_CUT_SHORT,
    EXIT_DETACHED,
    EXIT_NO_GPU,
    KgpuError,
    QuotaError,
    TooManyRequestsError,
    UsageError,
)
from kgpu.kaggle_types import TERMINAL_STATES
from kgpu.known_errors import advice
from kgpu.packing import check_project_folder, find_project_root
from kgpu.patience import Patience
from kgpu.progress import duration
from kgpu.protocol import EventType, JobPaths, chain_continues
from kgpu.redact import redact

if TYPE_CHECKING:  # the commands import it when they need it
    from kgpu.kaggle_client import Kaggle
    from kgpu.runs import Prepared, RunRecord, RunStore

INLINE_HINT_BYTES = 512 * 1024  # a bundle this large may go up as a dataset: check quota before uploading it

# -- helpers ------------------------------------------------------------------------------------------------------


def _reporter(args: argparse.Namespace) -> Reporter:
    if getattr(args, "json", False):
        return JsonReporter()
    live_ok = sys.stdout.isatty() and os.environ.get("TERM") != "dumb" and not getattr(args, "plain", False)
    return RichReporter() if live_ok else PlainReporter()


def _client() -> Kaggle:
    from kgpu.auth import load_credentials
    from kgpu.kaggle_client import Kaggle

    return Kaggle(load_credentials())


def _connect(rep: Reporter) -> Kaggle:
    rep.busy("checking the Kaggle login")
    kaggle = _client()
    rep.close()  # what follows may ask the user something
    return kaggle


def _project(args: argparse.Namespace, overrides: dict[str, Any] | None = None) -> tuple[Path, Settings]:
    root = find_project_root(Path.cwd())
    return root, load_settings(root, {**(overrides or {}), **_fetch(args)})


def _fetch(args: argparse.Namespace) -> dict[str, list[str]]:
    """What the command says about the results to download: --pull and --exclude, comma-separated and repeatable."""
    given = {key: getattr(args, key, None) or [] for key in ("pull", "exclude")}
    return {key: [p.strip() for chunk in chunks for p in chunk.split(",") if p.strip()]
            for key, chunks in given.items() if chunks}  # fmt: skip


def _add_output_options(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--pull",
        action="append",
        metavar="GLOBS",
        help='download only these output files, e.g. "*.pt,metrics.csv" (comma-separated, repeatable; '
        'a pattern without "/" matches the file name anywhere)',
    )
    sp.add_argument("--exclude", action="append", metavar="GLOBS", help="do not download these output files")


def _confirm(question: str, verb: str) -> bool:
    """Ask yes/no on the terminal. Without one, refuse: on Windows a redirected NUL stdin even claims to be a
    terminal, so an empty read (EOF) is treated the same way."""
    refusal = UsageError(f"Refusing to {verb} without confirmation.", f"Pass --yes to {verb} non-interactively.")
    if not sys.stdin.isatty():
        raise refusal
    try:
        answer = input(f"{question} [y/N] ")
    except EOFError:
        print(file=sys.stderr)
        raise refusal from None
    return answer.strip().lower() in ("y", "yes")


def _fmt_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h"


def _named(rep: Reporter, store: RunStore, record: RunRecord) -> dict[str, Any]:
    """A run in a command's result: its number for people, also the id for programs (the fields before 0.7.0)."""
    number = store.number(record.run_id)
    return {"run": record.run_id, "number": number} if isinstance(rep, JsonReporter) else {"run": number}


def _say_goodbye(rep: Reporter, store: RunStore, record: RunRecord, result: bool = False) -> None:
    """The user stops watching (Ctrl-C, or --detach from the start): what goes on, and the way back."""
    from kgpu import screens

    rep.close()
    number = store.number(record.run_id)
    if isinstance(rep, JsonReporter):
        rep.info(f"run {number} goes on without you; kgpu attach {number} follows it, kgpu stop {number} cancels it")
    rep.show(screens.without_you(store.find(record.run_id), number, rep.width), result)


# -- commands -----------------------------------------------------------------------------------------------------


def cmd_login(args: argparse.Namespace) -> int:
    from kgpu.auth import browser_login, load_credentials
    from kgpu.errors import AuthError
    from kgpu.kaggle_client import Kaggle

    rep = _reporter(args)
    try:
        creds, said = load_credentials(), "Already signed in"
    except AuthError:
        rep.info("opening Kaggle's sign-in page (Kaggle's own login flow)")
        creds, said = browser_login(no_browser=args.no_browser), "Signed in"
    rep.busy("asking Kaggle for your GPU hours")
    try:
        q = Kaggle(creds).quota()
        hours = f"{_hours(q.remaining)} of {_hours(q.allowed)} left this week" if q.allowed else ""
    except KgpuError:
        hours = ""  # the sign-in worked all the same
    rep.close()
    if isinstance(rep, JsonReporter):
        rep.info(f"{said.lower()} as {creds.username}")
    facts = [
        ("GPU hours", hours),
        ("Next", "kgpu init my-project   an example to try\nkgpu try train.py      or test your own script for free"),
        ("Note", "GPUs need a verified phone number: kaggle.com > Settings"),
    ]
    title: style.Line = [(f"{rep.marks[style.OK]} ", style.STYLES[style.OK]), (f"{said} as {creds.username}", "bold")]
    rep.show([[], title, [], *style.facts(facts, rep.width), []], result=True)
    return 0


def cmd_quota(args: argparse.Namespace) -> int:
    rep = _reporter(args)
    q = _connect(rep).quota()
    local, running = q.refresh_at.astimezone(), q.reserved.total_seconds()
    if isinstance(rep, JsonReporter):
        rep.result(
            {
                "gpu_used": _fmt_hours(q.used.total_seconds()),
                "gpu_allowed": _fmt_hours(q.allowed.total_seconds()),
                "gpu_left": _fmt_hours(q.remaining.total_seconds()),
                "running_now": _fmt_hours(running) if running else None,
                "resets": f"{local:%a %Y-%m-%d %H:%M} local ({q.refresh_at:%H:%M} UTC)",
            }
        )
        return 0
    facts = [
        ("Used", f"{q.used.total_seconds() / 3600:.1f} h"),
        ("In use now", f"{running / 3600:.1f} h held by runs that are going on" if running else ""),
        ("New hours", f"{local:%A} {local.day} {local:%b, %H:%M}"),
    ]
    title: style.Line = [(f"{_hours(q.remaining)} of {_hours(q.allowed)} GPU hours left this week", "bold")]
    rep.show([[], title, *style.facts(facts, rep.width), []], result=True)
    return 0


def cmd_files(args: argparse.Namespace) -> int:
    """What a run would send. Nothing is sent, and no internet is needed."""
    from kgpu import screens
    from kgpu.inputs import parse_input
    from kgpu.packing import collect_files, idle_exclusions
    from kgpu.runs import local_folders

    rep = _reporter(args)
    root, settings = _project(args)
    check_project_folder(root)
    also = ("requirements.txt",) if settings.install_requirements else ()
    files = collect_files(root, local_folders(parse_input(text, root) for text in settings.data), settings.send, also)
    sizes = {name: (root / name).stat().st_size for name in files if (root / name).is_file()}
    idle = [_idle(text) for text in idle_exclusions(root, settings.send)]
    if isinstance(rep, JsonReporter):
        for text in idle:
            rep.warn(text)
        rep.result({"files": files, "bytes": sum(sizes.values())})
        return 0
    if args.all:
        rows = [(name, screens.size_words(sizes.get(name, 0))) for name in files]
    else:
        rows = [
            (f"{name}/" if name else "outside of folders",
             f"{len(inside)} file{'s' if len(inside) != 1 else ''}, "
             f"{screens.size_words(sum(sizes.get(f, 0) for f in inside))}")
            for name, inside in screens.by_folder(files)
        ]  # fmt: skip
    room = max((len(name) for name, _ in rows), default=0)
    count = f"{len(files)} file{'s' if len(files) != 1 else ''}"
    title: style.Line = [(f"{count}, {screens.size_words(sum(sizes.values()))}", "bold"), (f" from {root.name}/", "")]
    facts = [
        ("Goes to", "a private notebook, together with the script you start"),
        ("Choose", 'send = ["src", "!notes"] in kgpu.toml' if not settings.send else "send in kgpu.toml"),
        ("All files", "" if args.all else "kgpu files --all"),
    ]
    table: list[style.Line] = [[(f"  {name:<{room}}  ", ""), (size, style.QUIET)] for name, size in rows]
    notes = [line for text in idle for line in ([], *style.remark(text, rep.width, rep.marks[style.PARTLY]))]
    rep.show([[], title, [], *table, [], *style.facts(facts, rep.width), *notes, []], result=True)
    return 0


def _idle(entry: str) -> str:
    return f'"{entry}" in send leaves nothing out: no file or folder has such a name'


def _hours(time: timedelta) -> str:
    return f"{time.total_seconds() / 3600:.1f}".removesuffix(".0")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Can kgpu work here? One line for each thing it needs."""
    rep = _reporter(args)
    checks: list[tuple[str, str]] = [(style.OK, f"kgpu {__version__} on Python {sys.version.split()[0]}")]
    failed: KgpuError | None = None
    try:
        kaggle = _connect(rep)
        checks.append((style.OK, f"signed in to Kaggle as {kaggle.username}"))
        q = kaggle.quota()
        checks.append((style.OK, f"{_hours(q.remaining)} of {_hours(q.allowed)} GPU hours left this week"))
    except KgpuError as exc:
        failed = exc
        checks.append((style.BAD, exc.message + (f" {exc.hint}" if exc.hint else "")))
    if sys.stdout.isatty() and os.environ.get("TERM") != "dumb":
        checks.append((style.OK, "this terminal can show the live view"))
    else:
        checks.append((style.NEUTRAL, "plain lines: this is no interactive terminal, which the live view needs"))
    if rep.marks is style.WORDS:
        encoding = getattr(sys.stdout, "encoding", None) or "unknown"
        checks.append((style.NEUTRAL, f"words instead of symbols: the output's encoding is {encoding} "
                                      "(PYTHONIOENCODING=utf-8 changes it)"))  # fmt: skip
    if isinstance(rep, JsonReporter):
        for mark, text in checks:
            (rep.warn if mark == style.BAD else rep.info)(text)
    rep.close()
    rep.show([[(f"{rep.marks[mark]} ", style.STYLES[mark]), (text, "")] for mark, text in checks], result=True)
    return failed.exit_code if failed else 0


def _follow_to_end(
    kaggle: Kaggle, store: RunStore, record: RunRecord, rep: Reporter, root: Path, settings: Settings
) -> tuple[int, Path | None]:
    """Stream until the run ends, then fetch its outputs. -> (exit code for kgpu, local outputs folder or None)."""
    from kgpu import runs, screens

    number = store.number(record.run_id)
    rep.begin(number, queued=record.state in ("PUSHED", "QUEUED") and not record.session_id)
    ended = False
    try:
        patience = Patience(rep.offline)
        runs.follow(kaggle, store, record, rep.line, rep.event, rep.queued, patience)
        ended = True
        rep.busy("Kaggle is saving the files")
        runs.wait_terminal(kaggle, store, record, patience)
        runs.record_quota_after(kaggle, store, record)
        rep.busy("downloading the results")
        # A download that the connection does not carry has been tried several times already.
        pulled = patience.ask(
            lambda: runs.pull(kaggle, store, record, root, settings, rep.busy), waits_for=(TooManyRequestsError,)
        )
    except KeyboardInterrupt:
        if not ended:
            _say_goodbye(rep, store, record)
        else:
            rep.close()
            rep.info(f"run {number} has ended; kgpu attach {number} fetches its results")
        return EXIT_DETACHED, None
    except (KgpuError, OSError) as exc:
        # Never "run it again": that would start a second run and cost the GPU hours twice.
        raise _still_there(exc, number, ended) from exc
    finally:
        rep.close()
    dest = pulled[0] if pulled else None
    if isinstance(rep, JsonReporter):
        _report_end(rep, store, record, pulled)
    elif record.launch != "sweep":  # a sweep ends with the table of all its sessions
        rep.close()
        rep.show(screens.end(store, record, rep.marks, rep.width), result=True)
    ended_well = record.state == "COMPLETE" and record.exit_code in (0, None)
    return (0 if ended_well else 1), dest


def _still_there(exc: KgpuError | OSError, number: int, ended: bool) -> KgpuError:
    """What to say when following a run or fetching its results failed: nothing is lost, and how to go on."""
    where = "has ended, and its results are safe on Kaggle" if ended else "goes on on Kaggle"
    hint = f"Run {number} {where}. Go on with: kgpu attach {number}"
    if isinstance(exc, KgpuError):
        exc.hint = hint
        return exc
    if _reader_gone(exc):
        return KgpuError("The program that read kgpu's output has ended.", hint)
    said = "The disk is full" if exc.errno == errno.ENOSPC else "The results could not be written"
    return KgpuError(f"{said}: {exc.strerror or exc}.", hint)


def _report_end(rep: Reporter, store: RunStore, record: RunRecord, pulled: tuple[Path, int, int] | None) -> None:
    """The end of a run as one JSON object. The fields before 0.7.0 stay as they were."""
    from kgpu import cause, overview

    log = store.read_log(record.run_id)
    ended_well = record.state == "COMPLETE" and record.exit_code in (0, None)
    found = None if ended_well else cause.find(log)
    rep.result(
        {
            **_named(rep, store, record),
            "state": record.state,
            "exit_code": record.exit_code,
            **_facts(store, record, log_read=True),
            "failure": record.failure or None,
            "error": found.text if found else overview.why(record, log) or None,
            "error_at": found.place or None if found else None,
            **_failed_programs(record),
            "gpu_quota_used": _fmt_hours(record.gpu_time_s) if record.gpu_time_s else None,
            **_lent(record),
            "outputs": f"{pulled[0]} ({pulled[1]} files; {pulled[2]} unchanged project files skipped)"
            if pulled
            else "none saved",
        }
    )
    if not ended_well and (fix := advice(log)):
        rep.info(f"how to fix this error: {fix}")


def _lent(record: RunRecord) -> dict[str, Any]:
    """For programs that read the result: absent for a normal run."""
    return {"accelerator": record.accelerator} if record.accelerator else {}


def _failed_programs(record: RunRecord) -> dict[str, Any]:
    """For programs that read the result: absent if nothing that the script started is known to have failed."""
    from kgpu import overview

    found = overview.started_programs(record)
    if not found.failed:
        return {}
    return {"started_programs": {"count": found.count, "failed": found.failed, "errors": list(found.errors)}}


def _facts(store: RunStore, record: RunRecord, log_read: bool = False) -> dict[str, Any]:
    """What a program cannot tell from the state and the exit code: a run that was cut off by its time limit is COMPLETE
    with 0, too. null is not known: the run goes on, its log could not be read to the end, or Kaggle ended the session
    itself. `log_read`: this command has just followed the log to its end."""
    done = record.exit_code is not None  # from the job's last event, like time_limit_reached
    known = record.finished and (done or record.log_read or log_read)
    used, ran = (record.gpu_time_s, record.session_s) if known else (None, None)
    facts: dict[str, Any] = {
        "time_limit_reached": record.time_limit_reached if done else None,
        "gpu_hours": 0 if not record.gpu else None if used is None else round(used / 3600, 4),
        "session_seconds": None if ran is None else round(ran, 1),
        "free_test": record.smoke,
    }
    if record.smoke:
        facts |= dict(zip(("passed", "verdict"), _verdict(store, record) if known else (None, None), strict=True))
    return facts


def _verdict(store: RunStore, record: RunRecord) -> tuple[bool | None, str]:
    from kgpu import runs

    passed, why = runs.smoke_verdict(record, store.read_log(record.run_id))
    if not passed and record.state.startswith("CANCEL"):
        return None, "it was cancelled"
    return passed, why


def _time_before(store: RunStore, prepared: Prepared, limit_s: float) -> tuple[str, str | None]:
    """-> (how long the very same run took before, a warning if that is longer than the time limit)."""
    from kgpu.runs import times_before

    before = []
    # The run is already going: a damaged or incompatible old record must not stop kgpu from following it.
    with contextlib.suppress(Exception):
        before = times_before(store, prepared)
    if not before:
        return "", None
    shortest, longest = min(s for _, s in before), max(s for _, s in before)
    took = duration(longest)
    if duration(shortest) != took:
        took = f"{duration(shortest)} to {took}"
    times = f"the last {len(before)} times" if len(before) > 1 else f"on {before[0][0]}"
    late = f"it took longer than the time limit before: {took}, and now it may take {duration(limit_s)} at most"
    return f"the same run took {took} {times}", late if longest > limit_s else None


def _show_start(
    rep: Reporter, store: RunStore, prepared: Prepared, record: RunRecord, settings: Settings,
    installs: Sequence[tuple[str, str]], warnings: Sequence[str]
) -> None:  # fmt: skip
    """After the push. For programs (--json) the same facts as single messages."""
    from kgpu import overview, screens

    before, late = _time_before(store, prepared, settings.time_limit_s)
    number = store.number(record.run_id)
    said = [*prepared.warnings, *([late] if late else [])]
    if isinstance(rep, JsonReporter):
        rep.info(f"run {number}: version {record.version} queued", **_named(rep, store, record))
        if record.quota_left_s is not None:
            rep.info(f"GPU quota left this week: {_fmt_hours(record.quota_left_s)}")
        if before:
            rep.info(before)
        for text in said:
            rep.warn(text)
        return
    rep.close()
    what = "; ".join(text for level, text in installs if level == "info").removeprefix("installs in the job: ")
    folder = overview.shown_path(store, record, planned=True)
    sends = screens.sending(prepared.bundle.files, prepared.bundle.size)
    rep.show(
        screens.start(record, number, prepared.plan, before, sends, what, folder, rep.width, settings.warn_margin_s)
    )
    for text in [*(text for level, text in installs if level == "warn"), *warnings, *said]:
        rep.show([*style.remark(text, rep.width, rep.marks[style.PARTLY]), []])


def _slow_code(root: Path, prepared: Prepared, settings: Settings) -> list[str]:
    """Before a run or sweep on T4s: code that is slow there (bf16, nn.DataParallel, no mixed precision). None of it was
    measured on other GPUs. Only in the script and the project files it imports, and once for each kind of problem."""
    if not (prepared.plan.gpu and settings.lint) or prepared.plan.accelerator:
        return []
    from kgpu.lint import lint
    from kgpu.reach import reach

    entry = prepared.entry
    others = [f for f in reach(root, prepared.bundle.files, entry).files if f != entry]
    places: dict[str, list[Any]] = {}
    for finding in lint(root, [entry, *others]):
        places.setdefault(finding.message, []).append(finding)
    found = []
    for first, *more in places.values():
        also = f" (and {len(more)} more place{'s' if len(more) > 1 else ''})" if more else ""
        found.append(f"{first}{also}")
    return found


def _not_sent(root: Path, prepared: Prepared, settings: Settings) -> list[str]:
    """Before a run or sweep, on CPU too: git-ignored files that the script seems to need."""
    if not settings.lint:
        return []
    from kgpu.not_sent import by_reason, find_not_sent
    from kgpu.packing import collect_files, idle_exclusions, kept_out
    from kgpu.runs import local_folders

    experiments = prepared.config.get("sweep", {}).get("experiments", [])
    script_args = [
        *prepared.args,
        *(arg for experiment in experiments for arg in experiment["args"]),
    ]
    folders = local_folders(prepared.inputs)
    left_out: list[str] | None = None
    if settings.send:
        left_out = []
        with contextlib.suppress(UsageError):  # without the choice, the project can be too big to list
            left_out = collect_files(root, folders)
    found = find_not_sent(root, prepared.bundle.files, prepared.entry, script_args, folders, left_out)
    missing = by_reason(root, found, kept_out(root, settings.send)) if found else []
    return [*(str(part) for part in missing), *(_idle(text) for text in idle_exclusions(root, settings.send))]


def _check_project(
    rep: Reporter, root: Path, prepared: Prepared, settings: Settings
) -> tuple[list[tuple[str, str]], list[str]]:
    """What the job installs, and what kgpu noticed in the code. Programs (--json) get it at once."""
    from kgpu import runs, screens

    installs = runs.install_notes(root, settings)
    noticed = [*_not_sent(root, prepared, settings), *_slow_code(root, prepared, settings)]
    if noticed:
        noticed[-1] += "\n(lint = false in kgpu.toml turns these checks off)"
    if isinstance(rep, JsonReporter):
        rep.info(f"launch: {prepared.plan.reason}")
        rep.info(f"sends: {screens.sending(prepared.bundle.files, prepared.bundle.size)}")
        for level, text in installs:
            (rep.warn if level == "warn" else rep.info)(text)
        for text in noticed:
            rep.warn(text)
    kb = prepared.bundle.raw_bytes / 1024
    rep.busy(f"sending {root.name}: {len(prepared.bundle.files)} files, {kb:.0f} KB")
    return installs, noticed


def cmd_try(args: argparse.Namespace) -> int:
    """The same as a run, but short and without a GPU. Options that make no sense then are left out, and said."""
    options = {
        "--gpus": args.gpus,
        "--accelerator": args.accelerator,
        "--chain": args.chain > 1,
        "--detach": args.detach,
    }
    if ignored := [name for name, given in options.items() if given]:
        _reporter(args).info(f"a free test is one short run without a GPU: {', '.join(ignored)} left out")
    args.smoke, args.parallel, args.gpus, args.chain, args.detach = True, None, None, 1, False
    args.accelerator = None
    return cmd_run(args)


def _similar_scripts(path: Path) -> str:
    """Scripts here that could be meant: the same name in another folder, or a similar name."""
    here = [p for pattern in ("*.py", "*.ipynb", "*/*.py", "*/*.ipynb") for p in sorted(Path().glob(pattern))]
    near = [p for p in here if p.name == path.name]
    near = near or [p for p in here if difflib.get_close_matches(p.name, [path.name], cutoff=0.7)]
    return f"Did you mean {near[0].as_posix()}?" if near else "Give the script's path, for example: kgpu run train.py"


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    """The settings that the options of `kgpu run` and `kgpu sweep` replace."""
    if args.accelerator and (args.gpus == 0 or getattr(args, "smoke", False)):
        raise UsageError(f"--accelerator asks for a GPU, and {'--gpus 0' if args.gpus == 0 else '--smoke'} for none.")
    given = {
        "time_limit_s": parse_duration(args.time) if args.time else None,
        "internet": False if args.no_internet else None,
        "data": args.data or None,
        "secrets": args.secret or None,
        "accelerator": args.accelerator,
    }
    return {name: value for name, value in given.items() if value is not None}


def cmd_run(args: argparse.Namespace) -> int:
    from kgpu import overview, runs
    from kgpu.reach import reach

    if args.parallel:
        raise UsageError(
            "--parallel is gone: `kgpu sweep` runs experiments side by side for half the GPU hours.",
            "If each one needs both GPUs, start them one by one with `kgpu run --detach`.",
        )
    rep = _reporter(args)
    root, settings = _project(args, _overrides(args))
    entry = None if args.module else Path(args.path)
    if entry is not None and not entry.is_file():
        raise UsageError(f"There is no file {args.path} here.", _similar_scripts(Path(args.path)))
    if args.chain < 1:
        raise UsageError("--chain must be at least 1.")
    if args.smoke:
        if args.chain > 1 or args.detach:
            raise UsageError("--smoke is a short free test; leave out --chain and --detach.")
        if args.gpus not in (None, 0):
            raise UsageError("--smoke tests without a GPU; leave out --gpus.")
        if not args.time:
            settings = replace(settings, time_limit_s=runs.SMOKE_TIME_S,
                               warn_margin_s=default_warn_margin(runs.SMOKE_TIME_S))  # fmt: skip
    check_project_folder(root)
    rep.busy(f"packing {root}")
    kaggle = _connect(rep)
    gpus = 0 if args.smoke else args.gpus
    prepared = runs.prepare(
        kaggle,
        root,
        entry,
        list(args.script_args),
        gpus,
        settings,
        args.chain,
        args.smoke,
        module=args.module,
        launch=None if args.smoke else args.launch,
    )
    strings = reach(root, prepared.bundle.files, prepared.entry).strings
    for option, meant in args.doubtful:
        if option not in strings:  # the script's code does not have it either
            raise UsageError(
                f"{option} is not an option of kgpu, and {prepared.program} does not seem to have it either.",
                f"Did you mean {meant}? If it is for your script, write it after two dashes: -- {option}",
            )
    installs, noticed = _check_project(rep, root, prepared, settings)
    if shared := sorted(strings & set(args.taken) - {"--help"}):
        noticed.insert(0, f"{prepared.program} has its own {', '.join(shared)}: kgpu took yours. "
                          f"To give it to the script, write it after two dashes: -- {shared[0]} ...")  # fmt: skip
    if prepared.inputs or prepared.bundle.raw_bytes > INLINE_HINT_BYTES:
        runs.check_quota(kaggle, prepared, settings)  # before any upload: a refused run should not upload
    prepared = runs.stage(kaggle, prepared, settings, rep.info)
    store = runs.RunStore(root, settings)
    store.command, store.fetch = args.typed, _fetch(args)
    first = prepared.plan.gpu and not store.all()
    record = runs.submit(kaggle, store, prepared, settings)
    _show_start(rep, store, prepared, record, settings, installs, noticed)
    if first:
        rep.info("tip: `kgpu try` tests a script for free before it costs GPU time")
    if args.detach:
        _started_detached(rep, store, record)
        return 0
    if args.smoke:
        code, _dest = _follow_to_end(kaggle, store, record, rep, root, settings)
        if code == EXIT_DETACHED:
            return code
        ok, why = runs.smoke_verdict(record, store.read_log(record.run_id))
        if isinstance(rep, JsonReporter):
            (rep.info if ok else rep.warn)(f"free test {'passed' if ok else 'FAILED'}: {why}")
            programs = overview.started_programs(record)
            if ok and programs.failed:
                rep.warn(f"but {programs.text}: {'; '.join(programs.errors)}")
        return 0 if ok else 1
    return _follow_chain(kaggle, store, record, rep, root, settings, prepared)


def _started_detached(rep: Reporter, store: RunStore, record: RunRecord) -> None:
    if isinstance(rep, JsonReporter):
        rep.result({**_named(rep, store, record), "notebook": record.ref.url, "version": record.version})
    else:
        _say_goodbye(rep, store, record, result=True)


def cmd_sweep(args: argparse.Namespace) -> int:
    """A list of experiments of one script in one Kaggle 2x T4 session, two at a time: one session, one quota charge.
    Plain labelled lines (JSON with --json); each experiment's line is marked with its name by the job."""
    from kgpu import rest, runs
    from kgpu.sweep import read_sweep_file

    rep = _reporter(args)
    root, settings = _project(args, _overrides(args))
    if args.allow_changes and not args.rest:
        raise UsageError("--allow-changes belongs to --rest.", "A new sweep always uses the present files.")
    sweep = read_sweep_file(root / args.path)
    check_project_folder(root)
    rep.busy(f"packing {root}")
    kaggle = _connect(rep)
    store = runs.RunStore(root, settings)
    store.command, store.fetch = args.typed, _fetch(args)
    earlier: list[Any] = []
    if args.rest:
        earlier = _sweep_to_continue(kaggle, store)
        left = rest.what_is_left(sweep, earlier, rest.merged_rows(store, earlier, None))
        if not left.experiments:
            rep.info(
                f"nothing is left of sweep {store.number(earlier[0].run_id)}: "
                f"every experiment in {args.path} has finished"
            )
            _show_results(rep, store, rest.merged_rows(store, earlier, sweep.result), sweep.result)
            return 0
        names = ", ".join(e.name for e in left.experiments)
        rep.info(f"continuing sweep {store.number(earlier[0].run_id)}, {len(left.experiments)} to run: {names}")
        sweep = left
    prepared = runs.prepare(kaggle, root, None, [], args.gpus, settings, sweep=sweep)
    if earlier:
        path = Path(args.path).as_posix()
        changed, new = rest.check_same_files(prepared, earlier[0], path, args.allow_changes)
        if changed:
            rep.warn(f"the results come from different versions of the project: {rest.names(changed)} changed")
        if new:
            rep.info(f"new files since the first sweep, not used by the script as far as kgpu sees: {rest.names(new)}")
        prepared = replace(prepared, rest_of=earlier[0].run_id)
    installs, noticed = _check_project(rep, root, prepared, settings)
    runs.check_quota(kaggle, prepared, settings)  # one session: one quota charge
    prepared = runs.stage(kaggle, prepared, settings, rep.info)
    if earlier:
        rest.check_same_inputs(prepared, earlier[0])
    record = runs.submit(kaggle, store, prepared, settings)
    _show_start(rep, store, prepared, record, settings, installs, noticed)
    if args.detach:
        _started_detached(rep, store, record)
        return 0
    return _follow_sweep(kaggle, store, record, rep, root, settings, sweep.result)


def _follow_sweep(
    kaggle: Kaggle, store: Any, record: Any, rep: Reporter, root: Path, settings: Settings, spec: Any
) -> int:
    """Follow a sweep to its end (also when it queues itself again because Kaggle started it without its GPUs), then
    show the results of all its sessions."""
    from kgpu import overview, rest, results, screens

    code, followed = _follow_links(kaggle, store, record, rep, root, settings, None)
    if code == EXIT_DETACHED:
        return code
    last = followed[-1]
    rows = results.ranked(rest.merged_rows(store, rest.family(store, last), spec), spec)
    if rows and last.outputs_dir:
        (Path(last.outputs_dir) / results.SPREADSHEET).write_text(results.as_csv(rows, spec), encoding="utf-8")
    missing = sum(not row.ok for row in rows)
    if isinstance(rep, JsonReporter):
        _show_results(rep, store, rows, spec)
        if missing:
            rep.info(f"{missing} without a finished result: `kgpu sweep --rest` runs only those")
        return code
    counts = overview.sweep_outcome(len(rows) - missing, len(rows)) if rows and not last.no_gpu else None
    table = screens.experiments(store, rows, spec, rep.marks, rep.width) if rows else None
    rep.close()
    rep.show(
        screens.end(store, last, rep.marks, rep.width, table, counts, results.hint(rows, spec)),
        result=True,
    )
    return code


def _sweep_to_continue(kaggle: Kaggle, store: Any) -> list[Any]:
    """The project's newest sweep and the --rest runs that belong to it, all of them over and their logs read."""
    from kgpu import rest, runs

    newest = [r for r in store.all() if r.launch == "sweep"][-1:]
    if not newest:
        raise UsageError("There is no sweep to continue in this project.", "Start one with: kgpu sweep")
    records = rest.family(store, runs.latest_link(kaggle, store, newest[0]))
    for record in records:
        if record.experiments is None:
            raise UsageError(
                f"Sweep {store.number(record.run_id)} was made by a kgpu older than 0.6.0.", rest.NEW_SWEEP
            )
        if not (record.finished and runs.log_complete(store, record)):
            if not runs.refresh_state(kaggle, store, record).finished:
                raise UsageError(f"Sweep {store.number(record.run_id)} is still going on ({record.state}).",
                                 "Wait for it (kgpu attach), or cancel it first (kgpu stop).")  # fmt: skip
            runs.read_whole_log(kaggle, store, record)
    return records


def _with_gap(lines: list[Any]) -> list[Any]:
    return [*lines, []] if lines else []


def _show_results(rep: Reporter, store: RunStore, rows: list[Any], spec: Any, sheet: str = "") -> None:
    """The table of a sweep's experiments, or of several runs. `sheet`: the spreadsheet with everything, if any."""
    from kgpu import results, screens, style

    if not rows:
        return
    rows = results.ranked(rows, spec)
    if isinstance(rep, JsonReporter):
        head, cells = results.table(rows, spec)
        found = [dict(zip(head, line, strict=True)) for line in cells]
        rep.result(
            {"results": [{**one, "settings": results.settings(r.argv)[0]} for one, r in zip(found, rows, strict=True)]}
        )
    rep.close()
    table = screens.experiments(store, rows, spec, rep.marks, rep.width)
    facts = [*table.facts, ("All settings", sheet if table.settings_left_out else "")]
    rep.show([[], *table.lines, [], *_with_gap(style.facts(facts, rep.width))], result=True)
    if (note := results.hint(rows, spec)) is not None:
        rep.info(note)


def cmd_compare(args: argparse.Namespace) -> int:
    """The results of the newest sweep, or of the given runs, from their saved logs. Changes nothing on Kaggle."""
    from kgpu import rest, results, runs, screens
    from kgpu.sweep import read_sweep_file

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    if args.runs:
        records = [store.find(key) for key in args.runs]
    else:
        records = [r for r in store.all() if r.launch == "sweep"][-1:]
        if not records:
            raise UsageError("No sweep in this project yet.", "Name the runs: kgpu compare <run> <run> (see kgpu runs)")
        records = rest.family(store, records[0])
    path = root / args.file
    spec = read_sweep_file(path).result if path.is_file() else None
    kaggle = None
    for record in records:
        if record.finished and runs.log_complete(store, record):
            continue
        kaggle = kaggle or _connect(rep)
        if runs.refresh_state(kaggle, store, record).finished:
            runs.read_whole_log(kaggle, store, record)
        else:
            rep.warn(
                f"run {store.number(record.run_id)} is still going on: "
                "the table has only what was read so far (kgpu attach)"
            )
    if not args.runs:  # a sweep and its --rest runs are one table
        sheet = screens.spreadsheet(store, records[-1])
        _show_results(rep, store, rest.merged_rows(store, records, spec), spec, sheet)
        return 0
    rows = []
    for record in records:
        if log := store.read_log(record.run_id):
            rows += results.read_rows(log, record.run_id, record.args, spec)
    _show_results(rep, store, rows, spec)
    if not rows:
        rep.info("nothing to compare: these runs have not reported anything yet")
    return 0


def _follow_chain(
    kaggle: Kaggle, store: Any, record: Any, rep: Reporter, root: Path, settings: Settings, prepared: Any = None
) -> int:
    """Follow a run, and in a chain each next run the jobs start themselves. If a job could not start the next run
    (e.g. both GPU sessions were busy), an attached `kgpu run` starts it from here instead: `prepared` holds the
    code bundle it needs. `kgpu attach` (no bundle in hand) reports the stop instead."""
    from kgpu import runs

    code, followed = _follow_links(kaggle, store, record, rep, root, settings, prepared)
    first, last = followed[0], followed[-1]
    if code != EXIT_DETACHED and last.chain_total > 1 and last is not first:
        used = runs.total_gpu_time(followed)
        rep.result(
            {
                "chain_runs": f"{first.chain_index}-{last.chain_index} of {last.chain_total}",
                "chain_gpu_quota_used": _fmt_hours(used) if used else None,
            }
        )
    return code


def _follow_links(
    kaggle: Kaggle, store: Any, record: Any, rep: Reporter, root: Path, settings: Settings, prepared: Any
) -> tuple[int, list[Any]]:
    """-> (exit code for kgpu, the runs followed, in order)."""
    from kgpu import overview, runs, screens

    followed = [record]
    while True:
        code, dest = _follow_to_end(kaggle, store, record, rep, root, settings)
        if code == EXIT_DETACHED:
            return code, followed
        if record.successor:
            retried = bool((record.handoff or {}).get("retry"))
            record = store.find(record.successor)
            followed.append(record)
            if retried:
                rep.info(f"following the re-queued run, attempt {record.gpu_attempt} of {record.gpu_retries + 1}: "
                         f"version {record.version}")  # fmt: skip
            else:
                rep.info(f"following chain run {record.chain_index}/{record.chain_total}: version {record.version}")
            continue
        if record.wrong_gpus:
            if isinstance(rep, JsonReporter):  # people have the end screen, which says it
                rep.warn(f"{overview.why(record, '')}: {screens.WRONG_GPUS}")
            return EXIT_NO_GPU, followed
        if record.no_gpu:
            reason = (record.handoff or {}).get("reason")
            if reason and "retries used up" not in reason:  # stopped for another reason: say that one
                said = f"Kaggle started this session without a GPU and kgpu did not queue it again ({reason})"
            else:
                said = f"Kaggle gave no GPU after {record.gpu_attempt} attempt(s)"
            rep.warn(f"{said}; try again later, or use --gpus 0 for a CPU run")
            return EXIT_NO_GPU, followed
        if code != 0 or not chain_continues(record.exit_code, record.time_limit_reached, record.chain_index,
                                            record.chain_total):  # fmt: skip
            return code, followed  # failed, finished on its own, or the chain is used up
        checkpoints = runs.checkpoint_files(dest) if dest else {}
        if not checkpoints:
            rep.warn("the chain stopped: the run reached its time limit without a checkpoint in checkpoints/")
            rep.info("Save one with kgpu.Checkpointer (see `kgpu run --help`) so the next run can resume.")
            return 1, followed
        if prepared is None:
            reason = (record.handoff or {}).get("reason") or "the job did not start the next run"
            rep.warn(f"the chain stopped after run {record.chain_index}/{record.chain_total}: {reason}")
            return 1, followed
        rep.info(f"starting chain run {record.chain_index + 1}/{record.chain_total} from here instead")
        prepared = runs.next_link(prepared, record, checkpoints)
        record = runs.submit(kaggle, store, prepared, settings, parent=record)
        followed.append(record)
        rep.info(f"run {store.number(record.run_id)}: version {record.version} queued")


def cmd_attach(args: argparse.Namespace) -> int:
    from kgpu import runs
    from kgpu.sweep import read_sweep_file

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    asked = store.find(args.run)
    kaggle = _connect(rep)
    rep.busy(f"asking Kaggle about run {store.number(asked.run_id)}")
    record = Patience(rep.offline).ask(lambda: runs.latest_link(kaggle, store, asked))
    number = store.number(record.run_id)
    rep.info(f"attaching to run {number} ({record.notebook} v{record.version}){_chain_words(record)}")
    if record.fetch and not _fetch(args):  # attach has the last word, if it says anything about the results
        pull, exclude = (tuple(record.fetch.get(key, getattr(settings, key))) for key in ("pull", "exclude"))
        settings = replace(settings, pull=pull, exclude=exclude)
        verbs = {"pull": "downloads only", "exclude": "leaves out"}
        said = " and ".join(f"{verbs[key]} {', '.join(patterns)}" for key, patterns in record.fetch.items())
        rep.info(f"{said}, as given to kgpu {'sweep' if record.launch == 'sweep' else 'run'}; "
                 f"kgpu pull {number} fetches everything")  # fmt: skip
    if record.launch == "sweep":
        path = root / "sweep.toml"
        spec = read_sweep_file(path).result if path.is_file() else None
        return _follow_sweep(kaggle, store, record, rep, root, settings, spec)
    return _follow_chain(kaggle, store, record, rep, root, settings)


def _chain_words(record: Any) -> str:
    return f", chain run {record.chain_index}/{record.chain_total}" if record.chain_total > 1 else ""


def cmd_runs(args: argparse.Namespace) -> int:
    """All runs in a table, or one in detail. Kaggle is asked only about runs that had not ended when last seen."""
    from kgpu import overview, runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    if args.run is not None:
        return _show_run(rep, root, store, store.find(args.run))
    records = store.all()
    if not records:
        rep.info("no runs in this project yet")
        return 0
    everything = args.all or isinstance(rep, JsonReporter)
    kaggle = _look_again(rep, store, records if everything else records[-overview.SHOWN :])
    records = store.all()  # again: a job may have started the next run itself
    shown = records if everything else records[-overview.SHOWN :]
    if isinstance(rep, JsonReporter):
        numbers = store.numbers()
        for r in shown:
            rep.result({"run": r.run_id, "number": numbers[r.run_id], "state": r.state, "exit": r.exit_code,
                        "entry": r.entry, "version": r.version, **_facts(store, r)})  # fmt: skip
        return 0
    now = datetime.now().astimezone()
    rep.close()
    rep.show([[], *overview.table(store, shown, rep.marks, now, rep.width), []], result=True)
    if any(overview.lent_hours(r)[1] for r in shown):
        text = f"{overview.NOT_KNOWN}  time on a lent GPU, which Kaggle can count faster: see kgpu quota"
        rep.show([[(text, style.QUIET)]], result=True)
    if len(shown) < len(records):
        rep.show([[(f"{len(records) - len(shown)} older runs: kgpu runs --all", style.QUIET)]], result=True)
    if sys.stdout.isatty():  # the table is already there while Kaggle is asked, which takes a few seconds
        newest = store.number(shown[-1].run_id)
        left = _hours_left(kaggle)
        where = f"results in {settings.outputs_dir}/" if any(r.outputs_dir for r in shown) else ""
        known = [part for part in (left, where) if part]
        lines = [rep.marks[style.DOT].join(known)] if known else []
        rep.show([[(line, style.QUIET)] for line in [*lines, f"kgpu runs {newest} shows one run"]], result=True)
    return 0


def _show_run(rep: Reporter, root: Path, store: RunStore, record: RunRecord) -> int:
    from kgpu import overview, rest, results, screens, style
    from kgpu.sweep import read_sweep_file

    _look_again(rep, store, [record])
    record = store.find(record.run_id)
    if isinstance(rep, JsonReporter):
        rep.result(_status(store, record))
        return 0
    lasting = screens.lasting_advice(store.read_log(record.run_id))
    now = datetime.now().astimezone()
    rep.close()
    rep.show([[], *overview.details(store, record, rep.marks, now, rep.width, lasting), []], result=True)
    if record.launch == "sweep":
        path = root / "sweep.toml"
        spec = read_sweep_file(path).result if path.is_file() else None
        rows = results.ranked(rest.merged_rows(store, [record], spec), spec)
        if rows:  # why experiments failed stands above already
            table = screens.experiments(store, rows, spec, rep.marks, rep.width)
            facts = [fact for fact in table.facts if fact[0] != "Failed"]
            facts.append(("All settings", screens.spreadsheet(store, record) if table.settings_left_out else ""))
            rep.show([*table.lines, [], *_with_gap(style.facts(facts, rep.width))], result=True)
    return 0


def _look_again(rep: Reporter, store: RunStore, records: list[RunRecord]) -> Kaggle | None:
    """Bring runs that had not ended up to date. Without a connection, what is known is still shown."""
    from kgpu import runs

    unsure = [r for r in records if not r.finished or r.may_have_successor or (r.exit_code is None and not r.log_read)]
    if not unsure:
        return None
    try:
        kaggle = _connect(rep)
        rep.busy("asking Kaggle about runs that had not ended")
        problems = runs.bring_up_to_date(kaggle, store, unsure)
    except KgpuError as exc:
        rep.warn(f"showing what was known before: {exc.message}")
        return None
    for problem, numbers in problems.items():
        which = f"run {numbers[0]}" if len(numbers) == 1 else f"runs {', '.join(map(str, numbers))}"
        rep.warn(f"{which}: {problem}")
    return kaggle


def _hours_left(kaggle: Kaggle | None) -> str:
    try:
        left = (kaggle or _client()).quota().remaining.total_seconds()
    except KgpuError:
        return ""  # the table does not need it
    return f"{left / 3600:.1f} GPU hours left this week"


def cmd_status(args: argparse.Namespace) -> int:
    """Until 0.7.0 the way to look at one run. It still works, for the scripts that use it."""
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    if not record.finished or record.successor or record.may_have_successor:
        record = runs.latest_link(_connect(rep), store, record)
    code = _show_run(rep, root, store, record)
    if not isinstance(rep, JsonReporter):
        rep.info(f"`kgpu status` is now `kgpu runs {store.number(record.run_id)}`; `kgpu runs` shows all")
    return code


def _status(store: RunStore, record: RunRecord) -> dict[str, Any]:
    from kgpu.overview import why
    from kgpu.runs import waited_s

    handoff = record.handoff or {}
    retried = record.gpu_attempt > 1 or record.no_gpu
    return {
        "run": record.run_id,
        "number": store.number(record.run_id),
        "chain": f"run {record.chain_index} of up to {record.chain_total}" if record.chain_total > 1 else None,
        "chain_stopped": None if handoff.get("retry") else handoff.get("reason"),
        "gpu_attempt": f"{record.gpu_attempt} of {record.gpu_retries + 1}" if retried else None,
        "went_on_as": store.numbers().get(record.successor or ""),
        "no_gpu": None
        if not record.no_gpu
        else f"{why(record, '')}; the program did not run"
        if record.wrong_gpus
        else "Kaggle started this session without its GPUs; the program did not run",
        **_lent(record),
        "not_queued_again": handoff.get("reason") if handoff.get("retry") else None,
        "state": record.state,
        "failure": record.failure or None,
        "error": why(record, store.read_log(record.run_id)) or None,
        **_failed_programs(record),
        "exit_code": record.exit_code,
        **_facts(store, record),
        "notebook": f"{record.ref.url} (version {record.version})",
        "session": record.session_id,
        "waited_s": None if (waited := waited_s(record)) is None else round(waited),
        "launch": record.launch_reason,
        "outputs": record.outputs_dir,
    }


def cmd_logs(args: argparse.Namespace) -> int:
    """What the program has printed until now; `kgpu attach` is the command that goes on. kgpu's own data (GPU readings
    every 2 s) is for programs: with --json."""
    from kgpu import runs
    from kgpu.events import read_line

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    kaggle, number = _connect(rep), store.number(record.run_id)
    if not record.finished and runs.refresh_state(kaggle, store, record).state == "QUEUED":
        # there is no log yet, and Kaggle answers a request for one only after two minutes
        waited = f" for {duration(seconds)}" if (seconds := runs.waited_s(record)) else ""
        rep.info(f"run {number} has not started: it has been waiting for a machine{waited} (waiting is free); "
                 f"kgpu attach {number} follows it")  # fmt: skip
        return 0
    empty, silent, going = True, True, not record.finished
    for line in (kaggle.log_so_far if going else kaggle.stream_logs)(record.ref, record.version):
        empty = False
        if isinstance(rep, JsonReporter):
            rep.line(line)
            silent = False
        for text in line.text.split("\n"):
            printed, event = read_line(text)
            going = going and (event is None or event.type != EventType.DONE)
            if isinstance(rep, JsonReporter):
                continue
            if event is None or printed:
                rep.line(replace(line, text=printed))
            if event is not None and event.type == EventType.METRIC and (words := metric_words(event.data)):
                rep.info(words)
            silent = silent and event is not None and not printed and event.type != EventType.METRIC
    if empty and not going:
        state = runs.refresh_state(kaggle, store, record).state
        rep.info(f"run {number} has no log ({state})")
    elif silent:
        rep.info(f"run {number} has printed nothing so far")
    if going:
        rep.info(f"that is all until now; kgpu attach {number} follows the run")
    return 0


def _names_files(word: str) -> bool:
    return any(c in word for c in "*?./[")


def cmd_pull(args: argparse.Namespace) -> int:
    from kgpu import overview, runs

    rep = _reporter(args)
    words = list(args.words)
    args.run = words.pop(0) if words and not _names_files(words[0]) else None
    args.pull = [*words, *(args.pull or [])]
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    kaggle = _connect(rep)
    if args.run is None:
        record = runs.latest_link(kaggle, store, record)
    try:
        pulled = runs.pull(kaggle, store, record, root, settings, rep.info)
    except OSError as exc:
        raise _still_there(exc, store.number(record.run_id), ended=True) from exc
    if pulled is None:
        rep.info(f"run {store.number(record.run_id)} saved no outputs")
        return 0
    dest, written, skipped = pulled
    if isinstance(rep, JsonReporter):
        rep.result({"outputs": str(dest), "files": written, "unchanged_project_files_skipped": skipped})
    elif settings.pull and not any(
        runs.wanted(name, settings.pull, settings.exclude) and name not in JobPaths.KGPU_FILES
        for name in (f.relative_to(dest).as_posix() for f in dest.rglob("*") if f.is_file())
    ):
        rep.warn(f"no file of run {store.number(record.run_id)} matches {', '.join(settings.pull)}")
    else:
        what = "1 file" if written == 1 else f"{written} files"
        rep.close()
        rep.show([[(f"{what} in {overview.shown_path(store, record)}", "")]], result=True)
    return 0


def _notebooks_in_use(kaggle: Kaggle, store: Any, notebooks: set[str]) -> set[str]:
    """Which of these notebooks a run of this project is still using, as Kaggle says now.

    The local records are not enough: a record stays PUSHED or RUNNING until a kgpu command looks at the run again
    (a detached run that ended keeps it), and a chain link does not know the successor its job pushed until its
    log is read. So each run that may still be going on is followed to its newest link, and Kaggle is asked."""
    from kgpu import runs

    in_use = set()
    for record in store.all():
        if record.notebook not in notebooks:
            continue
        if record.finished and not record.may_have_successor:
            continue
        newest = runs.latest_link(kaggle, store, record)
        if not runs.refresh_state(kaggle, store, newest).finished:
            in_use.add(newest.notebook)
    return in_use


def cmd_clean(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    kaggle = _connect(rep)
    store = runs.RunStore(root, settings)
    items = runs.leftovers(kaggle, root, settings, args.all)
    if not items:
        rep.info("nothing to clean: no kgpu notebooks or datasets " + ("in this account" if args.all else
                 "from this project (kgpu clean --all lists every kgpu-... item in the account)"))  # fmt: skip
        return 0
    busy = _notebooks_in_use(kaggle, store, {item.ref for item in items})
    for item in items:
        size = f"  {runs._megabytes(item.size_bytes)}" if item.size_bytes is not None else ""
        note = "  (a run of this project is still active)" if item.ref in busy else ""
        rep.info(f"{item.kind:<8}  {item.ref}  {item.updated or '-'}{size}{note}")
    if any(item.ref in busy for item in items):
        raise UsageError("A run of this project is still active.", "Wait for it to end, or `kgpu stop` it, first.")
    what = f"these {len(items)} items" if len(items) > 1 else "this item"
    question = f"Delete {what} from Kaggle? A notebook goes with all its versions and outputs. This cannot be undone."
    if not args.yes and not _confirm(question, "delete"):
        rep.info("nothing deleted")
        return 0
    deleted = []
    for item in items:
        kaggle.delete(item)
        deleted.append(item.ref)
        rep.info(f"deleted {item.kind} {item.ref}")
    rep.result({"deleted": len(deleted)})
    return 0


def cmd_guide(args: argparse.Namespace) -> int:
    """The guide for AI coding assistants, in the open Agent Skills format (agentskills.io)."""
    from importlib import resources

    text = resources.files("kgpu").joinpath("templates", "SKILL.md").read_text(encoding="utf-8")
    if args.save is None:
        sys.stdout.write(text)
        return 0
    rep = _reporter(args)
    path = Path(args.save) / "kgpu" / "SKILL.md"  # the format wants the folder to have the skill's name
    if path.is_file() and path.read_text(encoding="utf-8") != text and not args.replace:
        raise UsageError(f"{path} exists and is different.", "Add --replace to write this kgpu's version over it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    rep.result({"wrote": str(path)})
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    from importlib import resources

    from kgpu.config import Settings, settings_template

    rep = _reporter(args)
    root = Path(args.folder).resolve()
    if root.exists() and not root.is_dir():
        raise UsageError(f"{args.folder} is not a folder.")
    check_project_folder(root)
    root.mkdir(parents=True, exist_ok=True)
    defaults = Settings()
    written = []
    template = resources.files("kgpu").joinpath("templates", "train.py").read_text(encoding="utf-8")
    for name, text in (("kgpu.toml", settings_template()), ("train.py", template)):
        path = root / name
        if path.exists():
            rep.info(f"kept your {name} (already there)")
            continue
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(name)
    gitignore = root / ".gitignore"
    present = gitignore.read_text(encoding="utf-8").splitlines() if gitignore.is_file() else []
    missing = [
        f"{d}/" for d in (defaults.state_dir, defaults.outputs_dir) if f"{d}/" not in present and d not in present
    ]
    if missing:
        with gitignore.open("a", encoding="utf-8", newline="\n") as fh:
            lead = "\n" if present and present[-1].strip() else ""
            fh.write(lead + "# kgpu: run records and downloaded outputs\n" + "\n".join(missing) + "\n")
        written.append(".gitignore")
    rep.result({"wrote": ", ".join(written) or "nothing", "next": "kgpu try train.py, then kgpu run train.py"})
    return 0


SHELL_SUFFIX = "-shell"  # the interactive session's own notebook: <notebook>-shell


def cmd_shell(args: argparse.Namespace) -> int:
    from kgpu import shell
    from kgpu.kaggle_types import KernelRef
    from kgpu.packing import build_bundle, notebook_slug

    rep = PlainReporter() if not args.json else JsonReporter()  # the prompt owns the terminal: no live panel
    root, settings = _project(args)
    check_project_folder(root)
    rep.info(f"project folder: {root}")
    gpu = args.gpus != 0
    kaggle = _connect(rep)
    before = kaggle.quota() if gpu else None
    if before is not None and before.remaining.total_seconds() < settings.min_quota_s:
        raise QuotaError(f"Only {before.remaining.total_seconds() / 60:.0f} min of GPU quota left this week.",
                         "CPU sessions (--gpus 0) cost no GPU quota.")  # fmt: skip
    bundle = build_bundle(root, send=settings.send)
    base = settings.notebook or notebook_slug(root.name)
    ref = KernelRef(kaggle.username, base[: 50 - len(SHELL_SUFFIX)].rstrip("-") + SHELL_SUFFIX)
    kaggle.ensure_shell_notebook(ref)
    if gpu and settings.accelerator:
        rep.info(f"a shell cannot name a competition, so it runs on the T4s and not on {settings.accelerator}")
    machine = "GPU T4 x2" if gpu else "CPU"
    rep.info(f"starting a {machine} session; it uses {'GPU quota' if gpu else 'no GPU quota'} until it stops")
    started = time.monotonic()
    session_id, operation = kaggle.start_session(ref, gpu, settings.internet)
    stopped = False

    def stop() -> None:
        nonlocal stopped
        if not stopped:
            stopped = True
            kaggle.cancel(session_id)
            # charged from start to stop, like a batch session (measured: 19.1 s billed for a 20 s session)
            used = f", about {_fmt_hours(time.monotonic() - started)} of GPU quota" if gpu else ""
            rep.info(f"session {session_id} stopped after {(time.monotonic() - started) / 60:.1f} min{used}")

    try:
        api_url, browser_url = kaggle.session_url(operation)
        jupyter = shell.Jupyter(api_url)
        jupyter.start_kernel()
        shell.send_project(jupyter, bundle.zip_bytes, len(bundle.files), rep.info)
        rep.info(f"session {session_id} ready. :help lists kgpu's commands; exit or Ctrl-D stops the session "
                 f"(it also stops after {settings.shell_idle_s // 60} min without input)")  # fmt: skip
        session = shell.Shell(jupyter, browser_url, gpu, stop, rep.info, settings.shell_idle_s)
    except BaseException:
        stop()
        raise
    session.loop()
    return 0


def _discover_session(kaggle: Kaggle, record: Any, store: Any, wait_s: float) -> int | None:
    """Read the run's log from the start until its session event (the only source of a batch session id)."""
    from kgpu import runs
    from kgpu.events import parse_event

    deadline = time.monotonic() + wait_s
    for chunk in kaggle.stream_logs(record.ref, record.version):
        for text in chunk.text.split("\n"):
            event = parse_event(text)
            if event and event.type == EventType.SESSION and event.data.get("session_id"):
                record.session_id = int(event.data["session_id"])
                record.note("session", session_id=record.session_id)
                store.save(record)
                return int(record.session_id)
        if time.monotonic() > deadline:
            break
    runs.refresh_state(kaggle, store, record)
    return int(record.session_id) if record.session_id is not None else None


def cmd_stop(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    records = [store.find(key) for key in args.runs or [None]]  # all of them exist, before the first is stopped
    kaggle = _connect(rep)
    return max(_stop(rep, kaggle, store, record, args.yes) for record in records)


def _stop(rep: Reporter, kaggle: Kaggle, store: RunStore, record: RunRecord, yes: bool) -> int:
    from kgpu import runs

    number = store.number(record.run_id)
    record = runs.latest_link(kaggle, store, record)  # in a chain, the run going on now
    runs.refresh_state(kaggle, store, record)
    if record.finished:
        rep.info(f"run {number} already ended ({record.state})")
        return 0
    question = f"Cancel run {number} on Kaggle? Work not yet saved by the job is lost."
    if not yes and not _confirm(question, "cancel"):
        rep.info("not cancelled")
        return 0
    if record.state == "QUEUED":
        # A queued run has no session yet, and only a session can be cancelled (no API gives its id earlier;
        # the log stream answers HTTP 400 until the run starts). So wait for the start, then cancel at once.
        rep.info(
            f"run {number} is still in Kaggle's queue. Kaggle can cancel a run only once it starts, "
            "so kgpu waits for that and cancels it right away (queue time uses no quota; Ctrl-C stops waiting)"
        )
        try:
            runs.wait_while_queued(
                kaggle, record, lambda s: rep.info(f"still queued after {s / 60:.0f} min; waiting to cancel")
            )
        except KeyboardInterrupt:
            rep.info(f"not cancelled: run {number} stays in the queue. Later: kgpu stop {number}")
            return EXIT_DETACHED
        if runs.refresh_state(kaggle, store, record).finished:
            rep.info(f"run {number} ended before it could be cancelled ({record.state})")
            return 0
    session_id = record.session_id or _discover_session(kaggle, record, store, wait_s=180)
    if session_id is None:
        raise UsageError("The run has not started yet, so Kaggle cannot cancel it yet.", "Try again in a minute.")
    kaggle.cancel(session_id)
    record.note("cancel_requested", session_id=session_id)
    store.save(record)
    rep.info(f"cancel requested for session {session_id}; Kaggle confirms within about 20 s")
    for _ in range(12):
        runs.refresh_state(kaggle, store, record)
        if record.state in TERMINAL_STATES:
            break
        time.sleep(5)
    runs.record_quota_after(kaggle, store, record)
    if (
        record.state in TERMINAL_STATES
    ):  # its job may have pushed a run before the cancel landed (a re-queue, a chain's next run)
        newest = runs.latest_link(kaggle, store, record)
        if newest.run_id != record.run_id and not newest.finished:
            later = store.number(newest.run_id)
            rep.warn(f"run {number} had already queued itself again: run {later} (version "
                     f"{newest.version}). To cancel that one too: kgpu stop {later}")  # fmt: skip
    rep.result({**_named(rep, store, record), "state": record.state})
    return 0


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def _enable_debug_logging() -> None:
    """Library logs (HTTP requests from urllib3, kgpu's own) on stderr, with tokens scrubbed."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_RedactingFormatter("debug: %(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.DEBUG)


def _issues_url() -> str:
    """The issue tracker from the installed package's metadata (single source: pyproject.toml)."""
    from importlib import metadata

    try:
        for entry in metadata.metadata("kgpu").get_all("Project-URL") or []:
            label, _, url = entry.partition(",")
            if label.strip().lower() == "issues":
                return str(url).strip()
    except metadata.PackageNotFoundError:
        pass
    return "the project's issue tracker"


# -- parser -------------------------------------------------------------------------------------------------------


def _close_panel() -> None:
    if RichReporter.open is not None:
        RichReporter.open.close()


def _reader_gone(exc: BaseException) -> bool:
    """Whether `exc` comes from writing to a pipe whose reader has ended (`kgpu logs | head`). Windows calls that an
    "invalid argument", which can mean other things too, so this tries: only a real write shows it."""
    if not isinstance(exc, OSError) or exc.errno not in (errno.EPIPE, errno.EINVAL):
        return False
    for stream in (sys.stdout, sys.stderr):
        try:
            if stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode):
                os.write(stream.fileno(), b"\n")
        except ValueError:  # not a real file, e.g. in a test or a notebook
            continue
        except OSError as again:
            if again.errno in (errno.EPIPE, errno.EINVAL):
                return True
    return False


def _drop_output() -> None:
    """Send what a closed pipe did not take nowhere, or Python reports it once more when it exits."""
    nowhere = os.open(os.devnull, os.O_WRONLY)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except OSError:
            os.dup2(nowhere, stream.fileno())
    os.close(nowhere)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    args = parser.parse(sys.argv[1:] if argv is None else argv)
    if args.debug:
        _enable_debug_logging()
    try:
        code = _call(args)
    except OSError as exc:
        if not _reader_gone(exc):
            raise
        _drop_output()
        code = EXIT_CUT_SHORT
    try:
        sys.stdout.flush()  # the last lines may still wait here, and Python would report a closed pipe itself
    except OSError as exc:
        if _reader_gone(exc):
            _drop_output()
    return code


def _call(args: argparse.Namespace) -> int:
    """Run the command. Errors become a message and an exit code, except a closed pipe: nobody would read it."""
    try:
        command: Callable[[argparse.Namespace], int] = globals()[f"cmd_{args.command}"]
        return command(args)
    except KgpuError as exc:
        _close_panel()
        style.complain(redact(exc.message), *([redact(exc.hint)] if exc.hint else []))
        if args.debug:
            print(redact(traceback.format_exc()), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        _close_panel()
        print("kgpu: interrupted", file=sys.stderr)
        return EXIT_DETACHED
    except Exception as exc:
        _close_panel()
        if _reader_gone(exc):
            raise
        style.complain(
            f"unexpected error: {redact(f'{type(exc).__name__}: {exc}')}",
            f"Run it again with --debug and report it at {_issues_url()}",
        )
        if args.debug:
            print(redact(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
