"""Command-line entry point: one function per command; all Kaggle work goes through runs.py / kaggle_client.py."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shlex
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kgpu import __version__, style
from kgpu.config import Settings, default_warn_margin, load_settings, parse_duration
from kgpu.dashboard import JsonReporter, PlainReporter, Reporter, RichReporter
from kgpu.errors import EXIT_DETACHED, EXIT_NO_GPU, KgpuError, QuotaError, UsageError
from kgpu.kaggle_client import TERMINAL_STATES, Kaggle
from kgpu.known_errors import advice
from kgpu.packing import check_project_folder, find_project_root
from kgpu.progress import duration
from kgpu.protocol import EventType, chain_continues
from kgpu.redact import redact

if TYPE_CHECKING:  # the commands import it when they need it
    from kgpu.runs import Prepared, RunRecord, RunStore

INLINE_HINT_BYTES = 512 * 1024  # a bundle this large may go up as a dataset: check quota before uploading it

RUN_HELP = "the run's number, see `kgpu runs`"

EXAMPLES = """examples:
  kgpu run train.py                 pack this project, run train.py on Kaggle's 2x T4, stream logs, fetch outputs
  kgpu run train.py -- --epochs 5   arguments after -- go to your script
  kgpu run prep.py --gpus 0         run on a free CPU session (no GPU quota used)
  kgpu run train.py --smoke         quick check on a free CPU session before spending GPU time
  kgpu run train.py --detach        start it and return; follow later with `kgpu attach`
  kgpu run train.py --chain 3       past 12 h: each run resumes from the last kgpu.Checkpointer checkpoint
  kgpu run train.py --data ./data   upload ./data once (private dataset); the job reads it at $KGPU_DATA
  kgpu run train.py --pull "*.pt"   download only the .pt outputs (and kgpu's own small files)
  kgpu run train.py --parallel "--lr 1e-3" --parallel "--lr 3e-4"   two runs side by side
  kgpu runs                         list this project's runs
  kgpu stop                         cancel the latest run
"""


# -- helpers ------------------------------------------------------------------------------------------------------


def _reporter(args: argparse.Namespace) -> Reporter:
    if getattr(args, "json", False):
        return JsonReporter()
    live_ok = sys.stdout.isatty() and os.environ.get("TERM") != "dumb" and not getattr(args, "plain", False)
    return RichReporter() if live_ok else PlainReporter()


def _connect(rep: Reporter) -> Kaggle:
    from kgpu.auth import load_credentials

    rep.busy("checking the Kaggle login")
    kaggle = Kaggle(load_credentials())
    rep.close()  # what follows may ask the user something
    return kaggle


def _project(args: argparse.Namespace, overrides: dict[str, Any] | None = None) -> tuple[Path, Settings]:
    root = find_project_root(Path.cwd())
    overrides = dict(overrides or {})
    for key in ("pull", "exclude"):  # --pull / --exclude: comma-separated glob patterns, repeatable
        given = getattr(args, key, None)
        if given:
            overrides[key] = [p.strip() for chunk in given for p in chunk.split(",") if p.strip()]
    return root, load_settings(root, overrides)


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

    rep = _reporter(args)
    try:
        creds = load_credentials()
        rep.info(f"already logged in to Kaggle as {creds.username} ({creds.method.lower()})")
    except AuthError:
        rep.info("opening Kaggle's sign-in page (Kaggle's own login flow)")
        creds = browser_login(no_browser=args.no_browser)
        rep.info(f"logged in as {creds.username}")
    rep.info("GPU sessions need a phone-verified Kaggle account (kaggle.com > Settings > Phone verification).")
    return 0


def cmd_quota(args: argparse.Namespace) -> int:
    rep = _reporter(args)
    q = _connect(rep).quota()
    local = q.refresh_at.astimezone()
    rep.result(
        {
            "gpu_used": _fmt_hours(q.used.total_seconds()),
            "gpu_allowed": _fmt_hours(q.allowed.total_seconds()),
            "gpu_left": _fmt_hours(q.remaining.total_seconds()),
            "running_now": _fmt_hours(q.reserved.total_seconds()) if q.reserved.total_seconds() else None,
            "resets": f"{local:%a %Y-%m-%d %H:%M} local ({q.refresh_at:%H:%M} UTC)",
        }
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    rep = _reporter(args)
    ok = True
    rep.info(f"kgpu {__version__}, Python {sys.version.split()[0]}")
    try:
        kaggle = _connect(rep)
        rep.info(f"login ok: {kaggle.username}")
        q = kaggle.quota()
        rep.info(
            f"GPU quota left: {_fmt_hours(q.remaining.total_seconds())} of {_fmt_hours(q.allowed.total_seconds())}"
        )
    except KgpuError as exc:
        ok = False
        rep.warn(f"{exc.message}" + (f"  Next: {exc.hint}" if exc.hint else ""))
    if sys.stdout.isatty() and os.environ.get("TERM") != "dumb":
        rep.info("output: live view (an interactive terminal); --plain or --json for logs and scripts")
    else:
        rep.info("output: plain lines (not an interactive terminal: the live view needs one)")
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    if "utf" not in enc:
        rep.warn(f"output encoding is {enc or 'unknown'}: symbols it cannot show print as '?' "
                 "(set PYTHONIOENCODING=utf-8 to avoid that)")  # fmt: skip
    rep.info("all checks passed" if ok else "some checks failed")
    return 0 if ok else 1


def _follow_to_end(
    kaggle: Kaggle, store: RunStore, record: RunRecord, rep: Reporter, root: Path, settings: Settings
) -> tuple[int, Path | None]:
    """Stream until the run ends, then fetch its outputs. -> (exit code for kgpu, local outputs folder or None)."""
    from kgpu import runs, screens

    rep.begin(store.number(record.run_id), queued=record.state in ("PUSHED", "QUEUED") and not record.session_id)
    try:
        runs.follow(kaggle, store, record, rep.line, rep.event, rep.queued)
    except KeyboardInterrupt:
        _say_goodbye(rep, store, record)
        return EXIT_DETACHED, None
    finally:
        rep.close()
    rep.busy("Kaggle is saving the files")
    runs.wait_terminal(kaggle, store, record)
    runs.record_quota_after(kaggle, store, record)
    rep.busy("downloading the results")
    pulled = runs.pull(kaggle, store, record, root, settings, rep.busy)
    dest = pulled[0] if pulled else None
    if isinstance(rep, JsonReporter):
        _report_end(rep, store, record, pulled)
    elif record.launch != "sweep":  # a sweep ends with the table of all its sessions
        rep.close()
        rep.show(screens.end(store, record, rep.marks, rep.width), result=True)
    ended_well = record.state == "COMPLETE" and record.exit_code in (0, None)
    return (0 if ended_well else 1), dest


def _report_end(rep: Reporter, store: RunStore, record: RunRecord, pulled: tuple[Path, int, int] | None) -> None:
    """The end of a run as one JSON object. The fields before 0.7.0 stay as they were."""
    from kgpu import cause

    log = store.read_log(record.run_id)
    ended_well = record.state == "COMPLETE" and record.exit_code in (0, None)
    found = None if ended_well else cause.find(log)
    rep.result(
        {
            **_named(rep, store, record),
            "state": record.state,
            "exit_code": record.exit_code,
            "failure": record.failure or None,
            "error": found.text if found else None,
            "error_at": found.place or None if found else None,
            "gpu_quota_used": _fmt_hours(record.gpu_time_s) if record.gpu_time_s else None,
            "outputs": f"{pulled[0]} ({pulled[1]} files; {pulled[2]} unchanged project files skipped)"
            if pulled
            else "none saved",
        }
    )
    if not ended_well and (fix := advice(log)):
        rep.info(f"how to fix this error: {fix}")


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
    from kgpu import screens

    before, late = _time_before(store, prepared, settings.time_limit_s)
    number = store.number(record.run_id)
    said = [*prepared.warnings, *([late] if late else [])]
    if isinstance(rep, JsonReporter):
        rep.info(f"run {number}: version {record.version} queued")
        if record.quota_left_s is not None:
            rep.info(f"GPU quota left this week: {_fmt_hours(record.quota_left_s)}")
        if before:
            rep.info(before)
        for text in said:
            rep.warn(text)
        return
    rep.close()
    what = "; ".join(text for level, text in installs if level == "info").removeprefix("installs in the job: ")
    rep.show(screens.start(record, number, prepared.plan, before, what, rep.width))
    for text in [*(text for level, text in installs if level == "warn"), *warnings, *said]:
        rep.show([*style.remark(text, rep.width, rep.marks[style.PARTLY]), []])


def _slow_code(root: Path, prepared: Prepared, settings: Settings) -> list[str]:
    """Before a GPU run or sweep: code that is slow on a T4 (bf16, nn.DataParallel, no mixed precision).
    Only in the script and the project files it imports, and once for each kind of problem."""
    if not (prepared.plan.gpu and settings.lint):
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


def _not_sent(root: Path, prepared: Prepared, settings: Settings, variants: Sequence[str] = ()) -> list[str]:
    """Before a run or sweep, on CPU too: git-ignored files that the script seems to need.
    `variants`: the extra arguments of each --parallel run."""
    if not settings.lint:
        return []
    from kgpu.not_sent import find_not_sent

    experiments = prepared.config.get("sweep", {}).get("experiments", [])
    script_args = [
        *prepared.args,
        *(arg for experiment in experiments for arg in experiment["args"]),
        *(arg for text in variants for arg in shlex.split(text)),
    ]
    folders = tuple(Path(i.ref) for i in prepared.inputs if i.kind == "local")
    found = find_not_sent(root, prepared.bundle.files, prepared.entry, script_args, folders)
    return [str(found)] if found else []


def _check_project(
    rep: Reporter, root: Path, prepared: Prepared, settings: Settings, variants: Sequence[str] = ()
) -> tuple[list[tuple[str, str]], list[str]]:
    """What the job installs, and what kgpu noticed in the code. Programs (--json) get it at once."""
    from kgpu import runs

    installs = runs.install_notes(root, settings)
    noticed = [*_not_sent(root, prepared, settings, variants), *_slow_code(root, prepared, settings)]
    if noticed:
        noticed[-1] += "\n(lint = false in kgpu.toml turns these checks off)"
    if isinstance(rep, JsonReporter):
        rep.info(f"launch: {prepared.plan.reason}")
        for level, text in installs:
            (rep.warn if level == "warn" else rep.info)(text)
        for text in noticed:
            rep.warn(text)
    kb = prepared.bundle.raw_bytes / 1024
    rep.busy(f"sending {root.name}: {len(prepared.bundle.files)} files, {kb:.0f} KB")
    return installs, noticed


def cmd_run(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    overrides: dict[str, Any] = {}
    if args.time:
        overrides["time_limit_s"] = parse_duration(args.time)
    if args.no_internet:
        overrides["internet"] = False
    if args.data:
        overrides["data"] = list(args.data)
    if args.secret:
        overrides["secrets"] = list(args.secret)
    root, settings = _project(args, overrides)
    entry = None if args.module else Path(args.path)
    if entry is not None and not entry.is_file():
        raise UsageError(f"{args.path} is not a file.", "Usage: kgpu run train.py [-- script args]")
    if args.chain < 1:
        raise UsageError("--chain must be at least 1.")
    if args.parallel and (args.chain > 1 or args.smoke):
        raise UsageError(
            "--parallel cannot be combined with --chain or --smoke.",
            "A chain's hand-off briefly needs both of Kaggle's GPU sessions.",
        )
    if args.parallel and len(args.parallel) < 2:
        raise UsageError(
            '--parallel needs two or more argument sets, e.g. --parallel "--lr 1e-3" --parallel "--lr 3e-4"'
        )
    if args.smoke:
        if args.chain > 1 or args.detach:
            raise UsageError("--smoke is a quick attached check; leave out --chain and --detach.")
        if args.gpus not in (None, 0):
            raise UsageError("--smoke runs on a free CPU session; leave out --gpus.")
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
    installs, noticed = _check_project(rep, root, prepared, settings, args.parallel or ())
    count = len(args.parallel or [None])
    if prepared.inputs or prepared.bundle.raw_bytes > INLINE_HINT_BYTES or count > 1:
        runs.check_quota(kaggle, prepared, settings, count)  # before any upload: a refused run should not upload
    prepared = runs.stage(kaggle, prepared, settings, rep.info)
    store = runs.RunStore(root, settings)
    store.command = args.typed
    if args.parallel:
        if not isinstance(rep, JsonReporter):
            for text in noticed:
                rep.warn(text)
        return _run_parallel(args, kaggle, store, prepared, rep, root, settings)
    first = prepared.plan.gpu and not store.all()
    record = runs.submit(kaggle, store, prepared, settings)
    _show_start(rep, store, prepared, record, settings, installs, noticed)
    if first:
        rep.info("tip: `kgpu run --smoke` tests a script for free before it spends GPU time")
    if args.detach:
        _started_detached(rep, store, record)
        return 0
    if args.smoke:
        code, _dest = _follow_to_end(kaggle, store, record, rep, root, settings)
        if code == EXIT_DETACHED:
            return code
        ok, why = runs.smoke_verdict(record, store.read_log(record.run_id))
        if isinstance(rep, JsonReporter):
            (rep.info if ok else rep.warn)(f"smoke check {'passed' if ok else 'FAILED'}: {why}")
        return 0 if ok else 1
    return _follow_chain(kaggle, store, record, rep, root, settings, prepared)


def _started_detached(rep: Reporter, store: RunStore, record: RunRecord) -> None:
    if isinstance(rep, JsonReporter):
        rep.result({**_named(rep, store, record), "notebook": record.ref.url, "version": record.version})
    else:
        _say_goodbye(rep, store, record, result=True)


def _run_parallel(
    args: argparse.Namespace, kaggle: Kaggle, store: Any, prepared: Any, rep: Reporter, root: Path, settings: Settings
) -> int:
    """Run the same code once per --parallel argument set, side by side. Each run is followed in its own thread
    and labelled [1], [2], ... (the live panel shows one run, so plain lines are used). Kaggle runs at most two
    GPU sessions per account and refuses a third, so a third run waits here until a session ends."""
    from kgpu import runs
    from kgpu.auth import load_credentials

    for warning in prepared.warnings:
        rep.warn(warning)
    variants = [runs.variant(prepared, shlex.split(text)) for text in args.parallel]
    records: list[Any] = []
    results: dict[int, int] = {}
    threads: list[threading.Thread] = []

    def follow(index: int, record: Any) -> None:
        tag = f"[{index}] "
        own: Reporter = JsonReporter(tags={"parallel": index}) if args.json else PlainReporter(prefix=tag)
        try:  # one Kaggle client per thread: nothing shared between the followers
            code, _dest = _follow_to_end(Kaggle(load_credentials()), store, record, own, root, settings)
        except KgpuError as exc:
            own.warn(f"{exc.message}" + (f" ({exc.hint})" if exc.hint else ""))
            code = 1
        results[index] = code

    try:
        for index, (text, variant) in enumerate(zip(args.parallel, variants, strict=True), start=1):

            def waiting(index: int = index) -> None:
                rep.info(f"[{index}] waiting for a free GPU session (Kaggle allows 2 at once); asking every "
                         f"{runs.GPU_SLOT_POLL_S:.0f} s")  # fmt: skip

            record = runs.submit_when_free(kaggle, store, variant, settings, waiting)
            records.append(record)
            rep.info(f"[{index}] run {store.number(record.run_id)}: version {record.version} queued (args: {text})")
            if not args.detach:
                thread = threading.Thread(target=follow, args=(index, record), daemon=True)
                thread.start()
                threads.append(thread)
        if args.detach:
            rep.result({f"run_{i}": r.run_id for i, r in enumerate(records, start=1)})
            return 0
        while any(t.is_alive() for t in threads):
            for thread in threads:
                thread.join(timeout=0.5)
    except KeyboardInterrupt:
        rep.close()
        started = " ".join(r.run_id for r in records)
        rep.info(f"detached. Started runs keep running on Kaggle: {started or 'none'}")
        if len(records) < len(variants):
            rep.info(f"{len(variants) - len(records)} run(s) were not started")
        return EXIT_DETACHED
    finals = [store.find(record.run_id) for record in records]
    total = runs.total_gpu_time(finals)
    summary: dict[str, Any] = {}
    for index, final in enumerate(finals, start=1):
        summary[f"[{index}]"] = (
            f"run {store.number(final.run_id)}  {final.state}  exit {final.exit_code}  args: {args.parallel[index - 1]}"
        )
    summary["parallel_gpu_quota_used"] = _fmt_hours(total) if total else None
    rep.result(summary)
    return 0 if all(code == 0 for code in results.values()) and len(results) == len(variants) else 1


def cmd_sweep(args: argparse.Namespace) -> int:
    """A list of experiments of one script in one Kaggle 2x T4 session, two at a time: one session, one quota charge.
    Plain labelled lines (JSON with --json); each experiment's line is marked with its name by the job."""
    from kgpu import rest, runs
    from kgpu.sweep import read_sweep_file

    rep = _reporter(args)
    overrides: dict[str, Any] = {}
    if args.time:
        overrides["time_limit_s"] = parse_duration(args.time)
    if args.no_internet:
        overrides["internet"] = False
    if args.data:
        overrides["data"] = list(args.data)
    if args.secret:
        overrides["secrets"] = list(args.secret)
    root, settings = _project(args, overrides)
    if args.allow_changes and not args.rest:
        raise UsageError("--allow-changes belongs to --rest.", "A new sweep always uses the present files.")
    sweep = read_sweep_file(root / args.path)
    check_project_folder(root)
    rep.busy(f"packing {root}")
    kaggle = _connect(rep)
    store = runs.RunStore(root, settings)
    store.command = args.typed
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
        (Path(last.outputs_dir) / "results.csv").write_text(results.as_csv(rows, spec), encoding="utf-8")
    missing = sum(not row.ok for row in rows)
    if isinstance(rep, JsonReporter):
        _show_results(rep, store, rows, spec)
        if missing:
            rep.info(f"{missing} without a finished result: `kgpu sweep --rest` runs only those")
        return code
    counts = overview.sweep_outcome(len(rows) - missing, len(rows)) if rows and not last.no_gpu else None
    table = screens.experiments(store, rows, spec, rep.marks)
    rep.close()
    rep.show(
        screens.end(store, last, rep.marks, rep.width, table if rows else (), counts, results.hint(rows, spec)),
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


def _show_results(rep: Reporter, store: RunStore, rows: list[Any], spec: Any) -> None:
    """The table of a sweep's experiments, or of several runs."""
    from kgpu import results, screens

    if not rows:
        return
    rows = results.ranked(rows, spec)
    if isinstance(rep, JsonReporter):
        head, cells = results.table(rows, spec)
        rep.result({"results": [dict(zip(head, line, strict=True)) for line in cells]})
    rep.close()
    rep.show([[], *screens.experiments(store, rows, spec, rep.marks), []], result=True)
    if (note := results.hint(rows, spec)) is not None:
        rep.info(note)


def cmd_compare(args: argparse.Namespace) -> int:
    """The results of the newest sweep, or of the given runs, from their saved logs. Changes nothing on Kaggle."""
    from kgpu import rest, results, runs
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
        _show_results(rep, store, rest.merged_rows(store, records, spec), spec)
        return 0
    rows = []
    for record in records:
        if log := store.read_log(record.run_id):
            rows += results.read_rows(log, record.run_id, record.args, spec)
    _show_results(rep, store, rows, spec)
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
    from kgpu import runs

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
    record = store.find(args.run)
    kaggle = _connect(rep)
    record = runs.latest_link(kaggle, store, record)
    rep.info(
        f"attaching to run {store.number(record.run_id)} ({record.notebook} v{record.version}){_chain_words(record)}"
    )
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
                        "entry": r.entry, "version": r.version})  # fmt: skip
        return 0
    now = datetime.now().astimezone()
    rep.close()
    rep.show([[], *overview.table(store, shown, rep.marks, now, rep.width), []], result=True)
    if len(shown) < len(records):
        rep.show([[(f"{len(records) - len(shown)} older runs: kgpu runs --all", style.QUIET)]], result=True)
    if sys.stdout.isatty():  # the table is already there while Kaggle is asked, which takes a few seconds
        newest = store.number(shown[-1].run_id)
        left = _hours_left(kaggle)
        rep.show([[(f"{left}kgpu runs {newest} shows one run", style.QUIET)]], result=True)
    return 0


def _show_run(rep: Reporter, root: Path, store: RunStore, record: RunRecord) -> int:
    from kgpu import overview, rest, results, screens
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
        rep.show([*screens.experiments(store, rows, spec, rep.marks), []] if rows else [], result=True)
    return 0


def _look_again(rep: Reporter, store: RunStore, records: list[RunRecord]) -> Kaggle | None:
    """Bring runs that had not ended up to date. Without a connection, what is known is still shown."""
    from kgpu import runs
    from kgpu.auth import load_credentials

    unsure = [r for r in records if not r.finished or r.may_have_successor or (r.exit_code is None and not r.log_read)]
    if not unsure:
        return None
    try:
        kaggle = Kaggle(load_credentials())
        problems = runs.bring_up_to_date(kaggle, store, unsure)
    except KgpuError as exc:
        rep.warn(f"showing what was known before: {exc.message}")
        return None
    for problem in problems:
        rep.warn(problem)
    return kaggle


def _hours_left(kaggle: Kaggle | None) -> str:
    from kgpu.auth import load_credentials

    try:
        left = (kaggle or Kaggle(load_credentials())).quota().remaining.total_seconds()
    except KgpuError:
        return ""  # the table does not need it
    return f"{left / 3600:.1f} GPU hours left this week; "


def cmd_status(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    if not record.finished or record.successor or record.may_have_successor:
        kaggle = _connect(rep)
        record = runs.latest_link(kaggle, store, record)
        runs.refresh_state(kaggle, store, record)
    rep.result(_status(store, record))
    return 0


def _status(store: RunStore, record: RunRecord) -> dict[str, Any]:
    handoff = record.handoff or {}
    retried = record.gpu_attempt > 1 or record.no_gpu
    return {
        "run": record.run_id,
        "number": store.number(record.run_id),
        "chain": f"run {record.chain_index} of up to {record.chain_total}" if record.chain_total > 1 else None,
        "chain_stopped": None if handoff.get("retry") else handoff.get("reason"),
        "gpu_attempt": f"{record.gpu_attempt} of {record.gpu_retries + 1}" if retried else None,
        "no_gpu": "Kaggle started this session without its GPUs; the program did not run" if record.no_gpu else None,
        "not_queued_again": handoff.get("reason") if handoff.get("retry") else None,
        "state": record.state,
        "failure": record.failure or None,
        "exit_code": record.exit_code,
        "notebook": f"{record.ref.url} (version {record.version})",
        "session": record.session_id,
        "launch": record.launch_reason,
        "outputs": record.outputs_dir,
    }


def cmd_logs(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    kaggle = _connect(rep)
    empty = True
    for line in kaggle.stream_logs(record.ref, record.version):
        rep.line(line)
        empty = False
    if empty:
        state = runs.refresh_state(kaggle, store, record).state
        rep.info(f"run {store.number(record.run_id)} has no log ({state})")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    from kgpu import runs

    rep = _reporter(args)
    root, settings = _project(args)
    store = runs.RunStore(root, settings)
    record = store.find(args.run)
    kaggle = _connect(rep)
    if args.run is None:
        record = runs.latest_link(kaggle, store, record)
    pulled = runs.pull(kaggle, store, record, root, settings, rep.info)
    if pulled is None:
        rep.info(f"run {store.number(record.run_id)} saved no outputs")
        return 0
    dest, written, skipped = pulled
    rep.result({"outputs": str(dest), "files": written, "unchanged_project_files_skipped": skipped})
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
    rep.result({"wrote": ", ".join(written) or "nothing", "next": "kgpu run train.py --smoke, then kgpu run train.py"})
    return 0


SHELL_SUFFIX = "-shell"  # the interactive session's own notebook: <notebook>-shell


def cmd_shell(args: argparse.Namespace) -> int:
    from kgpu import shell
    from kgpu.kaggle_client import KernelRef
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
    bundle = build_bundle(root)
    base = settings.notebook or notebook_slug(root.name)
    ref = KernelRef(kaggle.username, base[: 50 - len(SHELL_SUFFIX)].rstrip("-") + SHELL_SUFFIX)
    kaggle.ensure_shell_notebook(ref)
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
    record = store.find(args.run)
    number = store.number(record.run_id)
    kaggle = _connect(rep)
    record = runs.latest_link(kaggle, store, record)  # in a chain, the run going on now
    runs.refresh_state(kaggle, store, record)
    if record.finished:
        rep.info(f"run {number} already ended ({record.state})")
        return 0
    question = f"Cancel run {number} on Kaggle? Work not yet saved by the job is lost."
    if not args.yes and not _confirm(question, "cancel"):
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


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output, one JSON object per line")
    common.add_argument("--plain", action="store_true", help="plain text lines instead of the live view")
    common.add_argument("--debug", action="store_true", help="show network calls and full error details")

    p = argparse.ArgumentParser(
        prog="kgpu",
        description="Run your Python training code on Kaggle's free GPUs from the terminal.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"kgpu {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def add(name: str, func: Callable[[argparse.Namespace], int], help_text: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, parents=[common], help=help_text, description=help_text)
        sp.set_defaults(func=func)
        return sp

    sp = add("login", cmd_login, "log in to Kaggle (uses Kaggle's own sign-in)")
    sp.add_argument("--no-browser", action="store_true", help="print the sign-in URL instead of opening a browser")
    sp = add("guide", cmd_guide, "print a guide that teaches AI coding assistants to use kgpu well")
    sp.add_argument("--save", metavar="FOLDER", help="write it to FOLDER/kgpu/SKILL.md, e.g. .agents/skills")
    sp.add_argument("--replace", action="store_true", help="with --save: write over a different version")
    add("doctor", cmd_doctor, "check login, quota and terminal setup")
    add("quota", cmd_quota, "show this week's GPU quota")

    sp = add("run", cmd_run, "run a script on Kaggle and stream its output")
    program = sp.add_mutually_exclusive_group(required=True)
    program.add_argument("path", nargs="?", help="the script or notebook to run (inside this project)")
    program.add_argument("-m", "--module", metavar="MODULE", help="run a module, like python -m (e.g. -m pkg.train)")
    sp.add_argument("--gpus", type=int, choices=(0, 1, 2), help="0 = CPU session, 1 or 2 (default: automatic)")
    sp.add_argument(
        "--launch",
        choices=("python", "torchrun"),
        help="start one process (python) or one per GPU (torchrun) instead of the automatic choice",
    )
    sp.add_argument("--time", help="Kaggle-side time limit, e.g. 2h or 45m (default 12h, Kaggle's maximum)")
    sp.add_argument("--detach", action="store_true", help="start the run and return immediately")
    sp.add_argument(
        "--chain",
        type=int,
        default=1,
        metavar="N",
        help="up to N runs in a row: when a run stops at its time limit, its job starts the next, which resumes "
        "from the checkpoint (works with --detach; needs internet in the job)",
    )
    sp.add_argument("--no-internet", action="store_true", help="run without internet access")
    _add_output_options(sp)
    sp.add_argument(
        "--secret",
        action="append",
        metavar="NAME",
        help="a Kaggle Secret to pass to the program as an environment variable (repeatable; attach it to the "
        "notebook once on kaggle.com: Edit, Add-ons > Secrets)",
    )
    sp.add_argument(
        "--parallel",
        action="append",
        metavar="ARGS",
        help='run once per ARGS side by side, e.g. --parallel "--lr 1e-3" --parallel "--lr 3e-4" (each is added '
        "after the script arguments; Kaggle runs 2 GPU sessions at once, more wait for a free one)",
    )
    sp.add_argument(
        "--smoke",
        action="store_true",
        help="check the script on a free CPU session first (5 min unless --time; KGPU_SMOKE=1 is set): catches "
        "import errors, missing files and wrong paths without spending GPU quota",
    )
    sp.add_argument(
        "--data",
        action="append",
        metavar="INPUT",
        help="input to mount (repeatable): a local folder (uploaded once as a private dataset, again only when it "
        "changes), owner/dataset, competition:<slug>, or model:<owner>/<model>/<framework>/<variation>[/<version>]. "
        "The job finds it via KGPU_DATA (first input) and KGPU_INPUTS (all, as JSON)",
    )

    sp = add("compare", cmd_compare, "show the results of a sweep's experiments, or of several runs, in one table")
    sp.add_argument("runs", nargs="*", metavar="run", help="run numbers (default: this project's newest sweep)")
    sp.add_argument("--file", default="sweep.toml", help="where [result] says what to rank by (default: sweep.toml)")
    sp = add(
        "sweep",
        cmd_sweep,
        "run a list of experiments of one script in one Kaggle 2x T4 session, one on each T4 at a time",
    )
    sp.add_argument("path", nargs="?", default="sweep.toml", help="the sweep file (default: sweep.toml)")
    sp.add_argument(
        "--rest",
        action="store_true",
        help="continue the newest sweep: run only experiments that failed, were stopped, never ran or are new",
    )
    sp.add_argument(
        "--allow-changes",
        action="store_true",
        help="with --rest: continue although project files changed since (e.g. a fixed bug)",
    )
    sp.add_argument("--gpus", type=int, choices=(0, 2), help="0 = CPU session; 2 = one T4 per experiment (default)")
    sp.add_argument("--time", help="Kaggle-side time limit for the session, e.g. 2h (default and maximum 12 h)")
    sp.add_argument("--detach", action="store_true", help="start the session and return immediately")
    sp.add_argument("--no-internet", action="store_true", help="run without internet access")
    sp.add_argument("--data", action="append", metavar="INPUT", help="input to mount for both experiments (repeatable)")
    sp.add_argument(
        "--secret", action="append", metavar="NAME", help="a Kaggle Secret for both experiments (repeatable)"
    )
    _add_output_options(sp)
    for name, func, text in (
        ("attach", cmd_attach, "follow a running job (latest if RUN is omitted)"),
        ("status", cmd_status, "show a run's state (latest if RUN is omitted)"),
        ("logs", cmd_logs, "print a run's full log"),
        ("pull", cmd_pull, "download a run's outputs again"),
    ):
        sp = add(name, func, text)
        sp.add_argument("run", nargs="?", help=f"{RUN_HELP} (default: latest)")
        if name in ("attach", "pull"):
            _add_output_options(sp)
    sp = add("stop", cmd_stop, "cancel a run on Kaggle")
    sp.add_argument("run", nargs="?", help=f"{RUN_HELP} (default: latest)")
    sp.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    sp = add("runs", cmd_runs, "all runs of this project, or one in detail: kgpu runs 12")
    sp.add_argument("run", nargs="?", help=RUN_HELP)
    sp.add_argument("--all", action="store_true", help="every run, not only the newest ones")
    sp = add("shell", cmd_shell, "open a terminal on a Kaggle machine (uses quota while open)")
    sp.add_argument("--gpus", type=int, choices=(0, 2), default=2, help="2: GPU T4 x2 (default); 0: CPU, no quota")
    sp = add("init", cmd_init, "write a commented kgpu.toml and a fast, checkpointing train.py template")
    sp.add_argument("folder", nargs="?", default=".", help="project folder (default: the current one)")
    sp = add("clean", cmd_clean, "delete this project's notebook and uploaded datasets from Kaggle (asks first)")
    sp.add_argument("--all", action="store_true", help="every kgpu-... notebook and dataset in the account")
    sp.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    return p


def _close_panel() -> None:
    if RichReporter.open is not None:
        RichReporter.open.close()


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    # Everything after the first "--" belongs to the user's script, untouched; kgpu parses only what comes before.
    # (argparse REMAINDER would also swallow kgpu's own options written after the script path.)
    argv = list(sys.argv[1:] if argv is None else argv)
    typed = " ".join(["kgpu", *(f'"{a}"' if not a or any(c.isspace() for c in a) else a for a in argv)])
    script_args: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, script_args = argv[:cut], argv[cut + 1 :]
    parser = build_parser()
    args = parser.parse_args(argv)
    if script_args and args.command != "run":
        parser.error("arguments after -- are only for `kgpu run`")
    args.script_args, args.typed = script_args, typed
    if args.debug:
        _enable_debug_logging()
    try:
        return int(args.func(args))
    except KgpuError as exc:
        _close_panel()
        print(f"kgpu: error: {redact(exc.message)}", file=sys.stderr)
        if exc.hint:
            print(f"kgpu: next: {redact(exc.hint)}", file=sys.stderr)
        if args.debug:
            print(redact(traceback.format_exc()), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        _close_panel()
        print("kgpu: interrupted", file=sys.stderr)
        return EXIT_DETACHED
    except Exception as exc:
        _close_panel()
        print(f"kgpu: unexpected error: {redact(f'{type(exc).__name__}: {exc}')}", file=sys.stderr)
        print(f"kgpu: next: run again with --debug and report it at {_issues_url()}", file=sys.stderr)
        if args.debug:
            print(redact(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
