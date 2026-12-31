"""How a run is shown: a live panel in a terminal (Rich), plain lines (pipes, CI, --plain, TERM=dumb) or JSON
lines (--json, for scripts). All three implement the same Reporter interface.

Program output goes to stdout; kgpu's own messages go to stderr (clig.dev), so either can be piped on its own.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from collections.abc import Iterable
from typing import Any, Protocol, TextIO

from kgpu import style
from kgpu.diagnose import Diagnoser
from kgpu.events import Event, machine_words
from kgpu.kaggle_types import LogLine
from kgpu.progress import Progress, duration
from kgpu.protocol import EventType
from kgpu.redact import redact
from kgpu.style import EMPTY, LIVE, PARTLY, QUIET, STYLES, Line
from kgpu.sweep_status import SweepStatus

PLAIN_SAMPLE_EVERY_S = 30.0  # plain mode prints one GPU summary line this often (live view shows every sample)
ALL_VALUES_UP_TO = 20  # lines of the same values; a script that logs once per epoch rarely has more


def _exit_words(code: Any) -> str:
    """How a program ended; a negative code is the signal that ended it (Python's subprocess)."""
    if code == -9:
        return "was killed (often: the machine's memory was full)"
    return f"was ended by signal {-code}" if isinstance(code, int) and code < 0 else f"exited with code {code}"


def _done_words(d: dict[str, Any]) -> str:
    """The `done` event as words: how the program ended, or that it never started (a session without its GPUs)."""
    if d.get("no_gpu"):
        return "program not started: this session does not have the GPUs it needs"
    return f"the program {_exit_words(d.get('exit'))} after {duration(float(d.get('seconds') or 0))}"


class Reporter(Protocol):
    marks: dict[str, str]  # style.SYMBOLS, or words where the output cannot show them

    @property
    def width(self) -> int | None: ...  # columns to fit lines into; None: do not

    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...
    def busy(self, doing: str) -> None: ...  # what kgpu itself does now; replaced by whatever comes next
    def begin(self, number: int, queued: bool) -> None: ...  # from here on, this run is followed
    def queued(self, seconds: float) -> None: ...
    def offline(self, seconds: float | None, limited: bool = False) -> None: ...  # see patience.Patience
    def line(self, line: LogLine) -> None: ...
    def event(self, event: Event) -> None: ...
    def show(self, lines: Iterable[Line], result: bool = False) -> None: ...  # `result`: what a command is run for
    def result(self, data: dict[str, Any]) -> None: ...
    def close(self) -> None: ...


def _gpu_words(gpu: dict[str, Any], total_mib: float | None) -> str:
    return f"GPU {gpu.get('index')} {gpu.get('util') or 0:.0f}%, {_memory(gpu.get('mem_used_mib'), total_mib)}"


def queue_notice(seconds: float) -> str:
    """The line plain and JSON output give now and then while a run waits for a Kaggle machine."""
    return f"waiting for a Kaggle machine for {duration(seconds)} (waiting is free; Ctrl-C leaves the run in the queue)"


def offline_words(seconds: float | None, limited: bool) -> str:
    if limited:
        if seconds is None:
            return "Kaggle answers again"
        return "Kaggle gets too many requests from your account; nothing is lost, and kgpu tries again in a while"
    if seconds is None:
        return "connected to Kaggle again"
    return "no connection to Kaggle; the run goes on there, and kgpu tries again until the connection is back"


def chain_notices(event: Event) -> list[tuple[str, str]]:
    """What chain and secrets events mean for the user, as (level "info" | "warn", message); shared by reporters."""
    d = event.data
    if event.type == EventType.PHASE and d.get("name") == "wait_previous":
        return [("info", f"waiting for the previous run (version {d.get('version')}) to end before resuming")]
    if event.type == EventType.RESUMED:
        notes = [("info", f"resumed from session {d.get('from_session')}: {', '.join(d.get('files') or [])}")]
        if d.get("image_from"):
            notes.append(
                (
                    "warn",
                    "Kaggle's software image changed since the previous run "
                    f"({str(d['image_from'])[-12:]} -> {str(d.get('image_to'))[-12:]}); "
                    "if resuming misbehaves, compare `packages` in the two runs' kgpu_manifest.json",
                )
            )
        return notes
    if event.type == EventType.SECRETS:
        notes = [("info", f"secrets: {', '.join(d['loaded'])}")] if d.get("loaded") else []
        if d.get("client_error"):
            notes.append(("warn", f"Kaggle's secrets client did not load ({d['client_error']}); secrets not set"))
        elif d.get("missing"):
            notes.append(("warn", f"secrets not found: {', '.join(d['missing'])}. Attach them once to this notebook "
                                  "on kaggle.com: open the notebook, Edit, Add-ons > Secrets"))  # fmt: skip
            notes.extend(("warn", f"  {name}: Kaggle answered {why}") for name, why in (d.get("errors") or {}).items())
        return notes
    if event.type == EventType.NO_GPU:
        if d.get("got"):
            return [("warn", f"Kaggle gave {d['got']}, not {d.get('asked')}")]
        if d.get("action") == "stop":
            return [("warn", f"Kaggle started this session without a GPU (needed {d.get('needed')}, found "
                             f"{d.get('found')})")]  # fmt: skip
        return [("warn", "this session has 1 of its 2 GPUs; the run continues on one")]
    if event.type == EventType.EXPERIMENT_END:
        waiting = f"; {d['waiting']} waiting" if d.get("waiting") else ""
        if d.get("not_run"):
            return [("warn", f"experiment {d.get('experiment')} was not run: {d['not_run']}")]
        took = f"after {duration(float(d.get('seconds') or 0))}{waiting}"
        if d.get("time_limit"):
            return [("warn", f"experiment {d.get('experiment')} was stopped by the time limit {took}")]
        if d.get("exit") == 0:
            return [("info", f"experiment {d.get('experiment')} finished {took}")]
        failed = _exit_words(d.get("exit")) if int(d.get("exit") or 0) < 0 else "failed"
        return [("warn", f"experiment {d.get('experiment')} {failed} {took}")]
    if event.type == EventType.HANDOFF and d.get("retry"):
        if d.get("ok"):
            return [("info", f"queued again: attempt {d.get('attempt')} of {int(d.get('max') or 0) + 1} "
                             f"(version {d.get('version')})")]  # fmt: skip
        return [("warn", f"not queued again: {d.get('reason')}")]
    if event.type == EventType.HANDOFF:
        where = f"chain run {d.get('index')}/{d.get('total')}"
        if d.get("ok"):
            return [("info", f"time limit reached; the job started {where} (version {d.get('version')})")]
        return [("warn", f"the job could not start {where}: {d.get('reason')}")]
    return []


def track(diagnoser: Diagnoser, event: Event) -> None:
    """Keep a Diagnoser in step with the run: GPU sizes from the session, whether the program is running."""
    if event.type == EventType.SESSION:
        diagnoser.session(event.data.get("gpus") or [])
    elif event.type == EventType.PHASE and event.data.get("experiments"):
        diagnoser.sweep = True
    elif event.type == EventType.START:
        diagnoser.running = True
    elif event.type == EventType.DONE:
        diagnoser.running = False


def metric_words(d: dict[str, Any]) -> str:
    """What the program gave to kgpu.log(). "" if that was nothing."""
    values = " ".join(f"{k}={v:.4g}" for k, v in (d.get("values") or {}).items())
    whose = f"[{d['experiment']}] " if d.get("experiment") else ""
    if not values:  # given only for the time left
        total = "" if d.get("total_steps") is None else f" of {d['total_steps']}"
        return "" if d.get("step") is None else f"{whose}step {d['step']}{total}"
    step = "" if d.get("step") is None else f"step={d['step']} "
    return f"metric {whose}{step}{values}"


def limit_warnings(progress: Progress, sweep: SweepStatus) -> list[str]:
    own = progress.limit_warning()
    return [*([own] if own else []), *sweep.limit_warnings()]


def _whose(d: dict[str, Any]) -> str:
    return f"experiment {d['experiment']}" if d.get("experiment") else "your program"


def deadline_words(d: dict[str, Any]) -> str:
    done = "stopped" if d.get("action") == "SIGKILL" else "asked to save and stop"
    return f"the time limit is near: {_whose(d)} was {done}"


def start_words(d: dict[str, Any]) -> str:
    """An experiment of a sweep started: `d["cmd"]` is python, the script and its arguments."""
    where = f" on GPU {d['gpu']}" if d.get("gpu") is not None else ""
    return f"experiment {d['experiment']} started{where}: {' '.join(str(c) for c in d.get('cmd', [])[2:])}".rstrip(": ")


def as_shown(text: str) -> str | None:
    """A log line as a terminal would leave it on screen, or None if nothing of it stays there. Progress bars (tqdm
    and the like) redraw themselves with carriage returns, and Kaggle's log puts many redraws in one line: only the
    last one stays visible. A line that ends by moving the cursor up is a redraw of a second, nested bar (an
    evaluation loop inside training), which the next redraw overwrites. Each line of a multi-line text is treated
    this way."""
    shown = []
    for line in text.split("\n"):
        if line.endswith("\x1b[A"):
            continue
        parts = [part for part in line.split("\r") if part]
        shown.append(parts[-1] if parts else "")
    return "\n".join(shown) if shown else None


class _Installation:
    """pip's output is long and, when all goes well, of no use: it is held back and shown only if pip fails. All of
    it is in the log."""

    SHOWN = 30  # of pip's last lines, when it failed

    def __init__(self) -> None:
        self.running = False
        self.failed: list[str] = []  # to be shown now
        self._held: list[str] = []
        self._conflicts = False

    def holds(self, text: str) -> bool:
        if self.running:
            self._held.append(text)
            self._conflicts = self._conflicts or "dependency resolver does not" in text
        return self.running

    def update(self, event: Event) -> str:
        """-> what to say about it, if anything."""
        if event.type == EventType.PHASE and event.data.get("name") == "install":
            self.running, self._held, self._conflicts = True, [], False
            return ""
        if not self.running or event.type != EventType.INSTALLED:
            return ""
        self.running = False
        if event.data.get("exit"):
            self.failed = self._held[-self.SHOWN :]
            return ""
        also = "; pip reports version conflicts, see kgpu logs" if self._conflicts else ""
        return f"packages installed in {duration(float(event.data.get('seconds') or 0))}{also}"


class _Values:
    """What the program gives to kgpu.log(), for plain output. Once per step would be dozens of lines a minute: after
    the first ones, a line at most every 30 s, and the last one in any case. The time is the job's, so attaching later
    shows the same lines."""

    def __init__(self) -> None:
        self._count: dict[tuple[str, ...], int] = {}  # by the names of the values: a rare one is not left out
        self._shown_at: dict[tuple[str, ...], float] = {}  # by experiment and names
        self._held: dict[tuple[str, ...], dict[str, Any]] = {}  # the newest of those not shown
        self.fewer = False  # lines are left out from now on

    def update(self, event: Event) -> list[str]:
        """-> the lines to show now."""
        d, t = event.data, float(event.data.get("t") or 0.0)
        whose = str(d.get("experiment") or "")
        if event.type == EventType.METRIC:
            names = tuple(sorted(d.get("values") or {}))
            self._count[names] = self._count.get(names, 0) + 1
            self._held[(whose, *names)] = d
            if self._count[names] <= ALL_VALUES_UP_TO:
                return self._show([(whose, *names)], t)
            due = self._due(t)
            self.fewer = self.fewer or (whose, *names) not in due
            return self._show(due, t)
        if event.type == EventType.SAMPLE:
            return self._show(self._due(t), t)
        if event.type == EventType.EXPERIMENT_END:
            return self._show([key for key in self._held if key[0] == whose], t)
        return self._show(list(self._held), t) if event.type == EventType.DONE else []

    def _due(self, t: float) -> list[tuple[str, ...]]:
        return [key for key in self._held if t - self._shown_at.get(key, -math.inf) >= PLAIN_SAMPLE_EVERY_S]

    def _show(self, keys: list[tuple[str, ...]], t: float) -> list[str]:
        self._shown_at.update(dict.fromkeys(keys, t))
        return [words for key in keys if (words := metric_words(self._held.pop(key)))]


class PlainReporter:
    width = None  # whole lines: other programs and log files cut them where they like

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.marks = style.symbols(getattr(self.out, "encoding", None))
        self._number = 0
        self._memory: dict[int, float] = {}  # each GPU's memory in MiB
        self._offline = ""  # what was said about it
        self._last_sample = -math.inf  # never: monotonic() starts near 0 when the computer does
        self._values = _Values()
        self._fewer_said = False
        self._diagnoser = Diagnoser()
        self._installation = _Installation()
        self._progress = Progress()
        self._sweep = SweepStatus()

    def _print(self, text: str, stream: TextIO) -> None:
        print(text, file=stream, flush=True)

    def info(self, message: str) -> None:
        self._print(f"kgpu: {redact(message)}", self.err)

    def warn(self, message: str) -> None:
        self._print(f"kgpu: warning: {redact(message)}", self.err)

    def busy(self, doing: str) -> None:
        pass  # over in seconds; what takes longer (an upload) says so itself

    def begin(self, number: int, queued: bool) -> None:
        self._number = number

    def show(self, lines: Iterable[Line], result: bool = False) -> None:
        for line in lines:
            self._print(redact("".join(text for text, _style in line)), self.out if result else self.err)

    def queued(self, seconds: float) -> None:
        self.info(queue_notice(seconds))

    def offline(self, seconds: float | None, limited: bool = False) -> None:
        words = offline_words(seconds, limited)
        if words != self._offline:  # once when it is lost, once when it is back
            self.info(words)
        self._offline = "" if seconds is None else words

    def line(self, line: LogLine) -> None:
        text = self._sweep.as_shown(line.text, as_shown)
        if text is not None and not self._sweep.only_a_label(text) and not self._installation.holds(text):
            self._print(text, self.out if line.stream != "stderr" else self.err)

    def event(self, event: Event) -> None:
        d = event.data
        track(self._diagnoser, event)
        self._progress.update(event)
        self._sweep.update(event)
        for level, message in chain_notices(event):
            (self.warn if level == "warn" else self.info)(message)
        if done := self._installation.update(event):
            self.info(done)
        for text in self._installation.failed:
            self._print(text, self.err)
        self._installation.failed = []
        for text in self._values.update(event):
            self.info(text)
        if self._values.fewer and not self._fewer_said:
            self._fewer_said = True
            self.info(f"from here on a line of values every 30 s; kgpu logs {self._number} prints all of them")
        if event.type == EventType.SESSION:
            gpus = d.get("gpus") or []
            self._memory = {int(g["index"]): float(g["mem_total_mib"]) for g in gpus if g.get("mem_total_mib")}
            self.info(f"run {self._number} started on {machine_words(gpus)}")
        elif event.type == EventType.PHASE and d.get("name") == "install":
            self.info("installing dependencies")
        elif event.type == EventType.START and d.get("experiment"):
            self.info(start_words(d))
        elif event.type == EventType.SAMPLE:
            now = time.monotonic()
            if now - self._last_sample >= PLAIN_SAMPLE_EVERY_S:
                parts = [
                    "; ".join(_gpu_words(g, self._memory.get(int(g.get("index", -1)))) for g in d.get("gpus") or []),
                    self._sweep.line() or self._progress.words(),
                ]
                if any(parts):
                    self._last_sample = now
                    self.info(" | ".join(part for part in parts if part))
            for late in limit_warnings(self._progress, self._sweep):
                self.warn(late)
            for found in self._diagnoser.new(d):
                (self.warn if found.level == "warn" else self.info)(found.message)
        elif event.type == EventType.DEADLINE:
            self.warn(deadline_words(d))
        elif event.type == EventType.ERROR:
            self.warn(f"job setup failed: {d.get('message')}")
        elif event.type == EventType.DONE:
            self.info(_done_words(d))

    def result(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if value is not None:
                self._print(f"{key}: {value}", self.out)

    def close(self) -> None:
        pass


class JsonReporter:
    """One JSON object per line on stdout: {"kind": "info"|"warn"|"log"|"event"|"alert"|"result", ...}."""

    width = None

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out or sys.stdout
        self.marks = style.SYMBOLS
        self._diagnoser = Diagnoser()
        self._progress = Progress()
        self._sweep = SweepStatus()
        self._last_progress = -math.inf
        self._offline = ""

    def _emit(self, record: dict[str, Any]) -> None:
        print(redact(json.dumps(_json_safe(record), default=str)), file=self.out, flush=True)

    def info(self, message: str, **fields: Any) -> None:
        self._emit({"kind": "info", "message": message, **fields})

    def warn(self, message: str) -> None:
        self._emit({"kind": "warn", "message": message})

    def busy(self, doing: str) -> None:
        self.info(doing)

    def begin(self, number: int, queued: bool) -> None:
        pass

    def show(self, lines: Iterable[Line], result: bool = False) -> None:
        pass  # screens are for people; the same facts come as fields of a result

    def queued(self, seconds: float) -> None:
        self.info(queue_notice(seconds))

    def offline(self, seconds: float | None, limited: bool = False) -> None:
        words = offline_words(seconds, limited)
        if words != self._offline:  # once when it is lost, once when it is back
            self.info(words)
        self._offline = "" if seconds is None else words

    def line(self, line: LogLine) -> None:
        self._emit({"kind": "log", "stream": line.stream, "text": line.text})

    def event(self, event: Event) -> None:
        self._emit({"kind": "event", **event.data})
        track(self._diagnoser, event)
        self._progress.update(event)
        self._sweep.update(event)
        if event.type == EventType.SAMPLE:
            left, now = self._progress.left_s(), time.monotonic()
            if left is not None and now - self._last_progress >= PLAIN_SAMPLE_EVERY_S:
                self._last_progress = now
                self._emit({"kind": "progress", "left_s": round(left), "message": self._progress.words()})
            if (line := self._sweep.line()) and now - self._last_progress >= PLAIN_SAMPLE_EVERY_S:
                self._last_progress = now
                states = {e.name: e.state for e in self._sweep.experiments.values()}
                self._emit({"kind": "sweep", "experiments": states, "message": line})
            for late in limit_warnings(self._progress, self._sweep):
                self._emit({"kind": "alert", "key": "time_limit", "level": "warn", "message": late})
            for found in self._diagnoser.new(event.data):
                self._emit({"kind": "alert", "key": found.key, "level": found.level, "message": found.message})

    def result(self, data: dict[str, Any]) -> None:
        self._emit({"kind": "result", **data})

    def close(self) -> None:
        pass


def _json_safe(value: Any) -> Any:
    """Non-finite floats as null: JSON (RFC 8259) has no Infinity or NaN, so strict parsers reject them."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


# -- live view ----------------------------------------------------------------------------------------------------

SPARK = "▁▂▃▄▅▆"  # not the full height: charts in neighbouring lines would touch and look like one block
SPARK_POINTS = 40  # values kept per metric for its sparkline
NUMBER_WIDTH = 11  # of a metric's value: its chart begins behind it
SPARK_METRICS = 3  # metrics shown at once (the first ones the program logs)
NEARLY_FULL = 0.85  # part of the RAM in use from which the panel shows it


def sparkline(values: list[float]) -> str:
    """Values scaled between their own min and max, one block character each. A non-finite value (fp16 training
    logs grad_norm=inf while its loss scaler settles) leaves a gap."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return " " * len(values)
    low, high = min(finite), max(finite)
    span = high - low
    return "".join(
        (SPARK[round((v - low) / span * (len(SPARK) - 1)) if span else 0] if math.isfinite(v) else " ") for v in values
    )


class RichReporter:
    """For a terminal: the program's output scrolls by above a live panel that says how far the run is, what it has
    cost so far, what the GPUs do, the program's own values, and what could make it faster."""

    open: RichReporter | None = None  # the one with a live panel now: main() closes it before it prints an error

    def __init__(self) -> None:
        self.console = style.new_console()
        self.err = style.new_console(stderr=True)
        self.marks = style.symbols(self.console.encoding)
        self._live: Any = None
        self._busy: str | None = None  # what kgpu itself is doing, while it does not follow a run
        self._number = 0
        self._memory: dict[int, float] = {}  # each GPU's memory in MiB
        self._sample: dict[str, Any] = {}
        self._step: Any = None
        self._history: dict[str, deque[float]] = {}
        self._state = "is starting"
        self._progress = Progress()
        self._sweep = SweepStatus()
        self._offline_from: float | None = None  # while Kaggle does not answer: since when
        self._limited = False  # because it gets too many requests
        self._queued_from: float | None = None  # while the run waits for a machine: when the wait began
        self._diagnoser = Diagnoser()
        self._installation = _Installation()
        self._diagnoses: list[Any] = []
        self._render_error: str | None = None  # the first panel failure, reported once when the panel closes
        self._render_error_reported = False

    @property
    def width(self) -> int | None:
        return int(self.console.width)

    # Reporter interface
    def info(self, message: str) -> None:
        self.show([[("kgpu: ", QUIET), (message, "")]])

    def warn(self, message: str) -> None:
        self.show(style.remark(message, self.width, self.marks[PARTLY]))

    def show(self, lines: Iterable[Line], result: bool = False) -> None:
        from rich.text import Text

        target = self._live.console if self._live else (self.console if result else self.err)
        for line in lines:
            target.print(Text.assemble(*((redact(text), look) for text, look in line)), soft_wrap=True)

    def busy(self, doing: str) -> None:
        self._busy = doing
        self._start_live()

    def begin(self, number: int, queued: bool) -> None:
        self._number, self._busy = number, None if queued else f"asking Kaggle about run {number}"
        self._queued_from = time.monotonic() if queued else None
        self._start_live()

    def queued(self, seconds: float) -> None:
        """One line in the panel with a running clock, instead of a new line every notice."""
        self._busy, self._queued_from = None, time.monotonic() - seconds
        self._start_live()

    def offline(self, seconds: float | None, limited: bool = False) -> None:
        self._offline_from, self._limited = None if seconds is None else time.monotonic() - seconds, limited

    def line(self, line: LogLine) -> None:
        from rich.text import Text

        target = self._live.console if self._live else (self.err if line.stream == "stderr" else self.console)
        text = self._sweep.as_shown(line.text, as_shown)
        if text is None or self._sweep.only_a_label(text) or self._installation.holds(text):
            return
        # from_ansi applies the program's colours and drops cursor movements, which would break the live panel.
        # stderr looks like stdout: progress bars and harmless warnings go there, too.
        target.print(Text.from_ansi(text), soft_wrap=True)

    def event(self, event: Event) -> None:
        d = event.data
        track(self._diagnoser, event)
        self._progress.update(event)
        self._sweep.update(event)
        for level, message in chain_notices(event):
            (self.warn if level == "warn" else self.info)(message)
        if done := self._installation.update(event):
            self.info(done)
        self.show([[(text, "")] for text in self._installation.failed])
        self._installation.failed = []
        if event.type == EventType.SESSION:
            gpus = d.get("gpus") or []
            self._memory = {int(g["index"]): float(g["mem_total_mib"]) for g in gpus if g.get("mem_total_mib")}
            if d.get("asked"):  # else it is what every run gets
                self.info(f"run {self._number} started on {machine_words(gpus)}")
            self._state, self._busy, self._queued_from = "is starting", None, None
            self._start_live()
        elif event.type == EventType.PHASE and d.get("name") == "install":
            self._state = "is installing your packages"
        elif event.type == EventType.PHASE and d.get("name") == "wait_previous":
            self._state = "waits for the run before it to end"
        elif event.type == EventType.START:
            self._state = "is running"
        elif event.type == EventType.SAMPLE:
            self._sample = d
            self._diagnoses = self._diagnoser.update(d)
            for late in limit_warnings(self._progress, self._sweep):
                self.warn(late)
        elif event.type == EventType.METRIC and not d.get("experiment"):  # an experiment's are in its own row
            if d.get("step") is not None:  # a value at the very end often comes without one
                self._step = d["step"]
            for key, value in (d.get("values") or {}).items():
                if key in self._history or len(self._history) < SPARK_METRICS:
                    self._history.setdefault(key, deque(maxlen=SPARK_POINTS)).append(float(value))
        elif event.type == EventType.DEADLINE:
            self.warn(deadline_words(d))
        elif event.type == EventType.ERROR:
            self.warn(f"job setup failed: {d.get('message')}")
        elif event.type == EventType.DONE:
            self._busy = f"run {self._number} has ended, Kaggle is saving its files"

    def result(self, data: dict[str, Any]) -> None:
        self.close()
        self.show(style.facts([(key, str(v)) for key, v in data.items() if v is not None], None), result=True)

    def close(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
            RichReporter.open = None
        self._busy = None
        if self._render_error and not self._render_error_reported:
            self._render_error_reported = True
            self.warn(f"{self._render_error}; --plain shows the run without the live view")

    # internals
    def _start_live(self) -> None:
        from rich.live import Live

        if self._live is None:
            self._live = Live(console=self.console, get_renderable=self._render, refresh_per_second=2, transient=True)
            self._live.start()
            RichReporter.open = self

    def _render(self) -> Any:
        """The panel, or if drawing it fails, a status line saying so: a display bug must not end `kgpu run`
        (it would stop following the run and skip downloading its outputs)."""
        from rich.console import Group
        from rich.text import Text

        try:
            running = self._queued_from is None and self._busy is None
            # a free line between the program's output and the panel
            return Group("", self._panel()) if running else self._panel()
        except Exception as exc:
            if self._render_error is None:
                self._render_error = f"live view failed ({type(exc).__name__}: {exc}); the run continues"
            return Group("", self._header(), Text(self._render_error, style=STYLES[PARTLY]), self._footer())

    def _header(self) -> Any:
        from rich.text import Text

        mark = self.marks[LIVE] + " "
        if self._offline_from is not None:
            gone = _clock(time.monotonic() - self._offline_from)
            what, but = "No connection to Kaggle", f"run {self._number} goes on there; trying again"
            if self._limited:
                what, but = "Too many requests to Kaggle", "nothing is lost; trying again"
            return Text.assemble((mark, STYLES[PARTLY]), (what, "bold"), f"   {gone}   {but}")
        if self._busy is not None:
            return Text(f"{mark}{self._busy}...", style=QUIET)
        if self._queued_from is not None:
            waited = _clock(time.monotonic() - self._queued_from)
            title = f"Run {self._number} waits for a Kaggle machine"
            return Text.assemble((mark, STYLES[PARTLY]), (title, "bold"), f"   {waited}", ("  free", QUIET))
        running = Text.assemble((mark, STYLES[LIVE]), (f"Run {self._number} {self._state}", "bold"), "   ")
        part = None if self._sweep.experiments else self._progress.part_done()
        if part is not None:
            return running + self._bar(part, 20) + Text(f"  {self._progress.words()}")
        return running + Text(
            self._sweep.counts(running=True) or (f"step {self._step}" if self._step is not None else "")
        )

    def _footer(self) -> Any:
        from rich.text import Text

        stays = "waiting" if self._queued_from is not None else "running"
        return Text(f"Ctrl-C leaves it {stays}{self.marks[style.DOT]}kgpu stop cancels it", style=QUIET)

    def _panel(self) -> Any:
        from rich.console import Group
        from rich.text import Text

        if self._busy is not None:
            return self._header()
        if self._queued_from is not None or self._offline_from is not None:
            return Group(self._header(), self._footer())
        rows: list[tuple[str, Any]] = []
        gpus = self._sample.get("gpus") or []
        if (seconds := self._progress.elapsed_s()) is not None:
            limit = self._progress.time_limit_s
            at_most = f" of at most {duration(limit)}" if limit else ""
            rows.append(("GPU time" if gpus or self._memory else "Time", Text(_clock(seconds) + at_most)))
        rows += (
            self._experiments() if self._sweep.experiments else [(f"GPU {g.get('index')}", self._gpu(g)) for g in gpus]
        )
        used, total = self._sample.get("ram_used_mib"), self._sample.get("ram_total_mib")
        if used and total and used / total >= NEARLY_FULL:
            rows.append(
                ("RAM", Text(f"{_memory(used, total)}: when it is full, Linux ends the program", STYLES[PARTLY]))
            )
        for key, values in self._history.items():
            chart = "" if self.marks is style.WORDS else sparkline(list(values))
            rows.append((key, Text.assemble(f"{values[-1]:<{NUMBER_WIDTH}.4g}", (chart, QUIET))))
        column = max((len(name) for name, _ in rows), default=0)
        parts: list[Any] = [self._header()]
        parts += [
            Text.assemble((f"  {name:<{column}}  ", QUIET), value, no_wrap=True, overflow="ellipsis")
            for name, value in rows
        ]
        for found in self._diagnoses:
            parts += [Text.assemble(*line) for line in style.remark(found.message, self.width, self.marks[PARTLY])]
        parts.append(self._footer())
        return Group(*parts)

    def _gpu(self, gpu: dict[str, Any]) -> Any:
        """In words: a full bar would look like a finished run, not like a busy GPU."""
        from rich.text import Text

        used, total = gpu.get("mem_used_mib"), self._memory.get(int(gpu.get("index", -1)))
        return Text(f"{gpu.get('util') or 0:.0f}% busy, {_memory(used, total)}")

    def _experiments(self) -> list[tuple[str, Any]]:
        from rich.text import Text

        rows = []
        running = self._sweep.running()
        column = max((len(one.name) for one in running), default=0)
        for one in running:
            part = one.progress.part_done()
            bar = Text.assemble(self._bar(part), "  ") if part is not None else Text()
            newest = "  ".join(f"{k} {v:.4g}" for k, v in list(one.metrics.items())[:SPARK_METRICS])
            text = Text.assemble(
                f"{one.name:<{column}}  ", bar, f"{self._sweep.running_words(one)}   ", (newest, QUIET)
            )
            rows.append((f"GPU {one.gpu}" if one.gpu is not None else "CPU", text))
        return rows

    def _bar(self, part: float, width: int = 10) -> Any:
        """How far something is. Thin, so that bars in neighbouring lines stay apart."""
        from rich.text import Text

        filled = round(part * width)
        if self.marks is style.WORDS:
            return Text("#" * filled + "." * (width - filled))
        if self.console.color_system is None:  # the two parts must differ without colours, too
            return Text("━" * filled + "─" * (width - filled))
        return Text.assemble(("━" * filled, STYLES[LIVE]), ("━" * (width - filled), EMPTY))


def _clock(seconds: float) -> str:
    secs = int(seconds)
    hours = f"{secs // 3600}:" if secs >= 3600 else ""
    return f"{hours}{secs // 60 % 60:0{2 if hours else 1}d}:{secs % 60:02d}"


def _memory(used_mib: float | None, total_mib: float | None) -> str:
    if used_mib is None:
        return "-"
    return f"{used_mib / 1024:.1f}" + (f" of {total_mib / 1024:.0f}" if total_mib else "") + " GB"
