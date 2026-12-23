"""How a run is shown: a live panel in a terminal (Rich), plain lines (pipes, CI, --plain, TERM=dumb) or JSON
lines (--json, for scripts). All three implement the same Reporter interface.

Program output goes to stdout; kgpu's own messages go to stderr (clig.dev), so either can be piped on its own.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import deque
from typing import Any, Protocol, TextIO

from kgpu.diagnose import Diagnoser
from kgpu.events import Event
from kgpu.kaggle_client import LogLine
from kgpu.progress import Progress, duration
from kgpu.protocol import EventType
from kgpu.redact import redact
from kgpu.sweep_status import DONE, FAILED, NOT_RUN, RUNNING, SweepStatus

# NVML clock-event reasons (bit values from NVIDIA's nvml.h), in words a user can act on.
THROTTLE_REASONS = {
    0x1: "idle",
    0x2: "app clock setting",
    0x4: "power cap",
    0x8: "hardware slowdown",
    0x10: "sync boost",
    0x20: "thermal (software)",
    0x40: "thermal (hardware)",
    0x80: "power brake",
    0x100: "display clock",
    0x200: "board limit",
    0x400: "reliability",
}

_print_lock = threading.Lock()  # --parallel: several runs' reporters print from their own threads
PLAIN_SAMPLE_EVERY_S = 30.0  # plain mode prints one GPU summary line this often (live view shows every sample)


def _exit_words(code: Any) -> str:
    """Exit codes as words; negative codes mean the process was ended by a signal (Python's subprocess)."""
    if isinstance(code, int) and code < 0:
        names = {9: "SIGKILL", 15: "SIGTERM"}
        return f"was ended by {names.get(-code, f'signal {-code}')}"
    return f"exited with code {code}"


def _done_words(d: dict[str, Any]) -> str:
    """The `done` event as words: how the program ended, or that it never started (a session without its GPUs)."""
    if d.get("no_gpu"):
        return "program not started: no GPU in this session"
    return f"program {_exit_words(d.get('exit'))} after {d.get('seconds')} s"


def throttle_words(mask: str | int | None) -> str:
    try:
        value = int(mask, 16) if isinstance(mask, str) else int(mask or 0)
    except ValueError:
        return ""
    return ", ".join(name for bit, name in THROTTLE_REASONS.items() if value & bit and bit != 0x1)


class Reporter(Protocol):
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...
    def queued(self, seconds: float) -> None: ...
    def line(self, line: LogLine) -> None: ...
    def event(self, event: Event) -> None: ...
    def result(self, data: dict[str, Any]) -> None: ...
    def close(self) -> None: ...


def _gpu_summary(gpus: list[dict[str, Any]]) -> str:
    parts = []
    for g in gpus:
        thr = throttle_words(g.get("throttle"))
        parts.append(
            f"GPU{g.get('index')} {g.get('util') or 0:.0f}% {(g.get('mem_used_mib') or 0) / 1024:.1f}GiB "
            f"{g.get('power_w') or 0:.0f}/{g.get('power_limit_w') or 0:.0f}W {g.get('clk_mhz') or 0:.0f}MHz"
            + (f" [{thr}]" if thr else "")
        )
    return " | ".join(parts)


def queue_notice(seconds: float) -> str:
    """The line plain and JSON output give now and then while a run waits for a Kaggle machine."""
    return (
        f"waiting for a Kaggle machine: queued {seconds / 60:.0f} min (queue time uses no quota; "
        "Ctrl-C detaches and the run stays in the queue)"
    )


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
        return [("warn", f"experiment {d.get('experiment')} {_exit_words(d.get('exit'))} {took}")]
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


def limit_warnings(progress: Progress, sweep: SweepStatus) -> list[str]:
    own = progress.limit_warning()
    return [*([own] if own else []), *sweep.limit_warnings()]


def _whose(d: dict[str, Any]) -> str:
    return f"experiment {d['experiment']}" if d.get("experiment") else "your program"


def start_words(d: dict[str, Any]) -> str:
    if "experiment" not in d:
        return "started: " + " ".join(str(c) for c in d.get("cmd", []))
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


class PlainReporter:
    """`prefix` marks every line with its run when several are followed at once (--parallel)."""

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None, prefix: str = "") -> None:
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.prefix = prefix
        self._last_sample = -math.inf  # never: monotonic() starts near 0 when the computer does
        self._diagnoser = Diagnoser()
        self._progress = Progress()
        self._sweep = SweepStatus()

    def _print(self, text: str, stream: TextIO) -> None:
        with _print_lock:
            print(self.prefix + text, file=stream, flush=True)

    def info(self, message: str) -> None:
        self._print(f"kgpu: {redact(message)}", self.err)

    def warn(self, message: str) -> None:
        self._print(f"kgpu: warning: {redact(message)}", self.err)

    def queued(self, seconds: float) -> None:
        self.info(queue_notice(seconds))

    def line(self, line: LogLine) -> None:
        text = as_shown(line.text)
        if text is not None:
            self._print(text, self.out if line.stream != "stderr" else self.err)

    def event(self, event: Event) -> None:
        d = event.data
        track(self._diagnoser, event)
        self._progress.update(event)
        self._sweep.update(event)
        for level, message in chain_notices(event):
            (self.warn if level == "warn" else self.info)(message)
        if event.type == EventType.SESSION:
            gpus = d.get("gpus") or []
            hw = ", ".join(str(g.get("name")) for g in gpus) or "CPU only"
            self.info(f"running: session {d.get('session_id')} on {hw}")
        elif event.type == EventType.PHASE and d.get("name") == "install":
            self.info("installing dependencies")
        elif event.type == EventType.START:
            self.info(start_words(d))
        elif event.type == EventType.SAMPLE:
            now = time.monotonic()
            if now - self._last_sample >= PLAIN_SAMPLE_EVERY_S:
                parts = [
                    _gpu_summary(d["gpus"]) if d.get("gpus") else None,
                    self._sweep.line() or self._progress.words(),
                ]
                if any(parts):
                    self._last_sample = now
                    self.info(" | ".join(part for part in parts if part))
            for late in limit_warnings(self._progress, self._sweep):
                self.warn(late)
            for found in self._diagnoser.new(d):
                (self.warn if found.level == "warn" else self.info)(found.message)
        elif event.type == EventType.METRIC:
            values = " ".join(f"{k}={v:.4g}" for k, v in (d.get("values") or {}).items())
            whose = f"[{d['experiment']}] " if d.get("experiment") else ""
            self.info(f"metric {whose}step={d.get('step')} {values}")
        elif event.type == EventType.DEADLINE:
            self.warn(f"time limit near: sent {d.get('action')} to {_whose(d)}")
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
    """One JSON object per line on stdout: {"kind": "info"|"warn"|"log"|"event"|"alert"|"result", ...}.
    `tags` are added to every record (--parallel: which run it belongs to)."""

    def __init__(self, out: TextIO | None = None, tags: dict[str, Any] | None = None) -> None:
        self.out = out or sys.stdout
        self.tags = tags or {}
        self._diagnoser = Diagnoser()
        self._progress = Progress()
        self._sweep = SweepStatus()
        self._last_progress = -math.inf

    def _emit(self, record: dict[str, Any]) -> None:
        with _print_lock:
            print(redact(json.dumps(_json_safe({**record, **self.tags}), default=str)), file=self.out, flush=True)

    def info(self, message: str) -> None:
        self._emit({"kind": "info", "message": message})

    def warn(self, message: str) -> None:
        self._emit({"kind": "warn", "message": message})

    def queued(self, seconds: float) -> None:
        self.info(queue_notice(seconds))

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

SPARK = "▁▂▃▄▅▆▇█"
SPARK_POINTS = 40  # values kept per metric for its sparkline
SPARK_METRICS = 3  # metrics shown at once (the first ones the program logs)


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
    """Program output scrolls above a live panel: GPUs (use, memory, power vs cap, clock vs max, temperature and
    what limits the clock), host CPU/RAM, metrics with sparklines, diagnoses, elapsed time."""

    def __init__(self) -> None:
        from rich.console import Console

        self.console = Console(highlight=False)
        self.err = Console(stderr=True, highlight=False)
        self._live: Any = None
        self._static: dict[int, dict[str, Any]] = {}
        self._sample: dict[str, Any] = {}
        self._step: Any = None
        self._history: dict[str, deque[float]] = {}
        self._last: dict[str, float] = {}  # every metric's latest value, shown when the (transient) panel closes
        self._status = "waiting for Kaggle to start the session"
        self._progress = Progress()
        self._sweep = SweepStatus()
        self._queued_from: float | None = None  # while the run waits for a machine: when the wait began
        self._diagnoser = Diagnoser()
        self._diagnoses: list[Any] = []
        self._render_error: str | None = None  # the first panel failure, reported once when the panel closes
        self._render_error_reported = False

    # Reporter interface
    def info(self, message: str) -> None:
        self._print(f"[dim]kgpu:[/dim] {_escape(redact(message))}", stderr=True)

    def warn(self, message: str) -> None:
        self._print(f"[yellow]kgpu: warning:[/yellow] {_escape(redact(message))}", stderr=True)

    def queued(self, seconds: float) -> None:
        """One line in the panel with a running clock, instead of a new line every notice."""
        self._queued_from = time.monotonic() - seconds
        self._start_live()

    def line(self, line: LogLine) -> None:
        from rich.text import Text

        target = self._live.console if self._live else (self.err if line.stream == "stderr" else self.console)
        text = as_shown(line.text)
        if text is None:
            return
        # from_ansi applies the program's colours and drops cursor movements, which would break the live panel
        target.print(Text.from_ansi(text, style="red" if line.stream == "stderr" else ""), soft_wrap=True)

    def event(self, event: Event) -> None:
        d = event.data
        track(self._diagnoser, event)
        self._progress.update(event)
        self._sweep.update(event)
        for level, message in chain_notices(event):
            (self.warn if level == "warn" else self.info)(message)
        if event.type == EventType.SESSION:
            self._static = {int(g["index"]): g for g in d.get("gpus") or [] if "index" in g}
            self._status = f"running (session {d.get('session_id')})"
            self._queued_from = None
            self._start_live()
        elif event.type == EventType.PHASE and d.get("name") == "install":
            self._status = "installing dependencies"
        elif event.type == EventType.PHASE and d.get("name") == "wait_previous":
            self._status = "waiting for the previous run to end"
        elif event.type == EventType.START:
            self._status = "running your experiments" if "experiment" in d else "running your program"
            self.info(start_words(d))
        elif event.type == EventType.SAMPLE:
            self._sample = d
            self._diagnoses = self._diagnoser.update(d)
            for late in limit_warnings(self._progress, self._sweep):
                self.warn(late)
        elif event.type == EventType.METRIC and not d.get("experiment"):  # an experiment's are in the sweep's table
            self._step = d.get("step")
            for key, value in (d.get("values") or {}).items():
                self._last[key] = float(value)
                if key in self._history or len(self._history) < SPARK_METRICS:
                    self._history.setdefault(key, deque(maxlen=SPARK_POINTS)).append(float(value))
        elif event.type == EventType.DEADLINE:
            self.warn(f"time limit near: sent {d.get('action')} to {_whose(d)}")
        elif event.type == EventType.ERROR:
            self.warn(f"job setup failed: {d.get('message')}")
        elif event.type == EventType.DONE:
            self._status = f"program {_exit_words(d.get('exit'))}; collecting outputs"
            self.close()
            if self._last:
                at = f" (step {self._step})" if self._step is not None else ""
                self.info(f"last metrics{at}: " + ", ".join(f"{k} {v:.4g}" for k, v in self._last.items()))
            self.info(_done_words(d))

    def result(self, data: dict[str, Any]) -> None:
        self.close()
        for key, value in data.items():
            if value is not None:
                self.console.print(f"[bold]{key}:[/bold] {_escape(str(value))}")

    def close(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
        if self._render_error and not self._render_error_reported:
            self._render_error_reported = True
            self.warn(f"{self._render_error}; --plain shows the run without the live view")

    # internals
    def _print(self, markup: str, stderr: bool) -> None:
        (self._live.console if self._live else (self.err if stderr else self.console)).print(markup)

    def _start_live(self) -> None:
        from rich.live import Live

        if self._live is None:
            self._live = Live(console=self.console, get_renderable=self._render, refresh_per_second=2, transient=True)
            self._live.start()

    def _render(self) -> Any:
        """The panel, or if drawing it fails, a status line saying so: a display bug must not end `kgpu run`
        (it would stop following the run and skip downloading its outputs)."""
        from rich.console import Group
        from rich.text import Text

        try:
            return self._panel()
        except Exception as exc:
            if self._render_error is None:
                self._render_error = f"live view failed ({type(exc).__name__}: {exc}); the run continues"
            return Group(self._header(), Text(self._render_error, style="yellow"), self._footer())

    def _header(self) -> Any:
        from rich.text import Text

        if self._queued_from is not None:
            waited = _clock(time.monotonic() - self._queued_from)
            status = f"waiting for a Kaggle machine: queued {waited} (queue time uses no quota)"
            return Text.assemble(("● ", "yellow"), (status, "bold"))
        seconds, limit = self._progress.elapsed_s(), self._progress.time_limit_s
        elapsed = f"  {_clock(seconds)}" if seconds is not None else ""
        if elapsed and limit:
            elapsed += f" of at most {_clock(limit)}"
        return Text.assemble(("● ", "green"), (self._status, "bold"), (elapsed, "dim"))

    def _footer(self) -> Any:
        from rich.text import Text

        if self._queued_from is not None:
            return Text(
                "Ctrl-C detaches (the run stays in the queue)   kgpu stop cancels it once it starts", style="dim"
            )
        return Text("Ctrl-C detaches (the job keeps running)   kgpu stop cancels it", style="dim")

    def _panel(self) -> Any:
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        parts: list[Any] = [self._header()]
        gpus = self._sample.get("gpus") or []
        if gpus:
            table = Table(box=None, pad_edge=False, header_style="dim")
            for col in ("GPU", "use", "memory", "power", "clock", "temp", "limited by"):
                table.add_column(col, justify="left" if col in ("GPU", "limited by") else "right")
            for g in gpus:
                static = self._static.get(int(g.get("index", -1)), {})
                table.add_row(
                    f"{g.get('index')} {static.get('name', '')}".strip(),
                    _bar(g.get("util")),
                    _ratio(g.get("mem_used_mib"), static.get("mem_total_mib"), 1024, "GiB"),
                    _ratio(g.get("power_w"), g.get("power_limit_w"), 1, "W"),
                    _ratio(g.get("clk_mhz"), static.get("clk_max_mhz"), 1, "MHz"),
                    f"{g.get('temp_c') or 0:.0f}°C",
                    throttle_words(g.get("throttle")) or "-",
                )
            parts.append(table)
        host = []
        if self._sample.get("cpu") is not None:
            host.append(f"CPU {self._sample['cpu']:.0f}%")
        if self._sample.get("ram_used_mib") is not None:
            host.append(_ratio(self._sample["ram_used_mib"], self._sample.get("ram_total_mib"), 1024, "GiB RAM"))
        if host:
            parts.append(Text("  ".join(host), style="dim"))
        if self._sweep.experiments:
            table = Table(box=None, pad_edge=False, header_style="dim")
            rows = self._sweep.rows()
            for i, col in enumerate(("experiment", "state", "progress", "metrics")):
                needed = max((len(row[i]) for row in rows), default=0)  # a narrow window cuts the metrics first
                table.add_column(col, no_wrap=True, min_width=needed if col != "metrics" else None)
            colours = {RUNNING: "green", DONE: "dim", FAILED: "red", NOT_RUN: "yellow"}
            for name, state, progress, metrics in rows:
                style = next((c for word, c in colours.items() if state.startswith(word)), "")
                table.add_row(_escape(name), Text(state, style=style), progress, Text(metrics, style="cyan"))
            parts += [table, Text(self._sweep.counts(), style="dim")]
        if self._history:
            if self._step is not None:
                words = self._progress.words()
                parts.append(Text(f"step {self._step}" + (f"   {words}" if words else ""), style="dim"))
            width = max(len(k) for k in self._history)
            for key, values in self._history.items():
                parts.append(Text(f"{key:<{width}}  {sparkline(list(values))}  {values[-1]:.4g}", style="cyan"))
        for found in self._diagnoses:
            parts.append(Text(found.message, style="yellow" if found.level == "warn" else "dim"))
        parts.append(self._footer())
        return Group(*parts)


def _clock(seconds: float) -> str:
    secs = int(seconds)
    return f"{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}"


def _escape(text: str) -> str:
    from rich.markup import escape

    return escape(text)


def _bar(util: float | None, width: int = 10) -> str:
    pct = max(0.0, min(100.0, util or 0.0))
    filled = round(pct / 100 * width)
    return "█" * filled + "░" * (width - filled) + f" {pct:3.0f}%"


def _ratio(used: float | None, total: float | None, scale: float, unit: str) -> str:
    if used is None:
        return "-"
    fmt = ".1f" if scale > 1 else ".0f"
    if total:
        return f"{used / scale:{fmt}}/{total / scale:{fmt}} {unit}"
    return f"{used / scale:{fmt}} {unit}"
