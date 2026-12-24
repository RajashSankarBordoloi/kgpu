"""Where a sweep stands: which experiments run, how far they are, what is done and what still waits. Fed with the job's
events, and shown by every reporter. It only reports: it never compares or judges the experiments' results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kgpu.events import Event
from kgpu.progress import Progress, duration
from kgpu.protocol import EventType

WAITING, RUNNING, DONE, FAILED, NOT_RUN = "waiting", "running", "done", "failed", "not run"
STOPPED = "stopped by the time limit"


@dataclass
class Experiment:
    name: str
    state: str = WAITING
    gpu: int | None = None
    began: float = 0.0
    seconds: float = 0.0
    step: Any = None
    metrics: dict[str, float] = field(default_factory=dict)  # the newest value of each
    progress: Progress = field(default_factory=Progress)


class SweepStatus:
    def __init__(self) -> None:
        self.experiments: dict[str, Experiment] = {}  # in the sweep file's order; empty for a run that is no sweep
        self._now = 0.0
        self._phase: Event | None = None  # carries the time limit, for each experiment's own estimate

    def update(self, event: Event) -> None:
        d = event.data
        if isinstance(d.get("t"), int | float):
            self._now = max(self._now, float(d["t"]))
        if event.type == EventType.PHASE and d.get("experiments"):
            self._phase = event
            self.experiments = {str(n): Experiment(str(n)) for n in d["experiments"]}
        one = self.experiments.get(str(d.get("experiment")))
        if one is None:
            for running in self._in(RUNNING):
                running.progress.update(event)  # samples: they carry the time
            return
        if event.type == EventType.START:
            one.state, one.began, one.gpu = RUNNING, float(d.get("t") or self._now), d.get("gpu")
            one.progress = Progress(one.name)
            if self._phase is not None:
                one.progress.update(self._phase)
        elif event.type == EventType.METRIC:
            one.step = one.step if d.get("step") is None else d["step"]
            one.metrics.update({k: float(v) for k, v in (d.get("values") or {}).items()})
            one.progress.update(event)
        elif event.type == EventType.EXPERIMENT_END:
            one.state = (
                NOT_RUN if d.get("not_run") else STOPPED if d.get("time_limit") else FAILED if d.get("exit") else DONE
            )
            one.seconds = float(d.get("seconds") or 0.0)

    def _in(self, state: str) -> list[Experiment]:
        return [e for e in self.experiments.values() if e.state == state]

    def running_words(self, one: Experiment) -> str:
        """How far a running experiment is: an estimate if it gives its steps, else the time it has taken so far."""
        return one.progress.words() or f"{duration(max(0.0, self._now - one.began))} so far"

    def as_shown(self, text: str, shown: Callable[[str], str | None]) -> str | None:
        """What `shown` leaves of a line; if that is only its last redraw, it still says whose it is."""
        label, end, rest = text.partition("] ")
        if not end or not label.startswith("[") or label[1:] not in self.experiments:
            return shown(text)
        left = shown(rest)
        return None if left is None else f"{label}] {left}"

    def only_a_label(self, text: str) -> bool:
        """An empty line of an experiment: the job put `[name] ` in front of it."""
        bare = text.strip()
        return bare.startswith("[") and bare.endswith("]") and bare[1:-1] in self.experiments

    def running(self) -> list[Experiment]:
        return self._in(RUNNING)

    def counts(self, running: bool = False) -> str:
        shown = (DONE, *((RUNNING,) if running else ()), FAILED, STOPPED, NOT_RUN, WAITING)
        parts = [f"{n} {state}" for state in shown if (n := len(self._in(state)))]
        return ", ".join(parts)

    def line(self) -> str | None:
        """One line for plain output, or None outside a sweep."""
        if not self.experiments:
            return None
        running = [f"{e.name}: {self.running_words(e)}" for e in self._in(RUNNING)]
        return "; ".join(part for part in (*running, self.counts()) if part)

    def limit_warnings(self) -> list[str]:
        """Once per experiment: it will reach the time limit well before its last step."""
        found = [(e.name, e.progress.limit_warning()) for e in self._in(RUNNING)]
        return [f"experiment {name}: {text}" for name, text in found if text]
