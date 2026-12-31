"""When a run will finish, from the steps the program reports with kgpu.log(step=..., total_steps=...).

Only a total the program states itself is used. Guessing it from printed text does not work: MNIST prints
"59520/60000" once per epoch, which put the finish up to 16 times too late. The numbers below come from
the same recorded runs: with the pace of the later half of the progress, and a fifth of the steps done, 86% of 3,607
estimates of the time left were within 10%. Earlier, the start-up and the first evaluations distort the pace.

All times are the events' own, so attaching late (which replays the log at once) gives the same answer.
"""

from __future__ import annotations

import time
from typing import Any

from kgpu.events import Event
from kgpu.protocol import EventType

MIN_DONE = 0.2  # part of the steps to come that must be done before a finish time is shown
MIN_TIME_S = 60.0  # and for at least this long: a few fast steps say little
MARGIN = 0.2  # how far off the time left can be; the time limit is only warned about beyond that
MAX_MARKS = 2000  # steps kept; beyond that every second one is dropped


class Progress:
    def __init__(self, experiment: str | None = None) -> None:
        self._experiment = experiment  # a sweep's experiment: only its own steps count
        self._began: float | None = None  # the session's start
        self._now = 0.0  # the newest event's time, and when it arrived here
        self._arrived = time.monotonic()
        self._marks: list[tuple[float, float]] = []  # (time, part of the steps done)
        self._total: float = 0
        self._longest_gap = 0.0  # between two marks
        self._stop_at: float | None = None  # when the time limit ends the program
        self._chain = False
        self._warned = False
        self.time_limit_s: float | None = None

    def update(self, event: Event) -> None:
        d = event.data
        t = d.get("t")
        if not isinstance(t, int | float):
            return
        self._now, self._arrived = max(self._now, float(t)), time.monotonic()
        if event.type == EventType.SESSION:
            self._began = float(t)
        elif event.type == EventType.PHASE and d.get("name") == "run":
            self._stop_at, self.time_limit_s = d.get("warn_at"), d.get("time_limit_s")
            self._chain = bool(d.get("chain"))
        elif event.type == EventType.METRIC and d.get("experiment") == self._experiment:
            self._mark(float(t), d.get("step"), d.get("total_steps"))
        elif event.type == EventType.DONE:
            self._marks = []

    def _mark(self, t: float, step: Any, total: Any) -> None:
        if not isinstance(step, int | float) or not isinstance(total, int | float):
            return
        if not (1 <= total < float("inf") and 0 <= step <= total):
            return
        done = step / total
        if self._marks and (total != self._total or done < self._marks[-1][1]):
            self._marks, self._longest_gap = [], 0.0  # another phase, or the count started again
        self._total = total
        if self._marks:
            last_t, last_done = self._marks[-1]
            if done == last_done or t <= last_t:
                return
            self._longest_gap = max(self._longest_gap, t - last_t)
        self._marks.append((t, done))
        if len(self._marks) > MAX_MARKS:
            self._marks = [self._marks[0], *self._marks[1:-1:2], self._marks[-1]]

    def _pace(self) -> float | None:
        """Part of the steps done per second lately, or None while it is too early (or too late) to tell."""
        if len(self._marks) < 2:
            return None
        (first_t, first), (t, done) = self._marks[0], self._marks[-1]
        if done >= 1 or done - first < MIN_DONE * (1 - first) or t - first_t < MIN_TIME_S:
            return None
        if self._now - t > 2 * self._longest_gap + 30:
            return None  # no step for unusually long: the program does something else, or hangs
        middle = (first + done) / 2
        from_t, from_done = next(mark for mark in reversed(self._marks) if mark[1] <= middle)
        return (done - from_done) / (t - from_t)

    def left_s(self) -> float | None:
        """Seconds until the last step at the present pace, or None when unknown."""
        left = self._left()
        return None if left is None else max(0.0, left)

    def _left(self) -> float | None:
        """The same, below 0 once the last step should have been there."""
        pace = self._pace()
        if pace is None:
            return None
        t, done = self._marks[-1]
        return t + (1 - done) / pace - self._now

    def part_done(self) -> float | None:
        """0 to 1, when there is an estimate."""
        return self._marks[-1][1] if self.left_s() is not None else None

    def words(self) -> str | None:
        left = self._left()
        if left is None:
            return None
        done = f"{self._marks[-1][1]:.0%}"
        if left >= self._longest_gap:
            return f"{done}, about {duration(left)} left"
        # Near the end the pace promises seconds, but a last evaluation can come on top: allow for the longest so far.
        # The moment meant by "less than" stays the same while time goes by, and is not promised again when it is over.
        at_most = left + self._longest_gap
        return f"{done}, less than {duration(at_most)} left" if at_most > 0 else f"{done}, taking longer than expected"

    def limit_warning(self) -> str | None:
        """Once: the run will reach its time limit well before its last step. Not in a chain, which is made for it."""
        left = self.left_s()
        if left is None or self._stop_at is None or self._chain or self._warned:
            return None
        available = self._stop_at - self._now
        if available <= 0 or left * (1 - MARGIN) <= available:
            return None
        self._warned = True
        if self._experiment is None:
            what, todo = "the run", "save checkpoints so that a next run can resume (kgpu.Checkpointer, --chain)"
        else:
            what, todo = "it", "`kgpu sweep --rest` can run it again, with a longer --time if it needs one"
        return (
            f"at this pace {what} needs about {duration(left)} more, but the time limit stops it in "
            f"{duration(available)}: {todo}"
        )

    def elapsed_s(self) -> float | None:
        """Since the session began, by the job's clock: right for a run attached to later, too."""
        if self._began is None:
            return None
        return self._now - self._began + (time.monotonic() - self._arrived)


def duration(seconds: float) -> str:
    """Rounded, as an estimate should be: 45 s, 12 min, 2 h 10 min."""
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")
