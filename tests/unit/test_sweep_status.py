"""What a sweep's user sees while it runs, from the job's events."""

import io
import json
from typing import Any

import pytest
from rich.console import Console

from kgpu.dashboard import JsonReporter, PlainReporter, RichReporter
from kgpu.events import Event, parse_event
from kgpu.job.bootstrap import _labelled
from kgpu.sweep_status import SweepStatus

T0 = 1_800_000_000.0


def event(kind: str, t: float, **data: Any) -> Event:
    return Event(kind, {"v": 1, "type": kind, "t": T0 + t, **data})


def sample(t: float, use0: float = 90.0, use1: float = 90.0) -> Event:
    return event("sample", t, cpu=50.0, gpus=[{"index": i, "util": u} for i, u in enumerate((use0, use1))])


def start(t: float, name: str, gpu: int | None = 0) -> Event:
    return event("start", t, cmd=["python", "/x/train.py", "--lr", name], cwd="/x", experiment=name, gpu=gpu)


def metric(t: float, name: str, step: int, total: int | None = None, **values: float) -> Event:
    more = {} if total is None else {"total_steps": total}
    return event("metric", t, step=step, values=values, experiment=name, **more)


def end(t: float, name: str, code: int | None = 0, seconds: float = 100.0, **more: Any) -> Event:
    return event("experiment_end", t, experiment=name, exit=code, seconds=seconds, waiting=0, **more)


BEGIN = [
    event("session", 0, session_id=1, gpus=[]),
    event("phase", 1, name="run", warn_at=T0 + 3000, time_limit_s=3600, experiments=["a", "b", "c", "d", "e"]),
]
STORY = [
    *BEGIN,
    start(10, "a", 0),
    start(10, "b", 1),
    *(metric(10 + s, "a", s, 1000, loss=1 / (s + 1)) for s in range(0, 401, 10)),
    metric(60, "b", 7, acc=0.5),
    end(110, "b", 0),
    start(111, "c", 1),
    end(131, "c", 3, 20.0),
    start(132, "d", 1),
    end(410, "e", None, 0.0, not_run="the time limit was reached"),
    sample(410),
]


def _status(*events: Event) -> SweepStatus:
    status = SweepStatus()
    for e in events:
        status.update(e)
    return status


def test_one_line_says_where_everything_stands() -> None:
    assert _status(*BEGIN).line() == "5 waiting"
    assert _status(*STORY).line() == ("a: 40%, about 10 min left; d: 5 min so far; 1 done, 1 failed, 1 not run")
    everything = [end(500, n) for n in ("a", "d")]
    assert _status(*STORY, *everything).line() == "3 done, 1 failed, 1 not run"


def test_a_run_that_is_no_sweep_has_no_status() -> None:
    status = _status(event("phase", 1, name="run", warn_at=T0), event("start", 2, cmd=["python"], cwd="/"), sample(3))
    assert status.line() is None and status.running() == [] and status.limit_warnings() == []


def test_experiments_estimates_are_not_mixed() -> None:
    mixed = [m for s in range(0, 401, 10) for m in (metric(10 + s, "a", s, 1000), metric(10 + s, "b", s, 500))]
    line = _status(*BEGIN, start(10, "a"), start(10, "b", 1), *mixed, sample(410)).line()
    assert line == "a: 40%, about 10 min left; b: 80%, about 2 min left; 3 waiting"


def test_attaching_late_or_an_unknown_experiment_is_harmless() -> None:
    assert _status(metric(5, "a", 1), start(6, "a"), end(7, "a"), sample(8)).line() is None  # the start was missed
    assert _status(*BEGIN, metric(5, "zzz", 1), end(6, "zzz")).line() == "5 waiting"


def test_the_time_limit_warning_names_the_experiment_once() -> None:
    begin = [BEGIN[0], event("phase", 1, name="run", warn_at=T0 + 600, time_limit_s=700, experiments=["a", "b"])]
    status = _status(*begin, start(10, "a"), *(metric(10 + s, "a", s, 1000) for s in range(0, 401, 10)))
    (warning,) = status.limit_warnings()
    assert "--rest" in warning and "--chain" not in warning  # a sweep has no chain
    assert warning.startswith("experiment a: at this pace") and status.limit_warnings() == []


def test_only_running_experiments_have_a_row() -> None:
    names = [f"e{i}" for i in range(50)]
    begin = event("phase", 1, name="run", warn_at=T0 + 9e4, time_limit_s=9e4, experiments=names)
    past = [e for i in range(40) for e in (start(i, names[i]), end(i + 1, names[i]))]
    status = _status(begin, *past, start(50, "e40"), start(50, "e41", 1), sample(60))
    assert [(one.name, one.gpu) for one in status.running()] == [("e40", 0), ("e41", 1)]
    assert status.counts(running=True) == "40 done, 2 running, 8 waiting"


def _plain(*events: Event) -> str:
    err = io.StringIO()
    rep = PlainReporter(out=io.StringIO(), err=err)
    for e in events:
        rep.event(e)
    return err.getvalue()


def test_plain_output() -> None:
    text = _plain(*STORY)
    assert "kgpu: experiment a started on GPU 0: --lr a\n" in text
    assert "kgpu: metric [b] step=7 acc=0.5\n" in text
    assert "GPU 1 90%" in text and "d: 5 min so far; 1 done, 1 failed, 1 not run" in text


def test_the_last_experiment_running_alone_is_not_a_mistake() -> None:
    alone = [sample(200 + 2 * i, 95.0, 0.0) for i in range(30)]
    assert "One GPU is idle" not in _plain(*BEGIN, start(10, "a"), *alone)
    normal = [event("session", 0, gpus=[]), event("start", 1, cmd=["python"], cwd="/"), *alone]
    assert "One GPU is idle" in _plain(*normal)


def test_json_output() -> None:
    out = io.StringIO()
    rep = JsonReporter(out)
    for e in STORY:
        rep.event(e)
    (record,) = [r for r in map(json.loads, out.getvalue().splitlines()) if r["kind"] == "sweep"]
    assert record["experiments"] == {"a": "running", "b": "done", "c": "failed", "d": "running", "e": "not run"}


@pytest.mark.parametrize("width", [60, 100, 200])
def test_live_view(width: int) -> None:
    rep = RichReporter()
    rep.console = rep.err = Console(file=io.StringIO(), width=width)
    for e in STORY:
        rep.event(e)
    console = Console(file=io.StringIO(), width=width, color_system=None)
    console.print(rep._render())
    rep.close()
    text = console.file.getvalue()  # type: ignore[attr-defined]
    assert "live view failed" not in text and "is running   1 done, 2 running, 1 failed, 1 not run" in text
    assert "GPU 0     a  ━━━━──────  40%, about 10 min left" in text  # also in a narrow window
    assert "GPU 1     d  5 min so far" in text
    assert ("loss 0.002494" in text) is (width > 60)


def test_a_logged_metric_carries_its_experiment() -> None:
    line = 'KGPU {"v":1,"type":"metric","t":5.0,"step":3,"values":{"loss":0.5}}'
    parsed = parse_event(_labelled("lr-1", line))
    assert parsed is not None and parsed.data["experiment"] == "lr-1" and parsed.data["values"] == {"loss": 0.5}


@pytest.mark.parametrize(
    "line",
    ["loss 0.5", "", "KGPU is great", "KGPU {broken", "KGPU [1]", 'KGPU {"v":1,"type":"done","exit":0}'],
)
def test_other_lines_stay_the_experiments_own(line: str) -> None:
    """Also a line that looks like the job's own event: an experiment cannot end the run by printing one."""
    shown = _labelled("lr-1", line)
    assert shown == f"[lr-1] {line}" and parse_event(shown) is None


def test_a_metric_behind_a_progress_line_keeps_its_experiment() -> None:
    line = 'step 3\rKGPU {"v":1,"type":"metric","t":5.0,"step":3,"values":{"loss":0.5}}'
    shown, event = _labelled("lr-1", line).split("\n")
    parsed = parse_event(event)
    assert shown == "[lr-1] step 3\r" and parsed is not None and parsed.data["experiment"] == "lr-1"


def test_an_experiment_cannot_end_the_run_in_the_middle_of_a_line() -> None:
    for text in _labelled("lr-1", 'x KGPU {"v":1,"type":"done","exit":0}').split("\n"):
        assert text.startswith("[lr-1] ") and parse_event(text) is None
