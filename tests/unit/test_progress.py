"""The finish-time estimate: when it is shown, how far off it is, and what must never produce one."""

import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import kgpu
from kgpu import cli, runs
from kgpu.config import Settings
from kgpu.dashboard import JsonReporter, PlainReporter, RichReporter
from kgpu.events import Event, parse_event
from kgpu.progress import Progress, duration

T0 = 1_800_000_000.0


def event(kind: str, t: float, **data: Any) -> Event:
    return Event(kind, {"v": 1, "type": kind, "t": T0 + t, **data})


def metric(t: float, step: Any, total: Any = 1000) -> Event:
    return event("metric", t, step=step, values={"loss": 1.0}, total_steps=total)


def feed(p: Progress, *events: Event) -> Progress:
    for e in events:
        p.update(e)
    return p


def steady(until: int, every: int = 10, total: int = 1000, per_step: float = 1.0, start: float = 60.0) -> list[Event]:
    return [metric(start + s * per_step, s, total) for s in range(0, until + 1, every)]


# -- the estimate -----------------------------------------------------------------------------------------------------


def test_a_steady_run_is_estimated_exactly() -> None:
    p = feed(Progress(), event("session", 0), *steady(400))
    assert p.left_s() == pytest.approx(600)
    assert p.words() == "40%, about 10 min left"


def test_nothing_is_shown_too_early() -> None:
    assert feed(Progress(), *steady(190)).left_s() is None  # under a fifth of the steps
    assert feed(Progress(), *steady(900, per_step=0.05)).left_s() is None  # 45 s
    assert feed(Progress(), metric(1, 0)).left_s() is None


def test_the_pace_is_the_recent_one() -> None:
    slow_start = [metric(0, 0), metric(300, 10), *(metric(300 + s, 10 + s) for s in range(10, 491, 10))]
    assert feed(Progress(), *slow_start).left_s() == pytest.approx(500, rel=0.02)


def test_a_resumed_run_counts_from_where_it_resumed() -> None:
    p = feed(Progress(), *(metric(s, 800 + s) for s in range(0, 101, 10)))
    assert p.left_s() == pytest.approx(100)


def test_progress_that_starts_again_is_not_mixed_up() -> None:
    epochs = [metric(e * 100 + s, s, 100) for e in range(3) for s in range(0, 100, 10)]  # steps of an epoch, not of all
    p = Progress()
    for e in epochs:
        p.update(e)
        left = p.left_s()
        assert left is None or left <= 100  # never adds epochs together
    two_counters = [m for s in range(0, 500, 10) for m in (metric(s, s, 1000), metric(s + 1, s // 100, 10))]
    assert feed(Progress(), *two_counters).left_s() is None


@pytest.mark.parametrize(
    ("step", "total"),
    [(5, None), (5, 0), (5, -1), (5, float("nan")), (5, float("inf")), (float("nan"), 10), (None, 10), ("5", 10),
     (11, 10), (-1, 10), (5, "10"), ([1], 10)],
)  # fmt: skip
def test_unusable_numbers_are_ignored(step: Any, total: Any) -> None:
    p = feed(Progress(), *steady(400), metric(461, step, total))
    assert p.left_s() == pytest.approx(599)  # as if that line had not been there


def test_no_estimate_while_the_program_does_something_else() -> None:
    p = feed(Progress(), *steady(400), event("sample", 480))
    assert p.left_s() == pytest.approx(580)
    feed(p, event("sample", 60 + 400 + 2 * 10 + 31))  # e.g. a long evaluation, or it hangs
    assert p.left_s() is None
    feed(p, metric(600, 410))  # it goes on
    assert p.left_s() is not None


def test_a_long_last_evaluation_is_allowed_for() -> None:
    """nanoGPT: about 280 s of evaluation every 250 steps, and once more before the last step is reported."""
    events, t = [], 0.0
    for step in range(0, 1000, 10):
        t += 280 if step and step % 250 == 0 else 5
        events.append(metric(t, step))
    p = feed(Progress(), *events)
    assert p.words() == "99%, less than 5 min left"
    feed(p, event("sample", t + 270))  # the evaluation is still going on
    assert p.words() == "99%, less than 26 s left"  # it really ends 15 s later


def test_a_promise_that_was_broken_is_not_repeated() -> None:
    """The steps of the first competition project: "less than 53 s left" stood still for a minute and a half."""
    ends = (10, 20, 40, 60, 113)
    p = feed(Progress(), *(metric(t, step, 6) for step, t in enumerate(ends, 1)))
    said = {}
    for after in range(0, 145, 5):
        feed(p, event("sample", 113 + after))
        said[after] = p.words()
    # Every "less than N s" is one and the same moment, or an earlier one: it never moves away
    until = [after + int(words.split()[3]) for after, words in said.items() if words and words.endswith("s left")]
    assert len(until) > 5 and max(until) - min(until) <= 1
    late = [after for after, words in said.items() if words == "83%, taking longer than expected"]
    assert late and late[0] == pytest.approx(until[0], abs=5) and said[140] is None  # later: nothing at all
    assert feed(p, metric(300, 6, 6)).words() is None


def test_one_long_step_at_the_end_counts_down() -> None:
    p = feed(Progress(), *(metric(1200 * step, step, 10) for step in range(1, 10)))
    said = []
    for minutes in (0, 10, 20, 30, 39, 40):
        feed(p, event("sample", 9 * 1200 + minutes * 60))
        said.append(p.words())
    assert said == [
        "90%, about 20 min left", "90%, less than 30 min left", "90%, less than 20 min left",
        "90%, less than 10 min left", "90%, less than 1 min left", "90%, taking longer than expected",
    ]  # fmt: skip


def test_no_estimate_after_the_last_step_or_the_end() -> None:
    assert feed(Progress(), *steady(1000)).left_s() is None
    assert feed(Progress(), *steady(400), event("done", 470)).left_s() is None


def test_long_runs_do_not_fill_the_memory() -> None:
    p = feed(Progress(), *(metric(s, s, 100_000) for s in range(50_000)))
    assert len(p._marks) <= 2001 and p.left_s() == pytest.approx(50_000, rel=0.01)


def test_attaching_late_gives_the_same_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole log is replayed within a moment: only the events' own times may count."""
    clock = [5000.0]
    monkeypatch.setattr("kgpu.progress.time.monotonic", lambda: clock[0])
    p = feed(Progress(), event("session", 0), *steady(400), event("sample", 461))
    assert p.left_s() == pytest.approx(599)
    clock[0] += 7
    assert p.elapsed_s() == pytest.approx(468)


# -- the time limit ----------------------------------------------------------------------------------------------------


def _limited(stop: float, **more: Any) -> Progress:
    phase = event("phase", 1, name="run", warn_at=T0 + stop, time_limit_s=900, **more)
    return feed(Progress(), phase, *steady(400))


def test_warns_once_when_the_time_limit_comes_first() -> None:
    p = _limited(stop=760)
    warning = p.limit_warning()
    assert warning and "about 10 min more" in warning and "stops it in 5 min" in warning and "--chain" in warning
    assert p.limit_warning() is None


def test_no_time_limit_warning_when_it_is_close_or_expected() -> None:
    assert _limited(stop=1100).limit_warning() is None  # enough time
    assert _limited(stop=1000).limit_warning() is None  # within the estimate's error
    assert _limited(stop=760, chain=True).limit_warning() is None  # a chain is made to continue
    assert feed(Progress(), *steady(400)).limit_warning() is None  # an older job that does not say


# -- what the user sees ------------------------------------------------------------------------------------------------


SHOWN = [event("session", 0, gpus=[]), event("phase", 1, name="run", warn_at=T0 + 760, time_limit_s=900), *steady(400)]
SAMPLE = event("sample", 460, gpus=[{"index": 0, "util": 50.0}])


@pytest.fixture(params=[3.0, 90_000.0], ids=["computer just started", "running for a day"])
def uptime(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kgpu.dashboard.time.monotonic", lambda: request.param)


def test_plain_output(uptime: None) -> None:
    err = io.StringIO()
    rep = PlainReporter(out=io.StringIO(), err=err)
    for e in [*SHOWN, SAMPLE, SAMPLE]:
        rep.event(e)
    text = err.getvalue()
    assert text.count("40%, about 10 min left") == 1 and "GPU 0 50%" in text
    assert text.count("the time limit stops it") == 1


def test_json_output(uptime: None) -> None:
    out = io.StringIO()
    rep = JsonReporter(out)
    for e in [*SHOWN, SAMPLE, SAMPLE]:
        rep.event(e)
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["left_s"] for r in records if r["kind"] == "progress"] == [600]
    assert [r["key"] for r in records if r["kind"] == "alert"] == ["time_limit"]


def test_live_view() -> None:
    from rich.console import Console

    rep = RichReporter()
    rep.console = rep.err = Console(file=io.StringIO(), width=200)
    for e in [*SHOWN, SAMPLE]:
        rep.event(e)
    console = Console(file=io.StringIO(), width=200, color_system=None)
    console.print(rep._render())
    rep.close()
    text = console.file.getvalue()  # type: ignore[attr-defined]
    assert "40%, about 10 min left" in text and "7:40 of at most 15 min" in text


@pytest.mark.parametrize(
    ("seconds", "words"),
    [(0.2, "1 s"), (45, "45 s"), (59.9, "60 s"), (89, "1 min"), (3570, "1 h"), (3601, "1 h"), (7800, "2 h 10 min")],
)
def test_duration(seconds: float, words: str) -> None:
    assert duration(seconds) == words


# -- kgpu.log ----------------------------------------------------------------------------------------------------------


class Whole:
    """Like a NumPy number or a tensor: converts to float, but JSON does not know it."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value


class Many:
    def __float__(self) -> float:
        raise ValueError("only one element tensors can be converted to Python scalars")


@pytest.mark.parametrize(
    ("step", "total", "expected"),
    [(5, 10, (5, 10)), (Whole(5.0), Whole(10.0), (5, 10)), (Many(), Many(), (None, None)),
     ("five", "ten", (None, None)), (None, None, (None, None)), (0.5, 3, (0.5, 3))],
)  # fmt: skip
def test_log_never_stops_the_training_over_a_step(
    capsys: pytest.CaptureFixture[str], step: Any, total: Any, expected: tuple[Any, Any]
) -> None:
    kgpu.log(step=step, total_steps=total, loss=0.5)
    parsed = parse_event(capsys.readouterr().out.strip())
    assert parsed is not None and parsed.data["values"] == {"loss": 0.5}
    assert (parsed.data["step"], parsed.data.get("total_steps")) == expected


def test_a_metric_called_total_is_still_a_metric(capsys: pytest.CaptureFixture[str]) -> None:
    kgpu.log(step=1, total=3.5)
    parsed = parse_event(capsys.readouterr().out.strip())
    assert parsed is not None and parsed.data["values"] == {"total": 3.5} and "total_steps" not in parsed.data


# -- the same run before -----------------------------------------------------------------------------------------------


class _Login:
    username = "alice"


def _earlier(tmp_path: Path, **changes: Any) -> tuple[Any, Any, Any]:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    settings = Settings()
    prepared = runs.prepare(_Login(), tmp_path, tmp_path / "train.py", ["--lr", "1"], 1, settings)  # type: ignore[arg-type]
    record = runs.RunRecord(
        run_id="20261222-000000-aaaa", notebook="alice/kgpu-x", version=1, entry=prepared.program, args=["--lr", "1"],
        gpu=True, launch=prepared.plan.launch, nproc=prepared.plan.nproc, launch_reason="", time_limit_s=3600,
        bundle_sha256=prepared.bundle.sha256, bundle_files={}, state="COMPLETE", session_id=1, exit_code=0,
        session_s=840.0, inputs=[], history=[{"at": "2026-12-22T10:00:00+00:00", "what": "pushed"}],
    )  # fmt: skip
    store = runs.RunStore(tmp_path, settings)
    store.save(replace(record, **changes))
    return store, prepared, record


def test_the_very_same_run_is_found(tmp_path: Path) -> None:
    store, prepared, _ = _earlier(tmp_path)
    assert runs.times_before(store, prepared) == [("2026-12-22", 840.0)]


@pytest.mark.parametrize(
    "changes",
    [{"bundle_sha256": "0" * 64}, {"args": ["--lr", "2"]}, {"entry": "other.py"}, {"gpu": False}, {"nproc": 2},
     {"launch": "torchrun"}, {"inputs": [{"kind": "dataset", "ref": "a/b"}]}, {"inputs": None}, {"exit_code": 1},
     {"state": "ERROR"}, {"state": "RUNNING"}, {"time_limit_reached": True}, {"smoke": True}, {"chain_total": 3},
     {"session_s": None}],
    ids=lambda c: next(iter(c)) + "=" + str(next(iter(c.values())))[:12],
)  # fmt: skip
def test_anything_different_is_not_the_same_run(tmp_path: Path, changes: dict[str, Any]) -> None:
    store, prepared, _ = _earlier(tmp_path, **changes)
    assert runs.times_before(store, prepared) == []


def test_what_is_said_about_the_time_it_took_before(tmp_path: Path) -> None:
    store, prepared, record = _earlier(tmp_path)
    assert cli._time_before(store, prepared, 3600) == ("the same run took 14 min on 2026-12-22", None)
    store.save(replace(record, run_id="20261222-010000-bbbb", session_s=1200.0))
    said, late = cli._time_before(store, prepared, 600)
    assert said == "the same run took 14 min to 20 min the last 2 times"
    assert late is not None and "longer than the time limit" in late and "10 min at most" in late


def test_a_damaged_record_does_not_stop_a_run_that_has_started(tmp_path: Path) -> None:
    store, prepared, _record = _earlier(tmp_path)
    for damaged in ("{half", '{"schema": 99}', "[]", '{"schema": 1, "surprise": 1}'):
        (store.dir / "20261221-000000-zzzz.json").write_text(damaged, encoding="utf-8")
        assert cli._time_before(store, prepared, 3600) == ("", None)
