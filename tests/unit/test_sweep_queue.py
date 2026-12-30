"""A sweep's queue, with real processes: the next experiment starts when a GPU is free, and nothing gets lost."""

import json
import os
import sys
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kgpu.dashboard import chain_notices
from kgpu.events import Event
from kgpu.job import bootstrap
from kgpu.job.bootstrap import ChildSpec, Outcome, Queued, run_queue, tidy_experiment

LINUX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups; kgpu jobs run on Linux (Kaggle)")


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(bootstrap, "emit", lambda kind, **fields: out.append((kind, fields)))
    monkeypatch.setattr(bootstrap, "CHILD_POLL_S", 0.02)
    return out


class Queue:
    """Experiments that write when they started, where, and when they ended."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.items, self.tidied = folder, [], []  # type: ignore[var-annotated]

    def add(self, name: str, code: str = "", seconds: float = 0.3) -> "Queue":
        program = (
            f"import os, sys, time; b = time.time(); time.sleep({seconds}); {code or 'pass'}\n"
            f"open({str(self.folder / name)!r}, 'w').write(f\"{{b}} {{time.time()}} {{os.environ['SLOT']}}\")"
        )

        def make(slot: int) -> ChildSpec:
            env = {**os.environ, "SLOT": str(slot)}
            return ChildSpec(name, [sys.executable, "-c", program], env, str(self.folder))

        self.items.append(Queued(name, make, lambda: self.tidied.append(name)))
        return self

    def run(self, limit: float = 60.0) -> dict[Any, Outcome]:
        now = time.time()
        return run_queue(self.items, 2, now + limit + 5, now + limit, "sweep")

    def times(self, name: str) -> tuple[float, float, int]:
        began, ended, slot = (self.folder / name).read_text(encoding="utf-8").split()
        return float(began), float(ended), int(slot)


Events = list[tuple[str, dict[str, Any]]]


def test_all_run_two_at_a_time_in_order_each_alone_on_its_gpu(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path)
    for i in range(7):
        q.add(f"e{i}", seconds=0.1 + 0.15 * (i % 3))
    outcomes = q.run()
    assert list(outcomes) == [f"e{i}" for i in range(7)] and all(o.code == 0 for o in outcomes.values())
    assert [f["experiment"] for kind, f in events if kind == "start"] == [f"e{i}" for i in range(7)]
    spans = {name: q.times(name) for name in outcomes}
    for slot in (0, 1):
        mine = sorted((b, e) for b, e, s in spans.values() if s == slot)
        assert all(first_end <= next_begin for (_, first_end), (next_begin, _) in pairwise(mine))
    assert {s for _, _, s in spans.values()} == {0, 1}
    assert all(outcomes[n].slot == spans[n][2] for n in outcomes)
    assert sorted(q.tidied) == sorted(outcomes)


def test_a_short_one_does_not_wait_for_a_long_one(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path).add("long", seconds=6).add("s1").add("s2").add("s3")
    q.run()
    assert all(q.times(s)[2] == 1 for s in ("s1", "s2", "s3"))  # all on the GPU that was free
    assert q.times("s3")[1] < q.times("long")[1]


def test_failures_do_not_affect_the_others(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path).add("bad", "sys.exit(3)", 0).add("ok1", seconds=3).add("crash", "os.abort()").add("ok2")
    outcomes = q.run()
    assert outcomes["bad"].code == 3 and outcomes["crash"].code not in (0, None)
    assert outcomes["ok1"].code == outcomes["ok2"].code == 0
    ends = [(f["experiment"], f["exit"], f["waiting"]) for kind, f in events if kind == "experiment_end"]
    assert len(ends) == 4 and ("bad", 3, 2) in ends


def test_one_that_cannot_be_prepared_does_not_stop_the_queue(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path).add("a")

    def broken(slot: int) -> ChildSpec:
        raise OSError(28, "No space left on device")

    q.items.append(Queued("b", broken))
    outcomes = q.add("c").run()
    assert outcomes["b"].code is None and "No space left" in outcomes["b"].not_run and not outcomes["b"].too_late
    assert outcomes["a"].code == outcomes["c"].code == 0


def test_none_starts_that_cannot_finish_in_time(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path).add("a", seconds=3).add("b", seconds=3).add("c")
    outcomes = q.run(limit=5.5)
    assert outcomes["a"].code == outcomes["b"].code == 0
    assert outcomes["c"].code is None and "too little time left" in outcomes["c"].not_run and outcomes["c"].too_late
    assert not (tmp_path / "c").exists()
    (skipped,) = [f for kind, f in events if kind == "experiment_end" and f["exit"] is None]
    assert skipped["experiment"] == "c" and skipped["waiting"] == 0


def test_a_failed_one_says_nothing_about_how_long_they_take(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path).add("a", "sys.exit(1)", 4).add("b", "sys.exit(1)", 4).add("c", seconds=0)
    assert q.run(limit=7.5)["c"].code == 0


def test_after_the_time_limit_nothing_starts(tmp_path: Path, events: Events) -> None:
    outcomes = Queue(tmp_path).add("a").add("b").add("c").run(limit=-1.0)
    assert [(o.not_run, o.too_late) for o in outcomes.values()] == [("the time limit was reached", True)] * 3


def test_a_full_disk_stops_the_queue_not_the_job(
    tmp_path: Path, events: Events, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**8))
    outcome = Queue(tmp_path).add("a").run()["a"]
    assert "disk is full" in outcome.not_run and not outcome.too_late


@LINUX
def test_the_time_limit_reaches_running_ones_and_names_the_rest(tmp_path: Path, events: Events) -> None:
    q = Queue(tmp_path)
    saves = "import signal; signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); time.sleep(30)"
    outcomes = q.add("a", saves, 0).add("b", saves, 0).add("c").run(limit=1.0)
    assert (outcomes["a"].code, outcomes["a"].warned) == (0, True)
    assert outcomes["c"].not_run == "the time limit was reached"


@LINUX
def test_the_gpu_is_only_reused_when_leftovers_are_gone(
    tmp_path: Path, events: Events, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = f"import subprocess; subprocess.Popen(['sh', '-c', 'sleep 1; date +%s.%N > {tmp_path}/uploaded'])"
    q = Queue(tmp_path).add("a", upload, 0).add("long", seconds=3).add("b")
    q.run()
    uploaded = float((tmp_path / "uploaded").read_text())
    assert q.times("b")[0] >= uploaded - 0.05 and q.times("b")[2] == 0  # it finished first, and "b" then got its GPU
    monkeypatch.setattr(bootstrap, "LEFTOVER_S", 0.5)
    stuck = "import subprocess; subprocess.Popen(['sleep', '60'])"
    began = time.time()
    assert Queue(tmp_path).add("a", stuck, 0).add("long", seconds=2).add("b").run()["b"].code == 0
    assert time.time() - began < 10


def test_tidy_keeps_everything_an_experiment_made_or_changed(tmp_path: Path) -> None:
    files = ["train.py", "data/a.bin", "data/deep/b.bin", "config.json", "gone.txt"]
    for rel in files:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(rel, encoding="utf-8")
    folder = Path(bootstrap.prepare_experiment({}, "x", files, str(tmp_path)))
    (folder / "config.json").write_text("changed by the run", encoding="utf-8")
    (folder / "data" / "new.pt").write_text("weights", encoding="utf-8")
    (folder / "gone.txt").unlink()
    (folder / "empty_but_mine").mkdir()
    tidy_experiment("x", files, str(tmp_path))
    left = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert left == ["config.json", "data/new.pt"]
    assert (tmp_path / "data" / "deep" / "b.bin").exists()  # the project itself is untouched


def test_the_manifest_lists_every_experiment(tmp_path: Path) -> None:
    config = {"gpu": True, "sweep": {"experiments": [{"name": n, "args": ["--x", n]} for n in ("a", "b", "c")]}}
    summary = bootstrap.experiment_summary(
        config, {"a": Outcome(0, seconds=61.26, slot=1), "b": Outcome(None, not_run="the output disk is full")}
    )
    assert summary["a"] == {"exit_code": 0, "time_limit_reached": False, "deadline_signal_sent": False,
                            "seconds": 61.3, "args": ["--x", "a"], "gpu": 1}  # fmt: skip
    assert summary["b"]["not_run"] == "the output disk is full" and summary["b"]["gpu"] is None
    assert summary["c"]["not_run"] == "the job ended before its turn"
    json.dumps(summary)


KILLED = "experiment a was killed (often: the machine's memory was full) after 2 min; 1 waiting"


@pytest.mark.parametrize(
    ("data", "level", "text"),
    [
        ({"exit": 0, "seconds": 720, "waiting": 3}, "info", "experiment a finished after 12 min; 3 waiting"),
        ({"exit": 1, "seconds": 5, "waiting": 0}, "warn", "experiment a failed after 5 s"),
        ({"exit": -9, "seconds": 90, "waiting": 1}, "warn", KILLED),
        ({"exit": None, "seconds": 0, "not_run": "the time limit was reached"}, "warn",
         "experiment a was not run: the time limit was reached"),
    ],
)  # fmt: skip
def test_what_the_user_reads(data: dict[str, Any], level: str, text: str) -> None:
    assert chain_notices(Event("experiment_end", {"experiment": "a", **data})) == [(level, text)]


def test_one_stopped_by_the_time_limit_did_not_finish() -> None:
    stopped = {"experiment": "a", "exit": 0, "seconds": 720, "waiting": 3, "time_limit": True}
    said = "experiment a was stopped by the time limit after 12 min; 3 waiting"
    assert chain_notices(Event("experiment_end", stopped)) == [("warn", said)]


@pytest.mark.parametrize(
    ("seconds", "words"),
    [(58.4, "58 s"), (60, "1 min 0 s"), (65, "1 min 5 s"), (3599.6, "1 h 0 min"), (7800, "2 h 10 min")],
)
def test_two_times_can_be_compared(seconds: float, words: str) -> None:
    assert bootstrap._clock_words(seconds) == words


def test_an_experiment_that_was_told_to_stop_is_not_finished(
    tmp_path: Path, events: Events, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bootstrap, "stop_note", lambda name: str(tmp_path / f"note-{name}"))
    outcomes = Queue(tmp_path).add("a", f"open({str(tmp_path / 'note-a')!r}, 'w')").add("b").run()
    assert outcomes["a"].time_limit and not outcomes["a"].warned and not outcomes["b"].time_limit
    ends = {data["experiment"]: data for kind, data in events if kind == "experiment_end"}
    assert ends["a"]["time_limit"] is True and "time_limit" not in ends["b"]
