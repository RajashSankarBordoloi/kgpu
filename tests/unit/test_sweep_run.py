import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from kgpu.job import bootstrap
from kgpu.job.bootstrap import ChildSpec, aggregate_exit, run_children

PY = sys.executable


def _collect(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(bootstrap, "emit", lambda kind, **fields: out.append((kind, fields)))
    return out


def _child(name: str | None, code: str, cwd: Path) -> ChildSpec:
    return ChildSpec(name, [PY, "-c", code], dict(os.environ), str(cwd))


def test_both_children_exit_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _collect(monkeypatch)
    now = time.time()
    results = run_children([_child("a", "pass", tmp_path), _child("b", "pass", tmp_path)], now + 60, now + 50)
    assert results == {"a": (0, False), "b": (0, False)}
    assert aggregate_exit(results) == 0


def test_one_failure_does_not_stop_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _collect(monkeypatch)
    now = time.time()
    children = [_child("a", "import sys; sys.exit(3)", tmp_path), _child("b", "import time; time.sleep(1)", tmp_path)]
    results = run_children(children, now + 60, now + 50)
    assert results == {"a": (3, False), "b": (0, False)}
    assert aggregate_exit(results) == 1


def test_start_event_names_the_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = _collect(monkeypatch)
    now = time.time()
    run_children([_child("lr-1e-3", "pass", tmp_path), _child(None, "pass", tmp_path)], now + 60, now + 50)
    starts = [fields for kind, fields in events if kind == "start"]
    assert starts[0]["experiment"] == "lr-1e-3"
    assert "experiment" not in starts[1]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals; kgpu jobs run on Linux (Kaggle)")
def test_stuck_child_is_killed_at_the_deadline_and_the_other_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _collect(monkeypatch)
    now = time.time()
    stuck = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    children = [_child("a", stuck, tmp_path), _child("b", "pass", tmp_path)]
    results = run_children(children, now + 2.0, now + 1.0)
    assert results["a"] == (-9, True)  # ignored SIGTERM at warn_at, SIGKILL at the deadline
    assert results["b"] == (0, False)
    deadlines = [(f["action"], f["experiment"]) for kind, f in events if kind == "deadline"]
    assert deadlines == [("SIGTERM", "a"), ("SIGKILL", "a")]


def test_aggregate_exit_is_zero_only_when_every_experiment_exits_zero() -> None:
    assert aggregate_exit({"a": (0, False), "b": (0, True)}) == 0
    assert aggregate_exit({"a": (0, False), "b": (3, False)}) == 1
    assert aggregate_exit({"a": (-9, True)}) == 1
