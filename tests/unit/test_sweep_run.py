import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from kgpu.job import bootstrap
from kgpu.job.bootstrap import ChildSpec, Outcome, Queued, aggregate_exit, run_children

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


def test_one_failure_does_not_stop_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _collect(monkeypatch)
    now = time.time()
    children = [_child("a", "import sys; sys.exit(3)", tmp_path), _child("b", "import time; time.sleep(1)", tmp_path)]
    results = run_children(children, now + 60, now + 50)
    assert results == {"a": (3, False), "b": (0, False)}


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
    assert aggregate_exit({"a": Outcome(0), "b": Outcome(0, warned=True)}) == 0
    assert aggregate_exit({"a": Outcome(0), "b": Outcome(3)}) == 1
    assert aggregate_exit({"a": Outcome(-9, warned=True)}) == 1
    assert aggregate_exit({"a": Outcome(0), "b": Outcome(None, not_run="too little time left")}) == 1


EXPERIMENTS = {
    "experiments": [
        {"name": "a", "args": ["--lr", "1e-3"], "dir": "experiments/a"},
        {"name": "b", "args": ["--lr", "3e-4"], "dir": "experiments/b"},
    ]
}


def _sweep_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpus: int) -> tuple[list, dict[str, Any]]:
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(bootstrap, "emit", lambda kind, **fields: events.append((kind, fields)))
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap.time, "sleep", lambda _s: None)  # the re-probe before a no-GPU stop
    monkeypatch.setattr(bootstrap, "gpus_static", lambda: [{"index": i, "name": "Tesla T4"} for i in range(gpus)])
    monkeypatch.setattr(bootstrap, "unpack", lambda config, payload: ["train.py"])
    monkeypatch.setattr(bootstrap, "install_runtime", lambda files: None)
    monkeypatch.setattr(bootstrap, "install_dependencies", lambda config: None)
    monkeypatch.setattr(bootstrap, "load_secrets", lambda names: {})
    monkeypatch.setattr(bootstrap.Sampler, "start", lambda self: None)
    config = {
        "run_id": "20261221-000000-aaaa",
        "code": {"kind": "inline", "sha256": "0" * 64},
        "entry": "train.py",
        "args": [],
        "launch": "sweep",
        "nproc": 2,
        "gpu": True,
        "time_limit_s": 3600,
        "warn_margin_s": 300,
        "gpu_retry": {"attempt": 1, "max": 2, "min_quota_s": 600},
        "sweep": EXPERIMENTS,
    }
    return events, config


def test_sweep_runs_both_experiments_and_exits_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    events, config = _sweep_job(monkeypatch, tmp_path, gpus=2)
    seen: list[ChildSpec] = []

    def fake_run(queue: list[Queued], slots: int, deadline: float, warn_at: float, launch: str) -> dict:
        assert slots == 2
        seen.extend(item.make(slot) for slot, item in enumerate(queue))
        return {item.name: Outcome(0, slot=slot) for slot, item in enumerate(queue)}

    monkeypatch.setattr(bootstrap, "run_queue", fake_run)
    assert bootstrap.main(config, "", {}, "script.py") == 0
    assert [kind for kind, _ in events].count("unpacked") == 1
    assert [c.name for c in seen] == ["a", "b"]
    assert [Path(c.cwd) for c in seen] == [tmp_path / "experiments" / "a", tmp_path / "experiments" / "b"]
    assert (tmp_path / "experiments" / "a" / "train.py").exists() and (
        tmp_path / "experiments" / "b" / "train.py"
    ).exists()
    assert [c.env["CUDA_VISIBLE_DEVICES"] for c in seen] == ["0", "1"]
    assert dict(events)["done"]["exit"] == 0
    manifest = json.loads((tmp_path / "kgpu_manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest["experiments"]) == ["a", "b"]
    assert manifest["experiments"]["a"]["exit_code"] == 0 and manifest["experiments"]["b"]["gpu"] == 1


@pytest.mark.parametrize("too_late", [True, False])
def test_a_sweep_without_time_for_all_has_reached_its_time_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, too_late: bool
) -> None:
    """Also when none was running then, so that none was stopped. A full disk is another reason."""
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    events, config = _sweep_job(monkeypatch, tmp_path, gpus=2)
    outcomes = {"a": Outcome(0), "b": Outcome(None, not_run="why", too_late=too_late)}
    monkeypatch.setattr(bootstrap, "run_queue", lambda *a, **k: outcomes)
    assert bootstrap.main(config, "", {}, "script.py") == 1
    done = dict(events)["done"]
    assert (done["time_limit_reached"], done["deadline_signal_sent"]) == (too_late, False)
    manifest = json.loads((tmp_path / "kgpu_manifest.json").read_text(encoding="utf-8"))
    assert manifest["time_limit_reached"] is too_late
    assert not manifest["experiments"]["b"]["time_limit_reached"]  # it was not stopped: it never ran


def test_sweep_exits_one_when_one_experiment_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    events, config = _sweep_job(monkeypatch, tmp_path, gpus=2)
    monkeypatch.setattr(
        bootstrap,
        "run_queue",
        lambda queue, slots, deadline, warn_at, launch: {"a": Outcome(0), "b": Outcome(3)},
    )
    assert bootstrap.main(config, "", {}, "script.py") == 1
    assert "error" not in [kind for kind, _ in events]  # a failed experiment is a result, not a bootstrap error
    assert dict(events)["done"]["exit"] == 1


def test_sweep_on_one_gpu_stops_before_running_anything(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _sweep_job(monkeypatch, tmp_path, gpus=1)
    pushed = {"ok": False, "retry": True, "attempt": 2, "max": 2, "reason": "no push in this test"}
    monkeypatch.setattr(bootstrap, "requeue", lambda config, path: pushed)
    monkeypatch.setattr(bootstrap, "run_queue", lambda *a, **k: pytest.fail("a sweep ran on a session with one GPU"))
    assert bootstrap.main(config, "", {}, "script.py") == 1
    assert dict(events)["no_gpu"] == {"needed": 2, "found": 1, "action": "stop", "attempt": 1, "max": 2}
    assert "handoff" in [kind for kind, _ in events]


def test_each_experiment_line_is_labelled_with_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _collect(monkeypatch)
    now = time.time()
    run_children([_child("lr-1e-3", "print('loss 0.5')", tmp_path)], now + 60, now + 50)
    assert "[lr-1e-3] loss 0.5\n" in capsys.readouterr().out
