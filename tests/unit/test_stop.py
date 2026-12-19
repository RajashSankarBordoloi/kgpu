"""`kgpu stop`: cancelling a run on Kaggle, including one still waiting in Kaggle's queue."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from kgpu import cli, protocol
from kgpu.errors import KaggleRefusedError


class QueuedThenRunning:
    """Kaggle's status/log/cancel surface for a run that waits in the queue, then starts.

    Like the real service (seen 2026-12-20 on a queued TPU run): while the run is QUEUED the log stream answers
    HTTP 400, and the session id needed to cancel appears only in the started job's first log line."""

    username = "alice"

    def __init__(self, queued_checks: int) -> None:
        self.states = ["QUEUED"] * queued_checks + ["RUNNING"]
        self.state = "QUEUED"
        self.cancelled: list[int] = []

    def status(self, ref: Any, version: int) -> tuple[str, str]:
        self.state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        if self.cancelled:
            self.state = "CANCEL_ACKNOWLEDGED"
        return self.state, ""

    def stream_logs(self, ref: Any, version: int) -> Any:
        from kgpu.kaggle_client import LogLine

        if self.state == "QUEUED":
            raise KaggleRefusedError("Kaggle refused the request (HTTP 400).", status=400)
        event = {"v": 1, "type": "session", "t": 0, "session_id": 777}
        yield LogLine(0, "stdout", protocol.EVENT_PREFIX + json.dumps(event), None)

    def cancel(self, session_id: int) -> None:
        self.cancelled.append(session_id)


def _queued_run(project: Path) -> str:
    from kgpu.config import Settings
    from kgpu.runs import RunRecord, RunStore

    (project / "kgpu.toml").write_text("")
    record = RunRecord(
        run_id="20261220-000000-aaaa", notebook="alice/kgpu-demo", version=5, entry="train.py", args=[],
        gpu=False, launch="python", nproc=1, launch_reason="CPU", time_limit_s=3600,
        bundle_sha256="0" * 64, bundle_files={}, chain_total=1,
    )  # fmt: skip
    record.state = "QUEUED"
    RunStore(project, Settings()).save(record)
    return record.run_id


def test_stop_waits_for_a_queued_run_to_start_then_cancels_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = _queued_run(tmp_path)
    kaggle = QueuedThenRunning(queued_checks=3)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    assert cli.main(["stop", run_id, "--yes", "--plain"]) == 0
    assert kaggle.cancelled == [777]
    err = capsys.readouterr().err
    assert "queue" in err and "starts" in err  # says why it waits instead of cancelling at once


def test_stop_reports_a_queued_run_that_ends_without_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = _queued_run(tmp_path)
    kaggle = QueuedThenRunning(queued_checks=2)
    kaggle.states[-1] = "ERROR"  # e.g. cancelled on the Kaggle website while still queued
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    assert cli.main(["stop", run_id, "--yes", "--plain"]) == 0
    assert kaggle.cancelled == []
    assert "ended before it could be cancelled (ERROR)" in capsys.readouterr().err


def test_ctrl_c_while_waiting_leaves_the_queued_run_alone_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kgpu.errors import EXIT_DETACHED

    run_id = _queued_run(tmp_path)
    kaggle = QueuedThenRunning(queued_checks=99)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)

    def interrupted(_s: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", interrupted)
    assert cli.main(["stop", run_id, "--yes", "--plain"]) == EXIT_DETACHED
    assert kaggle.cancelled == []
    err = capsys.readouterr().err
    assert "not cancelled" in err and f"kgpu stop {run_id}" in err  # says how to try again later
