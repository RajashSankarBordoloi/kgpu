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


class DeadAttempt:
    """A GPU run on a session without its GPUs, which had already queued itself again when `stop` came."""

    username = "alice"

    def __init__(self) -> None:
        self.cancelled: list[int] = []

    def status(self, ref: Any, version: int) -> tuple[str, str]:
        if version == 6:
            return "QUEUED", ""
        return ("CANCEL_ACKNOWLEDGED" if self.cancelled else "RUNNING"), ""

    def stream_logs(self, ref: Any, version: int) -> Any:
        from kgpu.kaggle_client import LogLine

        events = [
            {"type": "session", "session_id": 777, "gpus": []},
            {"type": "no_gpu", "needed": 1, "found": 0, "action": "stop", "attempt": 1, "max": 2},
            {"type": "handoff", "ok": True, "retry": True, "attempt": 2, "max": 2, "run_id": "20261220-000100-bbbb",
             "version": 6},
        ]  # fmt: skip
        for i, event in enumerate(events):
            yield LogLine(i, "stdout", protocol.EVENT_PREFIX + json.dumps({"v": 1, "t": 0, **event}), None)

    def cancel(self, session_id: int) -> None:
        self.cancelled.append(session_id)

    def quota(self) -> Any:
        from datetime import timedelta
        from types import SimpleNamespace

        return SimpleNamespace(used=timedelta(0))


def test_stop_says_when_the_run_had_already_queued_itself_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kgpu.config import Settings
    from kgpu.runs import RunStore

    run_id = _queued_run(tmp_path)
    store = RunStore(tmp_path, Settings())
    record = store.find(run_id)
    record.state, record.gpu, record.gpu_retries = "RUNNING", True, 2
    store.save(record)
    kaggle = DeadAttempt()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    assert cli.main(["stop", run_id, "--yes", "--plain"]) == 0
    assert kaggle.cancelled == [777]
    err = capsys.readouterr().err
    assert "had already queued itself again: run 20261220-000100-bbbb (version 6)" in err
    assert "kgpu stop 20261220-000100-bbbb" in err


class CancelledWhileQueued(QueuedThenRunning):
    """A run cancelled on kaggle.com before it got a machine: it ended without ever writing a log."""

    def __init__(self) -> None:
        super().__init__(0)

    def status(self, ref: Any, version: int) -> tuple[str, str]:
        return "CANCEL_ACKNOWLEDGED", "Canceled by request."

    def stream_logs(self, ref: Any, version: int) -> Any:
        return iter(())


def test_logs_says_when_a_run_never_wrote_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = _queued_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: CancelledWhileQueued())
    assert cli.main(["logs", run_id, "--plain"]) == 0
    out = capsys.readouterr()
    assert f"run {run_id} has no log (CANCEL_ACKNOWLEDGED)" in out.out + out.err


@pytest.mark.parametrize(
    ("last_line_s", "shown"),
    [(None, None), (720.5, "gpu_quota_used: 0.20 h")],
    ids=["cancelled while queued", "cancelled after 12 min"],
)
def test_a_run_shows_only_its_own_gpu_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    last_line_s: float | None,
    shown: str | None,
) -> None:
    """Meanwhile the account's quota moved by an hour, because of other runs."""
    from datetime import timedelta
    from types import SimpleNamespace

    from kgpu import runs
    from kgpu.config import Settings
    from kgpu.kaggle_client import LogLine

    run_id = _queued_run(tmp_path)
    store = runs.RunStore(tmp_path, Settings())
    record = store.find(run_id)
    record.gpu, record.quota_before_s = True, 3600.0
    store.save(record)
    kaggle = CancelledWhileQueued()
    if last_line_s is not None:
        lines = [
            LogLine(0, "stdout", "start", 1.2),
            LogLine(1, "stdout", "last", last_line_s),
            LogLine(2, "", "", None),
        ]
        monkeypatch.setattr(kaggle, "stream_logs", lambda ref, version: iter(lines))
    monkeypatch.setattr(kaggle, "quota", lambda: SimpleNamespace(used=timedelta(hours=2)), raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)
    monkeypatch.setattr(runs, "pull", lambda *a, **k: None)
    assert cli.main(["attach", run_id, "--plain"]) == 1
    out = capsys.readouterr().out
    assert "Canceled by request." in out
    assert (shown in out) if shown else ("gpu_quota_used" not in out)
    assert store.find(run_id).session_s == last_line_s


@pytest.mark.parametrize(
    ("error", "advised"),
    [("ImportError: Found an incompatible version of torchao. Found version 0.10.0", True), ("KeyError: 'x'", False)],
)
def test_a_failed_run_with_a_known_error_says_how_to_fix_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: str, advised: bool
) -> None:
    from kgpu import runs
    from kgpu.config import Settings

    run_id = _queued_run(tmp_path)
    log = runs.RunStore(tmp_path, Settings()).log_path(run_id)
    monkeypatch.setattr(runs, "follow", lambda *a, **k: log.write_text(f"Traceback:\n{error}\n", encoding="utf-8"))
    monkeypatch.setattr(runs, "pull", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: CancelledWhileQueued())
    assert cli.main(["attach", run_id, "--plain"]) == 1
    out = capsys.readouterr()
    assert ("how to fix this error" in out.out + out.err) is advised
