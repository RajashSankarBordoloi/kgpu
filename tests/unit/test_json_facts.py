"""--json: what the screens say in words is there as fields for programs, and what kgpu does not know is null."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from test_overview import IDS, _add, _event

from kgpu import cli, runs
from kgpu.config import Settings
from kgpu.dashboard import JsonReporter
from kgpu.errors import NetworkError
from kgpu.kaggle_types import LogLine

DONE = {"exit": 0, "deadline_signal_sent": True, "seconds": 200}
NO_CUDA = "[stderr] Traceback (most recent call last):\n[stderr] AssertionError: Torch not compiled with CUDA enabled\n"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> runs.RunStore:
    (tmp_path / "kgpu.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", _no_connection)
    return runs.RunStore(tmp_path, Settings())


def _no_connection(_rep: Any) -> Any:
    raise NetworkError("no connection")


class Ended:
    """A run that ended while no kgpu was watching."""

    def __init__(self, *lines: str, state: str = "COMPLETE", broken: bool = False) -> None:
        self.lines, self.state, self.broken = lines, state, broken

    def status(self, *_: Any) -> tuple[str, str]:
        return self.state, ""

    def stream_logs(self, *_: Any) -> Any:
        for i, text in enumerate(self.lines):
            yield LogLine(i, "stdout", text.removeprefix("[stdout] ").rstrip("\n"), 60.0 * (i + 1))
        if self.broken:
            raise NetworkError("the connection broke")

    def quota(self) -> Any:
        raise NetworkError("no connection")


def _answers(capsys: pytest.CaptureFixture[str], *command: str) -> list[dict[str, Any]]:
    capsys.readouterr()
    assert cli.main([*command, "--json"]) == 0
    said = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [one for one in said if one["kind"] == "result"]


def _one(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    (found,), (row,) = _answers(capsys, "runs", "1"), _answers(capsys, "runs")
    names = ("time_limit_reached", "gpu_hours", "session_seconds", "free_test", "passed", "verdict")
    facts = {name: found[name] for name in names if name in found}
    assert facts == {name: row[name] for name in names if name in row}  # the list and the page agree
    return facts


@pytest.mark.parametrize("cut_off", [False, True])
def test_a_run_cut_off_is_not_the_same_as_a_finished_one(
    store: runs.RunStore, capsys: pytest.CaptureFixture[str], cut_off: bool
) -> None:
    _add(store, IDS[0], time_limit_reached=cut_off)
    assert _one(capsys) == dict(time_limit_reached=cut_off, gpu_hours=0.06, session_seconds=216.0, free_test=False)


@pytest.mark.parametrize("reached", [False, True])
def test_a_run_that_ended_unwatched_is_read_first(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reached: bool
) -> None:
    _add(store, IDS[0], state="PUSHED", exit_code=None, session_s=None, session_id=None, history=[])
    assert _one(capsys) == dict(time_limit_reached=None, gpu_hours=None, session_seconds=None, free_test=False)
    log = _event("session", session_id=7, gpus=[]), _event("done", **DONE, time_limit_reached=reached)
    monkeypatch.setattr(cli, "_connect", lambda _rep: Ended(*log))
    assert _one(capsys) == dict(time_limit_reached=reached, gpu_hours=0.0333, session_seconds=120.0, free_test=False)


def test_a_log_that_was_read_in_part_proves_nothing(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _add(store, IDS[0], state="RUNNING", exit_code=None, session_s=None, session_id=None, history=[])
    half = Ended(_event("session", session_id=7, gpus=[]), "[stdout] step 1\n", broken=True)
    monkeypatch.setattr(cli, "_connect", lambda _rep: half)
    facts = _one(capsys)
    assert store.find("1").state == "COMPLETE"  # this much is known
    assert facts == dict(time_limit_reached=None, gpu_hours=None, session_seconds=None, free_test=False)


def test_a_session_that_kaggle_ended_itself(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its log is whole but has no `done` event: the time is known, why it ended is not."""
    _add(store, IDS[0], state="RUNNING", exit_code=None, session_s=None, session_id=None, history=[])
    log = _event("session", session_id=7, gpus=[]), "[stdout] step 1\n"
    monkeypatch.setattr(cli, "_connect", lambda _rep: Ended(*log, state="ERROR"))
    assert _one(capsys) == dict(time_limit_reached=None, gpu_hours=0.0333, session_seconds=120.0, free_test=False)


def test_a_run_cancelled_in_the_queue_used_nothing(store: runs.RunStore, capsys: pytest.CaptureFixture[str]) -> None:
    _add(store, IDS[0], state="CANCEL_ACKNOWLEDGED", exit_code=None, session_s=None, session_id=None, log_read=True)
    assert _one(capsys) == dict(time_limit_reached=None, gpu_hours=0.0, session_seconds=None, free_test=False)


@pytest.mark.parametrize(
    ("fields", "log", "passed", "words"),
    [
        ({}, "", True, "finished on CPU"),
        ({"time_limit_reached": True}, "", True, "until the test's time limit stopped it"),
        ({"state": "ERROR", "exit_code": 1}, NO_CUDA, True, "first GPU-only step"),
        ({"state": "ERROR", "exit_code": 1}, "[stderr] KeyError: 'x'\n", False, "would also stop the GPU run"),
        ({"state": "RUNNING", "exit_code": None}, "", None, None),
        ({"state": "ERROR", "exit_code": None}, "", None, None),  # its log could not be read
        ({"state": "CANCEL_ACKNOWLEDGED", "exit_code": None, "log_read": True}, "", None, "cancelled"),
    ],
)
def test_a_free_test_says_so_and_how_it_went(
    store: runs.RunStore, capsys: pytest.CaptureFixture[str],
    fields: dict[str, Any], log: str, passed: bool | None, words: str | None,
) -> None:  # fmt: skip
    _add(store, IDS[0], log, gpu=False, smoke=True, **fields)
    facts = _one(capsys)
    assert facts["free_test"] is True and facts["gpu_hours"] == 0 and facts["passed"] is passed
    assert facts["verdict"] is None if words is None else words in facts["verdict"]


def test_the_result_at_the_end_of_a_run_has_the_same_fields(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(runs, "pull", lambda *_a, **_k: None)
    log = _event("session", session_id=7, gpus=[]), _event("done", **DONE, time_limit_reached=True)
    monkeypatch.setattr(cli, "_connect", lambda _rep: Ended(*log))
    _add(store, IDS[0], state="PUSHED", exit_code=None, session_s=None, session_id=None, history=[])
    (end,) = _answers(capsys, "attach")
    assert (end["state"], end["exit_code"], end["time_limit_reached"]) == ("COMPLETE", 0, True)
    assert (end["gpu_hours"], end["session_seconds"], end["free_test"]) == (0.0333, 120.0, False)
    assert end["gpu_quota_used"] == "0.03 h"  # as before
    (page,) = _answers(capsys, "runs", "1")
    assert {name: page[name] for name in ("time_limit_reached", "gpu_hours", "session_seconds")} == {
        name: end[name] for name in ("time_limit_reached", "gpu_hours", "session_seconds")
    }


def test_the_number_is_there_as_soon_as_the_run_is_sent(
    store: runs.RunStore, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    record = _add(store, IDS[0], quota_left_s=timedelta(hours=2).total_seconds())
    prepared: Any = SimpleNamespace(
        warnings=[], bundle=SimpleNamespace(sha256=""), program="train.py", args=[], config={},
        plan=SimpleNamespace(gpu=True, launch="python", nproc=1),
    )  # fmt: skip
    cli._show_start(JsonReporter(), store, prepared, record, Settings(), [], [])
    first = json.loads(capsys.readouterr().out.splitlines()[0])
    assert first == {"kind": "info", "message": "run 1: version 1 queued", "run": IDS[0], "number": 1}


@pytest.mark.parametrize("whole", [True, False])
def test_a_lent_gpu_has_its_time_but_no_hours(
    store: runs.RunStore, capsys: pytest.CaptureFixture[str], whole: bool
) -> None:
    history = [{"at": "2026-12-01T12:00:00+00:00", "what": "pushed", "accelerator": "NvidiaRtxPro6000"}]
    record = _add(store, IDS[0], history=history, exit_code=0 if whole else None)
    (page,) = _answers(capsys, "runs", "1")
    assert (page["accelerator"], page["gpu_hours"]) == ("NvidiaRtxPro6000", None)
    assert page["session_seconds"] == (216.0 if whole else None)  # of a log that was read in part it proves nothing
    cli._report_end(JsonReporter(), store, record, None)  # after the log was followed to its end
    end = json.loads(capsys.readouterr().out.splitlines()[0])
    assert (end["accelerator"], end["gpu_hours"], end["session_seconds"]) == ("NvidiaRtxPro6000", None, 216.0)
