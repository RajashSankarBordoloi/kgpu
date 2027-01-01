"""`kgpu runs`: what the table and the page for one run say, and that they never say more than is known."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from kgpu import cli, overview, runs, style
from kgpu.config import Settings
from kgpu.errors import NetworkError

NOW = datetime.fromisoformat("2026-12-23T18:00:00+00:00").astimezone()
IDS = [f"202612{day:02d}-120000-aaaa" for day in range(1, 31)]


def _add(store: runs.RunStore, run_id: str, log: str = "", **fields: Any) -> runs.RunRecord:
    base: dict[str, Any] = dict(
        notebook="alice/nb", version=1, gpu=True, entry="train.py", args=[], launch="python", nproc=1,
        launch_reason="", time_limit_s=600, bundle_sha256="", bundle_files={"train.py": "a"}, state="COMPLETE",
        exit_code=0, session_s=216.0, session_id=5,
        history=[{"at": f"2026-12-{run_id[6:8]}T12:00:00+00:00", "what": "pushed"}, {"what": "done", "seconds": 200}],
    )  # fmt: skip
    record = runs.RunRecord(run_id=run_id, **{**base, **fields})
    store.save(record)
    if log:
        store.log_path(run_id).write_text(log, encoding="utf-8")
    return record


def _event(kind: str, **data: Any) -> str:
    return f"[stdout] KGPU {json.dumps({'v': 1, 'type': kind, 't': 1.0, **data})}\n"


METRICS = _event("metric", step=1, values={"lr": 0.1, "loss": 0.54321, "acc": 0.9})
CRASH = '[stderr] Traceback (most recent call last):\n[stderr]   File "/kaggle/working/train.py", line 3, in f\n'
CRASH += "[stderr]     x\n[stderr] KeyError: 'x'\n"


@pytest.fixture
def store(tmp_path: Path) -> runs.RunStore:
    (tmp_path / "kgpu.toml").write_text("")
    return runs.RunStore(tmp_path, Settings())


def _text(lines: list[style.Line]) -> str:
    return "\n".join("".join(text for text, _ in line) for line in lines)


@pytest.mark.parametrize(
    ("fields", "log", "mark", "words"),
    [
        ({}, METRICS, "ok", "last loss 0.5432"),  # not the learning rate, although it was logged first
        ({}, "", "ok", "done"),
        ({"state": "ERROR", "exit_code": 1}, CRASH, "bad", "KeyError"),
        ({"state": "ERROR", "exit_code": 1}, "", "bad", "exit code 1"),
        ({"state": "ERROR", "exit_code": 2}, "", "bad", "exit code 2"),  # what Python and most programs use for errors
        ({"state": "ERROR", "exit_code": 10}, "", "partly", "ended with exit code 10"),  # the script's own: no verdict
        ({"state": "ERROR", "exit_code": 10}, CRASH, "bad", "KeyError"),  # an error in the log says more
        ({"state": "ERROR", "exit_code": 120}, "", "bad", "exit code 120"),  # Python's own: its output was cut off
        ({"state": "ERROR", "exit_code": 127}, "", "bad", "exit code 127"),  # a shell's: there is no such command
        ({"state": "ERROR", "exit_code": 137}, "", "bad", "killed (often: out of memory)"),
        ({"state": "ERROR", "exit_code": 10, "time_limit_reached": True}, "", "partly", "stopped by the time limit"),
        ({"state": "ERROR", "exit_code": 10, "history": [{"what": "bootstrap_error"}]}, "", "bad", "could not start"),
        ({"state": "CANCEL_ACKNOWLEDGED", "exit_code": 10}, "", "neutral", "cancelled"),
        ({"smoke": True, "gpu": False, "state": "ERROR", "exit_code": 7}, "", "partly", "ended with exit code 7"),
        ({"state": "ERROR", "exit_code": -9}, "", "bad", "killed (often: out of memory)"),
        ({"state": "ERROR", "exit_code": 0}, "", "bad", "Kaggle could not finish it"),
        ({"state": "ERROR", "exit_code": -15, "time_limit_reached": True}, "", "partly", "stopped by the time limit"),
        ({"state": "CANCEL_ACKNOWLEDGED", "exit_code": None}, "", "neutral", "cancelled"),
        ({"state": "ERROR", "exit_code": 1, "no_gpu": {"action": "stop"}}, "", "bad", "Kaggle gave it no GPUs"),
        ({"state": "PUSHED", "exit_code": None, "session_id": None}, "", "live", "waiting for a machine"),
        ({"state": "RUNNING", "exit_code": None}, "", "live", "running"),
        ({"smoke": True, "gpu": False}, METRICS, "ok", "no errors"),
        ({"smoke": True, "gpu": False, "time_limit_reached": True}, METRICS, "ok", "no errors, not finished"),
        (
            {"smoke": True, "gpu": False, "state": "ERROR", "exit_code": -15, "deadline_signal_sent": True},
            "",
            "ok",
            "no errors, not finished",
        ),
        ({"smoke": True, "gpu": False, "state": "ERROR", "exit_code": 1}, CRASH, "bad", "KeyError"),
    ],
)
def test_outcomes(store: runs.RunStore, fields: dict[str, Any], log: str, mark: str, words: str) -> None:
    found = overview.outcome(_add(store, IDS[0], log, **fields), log)
    assert (found.mark, found.text) == (mark, words)


def test_a_sweep_counts_what_worked(store: runs.RunStore) -> None:
    log = _event("phase", name="run", experiments=["a", "b"])
    log += _event("start", experiment="a", cmd=["python", "train.py"]) + _event(
        "experiment_end", experiment="a", exit=0
    )
    log += _event("start", experiment="b", cmd=["python", "train.py"]) + _event(
        "experiment_end", experiment="b", exit=1
    )
    names = [{"name": n, "args": []} for n in "ab"]
    record = _add(store, IDS[0], log, launch="sweep", state="ERROR", exit_code=1, experiments=names)
    assert overview.outcome(record, log) == overview.Outcome("partly", "1 of 2 worked")
    assert overview.what(record) == "sweep of 2"


def test_costs_are_never_guessed(store: runs.RunStore) -> None:
    assert overview.cost(_add(store, IDS[0])) == "0.06"
    assert overview.cost(_add(store, IDS[1], session_s=None)) == "-"  # recorded before kgpu measured it
    assert overview.cost(_add(store, IDS[2], state="RUNNING")) == ""
    assert overview.cost(_add(store, IDS[3], gpu=False)) == "free"
    assert overview.cost(_add(store, IDS[4], gpu=False, smoke=True)) == "free test"


def test_the_table_fits_the_window_and_a_file_gets_everything(store: runs.RunStore) -> None:
    args = ["--learning-rate", "0.001", "--name", "a-very-long-experiment-name-that-does-not-fit-in-the-window"]
    _add(store, IDS[21], METRICS, args=args)
    _add(store, IDS[22], CRASH, state="ERROR", exit_code=1)
    narrow = _text(overview.table(store, store.all(), style.SYMBOLS, NOW, 80))
    assert max(map(len, narrow.splitlines())) < 80 and "last loss 0.5432" in narrow and "0.06" in narrow
    whole = _text(overview.table(store, store.all(), style.SYMBOLS, NOW, None))
    assert " ".join(args) in whole
    assert whole.splitlines()[1].startswith("2") and whole.splitlines()[2].startswith("1")  # newest first


def test_words_instead_of_symbols_where_the_terminal_has_none() -> None:
    assert style.symbols("utf-8") is style.SYMBOLS
    for encoding in ("cp1252", "cp437", "ascii", None, "nonsense"):
        assert style.symbols(encoding) is style.WORDS


def test_one_run_in_detail(store: runs.RunStore) -> None:
    _add(store, IDS[20])
    gpu = {"index": 0, "util": 50.0, "mem_used_mib": 2048.0, "temp_c": 70.0}
    log = _event("session", gpus=[{"index": 0, "mem_total_mib": 15360.0}]) + METRICS
    log += _event("sample", gpus=[gpu]) + _event("sample", gpus=[{**gpu, "util": 100.0, "temp_c": None}]) + CRASH
    typed, files = "kgpu run train.py --time 1h", {"train.py": "b"}
    record = _add(store, IDS[21], log, state="ERROR", exit_code=1, bundle_files=files)
    record.history[0]["command"] = typed
    text = _text(overview.details(store, record, style.SYMBOLS, NOW))
    for part in (
        "Run 2   ✗ KeyError",
        "kgpu run train.py --time 1h",
        "3 min, 0.06 GPU hours",
        "75% busy on average, at most 2.0 of 15 GB, up to 70 C",
        "KeyError: 'x'",
        "train.py, line 3",
        "train.py changed since run 1",
        "kgpu logs 2",
    ):
        assert part in text, part
    assert "Results" not in text  # nothing was downloaded
    narrow = _text(overview.details(store, record, style.SYMBOLS, NOW, 50)).splitlines()
    after_gpu = narrow[next(i for i, line in enumerate(narrow) if "busy on average" in line) + 1]
    assert max(map(len, narrow)) < 50 and after_gpu.startswith(" " * 12) and "70 C" in after_gpu  # below its own column


def test_ended_runs_are_shown_without_asking_kaggle(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for run_id in IDS[:25]:
        _add(store, run_id)
    monkeypatch.chdir(store.root)
    monkeypatch.setattr("kgpu.auth.load_credentials", lambda: pytest.fail("asked Kaggle"))
    assert cli.main(["runs", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "5 older runs: kgpu runs --all" in out and len(out.strip().splitlines()) == 1 + 20 + 2
    assert cli.main(["runs", "--all", "--plain"]) == 0
    assert "older" not in capsys.readouterr().out
    assert cli.main(["runs", "--json"]) == 0
    first = json.loads(capsys.readouterr().out.splitlines()[0])
    assert first == {
        "kind": "result", "run": IDS[0], "number": 1, "state": "COMPLETE", "exit": 0, "entry": "train.py", "version": 1,
            "time_limit_reached": False, "gpu_hours": 0.06, "session_seconds": 216.0, "free_test": False,
    }  # fmt: skip


def test_without_a_connection_the_table_still_comes(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def offline() -> None:
        raise NetworkError("Kaggle could not be reached.")

    _add(store, IDS[0], state="RUNNING", exit_code=None)
    monkeypatch.chdir(store.root)
    monkeypatch.setattr("kgpu.auth.load_credentials", offline)
    assert cli.main(["runs", "--plain"]) == 0
    out = capsys.readouterr()
    assert "running" in out.out and "showing what was known before" in out.err


def test_a_run_that_ended_meanwhile_is_brought_up_to_date(store: runs.RunStore) -> None:
    from kgpu.kaggle_client import LogLine

    class Kaggle:
        asked = 0

        def status(self, ref: Any, version: int) -> tuple[str, str]:
            return "COMPLETE", ""

        def stream_logs(self, ref: Any, version: int) -> Any:
            self.asked += 1
            done = _event("done", exit=0, seconds=60.0).removeprefix("[stdout] ")
            for i, text in enumerate([METRICS.removeprefix("[stdout] "), done]):
                yield LogLine(i, "stdout", text.strip(), 30.0 * (i + 1))

    record = _add(store, IDS[0], state="RUNNING", exit_code=None, session_s=None, history=[])
    kaggle = Kaggle()
    assert runs.bring_up_to_date(kaggle, store, [record]) == {}  # type: ignore[arg-type]
    after = store.find("1")
    assert (after.state, after.exit_code, after.session_s, after.log_read) == ("COMPLETE", 0, 60.0, True)
    assert overview.outcome(after, store.read_log(after.run_id)).text == "last loss 0.5432"
    runs.bring_up_to_date(kaggle, store, [after])  # type: ignore[arg-type]
    assert kaggle.asked == 1  # an ended log does not change


def test_the_command_is_kept_as_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.append(args.typed) or 0)
    cli.main(["run", "train.py", "--time", "1h", "--", "--name", "two words"])
    assert seen == ['kgpu run train.py --time 1h -- --name "two words"']


def test_the_gpus_are_judged_while_the_program_runs() -> None:
    def sample(util: float) -> str:
        return _event("sample", gpus=[{"index": 0, "util": util, "mem_used_mib": 1024.0, "temp_c": 50.0}])

    installing = [sample(0.0)] * 5
    log = "\n".join([*installing, _event("start", cmd=["python", "x.py"]), sample(90.0), sample(100.0)])
    assert "95% busy" in dict(overview.gpu_use(log))["GPU 0"]


def _waited(minutes: float) -> list[dict[str, Any]]:
    began = datetime.fromisoformat("2026-12-22T12:00:00+00:00") + timedelta(minutes=minutes)
    return [
        {"at": "2026-12-22T12:00:00+00:00", "what": "pushed"},
        {"at": began.isoformat(), "what": "session"},
        {"what": "done", "seconds": 200},
    ]


def test_a_waiting_run_says_for_how_long_and_what_was_usual(store: runs.RunStore) -> None:
    pushed = [{"at": "2026-12-23T17:26:00+00:00", "what": "pushed"}]
    waiting: dict[str, Any] = dict(state="QUEUED", exit_code=None, session_id=None, session_s=None, history=pushed)
    alone = _add(store, IDS[25], **waiting)
    assert "34 min so far, free" in _text(overview.details(store, alone, style.SYMBOLS, NOW))
    assert "waited" not in _text(overview.details(store, alone, style.SYMBOLS, NOW))  # nothing to compare with
    for i, minutes in enumerate((300, 20, 24, 59, 34, 107)):  # the newest five count
        _add(store, IDS[i], history=_waited(minutes))
    _add(store, IDS[10], gpu=False, history=_waited(0.1))  # a CPU machine comes at once: no help for a GPU run
    text = _text(overview.details(store, alone, style.SYMBOLS, NOW))
    assert "34 min so far, free; the last 5 GPU runs waited 20 min to 1 h 47 min" in text
    row = _text(overview.table(store, store.all(), style.SYMBOLS, NOW, 80)).splitlines()[1]
    assert "waiting for a machine  34 min" in row and len(row) < 80


def test_a_run_that_waited_long_says_so_afterwards(store: runs.RunStore) -> None:
    text = _text(overview.details(store, _add(store, IDS[0], history=_waited(34)), style.SYMBOLS, NOW))
    assert "Waited" in text and "34 min for a machine" in text
    assert "Waited" not in _text(overview.details(store, _add(store, IDS[1], history=_waited(0.2)), style.SYMBOLS, NOW))


def test_a_wait_is_never_guessed(store: runs.RunStore) -> None:
    """Running on Kaggle, but no command has read its log yet: when it started is not known here."""
    pushed = [{"at": "2026-12-23T17:26:00+00:00", "what": "pushed"}]
    running = _add(store, IDS[0], state="RUNNING", exit_code=None, session_id=None, history=pushed)
    cancelled = _add(store, IDS[1], state="CANCEL_ACKNOWLEDGED", exit_code=None, session_id=None, history=pushed)
    assert runs.waited_s(running, NOW) is None and runs.waited_s(cancelled, NOW) is None


PIP_FAILED = "RuntimeError: pip install of requirements.txt failed (see the log above)"


@pytest.mark.parametrize(
    ("message", "log", "said"),
    [
        (
            PIP_FAILED,
            "[stderr] ERROR: Could not find a version that satisfies the requirement mplib==0.1.1\n"
            "[stderr] ERROR: No matching distribution found for mplib==0.1.1\n",
            "pip install of requirements.txt failed: No matching distribution found for mplib==0.1.1",
        ),
        (
            PIP_FAILED,
            "[stderr]   ERROR: Failed building wheel for labmaze\n[stderr] error: failed-wheel-build-for-install\n",
            "pip install of requirements.txt failed: Failed building wheel for labmaze",
        ),
        (PIP_FAILED, "", "pip install of requirements.txt failed"),
        ("FileNotFoundError: code archive x not found", "", "FileNotFoundError: code archive x not found"),
    ],
)
@pytest.mark.parametrize("launch", ["python", "sweep"])
def test_why_a_run_could_not_start(store: runs.RunStore, message: str, log: str, said: str, launch: str) -> None:
    history = [{"at": "2026-12-22T12:00:00+00:00", "what": "pushed"}, {"what": "bootstrap_error", "message": message}]
    record = _add(store, IDS[21], log, state="ERROR", exit_code=1, history=history, launch=launch,
                  experiments=[{"name": "a"}] if launch == "sweep" else None)  # fmt: skip
    lines = _text(overview.details(store, record, style.SYMBOLS, NOW)).splitlines()
    assert [line.split(None, 1)[1] for line in lines if line.startswith("  Error")] == [said]


def test_kaggles_own_reason_for_a_failed_run_is_shown(store: runs.RunStore) -> None:
    record = _add(store, IDS[21], state="ERROR", exit_code=None, failure="Notebook exceeded its disk space")
    assert "Notebook exceeded its disk space" in _text(overview.details(store, record, style.SYMBOLS, NOW))
    fine = _add(store, IDS[22], METRICS)
    assert "Error" not in _text(overview.details(store, fine, style.SYMBOLS, NOW))
