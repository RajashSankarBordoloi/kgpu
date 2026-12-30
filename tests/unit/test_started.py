"""Python programs that the user's program starts and that fail: job/started.py inside real processes, how the job adds
up its notes, and what the client says. A free test once said "no errors" although all of them had crashed."""

import json
import os
import subprocess
import sys
import textwrap
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from test_overview import IDS, _add, _text

from kgpu import overview, runs, screens, style
from kgpu.config import Settings
from kgpu.job import bootstrap
from kgpu.protocol import EventType

# On Windows the python.exe of a virtual environment starts the real one as a second process; on Linux they are one.
PYTHON = getattr(sys, "_base_executable", sys.executable)
JOB = resources.files("kgpu").joinpath("job")
CHILD = """
    import os, sys, time
    how = sys.argv[1]
    if how == "raise": raise ValueError("bad\\n  shape")
    if how == "exit": sys.exit(3)
    if how == "die": os._exit(9)
    if how == "sleep": time.sleep(60)
    """


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Runs a script the way the job does. -> what the job reports about the programs it started."""
    monkeypatch.setattr(bootstrap, "USAGE_DIR", (tmp_path / "hooks").as_posix())
    monkeypatch.setattr(bootstrap, "RUNTIME_DIR", (tmp_path / "runtime").as_posix())
    monkeypatch.setattr(bootstrap, "WORK_DIR", tmp_path.as_posix())
    bootstrap.install_runtime(
        {f"job/{n}.py": (JOB / f"{n}.py").read_text(encoding="utf-8") for n in ("usage", "started")}
    )
    (tmp_path / "child.py").write_text(textwrap.dedent(CHILD), encoding="utf-8")

    def run(script: str, **config: Any) -> dict[str, Any] | None:
        (tmp_path / "train.py").write_text("import subprocess, sys\nP = sys.executable\n" + textwrap.dedent(script))
        config = {"run_id": "r", "started": True, **config}
        env = bootstrap.child_env(config, 4e9, 4e9 - 60)
        done = subprocess.run([PYTHON, "train.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        run.output = done.stdout + done.stderr  # type: ignore[attr-defined]
        return bootstrap.read_started(config)

    return run


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        ('subprocess.run([P, "child.py", "raise"], capture_output=True)', {"error": "ValueError: bad shape"}),
        ('subprocess.Popen([P, "child.py", "raise"], stderr=-3).communicate()', {"error": "ValueError: bad shape"}),
        ('subprocess.call([P, "child.py", "exit"])', {"exit": 3}),
        ('subprocess.run([P, "child.py", "die"])', {"exit": 9}),
        ('with subprocess.Popen([P, "child.py", "exit"]): pass', {"exit": 3}),
        # caught by the script: kgpu cannot know that this was expected, so it is reported too
        (
            'try: subprocess.check_call([P, "child.py", "exit"])\nexcept subprocess.CalledProcessError: pass',
            {"exit": 3},
        ),
    ],
)
def test_a_started_program_that_fails_is_seen(job: Any, start: str, expected: dict[str, Any]) -> None:
    found = job(start)
    assert found == {"count": 1, "failed": 1, "errors": [{"program": "child.py", **expected, "times": 1}]}
    assert "kgpu" not in job.output.lower()


@pytest.mark.parametrize(
    "start",
    [
        'subprocess.run([P, "child.py", "fine"])',
        "print('starts nothing')",
        'subprocess.run([P, "-c", "import not_there"], capture_output=True)',  # a library trying something
        'subprocess.run(["git", "no-such-command"], capture_output=True)',  # not Python: 1 can mean "no difference"
        'p = subprocess.Popen([P, "child.py", "sleep"]); p.kill(); p.wait()',  # the script stopped it itself
        'p = subprocess.Popen([P, "child.py", "sleep"]); p.terminate(); p.wait()',
        'try: subprocess.run([P, "child.py", "sleep"], timeout=1)\nexcept subprocess.TimeoutExpired: pass',
    ],
)
def test_nothing_is_said_without_a_failure(job: Any, start: str) -> None:
    assert job(start) is None


def test_a_crash_before_the_script_stops_it_counts(job: Any) -> None:
    found = job('import time\np = subprocess.Popen([P, "child.py", "exit"])\ntime.sleep(2)\np.kill()\np.wait()')
    assert found["errors"] == [{"program": "child.py", "exit": 3, "times": 1}]


def test_equal_failures_are_counted_together_and_modules_have_their_name(job: Any) -> None:
    found = job("""
        for how in ("raise", "raise", "fine"):
            subprocess.run([P, "child.py", how], stderr=-3)
        subprocess.run([P, "-m", "json.tool", "not-there.json"], capture_output=True)
        """)
    assert (found["count"], found["failed"]) == (4, 3)
    assert found["errors"][0] == {"program": "child.py", "error": "ValueError: bad shape", "times": 2}
    assert found["errors"][1]["program"] == "json.tool"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows can lose simultaneous notes; kgpu jobs run on Linux")
def test_programs_that_fail_at_the_same_moment_are_all_counted(job: Any) -> None:
    (Path(bootstrap.WORK_DIR) / "together.py").write_text(
        "import sys, time\ntime.sleep(max(0, float(sys.argv[1]) - time.time()))\nraise ValueError('bad')\n"
    )
    found = job("""
        import time
        at = str(time.time() + 2)
        started = [subprocess.Popen([P, "together.py", at], stderr=-3) for _ in range(12)]
        [p.wait() for p in started]
        """)
    assert found == {
        "count": 12,
        "failed": 12,
        "errors": [{"program": "together.py", "error": "ValueError: bad", "times": 12}],
    }


def test_the_programs_own_output_and_result_are_the_same(job: Any) -> None:
    script = """
        done = subprocess.run([P, "child.py", "raise"], capture_output=True, text=True)
        print(done.returncode, done.stderr.strip().splitlines()[0], done.stderr.strip().splitlines()[-1])
        print(isinstance(done, subprocess.CompletedProcess), subprocess.Popen.wait.__name__)
        """
    job(script)
    watched = job.output
    job(script, started=False)
    assert watched == job.output and "Traceback" in watched


def test_notes_that_cannot_be_written_do_not_stop_the_program(job: Any) -> None:
    script = """
        import os, shutil
        shutil.rmtree(os.path.dirname(os.environ["KGPU_STARTED"]))
        subprocess.run([P, "child.py", "raise"], capture_output=True)
        print("trained")
        """
    assert job(script) is None and job.output == "trained\n"


# -- the job's side ----------------------------------------------------------------------------------------------------


def _notes(folder: Path, *notes: dict[str, Any], name: str = "program") -> None:
    folder.joinpath("started").mkdir(exist_ok=True)
    text = "".join(json.dumps({"t": 100.0, **n}) + "\n" for n in notes)
    folder.joinpath("started", f"{name}.jsonl").write_text(text + "{half a li", encoding="utf-8")


def _program(pid: int, ppid: int, name: str = "a.py") -> dict[str, Any]:
    return {"pid": pid, "ppid": ppid, "program": name}


def test_the_users_own_program_is_not_one_it_started(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", tmp_path.as_posix())
    _notes(tmp_path, _program(1, os.getpid()), _program(2, 1), {"pid": 1, "error": "E"}, {"pid": 2, "exit": 1})
    found = bootstrap.read_started({"started": True, "launch": "python"})
    assert found is not None and (found["count"], found["failed"]) == (1, 1)
    # torchrun: the job starts torchrun, which starts the program on each GPU
    assert bootstrap.read_started({"started": True, "launch": "torchrun"}) is None
    assert bootstrap.read_started({"launch": "python"}) is None


def test_what_the_time_limit_stopped_has_not_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", tmp_path.as_posix())
    late = {"pid": 3, "error": "RuntimeError: worker is gone", "t": 201.0}
    _notes(tmp_path, *(_program(n, 9) for n in (1, 2, 3)), {"pid": 1, "exit": -15}, {"pid": 2, "exit": -9}, late)
    found = bootstrap.read_started({"started": True}, until=200.0)
    assert found is not None and found["errors"] == [{"program": "a.py", "exit": -9, "times": 1}]  # memory was full


def test_a_process_number_used_again_is_another_program(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", tmp_path.as_posix())
    _notes(
        tmp_path, _program(5, 9), {"pid": 5, "exit": 1}, _program(5, 9, "/kaggle/working/x/b.py"), {"pid": 7, "exit": 1}
    )
    found = bootstrap.read_started({"started": True})
    assert found is not None and (found["count"], found["failed"]) == (2, 1)
    assert (
        bootstrap._short_path("/kaggle/working/x/b.py") == "x/b.py" and bootstrap._short_path("/usr/bin/pip") == "pip"
    )


def test_a_sweep_says_whose_program_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", tmp_path.as_posix())
    _notes(tmp_path, _program(1, 9), {"pid": 1, "exit": 2}, name="lr-1")
    config = {"started": True, "launch": "sweep", "sweep": {"experiments": [{"name": "lr-1"}, {"name": "lr-2"}]}}
    found = bootstrap.read_started(config)
    assert found is not None and found["errors"] == [{"program": "a.py", "exit": 2, "experiment": "lr-1", "times": 1}]


# -- the client's side -------------------------------------------------------------------------------------------------

BAD_SHAPE = {"program": "dot.py", "error": "ValueError: bad shape", "times": 2}


@pytest.fixture
def store(tmp_path: Path) -> runs.RunStore:
    return runs.RunStore(tmp_path, Settings())


def _record(store: runs.RunStore, failed: int = 2, errors: Any = (BAD_SHAPE,), log: str = "", **fields: Any) -> Any:
    done = {"what": "done", "seconds": 130, "started": {"count": 4, "failed": failed, "errors": list(errors)}}
    return _add(store, IDS[0], log, history=[{"at": "2026-12-20T12:00:00+00:00", "what": "pushed"}, done], **fields)


def _end(store: runs.RunStore, record: Any) -> str:
    return _text(screens.end(store, record, style.SYMBOLS, 80))


def test_a_free_test_does_not_say_no_errors(store: runs.RunStore) -> None:
    record = _record(store, smoke=True, gpu=False)
    text = _end(store, record)
    assert "! Run 1 finished in 2 min 10 s, but 2 of the 4 Python programs it started failed" in text
    assert "\n  dot.py: ValueError: bad shape (2 times)\n" in text and "no errors" not in text
    assert "find out why before a run with a GPU" in text and "has no GPU" not in text
    assert overview.outcome(record, "") == overview.Outcome("partly", "2 programs failed")


def test_a_missing_gpu_is_expected_in_a_free_test(store: runs.RunStore) -> None:
    no_gpu = "RuntimeError: Cannot access accelerator device when none is available."
    text = _end(store, _record(store, 4, [{"program": "a.py", "error": no_gpu, "times": 4}], smoke=True, gpu=False))
    assert "but all 4 Python programs it started failed" in text
    assert "an error about a missing GPU is expected here" in text


def test_the_screen_of_a_free_test_agrees_with_its_exit_code(store: runs.RunStore) -> None:
    """`kgpu try` passes a script that stops at its first GPU-only step."""
    text = (
        "[stderr] Traceback (most recent call last):\n[stderr] AssertionError: Torch not compiled with CUDA enabled\n"
    )
    record = _record(store, smoke=True, gpu=False, state="ERROR", exit_code=1, log=text)
    assert runs.smoke_verdict(record, text)[0]
    assert overview.outcome(record, text).mark == "partly" and "✗" not in _end(store, record)


def test_a_free_test_that_its_time_limit_stopped_tells_both(store: runs.RunStore) -> None:
    said = _end(store, _record(store, smoke=True, gpu=False, time_limit_reached=True))
    assert "reached its time limit" in said and "dot.py: Val" in said and "before a run with a GPU" in said


def test_a_real_run_keeps_its_values(store: runs.RunStore) -> None:
    from test_overview import METRICS

    text = _end(store, _record(store, 1, [{"program": "dot.py", "exit": -9}], log=METRICS))
    assert "but 1 of the 4 Python programs it started failed" in text and "loss 0.5432" in text
    assert "dot.py: " + overview.SIGNALS[-9] in text and "check that the results are complete" in text


def test_a_failed_run_shows_them_when_its_log_has_no_error(store: runs.RunStore) -> None:
    from test_overview import CRASH

    silent = _end(store, _record(store, state="ERROR", exit_code=2))
    assert "✗ Run 1 failed" in silent and "2 of the 4 Python programs it started failed:\n  dot.py: Value" in silent
    explained = _end(store, _record(store, state="ERROR", exit_code=1, log=CRASH))
    assert "KeyError" in explained and "dot.py" not in explained


def test_the_time_limit_and_the_failures_are_both_told(store: runs.RunStore) -> None:
    text = _end(store, _record(store, time_limit_reached=True, time_limit_s=3000))
    assert "reached its time limit" in text and "Its limit is 50 min" in text and "dot.py: ValueError" in text


def test_the_page_of_a_run_and_json_have_them(store: runs.RunStore) -> None:
    from datetime import UTC, datetime

    from kgpu import cli

    record = _record(store, 7, [BAD_SHAPE, {"program": "a.py", "exit": 1, "experiment": "lr-1"}])
    page = _text(overview.details(store, record, style.SYMBOLS, datetime.now(UTC)))
    assert "Programs" in page and "lr-1: a.py: ended with exit code 1" in page and "and 4 more" in page
    assert cli._status(store, record)["started_programs"]["failed"] == 7
    assert "started_programs" not in cli._status(store, _add(store, IDS[1]))


def test_the_event_reaches_the_record(store: runs.RunStore) -> None:
    from kgpu.events import Event

    record = _add(store, IDS[2], history=[])
    data = {"exit": 0, "seconds": 5, "started": {"count": 1, "failed": 1, "errors": [{"program": "a.py", "exit": 1}]}}
    runs._apply_event(record, Event(EventType.DONE, data))
    assert overview.started_programs(record).text == "the Python program it started failed"
    assert overview.started_programs(record).errors == ("a.py: ended with exit code 1",)
