import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kgpu import cli, runs
from kgpu.config import Settings

SWEEP_TOML = """script = "train.py"

[[experiment]]
name = "lr-1e-3"
args = ["--lr", "1e-3"]

[[experiment]]
name = "lr-3e-4"
args = ["--lr", "3e-4"]
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    (tmp_path / "sweep.toml").write_text(SWEEP_TOML, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: SimpleNamespace(username="alice"))
    monkeypatch.setattr(runs, "check_quota", lambda *a, **k: None)
    monkeypatch.setattr(runs, "stage", lambda kaggle, prepared, settings, info, on_bytes=None: prepared)
    return tmp_path


def _saved(store: runs.RunStore, run_id: str, **more: Any) -> runs.RunRecord:
    fields: dict[str, Any] = {
        "run_id": run_id, "notebook": "alice/kgpu-x", "version": 7, "entry": "train.py", "args": [], "gpu": True,
        "launch": "sweep", "nproc": 2, "launch_reason": "", "time_limit_s": 3600, "bundle_sha256": "",
        "bundle_files": {},
    }  # fmt: skip
    record = runs.RunRecord(**{**fields, **more})
    store.save(record)
    return record


def _fake_submit(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    submitted: list[Any] = []

    def submit(kaggle: Any, store: Any, prepared: Any, settings: Any, parent: Any = None) -> SimpleNamespace:
        submitted.append(prepared)
        return _saved(store, "20261221-000000-aaaa")

    monkeypatch.setattr(runs, "submit", submit)
    return submitted


def _fake_follow(monkeypatch: pytest.MonkeyPatch, code: int, dest: Path | None) -> list[Any]:
    followed: list[Any] = []

    def follow(kaggle: Any, store: Any, record: Any, rep: Any, root: Any, settings: Any) -> tuple[int, Path | None]:
        followed.append(record)
        return code, dest

    monkeypatch.setattr(cli, "_follow_to_end", follow)
    return followed


def test_sweep_submits_one_session_and_follows_it(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    submitted = _fake_submit(monkeypatch)
    followed = _fake_follow(monkeypatch, 0, None)
    assert cli.main(["sweep", "--plain"]) == 0
    assert len(submitted) == 1 and len(followed) == 1
    assert submitted[0].plan.launch == "sweep" and submitted[0].plan.gpu is True


def test_detach_starts_one_session_and_does_not_follow(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    submitted = _fake_submit(monkeypatch)
    followed = _fake_follow(monkeypatch, 0, None)
    assert cli.main(["sweep", "--detach", "--plain"]) == 0
    assert len(submitted) == 1 and followed == []
    out = capsys.readouterr().out
    assert "Run 1 stays in Kaggle's queue" in out and "kgpu attach 1" in out


def test_gpus_zero_runs_both_experiments_on_cpu(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    submitted = _fake_submit(monkeypatch)
    _fake_follow(monkeypatch, 0, None)
    assert cli.main(["sweep", "--gpus", "0", "--plain"]) == 0
    assert submitted[0].plan.gpu is False


def test_missing_sweep_file_is_a_usage_error(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "sweep.toml").unlink()
    _fake_submit(monkeypatch)
    assert cli.main(["sweep", "--plain"]) != 0
    assert "sweep.toml not found" in capsys.readouterr().err


SWEEP_LOG = "".join(
    "[stdout] KGPU " + json.dumps({"v": 1, "t": 1.0, **event}, separators=(",", ":")) + "\n"
    for event in (
        {"type": "phase", "name": "run", "experiments": ["lr-1e-3", "lr-3e-4"]},
        {"type": "start", "cmd": ["python", "train.py", "--lr", "1e-3"], "experiment": "lr-1e-3", "gpu": 0},
        {"type": "start", "cmd": ["python", "train.py", "--lr", "3e-4"], "experiment": "lr-3e-4", "gpu": 1},
        {"type": "metric", "step": 5, "values": {"loss": 0.25}, "experiment": "lr-1e-3"},
        {"type": "experiment_end", "experiment": "lr-1e-3", "exit": 0, "seconds": 61, "waiting": 0},
        {"type": "experiment_end", "experiment": "lr-3e-4", "exit": 3, "seconds": 2, "waiting": 0},
        {"type": "done", "exit": 1, "seconds": 70},
    )
)


def _logged_follow(monkeypatch: pytest.MonkeyPatch, code: int, dest: Path) -> None:
    def follow(kaggle: Any, store: Any, record: Any, rep: Any, root: Any, settings: Any) -> tuple[int, Path]:
        store.log_path(record.run_id).write_text(SWEEP_LOG, encoding="utf-8")
        record.outputs_dir = str(dest)
        store.save(record)
        return code, dest

    monkeypatch.setattr(cli, "_follow_to_end", follow)


def test_each_experiments_result_is_printed(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = project / "out"
    dest.mkdir()
    _fake_submit(monkeypatch)
    _logged_follow(monkeypatch, 1, dest)
    assert cli.main(["sweep", "--plain"]) == 1
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "! Run 1 finished: 1 of 2 experiments worked" in lines and "experiment loss time" in lines
    assert "✓ lr-1e-3 0.25 1 min" in lines and "✗ lr-3e-4 - 2 s exit 3" in lines
    assert (dest / "results.csv").read_text(encoding="utf-8").splitlines()[1] == "lr-1e-3,0.25,1 min,done,--lr 1e-3"


def test_a_sweep_queued_again_without_its_gpus_is_followed(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_submit(monkeypatch)
    seen: list[str] = []

    def follow(kaggle: Any, store: Any, record: Any, rep: Any, root: Any, settings: Any) -> tuple[int, None]:
        seen.append(record.run_id)
        if len(seen) == 1:
            _saved(store, "20261221-000100-bbbb", gpu_attempt=2, gpu_retries=2)
            record.successor, record.handoff = "20261221-000100-bbbb", {"retry": True, "ok": True}
            return 1, None
        store.log_path(record.run_id).write_text(SWEEP_LOG, encoding="utf-8")
        return 1, None

    monkeypatch.setattr(cli, "_follow_to_end", follow)
    assert cli.main(["sweep", "--plain"]) == 1
    assert seen == ["20261221-000000-aaaa", "20261221-000100-bbbb"]
    assert "lr-1e-3" in capsys.readouterr().out


def test_compare_shows_the_newest_sweep_without_kaggle(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_connect", lambda rep: pytest.fail("compare needed Kaggle for a finished run"))
    store = runs.RunStore(project, Settings())
    _saved(store, "20261221-000000-aaaa", state="ERROR")
    store.log_path("20261221-000000-aaaa").write_text(SWEEP_LOG, encoding="utf-8")
    _saved(store, "20261222-000000-cccc", state="COMPLETE", launch="python")  # newer, but no sweep
    with (project / "sweep.toml").open("a", encoding="utf-8") as fh:
        fh.write('\n[result]\nname = "loss"\nbest = "min"\n')
    assert cli.main(["compare", "--plain"]) == 0
    assert "best loss" in capsys.readouterr().out
    assert cli.main(["compare", "--json"]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (result,) = [r for r in records if r["kind"] == "result"]
    assert result["results"][0]["experiment"] == "lr-1e-3" and result["results"][0]["best loss"] == "0.25"


def test_compare_without_a_sweep_says_what_to_do(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["compare", "--plain"]) == 2
    assert "kgpu compare <run> <run>" in capsys.readouterr().err


def test_chain_is_not_a_sweep_option(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["sweep", "--chain", "2"])


BF16_LINE = 'dtype = "bfloat16"\n'


def test_gpu_sweep_warns_about_slow_code_once(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "train.py").write_text(BF16_LINE, encoding="utf-8")
    _fake_submit(monkeypatch)
    assert cli.main(["sweep", "--detach"]) == 0
    out = capsys.readouterr()
    text = out.out + out.err
    assert text.count("train.py:1: bfloat16 is emulated on T4") == 1
    assert "lint = false in kgpu.toml turns these checks off" in text


def test_cpu_sweep_does_not_warn_about_gpu_speed(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "train.py").write_text(BF16_LINE, encoding="utf-8")
    _fake_submit(monkeypatch)
    assert cli.main(["sweep", "--gpus", "0", "--detach"]) == 0
    out = capsys.readouterr()
    assert "bfloat16" not in out.out + out.err


def test_lint_false_hides_the_sweep_warnings(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "train.py").write_text(BF16_LINE, encoding="utf-8")
    (project / "kgpu.toml").write_text("lint = false\n", encoding="utf-8")
    _fake_submit(monkeypatch)
    assert cli.main(["sweep", "--detach"]) == 0
    out = capsys.readouterr()
    assert "bfloat16" not in out.out + out.err


@pytest.mark.parametrize("command", [["sweep"], ["run", "train.py"]])
def test_slow_code_warnings_are_about_the_script_and_grouped(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    (project / "train.py").write_text("import helpers\n" + BF16_LINE * 3, encoding="utf-8")
    (project / "helpers.py").write_text(BF16_LINE, encoding="utf-8")
    (project / "unrelated.py").write_text(BF16_LINE * 50, encoding="utf-8")
    _fake_submit(monkeypatch)
    assert cli.main([*command, "--detach", "--plain"]) == 0
    out = capsys.readouterr()
    text = out.out + out.err
    assert text.count("bfloat16 is emulated") == 1
    assert "train.py:2: bfloat16 is emulated" in text and "and 3 more places" in text
    assert "unrelated.py" not in text


@pytest.mark.parametrize(
    ("options", "launch", "gpu"),
    [
        (["--launch", "torchrun"], "torchrun", True),
        ([], "python", True),
        (["--launch", "torchrun", "--smoke"], "python", False),  # the CPU check of the same command
    ],
)
def test_run_passes_the_chosen_launch_to_the_job(
    project: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], launch: str, gpu: bool
) -> None:
    submitted = _fake_submit(monkeypatch)
    _fake_follow(monkeypatch, cli.EXIT_DETACHED, None)
    cli.main(["run", "train.py", "--plain", *options, *([] if "--smoke" in options else ["--detach"])])
    assert (submitted[0].config["launch"], submitted[0].plan.gpu) == (launch, gpu)


@pytest.mark.parametrize(
    ("command", "warned"),
    [
        (["run", "train.py", "--gpus", "0"], "data/a.csv"),  # a free CPU session would fail as well
        (["run", "train.py", "--", "--weights", "w.pt"], "data/a.csv and 1 more file"),
        (["run", "train.py", "--parallel", "--weights w.pt", "--parallel", "--lr 1"], "data/a.csv and 1 more file"),
        (["sweep"], "data/a.csv"),
    ],
)
def test_git_ignored_files_the_script_uses_are_pointed_out(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: list[str], warned: str
) -> None:
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / ".gitignore").write_text("data/\n*.pt\n", encoding="utf-8")
    (project / "data").mkdir()
    (project / "data" / "a.csv").write_text("1", encoding="utf-8")
    (project / "w.pt").write_text("1", encoding="utf-8")
    (project / "train.py").write_text("open('data/a.csv')\n", encoding="utf-8")
    _fake_submit(monkeypatch)
    at = command.index("--") if "--" in command else len(command)
    assert cli.main([*command[:at], "--detach", "--plain", *command[at:]]) == 0
    out = capsys.readouterr()
    assert f"{warned} (0.0 KB)" in out.out + out.err

    (project / "kgpu.toml").write_text("lint = false\n", encoding="utf-8")
    assert cli.main([*command[:at], "--detach", "--plain", *command[at:]]) == 0
    out = capsys.readouterr()
    assert "does not send" not in out.out + out.err


def test_attach_ends_a_sweep_with_its_table(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = project / "out"
    dest.mkdir()
    _saved(runs.RunStore(project, Settings()), "20261221-000000-aaaa", state="RUNNING")
    monkeypatch.setattr(runs, "latest_link", lambda kaggle, store, record: record)
    _logged_follow(monkeypatch, 1, dest)
    assert cli.main(["attach", "--plain"]) == 1
    captured = capsys.readouterr()
    assert "lr-1e-3" in captured.out and "exit 3" in captured.out
    assert "kgpu sweep --rest" in captured.out and (dest / "results.csv").is_file()
