"""How a run names its program (a script, a notebook or `-m module`) and what kgpu says when it cannot."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kgpu import cli
from kgpu.config import Settings
from kgpu.errors import UsageError
from kgpu.job import bootstrap
from kgpu.kaggle_client import Kaggle
from kgpu.packing import module_entry
from kgpu.runs import prepare


class _Login:
    username = "alice"
    save_fields = staticmethod(Kaggle.save_fields)


def test_a_module_runs_with_python_dash_m_and_torchrun_module() -> None:
    base = {"entry": "pkg/train.py", "module": "pkg.train", "args": ["--lr", "1"], "nproc": 2}
    assert bootstrap.child_command({**base, "launch": "python"})[1:] == ["-m", "pkg.train", "--lr", "1"]
    dist = bootstrap.child_command({**base, "launch": "torchrun"})
    assert dist[-5:] == ["--nproc-per-node=2", "--module", "pkg.train", "--lr", "1"]


def test_a_module_is_found_as_a_file_or_a_package_main() -> None:
    files = ["pkg/__init__.py", "pkg/train.py", "tool/__init__.py", "tool/__main__.py", "src/app/cli.py"]
    assert module_entry(files, "pkg.train") == "pkg/train.py"
    assert module_entry(files, "tool") == "tool/__main__.py"
    assert module_entry(files, "app.cli", paths=["src"]) == "src/app/cli.py"
    with pytest.raises(UsageError) as err:
        module_entry(files, "pkg.missing")
    assert "pkg/missing.py" in err.value.message and "pkg/missing/__main__.py" in err.value.message


def _parsed(argv: list[str]) -> Any:
    captured: dict[str, Any] = {}

    def fake_run(args: Any) -> int:
        captured["args"] = args
        return 0

    original = cli.cmd_run
    cli.cmd_run = fake_run  # type: ignore[assignment]
    try:
        code = cli.main(argv)
    finally:
        cli.cmd_run = original  # type: ignore[assignment]
    return code, captured.get("args")


def test_run_takes_a_script_or_a_module() -> None:
    code, args = _parsed(["run", "-m", "pkg.train", "--", "--lr", "1"])
    assert code == 0 and args.module == "pkg.train" and args.path is None and args.script_args == ["--lr", "1"]
    code, args = _parsed(["run", "train.py"])
    assert code == 0 and args.path == "train.py" and args.module is None


def test_run_needs_a_script_or_a_module() -> None:
    with pytest.raises(SystemExit) as exc:
        _parsed(["run"])
    assert exc.value.code == 2
    code, args = _parsed(["run", "train.py", "-m", "x"])  # after the script's name, -m is the script's own
    assert code == 0 and args.module is None and args.script_args == ["-m", "x"]


def test_the_run_records_its_module(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "train.py").write_text("print(1)\n")
    entry = tmp_path / "pkg" / "train.py"
    prepared = prepare(_Login(), tmp_path, entry, [], 0, Settings(), module="pkg.train")  # type: ignore[arg-type]
    assert prepared.config["module"] == "pkg.train" and prepared.config["entry"] == "pkg/train.py"
    assert prepared.program == "-m pkg.train"  # as `kgpu runs` lists it
    assert prepare(_Login(), tmp_path, entry, [], 0, Settings()).program == "pkg/train.py"  # type: ignore[arg-type]


def test_a_script_outside_the_project_says_what_to_do(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "elsewhere.py").write_text("print(1)\n")
    with pytest.raises(UsageError) as err:
        prepare(_Login(), tmp_path / "project", tmp_path / "elsewhere.py", [], 0, Settings())  # type: ignore[arg-type]
    assert err.value.hint and "cd" in err.value.hint


def test_doctor_says_how_runs_will_be_shown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    quota = SimpleNamespace(remaining=SimpleNamespace(total_seconds=lambda: 3600.0),
                            allowed=SimpleNamespace(total_seconds=lambda: 108000.0))  # fmt: skip
    monkeypatch.setattr(cli, "_connect", lambda rep: SimpleNamespace(username="alice", quota=lambda: quota))
    assert cli.main(["doctor", "--plain"]) == 0
    assert "- plain lines" in capsys.readouterr().out  # pytest's stdout is not a terminal


def test_version_is_the_sweep_release() -> None:
    from kgpu import __version__

    assert __version__ == "0.10.0"
