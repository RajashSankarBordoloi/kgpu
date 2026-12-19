from pathlib import Path

import pytest

from kgpu import cli


def parse(argv: list[str]) -> tuple[object, list[str]]:
    captured: dict[str, object] = {}

    def fake_run(args: object) -> int:
        captured["args"] = args
        return 0

    original = cli.cmd_run
    cli.cmd_run = fake_run  # type: ignore[assignment]
    try:
        assert cli.main(argv) == 0
    finally:
        cli.cmd_run = original  # type: ignore[assignment]
    args = captured["args"]
    return args, args.script_args  # type: ignore[attr-defined]


def test_kgpu_options_after_script_path_are_kgpu_options() -> None:
    # A live run caught this: argparse REMAINDER sent --gpus/--time to the user's script.
    args, script_args = parse(["run", "train.py", "--gpus", "0", "--time", "10m", "--", "--epochs", "2"])
    assert args.gpus == 0 and args.time == "10m"  # type: ignore[attr-defined]
    assert script_args == ["--epochs", "2"]


def test_script_args_keep_their_own_double_dash() -> None:
    _, script_args = parse(["run", "train.py", "--", "--a", "--", "b"])
    assert script_args == ["--a", "--", "b"]


def test_double_dash_only_for_run() -> None:
    with pytest.raises(SystemExit):
        cli.main(["runs", "--", "x"])


@pytest.mark.parametrize("command", [["run", "train.py"], ["shell"]])
def test_run_and_shell_refuse_the_home_folder_before_logging_in(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.chdir(tmp_path)

    def no_login(rep: object) -> object:
        raise AssertionError("connected to Kaggle before checking the folder")

    monkeypatch.setattr(cli, "_connect", no_login)
    assert cli.main([*command, "--plain"]) == 2
    assert "home folder" in capsys.readouterr().err
