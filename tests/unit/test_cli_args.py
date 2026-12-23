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


def _said(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    return " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize(
    ("argv", "words"),
    [
        (["rnu", "train.py"], "Did you mean `kgpu run`?"),
        (["zzz"], 'there is no command "zzz". `kgpu` shows the commands.'),
        (["train.py"], "kgpu run train.py"),
        (["train.py", "--epochs", "1"], "kgpu run train.py -- --epochs 1"),
        (["train.py", "--time", "2h", "--", "--lr", "1"], "kgpu run train.py --time 2h -- --lr 1"),
        (["run"], "which script? For example: kgpu run train.py"),
        (["try"], "kgpu try train.py"),
        (["run", "train.py", "-m", "pkg"], "not both"),
        (["run", "train.py", "--epochs", "1"], "after two dashes: kgpu run train.py -- --epochs 1"),
        (["run", "train.py", "--name", "a b", "--", "--x"], 'kgpu run train.py -- --name "a b" --x'),
        (["run", "--epochs", "1", "train.py"], "If it belongs to your script, put it after two dashes"),
        (["run", "train.py", "--tme", "2h"], "Did you mean --time?"),
        (["run", "train.py", "--t", "5"], "--t is not an option of kgpu"),  # never taken for --time
        (["runs", "--al"], "Did you mean --all?"),
        (["logs", "1", "2"], '"2" is one too many'),
        (["run", "train.py", "--gpus", "7"], "invalid choice"),
        (["--json", "runs"], "the command comes first"),
    ],
)
def test_a_mistake_gets_a_way_out(argv: list[str], words: str, capsys: pytest.CaptureFixture[str]) -> None:
    said = _said(argv, capsys)
    assert words in said and "usage:" not in said


@pytest.mark.parametrize(
    "argv", [[], ["--help"], ["help"], ["-h"], ["--version"], ["help", "sweep"], ["try", "--help"]]
)
def test_asking_for_help_is_no_mistake(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    out = capsys.readouterr()
    assert not stopped.value.code and out.out and not out.err


def test_help_names_every_command_and_nothing_that_is_gone(capsys: pytest.CaptureFixture[str]) -> None:
    from kgpu import parser

    commands = set(parser._subparsers(parser.build()))
    assert commands - {"status"} == set(parser.ABOUT)
    assert all(hasattr(cli, f"cmd_{name}") for name in commands)
    for lines in (parser.start(), parser.overview()):
        text = "\n".join("".join(part for part, _style in line) for line in lines)
        assert all(name in text.split() for name in parser.ABOUT) and "status" not in text
        assert max(map(len, text.splitlines())) <= 80
    for command in commands:
        with pytest.raises(SystemExit):
            cli.main([command, "--help"])
        text = capsys.readouterr().out
        assert "--smoke" not in text and "--parallel" not in text


def test_try_is_a_short_run_without_a_gpu(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The same command as the real run, with one word changed, has to work."""
    seen: list[object] = []
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.append(args) or 0)
    words = [
        "train.py",
        "--launch",
        "torchrun",
        "--gpus",
        "2",
        "--chain",
        "3",
        "--detach",
        "--plain",
        "--",
        "--lr",
        "1",
    ]
    assert cli.main(["try", *words]) == 0
    args = seen[0]
    assert (args.smoke, args.gpus, args.chain, args.detach, args.script_args) == (True, None, 1, False, ["--lr", "1"])  # type: ignore[attr-defined]
    assert "--gpus, --chain, --detach left out" in capsys.readouterr().err


def test_a_script_that_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "fit.py").write_text("")
    (tmp_path / "train.py").write_text("")
    (tmp_path / "kgpu.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    for name, meant in (("trian.py", "Did you mean train.py?"), ("fit.py", "Did you mean src/fit.py?")):
        assert cli.main(["run", name, "--plain"]) == 2
        assert meant in capsys.readouterr().err
    assert cli.main(["run", "train.py", "--parallel", "--lr 1", "--parallel", "--lr 2"]) == 2
    assert "kgpu sweep" in capsys.readouterr().err
