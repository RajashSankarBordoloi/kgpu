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
        (["rnu", "train.py"], "Did you mean `kgpu run`:"),
        (["zzz"], 'there is no command "zzz". `kgpu` shows the commands.'),
        (["cancel", "3"], "Did you mean `kgpu stop`"),
        (["history"], "Did you mean `kgpu runs`"),
        (["train.py"], "kgpu run train.py"),
        (["train.py", "--epochs", "1"], "kgpu run train.py --epochs 1"),
        (["run"], "which script? For example: kgpu run train.py"),
        (["try"], "kgpu try train.py"),
        (["run", "-m"], "expected one argument"),
        (["run", "--epochs", "1", "train.py"], "go after its name: kgpu run train.py --epochs ..."),
        (["run", "--tme", "2h", "train.py"], "Did you mean --time?"),
        (["run", "python", "train.py", "--lr", "1"], "leave out python: kgpu chooses how to start your script."),
        (["run", "torchrun", "--nproc", "2", "train.py", "--lr", "1"], "kgpu run train.py --lr 1"),
        (["run", "train.py", "--pull", "a.pt", "b.pt"], "Repeat it: --pull a.pt --pull b.pt"),
        (["logs", "-f"], "kgpu attach"),
        (["runs", "1", "2"], "kgpu compare 1 2"),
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


@pytest.mark.parametrize(
    ("words", "ours", "theirs"),
    [
        ("train.py --epochs 1", "train.py", "--epochs 1"),
        ("train.py --epochs 1 --time 2h --lr 3e-4", "train.py --time 2h", "--epochs 1 --lr 3e-4"),
        ("--time 2h train.py --epochs 1", "--time 2h train.py", "--epochs 1"),
        ("-m pkg.train --epochs 1 -m x", "-m pkg.train", "--epochs 1 -m x"),
        ("train.py a.py --d=f16 lr=0.1 -b 32 --gpus 0", "train.py --gpus 0", "a.py --d=f16 lr=0.1 -b 32"),
        ("train.py --n -1 --detach", "train.py --detach", "--n -1"),
        ("train.py --time=2h -- --time 5 -- x", "train.py --time=2h", "--time 5 -- x"),
        ("--data ./d train.py --data ./e", "--data ./d train.py --data ./e", ""),
    ],
)
def test_whose_word_it_is(words: str, ours: str, theirs: str) -> None:
    from kgpu import parser

    sp = parser._subparsers(parser.build())["run"]
    mine, script, _doubtful, _taken = parser.split("run", words.split(), sp)
    assert (" ".join(mine), " ".join(script)) == (ours, theirs)


@pytest.mark.parametrize(
    ("a", "b", "slip"),
    [("--tme", "--time", True), ("--tiem", "--time", True), ("--gpu", "--gpus", True), ("--dime", "--time", True),
     ("--time", "--time", False), ("--dataset", "--data", False), ("--epochs", "--exclude", False),
     ("--miet", "--time", False)],
)  # fmt: skip
def test_one_slip_of_the_finger(a: str, b: str, slip: bool) -> None:
    from kgpu.parser import one_slip

    assert one_slip(a, b) is slip and one_slip(b, a) is slip


class _Stop(Exception):
    pass


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, *words: str) -> tuple[int, list[str] | None]:
    """`kgpu run` up to the moment it would send the project. -> (exit code, the script's arguments)"""
    from kgpu import runs

    class Login:
        username = "alice"

    def send(_kaggle: object, prepared: object, *_: object) -> object:
        raise _Stop(prepared.args)  # type: ignore[attr-defined]

    (tmp_path / "train.py").write_text(code)
    (tmp_path / "kgpu.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: Login())
    monkeypatch.setattr(runs, "check_quota", lambda *a: None)
    monkeypatch.setattr(runs, "stage", send)
    noticed: list[str] = []
    real = cli._check_project
    monkeypatch.setattr(cli, "_check_project", lambda *a: noticed.append("checked") or real(*a))
    try:
        return cli.main(["run", "train.py", *words, "--plain"]), None
    except _Stop as stop:
        return 0, stop.args[0]


def test_a_slip_is_not_passed_on_in_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--tme 2h` given to the script would leave the run without its time limit: up to 12 GPU hours."""
    monkeypatch.setattr(cli, "Exception", _Never, raising=False)
    code, _ = _run(tmp_path, monkeypatch, "print(1)", "--tme", "2h")
    assert code == 2 and "Did you mean --time?" in capsys.readouterr().err
    code, _ = _run(tmp_path, monkeypatch, "print(1)", "--cpu")
    assert code == 2 and "kgpu try" in capsys.readouterr().err


def test_an_option_the_script_really_has_is_passed_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Exception", _Never, raising=False)
    code = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--gpu')\n"
    assert _run(tmp_path, monkeypatch, code, "--gpu", "0") == (0, ["--gpu", "0"])


class _Never(Exception):
    """In place of Exception in cli.main's last handler, so that _Stop gets through it."""


def test_pull_takes_a_run_and_files_in_one_go() -> None:
    assert cli._names_files("*.pt") and cli._names_files("out/a.pt") and not cli._names_files("12")


def test_help_and_versions_without_the_network_libraries() -> None:
    """They take longer to load than everything else, and these commands do not need them."""
    import subprocess
    import sys

    names = "{'requests', 'urllib3', 'kagglesdk'}"
    code = f"import sys; from kgpu import cli, overview, runs; print(sorted({names} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"


def test_run_remembers_which_results_to_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kgpu import runs

    kept: list[object] = []

    def submit(_kaggle: object, store: runs.RunStore, *_: object) -> object:
        kept.append(store.fetch)
        raise RuntimeError

    (tmp_path / "train.py").write_text("print(1)")
    (tmp_path / "kgpu.toml").write_text('exclude = ["*.log"]')  # read again by attach: not part of the command
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: type("Login", (), {"username": "alice"})())
    monkeypatch.setattr(runs, "stage", lambda _kaggle, prepared, *_: prepared)
    monkeypatch.setattr(runs, "submit", submit)
    for words in (["--exclude", "*.pt,*.bin", "--detach"], ["--detach"]):
        cli.main(["run", "train.py", "--gpus", "0", "--plain", *words])
    assert kept == [{"exclude": ["*.pt", "*.bin"]}, {}]
