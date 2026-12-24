import tomllib
from pathlib import Path

import pytest

from kgpu import cli, parser
from kgpu.config import Settings, load_settings, settings_template
from kgpu.launch import plan_launch
from kgpu.lint import lint


def test_settings_template_lists_every_setting_and_loads_when_uncommented(tmp_path: Path) -> None:
    text = settings_template()
    uncommented = "\n".join(line[2:] for line in text.splitlines() if " = " in line and line.startswith("# "))
    values = tomllib.loads(uncommented)
    assert set(values) == set(Settings.__dataclass_fields__)
    (tmp_path / "kgpu.toml").write_text(uncommented)
    loaded = load_settings(tmp_path)
    assert loaded.time_limit_s == Settings().time_limit_s and loaded.warn_margin_s == 300


def _init(folder: Path) -> None:
    args = parser.parse(["init", str(folder), "--plain"])
    assert cli.cmd_init(args) == 0


def test_init_writes_once_and_keeps_existing_files(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("__pycache__/")
    _init(tmp_path)
    assert (tmp_path / "train.py").is_file() and (tmp_path / "kgpu.toml").is_file()
    assert (tmp_path / ".gitignore").read_text() == (
        "__pycache__/\n# kgpu: run records and downloaded outputs\n.kgpu/\noutputs/\n"
    )
    (tmp_path / "train.py").write_text("mine")
    _init(tmp_path)
    assert (tmp_path / "train.py").read_text() == "mine"
    assert (tmp_path / ".gitignore").read_text().count(".kgpu/") == 1


def test_template_is_fast_by_kgpus_own_rules(tmp_path: Path) -> None:
    _init(tmp_path)
    source = (tmp_path / "train.py").read_text()
    compile(source, "train.py", "exec")
    assert lint(tmp_path, ["train.py"]) == []
    assert source.count('data["test"]') == 1  # used once, at the end: not to choose anything by
    assert plan_launch(tmp_path, ("train.py",), None).launch == "torchrun"


def test_init_creates_a_new_project_folder(tmp_path: Path) -> None:
    _init(tmp_path / "my-project")
    assert (tmp_path / "my-project" / "train.py").is_file()


def test_init_refuses_a_file_and_the_home_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kgpu.errors import UsageError

    (tmp_path / "notes.txt").write_text("")
    with pytest.raises(UsageError):
        _init(tmp_path / "notes.txt")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    with pytest.raises(UsageError, match="home folder"):
        _init(tmp_path)
    assert not (tmp_path / "train.py").exists()


def test_examples_follow_kgpus_own_rules() -> None:
    examples = Path(__file__).resolve().parents[2] / "examples"
    scripts = sorted(examples.glob("*/train.py"))
    assert scripts, "no examples found"
    for script in scripts:
        folder = script.parent
        compile(script.read_text(encoding="utf-8"), str(script), "exec")
        assert lint(folder, ["train.py"]) == [], script
        assert plan_launch(folder, ("train.py",), None).launch == "torchrun", script
