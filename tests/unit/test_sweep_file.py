from pathlib import Path

import pytest

from kgpu.errors import UsageError
from kgpu.sweep import read_sweep_file

GOOD = (
    'script = "train.py"\n'
    '[[experiment]]\nname = "a"\nargs = ["--lr", "1e-3"]\n'
    '[[experiment]]\nname = "b"\n'
)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "sweep.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_reads_two_experiments(tmp_path: Path) -> None:
    sweep = read_sweep_file(_write(tmp_path, GOOD))
    assert sweep.script == "train.py"
    assert [e.name for e in sweep.experiments] == ["a", "b"]
    assert sweep.experiments[0].args == ("--lr", "1e-3")
    assert sweep.experiments[1].args == ()


def test_missing_script_is_usage_error(tmp_path: Path) -> None:
    text = GOOD.replace('script = "train.py"\n', "")
    with pytest.raises(UsageError, match="script"):
        read_sweep_file(_write(tmp_path, text))


def test_unknown_key_is_usage_error(tmp_path: Path) -> None:
    text = GOOD.replace('args = ["--lr", "1e-3"]', 'argz = ["--lr", "1e-3"]')
    with pytest.raises(UsageError, match="argz"):
        read_sweep_file(_write(tmp_path, text))


def test_one_or_three_experiments_is_usage_error(tmp_path: Path) -> None:
    one = 'script = "train.py"\n[[experiment]]\nname = "a"\n'
    three = GOOD + '[[experiment]]\nname = "c"\n'
    for text in (one, three):
        with pytest.raises(UsageError, match="exactly two"):
            read_sweep_file(_write(tmp_path, text))


def test_duplicate_name_is_usage_error(tmp_path: Path) -> None:
    text = GOOD.replace('name = "b"', 'name = "a"')
    with pytest.raises(UsageError, match="unique"):
        read_sweep_file(_write(tmp_path, text))


@pytest.mark.parametrize("bad", ["../x", "", "a/b", "-lead"])
def test_bad_name_is_usage_error(tmp_path: Path, bad: str) -> None:
    text = GOOD.replace('name = "a"', f'name = "{bad}"')
    with pytest.raises(UsageError, match="name"):
        read_sweep_file(_write(tmp_path, text))


def test_experiment_not_a_list_is_usage_error(tmp_path: Path) -> None:
    text = 'script = "train.py"\nexperiment = 1\n'
    with pytest.raises(UsageError, match="exactly two"):
        read_sweep_file(_write(tmp_path, text))
