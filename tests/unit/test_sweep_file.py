from pathlib import Path

import pytest

from kgpu.errors import UsageError
from kgpu.sweep import read_sweep_file

GOOD = 'script = "train.py"\n[[experiment]]\nname = "a"\nargs = ["--lr", "1e-3"]\n[[experiment]]\nname = "b"\n'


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


def test_reads_many_experiments_in_the_files_order(tmp_path: Path) -> None:
    text = 'script = "train.py"\n' + "".join(f'[[experiment]]\nname = "e{i}"\n' for i in range(100))
    assert [e.name for e in read_sweep_file(_write(tmp_path, text)).experiments] == [f"e{i}" for i in range(100)]


@pytest.mark.parametrize("count", [0, 1, 101])
def test_too_few_or_too_many_experiments_is_usage_error(tmp_path: Path, count: int) -> None:
    text = 'script = "train.py"\n' + "".join(f'[[experiment]]\nname = "e{i}"\n' for i in range(count))
    with pytest.raises(UsageError, match=f"2 to 100 .* tables, not {count}"):
        read_sweep_file(_write(tmp_path, text))


def test_duplicate_name_is_usage_error(tmp_path: Path) -> None:
    for same in ("a", "A"):  # folders that differ only in case are one folder on Windows and macOS
        with pytest.raises(UsageError, match="unique"):
            read_sweep_file(_write(tmp_path, GOOD.replace('name = "b"', f'name = "{same}"')))


@pytest.mark.parametrize("bad", ["../x", "", "a/b", "-lead"])
def test_bad_name_is_usage_error(tmp_path: Path, bad: str) -> None:
    text = GOOD.replace('name = "a"', f'name = "{bad}"')
    with pytest.raises(UsageError, match="name"):
        read_sweep_file(_write(tmp_path, text))


def test_experiment_not_a_list_is_usage_error(tmp_path: Path) -> None:
    text = 'script = "train.py"\nexperiment = 1\n'
    with pytest.raises(UsageError, match="not 0"):
        read_sweep_file(_write(tmp_path, text))
