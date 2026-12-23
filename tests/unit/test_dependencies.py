"""A project's own dependencies and import paths, from pyproject.toml and its layout, installed and set in the job."""

import os
import subprocess
from pathlib import Path

import pytest

from kgpu.config import Settings
from kgpu.job import bootstrap
from kgpu.kaggle_client import Kaggle
from kgpu.packing import import_paths, pyproject_dependencies
from kgpu.runs import prepare


class _Login:
    username = "alice"
    save_fields = staticmethod(Kaggle.save_fields)


def _pyproject(root: Path, body: str) -> None:
    (root / "pyproject.toml").write_text(body, encoding="utf-8")


def test_dependencies_come_from_the_project_table(tmp_path: Path) -> None:
    _pyproject(tmp_path, '[project]\nname = "app"\nversion = "0.1"\ndependencies = ["tinydb>=4", "einops"]\n')
    assert pyproject_dependencies(tmp_path) == ["tinydb>=4", "einops"]


def test_no_project_table_means_no_dependencies(tmp_path: Path) -> None:
    assert pyproject_dependencies(tmp_path) == []  # no pyproject.toml at all
    _pyproject(tmp_path, "[tool.kgpu]\ngpus = 2\n")
    assert pyproject_dependencies(tmp_path) == []


def test_dynamic_dependencies_cannot_be_read(tmp_path: Path) -> None:
    _pyproject(tmp_path, '[project]\nname = "app"\nversion = "0.1"\ndynamic = ["dependencies"]\n')
    assert pyproject_dependencies(tmp_path) is None


def test_src_layout_puts_src_on_the_import_path() -> None:
    assert import_paths(["pyproject.toml", "scripts/train.py", "src/mypkg/__init__.py"]) == ["src"]


def test_src_used_as_a_package_is_left_alone() -> None:
    # `from src.models import Net`: adding src/ would let its modules shadow installed packages
    assert import_paths(["train.py", "src/__init__.py", "src/models/__init__.py"]) == []
    assert import_paths(["train.py", "models/net.py"]) == []


def test_the_run_carries_dependencies_and_import_paths(tmp_path: Path) -> None:
    _pyproject(tmp_path, '[project]\nname = "app"\nversion = "0.1"\ndependencies = ["tinydb"]\n')
    (tmp_path / "src" / "app").mkdir(parents=True)
    (tmp_path / "src" / "app" / "__init__.py").write_text("")
    (tmp_path / "train.py").write_text("import app\n")
    config = prepare(_Login(), tmp_path, tmp_path / "train.py", [], 0, Settings()).config  # type: ignore[arg-type]
    assert config["pip"] == ["tinydb"] and config["paths"] == ["src"]
    off = Settings(install_requirements=False)
    assert "pip" not in prepare(_Login(), tmp_path, tmp_path / "train.py", [], 0, off).config  # type: ignore[arg-type]


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    calls: list[list[str]] = []

    def call(cmd: list[str], cwd: str) -> int:
        calls.append(cmd[cmd.index("install") + 1 :])
        return 1 if "broken-pkg" in cmd else 0

    monkeypatch.setattr(subprocess, "call", call)
    return calls


def test_requirements_then_pyproject_dependencies_are_installed(work: list[list[str]], tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("numpy\n")
    bootstrap.install_dependencies({"requirements": True, "pip": ["tinydb>=4"]})
    assert work == [["--progress-bar", "off", "-r", "requirements.txt"], ["--progress-bar", "off", "tinydb>=4"]]


def test_nothing_is_installed_when_turned_off(work: list[list[str]], tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("numpy\n")
    bootstrap.install_dependencies({"requirements": False, "pip": ["tinydb"]})
    bootstrap.install_dependencies({"requirements": True, "pip": []})
    assert work == [["--progress-bar", "off", "-r", "requirements.txt"]]


def test_a_failed_install_names_its_source(work: list[list[str]]) -> None:
    with pytest.raises(RuntimeError, match=r"pyproject\.toml"):
        bootstrap.install_dependencies({"requirements": True, "pip": ["broken-pkg"]})


def test_project_import_paths_come_before_the_project_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = bootstrap.child_env({"run_id": "r1", "paths": ["src"]}, deadline=100.0, warn_at=50.0)
    parts = env["PYTHONPATH"].split(os.pathsep)
    work = bootstrap.WORK_DIR
    assert parts.index(f"{work}/src") < parts.index(work)


def test_torchrun_has_nothing_to_announce(monkeypatch: pytest.MonkeyPatch) -> None:
    """torchrun prints a boxed notice when it sets OMP_NUM_THREADS=1 itself; the same value is set before it."""

    def threads(**config: object) -> str | None:
        return bootstrap.child_env({"run_id": "r1", **config}, 100.0, 50.0).get("OMP_NUM_THREADS")

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert threads(launch="torchrun", nproc=2) == "1"
    assert threads(launch="python", nproc=1) is None  # one process may use all CPU cores, as before
    assert threads(launch="torchrun", nproc=2, env={"OMP_NUM_THREADS": "2"}) == "2"  # the user's own choice


def test_the_user_is_told_what_the_job_installs(tmp_path: Path) -> None:
    from kgpu.runs import install_notes

    (tmp_path / "train.py").write_text("")
    assert install_notes(tmp_path, Settings()) == []
    (tmp_path / "requirements.txt").write_text("numpy\n")
    _pyproject(tmp_path, '[project]\nname = "app"\nversion = "0.1"\ndependencies = ["tinydb", "einops"]\n')
    assert install_notes(tmp_path, Settings()) == [
        ("info", "installs in the job: requirements.txt, then 2 packages from pyproject.toml (tinydb, einops)")
    ]
    assert install_notes(tmp_path, Settings(install_requirements=False)) == []
    (tmp_path / "requirements.txt").unlink()
    _pyproject(tmp_path, '[project]\nname = "app"\nversion = "0.1"\ndynamic = ["dependencies"]\n')
    [(level, message)] = install_notes(tmp_path, Settings())
    assert level == "warn" and "dynamic" in message and "requirements.txt" in message
