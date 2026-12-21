from pathlib import Path

import pytest

from kgpu.config import Settings
from kgpu.errors import UsageError
from kgpu.kaggle_client import Kaggle
from kgpu.launch import plan_sweep
from kgpu.runs import prepare
from kgpu.sweep import Experiment, SweepFile


class _Login:
    username = "alice"
    save_fields = staticmethod(Kaggle.save_fields)


SWEEP = SweepFile(
    script="train.py",
    experiments=(Experiment("a", ("--lr", "1e-3")), Experiment("b", ("--lr", "3e-4"))),
)


def _project(tmp_path: Path) -> Path:
    (tmp_path / "train.py").write_text("print('hi')\n", encoding="utf-8")
    return tmp_path


def test_plan_sweep_on_two_gpus(tmp_path: Path) -> None:
    plan = plan_sweep(tmp_path, ("train.py",), gpu=True)
    assert plan.launch == "sweep" and plan.nproc == 2 and plan.gpu is True


def test_plan_sweep_on_cpu(tmp_path: Path) -> None:
    plan = plan_sweep(tmp_path, ("train.py",), gpu=False)
    assert plan.launch == "sweep" and plan.gpu is False


def test_sweep_script_must_be_in_the_project(tmp_path: Path) -> None:
    sweep = SweepFile(script="missing.py", experiments=SWEEP.experiments)
    with pytest.raises(UsageError, match=r"missing\.py"):
        prepare(_Login(), _project(tmp_path), None, [], None, Settings(), sweep=sweep)  # type: ignore[arg-type]


def test_sweep_config_on_two_gpus(tmp_path: Path) -> None:
    config = prepare(_Login(), _project(tmp_path), None, [], None, Settings(), sweep=SWEEP).config  # type: ignore[arg-type]
    assert config["launch"] == "sweep" and config["nproc"] == 2 and config["gpu"] is True
    experiments = config["sweep"]["experiments"]
    assert [e["name"] for e in experiments] == ["a", "b"]
    assert [e["gpu"] for e in experiments] == [0, 1]
    assert [e["dir"] for e in experiments] == ["experiments/a", "experiments/b"]
    assert experiments[0]["args"] == ["--lr", "1e-3"]
    assert config["gpu_retry"]["max"] == Settings().gpu_retries


def test_sweep_config_on_cpu(tmp_path: Path) -> None:
    config = prepare(_Login(), _project(tmp_path), None, [], 0, Settings(), sweep=SWEEP).config  # type: ignore[arg-type]
    assert config["gpu"] is False
    assert [e["gpu"] for e in config["sweep"]["experiments"]] == [None, None]
    assert "gpu_retry" not in config


@pytest.mark.parametrize(
    ("gpus", "chain", "smoke", "module"),
    [
        (None, 2, False, None),  # --chain
        (None, 1, True, None),  # --smoke
        (None, 1, False, "pkg.train"),  # -m module
        (1, 1, False, None),  # one GPU: a sweep needs two
    ],
)
def test_sweep_refuses_options_it_does_not_support(
    tmp_path: Path, gpus: int | None, chain: int, smoke: bool, module: str | None
) -> None:
    with pytest.raises(UsageError):
        prepare(
            _Login(), _project(tmp_path), None, [], gpus, Settings(),  # type: ignore[arg-type]
            chain=chain, smoke=smoke, module=module, sweep=SWEEP,
        )  # fmt: skip
